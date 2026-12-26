//! A submission snapshot of the records its root tables can reach. Batch only mirrors
//! that need neither new views nor changes to texture or span dependencies.
use super::*;
use std::ops::Range;
use std::sync::OnceLock;

fn batch_drain_srv_for(val: Option<&std::ffi::OsStr>) -> bool {
    val != Some(std::ffi::OsStr::new("0"))
}

/// `BAREMETAL_BATCH_DRAIN_SRV=0` disables draining General/typed-promote in `batch_tables_guest` (default on).
fn batch_drain_srv_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| batch_drain_srv_for(std::env::var_os("BAREMETAL_BATCH_DRAIN_SRV").as_deref()))
}

/// Reused scratch for [`NativeHost::batch_tables_guest`] (take/replace across submissions).
#[derive(Default)]
pub(super) struct BatchGuestScratch {
    blocked: Vec<Range<usize>>,
    ordered: Vec<usize>,
    runnable: Vec<(usize, [u8; 12], Quick)>,
    merged: Vec<Range<usize>>,
    dirty_spans: Vec<Range<usize>>,
    promote_merged: Vec<Range<usize>>,
    quick_promote_slots: Vec<usize>,
    drain: Vec<(usize, [u8; 12], bool)>,
    /// Per-heap `spans` buffers returned after each heap finishes.
    span_pools: Vec<Vec<Range<usize>>>,
    /// Per-heap `promote_all_spans` buffers returned after each heap finishes.
    promote_span_pools: Vec<Vec<Range<usize>>>,
    /// Per-heap `promote_slots` buffers returned after each heap finishes.
    slot_pools: Vec<Vec<usize>>,
    /// Recycled [`CleanHeap`] shells so `clean_heaps` push does not allocate every submit.
    clean_heap_pool: Vec<CleanHeap>,
    /// Prior `heaps` len hint so the guest heap list reserves instead of growing from empty.
    heaps_cap: usize,
}

fn return_heap_pools(
    spans: &mut Vec<Range<usize>>,
    promote_all_spans: &mut Vec<Range<usize>>,
    promote_slots: &mut Vec<usize>,
    span_pools: &mut Vec<Vec<Range<usize>>>,
    promote_span_pools: &mut Vec<Vec<Range<usize>>>,
    slot_pools: &mut Vec<Vec<usize>>,
) {
    spans.clear();
    promote_all_spans.clear();
    promote_slots.clear();
    span_pools.push(std::mem::take(spans));
    promote_span_pools.push(std::mem::take(promote_all_spans));
    slot_pools.push(std::mem::take(promote_slots));
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    pub(super) fn from_switch() -> Self {
        match baremetal_core::switches::DESCRIPTOR_BATCH_SYNC
            .value()
            .as_str()
        {
            "1" => Self::On,
            "check" => Self::Check,
            _ => Self::Off,
        }
    }
}

type Slot = (*const (), usize);
type Words = [u64; 3];

struct CleanHeap {
    identity: *const (),
    merged: Vec<Range<usize>>,
    blocked: Vec<Range<usize>>,
    ordered: Vec<usize>,
}

#[derive(Default)]
pub(super) struct Check {
    dependencies: Option<table_clean::Dependencies>,
    // Each certified table points into its heap's sorted list of ordered typed slots.
    covered: CacheMap<table_clean::Table, Range<usize>>,
    ordered: CacheMap<*const (), Vec<usize>>,
    writes: CacheMap<Slot, Words>,
    compared: usize,
    differences: usize,
    invalidated: usize,
    ordered_slots: usize,
    /// Mode::On only: deps under which `last_clean` entries were verified `is_clean`.
    last_clean_deps: Option<table_clean::Dependencies>,
    /// Tiny MRU of exact tables already known clean this submit (avoids RefCell+HashMap).
    last_clean: [Option<table_clean::Table>; 8],
    last_clean_n: u8,
    last_clean_i: u8,
    /// `clean_tables.invalidations()` stamp under which `last_clean` is sound.
    mru_inv: u64,
    batch_deps: Option<table_clean::Dependencies>,
    batch_inv: u64,
    clean_heaps: Vec<CleanHeap>,
    /// Every heap from `batch_tables_guest` settled with empty `blocked`/`ordered`.
    all_clean_fast: bool,
}

impl Check {
    #[inline]
    pub(super) fn clear_clean_mru(&mut self) {
        self.last_clean_deps = None;
        self.last_clean = [None; 8];
        self.last_clean_n = 0;
        self.last_clean_i = 0;
    }

    /// Drop MRU entries when `clean_tables.invalidations()` advances (CopyDescriptors/CreateView).
    #[inline]
    fn sync_mru_inv(&mut self, cur_inv: u64) {
        if cur_inv != self.mru_inv {
            self.clear_clean_mru();
            self.mru_inv = cur_inv;
        }
    }

    #[inline]
    pub(super) fn is_mru_clean(
        &self,
        table: table_clean::Table,
        deps: table_clean::Dependencies,
    ) -> bool {
        // Mode::Check keeps `dependencies: Some`; MRU is only for normal Mode::On.
        if self.dependencies.is_some() || self.last_clean_n == 0 || self.last_clean_deps != Some(deps)
        {
            return false;
        }
        self.last_clean[..self.last_clean_n as usize]
            .iter()
            .any(|e| *e == Some(table))
    }

    #[inline]
    pub(super) fn note_clean(
        &mut self,
        table: table_clean::Table,
        deps: table_clean::Dependencies,
    ) {
        if self.dependencies.is_some() {
            return;
        }
        if self.last_clean_deps != Some(deps) {
            self.last_clean = [None; 8];
            self.last_clean_deps = Some(deps);
            self.last_clean[0] = Some(table);
            self.last_clean_n = 1;
            self.last_clean_i = 1;
            return;
        }
        if self.last_clean[..self.last_clean_n as usize]
            .iter()
            .any(|e| *e == Some(table))
        {
            return;
        }
        let i = (self.last_clean_i as usize) & 7;
        self.last_clean[i] = Some(table);
        self.last_clean_i = self.last_clean_i.wrapping_add(1);
        if self.last_clean_n < 8 {
            self.last_clean_n += 1;
        }
    }

    #[inline]
    pub(super) fn invalidate_range(&mut self, heap_start: u64, start: usize, end: usize) {
        for slot in &mut self.last_clean[..self.last_clean_n as usize] {
            if let Some(t) = *slot
                && t.0 == heap_start
                && t.2 < end
                && start < t.3
            {
                *slot = None;
            }
        }
    }

    fn covered_slots(&self, table: table_clean::Table) -> Option<&[usize]> {
        let range = self.covered.get(&table)?;
        if range.is_empty() {
            return Some(&[]);
        }
        Some(self.ordered_slots(table.1, range.clone()))
    }

    pub(super) fn ordered_slots(&self, heap: *const (), range: Range<usize>) -> &[usize] {
        &self.ordered[&heap][range]
    }

    #[inline]
    fn try_fast_skip_sync_tables<B: DescriptorBackend>(
        &mut self,
        host: &NativeHost<B>,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
    ) -> bool {
        let Some(batch_deps) = self.batch_deps else {
            return false;
        };
        if host.memory.generation() > host.span_generation.get() {
            host.refresh_spans();
        }
        let cur_deps = host.batch_dependencies();
        // Hard fail-closed for Check / memory-floor+resources / spans regress / traces.
        if self.dependencies.is_some()
            || host.clean_mark_deps_floor(batch_deps, cur_deps).is_none()
            || cur_deps.spans < batch_deps.spans
            || super::super::descriptor_trace::on()
            || super::heap_set_trace().is_some()
        {
            return false;
        }
        let cur_inv = host.clean_tables.invalidations();
        self.sync_mru_inv(cur_inv);
        let inv_ok = self.batch_inv == cur_inv;
        // Submission-wide clean: every CleanHeap has empty blocked/ordered — skip those searches.
        if self.all_clean_fast && inv_ok {
            let single_heap = self.clean_heaps.len() == 1;
            let two_heaps = self.clean_heaps.len() == 2;
            let all_single_cov = (single_heap || two_heaps)
                && self.clean_heaps.iter().all(|ch| ch.merged.len() == 1);
            // Production 1- or 2-heap (Resource + Sampler) single-span: direct compares, no MRU churn.
            let skip_mru_note = !host.trace_mirrors && all_single_cov;
            let mut last_ch_i: Option<usize> = None;
            let mut last_id: *const () = std::ptr::null();
            let mut skipped_tables = 0u64;
            let mut skipped_entries = 0u64;
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(h, at)) = r else {
                    continue;
                };
                if matches!(h.records.get(), super::super::list::Records::Released) {
                    return false;
                }
                let identity = Rc::as_ptr(h).cast::<()>();
                let span = NativeHost::table_span(h, slot, *at, binding);
                if span.is_empty() {
                    continue;
                }
                let table = (h.start, identity, span.start, span.end);
                if !skip_mru_note
                    && (self.is_mru_clean(table, batch_deps) || self.is_mru_clean(table, cur_deps))
                {
                    skipped_tables += 1;
                    skipped_entries += (span.end - span.start) as u64;
                    continue;
                }
                let cover = |ch: &CleanHeap| {
                    if ch.merged.len() == 1 {
                        let cov = &ch.merged[0];
                        cov.start <= span.start && cov.end >= span.end
                    } else {
                        let mi = ch.merged.partition_point(|r| r.end <= span.start);
                        ch.merged
                            .get(mi)
                            .is_some_and(|cov| cov.start <= span.start && cov.end >= span.end)
                    }
                };
                let covered = if single_heap {
                    let ch = &self.clean_heaps[0];
                    ch.identity == identity && cover(ch)
                } else if two_heaps {
                    if self.clean_heaps[0].identity == identity {
                        cover(&self.clean_heaps[0])
                    } else if self.clean_heaps[1].identity == identity {
                        cover(&self.clean_heaps[1])
                    } else {
                        false
                    }
                } else {
                    let i = if last_id == identity {
                        last_ch_i
                    } else {
                        last_id = identity;
                        last_ch_i = self
                            .clean_heaps
                            .iter()
                            .position(|ch| ch.identity == identity);
                        last_ch_i
                    };
                    i.is_some_and(|i| cover(&self.clean_heaps[i]))
                };
                if covered {
                    if !skip_mru_note {
                        self.note_clean(table, batch_deps);
                    }
                    skipped_tables += 1;
                    skipped_entries += (span.end - span.start) as u64;
                    continue;
                }
                // Fail-closed: span outside merged (or unknown heap) → is_clean / remirror.
                if !host.clean_tables.is_clean(table, cur_deps) {
                    return false;
                }
                if !skip_mru_note {
                    self.note_clean(table, cur_deps);
                }
                skipped_tables += 1;
                skipped_entries += (span.end - span.start) as u64;
            }
            #[cfg(target_os = "macos")]
            if host.trace_mirrors {
                frame_time::count(Metric::TableClean, skipped_tables);
                frame_time::count(Metric::TableEntriesSkipped, skipped_entries);
            }
            return true;
        }
        let mut skipped_tables = 0u64;
        let mut skipped_entries = 0u64;
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else {
                continue;
            };
            if matches!(h.records.get(), super::super::list::Records::Released) {
                return false;
            }
            let identity = Rc::as_ptr(h).cast::<()>();
            let span = NativeHost::table_span(h, slot, *at, binding);
            if span.is_empty() {
                continue;
            }
            let table = (h.start, identity, span.start, span.end);
            if self.is_mru_clean(table, batch_deps) || self.is_mru_clean(table, cur_deps) {
                skipped_tables += 1;
                skipped_entries += (span.end - span.start) as u64;
                continue;
            }
            // Batch clean_heaps only while inv stamp matches; else / on miss → is_clean.
            if inv_ok
                && let Some(ch) = self.clean_heaps.iter().find(|ch| ch.identity == identity)
            {
                let mi = ch.merged.partition_point(|r| r.end <= span.start);
                if let Some(cov) = ch.merged.get(mi)
                    && cov.start <= span.start
                    && cov.end >= span.end
                {
                    let bi = ch.blocked.partition_point(|bad| bad.end <= span.start);
                    let blocked = ch
                        .blocked
                        .get(bi)
                        .is_some_and(|bad| bad.start < span.end);
                    let oi = ch.ordered.partition_point(|&i| i < span.start);
                    let ordered = ch.ordered.get(oi).is_some_and(|&i| i < span.end);
                    if !blocked && !ordered {
                        self.note_clean(table, batch_deps);
                        skipped_tables += 1;
                        skipped_entries += (span.end - span.start) as u64;
                        continue;
                    }
                }
            }
            if !host.clean_tables.is_clean(table, cur_deps) {
                return false;
            }
            self.note_clean(table, cur_deps);
            skipped_tables += 1;
            skipped_entries += (span.end - span.start) as u64;
        }
        #[cfg(target_os = "macos")]
        if host.trace_mirrors {
            frame_time::count(Metric::TableClean, skipped_tables);
            frame_time::count(Metric::TableEntriesSkipped, skipped_entries);
        }
        true
    }

    pub(super) fn sync_tables<B: DescriptorBackend>(
        &mut self,
        host: &NativeHost<B>,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
    ) {
        if self.dependencies.is_none() {
            if self.try_fast_skip_sync_tables(host, root, binding) {
                return;
            }
            // Always pass `self` so Mode::On can use the clean-table MRU.
            host.remirror_tables_with_batch(root, binding, Some(self));
            return;
        }
        if self.dependencies != Some(host.batch_dependencies()) {
            host.remirror_tables_with_batch(
                root,
                binding,
                (!self.ordered.is_empty()).then_some(self),
            );
            return;
        }
        // A batched slot starts with its predicted words until the legacy pass first reaches
        // it. For subsequent draws retain the words left by prior ordered operations such as
        // typed-view promotion. Capture untouched words before the legacy scan can change them.
        let mut expected = Vec::new();
        let mut ordered_slots = 0;
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, start)) = r else {
                continue;
            };
            if matches!(heap.records.get(), super::super::list::Records::Released) {
                continue;
            }
            let identity = Rc::as_ptr(heap).cast();
            let span = NativeHost::table_span(heap, slot, *start, binding);
            let covered = self.covered_slots((heap.start, identity, span.start, span.end));
            let mut ordered = covered.unwrap_or_default().iter().copied().peekable();
            ordered_slots += ordered.len();
            for index in span {
                if ordered.next_if_eq(&index).is_some() {
                    continue;
                }
                let key = (identity, index);
                let words = self.writes.get(&key).copied().or_else(|| {
                    covered.and_then(|_| host.backend.argument_words(&heap.heap, index))
                });
                if let Some(words) = words {
                    expected.push((heap, index, words));
                }
            }
        }
        self.ordered_slots += ordered_slots;
        host.remirror_tables(root, binding);
        // The ordered scan can change dependencies itself, and a title thread can remap pool
        // memory while this lock is held. In either case the batch's clean marks no longer
        // describe all of this scan. Report the invalidated comparisons separately.
        if !self.can_compare(host.batch_dependencies(), expected.len()) {
            return;
        }
        for (heap, index, expected) in expected {
            self.writes.remove(&(Rc::as_ptr(heap).cast(), index));
            let Some(actual) = host.backend.argument_words(&heap.heap, index) else {
                continue;
            };
            self.compared += 1;
            if actual != expected {
                self.differences += 1;
                tracing::warn!(
                    submission = host.submissions.get(),
                    heap = heap.start,
                    index,
                    ?expected,
                    ?actual,
                    "descriptor batch check: argument word difference"
                );
            }
        }
    }

    fn can_compare(&mut self, dependencies: table_clean::Dependencies, count: usize) -> bool {
        if self.dependencies != Some(dependencies) {
            self.invalidated += count;
            return false;
        }
        true
    }

    #[cfg(test)]
    pub(super) fn results(&self) -> (usize, usize) {
        (self.compared, self.differences)
    }

    pub(super) fn report(&self, submission: u64) {
        if self.dependencies.is_some() {
            tracing::info!(
                submission,
                compared = self.compared,
                differences = self.differences,
                invalidated = self.invalidated,
                ordered_slots = self.ordered_slots,
                "descriptor batch check"
            );
        }
    }

    /// Clears maps/counters while retaining HashMap and `clean_heaps` Vec capacity.
    pub(super) fn recycle_clear(&mut self) {
        self.dependencies = None;
        self.covered.clear();
        self.ordered.clear();
        self.writes.clear();
        self.compared = 0;
        self.differences = 0;
        self.invalidated = 0;
        self.ordered_slots = 0;
        self.clear_clean_mru();
        self.mru_inv = 0;
        self.batch_deps = None;
        self.batch_inv = 0;
        self.clean_heaps.clear();
        self.all_clean_fast = false;
    }

    /// Drain `clean_heaps` into `pool` (cleared shells) then [`recycle_clear`].
    fn recycle_into(&mut self, pool: &mut Vec<CleanHeap>) {
        for mut ch in self.clean_heaps.drain(..) {
            ch.merged.clear();
            ch.blocked.clear();
            ch.ordered.clear();
            pool.push(ch);
        }
        self.recycle_clear();
    }
}

/// Certify under `now` when only `spans` advanced; refuse if memory/resources changed.
#[inline]
fn clean_mark_deps(
    started: table_clean::Dependencies,
    now: table_clean::Dependencies,
) -> Option<table_clean::Dependencies> {
    if now.memory != started.memory || now.resources != started.resources {
        return None;
    }
    Some(now)
}

#[cfg(test)]
thread_local! {
    static TEST_BUMP_RESOURCES_BEFORE_MARK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Merge adjacent spans into `merged` (reused); skip sort when fewer than two spans.
fn union_into(spans: &mut Vec<Range<usize>>, merged: &mut Vec<Range<usize>>) {
    merged.clear();
    match spans.len() {
        0 => {}
        1 => merged.push(spans[0].clone()),
        _ => {
            spans.sort_unstable_by_key(|s| (s.start, s.end));
            spans.dedup();
            for span in spans.iter() {
                if let Some(last) = merged.last_mut()
                    && span.start <= last.end
                {
                    last.end = last.end.max(span.end);
                } else {
                    merged.push(span.clone());
                }
            }
        }
    }
}

/// Sorted disjoint span membership check: linear for tiny span counts, binary search otherwise.
#[inline]
fn span_list_contains(spans: &[Range<usize>], index: usize) -> bool {
    if spans.is_empty() {
        return false;
    }
    if spans.len() <= 4 {
        return spans.iter().any(|r| r.contains(&index));
    }
    let i = spans.partition_point(|r| r.end <= index);
    spans.get(i).is_some_and(|r| r.contains(&index))
}

/// Per-heap typed-buffer promotion predicate covering bindless whole-heap access, bounded
/// unmasked table spans, and masked slot indices.
struct PromoteTyped<'a> {
    promote_all: bool,
    spans: &'a [Range<usize>],
    slots: &'a [usize],
}

impl PromoteTyped<'_> {
    #[inline]
    fn wants(&self, index: usize) -> bool {
        self.promote_all
            || span_list_contains(self.spans, index)
            || self.slots.binary_search(&index).is_ok()
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Floor-aware `clean_mark_deps`: allows `no_remap` pool-generation bumps when
    /// `mem_dep_effective_floor` and `spans` did not advance (after `refresh_spans()`).
    #[inline]
    pub(super) fn clean_mark_deps_floor(
        &self,
        started: table_clean::Dependencies,
        now: table_clean::Dependencies,
    ) -> Option<table_clean::Dependencies> {
        if now.resources != started.resources {
            return None;
        }
        if now.memory != started.memory {
            if now.spans != started.spans
                || self.mem_dep_effective_floor(started.memory)
                    != self.mem_dep_effective_floor(now.memory)
            {
                return None;
            }
        }
        Some(now)
    }

    #[cfg(target_os = "macos")]
    #[inline]
    fn heap_watch_eligible(
        &self,
        heap: &NativeHeap<B>,
        pw: &mut table_clean::HeapPageWatch,
        checking: bool,
    ) -> bool {
        if !self.heap_write_watch
            || checking
            || super::super::descriptor_trace::on()
            || heap.records.get() == super::super::list::Records::Released
        {
            return false;
        }
        if heap.records.get() != super::super::list::Records::Owned
            && pw.range_aliased(
                &self.memory,
                heap.start as usize,
                heap.count.saturating_mul(Self::step(heap.kind) as usize),
            )
        {
            return false;
        }
        true
    }

    #[cfg(target_os = "macos")]
    #[inline]
    fn page_clean_deps(&self, deps: table_clean::Dependencies) -> table_clean::PageCleanDeps {
        table_clean::PageCleanDeps {
            mem_floor: self.mem_dep_effective_floor(deps.memory),
            resources: deps.resources,
            spans: deps.spans,
        }
    }

    #[cfg(target_os = "macos")]
    fn classify_page_deps(heap: &NativeHeap<B>, range: Range<usize>) -> (bool, bool) {
        if heap.kind == HeapKind::Sampler {
            let pending = heap.pending_mirror.borrow();
            let has_res = !pending.is_empty() && range.clone().any(|idx| pending.get(&idx).is_some());
            return (false, has_res);
        }
        let mirrored = heap.mirrored.borrow();
        let pending = heap.pending_mirror.borrow();
        let slot_views = heap.slot_has_views.borrow();
        let title_views = heap.title_views.borrow();
        let images = heap.images.borrow();
        let guest = heap.guest.borrow();
        let mut has_mem = guest.has_any_in_range(range.start, range.end);
        let mut has_res = false;
        let has_pending = !pending.is_empty();
        let has_images = !images.of.is_empty();
        let has_title = !title_views.is_empty();
        let mut stamps = mirrored.cursor();
        for idx in range {
            if has_mem && has_res {
                break;
            }
            if slot_views
                .get(idx >> 6)
                .is_some_and(|w| (w & (1u64 << (idx & 63))) != 0)
            {
                return (true, true);
            }
            if has_pending
                && pending
                    .get(&idx)
                    .is_some_and(|&(_, pm, pe)| pm != super::PENDING_PERMANENT || pe != super::PENDING_PERMANENT)
            {
                return (true, true);
            }
            let tracked_image = has_images && images.of.contains_key(&idx);
            if let Some(st) = stamps.get(idx)
                && !st.fixed_null()
            {
                if !st.memory_independent() {
                    has_mem = true;
                }
                // Image slots tracked in `heap.images.of` are invalidated per-slot in
                // `resources_changed`/`register_texture`/`evict_texture`/`release_resource_inner`,
                // so unrelated global `resources_epoch` bumps do not need to wipe them.
                if !tracked_image && !st.resource_independent() && !st.is_direct_pool() {
                    has_res = true;
                }
            }
            if !has_mem && has_title && title_views.get(&idx).is_some() {
                has_mem = true;
            }
        }
        (has_mem, has_res)
    }

    /// `spans` = `spans_replaced` (remap gen), not `spans_made` (alloc counter).
    pub(super) fn batch_dependencies(&self) -> table_clean::Dependencies {
        table_clean::Dependencies {
            memory: self.memory.generation(),
            resources: self.resources_epoch.get(),
            spans: self.spans_replaced.get(),
        }
    }

    pub(super) fn batch_tables(&self, lists: &[&NativeList<B>]) -> Check {
        let mut check = self.batch_check_scratch.take();
        {
            let mut guest = self.batch_guest_scratch.borrow_mut();
            check.recycle_into(&mut guest.clean_heap_pool);
        }
        if self.descriptor_batch == Mode::Off
            || !self.table_clean
            || super::super::descriptor_trace::on()
            || super::super::silent::on()
        {
            return check;
        }
        if self.guest_mode != PrepMode::Off {
            if self.guest_mode == PrepMode::On
                && self.descriptor_batch == Mode::On
                && self.quick_run.mode(false) == PrepMode::On
            {
                self.batch_tables_guest(lists, &mut check);
            }
            return check;
        }
        #[cfg(target_os = "macos")]
        let _remirror = Timer::new(Metric::Remirror);
        let dependencies = self.batch_dependencies();
        let checking = self.descriptor_batch == Mode::Check;
        check.dependencies = checking.then_some(dependencies);
        let mut heaps: Vec<(*const (), &NativeHeap<B>, Vec<Range<usize>>)> = Vec::new();
        let mut merged = Vec::new();
        for cmd in lists.iter().flat_map(|list| &list.cmds) {
            let (root, binding) = match cmd {
                Cmd::Dispatch { root, pso, .. } => (root, pso.binding.as_ref()),
                Cmd::Draw {
                    root,
                    binding,
                    targets,
                    pso,
                    ..
                } if !targets.color.is_empty()
                    || targets.depth.is_some()
                    || self.backend.render_pipeline_targetless(pso) =>
                {
                    (root, binding.as_deref())
                }
                _ => continue,
            };
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(heap, first)) = r else {
                    continue;
                };
                let span = Self::table_span(heap, slot, *first, binding);
                if !span.is_empty()
                    && self.quick_mirrors(heap)
                    && !matches!(heap.records.get(), super::super::list::Records::Released)
                {
                    let ptr = Rc::as_ptr(heap).cast::<()>();
                    if let Some((_, _, list)) = heaps.iter_mut().find(|(p, _, _)| *p == ptr) {
                        list.push(span);
                    } else {
                        heaps.push((ptr, heap, vec![span]));
                    }
                }
            }
        }

        for (identity, heap, mut spans) in heaps {
            // Inaccessible and partially readable heaps keep the ordered kernel-read path.
            if !self.records_readable(heap) {
                continue;
            }
            let step = Self::step(heap.kind);
            let mut blocked = Vec::new();
            let mut ordered = Vec::new();
            let mut writes = Vec::new();
            let mut quick = self.quick.take();
            union_into(&mut spans, &mut merged);
            for span in merged.iter().cloned() {
                let first = ordered.len();
                heap.typed_pending.borrow().batch_ordered_into(span.clone(), &mut ordered);
                let typed = &ordered[first..];
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableScan, 1);
                    frame_time::count(Metric::RecordLoads, 1);
                }
                quick.clear();
                self.classify_changes(heap, span, dependencies, &mut quick, None, None, |index| {
                    // SAFETY: records_readable covers the whole heap, including this slot.
                    (unsafe { record_loaded(heap.start + index as u64 * step) }, true, None)
                });
                for &(index, record, kind) in &quick {
                    // This slot may still hold a promoted Metal view when its table is used.
                    // Read the record then, so a late rewrite can remove the view in order.
                    if typed.binary_search(&index).is_ok() {
                        continue;
                    }
                    if !self.stage_batch_entry(
                        heap,
                        index,
                        record,
                        kind,
                        dependencies,
                        &mut writes,
                        &mut check,
                    ) {
                        blocked.push(index..index + 1);
                    }
                }
            }
            self.quick.replace(quick);
            if !checking {
                self.backend.write_buffer_batch(&heap.heap, &writes);
            }
            if self.batch_dependencies() != dependencies {
                continue;
            }
            for span in spans {
                let first = blocked.partition_point(|bad| bad.end <= span.start);
                if blocked.get(first).is_some_and(|bad| bad.start < span.end) {
                    continue;
                }
                let table = (heap.start, identity, span.start, span.end);
                let typed = ordered.partition_point(|&i| i < span.start)
                    ..ordered.partition_point(|&i| i < span.end);
                if checking {
                    check.covered.insert(table, typed);
                } else if typed.is_empty() {
                    self.clean_tables.mark(table, dependencies);
                } else {
                    self.clean_tables.mark_partial(table, dependencies, typed);
                }
            }
            if !ordered.is_empty() {
                check.ordered.insert(identity, ordered);
            }
        }
        check
    }

    /// Batched submission-wide descriptor mirroring under `GUEST_DESCRIPTORS=1` (`Mode::On`):
    /// unions all root-table spans per heap, runs `classify_changes_tiled_guest` and `run_quick_batch`
    /// once per merged span, and certifies clean tables so per-draw `remirror_tables` skips them in O(1).
    fn batch_tables_guest(&self, lists: &[&NativeList<B>], check: &mut Check) {
        #[cfg(target_os = "macos")]
        let _remirror = Timer::new(Metric::Remirror);
        if self.release_generation.get() != self.memory.generation() {
            self.forget_released();
        }
        // Run `refresh_spans()` BEFORE checking `entry_cache` so generation-only (`no_remap`) and
        // `selective` pool bumps carry forward `entry_cache` + `last_pool` instead of wiping them.
        if self.memory.generation() > self.span_generation.get() {
            self.refresh_spans();
            if self.followed.get() != self.memory.generation() {
                self.follow_title_pages();
            }
        }
        if self.entry_mode.get() == EntryMode::On {
            let generation = self.memory.generation();
            let freed_views = crate::descriptor::freed_views();
            let mut cache = self.entry_cache.borrow_mut();
            if cache.generation != generation
                || cache.freed_views != freed_views
                || cache.map.len() >= ENTRY_CACHE_LIMIT
            {
                cache.map.clear();
                cache.generation = generation;
                cache.freed_views = freed_views;
            }
        }
        let dependencies = self.batch_dependencies();
        let fast = if self.remirror_fast.is_off() {
            mirror_cache::PrepMode::Off
        } else {
            self.remirror_fast.mode(false)
        };
        struct HeapBatch<'a, B: GraphicsBackend> {
            identity: *const (),
            heap: &'a NativeHeap<B>,
            spans: Vec<Range<usize>>,
            promote_all: bool,
            promote_all_spans: Vec<Range<usize>>,
            promote_slots: Vec<usize>,
        }
        let mut scratch = self.batch_guest_scratch.take();
        let mut heaps: Vec<HeapBatch<'_, B>> = Vec::with_capacity(scratch.heaps_cap.max(4));
        let mut last_heap_ptr: *const () = std::ptr::null();
        let mut last_quick_ok = false;
        let mut last_hb: Option<usize> = None;
        let mut heap_mru: [(*const (), usize); 4] = [(std::ptr::null(), 0); 4];
        let mut heap_mru_n: u8 = 0;
        let mut heap_mru_i: u8 = 0;
        let mut batch_all_covered = true;
        for list in lists {
            let synced = list.heap_draw_cmds_synced == list.cmds.len();
            let mut i = 0usize;
            loop {
                let cmd = if synced {
                    match list.table_cmds.get(i) {
                        Some(&ci) => match list.cmds.get(ci as usize) {
                            Some(c) => c,
                            None => {
                                i += 1;
                                continue;
                            }
                        },
                        None => break,
                    }
                } else {
                    match list.cmds.get(i) {
                        Some(c) => c,
                        None => break,
                    }
                };
                i += 1;
                let (root, binding) = match cmd {
                    Cmd::Dispatch { root, pso, .. } => (root, pso.binding.as_ref()),
                    Cmd::Draw {
                        root,
                        binding,
                        targets,
                        pso,
                        ..
                    } if !targets.color.is_empty()
                        || targets.depth.is_some()
                        || self.backend.render_pipeline_targetless(pso) =>
                    {
                        (root, binding.as_deref())
                    }
                    _ => continue,
                };
                let promote_typed = binding.is_some_and(|b| {
                    b.typed_buffers || b.ps.as_ref().is_some_and(|p| p.typed_buffers)
                });
                let heap_typed = promote_typed
                    && binding.is_some_and(|b| {
                        b.heap_typed_buffers || b.ps.as_ref().is_some_and(|p| p.heap_typed_buffers)
                    });
                let typed_masks = if promote_typed && !heap_typed {
                    binding.and_then(|b| match &b.ps {
                        Some(ps) => {
                            super::super::list::combine_typed_buf_masks(b.typed_buf_masks, ps.typed_buf_masks)
                        }
                        None => b.typed_buf_masks,
                    })
                } else {
                    None
                };
                for (slot, r) in root.iter().enumerate() {
                    let Some(Root::Table(heap, first)) = r else {
                        continue;
                    };
                    let span = Self::table_span(heap, slot, *first, binding);
                    if span.is_empty() {
                        continue;
                    }
                    let ptr = Rc::as_ptr(heap).cast::<()>();
                    let quick_ok = if ptr == last_heap_ptr {
                        last_quick_ok
                    } else {
                        let ok = (self.quick_mirrors(heap) || heap.kind == HeapKind::Sampler)
                            && !matches!(heap.records.get(), super::super::list::Records::Released);
                        last_heap_ptr = ptr;
                        last_quick_ok = ok;
                        ok
                    };
                    if !quick_ok {
                        batch_all_covered = false;
                        continue;
                    }
                    let hb_i = if let Some(i) = last_hb.filter(|&i| heaps[i].identity == ptr) {
                        i
                    } else if let Some(&(_, i)) = heap_mru[..heap_mru_n as usize]
                        .iter()
                        .find(|(p, _)| *p == ptr)
                    {
                        last_hb = Some(i);
                        i
                    } else if let Some(i) = heaps.iter().position(|h| h.identity == ptr) {
                        let mru_i = (heap_mru_i as usize) & 3;
                        heap_mru[mru_i] = (ptr, i);
                        heap_mru_i = heap_mru_i.wrapping_add(1);
                        if heap_mru_n < 4 {
                            heap_mru_n += 1;
                        }
                        last_hb = Some(i);
                        i
                    } else {
                        let mut spans = scratch.span_pools.pop().unwrap_or_default();
                        spans.clear();
                        let mut promote_all_spans = scratch.promote_span_pools.pop().unwrap_or_default();
                        promote_all_spans.clear();
                        let mut promote_slots = scratch.slot_pools.pop().unwrap_or_default();
                        promote_slots.clear();
                        heaps.push(HeapBatch {
                            identity: ptr,
                            heap,
                            spans,
                            promote_all: false,
                            promote_all_spans,
                            promote_slots,
                        });
                        let i = heaps.len() - 1;
                        let mru_i = (heap_mru_i as usize) & 3;
                        heap_mru[mru_i] = (ptr, i);
                        heap_mru_i = heap_mru_i.wrapping_add(1);
                        if heap_mru_n < 4 {
                            heap_mru_n += 1;
                        }
                        last_hb = Some(i);
                        i
                    };
                    let hb = &mut heaps[hb_i];
                    // Exact consecutive only — overlapping merge would change clean_tables keys.
                    if hb.spans.last() != Some(&span) {
                        hb.spans.push(span.clone());
                    }
                    if promote_typed && heap.kind == HeapKind::Resource && !hb.promote_all {
                        if heap_typed {
                            hb.promote_all = true;
                        } else if let Some(m) = typed_masks {
                            let mut bits = m.get(slot).copied().unwrap_or(0);
                            while bits != 0 {
                                let b = bits.trailing_zeros() as usize;
                                let slot_idx = first.saturating_add(b);
                                if hb.promote_slots.last() != Some(&slot_idx) {
                                    hb.promote_slots.push(slot_idx);
                                }
                                bits &= bits - 1;
                            }
                        } else if span.start == 0 && span.end >= heap.count {
                            hb.promote_all = true;
                        } else if hb.promote_all_spans.last() != Some(&span) {
                            hb.promote_all_spans.push(span);
                        }
                    }
                }
            }
        }
        let mut views = self.quick_views.replace(quick_run::Views::new());
        let record_clean = check.dependencies.is_none()
            && !super::super::descriptor_trace::on()
            && super::heap_set_trace().is_none();
        let heaps_seen = heaps.len();
        for mut hb in heaps {
            let (identity, heap) = (hb.identity, hb.heap);
            if heap.kind == HeapKind::Sampler {
                self.batch_sampler_heap(
                    heap,
                    identity,
                    &mut hb.spans,
                    dependencies,
                    &mut scratch,
                    check,
                    record_clean,
                    &mut batch_all_covered,
                );
                return_heap_pools(
                    &mut hb.spans,
                    &mut hb.promote_all_spans,
                    &mut hb.promote_slots,
                    &mut scratch.span_pools,
                    &mut scratch.promote_span_pools,
                    &mut scratch.slot_pools,
                );
                continue;
            }
            if !self.records_readable(heap) || !self.guest_heap(heap) {
                batch_all_covered = false;
                return_heap_pools(
                    &mut hb.spans,
                    &mut hb.promote_all_spans,
                    &mut hb.promote_slots,
                    &mut scratch.span_pools,
                    &mut scratch.promote_span_pools,
                    &mut scratch.slot_pools,
                );
                continue;
            }
            if hb.promote_all {
                hb.promote_all_spans.clear();
                scratch.promote_merged.clear();
                hb.promote_slots.clear();
            } else {
                union_into(&mut hb.promote_all_spans, &mut scratch.promote_merged);
                scratch.promote_merged.retain_mut(|s| {
                    s.end = s.end.min(heap.count);
                    s.start < s.end
                });
                hb.promote_slots.sort_unstable();
                hb.promote_slots.dedup();
                if !scratch.promote_merged.is_empty() && !hb.promote_slots.is_empty() {
                    hb.promote_slots
                        .retain(|&idx| !span_list_contains(&scratch.promote_merged, idx));
                }
            }
            scratch.blocked.clear();
            scratch.ordered.clear();
            scratch.runnable.clear();
            scratch.drain.clear();
            let mut quick = self.quick.take();
            let mut cached_hits = self.quick_cached.take();
            union_into(&mut hb.spans, &mut scratch.merged);
            scratch.merged.retain_mut(|s| {
                s.end = s.end.min(heap.count);
                s.start < s.end
            });
            let exclude_batch_ordered =
                !(fast == mirror_cache::PrepMode::On && check.dependencies.is_none());
            if exclude_batch_ordered {
                let tp = heap.typed_pending.borrow();
                for span in scratch.merged.iter() {
                    tp.batch_ordered_into(span.start..span.end, &mut scratch.ordered);
                }
            }
            #[cfg(target_os = "macos")]
            let watch_active = if self.heap_write_watch {
                let mut pw = heap.page_watch.borrow_mut();
                let eligible = self.heap_watch_eligible(heap, &mut pw, check.dependencies.is_some());
                if eligible && pw.ensure_registered(heap.start, heap.count, Self::step(heap.kind)) {
                    let cur_deps = self.page_clean_deps(dependencies);
                    let skipped =
                        pw.filter_and_arm(&scratch.merged, cur_deps, &mut scratch.dirty_spans);
                    #[cfg(test)]
                    self.page_watch_skipped_slots
                        .set(self.page_watch_skipped_slots.get() + skipped as u64);
                    #[cfg(not(test))]
                    let _ = skipped;
                    true
                } else {
                    if !eligible {
                        pw.disarm();
                    }
                    false
                }
            } else {
                false
            };
            #[cfg(not(target_os = "macos"))]
            let watch_active = false;
            let scan_spans: &[Range<usize>] = if watch_active {
                scratch.dirty_spans.as_slice()
            } else {
                scratch.merged.as_slice()
            };
            let total_scanned: u64 = scan_spans
                .iter()
                .map(|span| (span.end - span.start) as u64)
                .sum();
            #[cfg(test)]
            self.batch_scanned_slots
                .set(self.batch_scanned_slots.get() + total_scanned);
            let typed = scratch.ordered.as_slice();
            #[cfg(target_os = "macos")]
            if self.trace_mirrors && !scan_spans.is_empty() {
                frame_time::count(Metric::TableScan, 1);
                frame_time::count(Metric::RecordLoads, 1);
                frame_time::count(Metric::TableEntriesScanned, total_scanned);
            }
            #[cfg(not(target_os = "macos"))]
            let _ = total_scanned;
            if !scan_spans.is_empty() {
                quick.clear();
                cached_hits.clear();
                views.clear();
                let saved = (heap.addresses.borrow().is_some() || heap.strides.borrow().is_some())
                    .then_some(&mut views);
                self.classify_spans_guest(
                    heap,
                    scan_spans,
                    dependencies,
                    &mut quick,
                    &mut cached_hits,
                    saved,
                    fast,
                );
                if !quick.is_empty() {
                    // Cached+typed is quick-promoted; pending-only Cached still lands in typed_pending for materialize.
                    let promote_filter = PromoteTyped {
                        promote_all: hb.promote_all,
                        spans: &scratch.promote_merged,
                        slots: &hb.promote_slots,
                    };
                    let promote_typed = if hb.promote_all {
                        quick_run::TypedPromote::All
                    } else if scratch.promote_merged.is_empty() {
                        if hb.promote_slots.is_empty() {
                            quick_run::TypedPromote::None
                        } else {
                            quick_run::TypedPromote::Slots(&hb.promote_slots)
                        }
                    } else {
                        scratch.quick_promote_slots.clear();
                        for &(index, _, kind) in &quick {
                            if matches!(kind, Quick::Cached(_)) && promote_filter.wants(index) {
                                scratch.quick_promote_slots.push(index);
                            }
                        }
                        if scratch.quick_promote_slots.is_empty() {
                            quick_run::TypedPromote::None
                        } else {
                            quick_run::TypedPromote::Slots(&scratch.quick_promote_slots)
                        }
                    };
                    let drain_srv = batch_drain_srv_enabled() && check.dependencies.is_none();
                    let run_batch_slice =
                        |slice: &[(usize, [u8; 12], Quick)], blocked: &mut Vec<Range<usize>>| {
                            let mut cursor = 0;
                            while cursor < slice.len() {
                                let done = self.run_quick_batch_promoted(
                                    heap,
                                    &slice[cursor..],
                                    &cached_hits,
                                    &views,
                                    (dependencies.memory, dependencies.resources),
                                    fast,
                                    promote_typed,
                                );
                                cursor += done;
                                if cursor < slice.len() {
                                    let (index, record, kind) = slice[cursor];
                                    // Cold/evicted `last_pool` stalls `quick_buffer`: resolve one
                                    // mapped buffer via `mirror_quick` to warm `last_pool` +
                                    // `entry_cache` so remaining buffers in the pool batch cleanly.
                                    let warmed = drain_srv
                                        && matches!(kind, Quick::Buffer { .. })
                                        && self.memory.generation() == dependencies.memory
                                        && self.resources_epoch.get() == dependencies.resources
                                        && matches!(
                                            self.mirror_quick(
                                                heap,
                                                index,
                                                record,
                                                kind,
                                                dependencies.memory,
                                                dependencies.resources,
                                            ),
                                            Some(Ok(true))
                                        );
                                    if warmed {
                                        #[cfg(target_os = "macos")]
                                        if self.trace_mirrors {
                                            frame_time::count(Metric::Mirrors, 1);
                                        }
                                    } else {
                                        blocked.push(index..index + 1);
                                    }
                                    cursor += 1;
                                }
                            }
                        };
                    // Zero-copy when every quick slot is runnable: skip scratch.runnable copy.
                    if typed.is_empty()
                        && !quick
                            .iter()
                            .any(|(_, _, k)| matches!(k, Quick::General | Quick::VerifyForeign))
                    {
                        run_batch_slice(&quick, &mut scratch.blocked);
                    } else {
                        // Sorted merge over typed slots (avoids per-entry binary_search).
                        let mut typed_i = 0usize;
                        for &(index, record, kind) in &quick {
                            while typed_i < typed.len() && typed[typed_i] < index {
                                typed_i += 1;
                            }
                            if typed_i < typed.len() && typed[typed_i] == index {
                                typed_i += 1;
                                continue;
                            }
                            match kind {
                                Quick::General if drain_srv => {
                                    scratch
                                        .drain
                                        .push((index, record, promote_filter.wants(index)));
                                }
                                Quick::General | Quick::VerifyForeign => {
                                    scratch.blocked.push(index..index + 1);
                                }
                                _ => scratch.runnable.push((index, record, kind)),
                            }
                        }
                        if !scratch.runnable.is_empty() {
                            run_batch_slice(&scratch.runnable, &mut scratch.blocked);
                        }
                    }
                    if drain_srv && !scratch.drain.is_empty() {
                        if self
                            .drain_batch_srv(heap, &scratch.drain, dependencies, &mut scratch.blocked)
                            .is_err()
                        {
                            batch_all_covered = false;
                            cached_hits.clear();
                            self.quick_cached.replace(cached_hits);
                            quick.clear();
                            self.quick.replace(quick);
                            return_heap_pools(
                                &mut hb.spans,
                                &mut hb.promote_all_spans,
                                &mut hb.promote_slots,
                                &mut scratch.span_pools,
                                &mut scratch.promote_span_pools,
                                &mut scratch.slot_pools,
                            );
                            continue;
                        }
                        if exclude_batch_ordered {
                            scratch.ordered.clear();
                            for span in scratch.merged.iter() {
                                heap.typed_pending.borrow().batch_ordered_into(
                                    span.start..span.end,
                                    &mut scratch.ordered,
                                );
                            }
                        }
                    }
                }
            }
            cached_hits.clear();
            self.quick_cached.replace(cached_hits);
            quick.clear();
            self.quick.replace(quick);
            scratch.blocked.sort_unstable_by_key(|r| r.start);
            scratch.blocked.dedup();
            if check.dependencies.is_none() {
                if hb.promote_all {
                    self.batch_materialize_typed_heap(
                        heap,
                        &scratch.merged,
                        &scratch.blocked,
                        true,
                        &[],
                    );
                } else {
                    if !scratch.promote_merged.is_empty() {
                        self.batch_materialize_typed_heap(
                            heap,
                            &scratch.promote_merged,
                            &scratch.blocked,
                            true,
                            &[],
                        );
                    }
                    if !hb.promote_slots.is_empty() {
                        self.batch_materialize_typed_heap(
                            heap,
                            &[],
                            &scratch.blocked,
                            false,
                            &hb.promote_slots,
                        );
                    }
                }
            }
            #[cfg(test)]
            {
                if TEST_BUMP_RESOURCES_BEFORE_MARK.get() {
                    TEST_BUMP_RESOURCES_BEFORE_MARK.set(false);
                    self.resources_epoch
                        .set(self.resources_epoch.get().wrapping_add(1));
                }
            }
            if self.memory.generation() > self.span_generation.get() {
                self.refresh_spans();
            }
            let Some(mark_deps) = self.clean_mark_deps_floor(dependencies, self.batch_dependencies()) else {
                batch_all_covered = false;
                return_heap_pools(
                    &mut hb.spans,
                    &mut hb.promote_all_spans,
                    &mut hb.promote_slots,
                    &mut scratch.span_pools,
                    &mut scratch.promote_span_pools,
                    &mut scratch.slot_pools,
                );
                continue;
            };
            #[cfg(target_os = "macos")]
            if watch_active {
                let post_deps = self.page_clean_deps(mark_deps);
                let mut pw = heap.page_watch.borrow_mut();
                pw.commit_clean(
                    post_deps,
                    &scratch.blocked,
                    &scratch.ordered,
                    |range| Self::classify_page_deps(heap, range),
                );
            }
            if !scratch.blocked.is_empty() || !scratch.ordered.is_empty() {
                batch_all_covered = false;
            }
            if record_clean {
                let mut ch = scratch.clean_heap_pool.pop().unwrap_or(CleanHeap {
                    identity: std::ptr::null(),
                    merged: Vec::new(),
                    blocked: Vec::new(),
                    ordered: Vec::new(),
                });
                ch.identity = identity;
                // Reuse pooled Vec capacity; scratch still needed for mark_partial below.
                ch.merged.clear();
                ch.merged.extend_from_slice(&scratch.merged);
                ch.blocked.clear();
                ch.blocked.extend_from_slice(&scratch.blocked);
                ch.ordered.clear();
                ch.ordered.extend_from_slice(&scratch.ordered);
                check.clean_heaps.push(ch);
            }
            // Merge blocked (ordered-only) slots into `scratch.ordered` so spans containing a few
            // `Quick::General`/stalled slots still use `mark_partial` instead of re-scanning every
            // already-mirrored slot in `remirror_tables`.
            let merge_blocked = check.dependencies.is_none() && !scratch.blocked.is_empty();
            if merge_blocked {
                for bad in &scratch.blocked {
                    scratch.ordered.extend(bad.start..bad.end);
                }
                scratch.ordered.sort_unstable();
                scratch.ordered.dedup();
            }
            // Mark partial spans before clean spans so a larger overlapping partial span never
            // cuts out a clean sub-span marked in the same submission.
            if scratch.ordered.is_empty() && scratch.blocked.is_empty() {
                for span in &scratch.merged {
                    let table = (heap.start, identity, span.start, span.end);
                    self.clean_tables.mark(table, mark_deps);
                }
            } else if scratch.ordered.is_empty() {
                for span in &hb.spans {
                    let first = scratch
                        .blocked
                        .partition_point(|bad| bad.end <= span.start);
                    if scratch
                        .blocked
                        .get(first)
                        .is_some_and(|bad| bad.start < span.end)
                    {
                        continue;
                    }
                    let table = (heap.start, identity, span.start, span.end);
                    self.clean_tables.mark(table, mark_deps);
                }
            } else {
                for pass in 0..2 {
                    if pass == 1 && merge_blocked && scratch.ordered.len() <= 64 {
                        // Mark every clean sub-interval around the few blocked/ordered slots so
                        // overlapping draws only scan the exact blocked slot(s) via `gaps`.
                        self.mark_clean_excluding(
                            heap.start, identity, &scratch.merged, &scratch.ordered, mark_deps,
                        );
                        break;
                    }
                    for span in &hb.spans {
                        if !merge_blocked {
                            let first = scratch.blocked.partition_point(|bad| bad.end <= span.start);
                            if scratch.blocked.get(first).is_some_and(|bad| bad.start < span.end) {
                                continue;
                            }
                        }
                        let typed = scratch.ordered.partition_point(|&i| i < span.start)
                            ..scratch.ordered.partition_point(|&i| i < span.end);
                        if pass == 0 && !typed.is_empty() {
                            self.clean_tables
                                .mark_partial((heap.start, identity, span.start, span.end), mark_deps, typed);
                        } else if pass == 1 && typed.is_empty() {
                            self.clean_tables
                                .mark((heap.start, identity, span.start, span.end), mark_deps);
                        }
                    }
                }
            }
            if !scratch.ordered.is_empty() {
                let cap = scratch.ordered.capacity();
                check
                    .ordered
                    .insert(identity, std::mem::take(&mut scratch.ordered));
                scratch.ordered.reserve(cap);
            }
            return_heap_pools(
                &mut hb.spans,
                &mut hb.promote_all_spans,
                &mut hb.promote_slots,
                &mut scratch.span_pools,
                &mut scratch.promote_span_pools,
                &mut scratch.slot_pools,
            );
        }
        if record_clean && !check.clean_heaps.is_empty() {
            if let Some(deps) = clean_mark_deps(dependencies, self.batch_dependencies()) {
                check.batch_deps = Some(deps);
                let inv = self.clean_tables.invalidations();
                check.batch_inv = inv;
                check.mru_inv = inv;
                check.all_clean_fast = batch_all_covered;
            } else {
                check.all_clean_fast = false;
            }
        }
        views.clear();
        self.quick_views.replace(views);
        scratch.heaps_cap = scratch.heaps_cap.max(heaps_seen);
        self.batch_guest_scratch.replace(scratch);
    }

    /// Marks every clean sub-interval of `spans` excluding sorted `excluded` indices so any
    /// overlapping draw's `clean_tables.gaps` visits only the excluded slot(s).
    pub(super) fn mark_clean_excluding(
        &self,
        heap_start: u64,
        identity: *const (),
        spans: &[Range<usize>],
        excluded: &[usize],
        deps: table_clean::Dependencies,
    ) {
        for span in spans {
            let mut cur = span.start;
            let first = excluded.partition_point(|&i| i < span.start);
            for &bad in &excluded[first..] {
                if bad >= span.end { break; }
                if cur < bad { self.clean_tables.mark((heap_start, identity, cur, bad), deps); }
                cur = bad + 1;
            }
            if cur < span.end { self.clean_tables.mark((heap_start, identity, cur, span.end), deps); }
        }
    }

    /// Batches a `HeapKind::Sampler` heap once per submission inside `batch_tables_guest`:
    /// unions all root-table spans, scans once with hoisted borrows, mirrors only changed slots
    /// via `drain_batch_srv`, and certifies clean spans so graphics submissions stay `all_clean_fast`.
    #[allow(clippy::too_many_arguments)]
    fn batch_sampler_heap(
        &self,
        heap: &NativeHeap<B>,
        identity: *const (),
        spans: &mut Vec<Range<usize>>,
        dependencies: table_clean::Dependencies,
        scratch: &mut BatchGuestScratch,
        check: &mut Check,
        record_clean: bool,
        batch_all_covered: &mut bool,
    ) {
        if !self.records_readable(heap) {
            *batch_all_covered = false;
            return;
        }
        scratch.blocked.clear();
        scratch.ordered.clear();
        scratch.drain.clear();
        union_into(spans, &mut scratch.merged);
        scratch.merged.retain_mut(|s| { s.end = s.end.min(heap.count); s.start < s.end });
        if scratch.merged.is_empty() { return; }
        #[cfg(target_os = "macos")]
        let watch_active = if self.heap_write_watch {
            let mut pw = heap.page_watch.borrow_mut();
            let eligible = self.heap_watch_eligible(heap, &mut pw, check.dependencies.is_some());
            if eligible && pw.ensure_registered(heap.start, heap.count, Self::step(heap.kind)) {
                let cur_deps = self.page_clean_deps(dependencies);
                pw.filter_and_arm(&scratch.merged, cur_deps, &mut scratch.dirty_spans);
                true
            } else {
                if !eligible {
                    pw.disarm();
                }
                false
            }
        } else {
            false
        };
        #[cfg(not(target_os = "macos"))]
        let watch_active = false;
        let scan_spans: &[Range<usize>] = if watch_active {
            scratch.dirty_spans.as_slice()
        } else {
            scratch.merged.as_slice()
        };
        #[cfg(target_os = "macos")]
        if self.trace_mirrors && !scan_spans.is_empty() {
            let total_scanned: u64 = scan_spans.iter().map(|s| (s.end - s.start) as u64).sum();
            frame_time::count(Metric::TableScan, 1);
            frame_time::count(Metric::RecordLoads, 1);
            frame_time::count(Metric::TableEntriesScanned, total_scanned);
        }
        let step = Self::step(heap.kind);
        let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG;
        let cz_skip = super::cleared_zero_skip_enabled();
        if !scan_spans.is_empty() {
            let (mirrored, pending) = (heap.mirrored.borrow(), heap.pending_mirror.borrow());
            let (slot_views, cleared_zero) = (heap.slot_has_views.borrow(), heap.cleared_zero.borrow());
            let foreign_miss = self.foreign_miss.borrow();
            let mut resource_versions = None;
            let mut stamps = mirrored.cursor();
            let has_pending = !pending.is_empty();
            for span in scan_spans {
                for index in span.start..span.end {
                    // SAFETY: `records_readable` covers the live heap and `index < heap.count`.
                    let record = unsafe { record_loaded(heap.start + index as u64 * step) };
                    let has_stamp = stamps.get(index);
                    match has_stamp {
                        Some(stamp)
                            if same_record(&stamp.record, &record)
                                && self.stamp_current_with_versions(
                                    stamp, dependencies.memory, dependencies.resources, &mut resource_versions,
                                ) => continue,
                        None if record_is_zero(&record)
                            || super::is_freelist_slot(&record, heap.count) => continue,
                        _ => {}
                    }
                    let non_view = super::record_tag(&record) != view_tag;
                    let slot_has_views = slot_views.get(index >> 6)
                        .is_some_and(|w| w & (1u64 << (index & 63)) != 0);
                    if has_stamp.is_none() && non_view && !slot_has_views {
                        if cz_skip && cleared_zero.get(index >> 6)
                            .is_some_and(|w| w & (1u64 << (index & 63)) != 0)
                        {
                            continue;
                        }
                        if foreign_miss.contains(&record) { continue; }
                    }
                    if has_pending
                        && (super::skip_pending_non_view(
                            &record, has_stamp.is_some(), &pending, index, slot_has_views,
                        ) || pending.get(&index)
                            == Some(&(record, dependencies.memory, dependencies.resources)))
                    {
                        continue;
                    }
                    scratch.drain.push((index, record, false));
                }
            }
        }
        if !scratch.drain.is_empty()
            && self.drain_batch_srv(heap, &scratch.drain, dependencies, &mut scratch.blocked).is_err()
        {
            *batch_all_covered = false;
            return;
        }
        let Some(mark_deps) = clean_mark_deps(dependencies, self.batch_dependencies()) else {
            *batch_all_covered = false;
            return;
        };
        #[cfg(target_os = "macos")]
        if watch_active {
            let post_deps = self.page_clean_deps(mark_deps);
            let mut pw = heap.page_watch.borrow_mut();
            pw.commit_clean(
                post_deps,
                &scratch.blocked,
                &[],
                |range| Self::classify_page_deps(heap, range),
            );
        }
        if !scratch.blocked.is_empty() { *batch_all_covered = false; }
        if record_clean {
            let mut ch = scratch.clean_heap_pool.pop().unwrap_or(CleanHeap {
                identity: std::ptr::null(), merged: Vec::new(), blocked: Vec::new(), ordered: Vec::new(),
            });
            ch.identity = identity;
            ch.merged.clear();
            ch.merged.extend_from_slice(&scratch.merged);
            ch.blocked.clear();
            ch.blocked.extend_from_slice(&scratch.blocked);
            ch.ordered.clear();
            check.clean_heaps.push(ch);
        }
        if scratch.blocked.is_empty() {
            for span in &scratch.merged {
                self.clean_tables.mark((heap.start, identity, span.start, span.end), mark_deps);
            }
        } else {
            for bad in &scratch.blocked { scratch.ordered.extend(bad.start..bad.end); }
            scratch.ordered.sort_unstable();
            scratch.ordered.dedup();
            self.mark_clean_excluding(heap.start, identity, &scratch.merged, &scratch.ordered, mark_deps);
            scratch.ordered.clear();
        }
    }

    /// Ordered `mirror_record_typed` drain; pushes individual slot errors into `blocked` and
    /// fails closed (`Err(())`) if `memory` or `resources` changed (twin creation / pool remap).
    /// Continues mirroring remaining slots at the fresh `resources_epoch` after a twin creation so
    /// subsequent draws do not cascade into repeated per-draw epoch bumps and rescans.
    fn drain_batch_srv(
        &self,
        heap: &NativeHeap<B>,
        slots: &[(usize, [u8; 12], bool)],
        dependencies: table_clean::Dependencies,
        blocked: &mut Vec<Range<usize>>,
    ) -> Result<(), ()> {
        for &(index, record, promote) in slots {
            if self.memory.generation() != dependencies.memory {
                return Err(());
            }
            let res_gen = self.resources_epoch.get();
            match self.mirror_record_typed(
                heap,
                index,
                record,
                dependencies.memory,
                res_gen,
                promote,
            ) {
                Ok(true) => {}
                Ok(false) => {
                    if super::should_skip_pending_mirror(heap, index, &record) {
                        heap.pending_mirror.borrow_mut().remove(&index);
                    } else {
                        heap.pending_mirror.borrow_mut().insert(
                            index,
                            super::pending_state_after_false(record, dependencies.memory, res_gen),
                        );
                    }
                }
                Err(_) => {
                    blocked.push(index..index + 1);
                }
            }
            #[cfg(target_os = "macos")]
            if self.trace_mirrors {
                frame_time::count(Metric::Mirrors, 1);
            }
        }
        if clean_mark_deps(dependencies, self.batch_dependencies()).is_none() {
            return Err(());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_batch_entry(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        kind: Quick,
        deps: table_clean::Dependencies,
        writes: &mut Vec<BufferEntry<Rc<B::Buffer>>>,
        check: &mut Check,
    ) -> bool {
        if self.descriptor_batch == Mode::Check {
            return match kind {
                Quick::Buffer { addr, size, .. } => {
                    let Ok(Some((buffer, address, _))) =
                        self.resolve_pool_followed(addr, u64::from(size))
                    else {
                        return false;
                    };
                    let gpu = self.backend.gpu_address(&buffer, address);
                    check.writes.insert(
                        ((heap as *const NativeHeap<B>).cast(), index),
                        [gpu, 0, u64::from(size)],
                    );
                    true
                }
                Quick::Nothing { words: Some(_), .. } => {
                    !self.cache_mirrors || !self.mirror_cache.borrow().contains_key(&record)
                }
                _ => false,
            };
        }
        if matches!(kind, Quick::Nothing { words: None, .. }) {
            return false;
        }
        let state = (record, deps.memory, deps.resources);
        let Some(Ok(mirrored)) =
            self.mirror_quick_with(heap, index, kind, state, |entry| writes.push(entry))
        else {
            return false;
        };
        if !mirrored {
            if super::should_skip_pending_mirror(heap, index, &record) {
                heap.pending_mirror.borrow_mut().remove(&index);
            } else {
                let pending_val = match kind {
                    Quick::Nothing { kind: reason, .. } => {
                        super::pending_state_for_nothing(record, reason, deps.memory, deps.resources)
                    }
                    _ => state,
                };
                heap.pending_mirror.borrow_mut().insert(index, pending_val);
            }
        }
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            frame_time::count(Metric::Mirrors, 1);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dependency_change_during_ordered_remirror_invalidates_the_comparison() {
        let deps = table_clean::Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let mut check = Check {
            dependencies: Some(deps),
            ..Default::default()
        };
        assert!(check.can_compare(deps, 20));
        for changed in [
            table_clean::Dependencies { memory: 4, ..deps },
            table_clean::Dependencies {
                resources: 5,
                ..deps
            },
            table_clean::Dependencies { spans: 6, ..deps },
        ] {
            assert!(!check.can_compare(changed, 20));
        }
        assert_eq!(check.invalidated, 60);
        assert_eq!(check.results(), (0, 0));
    }

    #[test]
    fn indirect_dispatch_and_draw_participate_in_batch_tables() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        for mode in [Mode::On, Mode::Check] {
            let mut host = NativeHost::new(Recording::default());
            host.guest_mode = PrepMode::Off;
            host.descriptor_batch = mode;
            host.memory.mapped(
                0x7000_0000,
                65536,
                &PoolInfo {
                    id: 1,
                    base: 0x3000_0000,
                    len: 65536,
                    memory_entry: None,
                },
                0,
            );
            let mut slots = [0u32; 8 * 40];
            let heap = host
                .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 40)
                .unwrap();
            for i in 0..40 {
                record(
                    heap.start + i as u64 * 32,
                    View::Constant(0x7000_0000 + i as u64 * 256, 256),
                );
            }

            let mut list = NativeList::default();
            let compute_pso = Rc::new(ComputePso {
                pso: (),
                threads: [1; 3],
                binding: None,
            });
            list.set_compute_pipeline(&compute_pso);
            // ExecuteIndirect dispatch without count buffer (span 0..16)
            list.set_compute_root_table(0, &heap, 0);
            list.dispatch_indirect(0x7000_4000).unwrap();
            // ExecuteIndirect dispatch with count buffer (span 8..24)
            list.set_compute_root_table(0, &heap, 8);
            list.dispatch_indirect_counted(0x7000_4100, 0x7000_4200, 0)
                .unwrap();

            // ExecuteIndirect draw without count buffer (span 16..32) and with count buffer (span 24..40)
            let rt = Rc::new(1usize);
            list.set_render_targets(&[rt], None);
            list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
            list.set_graphics_root_table(0, &heap, 16);
            list.draw_indirect(0x7000_4300, false).unwrap();
            list.set_graphics_root_table(0, &heap, 24);
            list.draw_indirect_counted(0x7000_4400, false, 0x7000_4500, 1)
                .unwrap();

            let _scope = host.clean_tables.begin(true);
            let mut check = host.batch_tables(&[&list]);
            let deps = host.batch_dependencies();
            let id = Rc::as_ptr(&heap).cast();

            if mode == Mode::On {
                for (start, end) in [(0, 16), (8, 24), (16, 32), (24, 40)] {
                    assert!(
                        host.clean_tables
                            .contains((heap.start, id, start, end), deps),
                        "indirect span {start}..{end} must be batched and marked clean"
                    );
                }
                let mirrored = heap.heap.borrow();
                assert_eq!(mirrored.len(), 40);
                for i in 0..40 {
                    assert_eq!(mirrored[&i], (0x3000_0000 + i * 256, 256));
                }
            } else {
                for cmd in &list.cmds {
                    match cmd {
                        Cmd::Dispatch { root, pso, .. } => {
                            check.sync_tables(&host, root, pso.binding.as_ref());
                        }
                        Cmd::Draw { root, binding, .. } => {
                            check.sync_tables(&host, root, binding.as_deref());
                        }
                        _ => unreachable!(),
                    }
                }
                assert_eq!(
                    check.results(),
                    (64, 0),
                    "all 4 indirect 16-slot tables compared cleanly"
                );
            }
        }
    }

    #[test]
    fn pending_typed_batch_ordered_bitset_matches_range_and_metadata() {
        let mut pt = crate::native::list::PendingTyped::new(true);
        for &idx in &[0usize, 1, 63, 64, 65, 127, 128, 255] {
            pt.set(idx, true, idx % 2 == 0);
            assert!(pt.has_slot_metadata(idx));
        }
        let mut drained = Vec::new();
        pt.drain_range(0, 256, &mut drained);
        assert_eq!(drained, vec![0, 1, 63, 64, 65, 127, 128, 255]);
        assert!(pt.is_empty());
        assert!(pt.has_slot_metadata(64));

        let mut ordered = Vec::new();
        pt.batch_ordered_into(63..129, &mut ordered);
        assert_eq!(ordered, vec![63, 64, 65, 127, 128]);

        pt.set(64, false, false);
        assert!(!pt.has_slot_metadata(64));
        ordered.clear();
        pt.batch_ordered_into(63..129, &mut ordered);
        assert_eq!(ordered, vec![63, 65, 127, 128]);
    }

    #[test]
    fn batch_tables_guest_continues_after_stalled_buffer() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        // Stale release generation: forget_released must run before the first Buffer.
        host.release_generation.set(u64::MAX);

        let mut slots = [0u32; 8 * 16];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 16)
            .unwrap();
        // Slot 0: unmapped buffer → stalls `quick_buffer`. Slots 1..15: mapped Constants.
        record(heap.start, View::Constant(0x8000_0000, 256));
        for i in 1..16u64 {
            record(heap.start + i * 32, View::Constant(0x7000_0000 + i * 256, 256));
        }

        let mut list = NativeList::default();
        let compute_pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, 16)],
                ..Binding::default()
            }),
        });
        list.set_compute_pipeline(&compute_pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let _scope = host.clean_tables.begin(true);
        assert!(matches!(host.guest_mode, PrepMode::On));
        assert!(matches!(host.descriptor_batch, Mode::On));
        assert!(matches!(host.quick_run.mode(false), PrepMode::On));
        assert!(host.records_readable(&heap));
        assert!(host.guest_heap(&heap));
        assert!(host.quick_mirrors(&heap));

        let deps = host.batch_dependencies();
        let mut quick = Vec::new();
        let mut cached_hits = Vec::new();
        host.classify_changes_tiled_guest(
            &heap,
            0,
            16,
            deps,
            &mut quick,
            &mut cached_hits,
            None,
            PrepMode::Off,
        );
        assert!(
            quick.iter().any(|(_, _, k)| matches!(k, Quick::Buffer { .. })),
            "expected Buffer classifications, got {} entries",
            quick.len()
        );

        // One stalled Buffer mid-runnable must not poison the rest.
        let runnable: Vec<_> = quick
            .iter()
            .copied()
            .filter(|(_, _, k)| matches!(k, Quick::Buffer { .. }))
            .collect();
        assert!(runnable.len() >= 2);
        // Warm `last_pool` and sync `entry_cache` so mapped Constants hit `quick_buffer`
        // while slot 0 (unmapped) stalls.
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());
        let mem_gen = host.memory.generation();
        host.release_generation.set(mem_gen);
        {
            let mut ec = host.entry_cache.borrow_mut();
            ec.generation = mem_gen;
            ec.freed_views = crate::descriptor::freed_views();
        }
        let views = quick_run::Views::new();
        let mut cursor = 0usize;
        let mut blocked = 0usize;
        let mut mirrored = 0usize;
        while cursor < runnable.len() {
            let done = host.run_quick_batch(
                &heap,
                &runnable[cursor..],
                &cached_hits,
                &views,
                (deps.memory, deps.resources),
                PrepMode::Off,
            );
            mirrored += done;
            cursor += done;
            if cursor < runnable.len() {
                blocked += 1;
                cursor += 1;
            }
        }
        assert_eq!(blocked, 1, "exactly one Buffer should stall");
        assert_eq!(mirrored, runnable.len() - 1);

        let backend = heap.heap.borrow();
        assert!(!backend.contains_key(&0));
        for i in 1..16 {
            assert_eq!(
                backend.get(&i),
                Some(&(0x3000_0000 + i * 256, 256)),
                "slot {i} must still mirror after a single stalled Buffer"
            );
        }
        let _ = slots;
    }

    #[test]
    fn pending_typed_has_any_in_range_across_word_boundaries() {
        let mut pt = crate::native::list::PendingTyped::new(false);
        assert!(!pt.has_any_in_range(0..0));
        assert!(!pt.has_any_in_range(0..64));
        pt.set(0, true, false);
        pt.set(63, true, false);
        pt.set(64, true, false);
        pt.set(127, true, false);
        assert!(pt.has_any_in_range(0..1));
        assert!(pt.has_any_in_range(63..64));
        assert!(pt.has_any_in_range(64..65));
        assert!(pt.has_any_in_range(60..70));
        assert!(pt.has_any_in_range(0..128));
        assert!(!pt.has_any_in_range(1..63));
        assert!(!pt.has_any_in_range(65..127));
        assert!(!pt.has_any_in_range(128..256));
        pt.set(0, false, false);
        pt.set(63, false, false);
        pt.set(64, false, false);
        pt.set(127, false, false);
        assert!(pt.is_empty());
        assert!(!pt.has_any_in_range(0..128));
    }

    #[test]
    fn clean_mru_hits_then_clears_on_deps_bump_or_clear() {
        let deps = table_clean::Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let mut check = Check::default();
        let table = (0x1000, std::ptr::null(), 0usize, 16usize);
        let other = (0x1000, std::ptr::null(), 16usize, 32usize);
        assert!(!check.is_mru_clean(table, deps));
        check.note_clean(table, deps);
        check.note_clean(other, deps);
        assert!(check.is_mru_clean(table, deps));
        assert!(check.is_mru_clean(other, deps));
        let bumped = table_clean::Dependencies {
            memory: 2,
            ..deps
        };
        assert!(!check.is_mru_clean(table, bumped));
        check.note_clean(table, bumped);
        assert!(check.is_mru_clean(table, bumped));
        assert!(!check.is_mru_clean(other, bumped));
        check.clear_clean_mru();
        assert!(!check.is_mru_clean(table, bumped));
        // Mode::Check disables the MRU.
        check.dependencies = Some(deps);
        check.note_clean(table, deps);
        assert!(!check.is_mru_clean(table, deps));
    }

    #[test]
    fn clean_mru_hits_across_eight_alternating_tables_and_invalidates() {
        let deps = table_clean::Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let mut check = Check::default();
        // Eight distinct compute/render roots — full MRU capacity.
        let tables = [
            (0x1000u64, std::ptr::null(), 0usize, 16usize),
            (0x1000, std::ptr::null(), 16, 32),
            (0x2000, std::ptr::null(), 0, 16),
            (0x2000, std::ptr::null(), 16, 32),
            (0x3000, std::ptr::null(), 0, 16),
            (0x3000, std::ptr::null(), 16, 32),
            (0x4000, std::ptr::null(), 0, 16),
            (0x4000, std::ptr::null(), 16, 32),
        ];
        for &t in &tables {
            check.note_clean(t, deps);
        }
        assert_eq!(check.last_clean_n, 8);
        assert!(check.last_clean.iter().all(|e| e.is_some()));
        // Alternating draw/dispatch roots must stay in the 8-entry MRU.
        for _ in 0..3 {
            for &t in &tables {
                assert!(
                    check.is_mru_clean(t, deps),
                    "alternating table must hit MRU without HashMap"
                );
            }
        }
        // Ninth distinct table circularly displaces the oldest; the new one hits.
        let ninth = (0x5000u64, std::ptr::null(), 0usize, 16usize);
        check.note_clean(ninth, deps);
        assert!(check.is_mru_clean(ninth, deps));
        assert!(!check.is_mru_clean(tables[0], deps));
        for &t in &tables[1..] {
            assert!(check.is_mru_clean(t, deps));
        }
        // mru_inv / invalidations() advance clears the MRU (CopyDescriptors/CreateView).
        check.mru_inv = 1;
        check.sync_mru_inv(2);
        assert_eq!(check.mru_inv, 2);
        assert_eq!(check.last_clean_n, 0);
        for &t in &tables {
            assert!(!check.is_mru_clean(t, deps));
        }
        assert!(!check.is_mru_clean(ninth, deps));
        // pool_gen / resources_epoch / spans_made (deps) bump also invalidates.
        check.note_clean(tables[0], deps);
        assert!(check.is_mru_clean(tables[0], deps));
        let bumped = table_clean::Dependencies {
            resources: 9,
            ..deps
        };
        assert!(!check.is_mru_clean(tables[0], bumped));
        check.clear_clean_mru();
        for &t in &tables {
            assert!(!check.is_mru_clean(t, deps));
        }
    }

    #[test]
    fn batch_tables_guest_marks_clean_when_only_spans_made_advances() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let started = table_clean::Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        assert_eq!(clean_mark_deps(started, started), Some(started));
        assert_eq!(
            clean_mark_deps(
                started,
                table_clean::Dependencies {
                    spans: 9,
                    ..started
                }
            ),
            Some(table_clean::Dependencies {
                spans: 9,
                ..started
            })
        );
        assert_eq!(
            clean_mark_deps(
                started,
                table_clean::Dependencies {
                    memory: 4,
                    ..started
                }
            ),
            None
        );
        assert_eq!(
            clean_mark_deps(
                started,
                table_clean::Dependencies {
                    resources: 5,
                    ..started
                }
            ),
            None
        );

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        const N: usize = 4;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        for i in 0..N as u64 {
            record(
                heap.start + i * 32,
                View::Constant(0x7000_0000 + i * 256, 256),
            );
        }

        let mut list = NativeList::default();
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, N)],
                ..Binding::default()
            }),
        });
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let table = (heap.start, Rc::as_ptr(&heap).cast(), 0usize, N);

        // spans_made-only: batch_dependencies (spans_replaced) is stable; clean_mark_deps allows mark.
        let deps_at_start = host.batch_dependencies();
        host.spans_made.set(host.spans_made.get() + 1);
        let after_made = host.batch_dependencies();
        assert_eq!(after_made, deps_at_start, "spans_made-only must not change clean deps");
        assert_eq!(
            clean_mark_deps(deps_at_start, after_made),
            Some(deps_at_start),
            "stable remap gen must still allow clean marks"
        );
        {
            let _scope = host.clean_tables.begin(true);
            host.clean_tables.mark(table, after_made);
            assert!(host.clean_tables.contains(table, after_made));
            host.spans_made.set(host.spans_made.get() + 1);
            assert!(host.clean_tables.contains(table, host.batch_dependencies()));
        }

        heap.heap.borrow_mut().clear();
        heap.mirrored.borrow_mut().clear();
        heap.pending_mirror.borrow_mut().clear();
        for i in 0..N as u64 {
            record(
                heap.start + i * 32,
                View::Constant(0x7000_0000 + i * 256, 256),
            );
        }

        // resources_epoch bump mid-batch: must NOT mark clean.
        let before_res = host.batch_dependencies();
        TEST_BUMP_RESOURCES_BEFORE_MARK.set(true);
        {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list]);
            let after = host.batch_dependencies();
            assert!(after.resources != before_res.resources);
            assert!(
                !host.clean_tables.contains(table, after),
                "resources change must skip clean marks"
            );
            assert!(!host.clean_tables.contains(table, before_res));
        }
        TEST_BUMP_RESOURCES_BEFORE_MARK.set(false);
        let _ = slots;
    }

    #[test]
    fn refresh_spans_and_follow_skip_when_generation_unchanged() {
        use super::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver};

        let host = NativeHost::new(Recording::default());
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let mem_gen = host.memory.generation();
        host.refresh_spans();
        assert_eq!(host.last_refresh_spans.get(), (mem_gen, host.spans_made.get()));
        let last = host.last_refresh_spans.get();
        host.refresh_spans();
        assert_eq!(host.last_refresh_spans.get(), last, "unchanged gen/made must skip");

        host.follow_title_pages();
        let followed = host.followed.get();
        assert_eq!(followed, mem_gen);
        host.follow_title_pages();
        assert_eq!(host.followed.get(), followed);

        // Generation bump must run immediately.
        host.memory.mapped(
            0x7001_0000,
            65536,
            &PoolInfo {
                id: 2,
                base: 0x3001_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let gen2 = host.memory.generation();
        assert_ne!(gen2, mem_gen);
        host.refresh_spans();
        assert_eq!(host.last_refresh_spans.get().0, gen2);
        host.follow_title_pages();
        assert_eq!(host.followed.get(), gen2);
    }

    #[test]
    fn drain_srv_matches_serial_remirror_and_certifies_clean() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};

        const N: usize = 8;
        let mut host = NativeHost::new(Recording::default());
        host.cache_mirrors = true;
        host.table_clean = true;
        host.guest_mode = PrepMode::Off;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        let tex = Rc::new(77usize);
        let key = Rc::as_ptr(&tex) as usize;
        host.register_texture(key, &tex);
        let mut drain = Vec::with_capacity(N);
        for i in 0..N {
            let handle = heap.start + i as u64 * 32;
            if i + 1 == N {
                record(handle, View::Shader(0xDEAD_0040, None));
            } else {
                record(handle, View::Shader(key, None));
            }
            drain.push((i, super::super::record_at(handle), false));
        }

        // Serial remirror_tables General path: ordered mirror_record_typed + pending.
        let deps = host.batch_dependencies();
        let _scope = host.clean_tables.begin(true);
        for &(index, record, promote) in &drain {
            match host.mirror_record_typed(
                &heap,
                index,
                record,
                deps.memory,
                deps.resources,
                promote,
            ) {
                Ok(true) => {}
                Ok(false) => {
                    if record == [0; 12] || super::super::is_freelist_slot(&record, heap.count) {
                        heap.pending_mirror.borrow_mut().remove(&index);
                    } else {
                        heap.pending_mirror.borrow_mut().insert(
                            index,
                            (record, deps.memory, deps.resources),
                        );
                    }
                }
                Err(e) => panic!("serial remirror path failed: {e}"),
            }
        }
        let serial: Vec<_> = (0..N)
            .map(|i| host.backend.argument_words(&heap.heap, i))
            .collect();
        let serial_pending = heap.pending_mirror.borrow().get(&(N - 1)).map(|p| p.0);
        assert_eq!(serial[0], Some([77, 0, u32::MAX as u64]));
        assert!(serial_pending.is_some());

        heap.heap.borrow_mut().clear();
        heap.mirrored.borrow_mut().clear();
        heap.pending_mirror.borrow_mut().clear();
        host.mirror_cache.borrow_mut().clear();

        let mut blocked = Vec::new();
        assert!(
            host.drain_batch_srv(&heap, &drain, deps, &mut blocked).is_ok(),
            "drain_srv must succeed when dependencies stay put"
        );
        assert!(blocked.is_empty());
        for i in 0..N {
            assert_eq!(
                host.backend.argument_words(&heap.heap, i),
                serial[i],
                "slot {i} argument words must match serial remirror_tables"
            );
        }
        assert_eq!(
            heap.pending_mirror.borrow().get(&(N - 1)).map(|p| p.0),
            serial_pending
        );

        let id = Rc::as_ptr(&heap).cast();
        let table = (heap.start, id, 0usize, N);
        host.clean_tables.mark(table, deps);
        assert!(
            host.clean_tables.contains(table, deps),
            "drain_srv path must certify the table clean when deps are unchanged"
        );
        crate::descriptor::forget(key);
        let _ = slots;
    }

    #[test]
    fn batch_tables_guest_table_cmds_matches_unsynced_fallback() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 8;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        for i in 0..N as u64 {
            record(heap.start + i * 32, View::Constant(0x7000_0000 + i * 256, 256));
        }

        let binding = Binding {
            table_entries: vec![(0, N)],
            ..Binding::default()
        };
        let compute_pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding.clone()),
        });

        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&compute_pso);
        // Noise cmds that table_cmds must skip.
        list.barrier();
        list.copy_buffer_region(0x1000, 0x2000, 16);
        list.fill(0x3000, 32, 0xAB);
        // Constants-only dispatch: not in table_cmds.
        list.set_compute_root_constants(0, &[9, 8, 7, 6]);
        list.dispatch(1, 1, 1).unwrap();
        // Table-bearing dispatch: the only span source.
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        assert_eq!(list.table_cmds, vec![4]);
        assert_eq!(list.heap_draw_cmds_synced, list.cmds.len());
        assert!(list.cmds.len() > list.table_cmds.len());

        let snapshot_words = |host: &NativeHost<Recording>, heap: &NativeHeap<Recording>| {
            (0..N)
                .map(|i| host.backend.argument_words(&heap.heap, i))
                .collect::<Vec<_>>()
        };

        // Synced table_cmds path.
        heap.heap.borrow_mut().clear();
        heap.mirrored.borrow_mut().clear();
        heap.pending_mirror.borrow_mut().clear();
        for i in 0..N as u64 {
            record(heap.start + i * 32, View::Constant(0x7000_0000 + i * 256, 256));
        }
        let synced = {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list]);
            snapshot_words(&host, &heap)
        };
        assert!(
            synced.iter().any(|w| w.is_some()),
            "synced path must mirror at least one slot"
        );

        // Fail-closed full cmds walk (desync watermark).
        let mut fallback = list.snapshot();
        fallback.table_cmds.clear();
        fallback.heap_draw_cmds_synced = 0;
        assert_ne!(fallback.heap_draw_cmds_synced, fallback.cmds.len());

        heap.heap.borrow_mut().clear();
        heap.mirrored.borrow_mut().clear();
        heap.pending_mirror.borrow_mut().clear();
        for i in 0..N as u64 {
            record(heap.start + i * 32, View::Constant(0x7000_0000 + i * 256, 256));
        }
        let unsynced = {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&fallback]);
            snapshot_words(&host, &heap)
        };
        assert_eq!(synced, unsynced, "table_cmds walk must match full cmds fallback bit-exact");
        let _ = slots;
    }

    #[test]
    fn batch_tables_guest_promotes_cached_typed_without_blocking() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        host.cache_mirrors = true;
        host.table_clean = true;
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        let mut slots = [0u32; 8 * 4];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 4)
            .unwrap();
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_0000, 0);
        let typed_view = View::Placed(false, res, desc);

        // Seed `c.typed` via ordered mirror + materialize.
        record(heap.start, typed_view.clone());
        assert!(host.mirror(heap.start).unwrap());
        let binding_typed = Binding {
            table_entries: vec![(0, 4)],
            typed_buffers: true,
            ..Binding::default()
        };
        host.materialize_typed_buffers(
            &[Some(Root::Table(heap.clone(), 0))],
            Some(&binding_typed),
            None,
        );
        let typed_after_seed = host.typed_views();
        assert!(
            typed_after_seed >= 1,
            "seed materialize must promote a typed view"
        );
        assert!(
            host.mirror_cache
                .borrow()
                .get(&super::super::record_at(heap.start))
                .is_some_and(|c| c.typed.get().is_some()),
            "seed must populate CachedMirror::typed"
        );

        // Force a fresh guest batch remirror of the same cached record.
        heap.heap.borrow_mut().clear();
        heap.mirrored.borrow_mut().clear();
        heap.typed_pending.borrow_mut().set(0, false, false);
        record(heap.start, typed_view);

        let mut list = NativeList::default();
        let compute_pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding_typed),
        });
        list.set_compute_pipeline(&compute_pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let _scope = host.clean_tables.begin(true);
        let _ = host.batch_tables(&[&list]);

        assert!(
            heap.heap.borrow().contains_key(&0),
            "Cached typed slot must be written directly by run_quick_batch_promoted"
        );
        assert!(
            !heap.typed_pending.borrow().contains(0),
            "direct typed promote must clear typed_pending"
        );
        assert!(
            host.typed_views() > typed_after_seed,
            "direct typed promote must count a typed view write"
        );
        let deps = host.batch_dependencies();
        let id = Rc::as_ptr(&heap).cast();
        assert!(
            host.clean_tables
                .contains((heap.start, id, 0, 4), deps),
            "promoted Cached typed must certify the table clean (not blocked)"
        );
        let _ = slots;
    }

    fn seed_clean_heap_check(
        heap: &Rc<NativeHeap<super::mirror_tests::Recording>>,
        deps: table_clean::Dependencies,
        inv: u64,
        merged: Vec<Range<usize>>,
        blocked: Vec<Range<usize>>,
        ordered: Vec<usize>,
    ) -> Check {
        let mut check = Check::default();
        check.batch_deps = Some(deps);
        check.batch_inv = inv;
        check.mru_inv = inv;
        check.clean_heaps.push(CleanHeap {
            identity: Rc::as_ptr(heap).cast(),
            merged,
            blocked,
            ordered,
        });
        check
    }

    #[test]
    fn try_fast_skip_survives_unrelated_invalidation_via_is_clean() {
        use super::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver};

        let host = NativeHost::new(Recording::default());
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let mut slots = [0u32; 8 * 64];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 64)
            .unwrap();
        let _scope = host.clean_tables.begin(true);
        let deps = host.batch_dependencies();
        let inv = host.clean_tables.invalidations();
        // clean_heaps covers both spans; only 32..48 will be cut by the unrelated invalidate.
        let mut check = seed_clean_heap_check(
            &heap,
            deps,
            inv,
            vec![0..16, 32..48],
            vec![],
            vec![],
        );
        let clean = (heap.start, Rc::as_ptr(&heap).cast(), 0usize, 16usize);
        let dirty = (heap.start, Rc::as_ptr(&heap).cast(), 32usize, 48usize);
        host.clean_tables.mark(clean, deps);
        host.clean_tables.mark(dirty, deps);
        let clean_root = [Some(Root::Table(heap.clone(), 0))];
        let dirty_root = [Some(Root::Table(heap.clone(), 32))];
        assert!(check.try_fast_skip_sync_tables(&host, &clean_root, None));
        assert!(check.try_fast_skip_sync_tables(&host, &dirty_root, None));

        // Unrelated slot invalidation bumps the stamp and cuts only 40..41.
        host.clean_tables.invalidate(heap.start, 40, 41);
        assert_ne!(host.clean_tables.invalidations(), check.batch_inv);
        assert!(
            host.clean_tables.is_clean(clean, deps),
            "unrelated invalidate must leave the other span marked clean"
        );
        assert!(
            !host.clean_tables.is_clean(dirty, deps),
            "invalidated span must no longer be clean"
        );
        assert!(
            check.try_fast_skip_sync_tables(&host, &clean_root, None),
            "still-clean table must fast-skip via is_clean after unrelated inv bump"
        );
        assert!(
            !check.try_fast_skip_sync_tables(&host, &dirty_root, None),
            "invalidated table must fall through to remirror"
        );
        let _ = slots;
    }

    #[test]
    fn try_fast_skip_uses_is_clean_after_blocked_clean_heap() {
        use super::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver};

        let host = NativeHost::new(Recording::default());
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let mut slots = [0u32; 8 * 32];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 32)
            .unwrap();
        let _scope = host.clean_tables.begin(true);
        let deps = host.batch_dependencies();
        let inv = host.clean_tables.invalidations();
        let mut check = seed_clean_heap_check(
            &heap,
            deps,
            inv,
            vec![0..16],
            vec![4..5],
            vec![],
        );
        let root = [Some(Root::Table(heap.clone(), 0))];
        let table = (heap.start, Rc::as_ptr(&heap).cast(), 0usize, 16usize);
        assert!(
            !check.try_fast_skip_sync_tables(&host, &root, None),
            "span overlapping clean_heaps.blocked must not ultra-fast-skip"
        );
        host.clean_tables.mark(table, deps);
        assert!(
            check.try_fast_skip_sync_tables(&host, &root, None),
            "after remirror mark, is_clean must fast-skip the formerly blocked span"
        );
        assert!(
            check.try_fast_skip_sync_tables(&host, &root, None),
            "subsequent call must hit MRU"
        );
        let _ = slots;
    }

    #[test]
    fn clean_heap_fast_skip_ignores_disjoint_blocked_span() {
        use super::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver};

        let host = NativeHost::new(Recording::default());
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let mut slots = [0u32; 8 * 64];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 64)
            .unwrap();
        let _scope = host.clean_tables.begin(true);
        let deps = host.batch_dependencies();
        // Same heap: span 0..16 clean, span 32..48 has a blocked slot — classic GTA VI case.
        let mut check = seed_clean_heap_check(
            &heap,
            deps,
            host.clean_tables.invalidations(),
            vec![0..16, 32..48],
            vec![40..41],
            vec![],
        );
        let clean_root = [Some(Root::Table(heap.clone(), 0))];
        let blocked_root = [Some(Root::Table(heap.clone(), 32))];
        assert!(
            check.try_fast_skip_sync_tables(&host, &clean_root, None),
            "clean span must fast-skip even when a disjoint blocked span shares the heap"
        );
        assert!(
            !check.try_fast_skip_sync_tables(&host, &blocked_root, None),
            "span overlapping blocked must fall through"
        );
        let _ = slots;
    }

    #[test]
    fn try_fast_skip_survives_spans_made_only_bump() {
        use super::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver};

        let host = NativeHost::new(Recording::default());
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let mut slots = [0u32; 8 * 32];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 32)
            .unwrap();
        let _scope = host.clean_tables.begin(true);
        let deps = host.batch_dependencies();
        let inv = host.clean_tables.invalidations();
        let mut check = seed_clean_heap_check(&heap, deps, inv, vec![0..16], vec![], vec![]);
        let root = [Some(Root::Table(heap.clone(), 0))];
        assert!(check.try_fast_skip_sync_tables(&host, &root, None));

        // spans_made-only (new span buffer): deps unchanged; still fast-skip.
        host.spans_made.set(host.spans_made.get() + 1);
        assert_eq!(host.batch_dependencies(), deps, "spans_made-only must not change clean deps");
        assert!(
            check.try_fast_skip_sync_tables(&host, &root, None),
            "spans_made-only bump must not force remirror"
        );
        // MRU: second call with the same root stays a fast skip.
        assert!(check.try_fast_skip_sync_tables(&host, &root, None));

        // resources_epoch advance: fail closed.
        host.resources_epoch
            .set(host.resources_epoch.get().wrapping_add(1));
        assert!(!check.try_fast_skip_sync_tables(&host, &root, None));
        check.batch_deps = Some(host.batch_dependencies());
        assert!(check.try_fast_skip_sync_tables(&host, &root, None));

        // memory.generation advance: fail closed.
        host.memory.mapped(
            0x7001_0000,
            65536,
            &PoolInfo {
                id: 2,
                base: 0x3001_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        assert!(!check.try_fast_skip_sync_tables(&host, &root, None));
        check.batch_deps = Some(host.batch_dependencies());
        assert!(check.try_fast_skip_sync_tables(&host, &root, None));

        // clean_tables.invalidations() bump: fail closed.
        host.clean_tables.invalidate(heap.start, 0, 1);
        assert_ne!(host.clean_tables.invalidations(), check.batch_inv);
        assert!(!check.try_fast_skip_sync_tables(&host, &root, None));
        let _ = slots;
    }

    #[test]
    fn clean_heap_fast_skip_falls_back_on_invalidate_or_deps_change() {
        use super::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver};

        let host = NativeHost::new(Recording::default());
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let mut slots = [0u32; 8 * 32];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 32)
            .unwrap();
        let _scope = host.clean_tables.begin(true);
        let deps = host.batch_dependencies();
        let inv = host.clean_tables.invalidations();
        let mut check = seed_clean_heap_check(&heap, deps, inv, vec![0..16], vec![], vec![]);
        let root = [Some(Root::Table(heap.clone(), 0))];
        assert!(check.try_fast_skip_sync_tables(&host, &root, None));

        // (a) span overlaps a blocked slot
        check.clear_clean_mru();
        check.clean_heaps[0].blocked = vec![4..5];
        assert!(!check.try_fast_skip_sync_tables(&host, &root, None));
        check.clean_heaps[0].blocked.clear();
        assert!(check.try_fast_skip_sync_tables(&host, &root, None));

        // (b) invalidate mid-submission bumps the stamp
        host.clean_tables.invalidate(heap.start, 0, 1);
        assert_ne!(host.clean_tables.invalidations(), inv);
        assert!(!check.try_fast_skip_sync_tables(&host, &root, None));
        check.batch_inv = host.clean_tables.invalidations();
        assert!(check.try_fast_skip_sync_tables(&host, &root, None));

        // (c) resources_epoch or memory.generation change
        host.resources_epoch.set(host.resources_epoch.get().wrapping_add(1));
        assert!(!check.try_fast_skip_sync_tables(&host, &root, None));
        check.batch_deps = Some(host.batch_dependencies());
        assert!(check.try_fast_skip_sync_tables(&host, &root, None));
        host.memory.mapped(
            0x7001_0000,
            65536,
            &PoolInfo {
                id: 2,
                base: 0x3001_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        assert!(!check.try_fast_skip_sync_tables(&host, &root, None));
        let _ = slots;
    }

    #[test]
    fn batch_tables_guest_reuses_scratch_and_promote_all_matches_slots() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 8;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        for i in 0..N as u64 {
            record(heap.start + i * 32, View::Constant(0x7000_0000 + i * 256, 256));
        }

        let binding_all = Binding {
            table_entries: vec![(0, N)],
            typed_buffers: true,
            typed_buf_masks: None,
            ..Binding::default()
        };
        let mut masks = [0u64; 16];
        masks[0] = 0b0011; // slots 0 and 1
        let binding_masked = Binding {
            table_entries: vec![(0, N)],
            typed_buffers: true,
            typed_buf_masks: Some(masks),
            ..Binding::default()
        };
        let pso_all = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding_all),
        });
        let pso_masked = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding_masked),
        });

        let snapshot = |host: &NativeHost<Recording>, heap: &NativeHeap<Recording>| {
            (0..N)
                .map(|i| host.backend.argument_words(&heap.heap, i))
                .collect::<Vec<_>>()
        };
        let reset = |host: &NativeHost<Recording>, heap: &Rc<NativeHeap<Recording>>| {
            heap.heap.borrow_mut().clear();
            heap.mirrored.borrow_mut().clear();
            heap.pending_mirror.borrow_mut().clear();
            *heap.typed_pending.borrow_mut() = Default::default();
            for i in 0..N as u64 {
                record(heap.start + i * 32, View::Constant(0x7000_0000 + i * 256, 256));
            }
            let _ = host;
        };

        // promote_all only.
        let mut list_all = NativeList::default();
        list_all.set_heaps(Some(&heap), None);
        list_all.set_compute_pipeline(&pso_all);
        list_all.set_compute_root_table(0, &heap, 0);
        list_all.dispatch(1, 1, 1).unwrap();
        reset(&host, &heap);
        let words_all = {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list_all]);
            snapshot(&host, &heap)
        };

        // Masked slots then promote_all on the same heap: promote_all must win identically.
        let mut list_mixed = NativeList::default();
        list_mixed.set_heaps(Some(&heap), None);
        list_mixed.set_compute_pipeline(&pso_masked);
        list_mixed.set_compute_root_table(0, &heap, 0);
        list_mixed.dispatch(1, 1, 1).unwrap();
        list_mixed.set_compute_pipeline(&pso_all);
        list_mixed.set_compute_root_table(0, &heap, 0);
        list_mixed.dispatch(1, 1, 1).unwrap();
        reset(&host, &heap);
        let words_mixed = {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list_mixed]);
            snapshot(&host, &heap)
        };
        assert_eq!(
            words_all, words_mixed,
            "promote_all alongside promote_slots must match promote_all-only"
        );

        // Scratch capacity is retained across consecutive submissions.
        let recycle = |host: &NativeHost<Recording>, check: Check| {
            host.batch_check_scratch.replace(check);
        };
        let caps_after_first = {
            let s = host.batch_guest_scratch.borrow();
            assert!(
                !s.span_pools.is_empty(),
                "span pool must hold returned per-heap buffers"
            );
            (
                s.blocked.capacity(),
                s.merged.capacity(),
                s.runnable.capacity(),
                s.span_pools.iter().map(Vec::capacity).sum::<usize>(),
                s.slot_pools.iter().map(Vec::capacity).sum::<usize>(),
            )
        };
        reset(&host, &heap);
        {
            let _scope = host.clean_tables.begin(true);
            // Recycle Check so the next submit can return clean_heaps to the pool (as execute does).
            recycle(&host, host.batch_tables(&[&list_all]));
        }
        assert!(
            !host.batch_check_scratch.borrow().clean_heaps.is_empty(),
            "recycled Check must keep clean_heaps until the next batch_tables"
        );
        reset(&host, &heap);
        {
            let _scope = host.clean_tables.begin(true);
            // Start of batch_tables drains prior clean_heaps into the pool, then pops them back.
            recycle(&host, host.batch_tables(&[&list_all]));
        }
        let caps_after_second = {
            let s = host.batch_guest_scratch.borrow();
            (
                s.blocked.capacity(),
                s.merged.capacity(),
                s.runnable.capacity(),
                s.span_pools.iter().map(Vec::capacity).sum::<usize>(),
                s.slot_pools.iter().map(Vec::capacity).sum::<usize>(),
                s.heaps_cap,
            )
        };
        assert!(
            caps_after_second.0 >= caps_after_first.0
                && caps_after_second.1 >= caps_after_first.1
                && caps_after_second.2 >= caps_after_first.2
                && caps_after_second.3 >= caps_after_first.3
                && caps_after_second.4 >= caps_after_first.4,
            "scratch capacities must not shrink across submissions: {caps_after_first:?} → {caps_after_second:?}"
        );
        assert!(
            caps_after_second.5 >= 1,
            "heaps_cap must remember prior heap count, got {}",
            caps_after_second.5
        );
        // Drain recycled Check into the pool explicitly and confirm shells are reusable.
        {
            let mut check = host.batch_check_scratch.take();
            let mut guest = host.batch_guest_scratch.borrow_mut();
            let before = guest.clean_heap_pool.len();
            check.recycle_into(&mut guest.clean_heap_pool);
            assert!(
                guest.clean_heap_pool.len() > before,
                "recycle_into must return CleanHeap shells to the pool"
            );
            host.batch_check_scratch.replace(check);
        }
        let _ = slots;
    }

    #[test]
    fn union_into_skips_sort_for_few_spans_and_reuses_merged() {
        let mut spans = vec![3..5];
        let mut merged = Vec::with_capacity(4);
        union_into(&mut spans, &mut merged);
        assert_eq!(merged, vec![3..5]);
        let cap = merged.capacity();
        spans = vec![0..2, 2..4, 10..12];
        union_into(&mut spans, &mut merged);
        assert_eq!(merged, vec![0..4, 10..12]);
        assert!(merged.capacity() >= cap, "merged capacity must be reused");
        spans.clear();
        union_into(&mut spans, &mut merged);
        assert!(merged.is_empty());
        assert!(merged.capacity() >= cap);
    }

    #[test]
    fn consecutive_span_and_promote_dedup_preserves_distinct_table_keys() {
        let mut spans = Vec::new();
        for span in [0..8, 0..8, 0..8, 8..16, 8..16, 0..8] {
            if spans.last() != Some(&span) {
                spans.push(span);
            }
        }
        assert_eq!(spans, vec![0..8, 8..16, 0..8]);
        let keys: Vec<_> = spans.iter().map(|s| (s.start, s.end)).collect();
        assert_eq!(keys, vec![(0, 8), (8, 16), (0, 8)]);

        let mut promote = Vec::new();
        for slot_idx in [3usize, 3, 5, 5, 5, 3] {
            if promote.last() != Some(&slot_idx) {
                promote.push(slot_idx);
            }
        }
        assert_eq!(promote, vec![3, 5, 3]);
        let mut sorted = promote.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, vec![3, 5]);

        // Overlapping merge would collapse 0..8 with 4..12 — must not be used on hb.spans.
        let overlapping = [0..8, 4..12];
        let mut exact = Vec::new();
        for span in overlapping {
            if exact.last() != Some(&span) {
                exact.push(span);
            }
        }
        assert_eq!(exact, vec![0..8, 4..12], "distinct ranges stay distinct for clean_tables");
    }

    #[test]
    fn quick_run_nothing_and_cached_transitions_are_bit_exact() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        #[derive(Clone, PartialEq, Eq, Debug)]
        struct SlotSnap {
            words: Option<[u64; 3]>,
            address: [u32; 8],
            stride: [u32; 2],
            mirrored: Option<[u8; 12]>,
            pending: Option<[u8; 12]>,
            cleared_zero: bool,
        }

        let snapshot = |host: &NativeHost<Recording>, heap: &NativeHeap<Recording>, n: usize| {
            let addresses = heap.addresses.borrow();
            let strides = heap.strides.borrow();
            let mirrored = heap.mirrored.borrow();
            let pending = heap.pending_mirror.borrow();
            let views = baremetal_shader::emit::HEAP_VIEWS as usize;
            (0..n)
                .map(|i| {
                    let address = addresses.as_ref().map_or([0; 8], |p| {
                        // SAFETY: Pages::new sized the table for `n` slots.
                        unsafe { p.ptr().cast::<[u32; 8]>().add(i).read() }
                    });
                    let stride = strides.as_ref().map_or([0; 2], |p| {
                        // SAFETY: stride table covers HEAP_VIEWS slots.
                        unsafe {
                            let base = p.ptr().cast::<u32>();
                            [base.add(i).read(), base.add(views + i).read()]
                        }
                    });
                    SlotSnap {
                        words: host.backend.argument_words(&heap.heap, i),
                        address,
                        stride,
                        mirrored: mirrored.get(&i).map(|s| s.record),
                        pending: pending.get(&i).map(|p| p.0),
                        cleared_zero: heap.is_cleared_zero(i),
                    }
                })
                .collect::<Vec<_>>()
        };

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        const N: usize = 8;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        *heap.addresses.borrow_mut() =
            Some(Rc::new(Pages::new(&host.backend, N * 32).unwrap()));
        *heap.strides.borrow_mut() = Some(Rc::new(Pages::new(
            &host.backend,
            baremetal_shader::emit::HEAP_VIEWS as usize * 8,
        )
        .unwrap()));

        // Seed: slots 0..3 Constants (become Cached), 4..5 foreign, 6 empty, 7 Constant.
        for i in 0..4u64 {
            record(heap.start + i * 32, View::Constant(0x7000_0000 + i * 256, 256));
        }
        slots[4 * 8] = 0xDEAD_0001;
        slots[5 * 8] = 0xDEAD_0002;
        // slot 6 stays zero / empty
        record(heap.start + 7 * 32, View::Constant(0x7000_0000 + 7 * 256, 256));
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());

        let binding = Binding {
            table_entries: vec![(0, N)],
            ..Binding::default()
        };
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding),
        });
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        // Pass 1: establish mirrored + pending + cleared_zero.
        {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list]);
        }
        let after_first = snapshot(&host, &heap, N);
        assert!(after_first[0].mirrored.is_some(), "cached constant must stamp");
        assert!(after_first[4].pending.is_some() || after_first[4].cleared_zero);
        assert!(after_first[6].cleared_zero, "empty must set cleared_zero");
        assert_eq!(after_first[4].address, [0; 8]);
        assert_eq!(after_first[4].stride, [0; 2]);

        // Pass 2: foreign record change + empty stays empty — already_zeroed must skip table stores
        // with bit-exact parity on words/addresses/strides/cleared_zero.
        slots[4 * 8] = 0xCAFE_0001;
        slots[5 * 8] = 0xCAFE_0002;
        {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list]);
        }
        let after_second = snapshot(&host, &heap, N);
        for i in [4usize, 5, 6] {
            assert_eq!(after_second[i].words, after_first[i].words, "slot {i} argument words");
            assert_eq!(after_second[i].address, [0; 8], "slot {i} addresses stay zero");
            assert_eq!(after_second[i].stride, [0; 2], "slot {i} strides stay zero");
            assert!(after_second[i].cleared_zero, "slot {i} cleared_zero");
            assert!(after_second[i].mirrored.is_none(), "slot {i} no stamp");
        }
        // Cached constants stay stamped with identical argument words.
        for i in [0usize, 1, 2, 3, 7] {
            assert_eq!(after_second[i].words, after_first[i].words, "cached slot {i} words");
            assert_eq!(after_second[i].address, after_first[i].address, "cached slot {i} addr");
            assert_eq!(after_second[i].stride, after_first[i].stride, "cached slot {i} stride");
            assert!(after_second[i].mirrored.is_some(), "cached slot {i} stamp");
            assert!(!after_second[i].cleared_zero, "cached slot {i} cleared_zero clear");
        }

        // Pass 3: Cached → Nothing (overwrite constant with foreign) then Nothing → Cached.
        slots[0 * 8..0 * 8 + 8].fill(0);
        slots[0 * 8] = 0xF00D_0001;
        {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list]);
        }
        let after_foreign = snapshot(&host, &heap, N);
        assert!(after_foreign[0].mirrored.is_none());
        assert!(after_foreign[0].cleared_zero);
        assert_eq!(after_foreign[0].address, [0; 8]);
        assert_eq!(after_foreign[0].stride, [0; 2]);

        record(heap.start, View::Constant(0x7000_0000, 256));
        {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list]);
        }
        let after_restore = snapshot(&host, &heap, N);
        assert!(after_restore[0].mirrored.is_some());
        assert!(!after_restore[0].cleared_zero);
        assert_eq!(after_restore[0].words, after_first[0].words);
        assert_eq!(after_restore[0].address, after_first[0].address);
        assert_eq!(after_restore[0].stride, after_first[0].stride);
        assert!(after_restore[0].pending.is_none());
        let _ = slots;
    }

    #[test]
    fn all_clean_fast_skips_covered_and_fails_closed() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        const N: usize = 16;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        for i in 0..N as u64 {
            record(
                heap.start + i * 32,
                View::Constant(0x7000_0000 + i * 256, 256),
            );
        }
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());

        let mut list = NativeList::default();
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, N)],
                ..Binding::default()
            }),
        });
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let _scope = host.clean_tables.begin(true);
        let mut check = host.batch_tables(&[&list]);
        assert!(
            check.all_clean_fast,
            "fully settled guest batch must set all_clean_fast"
        );
        assert!(check.batch_deps.is_some());
        assert_eq!(check.clean_heaps.len(), 1);
        assert!(check.clean_heaps[0].blocked.is_empty());
        assert!(check.clean_heaps[0].ordered.is_empty());

        let covered = [Some(Root::Table(heap.clone(), 0))];
        assert!(
            check.try_fast_skip_sync_tables(&host, &covered, pso.binding.as_ref()),
            "covered span must all_clean_fast-skip"
        );

        // Seeded uncovered span on an unmarked heap: outside merged → fail closed.
        let mut other_slots = [0u32; 8 * N];
        let other = host
            .heap(HeapKind::Resource, other_slots.as_mut_ptr() as u64, N)
            .unwrap();
        let mut uncovered = seed_clean_heap_check(
            &other,
            host.batch_dependencies(),
            host.clean_tables.invalidations(),
            vec![0..8],
            vec![],
            vec![],
        );
        uncovered.all_clean_fast = true;
        let outside = [Some(Root::Table(other.clone(), 0))];
        assert!(
            !uncovered.try_fast_skip_sync_tables(&host, &outside, pso.binding.as_ref()),
            "span outside merged must not all_clean_fast-skip"
        );

        // Invalidation bumps stamp → fail closed (inv_ok false).
        host.clean_tables.invalidate(heap.start, 0, 1);
        assert!(
            !check.try_fast_skip_sync_tables(&host, &covered, pso.binding.as_ref()),
            "invalidation must disable all_clean_fast path"
        );

        // Blocked slot: real guest batch must clear all_clean_fast.
        let mut blocked_slots = [0u32; 8 * N];
        let blocked_heap = host
            .heap(
                HeapKind::Resource,
                blocked_slots.as_mut_ptr() as u64,
                N,
            )
            .unwrap();
        for i in 0..N as u64 {
            let addr = if i == 5 {
                0x8000_0000
            } else {
                0x7000_0000 + i * 256
            };
            record(blocked_heap.start + i * 32, View::Constant(addr, 256));
        }
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());
        let mut blocked_list = NativeList::default();
        blocked_list.set_heaps(Some(&blocked_heap), None);
        blocked_list.set_compute_pipeline(&pso);
        blocked_list.set_compute_root_table(0, &blocked_heap, 0);
        blocked_list.dispatch(1, 1, 1).unwrap();
        let blocked_check = host.batch_tables(&[&blocked_list]);
        assert!(
            !blocked_check.all_clean_fast,
            "blocked slot must clear all_clean_fast"
        );
        let _ = slots;
        let _ = other_slots;
        let _ = blocked_slots;
    }

    #[test]
    fn batch_tables_guest_blocked_span_marks_partial_only_for_blocked_slots() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        const N: usize = 16;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        // Slot 5 is an unmapped buffer (stalls quick_buffer -> lands in `blocked`).
        // All other 15 slots are mapped Constants mirrored by batch_tables_guest.
        for i in 0..N as u64 {
            let addr = if i == 5 { 0x8000_0000 } else { 0x7000_0000 + i * 256 };
            record(heap.start + i * 32, View::Constant(addr, 256));
        }
        // Prime last_pool so quick_buffer handles slots != 5 and stalls on slot 5.
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());

        let mut list = NativeList::default();
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, N)],
                ..Binding::default()
            }),
        });
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let _scope = host.clean_tables.begin(true);
        let deps = host.batch_dependencies();
        let check = host.batch_tables(&[&list]);
        let table = (heap.start, Rc::as_ptr(&heap).cast(), 0, N);
        assert!(
            !host.clean_tables.is_clean(table, deps),
            "span with blocked slot must not be marked fully clean"
        );
        let ordered = host
            .clean_tables
            .ordered_slots(table, deps)
            .expect("blocked span must be marked partial with only the blocked slot");
        assert_eq!(
            check.ordered_slots(table.1, ordered),
            &[5],
            "only the single blocked slot should remain for ordered remirror_tables"
        );
        let _ = slots;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn batch_tables_guest_pre_materializes_pending_typed_slots_and_clears_needs_typed() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::Off);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 4;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc0 = [0u32; 16];
        (desc0[0], desc0[1], desc0[6]) = (2, 1, 8);
        (desc0[10], desc0[11]) = (0x7000_0000, 0);
        let mut desc2 = desc0;
        desc2[10] = 0x7000_0400;

        // Pre-mirror slots 0 and 2 from an earlier submission so both stay unchanged in `typed_pending`.
        record(heap.start, View::Placed(false, res, desc0));
        record(heap.start + 64, View::Placed(false, res, desc2));
        assert!(host.mirror(heap.start).unwrap());
        assert!(host.mirror(heap.start + 64).unwrap());
        assert!(heap.typed_pending.borrow().contains(0));
        assert!(heap.typed_pending.borrow().contains(2));

        let mut masks = [0u64; 16];
        masks[0] = 1u64 << 0; // only slot 0 selected by shader
        let binding_masked = Binding {
            table_entries: vec![(0, N)],
            typed_buffers: true,
            typed_buf_masks: Some(masks),
            ..Binding::default()
        };
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding_masked.clone()),
        });
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let typed_before = host.typed_views();
        let _scope = host.clean_tables.begin(true);
        let _ = host.batch_tables(&[&list]);

        assert!(
            !heap.typed_pending.borrow().contains(0),
            "batch_tables_guest must pre-materialize selected pending slot 0"
        );
        assert!(
            heap.typed_pending.borrow().contains(2),
            "unselected pending slot 2 must remain unmaterialized"
        );
        assert!(
            host.typed_views() > typed_before,
            "pre-materialization must promote slot 0's typed view"
        );
        let root = [Some(Root::Table(heap.clone(), 0))];
        assert!(
            !NativeHost::<Recording>::needs_typed_materialize(&root, Some(&binding_masked), None),
            "per-draw needs_typed_materialize must now short-circuit in O(1)"
        );
        let _ = slots;
    }

    #[test]
    fn batch_tables_guest_fast_on_promotes_batch_ordered_slots_without_ordered_fallback() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        host.cache_mirrors = true;
        host.table_clean = true;
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        let mut slots = [0u32; 8 * 4];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 4)
            .unwrap();
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_0000, 0);
        let typed_view = View::Placed(false, res, desc);

        // Seed `c.typed` and leave `batch_ordered[0]` set while `typed_count == 0`.
        record(heap.start, typed_view.clone());
        assert!(host.mirror(heap.start).unwrap());
        let binding_typed = Binding {
            table_entries: vec![(0, 4)],
            typed_buffers: true,
            ..Binding::default()
        };
        host.materialize_typed_buffers(&[Some(Root::Table(heap.clone(), 0))], Some(&binding_typed), None);
        assert!(heap.typed_pending.borrow().is_empty());
        assert!(heap.typed_pending.borrow().has_slot_metadata(0), "batch_ordered[0] must remain set");

        // Rewrite slot 0 with a non-typed constant buffer and run `batch_tables_guest` under `fast == On`.
        heap.heap.borrow_mut().clear();
        record(heap.start, View::Constant(0x7000_0200, 256));

        let mut list = NativeList::default();
        let compute_pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding_typed),
        });
        list.set_compute_pipeline(&compute_pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let _scope = host.clean_tables.begin(true);
        let check = host.batch_tables(&[&list]);

        assert!(
            heap.heap.borrow().contains_key(&0),
            "batch_tables_guest under fast==On must handle previously batch_ordered slot 0"
        );
        assert!(
            !heap.typed_pending.borrow().has_slot_metadata(0),
            "overwriting slot 0 with Quick::Buffer must clear stale batch_ordered"
        );
        assert!(
            check.all_clean_fast,
            "fast==On must certify all_clean_fast without falling back via scratch.ordered"
        );
        let _ = slots;
    }

    #[test]
    fn batch_drain_srv_defaults_on_and_zero_opts_out() {
        use std::ffi::OsStr;
        assert!(batch_drain_srv_for(None), "unset must default ON");
        assert!(batch_drain_srv_for(Some(OsStr::new("1"))), "1 must be ON");
        assert!(!batch_drain_srv_for(Some(OsStr::new("0"))), "0 must opt out");
    }

    #[test]
    fn drain_batch_srv_isolates_single_slot_error_into_blocked_and_fails_closed_on_dep_change() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let host = NativeHost::new(Recording::default());
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None },
            0,
        );
        let mut slots = [0u32; 8 * 4];
        let heap = host.heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 4).unwrap();
        // Slot 0: unmapped buffer -> mirror_record_typed returns Err (real production error).
        // Slot 1: mapped buffer -> mirror_record_typed succeeds cleanly.
        record(heap.start, View::Constant(0x8000_0000, 256));
        record(heap.start + 32, View::Constant(0x7000_0200, 256));
        let rec0 = super::super::record_at(heap.start);
        let rec1 = super::super::record_at(heap.start + 32);

        let deps = host.batch_dependencies();
        let mut blocked = Vec::new();
        assert!(
            host.drain_batch_srv(&heap, &[(0, rec0, false), (1, rec1, false)], deps, &mut blocked).is_ok(),
            "single slot Err must isolate into blocked instead of aborting whole heap"
        );
        assert_eq!(blocked, vec![0..1], "only failing slot 0 must be blocked");
        assert!(heap.heap.borrow().contains_key(&1), "sibling slot 1 must still be mirrored");

        // Fail closed when batch dependencies change (e.g. pool remap / twin creation).
        let stale_deps = table_clean::Dependencies {
            memory: deps.memory.wrapping_sub(1),
            ..deps
        };
        let mut blocked2 = Vec::new();
        assert!(
            host.drain_batch_srv(&heap, &[(1, rec1, false)], stale_deps, &mut blocked2).is_err(),
            "dependency mismatch must fail closed with Err(())"
        );
        let _ = slots;
    }

    #[test]
    fn batch_tables_guest_marks_merged_spans_clean_covering_all_overlapping_subspans() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None },
            0,
        );
        host.release_generation.set(host.memory.generation());

        const N: usize = 32;
        let mut slots = [0u32; 8 * N];
        let heap = host.heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N).unwrap();
        for i in 0..N as u64 {
            record(heap.start + i * 32, View::Constant(0x7000_0000 + i * 256, 256));
        }
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());

        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, 8)],
                ..Binding::default()
            }),
        });
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        // 8 overlapping/adjacent 8-slot sub-spans across 0..24 that merge into one 0..24 span.
        for start in [0usize, 2, 4, 8, 10, 12, 14, 16] {
            list.set_compute_root_table(0, &heap, start);
            list.dispatch(1, 1, 1).unwrap();
        }

        let _scope = host.clean_tables.begin(true);
        let deps = host.batch_dependencies();
        let check = host.batch_tables(&[&list]);
        assert!(check.all_clean_fast);
        let id = Rc::as_ptr(&heap).cast();
        // Every original overlapping sub-span AND the merged 0..24 span must be clean.
        assert!(host.clean_tables.is_clean((heap.start, id, 0, 24), deps));
        for start in [0usize, 2, 4, 8, 10, 12, 14, 16] {
            assert!(
                host.clean_tables.is_clean((heap.start, id, start, start + 8), deps),
                "sub-span {start}..{} must be covered by merged clean mark",
                start + 8
            );
        }
        let _ = slots;
    }

    #[test]
    fn unmasked_bounded_table_typed_buffers_promotes_only_its_span_not_whole_heap() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        // Predicate sanity: bounded spans + masked slots match only their union.
        let spans = [0..16, 24..32];
        let slots_list = [20, 40];
        let pred = PromoteTyped {
            promote_all: false,
            spans: &spans,
            slots: &slots_list,
        };
        assert!(pred.wants(0));
        assert!(pred.wants(15));
        assert!(!pred.wants(16));
        assert!(pred.wants(20));
        assert!(pred.wants(24));
        assert!(!pred.wants(32));
        assert!(pred.wants(40));
        assert!(!pred.wants(41));

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        host.cache_mirrors = true;
        host.table_clean = true;
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );

        const N: usize = 64;
        let mut slots = [0u32; 8 * N];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, N)
            .unwrap();
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc0 = [0u32; 16];
        (desc0[0], desc0[1], desc0[6]) = (2, 1, 8);
        (desc0[10], desc0[11]) = (0x7000_0000, 0);
        let mut desc40 = desc0;
        desc40[10] = 0x7000_0400;

        // Pre-mirror typed-pending slots 0 (in bounded span 0..16) and 40 (in non-typed span 32..48).
        record(heap.start, View::Placed(false, res, desc0));
        record(heap.start + 40 * 32, View::Placed(false, res, desc40));
        assert!(host.mirror(heap.start).unwrap());
        assert!(host.mirror(heap.start + 40 * 32).unwrap());
        assert!(heap.typed_pending.borrow().contains(0));
        assert!(heap.typed_pending.borrow().contains(40));

        let binding_typed_bounded = Binding {
            table_entries: vec![(0, 16)],
            typed_buffers: true,
            typed_buf_masks: None,
            heap_typed_buffers: false,
            ..Binding::default()
        };
        let binding_plain = Binding {
            table_entries: vec![(0, 16)],
            typed_buffers: false,
            ..Binding::default()
        };
        let pso_typed_bounded = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding_typed_bounded),
        });
        let pso_plain = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding_plain),
        });

        let mut list_bounded = NativeList::default();
        list_bounded.set_heaps(Some(&heap), None);
        list_bounded.set_compute_pipeline(&pso_typed_bounded);
        list_bounded.set_compute_root_table(0, &heap, 0);
        list_bounded.dispatch(1, 1, 1).unwrap();
        list_bounded.set_compute_pipeline(&pso_plain);
        list_bounded.set_compute_root_table(0, &heap, 32);
        list_bounded.dispatch(1, 1, 1).unwrap();

        let typed_before = host.typed_views();
        {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list_bounded]);
        }
        assert!(
            !heap.typed_pending.borrow().contains(0),
            "bounded unmasked typed table 0..16 must promote slot 0 inside its span"
        );
        assert!(
            heap.typed_pending.borrow().contains(40),
            "bounded unmasked typed table 0..16 must NOT promote slot 40 in unrelated span 32..48"
        );
        assert!(
            host.typed_views() > typed_before,
            "slot 0 inside bounded typed span must materialize a typed view"
        );

        // Negative control: `heap_typed_buffers == true` (bindless typed heap access) still flips
        // `promote_all = true` fail-closed and promotes slot 40 across the whole merged heap.
        let binding_heap_typed = Binding {
            table_entries: vec![(0, 16)],
            typed_buffers: true,
            typed_buf_masks: None,
            heap_typed_buffers: true,
            ..Binding::default()
        };
        let pso_heap_typed = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding_heap_typed),
        });
        let mut list_heap_typed = NativeList::default();
        list_heap_typed.set_heaps(Some(&heap), None);
        list_heap_typed.set_compute_pipeline(&pso_heap_typed);
        list_heap_typed.set_compute_root_table(0, &heap, 0);
        list_heap_typed.dispatch(1, 1, 1).unwrap();
        list_heap_typed.set_compute_pipeline(&pso_plain);
        list_heap_typed.set_compute_root_table(0, &heap, 32);
        list_heap_typed.dispatch(1, 1, 1).unwrap();

        {
            let _scope = host.clean_tables.begin(true);
            let _ = host.batch_tables(&[&list_heap_typed]);
        }
        assert!(
            !heap.typed_pending.borrow().contains(40),
            "heap_typed_buffers == true must still set promote_all = true and promote slot 40"
        );
        let _ = slots;
    }

    #[test]
    fn overlapping_partial_and_clean_spans_preserve_clean_subspan() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let mut host = NativeHost::new(Recording::default());
        host.descriptor_batch = Mode::On;
        host.guest_mode = PrepMode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        let mut backing = vec![0u8; 65536];
        host.memory.mapped(
            0x7100_0000,
            backing.len(),
            &PoolInfo {
                id: 1,
                base: backing.as_mut_ptr() as usize,
                len: backing.len(),
                memory_entry: None,
            },
            0,
        );
        host.refresh_spans();
        let mut slots = [0u32; 8 * 32];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 32)
            .unwrap();
        heap.records.set(crate::native::list::Records::Owned);

        // Slot 0: constant buffer with warmed pool cache (settled by batch, so 0..16 is clean).
        // Slot 24: unmapped buffer (stalls into blocked/ordered in 0..32, NOT in 0..16).
        record(heap.start, View::Constant(0x7100_0000, 256));
        assert_eq!(host.mirror(heap.start), Ok(true));
        record(heap.start + 32, View::Constant(0x7100_0100, 256));
        record(heap.start + 24 * 32, View::Constant(0x8000_0000, 256));

        // Dispatch 1 binds clean span 0..16; Dispatch 2 binds larger overlapping span 0..32 (blocked at 24).
        let pso_small = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding { table_entries: vec![(0, 16)], ..Binding::default() }),
        });
        let pso_large = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding { table_entries: vec![(0, 32)], ..Binding::default() }),
        });
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso_small);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        list.set_compute_pipeline(&pso_large);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let _scope = host.clean_tables.begin(true);
        let _check = host.batch_tables(&[&list]);
        let deps = host.batch_dependencies();
        let id = Rc::as_ptr(&heap).cast::<()>();
        // Clean sub-range 2..10 inside 0..16 must remain clean even though 0..32 was marked partial!
        assert!(
            host.clean_tables.is_clean((heap.start, id, 2, 10), deps),
            "overlapping mark_partial(0..32) must not cut clean sub-range 0..16"
        );
        assert!(
            !host.clean_tables.is_clean((heap.start, id, 0, 32), deps),
            "0..32 with blocked slot 24 must stay partial"
        );
        assert!(
            host.clean_tables
                .ordered_slots((heap.start, id, 0, 32), deps)
                .is_some(),
            "0..32 must retain its ordered_slots range for slot 24"
        );

        let _ = (slots, backing);
    }

    #[test]
    fn batch_tables_guest_batches_sampler_heap_and_keeps_all_clean_fast() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.release_generation.set(host.memory.generation());

        let mut res_slots = [0u32; 8 * 16];
        let res_heap = host
            .heap(HeapKind::Resource, res_slots.as_mut_ptr() as u64, 16)
            .unwrap();
        res_heap.records.set(crate::native::list::Records::Owned);
        let mut samp_slots = [0u32; 4 * 16];
        let samp_heap = host
            .heap(HeapKind::Sampler, samp_slots.as_mut_ptr() as u64, 16)
            .unwrap();
        samp_heap.records.set(crate::native::list::Records::Owned);

        record(res_heap.start, View::Constant(0x7000_0000, 256));
        assert!(host.resolve_pool_cached(0x7000_0000, 256).unwrap().is_some());
        let samp_desc = [0u32; 13];
        for i in 0..8u64 {
            record(samp_heap.start + i * 16, View::Sampler(samp_desc));
        }

        let binding = Binding {
            table_entries: vec![(0, 8), (1, 8)],
            ..Binding::default()
        };
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding.clone()),
        });
        let mut list = NativeList::default();
        list.set_heaps(Some(&res_heap), Some(&samp_heap));
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &res_heap, 0);
        list.set_compute_root_table(1, &samp_heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        list.set_compute_root_table(1, &samp_heap, 4);
        list.dispatch(1, 1, 1).unwrap();

        let _scope = host.clean_tables.begin(true);
        let mut check = host.batch_tables(&[&list]);
        let deps = host.batch_dependencies();
        assert!(
            check.all_clean_fast,
            "Resource + Sampler submission must stay all_clean_fast"
        );
        assert_eq!(check.clean_heaps.len(), 2);
        let res_id = Rc::as_ptr(&res_heap).cast::<()>();
        let samp_id = Rc::as_ptr(&samp_heap).cast::<()>();
        assert!(host.clean_tables.is_clean((res_heap.start, res_id, 0, 8), deps));
        assert!(host.clean_tables.is_clean((samp_heap.start, samp_id, 0, 12), deps));
        assert!(samp_heap.mirrored.borrow().contains_key(&0));
        assert!(samp_heap.mirrored.borrow().contains_key(&7));
        assert!(!samp_heap.is_cleared_zero(0));

        let root = [
            Some(Root::Table(res_heap.clone(), 0)),
            Some(Root::Table(samp_heap.clone(), 0)),
        ];
        assert!(
            check.try_fast_skip_sync_tables(&host, &root, Some(&binding)),
            "2-heap Resource+Sampler root must fast-skip without remirror_tables_with_batch"
        );

        // Fail closed on resources_epoch bump.
        host.resources_epoch.set(host.resources_epoch.get() + 1);
        assert!(!check.try_fast_skip_sync_tables(&host, &root, Some(&binding)));

        // Overwrite sampler slot 0 with foreign bytes on next submission: clears stamp & sets cleared_zero.
        drop(_scope);
        samp_slots[0] = 0xDEAD_BEEF;
        let _scope2 = host.clean_tables.begin(true);
        let check2 = host.batch_tables(&[&list]);
        assert!(check2.all_clean_fast);
        assert!(!samp_heap.mirrored.borrow().contains_key(&0));
        assert!(samp_heap.is_cleared_zero(0));
        let _ = (res_slots, samp_slots);
    }

    #[test]
    fn batch_and_remirror_mark_clean_subintervals_around_blocked_slot() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7100_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3100_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.refresh_spans();
        host.release_generation.set(host.memory.generation());

        let mut slots = [0u32; 8 * 32];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 32)
            .unwrap();
        heap.records.set(crate::native::list::Records::Owned);
        record(heap.start, View::Constant(0x7100_0000, 256));
        assert!(host.resolve_pool_cached(0x7100_0000, 256).unwrap().is_some());
        record(heap.start + 32, View::Constant(0x7100_0100, 256));
        record(heap.start + 24 * 32, View::Constant(0x8000_0000, 256)); // unmapped -> blocked
        record(heap.start + 28 * 32, View::Constant(0x7100_0200, 256));

        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, 32)],
                ..Binding::default()
            }),
        });
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        let _scope = host.clean_tables.begin(true);
        let _check = host.batch_tables(&[&list]);
        let deps = host.batch_dependencies();
        let id = Rc::as_ptr(&heap).cast::<()>();
        assert!(host.clean_tables.is_clean((heap.start, id, 0, 24), deps));
        assert!(host.clean_tables.is_clean((heap.start, id, 25, 32), deps));
        assert!(!host.clean_tables.is_clean((heap.start, id, 0, 32), deps));
        assert_eq!(
            host.clean_tables.gaps((heap.start, id, 0, 32), deps),
            vec![(24, 25)],
            "partial table gaps must shrink to only the blocked slot"
        );
        assert_eq!(
            host.clean_tables.gaps((heap.start, id, 8, 30), deps),
            vec![(24, 25)],
            "overlapping non-keyed span must also scan only the blocked slot"
        );

        // Also verify direct remirror_tables marks clean sub-intervals around failed slots.
        drop(_scope);
        let _scope2 = host.clean_tables.begin(true);
        host.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], pso.binding.as_ref());
        let deps2 = host.batch_dependencies();
        assert!(host.clean_tables.is_clean((heap.start, id, 0, 24), deps2));
        assert!(host.clean_tables.is_clean((heap.start, id, 25, 32), deps2));
        assert!(!host.clean_tables.is_clean((heap.start, id, 0, 32), deps2));
        assert_eq!(
            host.clean_tables.gaps((heap.start, id, 0, 32), deps2),
            vec![(24, 25)]
        );

        // Mapping slot 24's VA advances pool_gen and invalidates earlier clean sub-intervals.
        host.memory.mapped(
            0x8000_0000,
            65536,
            &PoolInfo {
                id: 2,
                base: 0x3200_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let deps3 = host.batch_dependencies();
        assert!(!host.clean_tables.is_clean((heap.start, id, 0, 24), deps3));
        let _ = slots;
    }

    #[test]
    fn batch_tables_guest_warms_cold_last_pool_and_preserves_caches_across_selective_remap() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use mirror_cache::PrepMode;

        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::On;
        host.descriptor_batch = Mode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.follow_pool_views = true;
        host.memory.mapped(
            0x7200_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3300_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.refresh_spans();
        host.release_generation.set(host.memory.generation());

        let mut slots = [0u32; 8 * 16];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 16)
            .unwrap();
        heap.records.set(crate::native::list::Records::Owned);
        for i in 0..8u64 {
            record(heap.start + i * 32, View::Constant(0x7200_0000 + i * 256, 256));
        }

        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, 8)],
                ..Binding::default()
            }),
        });
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        // `last_pool` is completely cold (never warmed): `batch_tables` must warm it on slot 0
        // and mirror all 8 slots without marking anything blocked or losing `all_clean_fast`.
        assert_eq!(host.last_pool.borrow().generation, u64::MAX);
        {
            let _scope = host.clean_tables.begin(true);
            let check = host.batch_tables(&[&list]);
            assert!(
                check.all_clean_fast,
                "cold last_pool mapped buffers must warm and keep all_clean_fast"
            );
            let deps = host.batch_dependencies();
            let id = Rc::as_ptr(&heap).cast::<()>();
            assert!(host.clean_tables.is_clean((heap.start, id, 0, 8), deps));
        }
        assert_eq!(host.last_pool.borrow().generation, host.memory.generation());
        assert!(
            !host.entry_cache.borrow().map.is_empty(),
            "warming cold last_pool should populate entry_cache"
        );

        // Selective remap of an UNRELATED address range: `batch_tables` must run `refresh_spans()`
        // BEFORE checking `entry_cache`, selectively keeping both `last_pool` and `entry_cache`.
        let entries_before = host.entry_cache.borrow().map.len();
        host.memory.mapped(
            0x7900_0000,
            65536,
            &PoolInfo {
                id: 2,
                base: 0x3900_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let gen_after = host.memory.generation();
        {
            let _scope = host.clean_tables.begin(true);
            let check = host.batch_tables(&[&list]);
            assert!(check.all_clean_fast);
        }
        assert_eq!(
            host.last_pool.borrow().generation,
            gen_after,
            "unrelated selective remap must carry forward last_pool"
        );
        assert_eq!(
            host.entry_cache.borrow().generation,
            gen_after,
            "unrelated selective remap must carry forward entry_cache"
        );
        assert_eq!(
            host.entry_cache.borrow().map.len(),
            entries_before,
            "unrelated entry_cache hits must not be wiped before refresh_spans"
        );

        // Selective remap overlapping 0x7200_0000 MUST evict those entries from both caches.
        host.memory.unmapped(0x7200_0000, 65536);
        let gen_evict = host.memory.generation();
        host.refresh_spans();
        assert_eq!(host.last_pool.borrow().generation, gen_evict);
        assert!(
            host.last_pool.borrow().hits.iter().all(Option::is_none),
            "overlapping selective remap must evict stale last_pool way"
        );
        assert!(
            host.entry_cache.borrow().map.is_empty(),
            "overlapping selective remap must evict stale entry_cache hits"
        );
        let _ = slots;
    }

    #[test]
    fn drain_batch_srv_mirrors_remaining_slots_after_resources_epoch_bump_and_fails_closed() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let mut host = NativeHost::new(Recording::default());
        host.dense_entries = true;
        host.fast_buffers = true;
        host.record_loads = true;
        host.table_clean = true;
        host.cache_mirrors = true;
        host.memory.mapped(
            0x7300_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3400_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        host.refresh_spans();
        host.release_generation.set(host.memory.generation());

        let mut slots = [0u32; 8 * 4];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 4)
            .unwrap();
        heap.records.set(crate::native::list::Records::Owned);
        record(heap.start, View::Constant(0x7300_0000, 256));
        record(heap.start + 32, View::Constant(0x7300_0100, 256));
        let rec0: [u8; 12] = unsafe { std::ptr::read(heap.start as *const [u8; 12]) };
        let rec1: [u8; 12] = unsafe { std::ptr::read((heap.start + 32) as *const [u8; 12]) };

        // Simulate `resources_epoch` already bumped relative to `deps` (e.g. after a twin creation):
        // `drain_batch_srv` must still mirror every slot at the fresh epoch AND return `Err(())`
        // so the caller never marks the heap clean under stale dependencies.
        let stale_deps = host.batch_dependencies();
        host.resources_epoch.set(stale_deps.resources + 1);
        let mut blocked = Vec::new();
        let res = host.drain_batch_srv(
            &heap,
            &[(0, rec0, false), (1, rec1, false)],
            stale_deps,
            &mut blocked,
        );
        assert!(res.is_err(), "stale resources_epoch must still fail closed");
        assert!(blocked.is_empty());
        assert_eq!(
            heap.mirrored.borrow().get(&0).map(|s| s.epoch.get()),
            Some(stale_deps.resources + 1)
        );
        assert_eq!(
            heap.mirrored.borrow().get(&1).map(|s| s.epoch.get()),
            Some(stale_deps.resources + 1)
        );
        let _ = slots;
    }

    /// Proves adaptive per-16 KiB-page heap write-watch:
    /// 1. Cold interior pages are skipped across submissions (zero rescan).
    /// 2. A direct guest/host store to a cold page faults, marks dirty, and rescans immediately.
    /// 3. `forget_resource` / `resources_epoch` invalidates resource-dependent pages while keeping
    ///    resource-independent pages clean; pool remaps invalidate memory-dependent pages.
    /// 4. `heap_write_watch = false` (`BAREMETAL_HEAP_WRITE_WATCH=0`) is a 100% no-op.
    #[cfg(target_os = "macos")]
    #[test]
    fn heap_write_watch_skips_cold_pages_faults_on_store_invalidates_on_epoch_and_opts_out() {
        use super::mirror_tests::Recording;
        use crate::descriptor::{View, record};
        use crate::native::memory::{PoolInfo, PoolObserver};

        let page_bytes = baremetal_platform::mem::page_size();
        let spp = page_bytes / 32; // 512 resource slots per 16 KiB page
        let n = spp * 6; // 6 pages -> at least 4 strictly interior full pages

        let mut backing = vec![0u8; 0x4_0000];
        let pool = PoolInfo {
            id: 91,
            base: backing.as_mut_ptr() as usize,
            len: backing.len(),
            memory_entry: None,
        };
        let va_base = 0x7900_0000u64;

        let make_host = |watch_on: bool, slots: &mut [[u32; 8]]| {
            let mut host = NativeHost::new(Recording::default());
            host.dense_entries = true;
            host.fast_buffers = true;
            host.record_loads = true;
            host.cache_mirrors = true;
            host.table_clean = true;
            host.table_ranges = true;
            host.descriptor_batch = Mode::On;
            host.guest_mode = PrepMode::On;
            host.quick_run = quick_run::Switch::new(PrepMode::On);
            host.remirror_fast = quick_run::Switch::new(PrepMode::On);
            host.heap_write_watch = watch_on;
            host.memory.mapped(va_base as usize, backing.len(), &pool, 0);
            host.refresh_spans();
            let start = slots.as_mut_ptr() as u64;
            let heap = host.heap(HeapKind::Resource, start, slots.len()).unwrap();
            heap.records.set(crate::native::list::Records::Owned);
            (host, heap, start)
        };

        let mut slots = vec![[0u32; 8]; n];
        let (host, heap, start) = make_host(true, &mut slots);

        // Compute interior page slot boundaries matching `HeapPages::register`.
        let watch_base = ((start as usize) + page_bytes - 1) & !(page_bytes - 1);
        let first_interior = (watch_base - start as usize) / 32;
        // Page 0 (slots `first_interior..+spp`): CBV only (has_mem_dep=true, has_res_dep=false).
        // Page 1 (slots `first_interior+spp..+2*spp`): texture SRV (has_res_dep=true).
        // Page 2 (slots `first_interior+2*spp..+3*spp`): empty (has_mem_dep=false, has_res_dep=false).
        let p0_slot = first_interior + 4;
        let p1_slot = first_interior + spp + 4;
        let p2_slot = first_interior + 2 * spp + 4;

        let tex = Rc::new(901usize);
        let tex_key = Rc::as_ptr(&tex) as usize;
        host.register_texture(tex_key, &tex);
        record(start + p0_slot as u64 * 32, View::Constant(va_base + 0x100, 256));
        record(start + p1_slot as u64 * 32, View::Shader(tex_key, None));

        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, n)],
                ..Binding::default()
            }),
        });
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();

        // Submit 1: registers watch, arms cold interior pages, scans full heap, marks pages clean.
        host.batch_scanned_slots.set(0);
        host.page_watch_skipped_slots.set(0);
        {
            let _prep = host.clean_tables.begin(true);
            let _check = host.batch_tables(&[&list]);
        }
        assert!(heap.page_watch.borrow().is_registered());
        let clean_after_1 = heap.page_watch.borrow().clean_page_count();
        assert!(clean_after_1 >= 4, "expected >=4 clean interior pages, got {clean_after_1}");
        assert_eq!(host.batch_scanned_slots.get(), n as u64);
        assert!(heap.mirrored.borrow().contains_key(&p0_slot));
        assert!(heap.mirrored.borrow().contains_key(&p1_slot));

        // Submit 2: all interior cold pages MUST be skipped without rescanning!
        host.batch_scanned_slots.set(0);
        host.page_watch_skipped_slots.set(0);
        {
            let _prep = host.clean_tables.begin(true);
            let _check = host.batch_tables(&[&list]);
        }
        assert_eq!(
            host.page_watch_skipped_slots.get(),
            (clean_after_1 * spp) as u64,
            "every clean interior page must be skipped"
        );
        assert_eq!(
            host.batch_scanned_slots.get(),
            (n - clean_after_1 * spp) as u64,
            "only unaligned edge slots (if any) may be scanned"
        );

        // Guest/host store directly into cold page 2 faults, marks page 2 dirty -> Submit 3 scans
        // page 2 immediately and mirrors the new CBV while keeping other cold pages skipped!
        record(start + p2_slot as u64 * 32, View::Constant(va_base + 0x400, 512));
        host.batch_scanned_slots.set(0);
        host.page_watch_skipped_slots.set(0);
        {
            let _prep = host.clean_tables.begin(true);
            let _check = host.batch_tables(&[&list]);
        }
        assert!(
            heap.mirrored.borrow().contains_key(&p2_slot),
            "store to cold page must fault and be mirrored on next submit"
        );
        assert_eq!(
            host.page_watch_skipped_slots.get(),
            ((clean_after_1 - 1) * spp) as u64,
            "untouched cold pages must stay skipped when one page faults"
        );

        // `forget_resource(tex_key)` bumps `resources_epoch`: page 1 (`has_res_dep == true`) must
        // be rescanned while page 0 (`Constant` only, `has_res_dep == false`) stays clean!
        host.forget_resource(tex_key);
        host.batch_scanned_slots.set(0);
        host.page_watch_skipped_slots.set(0);
        {
            let _prep = host.clean_tables.begin(true);
            let _check = host.batch_tables(&[&list]);
        }
        assert!(
            !heap.mirrored.borrow().contains_key(&p1_slot),
            "forget_resource must invalidate resource-dependent page 1"
        );
        assert!(
            host.page_watch_skipped_slots.get() >= spp as u64,
            "resource-independent page 0 must stay clean across resources_epoch bump"
        );

        // Selective pool unmap + `refresh_spans()` + `follow_title_pages()` invalidates page 0
        // (whose CBV overlaps `va_base`) and re-mirrors `p0_slot` as unmapped while untouched pages stay clean.
        host.memory.unmapped(va_base as usize, 65536);
        host.refresh_spans();
        host.follow_title_pages();
        assert!(
            heap.unmapped.borrow().contains_key(&p0_slot),
            "follow_title_pages must invalidate page 0 and re-mirror p0_slot as unmapped"
        );
        host.batch_scanned_slots.set(0);
        {
            let _prep = host.clean_tables.begin(true);
            let _check = host.batch_tables(&[&list]);
        }
        assert!(
            host.batch_scanned_slots.get() >= spp as u64,
            "selective invalidation on page 0 must rescan page 0"
        );

        // Non-selective remap raising `mem_dep_floor` invalidates `has_mem_dep == true` pages.
        let floor_before = host.mem_dep_floor.get();
        let next_gen = host.memory.generation() + 1;
        host.mem_dep_floor.set(next_gen);
        assert_ne!(host.mem_dep_floor.get(), floor_before);
        host.batch_scanned_slots.set(0);
        {
            let _prep = host.clean_tables.begin(true);
            let _check = host.batch_tables(&[&list]);
        }
        assert!(
            host.batch_scanned_slots.get() >= spp as u64,
            "raising mem_dep_floor must invalidate memory-dependent pages"
        );

        // Opt-out (`heap_write_watch = false`, i.e. `BAREMETAL_HEAP_WRITE_WATCH=0`) is a 100% no-op.
        let mut slots_off = vec![[0u32; 8]; n];
        let (host_off, heap_off, _) = make_host(false, &mut slots_off);
        let mut list_off = NativeList::default();
        list_off.set_heaps(Some(&heap_off), None);
        list_off.set_compute_pipeline(&pso);
        list_off.set_compute_root_table(0, &heap_off, 0);
        list_off.dispatch(1, 1, 1).unwrap();
        for _ in 0..2 {
            host_off.batch_scanned_slots.set(0);
            host_off.page_watch_skipped_slots.set(0);
            let _prep = host_off.clean_tables.begin(true);
            let _check = host_off.batch_tables(&[&list_off]);
            assert!(!heap_off.page_watch.borrow().is_registered(), "opt-out must never register watch");
            assert_eq!(host_off.page_watch_skipped_slots.get(), 0);
            assert_eq!(host_off.batch_scanned_slots.get(), n as u64);
        }

        crate::descriptor::forget(tex_key);
        drop(host);
        drop(host_off);
        let _ = (slots, slots_off, backing);
    }
}
