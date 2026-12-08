//! A submission snapshot of the records its root tables can reach. Batch only mirrors
//! that need neither new views nor changes to texture or span dependencies.
use super::*;
use std::ops::Range;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// Parallel raw-slot pre-scan for `batch_tables` (`BAREMETAL_PARALLEL_BATCH_SCAN`, default on).
const PARALLEL_WORKERS: usize = 4;
const PARALLEL_MIN_SLOTS: usize = 512;
/// Re-certify only gaps at least this long around ordered texture/typed slots.
const MIN_GAP: usize = 8;

/// 0 = follow env, 1 = force on, 2 = force off (tests).
static PARALLEL_OVERRIDE: AtomicU8 = AtomicU8::new(0);

fn parallel_batch_scan_enabled() -> bool {
    match PARALLEL_OVERRIDE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| match std::env::var("BAREMETAL_PARALLEL_BATCH_SCAN") {
                Ok(v) if v == "0" => false,
                _ => true,
            })
        }
    }
}

#[cfg(test)]
pub(super) fn force_parallel_batch_scan(on: Option<bool>) {
    PARALLEL_OVERRIDE.store(
        match on {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Persistent 4-worker pool: read-only raw slot classification, woken once per large span.
struct ScanPool {
    state: Mutex<ScanState>,
    wake: Condvar,
    done: Condvar,
    workers: AtomicUsize,
}

struct ScanState {
    epoch: u64,
    job: Option<ScanJob>,
    running: usize,
}

type Pending = ([u8; 12], u64, u64);

#[derive(Clone, Copy)]
struct ScanJob {
    heap_start: u64,
    step: usize,
    start: usize,
    end: usize,
    memory: u64,
    epoch: u64,
    guest_heap: bool,
    mirrored: *const super::super::entries::Entries<MirrorStamp>,
    pending: *const super::super::entries::Entries<Pending>,
    next: *const AtomicUsize,
    outs: *mut Vec<usize>,
}

// SAFETY: `prescan_changed` keeps borrows alive until every worker finishes the job.
unsafe impl Send for ScanJob {}

fn scan_pool() -> &'static ScanPool {
    static POOL: OnceLock<&'static ScanPool> = OnceLock::new();
    *POOL.get_or_init(|| {
        let pool: &'static ScanPool = Box::leak(Box::new(ScanPool {
            state: Mutex::new(ScanState {
                epoch: 0,
                job: None,
                running: 0,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
            workers: AtomicUsize::new(0),
        }));
        let started = (0..PARALLEL_WORKERS)
            .filter(|&i| {
                std::thread::Builder::new()
                    .name(format!("baremetal batch scan {i}"))
                    .spawn(move || scan_worker(pool, i))
                    .is_ok()
            })
            .count();
        pool.workers.store(started, Ordering::Release);
        pool
    })
}

fn scan_worker(pool: &'static ScanPool, worker: usize) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            while s.epoch == seen {
                s = pool.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            seen = s.epoch;
            s.job
        };
        if let Some(job) = job {
            // SAFETY: owning thread waits on `done` before dropping the pointees.
            unsafe { prescan_chunk(&job, worker) };
        }
        let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        s.running = s.running.saturating_sub(1);
        if s.running == 0 {
            pool.done.notify_all();
        }
    }
}

/// Read-only: which indices look changed (or guest) and need owner-thread classify/stage.
unsafe fn prescan_chunk(job: &ScanJob, worker: usize) {
    let mirrored = unsafe { &*job.mirrored };
    let pending = unsafe { &*job.pending };
    let next = unsafe { &*job.next };
    // One Vec per worker; never form an aliased &mut across workers.
    let out = unsafe { &mut *job.outs.add(worker) };
    const STRIPE: usize = 64;
    loop {
        let at = next.fetch_add(STRIPE, Ordering::Relaxed);
        if at >= job.end {
            break;
        }
        let end = (at + STRIPE).min(job.end).max(job.start);
        let at = at.max(job.start);
        for index in at..end {
            if slot_needs_classify(
                job.heap_start,
                job.step,
                index,
                job.memory,
                job.epoch,
                job.guest_heap,
                mirrored,
                pending,
            ) {
                out.push(index);
            }
        }
    }
}

#[inline]
fn slot_needs_classify(
    heap_start: u64,
    step: usize,
    index: usize,
    memory: u64,
    epoch: u64,
    guest_heap: bool,
    mirrored: &super::super::entries::Entries<MirrorStamp>,
    pending: &super::super::entries::Entries<Pending>,
) -> bool {
    let handle = heap_start + (index * step) as u64;
    // SAFETY: caller verified `records_readable`; title may store concurrently as on the serial path.
    let record = unsafe { record_loaded(handle) };
    if guest_heap && step >= 32 {
        // SAFETY: readable heap covers the full 32-byte slot.
        let check = unsafe {
            let p = (handle as *const u8).add(12);
            u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
        };
        if baremetal_backend::guest_descriptor::is_view_tag_bytes(&record)
            && check != 0
        {
            // Guest slots must hit claim_slot every scan; never filter them out.
            return true;
        }
    }
    match mirrored.get(&index) {
        Some(stamp) => {
            if same_record(&stamp.record, &record) && stamp_likely_current(stamp, memory, epoch) {
                return false;
            }
        }
        None if record == [0; 12] => return false,
        None => {}
    }
    let pending_current = pending.get(&index).is_some_and(|&(rec, mem, res)| {
        (!crate::descriptor::is_view_record(rec) && !crate::descriptor::is_view_record(record))
            || (same_record(&rec, &record) && mem == memory && res == epoch)
    });
    !pending_current
}

/// Conservative read-only stamp check: never mutates `epoch` / changed-since caches.
#[inline]
fn stamp_likely_current(stamp: &MirrorStamp, memory: u64, epoch: u64) -> bool {
    if stamp.fixed_null || stamp.memory_free {
        return true;
    }
    if stamp.memory.get() != memory {
        return false;
    }
    stamp.epoch.get() == epoch
}

fn prescan_changed(
    heap_start: u64,
    step: usize,
    span: Range<usize>,
    memory: u64,
    epoch: u64,
    guest_heap: bool,
    mirrored: &super::super::entries::Entries<MirrorStamp>,
    pending: &super::super::entries::Entries<Pending>,
) -> Vec<usize> {
    let len = span.end.saturating_sub(span.start);
    if len == 0 {
        return Vec::new();
    }
    let pool = scan_pool();
    let workers = pool.workers.load(Ordering::Acquire);
    if len < PARALLEL_MIN_SLOTS || !parallel_batch_scan_enabled() || workers == 0 {
        let mut out = Vec::new();
        for index in span {
            if slot_needs_classify(
                heap_start, step, index, memory, epoch, guest_heap, mirrored, pending,
            ) {
                out.push(index);
            }
        }
        return out;
    }
    let next = AtomicUsize::new(span.start);
    let mut outs = vec![Vec::new(); PARALLEL_WORKERS];
    let job = ScanJob {
        heap_start,
        step,
        start: span.start,
        end: span.end,
        memory,
        epoch,
        guest_heap,
        mirrored: mirrored as *const _,
        pending: pending as *const _,
        next: &next,
        outs: outs.as_mut_ptr(),
    };
    {
        let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        s.job = Some(job);
        s.epoch += 1;
        s.running = workers;
        pool.wake.notify_all();
        while s.running > 0 {
            s = pool.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.job = None;
    }
    let mut merged = Vec::new();
    for part in &mut outs {
        merged.append(part);
    }
    merged.sort_unstable();
    merged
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
            .var()
            .as_deref()
        {
            Ok("1") => Self::On,
            Ok("check") => Self::Check,
            _ => Self::Off,
        }
    }
}

type Slot = (*const (), usize);
type Words = [u64; 3];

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
}

impl Check {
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

    pub(super) fn sync_tables<B: DescriptorBackend>(
        &mut self,
        host: &NativeHost<B>,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
    ) {
        if self
            .dependencies
            .is_none_or(|deps| deps != host.batch_dependencies())
        {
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

    #[cfg(test)]
    pub(super) fn ordered_snapshot(&self) -> Vec<(*const (), Vec<usize>)> {
        let mut rows: Vec<_> = self
            .ordered
            .iter()
            .map(|(&h, v)| (h, v.clone()))
            .collect();
        rows.sort_by_key(|(h, _)| *h as usize);
        rows
    }

    #[cfg(test)]
    pub(super) fn writes_snapshot(&self) -> Vec<(Slot, Words)> {
        let mut rows: Vec<_> = self.writes.iter().map(|(&k, &v)| (k, v)).collect();
        rows.sort_by_key(|(k, _)| (k.0 as usize, k.1));
        rows
    }

    #[cfg(test)]
    pub(super) fn covered_snapshot(&self) -> Vec<(table_clean::Table, Range<usize>)> {
        let mut rows: Vec<_> = self.covered.iter().map(|(&t, r)| (t, r.clone())).collect();
        rows.sort_by_key(|(t, _)| (t.0, t.1 as usize, t.2, t.3));
        rows
    }

    pub(super) fn report(self, submission: u64) {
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
}

/// Sort by start so each slot in a heap is visited once, including adjacent spans.
fn union(spans: &mut Vec<Range<usize>>) -> Vec<Range<usize>> {
    spans.sort_unstable_by_key(|s| (s.start, s.end));
    spans.dedup();
    let mut merged: Vec<Range<usize>> = Vec::new();
    for span in spans {
        if let Some(last) = merged.last_mut()
            && span.start <= last.end
        {
            last.end = last.end.max(span.end);
        } else {
            merged.push(span.clone());
        }
    }
    merged
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn batch_dependencies(&self) -> table_clean::Dependencies {
        table_clean::Dependencies {
            memory: self.memory.generation(),
            resources: self.resources_epoch.get(),
            spans: self.spans_made.get(),
        }
    }

    pub(super) fn batch_tables(&self, lists: &[&NativeList<B>]) -> Check {
        let mut check = Check::default();
        // Guest Verify keeps the ordered remirror path; Off and On may batch.
        if !matches!(self.guest_mode, PrepMode::Off | PrepMode::On)
            || self.descriptor_batch == Mode::Off
            || !self.table_clean
            || super::super::descriptor_trace::on()
            || super::super::silent::on()
        {
            return check;
        }
        #[cfg(target_os = "macos")]
        let _remirror = Timer::new(Metric::Remirror);
        let dependencies = self.batch_dependencies();
        let checking = self.descriptor_batch == Mode::Check;
        check.dependencies = checking.then_some(dependencies);
        let mut heaps = CacheMap::<*const (), (&NativeHeap<B>, Vec<Range<usize>>)>::default();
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
                    heaps
                        .entry(Rc::as_ptr(heap).cast())
                        .or_insert_with(|| (heap, Vec::new()))
                        .1
                        .push(span);
                }
            }
        }

        for (identity, (heap, mut spans)) in heaps {
            // Inaccessible and partially readable heaps keep the ordered kernel-read path.
            if !self.records_readable(heap) {
                continue;
            }
            let guest_heap = self.guest_heap(heap);
            let mut blocked = Vec::new();
            let mut ordered = Vec::new();
            let mut writes = Vec::new();
            let mut quick = self.quick.take();
            let step = Self::step(heap.kind) as usize;
            for span in union(&mut spans) {
                let first = ordered.len();
                ordered.extend(heap.typed_pending.borrow().batch_ordered(span.clone()));
                let typed = &ordered[first..];
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableScan, 1);
                    frame_time::count(Metric::RecordLoads, 1);
                }
                quick.clear();
                let mirrored = heap.mirrored.borrow();
                let pending = heap.pending_mirror.borrow();
                let candidates = prescan_changed(
                    heap.start,
                    step,
                    span.clone(),
                    dependencies.memory,
                    dependencies.resources,
                    guest_heap,
                    &mirrored,
                    &pending,
                );
                drop((mirrored, pending));
                self.classify_changes(
                    heap,
                    candidates.iter().copied(),
                    dependencies,
                    &mut quick,
                    None,
                    |index| self.scan_record(heap, index, true, None, guest_heap),
                );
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
                        blocked.push(index);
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
            // Texture / General slots stay ordered so remirror revisits only them.
            if !blocked.is_empty() {
                ordered.extend_from_slice(&blocked);
                ordered.sort_unstable();
                ordered.dedup();
            }
            for span in spans {
                let table = (heap.start, identity, span.start, span.end);
                let lo = ordered.partition_point(|&i| i < span.start);
                let hi = ordered.partition_point(|&i| i < span.end);
                if checking {
                    check.covered.insert(table, lo..hi);
                    continue;
                }
                if lo == hi {
                    self.clean_tables.mark(table, dependencies);
                    continue;
                }
                self.clean_tables.mark_partial(table, dependencies, lo..hi);
                // mark_partial cuts the span; re-certify gaps >= MIN_GAP so overlapping plain
                // tables stay clean without fragmenting clean_tables on tiny runs.
                let mut from = span.start;
                for &index in &ordered[lo..hi] {
                    if index.saturating_sub(from) >= MIN_GAP {
                        self.clean_tables.mark(
                            (heap.start, identity, from, index),
                            dependencies,
                        );
                    }
                    from = index + 1;
                }
                if span.end.saturating_sub(from) >= MIN_GAP {
                    self.clean_tables.mark(
                        (heap.start, identity, from, span.end),
                        dependencies,
                    );
                }
            }
            if !ordered.is_empty() {
                check.ordered.insert(identity, ordered);
            }
        }
        check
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
            heap.pending_mirror.borrow_mut().insert(index, state);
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
}
