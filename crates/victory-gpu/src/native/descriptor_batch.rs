//! A submission snapshot of the records its root tables can reach. Batch only mirrors
//! that need neither new views nor changes to texture or span dependencies.
use super::*;
use std::collections::HashSet;
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    pub(super) fn from_switch() -> Self {
        match std::env::var("VICTORY_DESCRIPTOR_BATCH_SYNC").ok().as_deref() {
            Some("1") => Self::On,
            Some("check") => Self::Check,
            _ => Self::Off,
        }
    }
}

type Slot = (*const (), usize);
type Words = [u64; 3];

#[derive(Default)]
pub(super) struct Check {
    dependencies: Option<table_clean::Dependencies>,
    covered: HashSet<table_clean::Table>,
    writes: HashMap<Slot, Words>,
    compared: usize,
    differences: usize,
}

impl Check {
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
            host.remirror_tables(root, binding);
            return;
        }
        // A batched slot starts with its predicted words until the legacy pass first reaches
        // it. For subsequent draws retain the words left by prior ordered operations such as
        // typed-view promotion. Capture untouched words before the legacy scan can change them.
        let mut expected = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, start)) = r else {
                continue;
            };
            if matches!(heap.records.get(), super::super::list::Records::Released) {
                continue;
            }
            let identity = Rc::as_ptr(heap).cast();
            let span = NativeHost::table_span(heap, slot, *start, binding);
            let covered = self
                .covered
                .contains(&(heap.start, identity, span.start, span.end));
            for index in span {
                let key = (identity, index);
                let words = self.writes.get(&key).copied().or_else(|| {
                    covered
                        .then(|| host.backend.argument_words(&heap.heap, index))
                        .flatten()
                });
                if let Some(words) = words {
                    expected.push((heap, index, words));
                }
            }
        }
        host.remirror_tables(root, binding);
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

    #[cfg(test)]
    pub(super) fn results(&self) -> (usize, usize) {
        (self.compared, self.differences)
    }

    pub(super) fn report(self, submission: u64) {
        if self.dependencies.is_some() {
            tracing::info!(
                submission,
                compared = self.compared,
                differences = self.differences,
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
        if self.descriptor_batch == Mode::Off
            || !self.table_clean
            || super::super::descriptor_trace::on()
        {
            return check;
        }
        #[cfg(target_os = "macos")]
        let _remirror = Timer::new(Metric::Remirror);
        let dependencies = self.batch_dependencies();
        let checking = self.descriptor_batch == Mode::Check;
        let mut heaps = HashMap::<*const (), (&NativeHeap<B>, Vec<Range<usize>>)>::new();
        for cmd in lists.iter().flat_map(|list| &list.cmds) {
            let (root, binding) = match cmd {
                Cmd::Dispatch {
                    root,
                    pso,
                    indirect: None,
                    count: None,
                    ..
                } => (root, pso.binding.as_ref()),
                Cmd::Draw {
                    root,
                    binding,
                    targets,
                    pso,
                    indirect: None,
                    count: None,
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
            let mapped = crate::native::mapped_read::wanted();
            // Inaccessible / unpinned heaps keep the ordered kernel-read path.
            if !mapped && !self.records_readable(heap) {
                continue;
            }
            let step = Self::step(heap.kind);
            let mut blocked = Vec::new();
            let mut writes = Vec::new();
            let mut quick = self.quick.take();
            for span in union(&mut spans) {
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableScan, 1);
                    frame_time::count(Metric::RecordLoads, 1);
                }
                quick.clear();
                let load = |index: usize| {
                    // SAFETY: caller pinned the span or records_readable covers the heap.
                    unsafe { record_loaded(heap.start + index as u64 * step) }
                };
                let classified = if mapped {
                    let start = (heap.start + (span.start as u64) * step) as usize;
                    let len = span.len().saturating_mul(step as usize);
                    crate::native::mapped_read::with_pinned_title(&self.memory, start, len, || {
                        self.classify_changes(heap, span.clone(), dependencies, &mut quick, load);
                    })
                    .is_some()
                } else {
                    self.classify_changes(heap, span.clone(), dependencies, &mut quick, load);
                    true
                };
                if !classified {
                    continue;
                }
                for &(index, record, kind) in &quick {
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
                if checking {
                    check.covered.insert(table);
                } else {
                    self.clean_tables.mark(table, dependencies);
                }
            }
        }
        if checking {
            check.dependencies = Some(dependencies);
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
