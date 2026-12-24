use super::super::command_verify::PrepMode;
use super::*;
use crate::descriptor::{self, View};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Bitmask of `Root::Table` slots (`0..16`) the compute shader's metadata proves may be written.
/// Returns `None` when writes may be unbounded or target an unmasked slot, meaning
/// [`NativeHost::note_written`] must conservatively scan every bound resource table.
pub(super) fn uav_table_slot_mask(binding: Option<&Binding>) -> Option<u16> {
    let b = binding?;
    if b.split_mesh || b.heap_access.unbounded_writes {
        return None;
    }
    let mut mask = 0u16;
    for &elem in &b.heap_access.bounded {
        match elem {
            StageHeapElem::Table { slot, writes: true, .. } => {
                if slot >= 16 {
                    return None;
                }
                mask |= 1u16 << slot;
            }
            StageHeapElem::Fixed { index, writes: true }
                if index != baremetal_shader::emit::HEAP_VIEWS - 1 =>
            {
                return None;
            }
            StageHeapElem::RootConstant { writes: true, .. } => return None,
            _ => {}
        }
    }
    Some(mask)
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn append_table_written(
        &self,
        heap: &Rc<NativeHeap<B>>,
        span: Range<usize>,
        written: &mut Vec<usize>,
    ) {
        self.append_table_written_inner(heap, span, written, false);
    }

    pub(super) fn append_table_written_for_note(
        &self,
        heap: &Rc<NativeHeap<B>>,
        span: Range<usize>,
        written: &mut Vec<usize>,
    ) {
        self.append_table_written_inner(heap, span, written, true);
    }

    fn append_table_written_inner(
        &self,
        heap: &Rc<NativeHeap<B>>,
        span: Range<usize>,
        written: &mut Vec<usize>,
        dedup_submission: bool,
    ) {
        let readable = self.records_readable(heap);
        if self.note_written_memo == PrepMode::Off {
            Self::scan_written(heap, span, readable, written);
            return;
        }

        let first = written.len();
        let table = (heap.start, Rc::as_ptr(heap).cast(), span.start, span.end);
        let fast_mode = if dedup_submission { self.note_written_fast } else { PrepMode::Off };
        let deps = self.batch_dependencies();
        let epoch = self.note_written_epoch.get();
        // Clean+same-epoch On hit: O(1) return (is_clean before written — RefCell). Verify still compares.
        if fast_mode == PrepMode::On
            && readable
            && !span.is_empty()
            && self.clean_tables.is_clean(table, deps)
            && self.clean_tables.written(table, deps).is_some_and(|m| m.written_epoch == epoch)
        {
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::NoteWrittenFastHits, 1);
            return;
        }
        if readable
            && !span.is_empty()
            && let Some(mut memo) = self.clean_tables.written(table, deps)
        {
            let table_clean::Written { records, keys, written_epoch } = &mut *memo;
            let matched = if fast_mode != PrepMode::Off {
                records.len() == span.len() && {
                    let (start, step) = (heap.start, Self::step(heap.kind));
                    records.iter().enumerate().all(|(i, prev)| {
                        // SAFETY: `records_readable` covers the heap's entire range, including this span.
                        let cur = unsafe { record_loaded(start + (span.start + i) as u64 * step) };
                        same_record(prev, &cur)
                    })
                }
            } else {
                // SAFETY: records_readable covers the heap's entire range, including this span.
                let loaded = unsafe { Self::load_written_records(heap, span.clone()) };
                loaded.eq(records.iter().copied())
            };
            if !matched {
                // SAFETY: records_readable covers the heap's entire range, including this span.
                let loaded = unsafe { Self::load_written_records(heap, span.clone()) };
                records.clear();
                records.extend(loaded);
                keys.clear();
                append_keys(records.iter().copied(), keys);
                *written_epoch = 0;
            }
            if fast_mode != PrepMode::Off && matched && *written_epoch == epoch {
                #[cfg(target_os = "macos")]
                frame_time::count(Metric::NoteWrittenFastHits, 1);
                if fast_mode == PrepMode::On {
                    return;
                }
                let gpu_written = self.gpu_written.borrow();
                let back_written = self.written.borrow();
                let missing = keys.iter().any(|k| {
                    !gpu_written.contains(k) || back_written.as_ref().is_some_and(|w| !w.contains(k))
                });
                if missing {
                    #[cfg(target_os = "macos")]
                    frame_time::count(Metric::NoteWrittenFastMismatch, 1);
                }
            }
            if fast_mode != PrepMode::Off {
                *written_epoch = epoch;
            }
            written.extend_from_slice(keys);
        } else {
            // A failed kernel read can recover without an epoch change.
            Self::scan_written(heap, span.clone(), readable, written);
        }
        if self.note_written_memo == PrepMode::Verify {
            let mut reference = Vec::new();
            Self::scan_written(heap, span.clone(), readable, &mut reference);
            if written[first..] != reference {
                report_mismatch(heap.start, span, &reference, &written[first..]);
                written.truncate(first);
                written.extend(reference);
            }
        }
    }

    fn scan_written(
        heap: &NativeHeap<B>,
        span: Range<usize>,
        readable: bool,
        keys: &mut Vec<usize>,
    ) {
        if readable {
            // SAFETY: records_readable covers the heap's entire range, including this span.
            let records = unsafe { Self::load_written_records(heap, span) };
            append_keys(records, keys);
        } else {
            #[cfg(target_os = "macos")]
            let read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
            let records = Self::table_records(heap, span);
            #[cfg(target_os = "macos")]
            drop(read);
            append_keys(records.into_iter(), keys);
        }
    }

    /// The caller must keep the descriptor storage readable for the lifetime of the iterator.
    unsafe fn load_written_records(
        heap: &NativeHeap<B>,
        span: Range<usize>,
    ) -> impl Iterator<Item = [u8; 12]> + Clone + use<B> {
        let (start, step) = (heap.start, Self::step(heap.kind));
        span.map(move |index| {
            // SAFETY: the caller guarantees this slot is readable.
            unsafe { record_loaded(start + index as u64 * step) }
        })
    }
}

fn unordered_key(view: &View) -> Option<usize> {
    match view {
        View::Unordered(key, ..) => Some(*key),
        View::Placed(true, res, d) if res[0] > 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            Some(super::super::textures::placed_key(address, res))
        }
        _ => None,
    }
}

#[inline(always)]
fn append_keys(records: impl Iterator<Item = [u8; 12]>, keys: &mut Vec<usize>) {
    // Decoded in place under one lock of the view table, skipping lock acquisition altogether
    // when a span holds only empty or lock-free direct-guest buffer records.
    let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG;
    let mut views = None;
    for record in records {
        if u32::from_le_bytes(record[0..4].try_into().expect("4 bytes")) != view_tag {
            continue;
        }
        // Direct guest records cover read-only buffer views and placed buffer UAVs (`res[0] == 1`),
        // neither of which `unordered_key` tracks (`View::Unordered` and placed texture UAVs stay on `VIEWS`).
        #[cfg(target_os = "macos")]
        if descriptor::is_direct_guest_record(&record) {
            continue;
        }
        let views = views.get_or_insert_with(descriptor::view_records);
        keys.extend(views.get(record).ok().and_then(unordered_key));
    }
}

#[cold]
fn report_mismatch(heap: u64, span: Range<usize>, reference: &[usize], candidate: &[usize]) {
    static MISMATCHES: AtomicU64 = AtomicU64::new(0);
    #[cfg(target_os = "macos")]
    frame_time::count(Metric::NoteWrittenMemoMismatch, 1);
    let mismatch = MISMATCHES.fetch_add(1, Relaxed) + 1;
    if mismatch <= 64 {
        tracing::warn!(
            mismatch,
            heap,
            ?span,
            ?reference,
            ?candidate,
            "memoized unordered-access keys differed from the reference"
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::PrepMode;
    use super::mirror_tests::Recording;
    use super::*;
    use crate::descriptor::{VIEW_LOCKS, View, record};
    use std::rc::Rc;

    #[test]
    fn note_written_fast_clean_same_epoch_is_o1_without_rescan() {
        let mut h = NativeHost::new(Recording::default());
        h.record_loads = true;
        h.dense_entries = true;
        h.note_written_memo = PrepMode::On;
        h.note_written_fast = PrepMode::On;

        let mut slots = vec![[0u32; 8]; 16];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
        assert!(h.records_readable(&heap));
        record(start, View::Unordered(0x1111_0000, 0, None));
        record(start + 32, View::Unordered(0x2222_0000, 0, None));

        let table = (start, Rc::as_ptr(&heap).cast(), 0, 16);
        let deps = h.batch_dependencies();
        {
            let _scope = h.clean_tables.begin(true);
            h.clean_tables.mark(table, deps);
            assert!(h.clean_tables.is_clean(table, deps));

            let mut keys = Vec::new();
            h.append_table_written_for_note(&heap, 0..16, &mut keys);
            assert_eq!(keys, [0x1111_0000, 0x2222_0000]);
            assert_eq!(
                h.clean_tables.written(table, deps).unwrap().written_epoch,
                h.note_written_epoch.get()
            );

            // (a) Clean + same epoch under On: O(1), no view lock / key re-emit.
            VIEW_LOCKS.set(0);
            keys.clear();
            h.append_table_written_for_note(&heap, 0..16, &mut keys);
            assert!(keys.is_empty(), "same-epoch clean hit must not re-emit keys");
            assert_eq!(VIEW_LOCKS.get(), 0, "O(1) hit must not lock view_records");

            // CleanTables certifies the table; On path trusts that (no mid-submission rescan).
            record(start + 32, View::Unordered(0x3333_0000, 0, None));
            keys.clear();
            h.append_table_written_for_note(&heap, 0..16, &mut keys);
            assert!(keys.is_empty(), "clean+same-epoch On path must not rescan mutated slots");
        }
        drop(slots);
    }

    #[test]
    fn note_written_fast_rescans_when_epoch_changes_or_not_clean() {
        let mut h = NativeHost::new(Recording::default());
        h.record_loads = true;
        h.dense_entries = true;
        h.note_written_memo = PrepMode::On;
        h.note_written_fast = PrepMode::On;

        let mut slots = vec![[0u32; 8]; 16];
        let start = slots.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
        assert!(h.records_readable(&heap));
        record(start, View::Unordered(0xaaaa_0000, 0, None));
        record(start + 32, View::Unordered(0xbbbb_0000, 0, None));

        let table = (start, Rc::as_ptr(&heap).cast(), 0, 16);
        let deps = h.batch_dependencies();
        {
            let _scope = h.clean_tables.begin(true);
            h.clean_tables.mark(table, deps);

            let mut keys = Vec::new();
            h.append_table_written_for_note(&heap, 0..16, &mut keys);
            assert_eq!(keys, [0xaaaa_0000, 0xbbbb_0000]);

            // (b) Epoch bump rescans and picks up the new UAV key.
            h.note_written_epoch
                .set(h.note_written_epoch.get().wrapping_add(1).max(1));
            record(start + 32, View::Unordered(0xcccc_0000, 0, None));
            keys.clear();
            h.append_table_written_for_note(&heap, 0..16, &mut keys);
            assert_eq!(keys, [0xaaaa_0000, 0xcccc_0000]);

            h.clean_tables.invalidate(start, 0, 16);
            assert!(!h.clean_tables.is_clean(table, deps));
            record(start, View::Unordered(0xdddd_0000, 0, None));
            keys.clear();
            h.append_table_written_for_note(&heap, 0..16, &mut keys);
            assert_eq!(keys, [0xdddd_0000, 0xcccc_0000]);
        }
        drop(slots);
    }
}
