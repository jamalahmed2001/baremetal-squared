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
        if readable
            && !span.is_empty()
            && let Some(mut memo) = self.clean_tables.written(table, self.batch_dependencies())
        {
            let epoch = self.note_written_epoch.get();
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

fn append_keys(records: impl Iterator<Item = [u8; 12]>, keys: &mut Vec<usize>) {
    // Decoded in place under one lock of the view table, skipping lock acquisition altogether
    // when a span holds only empty or lock-free direct-guest buffer records.
    let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes();
    let mut views = None;
    for record in records {
        if record[..4] != view_tag {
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
