use super::super::command_verify::PrepMode;
use super::*;
use crate::descriptor::{self, View};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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
        let inplace_wanted = super::super::inplace_entries::wanted();
        if readable
            && !span.is_empty()
            && let Some(mut memo) = self.clean_tables.written(table, deps)
        {
            let epoch = self.note_written_epoch.get();
            let table_clean::Written { records, keys, written_epoch } = &mut *memo;
            let (start, step) = (heap.start, Self::step(heap.kind));
            let matched = if fast_mode != PrepMode::Off {
                records.len() == span.len() && if inplace_wanted {
                    records.iter().enumerate().all(|(i, prev)| {
                        // SAFETY: records_readable + inplace slot size covered by the heap range.
                        let cur = unsafe {
                            record_loaded_with(start + (span.start + i) as u64 * step, true)
                        };
                        same_record(prev, &cur)
                    })
                } else {
                    records.iter().enumerate().all(|(i, prev)| {
                        // SAFETY: `records_readable` covers the heap's entire range, including this span.
                        unsafe {
                            record_eq(
                                (start + (span.start + i) as u64 * step) as *const u8,
                                prev,
                            )
                        }
                    })
                }
            } else {
                // SAFETY: records_readable covers the heap's entire range, including this span.
                let loaded = unsafe { Self::load_written_records_with(heap, span.clone(), inplace_wanted) };
                loaded.eq(records.iter().copied())
            };
            if !matched {
                // Reuse one load into `records` (avoid a second span walk after a failed compare).
                records.clear();
                records.reserve(span.len());
                for index in span.clone() {
                    // SAFETY: records_readable covers the heap's entire range, including this span.
                    records.push(unsafe {
                        record_loaded_with(start + index as u64 * step, inplace_wanted)
                    });
                }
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
        // SAFETY: same contract; probes inplace OnceLock once for the iterator.
        unsafe { Self::load_written_records_with(heap, span, super::super::inplace_entries::wanted()) }
    }

    /// [`load_written_records`] with a hoisted inplace switch.
    unsafe fn load_written_records_with(
        heap: &NativeHeap<B>,
        span: Range<usize>,
        inplace_wanted: bool,
    ) -> impl Iterator<Item = [u8; 12]> + Clone + use<B> {
        let (start, step) = (heap.start, Self::step(heap.kind));
        span.map(move |index| {
            // SAFETY: the caller guarantees this slot is readable.
            unsafe { record_loaded_with(start + index as u64 * step, inplace_wanted) }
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
    // Only `vVIE` and `vP` records can name unordered-access views; acquire the global view lock
    // lazily so empty, foreign, and inline-CBV (`vC`) tables never contend on `VIEWS`.
    let mut views = None;
    for record in records {
        if &record[..4] != b"vVIE" && &record[..2] != b"vP" {
            continue;
        }
        let views = views.get_or_insert_with(descriptor::view_records);
        keys.extend(views.get(record).ok().as_deref().and_then(unordered_key));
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
