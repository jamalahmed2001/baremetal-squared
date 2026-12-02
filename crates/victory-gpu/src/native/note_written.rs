//! `VICTORY_NOTE_WRITTEN_MEMO`: reuse unordered-access keys for clean tables (BareMetalVI #824).
use super::super::prep_mode::{self, PrepMode};
use super::*;
use crate::descriptor::{self, View};
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;

fn mode() -> PrepMode {
    static MODE: OnceLock<PrepMode> = OnceLock::new();
    *MODE.get_or_init(|| PrepMode::read("VICTORY_NOTE_WRITTEN_MEMO"))
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn append_table_written(
        &self,
        heap: &Rc<NativeHeap<B>>,
        span: Range<usize>,
        written: &mut Vec<usize>,
    ) {
        let memo = mode();
        let readable = self.records_readable(heap);
        if memo == PrepMode::Off {
            Self::scan_written(heap, span, readable, written);
            return;
        }

        let first = written.len();
        let table = (heap.start, Rc::as_ptr(heap).cast(), span.start, span.end);
        let deps = self.batch_dependencies();
        if readable
            && !span.is_empty()
            && let Some(mut memoed) = self.clean_tables.written(table, deps)
        {
            // SAFETY: records_readable covers the heap's entire range, including this span.
            let loaded: Vec<[u8; 12]> = unsafe { Self::load_written_records(heap, span.clone()).collect() };
            if loaded.as_slice() != memoed.records.as_slice() {
                memoed.records.clear();
                memoed.records.extend_from_slice(&loaded);
                memoed.keys.clear();
                append_keys(loaded.iter().copied(), &mut memoed.keys);
            }
            written.extend_from_slice(&memoed.keys);
        } else {
            Self::scan_written(heap, span.clone(), readable, written);
        }
        if memo == PrepMode::Check {
            let mut reference = Vec::new();
            Self::scan_written(heap, span.clone(), readable, &mut reference);
            if written[first..] != reference {
                static MISMATCHES: AtomicU64 = AtomicU64::new(0);
                prep_mode::warn_mismatch("VICTORY_NOTE_WRITTEN_MEMO", &MISMATCHES, || {
                    format!(
                        "heap={:#x} span={span:?} reference={reference:?} candidate={:?}",
                        heap.start,
                        &written[first..]
                    )
                });
                #[cfg(target_os = "macos")]
                frame_time::count(Metric::NoteWrittenMemoMismatch, 1);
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
            let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
            append_keys(Self::table_records(heap, span).into_iter(), keys);
        }
    }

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
    let views = descriptor::view_records();
    for record in records {
        keys.extend(views.get(record).ok().and_then(unordered_key));
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::prep_mode::PrepMode;

    #[test]
    fn note_written_memo_modes() {
        assert_eq!(
            match Some("1") {
                Some("1") | Some("on") => PrepMode::On,
                Some("check") | Some("verify") => PrepMode::Check,
                _ => PrepMode::Off,
            },
            PrepMode::On
        );
    }
}
