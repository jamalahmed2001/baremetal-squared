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

/// How table records are loaded for note-written. Flag-off must keep the mapped-read pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadMode {
    Pin,
    Plain,
    Safe,
}

fn load_mode(mapped_wanted: bool, records_readable: bool) -> LoadMode {
    if mapped_wanted {
        LoadMode::Pin
    } else if records_readable {
        LoadMode::Plain
    } else {
        LoadMode::Safe
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn append_table_written(
        &self,
        heap: &Rc<NativeHeap<B>>,
        span: Range<usize>,
        written: &mut Vec<usize>,
    ) {
        let memo = mode();
        if memo == PrepMode::Off {
            self.scan_written(heap, span, written);
            return;
        }

        let first = written.len();
        let table = (heap.start, Rc::as_ptr(heap).cast(), span.start, span.end);
        let deps = self.batch_dependencies();
        if !span.is_empty()
            && let Some(mut memoed) = self.clean_tables.written(table, deps)
        {
            let mut loaded = Vec::new();
            self.load_written_into(heap, span.clone(), &mut loaded);
            if loaded.as_slice() != memoed.records.as_slice() {
                memoed.records.clear();
                memoed.records.extend_from_slice(&loaded);
                memoed.keys.clear();
                append_keys(loaded.iter().copied(), &mut memoed.keys);
            }
            written.extend_from_slice(&memoed.keys);
        } else {
            self.scan_written(heap, span.clone(), written);
        }
        if memo == PrepMode::Check {
            let mut reference = Vec::new();
            self.scan_written(heap, span.clone(), &mut reference);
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

    fn scan_written(&self, heap: &NativeHeap<B>, span: Range<usize>, keys: &mut Vec<usize>) {
        let mut records = Vec::new();
        self.load_written_into(heap, span, &mut records);
        append_keys(records.into_iter(), keys);
    }

    fn load_written_into(&self, heap: &NativeHeap<B>, span: Range<usize>, out: &mut Vec<[u8; 12]>) {
        let step = Self::step(heap.kind);
        let start = (heap.start + (span.start as u64) * step) as usize;
        let len = span.len().saturating_mul(step as usize);
        match load_mode(super::super::mapped_read::wanted(), self.records_readable(heap)) {
            LoadMode::Pin => {
                let _ = super::super::mapped_read::with_pinned_title(&self.memory, start, len, || {
                    // SAFETY: pin covers the visit span.
                    out.extend(unsafe { Self::load_written_records(heap, span.clone()) });
                });
            }
            LoadMode::Plain => {
                // SAFETY: records_readable covers the heap's entire range, including this span.
                out.extend(unsafe { Self::load_written_records(heap, span) });
            }
            LoadMode::Safe => {
                #[cfg(target_os = "macos")]
                let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
                out.extend(Self::table_records(heap, span));
            }
        }
    }

    unsafe fn load_written_records(
        heap: &NativeHeap<B>,
        span: Range<usize>,
    ) -> impl Iterator<Item = [u8; 12]> + Clone + use<B> {
        let (start, step) = (heap.start, Self::step(heap.kind));
        span.map(move |index| {
            // SAFETY: the caller guarantees this slot is readable (pin or records_readable).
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
    use super::{LoadMode, load_mode};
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

    #[test]
    fn note_written_off_keeps_mapped_read_pin_over_plain_loads() {
        assert_eq!(load_mode(true, true), LoadMode::Pin);
        assert_eq!(load_mode(true, false), LoadMode::Pin);
        assert_eq!(load_mode(false, true), LoadMode::Plain);
        assert_eq!(load_mode(false, false), LoadMode::Safe);
    }
}
