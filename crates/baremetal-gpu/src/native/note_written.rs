use super::super::command_verify::PrepMode;
use super::*;
use crate::descriptor::{self, View};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Matches `baremetal_recomp::marks` (view-heap store Marks contract).
pub(super) const MARKS_SLOT_BYTES: u64 = 32;
pub(super) const MARKS_CHUNK_SLOTS: u32 = 1024;
pub(super) const MARKS_MAX_SLOTS: u32 = 1_048_576;
const MARKS_SLOT_WORDS: usize = (MARKS_MAX_SLOTS as usize) / 64;
const MARKS_CHUNK_WORDS: usize = (MARKS_MAX_SLOTS as usize / MARKS_CHUNK_SLOTS as usize) / 64;

/// `#[repr(C)]` Marks the store stub writes; layout must stay aligned with recomp.
#[repr(C)]
#[derive(Clone)]
pub(super) struct ViewHeapMarks {
    pub heap_first_byte: u64,
    pub heap_len_bytes: u64,
    pub chunks: [u64; MARKS_CHUNK_WORDS],
    pub slots: [u64; MARKS_SLOT_WORDS],
}

impl ViewHeapMarks {
    pub(super) fn new(heap_first_byte: u64, heap_len_bytes: u64) -> Self {
        Self {
            heap_first_byte,
            heap_len_bytes,
            chunks: [0; MARKS_CHUNK_WORDS],
            slots: [0; MARKS_SLOT_WORDS],
        }
    }

    pub(super) fn slot_count(&self) -> u32 {
        ((self.heap_len_bytes / MARKS_SLOT_BYTES) as u32).min(MARKS_MAX_SLOTS)
    }

    pub(super) fn mark_slot(&mut self, slot: u32) {
        if slot >= self.slot_count() {
            return;
        }
        self.slots[(slot / 64) as usize] |= 1u64 << (slot % 64);
        let chunk = slot / MARKS_CHUNK_SLOTS;
        self.chunks[(chunk / 64) as usize] |= 1u64 << (chunk % 64);
    }

    pub(super) fn slot_dirty(&self, slot: u32) -> bool {
        if slot >= MARKS_MAX_SLOTS {
            return false;
        }
        self.slots[(slot / 64) as usize] & (1u64 << (slot % 64)) != 0
    }

    pub(super) fn dirty_slots(&self) -> Vec<u32> {
        let n = self.slot_count();
        (0..n).filter(|&s| self.slot_dirty(s)).collect()
    }

    pub(super) fn clear_slot(&mut self, slot: u32) {
        if slot >= MARKS_MAX_SLOTS {
            return;
        }
        self.slots[(slot / 64) as usize] &= !(1u64 << (slot % 64));
    }
}

/// Store+mark stub effect (allocation-free). False → fall back to the full scan.
pub(super) fn note_store(
    marks: &mut ViewHeapMarks,
    heap_first_byte: u64,
    heap_len_bytes: u64,
    dest: u64,
) -> bool {
    if heap_len_bytes == 0 || heap_len_bytes % MARKS_SLOT_BYTES != 0 {
        return false;
    }
    if dest < heap_first_byte || dest >= heap_first_byte.saturating_add(heap_len_bytes) {
        return false;
    }
    let off = dest - heap_first_byte;
    if off % MARKS_SLOT_BYTES != 0 {
        return false;
    }
    let slot = (off / MARKS_SLOT_BYTES) as u32;
    if slot >= MARKS_MAX_SLOTS || slot >= (heap_len_bytes / MARKS_SLOT_BYTES) as u32 {
        return false;
    }
    marks.heap_first_byte = heap_first_byte;
    marks.heap_len_bytes = heap_len_bytes;
    marks.mark_slot(slot);
    true
}

/// Fail closed: Marks for another heap / empty → `None` (keep the full scan).
pub(super) fn decode_for_heap<'a>(
    marks: &'a ViewHeapMarks,
    heap_first_byte: u64,
    heap_len_bytes: u64,
) -> Option<&'a ViewHeapMarks> {
    if marks.heap_len_bytes == 0
        || marks.heap_len_bytes % MARKS_SLOT_BYTES != 0
        || marks.heap_first_byte != heap_first_byte
        || marks.heap_len_bytes != heap_len_bytes
    {
        return None;
    }
    Some(marks)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MarksVerifyReport {
    pub missed: u32,
    pub invented: u32,
}

impl MarksVerifyReport {
    pub(super) fn agree(self) -> bool {
        self.missed == 0 && self.invented == 0
    }
}

/// Shadow-verify Marks vs the same frame's full-scan dirty slots.
pub(super) fn verify_marks(marks: &ViewHeapMarks, scan_dirty: &[u32]) -> MarksVerifyReport {
    let n = marks.slot_count();
    let mut scan_bits = vec![0u64; MARKS_SLOT_WORDS];
    for &slot in scan_dirty {
        if slot < n {
            scan_bits[(slot / 64) as usize] |= 1u64 << (slot % 64);
        }
    }
    let words = (n as usize).div_ceil(64).min(MARKS_SLOT_WORDS);
    let mut missed = 0u32;
    let mut invented = 0u32;
    for w in 0..words {
        let m = marks.slots[w];
        let s = scan_bits[w];
        let last = if w + 1 == words && n % 64 != 0 {
            (1u64 << (n % 64)) - 1
        } else {
            u64::MAX
        };
        missed += (s & !m & last).count_ones();
        invented += (m & !s & last).count_ones();
    }
    MarksVerifyReport { missed, invented }
}

/// Loud gate: Marks active, full scan still running. Err keeps the scan's answer.
pub(super) fn shadow_verify_gate(
    marks: &ViewHeapMarks,
    scan_dirty: &[u32],
) -> Result<MarksVerifyReport, String> {
    let report = verify_marks(marks, scan_dirty);
    if report.agree() {
        return Ok(report);
    }
    Err(format!(
        "MARKS SHADOW-VERIFY MISMATCH: missed={} invented={} (full scan kept; Marks not trusted this frame)",
        report.missed, report.invented
    ))
}

/// Consume Marks for `span`: dirty slots that a full scan of the same span would also visit.
/// `None` when Marks cannot be decoded for this heap (caller keeps the full scan).
pub(super) fn consume_dirty_slots(
    marks: &ViewHeapMarks,
    heap_first_byte: u64,
    heap_len_bytes: u64,
    span: Range<usize>,
) -> Option<Vec<usize>> {
    let marks = decode_for_heap(marks, heap_first_byte, heap_len_bytes)?;
    let mut out = Vec::new();
    for slot in span {
        let s = slot as u32;
        if marks.slot_dirty(s) {
            out.push(slot);
        }
    }
    Some(out)
}

/// Take Marks dirty slots for `span` and clear those bits (active skip path).
/// `None` when Marks cannot be decoded (caller keeps the full scan).
pub(super) fn take_dirty_slots(
    marks: &mut ViewHeapMarks,
    heap_first_byte: u64,
    heap_len_bytes: u64,
    span: Range<usize>,
) -> Option<Vec<usize>> {
    decode_for_heap(marks, heap_first_byte, heap_len_bytes)?;
    let mut out = Vec::new();
    for slot in span {
        let s = slot as u32;
        if marks.slot_dirty(s) {
            out.push(slot);
            marks.clear_slot(s);
        }
    }
    Some(out)
}

/// Clear Marks bits for `span` after an active-mode shadow verify (streak / cool-off).
pub(super) fn clear_span_bits(marks: &mut ViewHeapMarks, span: Range<usize>) {
    for slot in span {
        marks.clear_slot(slot as u32);
    }
}

/// Consecutive agreeing shadow verifies before `BAREMETAL_MARKS=active` may skip the full scan.
pub(super) const MARKS_SKIP_AGREE_N: u32 = 16;
/// Submissions that stay on the full scan after any mismatch before the streak can rebuild.
pub(super) const MARKS_SKIP_COOL_OFF: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MarksMode {
    /// Gate unset: full scan only; Marks adds no work.
    Off,
    /// `BAREMETAL_MARKS=1|verify`: full scan always, then shadow verify.
    Shadow,
    /// `BAREMETAL_MARKS=active`: skip the full scan only after proof; else scan+verify.
    Active,
}

pub(super) fn marks_mode_from_value(value: Option<&str>) -> MarksMode {
    match value {
        Some("1") | Some("verify") => MarksMode::Shadow,
        Some("active") => MarksMode::Active,
        _ => MarksMode::Off,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct MarksSkipState {
    agree_streak: u32,
    cool_off: u32,
}

impl MarksSkipState {
    pub(super) fn may_skip(&self) -> bool {
        self.cool_off == 0 && self.agree_streak >= MARKS_SKIP_AGREE_N
    }

    pub(super) fn on_agree(&mut self) {
        if self.cool_off > 0 {
            self.cool_off -= 1;
            self.agree_streak = 0;
            return;
        }
        self.agree_streak = (self.agree_streak + 1).min(MARKS_SKIP_AGREE_N);
    }

    pub(super) fn on_mismatch(&mut self) {
        self.agree_streak = 0;
        self.cool_off = MARKS_SKIP_COOL_OFF;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MarksSubmission {
    /// Gate unset: full range scan, no Marks verify or skip.
    ScanOnly,
    /// Shadow, or active warmup/cool-off: full range scan then verify.
    ScanThenVerify,
    /// Active proven: Marks dirty set replaces the full range scan.
    MarksSkip,
}

/// Fail-closed choice for one remirror classify submission.
pub(super) fn marks_submission(mode: MarksMode, st: &MarksSkipState) -> MarksSubmission {
    match mode {
        MarksMode::Off => MarksSubmission::ScanOnly,
        MarksMode::Shadow => MarksSubmission::ScanThenVerify,
        MarksMode::Active if st.may_skip() => MarksSubmission::MarksSkip,
        MarksMode::Active => MarksSubmission::ScanThenVerify,
    }
}

#[cold]
pub(super) fn report_marks_mismatch(heap: u64, missed: u32, invented: u32) {
    static MISMATCHES: AtomicU64 = AtomicU64::new(0);
    let n = MISMATCHES.fetch_add(1, Relaxed) + 1;
    tracing::error!(
        mismatch = n,
        heap,
        missed,
        invented,
        "MARKS SHADOW-VERIFY MISMATCH: full scan kept; Marks not trusted this frame"
    );
}

#[cold]
pub(super) fn report_marks_skip_fallback(heap: u64, reason: &'static str) {
    tracing::error!(
        heap,
        reason,
        "MARKS ACTIVE SKIP FALLBACK: full scan kept; Marks not trusted this frame"
    );
}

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

    #[test]
    fn marks_consumer_matches_scan_dirty_slots() {
        let heap = 0x3000_0000u64;
        let len = 64 * MARKS_SLOT_BYTES;
        let mut marks = ViewHeapMarks::new(0, 0);
        assert!(note_store(&mut marks, heap, len, heap + 2 * MARKS_SLOT_BYTES));
        assert!(note_store(&mut marks, heap, len, heap + 7 * MARKS_SLOT_BYTES));
        let scan = vec![2u32, 7];
        assert!(shadow_verify_gate(&marks, &scan).is_ok());
        let consumed = consume_dirty_slots(&marks, heap, len, 0..16).unwrap();
        assert_eq!(consumed, vec![2usize, 7]);
        // Same state the full scan would report for those slots.
        assert_eq!(consumed, scan.iter().map(|&s| s as usize).collect::<Vec<_>>());
    }

    #[test]
    fn marks_shadow_verify_reports_one_slot_difference() {
        let mut marks = ViewHeapMarks::new(0x1000_0000, 32 * MARKS_SLOT_BYTES);
        marks.mark_slot(1);
        marks.mark_slot(2);
        let err = shadow_verify_gate(&marks, &[1, 3]).unwrap_err();
        assert!(err.contains("MARKS SHADOW-VERIFY MISMATCH"));
        let report = verify_marks(&marks, &[1, 3]);
        assert_eq!(report, MarksVerifyReport { missed: 1, invented: 1 });
        assert!(!report.agree());
    }

    #[test]
    fn undecodable_marks_fall_back_to_full_scan() {
        let marks = ViewHeapMarks::new(0x1000, 64 * MARKS_SLOT_BYTES);
        assert!(decode_for_heap(&marks, 0x2000, 64 * MARKS_SLOT_BYTES).is_none());
        assert!(consume_dirty_slots(&marks, 0x2000, 64 * MARKS_SLOT_BYTES, 0..4).is_none());
        let mut marks = ViewHeapMarks::new(0x1000, 64 * MARKS_SLOT_BYTES);
        assert!(take_dirty_slots(&mut marks, 0x2000, 64 * MARKS_SLOT_BYTES, 0..4).is_none());
    }

    #[test]
    fn marks_skip_not_taken_before_n_agrees() {
        let mode = MarksMode::Active;
        let mut st = MarksSkipState::default();
        for i in 0..MARKS_SKIP_AGREE_N {
            assert_eq!(
                marks_submission(mode, &st),
                MarksSubmission::ScanThenVerify,
                "skip must not arm before agree #{i}"
            );
            assert!(!st.may_skip());
            st.on_agree();
        }
        assert!(st.may_skip());
        assert_eq!(marks_submission(mode, &st), MarksSubmission::MarksSkip);
    }

    #[test]
    fn marks_skip_mismatch_returns_to_scan_next_submission_correct() {
        let mode = MarksMode::Active;
        let mut st = MarksSkipState::default();
        for _ in 0..MARKS_SKIP_AGREE_N {
            st.on_agree();
        }
        assert_eq!(marks_submission(mode, &st), MarksSubmission::MarksSkip);

        st.on_mismatch();
        assert!(!st.may_skip());
        assert_eq!(
            marks_submission(mode, &st),
            MarksSubmission::ScanThenVerify,
            "mismatch must fall back to the full scan immediately"
        );
        // Next submission stays on the scan (cool-off); that path is the correct answer.
        st.on_agree();
        assert_eq!(marks_submission(mode, &st), MarksSubmission::ScanThenVerify);
        assert_eq!(st.cool_off, MARKS_SKIP_COOL_OFF - 1);
        assert_eq!(st.agree_streak, 0);
    }

    #[test]
    fn marks_gate_unset_full_scan_marks_adds_no_work() {
        assert_eq!(marks_mode_from_value(None), MarksMode::Off);
        assert_eq!(marks_mode_from_value(Some("0")), MarksMode::Off);
        let mut st = MarksSkipState::default();
        for _ in 0..MARKS_SKIP_AGREE_N {
            st.on_agree();
        }
        assert_eq!(marks_submission(MarksMode::Off, &st), MarksSubmission::ScanOnly);
        assert_eq!(
            marks_submission(MarksMode::Shadow, &st),
            MarksSubmission::ScanThenVerify,
            "1|verify stays scan+verify and never skips"
        );
        assert_ne!(marks_mode_from_value(Some("1")), MarksMode::Active);
        assert_ne!(marks_mode_from_value(Some("verify")), MarksMode::Active);
        assert_eq!(marks_mode_from_value(Some("active")), MarksMode::Active);
    }
}
