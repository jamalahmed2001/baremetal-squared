//! `VICTORY_RAW_HEAP_PUBLISH`: publish Metal twin entries at write / heap memcpy; On skips remirror_tables (BareMetal #740).

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Check,
    On,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_RAW_HEAP_PUBLISH").ok().as_deref() {
            Some("1") => Mode::On,
            Some("check") => Mode::Check,
            _ => Mode::Off,
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "VICTORY_RAW_HEAP_PUBLISH: Metal descriptors at write / heap memcpy; On skips remirror_tables"
            );
        }
        m
    })
}

pub fn wanted() -> bool {
    mode() != Mode::Off
}

pub(crate) fn skips_remirror() -> bool {
    mode() == Mode::On
}

pub(crate) fn checking() -> bool {
    mode() == Mode::Check
}

#[derive(Clone, Copy, Debug)]
struct TwinCopy {
    heap_start: u64,
    src: usize,
    dst: usize,
    count: usize,
}

static PENDING: Mutex<Vec<TwinCopy>> = Mutex::new(Vec::new());
static COPIED: AtomicU64 = AtomicU64::new(0);
static PUBLISHED: AtomicU64 = AtomicU64::new(0);
static COMPARED: AtomicU64 = AtomicU64::new(0);
static DIFFERENCES: AtomicU64 = AtomicU64::new(0);

/// Heap memcpy/memmove: twin-copy when both ends are in the adopted view heap; always mark dst.
pub fn note_copy(dst: u64, src: u64, n: u64) {
    if !wanted() || n == 0 {
        return;
    }
    crate::native::store_sites::note_store(dst, n);
    let Some((start, count)) = adopted_span() else {
        return;
    };
    let step = 32u64;
    let end = start.saturating_add(count as u64 * step);
    let dst_end = dst.saturating_add(n);
    let src_end = src.saturating_add(n);
    if dst < start || dst_end > end || src < start || src_end > end {
        return;
    }
    if dst % step != 0 || src % step != 0 || n % step != 0 {
        return;
    }
    let dst_i = ((dst - start) / step) as usize;
    let src_i = ((src - start) / step) as usize;
    let slots = (n / step) as usize;
    if dst_i >= count || src_i >= count || dst_i + slots > count || src_i + slots > count {
        return;
    }
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(TwinCopy {
            heap_start: start,
            src: src_i,
            dst: dst_i,
            count: slots,
        });
}

fn adopted_span() -> Option<(u64, usize)> {
    let start = crate::native::store_sites::adopted_start()?;
    let count = crate::native::store_sites::adopted_count()?;
    Some((start, count))
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Apply queued twin copies; when On, publish leftover store marks (not via remirror_tables).
    pub(crate) fn raw_publish_flush(&self) {
        let copies = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
        if copies.is_empty() && !wanted() {
            return;
        }
        let mut covered = Vec::new();
        for c in &copies {
            if self.apply_twin_copy(*c) {
                COPIED.fetch_add(c.count as u64, Relaxed);
                covered.push((c.dst, c.dst + c.count));
            }
        }
        if mode() != Mode::On {
            return;
        }
        let Some((start, count)) = adopted_span() else {
            return;
        };
        let runs = crate::native::store_sites::take_span(start, 0, count);
        if runs.is_empty() {
            return;
        }
        let Some((heap, _)) = self.heap_at(start) else {
            return;
        };
        if heap.start != start {
            return;
        }
        let step = Self::step(heap.kind);
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        let mut n = 0u64;
        for (a, b) in runs {
            for index in a..b {
                if covered.iter().any(|&(lo, hi)| index >= lo && index < hi) {
                    continue;
                }
                let handle = heap.start + index as u64 * step;
                let record = record_at(handle);
                if record == [0; 12] {
                    continue;
                }
                if self.mirror_current(&heap, index, record, memory, epoch) {
                    continue;
                }
                let _ = self.mirror(handle);
                n += 1;
            }
        }
        if n != 0 {
            PUBLISHED.fetch_add(n, Relaxed);
        }
    }

    fn apply_twin_copy(&self, c: TwinCopy) -> bool {
        let Some((heap, _)) = self.heap_at(c.heap_start) else {
            return false;
        };
        if heap.start != c.heap_start || heap.kind != HeapKind::Resource {
            return false;
        }
        if c.src + c.count > heap.count || c.dst + c.count > heap.count {
            return false;
        }
        let mut captured = Vec::with_capacity(c.count);
        for i in 0..c.count {
            let src = c.src + i;
            let desc = self.backend.capture_descriptor(&heap.heap, src);
            let words = self.backend.argument_words(&heap.heap, src).unwrap_or([0; 3]);
            let stamp = heap.mirrored.borrow().get(&src).cloned();
            let title_view = heap.title_views.borrow().get(&src).copied();
            captured.push((desc, words, stamp, title_view));
        }
        for (i, (desc, words, stamp, title_view)) in captured.into_iter().enumerate() {
            let dst = c.dst + i;
            self.backend.write_descriptor(&heap.heap, dst, &desc);
            if checking() {
                self.raw_publish_compare_slot(&heap, dst, words);
            }
            if let Some(stamp) = stamp {
                heap.mark_mirrored(dst, stamp);
            } else {
                heap.mirrored.borrow_mut().remove(&dst);
            }
            self.set_title_view(&heap, dst, title_view);
            heap.pending_mirror.borrow_mut().remove(&dst);
        }
        true
    }

    pub(crate) fn raw_publish_compare_slot(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        expected: [u64; 3],
    ) {
        if !checking() {
            return;
        }
        let Some(actual) = self.backend.argument_words(&heap.heap, index) else {
            return;
        };
        let compared = COMPARED.fetch_add(1, Relaxed) + 1;
        if actual != expected {
            DIFFERENCES.fetch_add(1, Relaxed);
            tracing::warn!(
                heap = heap.start,
                index,
                ?expected,
                ?actual,
                "raw heap publish check: argument word difference"
            );
        }
        if compared == 1 || compared.is_multiple_of(4096) {
            tracing::info!(
                compared,
                differences = DIFFERENCES.load(Relaxed),
                twin_copied = COPIED.load(Relaxed),
                mark_published = PUBLISHED.load(Relaxed),
                "raw heap publish check"
            );
        }
    }
}

#[cfg(test)]
pub(crate) fn queue_twin_copy_for_test(heap_start: u64, src: usize, dst: usize, count: usize) {
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(TwinCopy {
            heap_start,
            src,
            dst,
            count,
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::mirror_tests::Recording;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use victory_backend::resources::HeapKind;

    #[test]
    fn note_copy_without_adopted_heap_is_quiet() {
        let before = PENDING.lock().unwrap().len();
        note_copy(0x1000, 0x2000, 32);
        let after = PENDING.lock().unwrap().len();
        if !wanted() {
            assert_eq!(before, after);
        }
    }

    #[test]
    fn twin_copy_replays_source_words_onto_dest_slot() {
        let mut slots = [0u32; 16];
        let start = slots.as_mut_ptr() as u64;
        let h = NativeHost::new(Recording::default());
        h.memory.mapped(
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
        let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
        crate::descriptor::record(start, crate::descriptor::View::Constant(0x7000_0000, 256));
        assert!(h.mirror(start).unwrap());
        let src_words = h.backend.argument_words(&heap.heap, 0).unwrap();
        assert_ne!(src_words, [0; 3]);
        // Title memcpy of the 32-byte slot onto index 1.
        unsafe {
            std::ptr::copy_nonoverlapping(slots.as_ptr(), slots.as_mut_ptr().add(8), 8);
        }
        queue_twin_copy_for_test(start, 0, 1, 1);
        h.raw_publish_flush();
        assert_eq!(h.backend.argument_words(&heap.heap, 1), Some(src_words));
        drop(heap);
    }
}
