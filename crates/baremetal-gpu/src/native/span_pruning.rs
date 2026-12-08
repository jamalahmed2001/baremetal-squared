//! Retirement of idle stitched span buffers (#8).

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{DescriptorBackend, IDLE_SPANS, NativeHost};

static RETIRED: AtomicU64 = AtomicU64::new(0);
static RETIRED_BYTES: AtomicU64 = AtomicU64::new(0);

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn prune_idle_spans(&self, now: u64) -> usize {
        if !self.span_prune || self.spans.borrow().len() <= IDLE_SPANS {
            return 0;
        }
        let frame = crate::frame::current();
        if self.last_span_prune_frame.get() == Some(frame) {
            return 0;
        }
        self.last_span_prune_frame.set(Some(frame));
        #[cfg(test)]
        self.span_prune_runs.set(self.span_prune_runs.get() + 1);

        // Descriptor entries can keep resolved addresses between submissions. Honor
        // every tracked span reference regardless of the heap kind. Root views instead
        // record title addresses. Submission preparation resolves them again and keeps
        // the resolved buffers with the GPU work that uses them.
        let mut shown = HashSet::new();
        for heap in self.heaps.borrow().iter() {
            shown.extend(heap.spanned.borrow().values().map(|&(key, _)| key));
        }

        let mut spans = self.spans.borrow_mut();
        let excess = spans.len() - IDLE_SPANS;
        let mut idle: Vec<_> = spans
            .iter()
            .filter(|&(&key, span)| !shown.contains(&key) && span.used < now)
            .map(|(&key, span)| (span.used, key))
            .collect();
        idle.sort_unstable();

        let mut pruned = 0;
        let mut pruned_bytes = 0;
        for (_, key) in idle.into_iter().take(excess) {
            if let Some(old) = spans.remove(&key) {
                self.retired_spans
                    .borrow_mut()
                    .push_back((now, self.backend.work_mark(), old.buf));
                pruned += 1;
                pruned_bytes += key.1 as u64;
            }
        }
        if pruned != 0 {
            RETIRED.fetch_add(pruned as u64, Relaxed);
            RETIRED_BYTES.fetch_add(pruned_bytes, Relaxed);
        }
        pruned
    }
}

/// The cumulative count and range size handed to the span retirement queue.
#[cfg(target_os = "macos")]
pub(in crate::native) fn retired_totals() -> (u64, u64) {
    (RETIRED.load(Relaxed), RETIRED_BYTES.load(Relaxed))
}
