//! The pool holds of `BAREMETAL_HOLD_UNTIL_FENCE` (#533): pool-backed blocks a title thread has
//! retired, kept from the title's allocator until the fence of their last submission finishes.
//!
//! The first form of the hold (PR #836) queued each block beside the own-buffer holds and let
//! every title-lock drop re-test every held block (`HeldMemory::is_ready`, a backend mutex and
//! a scan of the in-flight command buffers each). The A/B on PR #836 measured that shape at
//! about 39% of a world frame (mean wall 319.8 ms on, 230.7 off, residency identical), a cost
//! in the holder's own scanning, which the `lock_wait` metric does not count: it was never a
//! lock-contention story. Here the blocks wait in a queue of their own, in fence order, and the
//! front's fence decides for the whole queue: a title thread whose GPU work has not caught up
//! pays one fence check, not a walk of every held block.
//!
//! The hold itself is unchanged: the mark is taken when the block is retired, every submission
//! that could still write it was submitted before that (the host cleared its entries at the
//! release), and the block reaches the allocator through the same `take_ready_memory` drain, on
//! a title thread outside `TITLE` — the reuse happens later, never differently.

use crate::resource::RawMemory;

/// Retired pool-backed blocks waiting for the fence of their last submission, oldest first:
/// pushes hold the title lock, so the marks only grow and `work_done` of a later mark implies
/// `work_done` of every earlier one.
#[derive(Default)]
pub(in crate::native) struct FenceHolds(std::collections::VecDeque<(RawMemory, u64)>);

impl FenceHolds {
    /// Holds `memory` until the work submitted before its retirement has finished (`mark`).
    pub(in crate::native) fn push(&mut self, memory: RawMemory, mark: u64) {
        self.0.push_back((memory, mark));
    }

    /// Takes every block whose fence has finished. The front's fence decides for the queue
    /// (the marks only grow, and `work_done` is monotone in the mark): while it is unfinished,
    /// nothing is ready — one `done` call, no walk of held blocks and no queue rebuild — and
    /// once it is finished, so is every fence behind it, so the whole queue goes.
    pub(in crate::native) fn take_ready(
        &mut self,
        mut done: impl FnMut(u64) -> bool,
    ) -> Vec<RawMemory> {
        let Some(&(_, front)) = self.0.front() else {
            return Vec::new();
        };
        if !done(front) {
            return Vec::new();
        }
        self.0.drain(..).map(|(memory, _)| memory).collect()
    }

    /// Whether every held block's fence has been taken.
    pub(in crate::native) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Drop for FenceHolds {
    /// The backend is gone by the time the host drops, so a still-queued fence can no longer be
    /// proven complete: returning that memory would permit early reuse. Keep the pages mapped,
    /// as `HeldMemories::drop` keeps a pool-marked hold's (#863's rule).
    fn drop(&mut self) {
        for (memory, _) in self.0.drain(..) {
            tracing::warn!(
                at = format_args!("{:#x}", memory.address()),
                len = memory.len(),
                "native host dropped with an unresolved pool hold; keeping pages mapped"
            );
            std::mem::forget(memory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// Test memory that sets `freed` when it goes back to the allocator.
    fn block(freed: &std::sync::Arc<std::sync::atomic::AtomicBool>) -> RawMemory {
        let f = freed.clone();
        RawMemory::zeroed_with_drop(65536, 65536, move || {
            f.store(true, std::sync::atomic::Ordering::Release)
        })
    }

    /// The front's fence decides for the whole queue: an unfinished GPU pays one `done` call
    /// however many blocks are held — the per-block walk cost the first A/B of this change
    /// (PR #836) about 39% of a world frame — and a finished front drains everything at once.
    #[test]
    fn the_front_fence_decides_without_walking_the_queue() {
        let freed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut holds = FenceHolds::default();
        assert!(
            holds.take_ready(|_| unreachable!()).is_empty(),
            "an empty queue asks nothing"
        );
        holds.push(block(&freed), 5);
        holds.push(block(&freed), 6);
        holds.push(block(&freed), 7);
        let calls = Cell::new(0u32);
        let mut done = |mark: u64| {
            calls.set(calls.get() + 1);
            mark <= 4
        };
        assert!(
            holds.take_ready(&mut done).is_empty(),
            "work before mark 5 is unfinished"
        );
        assert_eq!(
            calls.get(),
            1,
            "the front's fence decides; no walk of the held blocks"
        );
        let mut done = |mark: u64| {
            calls.set(calls.get() + 1);
            mark <= 5
        };
        let ready = holds.take_ready(&mut done);
        assert_eq!(calls.get(), 2, "still one call, for the front");
        assert_eq!(
            ready.len(),
            3,
            "a finished front means every later fence is finished too"
        );
        assert!(holds.is_empty());
        drop(ready);
        assert!(freed.load(std::sync::atomic::Ordering::Acquire));
    }

    /// A still-held block keeps its pages at host teardown: its fence can no longer be proven
    /// complete, so the allocator must not get it (#863's teardown rule, for the queue).
    #[test]
    fn an_unfinished_hold_keeps_its_pages_at_teardown() {
        let freed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut holds = FenceHolds::default();
        holds.push(block(&freed), 5);
        drop(holds);
        assert!(
            !freed.load(std::sync::atomic::Ordering::Acquire),
            "an unresolved hold must not go back to the allocator"
        );
    }
}
