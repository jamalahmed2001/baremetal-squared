//! Covered-span remirror reuse within one execute (`VICTORY_TABLE_REUSE=1`, off by default).
//!
//! Belobug's collision-checked descriptor-table reuse: once `[at, end)` of a heap has been
//! remirrored in this submission, a later request whose span is covered skips the walk.

use std::cell::RefCell;

#[derive(Default)]
pub(crate) struct Seen {
    /// Per heap start: remirrored half-open spans this execute.
    spans: RefCell<Vec<(u64, usize, usize)>>,
}

impl Seen {
    pub fn clear(&self) {
        self.spans.borrow_mut().clear();
    }

    /// Whether `[at, end)` is already covered by a remirrored span on `heap`.
    pub fn covers(&self, heap: u64, at: usize, end: usize) -> bool {
        if end <= at {
            return true;
        }
        self.spans
            .borrow()
            .iter()
            .any(|&(h, a, b)| h == heap && a <= at && end <= b)
    }

    pub fn mark(&self, heap: u64, at: usize, end: usize) {
        if end <= at {
            return;
        }
        let mut spans = self.spans.borrow_mut();
        // Extend an existing span on the same heap when they overlap or touch.
        for (h, a, b) in spans.iter_mut() {
            if *h == heap && at <= *b && *a <= end {
                *a = (*a).min(at);
                *b = (*b).max(end);
                return;
            }
        }
        spans.push((heap, at, end));
    }
}

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_TABLE_REUSE");
        if on {
            tracing::info!(
                "covered table spans reused within one execute (VICTORY_TABLE_REUSE=1)"
            );
        }
        on
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_reuse_skips_covered_span() {
        let seen = Seen::default();
        assert!(!seen.covers(0x100, 0, 16));
        seen.mark(0x100, 0, 32);
        assert!(seen.covers(0x100, 0, 16));
        assert!(seen.covers(0x100, 8, 24));
        assert!(!seen.covers(0x100, 0, 40));
        assert!(!seen.covers(0x200, 0, 16));
        seen.mark(0x100, 24, 48);
        assert!(seen.covers(0x100, 0, 48), "overlapping marks merge");
        seen.clear();
        assert!(!seen.covers(0x100, 0, 16));
    }
}
