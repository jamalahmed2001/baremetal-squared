//! The mirroring side of `BAREMETAL_DESC_SITES` (#536): the host learns what
//! the title changed in its descriptor heaps at record time, from the writes
//! its instrumented store sites and bulk-copy imports announce
//! (`baremetal_core::desc_writes`), instead of discovering it by rescanning
//! every bound table at submission time.
//!
//! `remirror_tables` keeps its scan unchanged; what the announces add is the
//! proof a table's records cannot have changed since it was last scanned: the
//! scan takes [`SpanGens`] *before* it reads any record, and the table's clean
//! mark survives submissions while the generations it read still hold. A
//! rescan is what the path without the switch always does, so the mirroring is
//! equivalent: an announce never changes what a scan would find, only whether
//! one needs to run.
//!
//! `check` keeps every scan and counts what the announces missed — entries a
//! scan found changed although no write had announced them since the last
//! scan — the acceptance evidence that the site map is complete on a run.

use std::sync::atomic::{AtomicU64, Ordering};

/// How the switch is read (`BAREMETAL_DESC_SITES`): off, on, check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    /// What `BAREMETAL_DESC_SITES` holds: `1` on, `check` for the always-scan
    /// comparison, anything else off (a warning the switch registry gives).
    pub fn from_switch() -> Self {
        match baremetal_core::switches::DESC_SITES.var().as_deref() {
            Ok("1") => Self::On,
            Ok("check") => Self::Check,
            _ => Self::Off,
        }
    }

    /// Heaps register their ranges and tables take write-generation snapshots.
    pub fn announce(self) -> bool {
        self != Self::Off
    }

    /// Tables whose chunks did not move skip the rescan.
    pub fn skip_scans(self) -> bool {
        self == Self::On
    }
}

/// A clean mark survives at most this many submissions before the next full
/// rescan, whatever the generations say: a bound on the staleness a write
/// path the site map missed could add (one `check` run must show none; without
/// it this keeps the worst case to today's behaviour, one scan late).
pub const RESCAN_EVERY: u64 = 256;

/// The write generations of the chunks covering a table's span, read *before*
/// its records: the mark that proves no write reached the span since.
#[derive(Clone, Debug)]
pub struct SpanGens {
    range: baremetal_core::desc_writes::Range,
    first_chunk: usize,
    gens: Vec<u64>,
}

impl SpanGens {
    /// The generations of the chunks covering entries `at..end` of `range`'s
    /// heap (`step` bytes an entry), or `None` when the span reaches past the
    /// generations (the heap is not announcable; the table is never skipped).
    pub fn new(
        range: Option<baremetal_core::desc_writes::Range>,
        at: usize,
        end: usize,
        step: u64,
    ) -> Option<Self> {
        let range = range?;
        let gens = range.snapshot(at * step as usize, end * step as usize)?;
        Some(Self {
            range,
            first_chunk: at * step as usize / baremetal_core::desc_writes::CHUNK,
            gens,
        })
    }

    /// Whether no write announced itself in this span's chunks since they
    /// were read.
    pub fn current(&self) -> bool {
        self.gens
            .iter()
            .enumerate()
            .all(|(i, g)| self.range.chunk_gen(self.first_chunk + i) == *g)
    }

    /// How many of this span's chunks a write announced since `previous` read
    /// them (the announces between the two scans, for the check's counts).
    pub fn announced_since(&self, previous: &SpanGens) -> usize {
        self.gens
            .iter()
            .zip(&previous.gens)
            .filter(|(now, was)| now != was)
            .count()
    }

    /// Whether the chunk holding entry `index` (`step` bytes an entry) was
    /// written since `previous` read it; a chunk the earlier scan never read
    /// counts as written (the comparison is only asked of spans that match).
    pub fn wrote_entry_since(&self, previous: &SpanGens, index: usize, step: usize) -> bool {
        let chunk = index * step / baremetal_core::desc_writes::CHUNK;
        let now = self.gens.get(chunk.wrapping_sub(self.first_chunk));
        let was = previous.gens.get(chunk.wrapping_sub(previous.first_chunk));
        match (now, was) {
            (Some(now), Some(was)) => now != was,
            _ => true,
        }
    }
}

// The `check` counts of one submission.
static CHANGED_WITHOUT_ANNOUNCE: AtomicU64 = AtomicU64::new(0);
static WOULD_SKIP: AtomicU64 = AtomicU64::new(0);
static ANNOUNCED_CHUNKS: AtomicU64 = AtomicU64::new(0);

/// An entry a scan found changed although no write announced it since the last
/// scan: the site map's misses, the count a `check` run must bring to 0.
pub fn note_changed_without_announce() {
    CHANGED_WITHOUT_ANNOUNCE.fetch_add(1, Ordering::Relaxed);
}

/// A scanned table whose generations still held: `1` would have skipped it.
pub fn note_would_skip() {
    WOULD_SKIP.fetch_add(1, Ordering::Relaxed);
}

/// Writes that reached the chunks of a scanned table since its last scan.
pub fn note_announced_chunks(count: usize) {
    ANNOUNCED_CHUNKS.fetch_add(count as u64, Ordering::Relaxed);
}

/// The `check` counts waiting for the next [`report`]: entries changed
/// without an announce, tables `1` would have skipped, announced chunks.
pub fn counts() -> (u64, u64, u64) {
    (
        CHANGED_WITHOUT_ANNOUNCE.load(Ordering::Relaxed),
        WOULD_SKIP.load(Ordering::Relaxed),
        ANNOUNCED_CHUNKS.load(Ordering::Relaxed),
    )
}

/// Reports the `check` counts of a submission and starts the next one's. Only
/// `check` counts, so this is silent in the other modes.
pub fn report(submission: u64) {
    let (missed, skipped, announced) = counts();
    // The next submission starts from zero; only the mirroring under the
    // host's lock counts, so nothing runs between the read and this.
    CHANGED_WITHOUT_ANNOUNCE.store(0, Ordering::Relaxed);
    WOULD_SKIP.store(0, Ordering::Relaxed);
    ANNOUNCED_CHUNKS.store(0, Ordering::Relaxed);
    if baremetal_core::switches::DESC_SITES.var().as_deref() != Ok("check") {
        return;
    }
    if missed > 0 {
        tracing::warn!(
            submission,
            missed,
            skipped,
            announced,
            "desc sites check: entries changed without an announce"
        );
    } else {
        tracing::info!(
            submission,
            skipped,
            announced,
            "desc sites check: every change announced"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // One table per process: each test picks a heap range the others do not
    // touch, and gives it back.
    struct Heap(baremetal_core::desc_writes::Range, u64);
    impl Drop for Heap {
        fn drop(&mut self) {
            baremetal_core::desc_writes::unregister(self.0, self.1);
        }
    }
    fn range(start: u64, chunks: u64) -> Heap {
        Heap(
            baremetal_core::desc_writes::register(start, start + chunks * 4096)
                .expect("a free slot"),
            start,
        )
    }

    #[test]
    fn a_span_is_current_until_a_write_announces_itself() {
        // Sixteen chunks; a span of 256 entries (8 KiB) covers the first two.
        let range = range(0x610_0000, 16);
        let span = SpanGens::new(Some(range.0), 0, 256, 32).expect("inside the heap");
        assert!(span.current());
        // A write into the span's second chunk: no longer current.
        baremetal_core::desc_writes::note_range((0x610_0000 + 4096 + 0x40) as usize, 32);
        assert!(!span.current());
        // A write outside the span leaves it alone.
        baremetal_core::desc_writes::note_range((0x610_0000 + 15 * 4096) as usize, 32);
        assert!(!span.current());
        // Re-read over more entries: the announce shows in the chunk both read.
        let whole = SpanGens::new(Some(range.0), 0, 1024, 32).expect("inside the heap");
        assert_eq!(whole.announced_since(&span), 1);
    }

    #[test]
    fn an_entrys_chunk_tells_whether_a_later_scan_saw_its_write() {
        let range = range(0x620_0000, 8);
        // 256 entries: 8 KiB, both chunks of the span.
        let first = SpanGens::new(Some(range.0), 0, 256, 32).expect("inside the heap");
        // Entry 3: the first chunk. Write it, then re-read the span.
        baremetal_core::desc_writes::note_range((0x620_0000 + 3 * 32) as usize, 32);
        let second = SpanGens::new(Some(range.0), 0, 256, 32).expect("inside the heap");
        assert!(second.wrote_entry_since(&first, 3, 32));
        // Entry 200: the second chunk, which no write reached.
        assert!(!second.wrote_entry_since(&first, 200, 32));
        // A shorter scan never read the second chunk: the announce is assumed.
        let short = SpanGens::new(Some(range.0), 0, 4, 32).expect("inside the heap");
        assert!(second.wrote_entry_since(&short, 200, 32));
    }

    #[test]
    fn a_span_past_the_generations_is_none() {
        let range = range(0x630_0000, 16);
        assert!(SpanGens::new(Some(range.0), 0, 4096, 32).is_none());
        assert!(SpanGens::new(None, 0, 4, 32).is_none());
    }
}
