//! Record-time write announces for the title's descriptor heaps (#536).
//!
//! The title copies descriptor records into its shader-visible heaps with plain
//! stores (`memcpy` bulk plus inline vector-swap tails), so no device call tells
//! the host what changed: today `remirror_tables` discovers writes by reading
//! and comparing the records again at submission time. With
//! `BAREMETAL_DESC_SITES` the loader instruments the title's own store sites
//! (the descriptor-site approach credited on #280) and interposes its
//! `memcpy`/`memmove`/`memset` imports; each write announces itself by bumping
//! a generation, and the mirroring path learns what changed at record time.
//!
//! Granularity is one generation per 4 KiB chunk of heap memory (the chunk of a
//! write is the chunk of its first byte): a chunk generation is a plain counter
//! of the writes that reached it, never reset, so no announce can be lost to a
//! race — a consumer that reads a generation before it reads the records picks
//! up every write whose bump it has seen, and one whose bump lands too early
//! (the notes store bytes first, bump second) is seen by the next submission.
//! False dirt (a bump for bytes a scan then finds unchanged, or a write racing
//! a scan) only costs a rescan, which is what the unannounced path always does.
//!
//! Producers: the lift's store-site notes (which reach
//! [`note_range`] through the note hook the host installs) and the
//! `memcpy`/`memmove`/`memset` wrappers. Consumer: the GPU host's mirroring
//! path ([`Range::snapshot`], [`Range::chunk_gen`]). Registration happens under
//! the host's lock when a heap is made; the producers read the table
//! lock-free.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The chunk size of the write generations: one generation counter per this
/// many bytes of heap memory.
pub const CHUNK: usize = 4096;

/// How many heap ranges the lock-free table holds. A heap that does not fit
/// (more live than this) is not announcable: its tables are never marked clean
/// across submissions, and every submission rescans them, as without the
/// switch.
pub const MAX_RANGES: usize = 64;

/// The size of one table entry in bytes; also the store-site stubs' stride.
pub const ENTRY_SIZE: usize = 24;

/// One registered heap: its byte range in title memory and the address of its
/// chunk-generation array. `repr(C)` for the store-site stubs, which read these
/// fields at fixed offsets and take `gens` as a raw address. A free slot holds
/// zeroes, which the producers' range check (`dst < start || dst >= end`)
/// never matches: no `dst` is below 0, and every `dst` is at or above `end == 0`.
#[repr(C)]
pub struct Entry {
    /// First byte of the heap's descriptor records; 0 when the slot is free.
    pub start: AtomicU64,
    /// One past the last byte of the heap's descriptor records; 0 when free.
    pub end: AtomicU64,
    /// The chunk-generation array's address; 0 until published and on free.
    pub gens: AtomicU64,
}

/// The table the producers scan. Its address, and [`LIVE`]'s, are baked into
/// the loader's store-site stubs at patch time.
static TABLE: [Entry; MAX_RANGES] = [const {
    Entry {
        start: AtomicU64::new(0),
        end: AtomicU64::new(0),
        gens: AtomicU64::new(0),
    }
}; MAX_RANGES];

/// How many leading entries of [`TABLE`] the stubs scan. Never decreases; free
/// slots inside it are reused before the count grows.
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// The address of the entry table and of its live count, for the store-site
/// stubs the loader emits. The table is all-zero until the first heap is
/// registered, and the stubs announce nothing then.
pub fn table() -> (*const Entry, *const AtomicUsize) {
    (TABLE.as_ptr(), &LIVE)
}

/// A registered heap's write generations: the index of its [`TABLE`] entry. A
/// handle stays valid (its slot never moves) until the heap is unregistered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range(usize);

impl Range {
    /// The generations of the chunks covering byte range `first..end` of this
    /// heap (entry-relative byte indices, as `at * step .. end * step`), read
    /// now: the snapshot a scan takes *before* it reads any record, so a write
    /// whose bump the snapshot has seen cannot be missed by that scan, and one
    /// whose bump it has not seen dirties the next. `None` when the range is
    /// wider than the heap (the caller falls back to the unannounced path).
    pub fn snapshot(&self, first: usize, end: usize) -> Option<Vec<u64>> {
        let bytes = self.bytes()?;
        (end <= bytes && first < end).then(|| {
            (first / CHUNK..end.div_ceil(CHUNK))
                .map(|c| self.chunk_gen(c))
                .collect()
        })
    }

    /// Chunk `c`'s write generation now.
    pub fn chunk_gen(&self, c: usize) -> u64 {
        // SAFETY: a registered range's generation array is allocated with its
        // entry and never freed (freed slots leak theirs; a stub may still
        // hold the address mid-write), so the address stays valid for the
        // process's life; `c` is within the array whenever the caller took it
        // from a span of a registered heap.
        unsafe {
            let gens = TABLE[self.0].gens.load(Ordering::Relaxed) as *const AtomicU64;
            (*gens.add(c)).load(Ordering::Relaxed)
        }
    }

    /// The heap's byte length, or `None` when this slot is free.
    fn bytes(&self) -> Option<usize> {
        let e = &TABLE[self.0];
        let start = e.start.load(Ordering::Relaxed) as usize;
        let end = e.end.load(Ordering::Relaxed) as usize;
        let gens = e.gens.load(Ordering::Relaxed) as usize;
        (start != 0 && end > start && gens != 0).then_some(end - start)
    }
}

/// Registers the byte range `start..end` of title memory as a descriptor heap
/// whose writes announce themselves, allocating its chunk generations. Call
/// under the host's lock; `None` when the table is full (the heap then stays on
/// the always-rescan path).
pub fn register(start: u64, end: u64) -> Option<Range> {
    if end <= start || start == 0 {
        return None;
    }
    let live = LIVE.load(Ordering::Relaxed);
    let slot = (0..live)
        .find(|&i| TABLE[i].start.load(Ordering::Relaxed) == 0)
        .unwrap_or(live);
    if slot >= MAX_RANGES {
        return None;
    }
    let chunks = (end - start).div_ceil(CHUNK as u64) as usize;
    // Leaked on unregister, on purpose: a store-site stub may still hold the
    // address mid-write; a reused slot allocates a fresh array.
    let gens: &'static [AtomicU64] = Box::leak(
        std::iter::repeat_with(|| AtomicU64::new(0))
            .take(chunks)
            .collect::<Box<[AtomicU64]>>(),
    );
    let e = &TABLE[slot];
    e.start.store(start, Ordering::Relaxed);
    e.end.store(end, Ordering::Relaxed);
    e.gens.store(gens.as_ptr() as u64, Ordering::Relaxed);
    if slot == live {
        LIVE.store(slot + 1, Ordering::Release);
    }
    Some(Range(slot))
}

/// Unregisters the heap at `start` behind `range`, freeing its slot for reuse
/// (the slot itself never moves, so other heaps' handles stay valid). Call
/// under the host's lock; a mismatch (a double release, or the host's heap
/// already gone) changes nothing.
pub fn unregister(range: Range, start: u64) {
    if TABLE[range.0].start.load(Ordering::Relaxed) != start {
        return;
    }
    TABLE[range.0].start.store(0, Ordering::Relaxed);
    TABLE[range.0].end.store(0, Ordering::Release);
}

/// Announces a write of `len` bytes at `dst`. Call after the store so a
/// consumer that reads the generation (Release→Acquire) before the records
/// sees the new bytes. Bumps every chunk covering `dst..dst+len`.
pub fn note_range(dst: usize, len: usize) {
    if len == 0 {
        return;
    }
    // `BAREMETAL_DESC_SITES=off` (no heaps registered): one relaxed load, return.
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let live = LIVE.load(Ordering::Acquire);
    for e in TABLE.iter().take(live) {
        let start = e.start.load(Ordering::Relaxed) as usize;
        let end = e.end.load(Ordering::Relaxed) as usize;
        if dst < start || dst >= end {
            continue;
        }
        let gens = e.gens.load(Ordering::Relaxed) as *const AtomicU64;
        let first = (dst - start) / CHUNK;
        let last = (dst.saturating_add(len - 1) - start) / CHUNK;
        let top = (end - start).div_ceil(CHUNK) - 1;
        // SAFETY: `first` and the clamped `last` are within this entry's array:
        // dst is inside the range and len is not zero.
        unsafe {
            for c in first..=last.min(top) {
                (*gens.add(c)).fetch_add(1, Ordering::Release);
            }
        }
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // One table per process: tests pick heap ranges the others do not touch.
    fn heap(start: u64, bytes: u64) -> Range {
        register(start, start + bytes).expect("a free slot")
    }

    #[test]
    fn registers_notes_and_snapshots_chunks() {
        let start = 0x100_0000;
        let range = heap(start, 8 * CHUNK as u64);
        assert_eq!(range.chunk_gen(0), 0);
        // A write in the first chunk.
        note_range(start as usize + 0x10, 32);
        assert_eq!(range.chunk_gen(0), 1);
        // A bulk write across three chunks bumps each (and only those).
        note_range(start as usize + CHUNK - 8, 2 * CHUNK);
        assert_eq!(range.chunk_gen(0), 2);
        assert_eq!(range.chunk_gen(1), 1);
        assert_eq!(range.chunk_gen(2), 1);
        assert_eq!(range.chunk_gen(3), 0);
        // A write outside every heap bumps nothing.
        note_range(0x7fff_0000_0000, 4096);
        assert_eq!(range.chunk_gen(0), 2);
        // The snapshot reads the generations the scan will compare against.
        let snapshot = range.snapshot(0, 2 * CHUNK).expect("inside");
        assert_eq!(snapshot, vec![2, 1]);
        // Out of the heap, or empty: no snapshot.
        assert_eq!(range.snapshot(0, 100 * CHUNK), None);
        assert_eq!(range.snapshot(CHUNK, CHUNK), None);
    }

    #[test]
    fn unregister_frees_a_slot_other_handles_keep() {
        let a_start = 0x200_0000;
        let b_start = 0x200_0000 + 0x10_0000;
        let a = heap(a_start, CHUNK as u64);
        let b = heap(b_start, 3 * CHUNK as u64);
        let (a_slot, b_slot) = (a.0, b.0);
        assert_ne!(a_slot, b_slot);
        unregister(a, a_start);
        // The other heap's handle is untouched by the removal.
        note_range((b_start + CHUNK as u64 + 5) as usize, 32);
        assert_eq!(b.chunk_gen(1), 1);
        // A double release changes nothing.
        unregister(a, a_start);
        assert_eq!(b.chunk_gen(1), 1);
        // A release naming the wrong start changes nothing.
        unregister(b, a_start);
        assert_eq!(b.chunk_gen(1), 1);
        // The freed slot is reused first, and its generations start at zero.
        let c_start = 0x400_0000;
        let c = heap(c_start, CHUNK as u64);
        assert_eq!(c.0, a_slot);
        assert_eq!(c.chunk_gen(0), 0);
        unregister(b, b_start);
        unregister(c, c_start);
    }

    #[test]
    fn rejects_empty_ranges() {
        assert_eq!(register(0x500_0000, 0x500_0000), None);
        assert_eq!(register(0x500_0000, 0x4ff_0000), None);
        assert_eq!(register(0, 0x1000), None);
    }

    #[test]
    fn a_store_at_the_chunk_tail_bumps_both_chunks() {
        // A 32-byte write starting 16 bytes before the boundary covers the last
        // 16 of chunk 0 and the first 16 of chunk 1 — both must bump (#536).
        let start = 0x550_0000;
        let range = heap(start, 4 * CHUNK as u64);
        note_range(start as usize + CHUNK - 16, 32);
        assert_eq!(range.chunk_gen(0), 1);
        assert_eq!(range.chunk_gen(1), 1);
        assert_eq!(range.chunk_gen(2), 0);
        unregister(range, start);
    }
}
