//! `VICTORY_STORE_SITES` (#43): mark descriptor slots the title writes (arm store-hook + memcpy),
//! and remirror only those slots instead of scanning bound tables.
//!
//! Off by default. On aarch64 with a rebuilt `librt` that exports `rt_store_hook_install_slot`,
//! every shared store into an armed heap range notes overlapping 32-byte slots. HLE memcpy/memmove
//! into the adopted heap do the same. PE jump patches are not used here: with `VICTORY_LIFT_DIR`
//! the title runs lifted ARM, so x86 site patches would not execute (`resolution.rs` caveat).
//!
//! `=1` / any value but `check`: remirror visits told slots only (fallback full scan every
//! `VICTORY_STORE_SITES_EVERY` frames, default 8). `=check`: full remirror as today (marks still
//! collected for coverage). Fail toward a full scan when the hook is missing, overflowed, or never
//! armed.

use std::sync::atomic::{
    AtomicPtr, AtomicU64, AtomicU8, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock, RwLock};

const CHUNK: usize = 128;
const STEP: u64 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    Use,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_STORE_SITES").ok().as_deref() {
        None | Some("" | "0") => Mode::Off,
        Some("check") => Mode::Check,
        Some(_) => Mode::Use,
    })
}

pub(crate) fn wanted() -> bool {
    mode() != Mode::Off
}

fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_STORE_SITES_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8)
            .max(1)
    })
}

#[repr(C)]
struct Marks {
    start: AtomicU64,
    len: AtomicU64,
    slots: AtomicPtr<AtomicU8>,
    chunks: AtomicPtr<AtomicU8>,
}

const _: () = assert!(size_of::<Marks>() == 32);

static MARKS: Marks = Marks {
    start: AtomicU64::new(0),
    len: AtomicU64::new(0),
    slots: AtomicPtr::new(std::ptr::null_mut()),
    chunks: AtomicPtr::new(std::ptr::null_mut()),
};

struct Adopted {
    start: u64,
    count: usize,
    slots: &'static [AtomicU8],
    chunks: &'static [AtomicU8],
}

static ADOPTED: RwLock<Option<Adopted>> = RwLock::new(None);
static SPARE: Mutex<Vec<(&'static [AtomicU8], &'static [AtomicU8])>> = Mutex::new(Vec::new());
static FALLBACK_AT: AtomicU64 = AtomicU64::new(0);
static SLOT_READY: AtomicUsize = AtomicUsize::new(0);

/// Whether remirror may trust told slots this submission (Use mode, hook ready, not a fallback frame).
pub(crate) fn use_marks() -> bool {
    if mode() != Mode::Use || MARKS.len.load(Relaxed) == 0 {
        return false;
    }
    if SLOT_READY.load(Acquire) == 0 {
        return false;
    }
    if victory_platform::watch::dirty_overflowed() || !victory_platform::watch::armed() {
        return false;
    }
    let frame = crate::frame::current();
    let every = every();
    if every > 0 && frame % every == 0 {
        FALLBACK_AT.store(frame, Relaxed);
        return false;
    }
    true
}

/// Start of the adopted view heap, if any (`VICTORY_STORE_SITES` / raw publish).
pub(crate) fn adopted_start() -> Option<u64> {
    let start = MARKS.start.load(Acquire);
    (MARKS.len.load(Relaxed) != 0).then_some(start)
}

/// Slot count of the adopted view heap.
pub(crate) fn adopted_count() -> Option<usize> {
    ADOPTED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|a| a.count)
}

fn adopt_wanted() -> bool {
    wanted()
        || matches!(
            std::env::var("VICTORY_RAW_HEAP_PUBLISH").ok().as_deref(),
            Some("1" | "check")
        )
}

/// Adopt the first shader-visible resource heap for slot marks.
pub(crate) fn adopt(start: u64, count: usize, kind_resource: bool) {
    if !adopt_wanted() || !kind_resource || count == 0 {
        return;
    }
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if adopted.is_some() {
        return;
    }
    let (slots, chunks) = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        match spare.iter().position(|(s, _)| s.len() == count) {
            Some(at) => spare.swap_remove(at),
            None => {
                let bytes = |n: usize| -> &'static [AtomicU8] {
                    Box::leak((0..n).map(|_| AtomicU8::new(0)).collect())
                };
                (bytes(count), bytes(count.div_ceil(CHUNK)))
            }
        }
    };
    for b in slots.iter().chain(chunks.iter()) {
        b.store(0, Relaxed);
    }
    MARKS.slots.store(slots.as_ptr().cast_mut(), Release);
    MARKS.chunks.store(chunks.as_ptr().cast_mut(), Release);
    MARKS.start.store(start, Release);
    MARKS.len.store(count as u64 * STEP, Release);
    *adopted = Some(Adopted {
        start,
        count,
        slots,
        chunks,
    });
    tracing::info!(
        start = format_args!("{start:#x}"),
        count,
        mode = ?mode(),
        every = every(),
        "VICTORY_STORE_SITES: marking stores into the view heap (arm store-hook + memcpy)"
    );
}

pub(crate) fn let_go(start: u64) {
    if MARKS.len.load(Relaxed) == 0 {
        return;
    }
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if adopted.as_ref().is_some_and(|a| a.start == start) {
        MARKS.len.store(0, Release);
        if let Some(a) = adopted.take() {
            SPARE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((a.slots, a.chunks));
        }
    }
}

/// Lift / host note: bytes `[addr, addr+n)` were written.
pub fn note_store(addr: u64, n: u64) {
    let len = MARKS.len.load(Acquire);
    if len == 0 || n == 0 {
        return;
    }
    let start = MARKS.start.load(Relaxed);
    let end = start.saturating_add(len);
    let write_end = addr.saturating_add(n);
    if write_end <= start || addr >= end {
        return;
    }
    let lo = addr.max(start);
    let hi = write_end.min(end);
    let first = ((lo - start) / STEP) as usize;
    let last = ((hi - start).saturating_sub(1) / STEP) as usize;
    // SAFETY: maps leaked for the adopted heap; indices in range by construction.
    unsafe {
        let slots = MARKS.slots.load(Relaxed);
        let chunks = MARKS.chunks.load(Relaxed);
        for slot in first..=last {
            (*slots.add(slot)).store(1, Release);
            (*chunks.add(slot / CHUNK)).store(1, Release);
        }
    }
}

/// Told slot runs in `[at, end)`, marks in that span cleared. Slots outside the span stay marked.
pub(crate) fn take_span(start: u64, at: usize, end: usize) -> Vec<(usize, usize)> {
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let Some(a) = adopted.as_ref().filter(|a| a.start == start) else {
        return Vec::new();
    };
    let at = at.min(a.count);
    let end = end.min(a.count);
    if at >= end {
        return Vec::new();
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let chunk0 = at / CHUNK;
    let chunk1 = (end - 1) / CHUNK;
    for c in chunk0..=chunk1 {
        let chunk = &a.chunks[c];
        if chunk.load(Relaxed) == 0 {
            continue;
        }
        let first = c * CHUNK;
        let chunk_end = (first + CHUNK).min(a.count);
        let lo = first.max(at);
        let hi = chunk_end.min(end);
        for index in lo..hi {
            let slot = &a.slots[index];
            if slot.load(Relaxed) == 0 {
                continue;
            }
            if slot.swap(0, AcqRel) == 0 {
                continue;
            }
            match runs.last_mut() {
                Some((_, e)) if *e == index => *e = index + 1,
                _ => runs.push((index, index + 1)),
            }
        }
        let left = (first..chunk_end).any(|i| a.slots[i].load(Relaxed) != 0);
        if !left {
            let _ = chunk.compare_exchange(1, 0, AcqRel, Relaxed);
        }
    }
    runs
}

/// Called once the lift store-hook slot symbol is installed.
pub fn set_slot_ready(ready: bool) {
    SLOT_READY.store(usize::from(ready), Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_store_marks_overlapping_slots_and_take_clears_runs() {
        let count = 256usize;
        let start = 0x2000_0000u64;
        // Force Use without env: exercise maps directly.
        let slots: &'static [AtomicU8] =
            Box::leak((0..count).map(|_| AtomicU8::new(0)).collect());
        let chunks: &'static [AtomicU8] =
            Box::leak((0..count.div_ceil(CHUNK)).map(|_| AtomicU8::new(0)).collect());
        MARKS.slots.store(slots.as_ptr().cast_mut(), Release);
        MARKS.chunks.store(chunks.as_ptr().cast_mut(), Release);
        MARKS.start.store(start, Release);
        MARKS.len.store(count as u64 * STEP, Release);
        *ADOPTED.write().unwrap() = Some(Adopted {
            start,
            count,
            slots,
            chunks,
        });
        note_store(start + 32 * 10, 32);
        note_store(start + 32 * 11, 64); // slots 11 and 12
        assert_eq!(take_span(start, 0, 256), vec![(10, 13)]);
        assert!(take_span(start, 0, 256).is_empty());
        note_store(start + 32 * 5, 32);
        note_store(start + 32 * 100, 32);
        assert_eq!(take_span(start, 0, 50), vec![(5, 6)]);
        // Slot 100 stayed marked.
        assert_eq!(take_span(start, 50, 256), vec![(100, 101)]);
        MARKS.len.store(0, Release);
        *ADOPTED.write().unwrap() = None;
    }
}
