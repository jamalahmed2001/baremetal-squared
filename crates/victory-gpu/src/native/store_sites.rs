//! `VICTORY_STORE_SITES` (#43): mark descriptor slots the title writes (arm store-hook + memcpy),
//! and remirror only those slots instead of scanning bound tables.
//!
//! Default is Auto: Use when the lift slot hook is ready, else Off (today's full remirror).
//! Explicit `=0` opts out; `=check` full-scans while still collecting marks; any other value is Use.
//! Resource create/release dirties slots via a reverse index on the host (see
//! `reports/store-marks-design.md`). Fail toward a full scan when the hook is missing, overflowed,
//! never armed, heap not adopted, or pool/spans deps changed (one-shot).

use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU64, AtomicU8, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock, RwLock};

const CHUNK: usize = 128;
const STEP: u64 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Unset env: Use iff slot hook ready, else Off.
    Auto,
    Off,
    Check,
    Use,
}

fn configured() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_STORE_SITES").ok().as_deref() {
        Some("0") => Mode::Off,
        None | Some("") => Mode::Auto,
        Some("check") => Mode::Check,
        Some(_) => Mode::Use,
    })
}

#[cfg(test)]
static TEST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(crate) fn test_set_mode(mode: Option<Mode>) {
    TEST_MODE.store(
        match mode {
            None => 0,
            Some(Mode::Auto) => 1,
            Some(Mode::Off) => 2,
            Some(Mode::Check) => 3,
            Some(Mode::Use) => 4,
        },
        Release,
    );
}

pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match TEST_MODE.load(Acquire) {
        1 => return Mode::Auto,
        2 => return Mode::Off,
        3 => return Mode::Check,
        4 => return Mode::Use,
        _ => {}
    }
    configured()
}

fn effective() -> Mode {
    match mode() {
        Mode::Auto => {
            if SLOT_READY.load(Acquire) != 0 {
                Mode::Use
            } else {
                Mode::Off
            }
        }
        other => other,
    }
}

pub(crate) fn wanted() -> bool {
    !matches!(effective(), Mode::Off)
}

#[cfg(test)]
static TEST_FORCE_USE: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
pub(crate) fn test_force_use(on: bool) {
    TEST_FORCE_USE.store(on, Release);
}

/// Whether remirror may trust told slots this submission (Use, hook ready, not a full-scan frame).
pub(crate) fn use_marks() -> bool {
    #[cfg(test)]
    if TEST_FORCE_USE.load(Acquire) {
        if MARKS.len.load(Relaxed) == 0 || SLOT_READY.load(Acquire) == 0 {
            return false;
        }
        return !FULL_SCAN.swap(false, AcqRel);
    }
    if effective() != Mode::Use || MARKS.len.load(Relaxed) == 0 {
        return false;
    }
    if SLOT_READY.load(Acquire) == 0 {
        return false;
    }
    if victory_platform::watch::dirty_overflowed() || !victory_platform::watch::armed() {
        return false;
    }
    if FULL_SCAN.swap(false, AcqRel) {
        return false;
    }
    true
}

/// One-shot: next `use_marks` is false so remirror full-scans (pool/spans change, tests).
pub(crate) fn request_full_scan() {
    FULL_SCAN.store(true, Release);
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
static SLOT_READY: AtomicUsize = AtomicUsize::new(0);
static FULL_SCAN: AtomicBool = AtomicBool::new(false);
/// Remirror is visiting mark runs only (no-key stamps ignore resource epoch).
static DIRTY_ONLY: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_dirty_only(on: bool) {
    DIRTY_ONLY.store(on, Release);
}

pub(crate) fn dirty_only() -> bool {
    DIRTY_ONLY.load(Acquire)
}

/// Adopt the first shader-visible resource heap for slot marks.
pub(crate) fn adopt(start: u64, count: usize, kind_resource: bool) {
    if !wanted() || !kind_resource || count == 0 {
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

/// Mark one slot dirty (resource reverse-index invalidation).
pub(crate) fn mark_index(heap_start: u64, index: usize) {
    let len = MARKS.len.load(Acquire);
    if len == 0 {
        return;
    }
    let start = MARKS.start.load(Relaxed);
    if heap_start != start {
        return;
    }
    let count = (len / STEP) as usize;
    if index >= count {
        return;
    }
    // SAFETY: adopted maps; index checked.
    unsafe {
        let slots = MARKS.slots.load(Relaxed);
        let chunks = MARKS.chunks.load(Relaxed);
        (*slots.add(index)).store(1, Release);
        (*chunks.add(index / CHUNK)).store(1, Release);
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
pub(crate) fn test_slot_ready(ready: bool) {
    set_slot_ready(ready);
}

#[cfg(test)]
pub(crate) fn test_adopt(start: u64, count: usize) {
    // Bypass wanted(): tests force maps directly after setting mode/ready.
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if let Some(a) = adopted.take() {
        MARKS.len.store(0, Release);
        SPARE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((a.slots, a.chunks));
    }
    let bytes = |n: usize| -> &'static [AtomicU8] {
        Box::leak((0..n).map(|_| AtomicU8::new(0)).collect())
    };
    let slots = bytes(count);
    let chunks = bytes(count.div_ceil(CHUNK));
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
}

#[cfg(test)]
pub(crate) fn test_clear() {
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    MARKS.len.store(0, Release);
    *adopted = None;
    FULL_SCAN.store(false, Release);
    DIRTY_ONLY.store(false, Release);
    TEST_FORCE_USE.store(false, Release);
    test_set_mode(None);
    SLOT_READY.store(0, Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_store_marks_overlapping_slots_and_take_clears_runs() {
        test_clear();
        let count = 256usize;
        let start = 0x2000_0000u64;
        test_adopt(start, count);
        note_store(start + 32 * 10, 32);
        note_store(start + 32 * 11, 64); // slots 11 and 12
        assert_eq!(take_span(start, 0, 256), vec![(10, 13)]);
        assert!(take_span(start, 0, 256).is_empty());
        note_store(start + 32 * 5, 32);
        note_store(start + 32 * 100, 32);
        assert_eq!(take_span(start, 0, 50), vec![(5, 6)]);
        assert_eq!(take_span(start, 50, 256), vec![(100, 101)]);
        mark_index(start, 7);
        assert_eq!(take_span(start, 0, 256), vec![(7, 8)]);
        test_clear();
    }
}
