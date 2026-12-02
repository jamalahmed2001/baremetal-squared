//! Address space: reserve, commit, protect, and shared page pools.
//!
//! A [`PagePool`] is one OS memory object that can be mapped at several
//! addresses at once (title memory seen by the GPU and the CPU, aliases of a
//! texture, a framebuffer). On macOS one Mach memory entry backs the whole
//! pool, so mapping or re-protecting a range costs one VM call however many
//! pages it holds. On Windows the same API sits on a file mapping and
//! placeholders, with Windows' 64 KiB view granularity.
//!
//! Every function that takes an address is `unsafe`: the caller owns the
//! range it names.

#[cfg(windows)]
#[path = "win32/mem.rs"]
mod imp;
#[cfg(target_os = "macos")]
#[path = "macos/mem.rs"]
mod imp;

pub use imp::*;


use std::sync::Mutex;
use std::time::Instant;

/// Recent title VA unmap / no-access events for `VICTORY_TRACE_AV` (ring of 32).
#[derive(Clone, Copy, Debug)]
pub struct MemEvent {
    pub op: &'static str,
    pub base: usize,
    pub len: usize,
    pub tid: u64,
    pub at: Instant,
}

struct MemRing {
    slots: [Option<MemEvent>; 32],
    next: usize,
}

static MEM_RING: Mutex<Option<MemRing>> = Mutex::new(None);

/// Record a release / decommit / NO_ACCESS protect (cheap; always on — 32 slots).
pub fn note_mem_event(op: &'static str, base: usize, len: usize) {
    if len == 0 {
        return;
    }
    let tid = crate::thread::current_id() as u64;
    let mut g = MEM_RING.lock().unwrap_or_else(|e| e.into_inner());
    let ring = g.get_or_insert_with(|| MemRing {
        slots: [None; 32],
        next: 0,
    });
    ring.slots[ring.next % 32] = Some(MemEvent {
        op,
        base,
        len,
        tid,
        at: Instant::now(),
    });
    ring.next = ring.next.wrapping_add(1);
}

/// Most recent ring event whose range covers `addr`, with age in ms.
pub fn last_mem_event_covering(addr: usize) -> Option<(MemEvent, u64)> {
    let g = MEM_RING.lock().unwrap_or_else(|e| e.into_inner());
    let ring = g.as_ref()?;
    let now = Instant::now();
    let mut best: Option<(MemEvent, u64)> = None;
    for slot in ring.slots.iter().flatten() {
        if addr >= slot.base && addr < slot.base.saturating_add(slot.len) {
            let age = now.duration_since(slot.at).as_millis() as u64;
            if best.as_ref().is_none_or(|(_, a)| age <= *a) {
                best = Some((*slot, age));
            }
        }
    }
    best
}

/// Whether `VICTORY_TRACE_TITLE_WRITE=1` records host CPU writes into title VA.
pub fn title_write_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TRACE_TITLE_WRITE").is_ok_and(|v| v.trim() == "1"))
}

/// Recent host CPU writes into title VA for `VICTORY_TRACE_TITLE_WRITE` (ring of 32).
#[derive(Clone, Copy, Debug)]
pub struct TitleWriteEvent {
    pub op: &'static str,
    pub base: usize,
    pub len: usize,
    pub tid: u64,
    pub at: Instant,
}

struct TitleWriteRing {
    slots: [Option<TitleWriteEvent>; 32],
    next: usize,
}

static TITLE_WRITE_RING: Mutex<Option<TitleWriteRing>> = Mutex::new(None);

/// Record a host CPU write into title memory (no-op unless `VICTORY_TRACE_TITLE_WRITE=1`).
pub fn note_title_write(op: &'static str, base: usize, len: usize) {
    if len == 0 || !title_write_trace_on() {
        return;
    }
    let tid = crate::thread::current_id() as u64;
    let mut g = TITLE_WRITE_RING.lock().unwrap_or_else(|e| e.into_inner());
    let ring = g.get_or_insert_with(|| TitleWriteRing {
        slots: [None; 32],
        next: 0,
    });
    ring.slots[ring.next % 32] = Some(TitleWriteEvent {
        op,
        base,
        len,
        tid,
        at: Instant::now(),
    });
    ring.next = ring.next.wrapping_add(1);
}

/// Most recent title-write ring event covering `addr`, with age in ms.
pub fn last_title_write_covering(addr: usize) -> Option<(TitleWriteEvent, u64)> {
    let g = TITLE_WRITE_RING.lock().unwrap_or_else(|e| e.into_inner());
    let ring = g.as_ref()?;
    let now = Instant::now();
    let mut best: Option<(TitleWriteEvent, u64)> = None;
    for slot in ring.slots.iter().flatten() {
        if addr >= slot.base && addr < slot.base.saturating_add(slot.len) {
            let age = now.duration_since(slot.at).as_millis() as u64;
            if best.as_ref().is_none_or(|(_, a)| age <= *a) {
                best = Some((*slot, age));
            }
        }
    }
    best
}

#[cfg(test)]
mod mem_event_tests {
    use super::*;

    #[test]
    fn last_mem_event_covering_finds_release() {
        note_mem_event("test_release", 0x1000, 0x1000);
        let (ev, _age) = last_mem_event_covering(0x1800).expect("cover");
        assert_eq!(ev.op, "test_release");
        assert_eq!(ev.base, 0x1000);
        assert!(last_mem_event_covering(0x3000).is_none());
    }

    #[test]
    fn last_title_write_covering_finds_copy_back() {
        // Force-record even if the env switch is off in this process.
        let tid = crate::thread::current_id() as u64;
        let mut g = TITLE_WRITE_RING.lock().unwrap_or_else(|e| e.into_inner());
        let ring = g.get_or_insert_with(|| TitleWriteRing {
            slots: [None; 32],
            next: 0,
        });
        ring.slots[ring.next % 32] = Some(TitleWriteEvent {
            op: "test_copy_back",
            base: 0x2000,
            len: 0x1000,
            tid,
            at: Instant::now(),
        });
        ring.next = ring.next.wrapping_add(1);
        drop(g);
        let (ev, _age) = last_title_write_covering(0x2800).expect("cover");
        assert_eq!(ev.op, "test_copy_back");
        assert_eq!(ev.base, 0x2000);
        assert!(last_title_write_covering(0x4000).is_none());
    }
}
