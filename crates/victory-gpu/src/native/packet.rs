//! G4 owned per-frame packet (`VICTORY_PACKET_SPLIT=1`).
//!
//! Guest records into list snapshots it owns, then hands a [`FramePacket`] to the submit worker.
//! Lists are [`NativeList::snapshot`] copies; named pins and heap starts are owned values.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use super::list::NativeList;
use super::title::Wait;
use victory_metal::metal::Metal;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("VICTORY_PACKET_SPLIT").as_deref(), Ok("1")))
}

/// Owned submit unit: guest-built, worker-consumed.
pub(crate) struct FramePacket {
    pub generation: u64,
    pub queue: usize,
    pub segments: Vec<(NativeList<Metal>, Vec<Wait>)>,
    pub named: HashSet<usize>,
    /// Descriptor heap starts the lists touch (copy-on-handoff / write-mark sync).
    pub heap_starts: Vec<u64>,
}

// SAFETY: exclusive hand-off — guest never touches the packet after [`post`]; the worker is the
// sole owner of the contained `Rc` graph (same shape as title held-queue transfer).
unsafe impl Send for FramePacket {}

impl FramePacket {
    pub fn from_owned(
        generation: u64,
        queue: usize,
        segments: Vec<(NativeList<Metal>, Vec<Wait>)>,
        named: HashSet<usize>,
        heap_starts: Vec<u64>,
    ) -> Self {
        Self {
            generation,
            queue,
            segments,
            named,
            heap_starts,
        }
    }
}

struct Queue {
    packets: VecDeque<FramePacket>,
}

static Q: Mutex<Queue> = Mutex::new(Queue {
    packets: VecDeque::new(),
});
static Q_CV: Condvar = Condvar::new();
static POSTED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static STOP: AtomicBool = AtomicBool::new(false);
static WORKER: OnceLock<()> = OnceLock::new();
static GEN: AtomicU64 = AtomicU64::new(0);

/// Exclusive with guest host-mutating paths while the worker prepares/encodes off TITLE.
pub(crate) static SUBMIT: Mutex<()> = Mutex::new(());

/// Set while the worker is inside prepare/encode (no TITLE). Guest host mutators wait.
pub(crate) static ENCODING: AtomicBool = AtomicBool::new(false);

pub(crate) fn encoding() -> bool {
    ENCODING.load(Ordering::Acquire)
}

/// Guest hand-off for packet-split or submit-owned (shared queue / ENCODING).
pub(crate) fn handoff_enabled() -> bool {
    enabled() || super::submit_owned::enabled()
}

thread_local! {
    static ON_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn on_worker() -> bool {
    ON_WORKER.with(|c| c.get())
}

pub(crate) fn next_generation() -> u64 {
    GEN.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
}

/// Guest must not hold TITLE. Pushes an owned packet and returns — never waits.
pub(crate) fn post(packet: FramePacket) {
    if !handoff_enabled() {
        return;
    }
    ensure_worker();
    POSTED.fetch_add(1, Ordering::Release);
    {
        let mut q = Q.lock().unwrap_or_else(|e| e.into_inner());
        q.packets.push_back(packet);
    }
    Q_CV.notify_all();
}

fn ensure_worker() {
    WORKER.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory packet submit".into())
            .spawn(|| {
                ON_WORKER.with(|c| c.set(true));
                while !STOP.load(Ordering::Acquire) {
                    let packet = {
                        let mut q = Q.lock().unwrap_or_else(|e| e.into_inner());
                        while q.packets.is_empty() && !STOP.load(Ordering::Acquire) {
                            q = Q_CV.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        if STOP.load(Ordering::Acquire) {
                            break;
                        }
                        q.packets.pop_front()
                    };
                    let Some(packet) = packet else { continue };
                    let _submit = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
                    if super::submit_owned::enabled() {
                        super::submit_owned::enter_worker();
                    }
                    ENCODING.store(true, Ordering::Release);
                    super::glue::packet_worker_run(packet);
                    ENCODING.store(false, Ordering::Release);
                    if super::submit_owned::enabled() {
                        super::submit_owned::leave_worker();
                    }
                    drop(_submit);
                    DONE.fetch_add(1, Ordering::Release);
                    Q_CV.notify_all();
                }
            });
    });
}

/// Guest host-mutating paths: wait while encode owns the raw title off TITLE.
pub(crate) fn wait_if_encoding() {
    if on_worker() {
        return;
    }
    // TITLE-free / split|free gate: guests wait; gate owner skips (COMMIT re-takes TITLE).
    if super::exec::title_free() || super::exec::gate_exec() {
        if !super::exec::holding_encode_gate() {
            while super::exec::encoding_active() {
                std::thread::yield_now();
            }
        }
        if handoff_enabled() && encoding() {
            drop(SUBMIT.lock().unwrap_or_else(|e| e.into_inner()));
        }
        return;
    }
    if !handoff_enabled() || !encoding() {
        return;
    }
    drop(SUBMIT.lock().unwrap_or_else(|e| e.into_inner()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_holds_owned_segment_snapshots() {
        let list = NativeList::<Metal>::default();
        let snap = list.snapshot();
        let packet = FramePacket::from_owned(1, 0, vec![(snap, Vec::new())], HashSet::new(), vec![0x1000]);
        assert_eq!(packet.generation, 1);
        assert_eq!(packet.segments.len(), 1);
        assert_eq!(packet.heap_starts, vec![0x1000]);
    }

    #[test]
    fn post_leaves_work_open_for_the_worker() {
        STOP.store(true, Ordering::Release);
        POSTED.store(0, Ordering::Release);
        DONE.store(0, Ordering::Release);
        Q.lock().unwrap_or_else(|e| e.into_inner()).packets.clear();
        let packet = FramePacket::from_owned(7, 0, Vec::new(), HashSet::new(), Vec::new());
        {
            let mut q = Q.lock().unwrap_or_else(|e| e.into_inner());
            q.packets.push_back(packet);
        }
        POSTED.store(1, Ordering::Release);
        assert!(DONE.load(Ordering::Acquire) < POSTED.load(Ordering::Acquire));
        assert_eq!(Q.lock().unwrap_or_else(|e| e.into_inner()).packets.len(), 1);
    }
}
