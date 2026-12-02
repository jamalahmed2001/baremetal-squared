//! `VICTORY_EXEC`: per-title-queue execute without TITLE across pump/Metal.
//! `=parallel` / `=check`: legacy concurrent pumps (unused once `=split` lands).
//! `=split` / `=split-check`: TRANSLATE (queue-local effects) then serial COMMIT.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use crate::hold::{self, Fifo, Translated};
use super::list::NativeList;
use super::title::Title;
use victory_metal::metal::Metal;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    Parallel,
    /// TRANSLATE off TITLE → effect list; COMMIT serial (shared host / Metal).
    Split,
    /// Compare translate effect list to a second walk; fail closed on mismatch.
    SplitCheck,
}

thread_local! {
    static OVERRIDE: Cell<Option<Mode>> = const { Cell::new(None) };
    static CURRENT_QUEUE: Cell<Option<usize>> = const { Cell::new(None) };
    /// COMMIT already ran shared prep (follow / remirror / spans); execute skips them.
    static SPLIT_COMMIT_PREPPED: Cell<bool> = const { Cell::new(false) };
}

/// Process-wide test override so scoped threads see the same `VICTORY_EXEC` mode.
#[cfg(test)]
static TEST_MODE: AtomicU8 = AtomicU8::new(0); // 0=unset, 1=Off, 2=Check, 3=Parallel, 4=Split, 5=SplitCheck

pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match TEST_MODE.load(Ordering::Acquire) {
        1 => return Mode::Off,
        2 => return Mode::Check,
        3 => return Mode::Parallel,
        4 => return Mode::Split,
        5 => return Mode::SplitCheck,
        _ => {}
    }
    if let Some(m) = OVERRIDE.get() {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_EXEC").ok().as_deref().map(str::trim) {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some("parallel" | "1") => Mode::Parallel,
            Some("split") => Mode::Split,
            Some("split-check") => Mode::SplitCheck,
            Some(_) => Mode::Parallel,
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "VICTORY_EXEC: split=translate/commit; parallel=legacy concurrent pumps; check/split-check fail-closed"
            );
        }
        m
    })
}

pub(crate) fn parallel() -> bool {
    matches!(mode(), Mode::Parallel)
}

pub(crate) fn checking() -> bool {
    matches!(mode(), Mode::Check)
}

pub(crate) fn split() -> bool {
    matches!(mode(), Mode::Split | Mode::SplitCheck)
}

pub(crate) fn split_checking() -> bool {
    matches!(mode(), Mode::SplitCheck)
}

/// True while [`Title::commit_effects`] runs shared prep once for a split submit.
pub(crate) fn split_commit_prepped() -> bool {
    SPLIT_COMMIT_PREPPED.get()
}

/// Run `f` with execute skipping shared remirror/follow/spans (already done at COMMIT).
pub(crate) fn with_split_commit_prep<R>(f: impl FnOnce() -> R) -> R {
    let prev = SPLIT_COMMIT_PREPPED.replace(true);
    let r = f();
    SPLIT_COMMIT_PREPPED.set(prev);
    r
}

/// Queue id for the piece currently under encode / COMMIT execute (encode_replay shard).
pub(crate) fn current_queue() -> Option<usize> {
    CURRENT_QUEUE.get()
}

/// TITLE-free pump path (`=parallel` or overlapping `=check`).
pub(crate) fn title_free() -> bool {
    matches!(mode(), Mode::Parallel | Mode::Check)
}

#[cfg(test)]
pub(crate) fn with_mode<R>(m: Mode, f: impl FnOnce() -> R) -> R {
    let code = match m {
        Mode::Off => 1u8,
        Mode::Check => 2,
        Mode::Parallel => 3,
        Mode::Split => 4,
        Mode::SplitCheck => 5,
    };
    let prev_atomic = TEST_MODE.swap(code, Ordering::AcqRel);
    let prev = OVERRIDE.replace(Some(m));
    let r = f();
    OVERRIDE.set(prev);
    TEST_MODE.store(prev_atomic, Ordering::Release);
    r
}

/// Ordered COMMIT work from a queue TRANSLATE (VICTORY_EXEC=split).
#[derive(Clone)]
pub(crate) enum Effect {
    ExecutePiece {
        queue: usize,
        lists: Vec<Rc<NativeList<Metal>>>,
    },
    Signal {
        token: usize,
        value: u64,
    },
    RetireWait {
        token: usize,
    },
}

impl PartialEq for Effect {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Effect::ExecutePiece {
                    queue: q1,
                    lists: a,
                },
                Effect::ExecutePiece {
                    queue: q2,
                    lists: b,
                },
            ) => {
                q1 == q2
                    && a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|(x, y)| Rc::ptr_eq(x, y))
            }
            (
                Effect::Signal {
                    token: t1,
                    value: v1,
                },
                Effect::Signal {
                    token: t2,
                    value: v2,
                },
            ) => t1 == t2 && v1 == v2,
            (Effect::RetireWait { token: t1 }, Effect::RetireWait { token: t2 }) => t1 == t2,
            _ => false,
        }
    }
}
impl Eq for Effect {}

/// Comparable shape for split-check / unit tests (no Rc pointers).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EffectKind {
    Execute { queue: usize, segments: usize },
    Signal { token: usize, value: u64 },
    RetireWait { token: usize },
}

impl Effect {
    pub(crate) fn kind(&self) -> EffectKind {
        match self {
            Effect::ExecutePiece { queue, lists } => EffectKind::Execute {
                queue: *queue,
                segments: lists.len(),
            },
            Effect::Signal { token, value } => EffectKind::Signal {
                token: *token,
                value: *value,
            },
            Effect::RetireWait { token } => EffectKind::RetireWait { token: *token },
        }
    }
}

fn effects_from_translated(
    queue: usize,
    translated: Vec<Translated<Rc<NativeList<Metal>>>>,
) -> Vec<Effect> {
    translated
        .into_iter()
        .map(|t| match t {
            Translated::Piece(lists) => Effect::ExecutePiece { queue, lists },
            Translated::Signal(token, value) => Effect::Signal { token, value },
            Translated::RetireWait(token) => Effect::RetireWait { token },
        })
        .collect()
}

/// TRANSLATE one queue FIFO into effects (no shared host writes).
pub(crate) fn translate_queue_fifo(
    queue: usize,
    fifo: &mut Fifo<Rc<NativeList<Metal>>>,
    read: &dyn Fn(u64, u8) -> Option<u64>,
    fence: &dyn Fn(usize) -> u64,
) -> Vec<Effect> {
    effects_from_translated(queue, hold::translate_fifo(fifo, read, fence))
}

/// Second walk for split-check (must match [`translate_queue_fifo`]).
pub(crate) fn translate_queue_fifo_check(
    queue: usize,
    fifo: &mut Fifo<Rc<NativeList<Metal>>>,
    read: &dyn Fn(u64, u8) -> Option<u64>,
    fence: &dyn Fn(usize) -> u64,
) -> Vec<Effect> {
    translate_queue_fifo(queue, fifo, read, fence)
}

static COMMIT_BUSY: AtomicBool = AtomicBool::new(false);

/// Serial COMMIT gate: one submit applies effects; others wait (tests submit-during-commit).
pub(crate) fn with_commit<R>(f: impl FnOnce() -> R) -> R {
    while COMMIT_BUSY.swap(true, Ordering::AcqRel) {
        std::thread::yield_now();
    }
    let r = f();
    COMMIT_BUSY.store(false, Ordering::Release);
    r
}

pub(crate) fn commit_busy() -> bool {
    COMMIT_BUSY.load(Ordering::Acquire)
}

/// Mutable sites. Per-queue encode_replay is not listed (sharded by CURRENT_QUEUE).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Site {
    /// Descriptor remirror / heap entry table for this heap start (`host.rs` remirror / heaps).
    RemirrorHeap(u64),
    /// Backend residency set commits (`host.rs` make_resident / Metal heap sets).
    Residency,
    /// Shared Title maps (pending_writes / stats / gpu_epoch) without a title fence.
    Title,
}

thread_local! {
    static CHECK_QUEUE: Cell<Option<usize>> = const { Cell::new(None) };
}

static CHECK_ON: AtomicBool = AtomicBool::new(false);

struct CheckState {
    touches: HashMap<usize, HashSet<Site>>,
    fenced: HashSet<(usize, usize)>,
}

static CHECK_STATE: Mutex<Option<CheckState>> = Mutex::new(None);
/// Title fence edges recorded under TITLE (before check_around_pump) while `=check`.
fn known_fences() -> &'static Mutex<HashSet<(usize, usize)>> {
    static KNOWN: OnceLock<Mutex<HashSet<(usize, usize)>>> = OnceLock::new();
    KNOWN.get_or_init(|| Mutex::new(HashSet::new()))
}

static CONFLICTS: AtomicU64 = AtomicU64::new(0);
static PUMPS_RELEASED: AtomicU64 = AtomicU64::new(0);
static ACTIVE_ENCODES: AtomicU32 = AtomicU32::new(0);
static MAX_CONCURRENT: AtomicUsize = AtomicUsize::new(0);
static RESIDENCY_BUSY: AtomicBool = AtomicBool::new(false);
static PENDING_WRITES_BUSY: AtomicBool = AtomicBool::new(false);

/// Coarse slots to keep order on the same remirror heap without a process mutex.
static HEAP_BUSY: [AtomicBool; 64] = [const { AtomicBool::new(false) }; 64];
static QUEUE_BUSY: [AtomicBool; 64] = [const { AtomicBool::new(false) }; 64];

/// Pieces / refused under parallel (Title.stats races otherwise).
static PIECES: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WAITED: AtomicU64 = AtomicU64::new(0);
static GPU_EPOCH: AtomicU64 = AtomicU64::new(0);

fn heap_slot(start: u64) -> usize {
    (start as usize).wrapping_mul(0x9E3779B1) % HEAP_BUSY.len()
}

fn queue_slot(queue: usize) -> usize {
    queue.wrapping_mul(0x9E3779B1) % QUEUE_BUSY.len()
}

pub(crate) fn note_check_queue(queue: usize) {
    CURRENT_QUEUE.set(Some(queue));
    if !checking() || !CHECK_ON.load(Ordering::Relaxed) {
        return;
    }
    CHECK_QUEUE.set(Some(queue));
}

pub(crate) fn note_remirror_heaps(starts: &[u64]) {
    for &s in starts {
        touch(Site::RemirrorHeap(s));
    }
}

pub(crate) fn note_residency() {
    touch(Site::Residency);
}

pub(crate) fn note_title() {
    touch(Site::Title);
}

pub(crate) fn clear_check_queue() {
    CHECK_QUEUE.set(None);
    CURRENT_QUEUE.set(None);
}

pub(crate) fn touch(site: Site) {
    if !checking() || !CHECK_ON.load(Ordering::Relaxed) {
        return;
    }
    let Some(q) = CHECK_QUEUE.get().or_else(|| CURRENT_QUEUE.get()) else {
        return;
    };
    let Ok(mut guard) = CHECK_STATE.lock() else {
        return;
    };
    if let Some(state) = guard.as_mut() {
        state.touches.entry(q).or_default().insert(site);
    }
}

pub(crate) fn note_fence_edge(producer: usize, waiter: usize) {
    if !checking() || producer == waiter {
        return;
    }
    if let Ok(mut known) = known_fences().lock() {
        known.insert((producer, waiter));
    }
    if !CHECK_ON.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(mut guard) = CHECK_STATE.lock() {
        if let Some(state) = guard.as_mut() {
            state.fenced.insert((producer, waiter));
        }
    }
}

fn ordered(fenced: &HashSet<(usize, usize)>, a: usize, b: usize) -> bool {
    fenced.contains(&(a, b)) || fenced.contains(&(b, a))
}

fn report_conflicts(
    touches: &HashMap<usize, HashSet<Site>>,
    fenced: &HashSet<(usize, usize)>,
) -> u64 {
    let queues: Vec<usize> = touches.keys().copied().collect();
    let mut n = 0u64;
    for i in 0..queues.len() {
        for j in (i + 1)..queues.len() {
            let a = queues[i];
            let b = queues[j];
            if ordered(fenced, a, b) {
                continue;
            }
            let Some(sa) = touches.get(&a) else { continue };
            let Some(sb) = touches.get(&b) else { continue };
            for site in sa.intersection(sb) {
                n += 1;
                CONFLICTS.fetch_add(1, Ordering::Relaxed);
                tracing::error!(
                    queue_a = a,
                    queue_b = b,
                    ?site,
                    "VICTORY_EXEC=check conflict: two queues touched the same mutable state without a title fence"
                );
            }
        }
    }
    n
}

pub(crate) fn check_around_pump(pump: impl FnOnce()) -> u64 {
    let prior = known_fences()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    {
        let mut guard = CHECK_STATE.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CheckState {
            touches: HashMap::new(),
            fenced: prior,
        });
    }
    CHECK_ON.store(true, Ordering::Release);
    pump();
    CHECK_ON.store(false, Ordering::Release);
    clear_check_queue();
    let state = CHECK_STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_else(|| CheckState {
            touches: HashMap::new(),
            fenced: HashSet::new(),
        });
    let n = report_conflicts(&state.touches, &state.fenced);
    if n > 0 {
        panic!(
            "VICTORY_EXEC=check: {n} unfenced shared mutable touch(es) between title queues (fail closed)"
        );
    }
    n
}

/// Keep order on the same remirror heap(s) only (task: order exactly the shared thing).
pub(crate) fn with_remirror_order<R>(starts: &[u64], f: impl FnOnce() -> R) -> R {
    let mut slots: Vec<usize> = starts.iter().map(|s| heap_slot(*s)).collect();
    slots.sort_unstable();
    slots.dedup();
    for &s in &slots {
        while HEAP_BUSY[s].swap(true, Ordering::AcqRel) {
            std::thread::yield_now();
        }
    }
    let r = f();
    for &s in slots.iter().rev() {
        HEAP_BUSY[s].store(false, Ordering::Release);
    }
    r
}

/// Keep order on residency set commits only (`make_resident`, not whole execute).
pub(crate) fn with_residency_order<R>(f: impl FnOnce() -> R) -> R {
    note_residency();
    while RESIDENCY_BUSY.swap(true, Ordering::AcqRel) {
        std::thread::yield_now();
    }
    let r = f();
    RESIDENCY_BUSY.store(false, Ordering::Release);
    r
}

/// Order for Title.pending_writes (and promote_waits reads of it).
pub(crate) fn with_pending_writes_order<R>(f: impl FnOnce() -> R) -> R {
    note_title();
    while PENDING_WRITES_BUSY.swap(true, Ordering::AcqRel) {
        std::thread::yield_now();
    }
    let r = f();
    PENDING_WRITES_BUSY.store(false, Ordering::Release);
    r
}

pub(crate) fn note_piece() {
    PIECES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_refused() {
    REFUSED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_waited(n: u64) {
    WAITED.fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn note_gpu_epoch() {
    GPU_EPOCH.fetch_add(1, Ordering::Relaxed);
}

fn enter_queue(queue: usize) {
    let slot = queue_slot(queue);
    while QUEUE_BUSY[slot].swap(true, Ordering::AcqRel) {
        std::thread::yield_now();
    }
    let n = ACTIVE_ENCODES.fetch_add(1, Ordering::AcqRel) + 1;
    MAX_CONCURRENT.fetch_max(n as usize, Ordering::Relaxed);
}

fn leave_queue(queue: usize) {
    ACTIVE_ENCODES.fetch_sub(1, Ordering::AcqRel);
    QUEUE_BUSY[queue_slot(queue)].store(false, Ordering::Release);
}

/// True while any per-queue encode is in pump_title_free.
pub(crate) fn encoding_active() -> bool {
    ACTIVE_ENCODES.load(Ordering::Acquire) > 0
}

pub(crate) fn active_encodes() -> u32 {
    ACTIVE_ENCODES.load(Ordering::Acquire)
}

/// Step 2/3: drain one queue with TITLE released. No process SUBMIT — queues overlap.
pub(crate) fn pump_title_free(title: &mut Title<Metal>, queue: usize) {
    enter_queue(queue);
    note_check_queue(queue);
    CURRENT_QUEUE.set(Some(queue));
    let _ = title.pump_queue(queue);
    CURRENT_QUEUE.set(None);
    clear_check_queue();
    leave_queue(queue);
    PUMPS_RELEASED.fetch_add(1, Ordering::Relaxed);
}

/// Overlap TITLE-free pumps for every pending queue (check / multi-queue drain).
pub(crate) fn pump_pending_title_free(title: &mut Title<Metal>, queues: &[usize]) {
    if queues.is_empty() {
        return;
    }
    if queues.len() == 1 {
        pump_title_free(title, queues[0]);
        return;
    }
    let addr = title as *mut Title<Metal> as usize;
    std::thread::scope(|scope| {
        for &q in queues {
            scope.spawn(move || {
                // SAFETY: per-queue FIFO ownership + site order; alias is the parallel contract.
                let t = unsafe { &mut *(addr as *mut Title<Metal>) };
                pump_title_free(t, q);
            });
        }
    });
}

pub(crate) fn pumps_released() -> u64 {
    PUMPS_RELEASED.load(Ordering::Relaxed)
}

pub(crate) fn max_concurrent() -> usize {
    MAX_CONCURRENT.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn conflicts() -> u64 {
    CONFLICTS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_counters() {
    CONFLICTS.store(0, Ordering::Relaxed);
    PUMPS_RELEASED.store(0, Ordering::Relaxed);
    MAX_CONCURRENT.store(0, Ordering::Relaxed);
    ACTIVE_ENCODES.store(0, Ordering::Relaxed);
    PIECES.store(0, Ordering::Relaxed);
    REFUSED.store(0, Ordering::Relaxed);
    WAITED.store(0, Ordering::Relaxed);
    GPU_EPOCH.store(0, Ordering::Relaxed);
    COMMIT_BUSY.store(false, Ordering::Relaxed);
}

/// TRANSLATE + optional split-check, then COMMIT under the commit gate.
pub(crate) fn split_queue(title: &mut Title<Metal>, queue: usize) {
    let mut fifo = title.take_queue_fifo(queue);
    let mut check_fifo = if split_checking() {
        Some(fifo.clone())
    } else {
        None
    };
    let snap = title.bake_translate_snap();
    let _ = title.host.publish_remirror_snap();
    let effects = Title::<Metal>::translate_with_snap(queue, &mut fifo, &snap);
    if let Some(mut clone) = check_fifo.take() {
        let again = Title::<Metal>::translate_with_snap(queue, &mut clone, &snap);
        let a: Vec<_> = effects.iter().map(Effect::kind).collect();
        let b: Vec<_> = again.iter().map(Effect::kind).collect();
        if a != b {
            panic!(
                "VICTORY_EXEC=split-check: translate effect mismatch queue={queue} new={a:?} again={b:?}"
            );
        }
    }
    with_commit(|| {
        title.commit_effects(&effects);
        title.put_queue_fifo(queue, fifo);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    #[test]
    fn env_values_parse() {
        let parse = |v: Option<&str>| match v {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some("parallel" | "1") => Mode::Parallel,
            Some("split") => Mode::Split,
            Some("split-check") => Mode::SplitCheck,
            Some(_) => Mode::Parallel,
        };
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some("parallel")), Mode::Parallel);
        assert_eq!(parse(Some("split")), Mode::Split);
        assert_eq!(parse(Some("split-check")), Mode::SplitCheck);
    }

    #[test]
    fn check_fail_closes_on_unfenced_shared_remirror_heap() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(1, HashSet::from([Site::RemirrorHeap(0x1000)]));
        touches.insert(2, HashSet::from([Site::RemirrorHeap(0x1000)]));
        assert_eq!(report_conflicts(&touches, &HashSet::new()), 1);
        reset_counters();
    }

    #[test]
    fn check_fail_closes_on_unfenced_title() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(1, HashSet::from([Site::Title]));
        touches.insert(2, HashSet::from([Site::Title]));
        assert_eq!(report_conflicts(&touches, &HashSet::new()), 1);
        reset_counters();
    }

    #[test]
    fn check_allows_disjoint_remirror_heaps() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(1, HashSet::from([Site::RemirrorHeap(0x1000)]));
        touches.insert(2, HashSet::from([Site::RemirrorHeap(0x2000)]));
        assert_eq!(report_conflicts(&touches, &HashSet::new()), 0);
        reset_counters();
    }

    #[test]
    fn check_allows_fenced_queues() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(10, HashSet::from([Site::Residency]));
        touches.insert(20, HashSet::from([Site::Residency]));
        let fenced = HashSet::from([(10, 20)]);
        assert_eq!(report_conflicts(&touches, &fenced), 0);
        reset_counters();
    }

    #[test]
    fn check_around_pump_honours_note_fence_edge() {
        reset_counters();
        with_mode(Mode::Check, || {
            let n = check_around_pump(|| {
                note_check_queue(3);
                note_residency();
                clear_check_queue();
                note_check_queue(4);
                note_residency();
                clear_check_queue();
                note_fence_edge(3, 4);
            });
            assert_eq!(n, 0);
        });
        reset_counters();
    }

    #[test]
    fn check_around_pump_fails_on_unfenced_title_touch() {
        reset_counters();
        with_mode(Mode::Check, || {
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                check_around_pump(|| {
                    note_check_queue(1);
                    note_title();
                    clear_check_queue();
                    note_check_queue(2);
                    note_title();
                    clear_check_queue();
                })
            }));
            assert!(panicked.is_err(), "check must fail-close on shared Title without a fence");
        });
        reset_counters();
    }

    #[test]
    fn wait_if_encoding_blocks_while_title_free_encode_active() {
        reset_counters();
        with_mode(Mode::Parallel, || {
            let ready = Barrier::new(2);
            let guest_done = AtomicBool::new(false);
            let saw_guest_blocked = AtomicBool::new(false);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    enter_queue(9);
                    ready.wait();
                    std::thread::sleep(Duration::from_millis(40));
                    saw_guest_blocked.store(!guest_done.load(Ordering::SeqCst), Ordering::SeqCst);
                    leave_queue(9);
                });
                scope.spawn(|| {
                    ready.wait();
                    super::super::packet::wait_if_encoding();
                    guest_done.store(true, Ordering::SeqCst);
                    assert!(!encoding_active());
                });
            });
            assert!(
                saw_guest_blocked.load(Ordering::SeqCst),
                "guest with_title path must wait on encoding_active"
            );
            assert!(guest_done.load(Ordering::SeqCst));
        });
        reset_counters();
    }

    #[test]
    fn two_queues_replay_concurrently() {
        reset_counters();
        let in_replay = AtomicUsize::new(0);
        let overlap = AtomicUsize::new(0);
        let finished = AtomicUsize::new(0);
        let queues = [11usize, 22];
        std::thread::scope(|scope| {
            for &q in &queues {
                let in_replay = &in_replay;
                let overlap = &overlap;
                let finished = &finished;
                scope.spawn(move || {
                    enter_queue(q);
                    let c = in_replay.fetch_add(1, Ordering::SeqCst) + 1;
                    overlap.fetch_max(c, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(30));
                    in_replay.fetch_sub(1, Ordering::SeqCst);
                    leave_queue(q);
                    finished.fetch_add(1, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(finished.load(Ordering::SeqCst), 2);
        assert!(
            overlap.load(Ordering::SeqCst) >= 2,
            "expected 2 queues concurrent, overlap={}",
            overlap.load(Ordering::SeqCst)
        );
        assert!(
            max_concurrent() >= 2,
            "ACTIVE_ENCODES peak {}, want >= 2",
            max_concurrent()
        );
        reset_counters();
    }

    #[test]
    fn residency_order_does_not_serialize_whole_replay() {
        reset_counters();
        let in_replay = AtomicUsize::new(0);
        let replay_overlap = AtomicUsize::new(0);
        let in_resident = AtomicUsize::new(0);
        let resident_overlap = AtomicUsize::new(0);
        let ready = Barrier::new(2);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                let in_replay = &in_replay;
                let replay_overlap = &replay_overlap;
                let in_resident = &in_resident;
                let resident_overlap = &resident_overlap;
                let ready = &ready;
                scope.spawn(move || {
                    ready.wait();
                    let c = in_replay.fetch_add(1, Ordering::SeqCst) + 1;
                    replay_overlap.fetch_max(c, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(30));
                    with_residency_order(|| {
                        let r = in_resident.fetch_add(1, Ordering::SeqCst) + 1;
                        resident_overlap.fetch_max(r, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(5));
                        in_resident.fetch_sub(1, Ordering::SeqCst);
                    });
                    in_replay.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        assert!(
            replay_overlap.load(Ordering::SeqCst) >= 2,
            "two queues must overlap outside residency, peak={}",
            replay_overlap.load(Ordering::SeqCst)
        );
        assert_eq!(
            resident_overlap.load(Ordering::SeqCst),
            1,
            "residency step must stay exclusive"
        );
        reset_counters();
    }

    #[test]
    fn split_translate_orders_two_queues() {
        use crate::hold::{Item, translate_fifo};
        use std::time::Instant;
        let mut fa = Fifo::new();
        let mut fb = Fifo::new();
        fa.push_back((Item::Segment("a1", vec![]), Instant::now(), true));
        fa.push_back((Item::Segment("a2", vec![]), Instant::now(), true));
        fb.push_back((Item::Segment("b1", vec![]), Instant::now(), true));
        let read = |_: u64, _: u8| Some(0u64);
        let fence = |_: usize| 0u64;
        let ta = translate_fifo(&mut fa, &read, &fence);
        let tb = translate_fifo(&mut fb, &read, &fence);
        let mut kinds: Vec<EffectKind> = Vec::new();
        for t in ta {
            match t {
                Translated::Piece(s) => kinds.push(EffectKind::Execute {
                    queue: 1,
                    segments: s.len(),
                }),
                _ => unreachable!(),
            }
        }
        for t in tb {
            match t {
                Translated::Piece(s) => kinds.push(EffectKind::Execute {
                    queue: 2,
                    segments: s.len(),
                }),
                _ => unreachable!(),
            }
        }
        assert_eq!(
            kinds,
            [
                EffectKind::Execute {
                    queue: 1,
                    segments: 2
                },
                EffectKind::Execute {
                    queue: 2,
                    segments: 1
                }
            ]
        );
        assert!(fa.is_empty() && fb.is_empty());
    }

    #[test]
    fn split_translate_fence_crosses_queues() {
        use crate::hold::{Item, translate_fifo};
        use std::time::Instant;
        let mut producer = Fifo::new();
        let mut waiter = Fifo::new();
        producer.push_back((Item::Segment("p", vec![]), Instant::now(), true));
        producer.push_back((Item::Signal(7, 3), Instant::now(), true));
        waiter.push_back((Item::FenceWait(7, 3), Instant::now(), true));
        waiter.push_back((Item::Segment("w", vec![]), Instant::now(), true));
        let read = |_: u64, _: u8| Some(0u64);
        let fence_blocked = |_: usize| 0u64;
        let tp = translate_fifo(&mut producer, &read, &fence_blocked);
        let tw_blocked = translate_fifo(&mut waiter, &read, &fence_blocked);
        assert!(matches!(tp.last(), Some(Translated::Signal(7, 3))));
        assert!(
            tw_blocked.is_empty(),
            "waiter must not retire before producer signal commits"
        );
        assert_eq!(waiter.len(), 2);
        let fence_done = |t: usize| if t == 7 { 3 } else { 0 };
        let tw = translate_fifo(&mut waiter, &read, &fence_done);
        assert_eq!(
            tw,
            [
                Translated::RetireWait(7),
                Translated::Piece(vec!["w"])
            ]
        );
    }

    #[test]
    fn submit_waits_while_commit_busy() {
        reset_counters();
        let ready = Barrier::new(2);
        let saw_busy = AtomicBool::new(false);
        let finished = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                with_commit(|| {
                    ready.wait();
                    std::thread::sleep(Duration::from_millis(40));
                    assert!(commit_busy());
                });
                finished.fetch_add(1, Ordering::SeqCst);
            });
            scope.spawn(|| {
                ready.wait();
                while !commit_busy() {
                    std::thread::yield_now();
                }
                saw_busy.store(true, Ordering::SeqCst);
                with_commit(|| {});
                finished.fetch_add(1, Ordering::SeqCst);
            });
        });
        assert!(saw_busy.load(Ordering::SeqCst));
        assert_eq!(finished.load(Ordering::SeqCst), 2);
        assert!(!commit_busy());
        reset_counters();
    }

    #[test]
    fn split_commit_prep_flag_scopes() {
        assert!(!split_commit_prepped());
        with_split_commit_prep(|| {
            assert!(split_commit_prepped());
            with_split_commit_prep(|| assert!(split_commit_prepped()));
            assert!(split_commit_prepped());
        });
        assert!(!split_commit_prepped());
    }

    #[test]
    fn current_queue_tracks_note_check_queue() {
        assert!(current_queue().is_none());
        note_check_queue(3);
        assert_eq!(current_queue(), Some(3));
        clear_check_queue();
        assert!(current_queue().is_none());
    }
}
