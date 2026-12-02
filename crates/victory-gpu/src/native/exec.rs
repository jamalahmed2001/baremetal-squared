//! `VICTORY_EXEC`: per-title-queue execute without TITLE across pump/Metal.
//! `=parallel` / `=check`: TITLE-free concurrent pumps (ALLOW_PARALLEL for =parallel).
//! `=split` / `=split-check`: TRANSLATE then serial COMMIT under TITLE.
//! `=free` / `=free-check`: like split, but COMMIT Metal runs without the TITLE mutex (encode gate).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock};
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
    /// Like split, but Metal/host.execute runs without the TITLE mutex (encode gate exclusive).
    Free,
    /// `=free` vs flag-off pump; fail closed on piece mismatch.
    FreeCheck,
}

thread_local! {
    static OVERRIDE: Cell<Option<Mode>> = const { Cell::new(None) };
    static CURRENT_QUEUE: Cell<Option<usize>> = const { Cell::new(None) };
    /// COMMIT already ran shared prep (follow / remirror / spans); execute skips them.
    static SPLIT_COMMIT_PREPPED: Cell<bool> = const { Cell::new(false) };
    /// `split-check` records flag-off `pump` submit ops for fail-closed compare.
    static FLAG_OFF_RECORD: std::cell::RefCell<Option<Vec<FlagOffOp>>> =
        const { std::cell::RefCell::new(None) };
}

/// Flag-off pump submit op (list identity by `Rc` pointer).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FlagOffOp {
    Piece { queue: usize, lists: Vec<usize> },
    Signal { token: usize, value: u64 },
    Retire { token: usize },
}

pub(crate) fn begin_flag_off_record() {
    FLAG_OFF_RECORD.with(|r| *r.borrow_mut() = Some(Vec::new()));
}

pub(crate) fn end_flag_off_record() -> Vec<FlagOffOp> {
    FLAG_OFF_RECORD.with(|r| r.borrow_mut().take().unwrap_or_default())
}

pub(crate) fn note_flag_off_piece(queue: usize, lists: Vec<usize>) {
    FLAG_OFF_RECORD.with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            v.push(FlagOffOp::Piece { queue, lists });
        }
    });
}

pub(crate) fn note_flag_off_signal(token: usize, value: u64) {
    FLAG_OFF_RECORD.with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            v.push(FlagOffOp::Signal { token, value });
        }
    });
}

pub(crate) fn note_flag_off_retire(token: usize) {
    FLAG_OFF_RECORD.with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            v.push(FlagOffOp::Retire { token });
        }
    });
}

fn effect_to_flag_off(e: &Effect) -> FlagOffOp {
    match e {
        Effect::ExecutePiece { queue, lists } => FlagOffOp::Piece {
            queue: *queue,
            lists: lists.iter().map(|l| Rc::as_ptr(l) as usize).collect(),
        },
        Effect::Signal { token, value } => FlagOffOp::Signal {
            token: *token,
            value: *value,
        },
        Effect::RetireWait { token } => FlagOffOp::Retire { token: *token },
    }
}

/// Fail closed when on-path ExecutePiece effects disagree with a recorded flag-off pump.
/// Signal/Retire retention is checked via held queue shapes after COMMIT (a failed Present
/// never records a submit op but must stay on both FIFOs).
pub(crate) fn assert_split_matches_flag_off(split: &[Effect], flag_off: &[FlagOffOp]) {
    let mut on: Vec<FlagOffOp> = split
        .iter()
        .map(effect_to_flag_off)
        .filter(|o| matches!(o, FlagOffOp::Piece { .. }))
        .collect();
    let mut off: Vec<FlagOffOp> = flag_off
        .iter()
        .filter(|o| matches!(o, FlagOffOp::Piece { .. }))
        .cloned()
        .collect();
    on.sort();
    off.sort();
    if on != off {
        panic!(
            "VICTORY_EXEC=split-check: split≠flag-off pump pieces on={on:?} off={off:?}"
        );
    }
}

/// Process-wide test override so scoped threads see the same `VICTORY_EXEC` mode.
#[cfg(test)]
static TEST_MODE: AtomicU8 = AtomicU8::new(0); // 0=unset … 7=FreeCheck

pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match TEST_MODE.load(Ordering::Acquire) {
        1 => return Mode::Off,
        2 => return Mode::Check,
        3 => return Mode::Parallel,
        4 => return Mode::Split,
        5 => return Mode::SplitCheck,
        6 => return Mode::Free,
        7 => return Mode::FreeCheck,
        _ => {}
    }
    if let Some(m) = OVERRIDE.get() {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_EXEC").ok();
        let m = match raw.as_deref().map(str::trim) {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some("split") => Mode::Split,
            Some("split-check") => Mode::SplitCheck,
            Some("free") => Mode::Free,
            Some("free-check") => Mode::FreeCheck,
            Some("parallel" | "1") => {
                if std::env::var("VICTORY_EXEC_ALLOW_PARALLEL").as_deref() == Ok("1") {
                    Mode::Parallel
                } else {
                    tracing::error!(
                        "VICTORY_EXEC=parallel refused without VICTORY_EXEC_ALLOW_PARALLEL=1; using Off"
                    );
                    Mode::Off
                }
            }
            Some(other) => {
                tracing::error!(value = other, "unknown VICTORY_EXEC value; using Off");
                Mode::Off
            }
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "VICTORY_EXEC: free=encode without TITLE mutex; split=translate/commit; parallel needs ALLOW_PARALLEL"
            );
        }
        m
    })
}

/// Parse helper for unit tests (mirrors [`mode`] env rules without OnceLock).
#[cfg(test)]
pub(crate) fn parse_mode(v: Option<&str>, allow_parallel: bool) -> Mode {
    match v.map(str::trim) {
        None | Some("" | "0") => Mode::Off,
        Some("check") => Mode::Check,
        Some("split") => Mode::Split,
        Some("split-check") => Mode::SplitCheck,
        Some("free") => Mode::Free,
        Some("free-check") => Mode::FreeCheck,
        Some("parallel" | "1") => {
            if allow_parallel {
                Mode::Parallel
            } else {
                Mode::Off
            }
        }
        Some(_) => Mode::Off,
    }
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

pub(crate) fn free() -> bool {
    matches!(mode(), Mode::Free | Mode::FreeCheck)
}

pub(crate) fn free_checking() -> bool {
    matches!(mode(), Mode::FreeCheck)
}

/// Gate / wait_if_encoding: split or free checkout owns the encode gate.
pub(crate) fn gate_exec() -> bool {
    split() || free()
}

static FREE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_free_fallback() {
    FREE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn free_fallbacks() -> u64 {
    FREE_FALLBACKS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_free_fallbacks() {
    FREE_FALLBACKS.store(0, Ordering::Relaxed);
}

/// `VICTORY_EXEC_THREADS=<n>|auto`: parallel TRANSLATE workers (split only). 0/unset = serial.
pub(crate) fn exec_threads() -> usize {
    if !split() && !free() {
        return 0;
    }
    #[cfg(test)]
    if let Some(n) = TEST_THREADS.load(Ordering::Acquire).checked_sub(1) {
        return n;
    }
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("VICTORY_EXEC_THREADS").ok().as_deref().map(str::trim) {
        None | Some("" | "0" | "off") => 0,
        Some("auto") => std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .saturating_sub(2)
            .clamp(2, 8),
        Some(v) => v.parse::<usize>().ok().unwrap_or(0).min(16),
    })
}

#[cfg(test)]
static TEST_THREADS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn with_exec_threads<R>(n: usize, f: impl FnOnce() -> R) -> R {
    struct Guard(usize);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_THREADS.store(self.0, Ordering::Release);
        }
    }
    let _guard = Guard(TEST_THREADS.swap(n + 1, Ordering::AcqRel));
    f()
}

/// Inline below this many queues (no pool wake / join park).
pub(crate) const EXEC_THREADS_INLINE_BELOW: usize = 2;

static EXEC_POOL_INLINE: AtomicU64 = AtomicU64::new(0);
static EXEC_POOL_PARALLEL: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn exec_pool_stats() -> (u64, u64) {
    (
        EXEC_POOL_INLINE.load(Ordering::Relaxed),
        EXEC_POOL_PARALLEL.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
pub(crate) fn exec_pool_stats_reset() {
    EXEC_POOL_INLINE.store(0, Ordering::Relaxed);
    EXEC_POOL_PARALLEL.store(0, Ordering::Relaxed);
}

struct TranslatePool {
    tx: std::sync::mpsc::Sender<PoolMsg>,
}

enum PoolMsg {
    Batch {
        next: Arc<AtomicUsize>,
        end: usize,
        f: Arc<dyn Fn(usize) + Send + Sync + 'static>,
        done: Arc<(Mutex<usize>, std::sync::Condvar)>,
    },
}

fn translate_pool() -> &'static TranslatePool {
    static POOL: OnceLock<TranslatePool> = OnceLock::new();
    POOL.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<PoolMsg>();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..16usize {
            let rx = rx.clone();
            let _ = std::thread::Builder::new()
                .name(format!("victory exec translate {i}"))
                .spawn(move || loop {
                    let msg = {
                        let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                        guard.recv()
                    };
                    let Ok(PoolMsg::Batch {
                        next,
                        end,
                        f,
                        done,
                    }) = msg
                    else {
                        break;
                    };
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= end {
                            break;
                        }
                        f(i);
                    }
                    let (lock, cv) = &*done;
                    let mut left = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *left = left.saturating_sub(1);
                    if *left == 0 {
                        cv.notify_one();
                    }
                });
        }
        TranslatePool { tx }
    })
}

/// Run `f(i)` for `i in 0..n` on the persistent translate pool (or inline when small).
pub(crate) fn map_translate_indices(
    n: usize,
    threads: usize,
    f: impl Fn(usize) + Send + Sync + 'static,
) {
    if n == 0 {
        return;
    }
    let threads = threads.min(n).max(1);
    if threads <= 1 || n < EXEC_THREADS_INLINE_BELOW {
        EXEC_POOL_INLINE.fetch_add(1, Ordering::Relaxed);
        for i in 0..n {
            f(i);
        }
        return;
    }
    EXEC_POOL_PARALLEL.fetch_add(1, Ordering::Relaxed);
    let f = Arc::new(f);
    let next = Arc::new(AtomicUsize::new(0));
    let done = Arc::new((Mutex::new(threads), std::sync::Condvar::new()));
    let pool = translate_pool();
    for _ in 0..threads {
        pool.tx
            .send(PoolMsg::Batch {
                next: next.clone(),
                end: n,
                f: f.clone(),
                done: done.clone(),
            })
            .expect("exec translate pool alive");
    }
    let (lock, cv) = &*done;
    let mut left = lock.lock().unwrap_or_else(|e| e.into_inner());
    while *left > 0 {
        left = cv.wait(left).unwrap_or_else(|e| e.into_inner());
    }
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
    struct Guard {
        prev_atomic: u8,
        prev_override: Option<Mode>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            OVERRIDE.set(self.prev_override);
            TEST_MODE.store(self.prev_atomic, Ordering::Release);
        }
    }
    let code = match m {
        Mode::Off => 1u8,
        Mode::Check => 2,
        Mode::Parallel => 3,
        Mode::Split => 4,
        Mode::SplitCheck => 5,
        Mode::Free => 6,
        Mode::FreeCheck => 7,
    };
    let _guard = Guard {
        prev_atomic: TEST_MODE.swap(code, Ordering::AcqRel),
        prev_override: OVERRIDE.replace(Some(m)),
    };
    f()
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
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            COMMIT_BUSY.store(false, Ordering::Release);
        }
    }
    let _guard = Guard;
    f()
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

/// True while any per-queue encode is in pump_title_free, or split holds the encode gate.
pub(crate) fn encoding_active() -> bool {
    ACTIVE_ENCODES.load(Ordering::Acquire) > 0
}

thread_local! {
    /// Nesting for [`EncodeGateGuard`] on this thread (skip self-wait in `wait_if_encoding`).
    static GATE_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// True when this thread owns the encode gate (COMMIT / Drop restore may touch Title without waiting).
pub(crate) fn holding_encode_gate() -> bool {
    GATE_DEPTH.with(|d| d.get() > 0)
}

/// Encode gate: guests wait on [`encoding_active`]. One rule with [`SplitCheckout`].
pub(crate) struct EncodeGateGuard;

impl EncodeGateGuard {
    pub(crate) fn enter() -> Self {
        GATE_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        ACTIVE_ENCODES.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for EncodeGateGuard {
    fn drop(&mut self) {
        ACTIVE_ENCODES.fetch_sub(1, Ordering::AcqRel);
        GATE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Scoped gate for tests / small windows (prefer [`SplitCheckout`] for split submit).
pub(crate) fn with_translate_gate<R>(f: impl FnOnce() -> R) -> R {
    let _guard = EncodeGateGuard::enter();
    f()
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

/// `=check`: serial translate decisions vs TITLE-free parallel pump (pieces), then unfenced-share scan.
pub(crate) fn check_pending_title_free(title: &mut Title<Metal>, queues: &[usize]) {
    if queues.is_empty() {
        return;
    }
    // Same promote-before-drain as serial `pump` / split.
    title.promote_waits_for_split();
    let mut serial: Vec<Effect> = Vec::new();
    for &q in queues {
        let fifo = title.take_queue_fifo(q);
        let mut clone = fifo.clone();
        serial.extend(title.translate_live(q, &mut clone));
        title.put_queue_fifo(q, fifo);
    }
    begin_flag_off_record();
    check_around_pump(|| {
        pump_pending_title_free(title, queues);
    });
    let parallel = end_flag_off_record();
    assert_parallel_matches_serial(&serial, &parallel);
}

/// Fail closed when serial translate pieces disagree with parallel TITLE-free pump pieces.
pub(crate) fn assert_parallel_matches_serial(serial: &[Effect], parallel: &[FlagOffOp]) {
    let mut on: Vec<FlagOffOp> = serial
        .iter()
        .map(effect_to_flag_off)
        .filter(|o| matches!(o, FlagOffOp::Piece { .. }))
        .collect();
    let mut off: Vec<FlagOffOp> = parallel
        .iter()
        .filter(|o| matches!(o, FlagOffOp::Piece { .. }))
        .cloned()
        .collect();
    on.sort();
    off.sort();
    if on != off {
        panic!(
            "VICTORY_EXEC=check: serial≠parallel pieces serial={on:?} parallel={off:?}"
        );
    }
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
    FREE_FALLBACKS.store(0, Ordering::Relaxed);
}

/// One queue's taken FIFO + translate output (slots filled by [`translate_jobs`]).
pub(crate) struct TranslateJob {
    pub queue: usize,
    pub fifo: Fifo<Rc<NativeList<Metal>>>,
    pub effects: Vec<Effect>,
}

/// TRANSLATE jobs (optional pool). Caller runs split-check against serial separately.
pub(crate) fn translate_jobs(
    jobs: &mut [TranslateJob],
    snap: &super::title::TranslateSnap,
    threads: usize,
) {
    if jobs.is_empty() {
        return;
    }
    let jobs_ptr = jobs.as_mut_ptr() as usize;
    let snap = snap.clone();
    let n = jobs.len();
    let workers = if threads > 1 { threads } else { 1 };
    map_translate_indices(n, workers, move |i| {
        // SAFETY: each index exclusive; jobs live for the call; Effects stay in-slot (!Send Rc).
        let job = unsafe { &mut *(jobs_ptr as *mut TranslateJob).add(i) };
        job.effects = Title::<Metal>::translate_with_snap(job.queue, &mut job.fifo, &snap);
    });
}

/// One rule: gate enters in the TITLE section that takes FIFOs; Drop puts remainders back and leaves the gate.
pub(crate) struct SplitCheckout {
    _gate: EncodeGateGuard,
    title: *mut Title<Metal>,
    jobs: Vec<TranslateJob>,
    /// When true, Drop restores remainders (success path clears this after put under TITLE).
    restore: bool,
}

/// Bake + optional split-check bookkeeping produced under TITLE with [`SplitCheckout`].
pub(crate) struct SplitPrepare {
    pub checkout: SplitCheckout,
    pub snap: super::title::TranslateSnap,
    pub serial: Option<Vec<Vec<Effect>>>,
    pub flag_off: Option<Vec<FlagOffOp>>,
    pub flag_off_queues: Option<Vec<(usize, Vec<crate::hold::ItemShape>)>>,
}

impl SplitCheckout {
    /// Under TITLE: enter gate, then take pending FIFOs (no TITLE unlock between).
    pub(crate) fn take(title: &mut Title<Metal>, submit_queue: usize) -> Self {
        let gate = EncodeGateGuard::enter();
        title.promote_waits_for_split();
        let mut queues = title.pending_queues();
        if !queues.contains(&submit_queue) {
            queues.push(submit_queue);
            queues.sort_unstable();
        }
        let mut jobs: Vec<TranslateJob> = queues
            .into_iter()
            .map(|q| TranslateJob {
                queue: q,
                fifo: title.take_queue_fifo(q),
                effects: Vec::new(),
            })
            .filter(|j| !j.fifo.is_empty() || j.queue == submit_queue)
            .collect();
        if jobs.is_empty() {
            jobs.push(TranslateJob {
                queue: submit_queue,
                fifo: Default::default(),
                effects: Vec::new(),
            });
        }
        Self {
            _gate: gate,
            title: title as *mut Title<Metal>,
            jobs,
            restore: true,
        }
    }

    pub(crate) fn jobs_mut(&mut self) -> &mut Vec<TranslateJob> {
        &mut self.jobs
    }

    pub(crate) fn jobs(&self) -> &[TranslateJob] {
        &self.jobs
    }

    /// Remainders restored under TITLE; Drop will only leave the gate.
    pub(crate) fn put_under_title(&mut self, title: &mut Title<Metal>) {
        for job in &mut self.jobs {
            title.put_queue_fifo(job.queue, std::mem::take(&mut job.fifo));
        }
        self.restore = false;
    }
}

impl Drop for SplitCheckout {
    fn drop(&mut self) {
        if self.restore && !self.title.is_null() {
            // SAFETY: gate still held — guests wait on encoding_active; Title lives in process TITLE.
            let title = unsafe { &mut *self.title };
            for job in self.jobs.drain(..) {
                title.put_queue_fifo(job.queue, job.fifo);
            }
            self.restore = false;
        }
    }
}

impl SplitPrepare {
    /// Under TITLE: gate + take + snap (+ split-check flag-off record when enabled).
    pub(crate) fn under_title(title: &mut Title<Metal>, submit_queue: usize) -> Self {
        let mut checkout = SplitCheckout::take(title, submit_queue);
        let refs: Vec<_> = checkout.jobs.iter().map(|j| &j.fifo).collect();
        let snap = title.bake_translate_snap(&refs);
        let checking = split_checking() || free_checking();
        let serial = if checking {
            Some(
                checkout
                    .jobs
                    .iter()
                    .map(|j| {
                        let mut clone = j.fifo.clone();
                        title.translate_live(j.queue, &mut clone)
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let (flag_off, flag_off_queues) = if checking {
            for j in &checkout.jobs {
                title.put_queue_fifo(j.queue, j.fifo.clone());
            }
            begin_flag_off_record();
            let _ = title.pump_flag_off_for_check();
            let ops = end_flag_off_record();
            let shapes = title.held_queue_shapes();
            for q in title.pending_queues() {
                let _ = title.take_queue_fifo(q);
            }
            (Some(ops), Some(shapes))
        } else {
            (None, None)
        };
        let _ = title.host.publish_remirror_snap();
        Self {
            checkout,
            snap,
            serial,
            flag_off,
            flag_off_queues,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    #[test]
    fn env_values_parse() {
        assert_eq!(parse_mode(None, false), Mode::Off);
        assert_eq!(parse_mode(Some("check"), false), Mode::Check);
        assert_eq!(parse_mode(Some("split"), false), Mode::Split);
        assert_eq!(parse_mode(Some("split-check"), false), Mode::SplitCheck);
        assert_eq!(parse_mode(Some("free"), false), Mode::Free);
        assert_eq!(parse_mode(Some("free-check"), false), Mode::FreeCheck);
        assert_eq!(
            parse_mode(Some("parallel"), false),
            Mode::Off,
            "parallel refused without allow override"
        );
        assert_eq!(parse_mode(Some("parallel"), true), Mode::Parallel);
        assert_eq!(parse_mode(Some("1"), true), Mode::Parallel);
        assert_eq!(
            parse_mode(Some("split_check"), false),
            Mode::Off,
            "unknown values must be Off"
        );
        assert_eq!(parse_mode(Some("on"), false), Mode::Off);
    }

    /// Free COMMIT: encode gate exclusive; guest with_title waits; TITLE mutex not required.
    #[test]
    fn free_commit_gate_blocks_guest_without_title_mutex() {
        reset_counters();
        with_mode(Mode::Free, || {
            if crate::native::glue::with_title(|_| ()).is_none() {
                return;
            }
            let both_ready = Barrier::new(2);
            let guest_started = AtomicBool::new(false);
            let guest_done = AtomicBool::new(false);
            let saw_guest_blocked = AtomicBool::new(false);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let checkout = crate::native::glue::with_title(|t| {
                        t.hold_segments(
                            46,
                            vec![(NativeList::<Metal>::default(), Vec::new())],
                        );
                        SplitCheckout::take(t, 46)
                    })
                    .expect("title for free take");
                    assert!(encoding_active());
                    assert!(holding_encode_gate());
                    // Simulate free COMMIT: gate held, TITLE mutex released.
                    both_ready.wait();
                    while !guest_started.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    for _ in 0..64 {
                        std::thread::yield_now();
                    }
                    saw_guest_blocked.store(!guest_done.load(Ordering::SeqCst), Ordering::SeqCst);
                    drop(checkout);
                });
                scope.spawn(|| {
                    both_ready.wait();
                    assert!(encoding_active());
                    guest_started.store(true, Ordering::SeqCst);
                    super::super::packet::wait_if_encoding();
                    guest_done.store(true, Ordering::SeqCst);
                    assert!(!encoding_active());
                });
            });
            assert!(
                saw_guest_blocked.load(Ordering::SeqCst),
                "guest must wait on encode gate during free COMMIT without TITLE"
            );
            assert_eq!(free_fallbacks(), 0);
        });
        reset_counters();
    }

    #[test]
    fn free_fallback_counter_increments() {
        reset_free_fallbacks();
        assert_eq!(free_fallbacks(), 0);
        note_free_fallback();
        note_free_fallback();
        assert_eq!(free_fallbacks(), 2);
        reset_free_fallbacks();
        assert_eq!(free_fallbacks(), 0);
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
            let both_ready = Barrier::new(2);
            let guest_started = AtomicBool::new(false);
            let guest_done = AtomicBool::new(false);
            let saw_guest_blocked = AtomicBool::new(false);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    enter_queue(9);
                    both_ready.wait();
                    while !guest_started.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    // Guest is in / entering wait_if_encoding while we still hold the gate.
                    for _ in 0..64 {
                        std::thread::yield_now();
                    }
                    saw_guest_blocked.store(!guest_done.load(Ordering::SeqCst), Ordering::SeqCst);
                    leave_queue(9);
                });
                scope.spawn(|| {
                    both_ready.wait();
                    assert!(encoding_active());
                    guest_started.store(true, Ordering::SeqCst);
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

    /// Gate from take (before TITLE unlock) through translate: guest Signal path must wait.
    #[test]
    fn signal_blocked_between_split_take_and_translate() {
        reset_counters();
        with_mode(Mode::Split, || {
            if crate::native::glue::with_title(|_| ()).is_none() {
                return;
            }
            let both_ready = Barrier::new(2);
            let guest_started = AtomicBool::new(false);
            let guest_done = AtomicBool::new(false);
            let saw_guest_blocked = AtomicBool::new(false);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let checkout = crate::native::glue::with_title(|t| {
                        t.hold_segments(
                            42,
                            vec![(NativeList::<Metal>::default(), Vec::new())],
                        );
                        SplitCheckout::take(t, 42)
                    })
                    .expect("title for split take");
                    assert!(encoding_active());
                    assert!(holding_encode_gate());
                    both_ready.wait();
                    while !guest_started.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    for _ in 0..64 {
                        std::thread::yield_now();
                    }
                    saw_guest_blocked.store(!guest_done.load(Ordering::SeqCst), Ordering::SeqCst);
                    drop(checkout);
                });
                scope.spawn(|| {
                    both_ready.wait();
                    assert!(encoding_active());
                    guest_started.store(true, Ordering::SeqCst);
                    // Same wait as Signal / with_title between take and translate.
                    super::super::packet::wait_if_encoding();
                    guest_done.store(true, Ordering::SeqCst);
                    assert!(!encoding_active());
                });
            });
            assert!(
                saw_guest_blocked.load(Ordering::SeqCst),
                "guest Signal must not run while FIFOs are checked out before translate"
            );
            assert!(guest_done.load(Ordering::SeqCst));
        });
        reset_counters();
    }

    /// Device-failed COMMIT: never put_under_title — Drop restores remainders and leaves the gate.
    #[test]
    fn split_checkout_drop_restores_on_device_failed_commit() {
        reset_counters();
        with_mode(Mode::Split, || {
            let Some(()) = crate::native::glue::with_title(|t| {
                t.hold_segments(
                    43,
                    vec![(NativeList::<Metal>::default(), Vec::new())],
                );
                assert!(t.pending_len(43) > 0);
                let checkout = SplitCheckout::take(t, 43);
                assert_eq!(t.pending_len(43), 0, "taken out of held");
                assert!(encoding_active());
                // COMMIT with_title returned None: do not put_under_title.
                drop(checkout);
                assert!(
                    t.pending_len(43) > 0,
                    "Drop must put remainders back on device failed"
                );
                assert!(!encoding_active());
            }) else {
                return;
            };
        });
        reset_counters();
    }

    #[test]
    fn two_queues_replay_concurrently() {
        reset_counters();
        let both_in = Barrier::new(2);
        let in_replay = AtomicUsize::new(0);
        let overlap = AtomicUsize::new(0);
        let finished = AtomicUsize::new(0);
        let queues = [11usize, 22];
        std::thread::scope(|scope| {
            for &q in &queues {
                let both_in = &both_in;
                let in_replay = &in_replay;
                let overlap = &overlap;
                let finished = &finished;
                scope.spawn(move || {
                    enter_queue(q);
                    both_in.wait();
                    let c = in_replay.fetch_add(1, Ordering::SeqCst) + 1;
                    overlap.fetch_max(c, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(5));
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
        // Prefer the local overlap counter: MAX_CONCURRENT can be cleared by a
        // concurrent test's reset_counters under cargo's default test threads.
        assert!(
            overlap.load(Ordering::SeqCst) >= 2 || max_concurrent() >= 2,
            "ACTIVE_ENCODES peak {}, overlap {}, want >= 2",
            max_concurrent(),
            overlap.load(Ordering::SeqCst)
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
        let holder_in = Barrier::new(2);
        let waiter_saw = Barrier::new(2);
        let saw_busy = AtomicBool::new(false);
        let finished = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                with_commit(|| {
                    assert!(commit_busy());
                    holder_in.wait();
                    waiter_saw.wait();
                    assert!(commit_busy());
                });
                finished.fetch_add(1, Ordering::SeqCst);
            });
            scope.spawn(|| {
                holder_in.wait();
                while !commit_busy() {
                    std::thread::yield_now();
                }
                saw_busy.store(true, Ordering::SeqCst);
                waiter_saw.wait();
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

    #[test]
    fn translate_snap_uses_baked_values_not_live_memory() {
        use crate::hold::Item;
        use super::super::title::TranslateSnap;
        use std::time::Instant;
        let list = Rc::new(NativeList::<Metal>::default());
        let mut fifo = Fifo::new();
        fifo.push_back((
            Item::Segment(
                list,
                vec![crate::hold::ValueWait {
                    address: 0x1000,
                    bytes: 4,
                    comparison: 3,
                    reference: 7,
                    mask: 0xffff_ffff,
                }],
            ),
            Instant::now(),
            true,
        ));
        // Snap says the wait is unsatisfied (value 0); without snap a live read might differ.
        let snap = TranslateSnap {
            values: HashMap::from([((0x1000u64, 4u8), Some(0u64))]),
            fence_done: HashMap::new(),
        };
        let effects = Title::<Metal>::translate_with_snap(1, &mut fifo, &snap);
        assert!(
            effects.is_empty(),
            "blocked wait must leave the segment on the FIFO"
        );
        assert_eq!(fifo.len(), 1);
    }

    #[test]
    fn split_check_compares_snap_translate_to_serial_live_shape() {
        use crate::hold::Item;
        use super::super::title::TranslateSnap;
        use std::time::Instant;
        let a = Rc::new(NativeList::<Metal>::default());
        let mut fifo = Fifo::new();
        fifo.push_back((Item::Segment(a, Vec::new()), Instant::now(), true));
        let mut clone = fifo.clone();
        let snap = TranslateSnap::default();
        let split = Title::<Metal>::translate_with_snap(3, &mut fifo, &snap);
        // Serial live with empty waits needs no memory; same effect list.
        let read = |_: u64, _: u8| Some(0u64);
        let fence = |_: usize| 0u64;
        let serial = translate_queue_fifo(3, &mut clone, &read, &fence);
        assert!(
            split == serial,
            "split snap translate must match serial live kinds={:?} vs {:?}",
            split.iter().map(Effect::kind).collect::<Vec<_>>(),
            serial.iter().map(Effect::kind).collect::<Vec<_>>()
        );
    }

    #[cfg(test)]
    fn pool_stats_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn check_serial_parallel_piece_compare() {
        let a = Rc::new(NativeList::<Metal>::default());
        let ptr = Rc::as_ptr(&a) as usize;
        let serial = vec![Effect::ExecutePiece {
            queue: 2,
            lists: vec![a],
        }];
        let parallel = vec![FlagOffOp::Piece {
            queue: 2,
            lists: vec![ptr],
        }];
        assert_parallel_matches_serial(&serial, &parallel);
    }

    #[test]
    #[should_panic(expected = "serial≠parallel")]
    fn check_panics_when_parallel_piece_missing() {
        let a = Rc::new(NativeList::<Metal>::default());
        let serial = vec![Effect::ExecutePiece {
            queue: 2,
            lists: vec![a],
        }];
        assert_parallel_matches_serial(&serial, &[]);
    }

    #[test]
    fn split_check_matches_flag_off_ops_from_effects() {
        let a = Rc::new(NativeList::<Metal>::default());
        let ptr = Rc::as_ptr(&a) as usize;
        // Piece-only compare; Signal/Retire checked via held queue shapes after COMMIT.
        let effects = vec![
            Effect::ExecutePiece {
                queue: 1,
                lists: vec![a.clone()],
            },
            Effect::Signal {
                token: 9,
                value: 3,
            },
        ];
        let flag_off = vec![FlagOffOp::Piece {
            queue: 1,
            lists: vec![ptr],
        }];
        assert_split_matches_flag_off(&effects, &flag_off);
    }

    #[test]
    #[should_panic(expected = "split≠flag-off")]
    fn split_check_panics_when_flag_off_piece_missing() {
        let a = Rc::new(NativeList::<Metal>::default());
        let effects = vec![Effect::ExecutePiece {
            queue: 1,
            lists: vec![a],
        }];
        assert_split_matches_flag_off(&effects, &[]);
    }

    #[test]
    fn split_commit_requeues_failed_signal_at_front() {
        use crate::hold::{requeue_signal_front, signal_leaves_queue, Item};
        use std::time::Instant;
        assert!(!signal_leaves_queue(false));
        assert!(signal_leaves_queue(true));
        // Same rev-push order as commit_effects when signal_held returns false.
        let later = Rc::new(NativeList::<Metal>::default());
        let mut fifo = crate::hold::Fifo::<Rc<NativeList<Metal>>>::new();
        let effects_tail = [
            Effect::Signal {
                token: 7,
                value: 0,
            },
            Effect::ExecutePiece {
                queue: 1,
                lists: vec![later],
            },
        ];
        for effect in effects_tail.iter().rev() {
            match effect {
                Effect::Signal { token, value } => {
                    requeue_signal_front(&mut fifo, *token, *value);
                }
                Effect::ExecutePiece { lists, .. } => {
                    for list in lists.iter().rev() {
                        fifo.push_front((
                            Item::Segment(list.clone(), Vec::new()),
                            Instant::now(),
                            true,
                        ));
                    }
                }
                Effect::RetireWait { .. } => {}
            }
        }
        assert!(
            matches!(fifo.front().map(|(i, ..)| i), Some(Item::Signal(7, 0))),
            "failed Signal must be FIFO head for retry"
        );
    }

    #[test]
    fn flag_off_record_round_trip() {
        begin_flag_off_record();
        note_flag_off_piece(2, vec![0xabc]);
        note_flag_off_signal(7, 1);
        note_flag_off_retire(7);
        let got = end_flag_off_record();
        assert_eq!(
            got,
            vec![
                FlagOffOp::Piece {
                    queue: 2,
                    lists: vec![0xabc]
                },
                FlagOffOp::Signal {
                    token: 7,
                    value: 1
                },
                FlagOffOp::Retire { token: 7 },
            ]
        );
        assert!(end_flag_off_record().is_empty());
    }

    #[test]
    fn exec_threads_inlines_small_batches() {
        let _stats = pool_stats_lock();
        exec_pool_stats_reset();
        with_mode(Mode::Split, || {
            with_exec_threads(4, || {
                assert_eq!(exec_threads(), 4);
                map_translate_indices(1, 4, |_| {});
                assert_eq!(exec_pool_stats(), (1, 0));
                map_translate_indices(4, 4, |_| {});
                assert_eq!(exec_pool_stats().1, 1);
            });
        });
        exec_pool_stats_reset();
    }

    #[test]
    fn parallel_translate_matches_serial_kinds() {
        use crate::hold::Item;
        use super::super::title::TranslateSnap;
        use std::time::Instant;
        let _stats = pool_stats_lock();
        exec_pool_stats_reset();
        with_mode(Mode::Split, || {
            with_exec_threads(4, || {
                let a = Rc::new(NativeList::<Metal>::default());
                let b = Rc::new(NativeList::<Metal>::default());
                let mut fa = Fifo::new();
                let mut fb = Fifo::new();
                fa.push_back((Item::Segment(a, Vec::new()), Instant::now(), true));
                fb.push_back((Item::Segment(b, Vec::new()), Instant::now(), true));
                let mut jobs = vec![
                    TranslateJob {
                        queue: 1,
                        fifo: fa,
                        effects: Vec::new(),
                    },
                    TranslateJob {
                        queue: 2,
                        fifo: fb,
                        effects: Vec::new(),
                    },
                ];
                let snap = TranslateSnap::default();
                let before = exec_pool_stats();
                translate_jobs(&mut jobs, &snap, 4);
                let after = exec_pool_stats();
                assert_eq!(
                    jobs[0].effects.iter().map(Effect::kind).collect::<Vec<_>>(),
                    vec![EffectKind::Execute {
                        queue: 1,
                        segments: 1
                    }]
                );
                assert_eq!(
                    jobs[1].effects.iter().map(Effect::kind).collect::<Vec<_>>(),
                    vec![EffectKind::Execute {
                        queue: 2,
                        segments: 1
                    }]
                );
                // Two jobs with threads>1 takes the pool path; delta avoids cross-test resets.
                assert!(
                    after.1 > before.1,
                    "expected pool parallel bump, before={before:?} after={after:?}"
                );
            });
        });
        exec_pool_stats_reset();
    }
}
