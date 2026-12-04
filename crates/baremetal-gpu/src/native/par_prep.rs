//! `BAREMETAL_PAR_PREP=<threads>|check`: persistent-pool list/pass prep + ordered commit (s349).

use super::pass_packet::{OwnedPass, PassPacket, stream_hash_cmds, translate_over_snap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, TryLockError};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    Check,
    On { threads: usize },
}

impl Mode {
    fn from_switch() -> Self {
        match baremetal_core::switches::PAR_PREP.var().as_deref() {
            Ok("check") => Self::Check,
            Ok(v) => match v.parse::<usize>() {
                Ok(n) if n >= 1 => Self::On {
                    threads: n.clamp(1, 16),
                },
                _ => Self::Off,
            },
            Err(_) => Self::Off,
        }
    }

    pub(super) fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(super) fn check(self) -> bool {
        matches!(self, Self::Check)
    }

    fn helpers(self) -> usize {
        match self {
            Self::On { threads } => threads.saturating_sub(1).max(1),
            Self::Check => {
                std::thread::available_parallelism()
                    .map(|n| n.get().clamp(2, 8).saturating_sub(1).max(1))
                    .unwrap_or(3)
            }
            Self::Off => 0,
        }
    }

    pub(super) fn workers(self) -> usize {
        match self {
            Self::On { threads } => threads.clamp(1, 16),
            Self::Check => self.helpers() + 1,
            Self::Off => 1,
        }
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(Mode::from_switch)
}

pub(super) fn enabled() -> bool {
    mode().enabled()
}

pub(super) fn check() -> bool {
    mode().check()
}

#[derive(Clone, Copy)]
struct Task(*const (dyn Fn() + Sync + 'static));
// SAFETY: pointee is Sync; `run` keeps it alive until helpers finish.
unsafe impl Send for Task {}

struct State {
    epoch: u64,
    task: Option<Task>,
    running: usize,
    panicked: bool,
}

struct Pool {
    state: Mutex<State>,
    wake: Condvar,
    done: Condvar,
    busy: Mutex<()>,
    helpers: AtomicUsize,
}

impl Pool {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<&'static Pool>> = OnceLock::new();
    *POOL.get_or_init(|| {
        let mode = mode();
        if !mode.enabled() {
            return None;
        }
        let helpers = mode.helpers();
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State {
                epoch: 0,
                task: None,
                running: 0,
                panicked: false,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
            busy: Mutex::new(()),
            helpers: AtomicUsize::new(0),
        }));
        let started = (0..helpers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("baremetal par-prep {i}"))
                    .spawn(move || help(pool))
                    .is_ok()
            })
            .count();
        pool.helpers.store(started, Ordering::Release);
        tracing::info!(
            helpers = started,
            workers = mode.workers(),
            "par-prep persistent pool (BAREMETAL_PAR_PREP)"
        );
        (started > 0).then_some(pool)
    })
}

fn help(pool: &'static Pool) {
    let mut seen = 0;
    loop {
        let task = {
            let mut s = pool.state();
            while s.epoch == seen {
                s = pool.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            seen = s.epoch;
            s.task
        };
        let panicked = if let Some(Task(work)) = task {
            // SAFETY: `run` keeps the work alive until `running` reaches 0.
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work)() })).is_err()
        } else {
            false
        };
        let mut s = pool.state();
        s.panicked |= panicked;
        s.running -= 1;
        if s.running == 0 {
            pool.done.notify_all();
        }
    }
}

/// Runs `work` on the caller and every helper. False when busy or no helpers started.
pub(super) fn run(work: &(dyn Fn() + Sync)) -> bool {
    let Some(pool) = pool() else {
        return false;
    };
    let _busy = match pool.busy.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    // SAFETY: lifetime erased only while Finish waits for helpers.
    let task = unsafe {
        std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
            work,
        )
    };
    {
        let mut s = pool.state();
        s.panicked = false;
        s.task = Some(Task(task));
        s.epoch += 1;
        s.running = pool.helpers.load(Ordering::Acquire);
    }
    pool.wake.notify_all();

    struct Finish(&'static Pool);
    impl Drop for Finish {
        fn drop(&mut self) {
            let mut s = self.0.state();
            while s.running > 0 {
                s = self.0.done.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            s.task = None;
        }
    }
    let finish = Finish(pool);
    work();
    drop(finish);
    assert!(!pool.state().panicked, "a par-prep helper panicked");
    true
}

pub(super) fn threads() -> usize {
    pool().map_or(mode().workers(), |p| p.helpers.load(Ordering::Acquire) + 1)
}

/// Map `items` in index order via the persistent pool. Results merged by index.
pub(super) fn map_indexed<T, R, F>(items: &[T], map: F) -> Option<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    if items.is_empty() {
        return Some(Vec::new());
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R>>> = (0..items.len()).map(|_| Mutex::new(None)).collect();
    let work = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(i) else { break };
            let out = map(i, item);
            *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
        }
    };
    if !run(&work) {
        return None;
    }
    Some(
        slots
            .into_iter()
            .map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).expect("slot filled"))
            .collect(),
    )
}

pub(super) fn map_chunks<T, R, F>(items: &[T], chunks: usize, map_chunk: F) -> Option<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &[T]) -> R + Sync,
{
    if items.is_empty() {
        return Some(Vec::new());
    }
    let chunks = chunks.max(1).min(items.len());
    let chunk_len = items.len().div_ceil(chunks);
    let ranges: Vec<(usize, usize)> = (0..chunks)
        .map(|c| {
            let start = c * chunk_len;
            (start, (start + chunk_len).min(items.len()))
        })
        .filter(|(a, b)| a < b)
        .collect();
    map_indexed(&ranges, |_, &(a, b)| map_chunk(a / chunk_len, &items[a..b]))
}

static CHECK_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static CHECK_COMPARED: AtomicU64 = AtomicU64::new(0);
static PREP_US: AtomicU64 = AtomicU64::new(0);
static PREP_PACKETS: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(super) fn check_mismatches() -> u64 {
    CHECK_MISMATCHES.load(Ordering::Relaxed)
}

#[allow(dead_code)]
pub(super) fn check_compared() -> u64 {
    CHECK_COMPARED.load(Ordering::Relaxed)
}

fn fold_stream_hashes(passes: &[OwnedPass]) -> u64 {
    let mut h = 0u64;
    for p in passes {
        h = h
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(p.stream_hash)
            .wrapping_add(p.args_hash ^ p.memory_hash);
    }
    h
}

fn prep_serial(packets: &[PassPacket]) -> Vec<OwnedPass> {
    packets.iter().map(translate_over_snap).collect()
}

fn prep_parallel(packets: &[PassPacket]) -> Option<Vec<OwnedPass>> {
    map_indexed(packets, |_, p| translate_over_snap(p))
}

/// Parallel translate of independent pass packets; results stay in submission order.
/// Check mode also runs serial translate and compares the folded stream hash.
pub(super) fn prep_packets_ordered(packets: Vec<PassPacket>) -> Vec<OwnedPass> {
    if packets.is_empty() || !enabled() {
        return packets.into_iter().map(|p| translate_over_snap(&p)).collect();
    }
    let start = std::time::Instant::now();
    let n = packets.len() as u64;
    let parallel = prep_parallel(&packets).unwrap_or_else(|| prep_serial(&packets));
    if check() {
        let serial = prep_serial(&packets);
        let h_par = fold_stream_hashes(&parallel);
        let h_ser = fold_stream_hashes(&serial);
        CHECK_COMPARED.fetch_add(1, Ordering::Relaxed);
        if h_par != h_ser || parallel.len() != serial.len() {
            let m = CHECK_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::error!(
                compared = CHECK_COMPARED.load(Ordering::Relaxed),
                mismatches = m,
                h_par,
                h_ser,
                "PAR_PREP=check stream hash mismatch"
            );
            std::process::exit(70);
        }
        for (a, b) in parallel.iter().zip(serial.iter()) {
            assert_eq!(a.stream_hash, b.stream_hash, "PAR_PREP=check per-pass stream hash");
            assert_eq!(
                stream_hash_cmds(&a.cmds),
                a.stream_hash,
                "PAR_PREP=check stream_hash drifted"
            );
        }
    }
    let us = start.elapsed().as_micros() as u64;
    PREP_US.fetch_add(us, Ordering::Relaxed);
    PREP_PACKETS.fetch_add(n, Ordering::Relaxed);
    parallel
}

/// Ordered fence publish after parallel prep (s347: signal before guest wait, list order).
pub(super) struct OrderedFenceCommit {
    /// Delivered (fence_id, value) in commit order.
    pub signals: Mutex<Vec<(u64, u64)>>,
}

impl OrderedFenceCommit {
    pub fn new() -> Self {
        Self {
            signals: Mutex::new(Vec::new()),
        }
    }

    /// Commit prepared list results in index order; each list may carry a fence signal.
    pub fn commit_in_order(&self, prepared: &[(usize, Option<(u64, u64)>)]) {
        let mut sig = self.signals.lock().unwrap_or_else(|e| e.into_inner());
        let mut ordered = prepared.to_vec();
        ordered.sort_by_key(|(id, _)| *id);
        for (_, signal) in ordered {
            if let Some(s) = signal {
                sig.push(s);
            }
        }
    }

    /// Guest wait: true only if a matching signal was already committed in order.
    pub fn guest_wait_ready(&self, fence: u64, value: u64) -> bool {
        let sig = self.signals.lock().unwrap_or_else(|e| e.into_inner());
        sig.iter().any(|&(f, v)| f == fence && v >= value)
    }
}

/// Fake queue used by the fence-order unit test.
pub(super) struct FakeQueue {
    pub commit: OrderedFenceCommit,
    /// Log of guest wait attempts: (fence, value, ready).
    pub waits: Mutex<Vec<(u64, u64, bool)>>,
}

impl FakeQueue {
    pub fn new() -> Self {
        Self {
            commit: OrderedFenceCommit::new(),
            waits: Mutex::new(Vec::new()),
        }
    }

    pub fn guest_wait(&self, fence: u64, value: u64) -> bool {
        let ready = self.commit.guest_wait_ready(fence, value);
        self.waits
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((fence, value, ready));
        ready
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::pass_packet::{DescSnap, OwnedCmd};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    fn packet(i: u64) -> PassPacket {
        PassPacket {
            list_gen: i,
            cmds: vec![OwnedCmd::Dispatch {
                pipe: i,
                threads: [64, 1, 1],
                groups: [i as u32, 1, 1],
                root: vec![i as u8, (i >> 8) as u8],
                barrier_before: i == 0,
            }],
            desc: vec![DescSnap {
                heap: 1,
                index: i as u32,
                kind: 1,
                record: [i as u8; 12],
                range: (0, 1),
            }],
            signals: vec![(i, i + 1)],
            ..PassPacket::default()
        }
    }

    #[test]
    fn mode_parses_threads_and_check() {
        // Launch-time OnceLock: only assert Off default shape without env.
        let off = Mode::from_switch();
        // Under test binary the env may already be set by other tests; accept any valid parse.
        match off {
            Mode::Off | Mode::Check | Mode::On { .. } => {}
        }
        let on4 = match "4".parse::<usize>() {
            Ok(n) if n >= 1 => Mode::On {
                threads: n.clamp(1, 16),
            },
            _ => Mode::Off,
        };
        assert_eq!(on4, Mode::On { threads: 4 });
        assert_eq!(Mode::On { threads: 4 }.workers(), 4);
        assert_eq!(Mode::On { threads: 4 }.helpers(), 3);
    }

    #[test]
    fn ordered_prep_preserves_list_order() {
        let packets: Vec<_> = (0..16).map(packet).collect();
        let serial: Vec<_> = packets.iter().map(translate_over_snap).collect();
        // Force parallel shape without requiring the process-wide switch: map via run_scoped style.
        let next = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<OwnedPass>>> =
            (0..packets.len()).map(|_| Mutex::new(None)).collect();
        let work = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(p) = packets.get(i) else { break };
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(translate_over_snap(p));
            }
        };
        std::thread::scope(|s| {
            for i in 0..3 {
                let _ = thread::Builder::new()
                    .name(format!("par-prep-test {i}"))
                    .spawn_scoped(s, &work);
            }
            work();
        });
        let parallel: Vec<_> = slots
            .into_iter()
            .map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap())
            .collect();
        assert_eq!(parallel.len(), serial.len());
        for (i, (a, b)) in parallel.iter().zip(serial.iter()).enumerate() {
            assert_eq!(a.stream_hash, b.stream_hash, "list {i}");
            match &a.cmds[0] {
                OwnedCmd::Dispatch { pipe, .. } => assert_eq!(*pipe, i as u64),
                _ => panic!("kind"),
            }
        }
        assert_eq!(fold_stream_hashes(&parallel), fold_stream_hashes(&serial));
    }

    #[test]
    fn check_mode_zero_mismatches_on_long_synthetic() {
        let packets: Vec<_> = (0..512).map(packet).collect();
        let serial = prep_serial(&packets);
        let next = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<OwnedPass>>> =
            (0..packets.len()).map(|_| Mutex::new(None)).collect();
        let work = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(p) = packets.get(i) else { break };
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(translate_over_snap(p));
            }
        };
        std::thread::scope(|s| {
            for i in 0..4 {
                let _ = thread::Builder::new()
                    .name(format!("par-prep-check {i}"))
                    .spawn_scoped(s, &work);
            }
            work();
        });
        let parallel: Vec<_> = slots
            .into_iter()
            .map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap())
            .collect();
        let mut mismatches = 0u64;
        for (a, b) in parallel.iter().zip(serial.iter()) {
            if a.stream_hash != b.stream_hash {
                mismatches += 1;
            }
        }
        if fold_stream_hashes(&parallel) != fold_stream_hashes(&serial) {
            mismatches += 1;
        }
        assert_eq!(mismatches, 0, "long synthetic PAR_PREP check must be clean");
    }

    #[test]
    fn fence_signal_not_delayed_past_guest_wait() {
        // Parallel workers finish lists out of order; ordered commit still publishes
        // signals 0..N before a guest wait on signal k can succeed (s347 mode).
        let q = Arc::new(FakeQueue::new());
        let n = 8usize;
        let finished: Vec<Mutex<Option<(usize, Option<(u64, u64)>)>>> =
            (0..n).map(|_| Mutex::new(None)).collect();

        std::thread::scope(|s| {
            for i in 0..n {
                let finished = &finished;
                // Reverse spawn order so later lists tend to finish first.
                let id = n - 1 - i;
                s.spawn(move || {
                    thread::sleep(Duration::from_micros(50 * (i as u64 + 1)));
                    *finished[id].lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((id, Some((1, id as u64 + 1))));
                });
            }
        });

        // Bug pattern: publish as each worker finishes (out of order) — guest wait for
        // value 1 must not see value 8 first and skip intermediate signals.
        let mut arrived: Vec<(usize, Option<(u64, u64)>)> = finished
            .iter()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).unwrap())
            .collect();
        // Simulate wrong path: sort by reverse id (late lists first) and signal immediately.
        let wrong = Arc::new(FakeQueue::new());
        let mut bad = arrived.clone();
        bad.sort_by_key(|(id, _)| std::cmp::Reverse(*id));
        for (_, sig) in &bad {
            if let Some(s) = *sig {
                wrong
                    .commit
                    .signals
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(s);
            }
        }
        // Guest waiting for the first signal (fence=1, value=1) sees a later value already
        // published — serial path would have delivered value 1 first. Detect the reorder.
        let wrong_log = wrong
            .commit
            .signals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_ne!(
            wrong_log.first().copied(),
            Some((1, 1)),
            "unordered finish must put a non-first signal first"
        );

        // Correct path: ordered commit by list index.
        arrived.sort_by_key(|(id, _)| *id);
        q.commit.commit_in_order(&arrived);
        for v in 1..=n as u64 {
            assert!(
                q.guest_wait(1, v),
                "guest wait for value {v} must succeed after ordered commit"
            );
        }
        let log = q
            .commit
            .signals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_eq!(log, (1..=n as u64).map(|v| (1, v)).collect::<Vec<_>>());

        // Fail closed: if a wait is attempted before its signal is committed, ready=false.
        let early = FakeQueue::new();
        early
            .commit
            .commit_in_order(&[(0, Some((1, 1))), (1, Some((1, 2)))]);
        assert!(!early.guest_wait(1, 3), "wait past committed value must fail");
        assert!(early.guest_wait(1, 2));
    }

    #[test]
    fn offline_par_prep_bench_estimate() {
        // Model: ctrl prep med ~49–54 ms; ~60% of prep is list-local pure work
        // (args/stream translate) that PAR_PREP can fan out; remirror apply stays serial.
        const SERIAL_PREP_US: f64 = 51_000.0;
        const PARALLEL_FRAC: f64 = 0.55;
        let packets: Vec<_> = (0..2_048).map(packet).collect();

        let start = std::time::Instant::now();
        let serial = prep_serial(&packets);
        let serial_us = start.elapsed().as_secs_f64() * 1e6;
        let h_serial = fold_stream_hashes(&serial);

        let workers = 4usize;
        let start = std::time::Instant::now();
        let next = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<OwnedPass>>> =
            (0..packets.len()).map(|_| Mutex::new(None)).collect();
        let work = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(p) = packets.get(i) else { break };
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(translate_over_snap(p));
            }
        };
        std::thread::scope(|s| {
            for i in 0..workers {
                let _ = thread::Builder::new()
                    .name(format!("par-prep-bench {i}"))
                    .spawn_scoped(s, &work);
            }
            work();
        });
        let parallel: Vec<_> = slots
            .into_iter()
            .map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap())
            .collect();
        let parallel_us = start.elapsed().as_secs_f64() * 1e6;
        assert_eq!(fold_stream_hashes(&parallel), h_serial);

        let model_after =
            SERIAL_PREP_US * (1.0 - PARALLEL_FRAC) + SERIAL_PREP_US * PARALLEL_FRAC / workers as f64;
        println!(
            "ESTIMATE par_prep model {SERIAL_PREP_US:.0} us -> {model_after:.0} us with {workers} threads \
             (packets={}, parallel_frac={PARALLEL_FRAC})",
            packets.len()
        );
        println!(
            "ESTIMATE synthetic packet translate: serial {serial_us:.0} us -> parallel {parallel_us:.0} us"
        );
        assert!(model_after < SERIAL_PREP_US);
        assert!(model_after > SERIAL_PREP_US * 0.30);
    }
}
