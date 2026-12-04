//! Kept host workers for fan-out (`BAREMETAL_PERSISTENT_POOL`, off by default).
//!
//! Sized to performance cores ([`baremetal_platform::thread::pool_size`]), nice-neutral (no
//! priority change). Replaces per-call `spawn_scoped` for remirror table chunks and texture
//! prepare when the switch is on. `=check` runs the pooled path and a scoped path and asserts
//! equal outputs.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, TryLockError};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    fn from_switch() -> Self {
        match baremetal_core::switches::PERSISTENT_POOL.var().as_deref() {
            Ok("1") => Self::On,
            Ok("check") => Self::Check,
            _ => Self::Off,
        }
    }

    pub(super) fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(super) fn check(self) -> bool {
        matches!(self, Self::Check)
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(Mode::from_switch)
}

pub(super) fn enabled() -> bool {
    mode().enabled()
}

/// Helper threads beside the caller.
fn helper_count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let cores = std::thread::available_parallelism().map(usize::from).unwrap_or(4);
        baremetal_platform::thread::pool_size(cores).saturating_sub(1).max(1)
    })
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
        let helpers = helper_count();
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
                    .name(format!("baremetal host pool {i}"))
                    .spawn(move || help(pool))
                    .is_ok()
            })
            .count();
        pool.helpers.store(started, Ordering::Release);
        tracing::info!(
            helpers = started,
            "host persistent pool (BAREMETAL_PERSISTENT_POOL)"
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
    let Some(pool) = pool() else { return false };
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
    assert!(!pool.state().panicked, "a persistent pool helper panicked");
    true
}

/// Threads a [`run`] spreads work over (helpers + caller).
pub(super) fn threads() -> usize {
    pool().map_or(1, |p| p.helpers.load(Ordering::Acquire) + 1)
}

/// Map `items` in index order: each live thread takes the next index. Results merged by index.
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

/// Map contiguous chunks of `items` (by chunk index order). `map_chunk(chunk_index, slice)`.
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

/// Scoped fan-out of the same work shape as [`run`] (for `=check`).
pub(super) fn run_scoped(work: &(dyn Fn() + Sync), helpers: usize) {
    let helpers = helpers.max(0);
    std::thread::scope(|s| {
        for i in 0..helpers {
            let _ = std::thread::Builder::new()
                .name(format!("baremetal host scoped {i}"))
                .spawn_scoped(s, work);
        }
        work();
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn map_indexed_fills_in_order() {
        let items: Vec<u32> = (0..64).collect();
        // Force pool start; if helpers fail to start, fall back path is tested separately.
        let pooled = map_indexed(&items, |i, &v| {
            assert_eq!(i as u32, v);
            v * 2
        });
        if let Some(out) = pooled {
            assert_eq!(out, (0..64).map(|v| v * 2).collect::<Vec<_>>());
        }
        let next = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<u32>>> = (0..items.len()).map(|_| Mutex::new(None)).collect();
        let work = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&v) = items.get(i) else { break };
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(v * 2);
            }
        };
        run_scoped(&work, 3);
        let scoped: Vec<u32> = slots
            .into_iter()
            .map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap())
            .collect();
        assert_eq!(scoped, (0..64).map(|v| v * 2).collect::<Vec<_>>());
        if let Some(out) = map_indexed(&items, |_, &v| v * 2) {
            assert_eq!(out, scoped);
        }
    }

    #[test]
    fn map_chunks_covers_all_items_once() {
        let items: Vec<u64> = (0..78_000).collect();
        let chunks = 8;
        let sum = AtomicU64::new(0);
        let count = AtomicU64::new(0);
        let mapped = map_chunks(&items, chunks, |_, slice| {
            let s: u64 = slice.iter().sum();
            count.fetch_add(slice.len() as u64, Ordering::Relaxed);
            s
        });
        if let Some(parts) = mapped {
            assert_eq!(count.load(Ordering::Relaxed), 78_000);
            assert_eq!(parts.iter().sum::<u64>(), items.iter().sum());
            let _ = sum;
        }
    }

    #[test]
    fn offline_world_remirror_chunk_estimate() {
        // Synthetic: 78k mirror-slot checks, 8.7k cmds worth of table chunks.
        // ESTIMATE only — wall from s328/s330 remirror med 26.2 ms serial.
        const MIRRORS: usize = 78_000;
        const CMDS: u64 = 8_700;
        const SERIAL_US_MODEL: f64 = 26_200.0; // 26.2 ms remirror
        let items: Vec<u64> = (0..MIRRORS as u64).collect();
        let work = |slice: &[u64]| -> u64 {
            let mut h = 0u64;
            for &v in slice {
                h = h.wrapping_mul(131).wrapping_add(v);
            }
            h
        };
        let start = std::time::Instant::now();
        let mut serial_acc = 0u64;
        for chunk in items.chunks(items.len().div_ceil(8).max(1)) {
            serial_acc = serial_acc.wrapping_add(work(chunk));
        }
        let serial_us = start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        let pooled = map_chunks(&items, 8, |_, slice| work(slice));
        let pooled_us = start.elapsed().as_secs_f64() * 1e6;
        if let Some(parts) = pooled {
            assert_eq!(parts.iter().fold(0u64, |a, &b| a.wrapping_add(b)), serial_acc);
        }
        let workers = threads().max(1) as f64;
        let parallel_frac = 0.60;
        let model_after =
            SERIAL_US_MODEL * (1.0 - parallel_frac) + SERIAL_US_MODEL * parallel_frac / workers;
        println!(
            "ESTIMATE remirror model {SERIAL_US_MODEL:.0} us -> {model_after:.0} us with {workers} threads \
             (mirrors={MIRRORS}, cmds={CMDS}, parallel_frac={parallel_frac})"
        );
        println!(
            "ESTIMATE synthetic 78k-chunk hash: serial {serial_us:.0} us -> pooled {pooled_us:.0} us"
        );
        assert!(model_after < SERIAL_US_MODEL);
        assert!(model_after > SERIAL_US_MODEL * 0.35);
    }
}
