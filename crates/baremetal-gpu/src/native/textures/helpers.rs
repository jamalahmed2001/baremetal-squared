//! Kept helper threads for texture reads (`BAREMETAL_TEXTURE_HELPERS`, off by default).
//!
//! A submission reads its textures' memory on several threads (`textures::prepare`), and before
//! this the threads were made for each batch and ended with it: five thread starts and joins a
//! batch, some 20 batches a frame, each new thread starting on a cold stack. FoxHound's submitting
//! thread spreads its refreshes over helper threads that live for the whole run and are woken at
//! each submission (`VICTORY_WIDE_THREADS`, `VICTORY_PASSES_HOT` in readmet3xt-lab/foxhound,
//! GPL-3.0): this is that idea for our texture reads. The same helpers also take the off-lock
//! probe rounds (`textures::read_probes`), which ran on the submitting thread alone.
//!
//! One piece of work runs at a time. [`run`] answers false when the helpers are busy with
//! another caller's work or could not be started; the caller then does the work its own way.

#[cfg(target_os = "macos")]
use super::{
    MIN_SYNC_HOT, PoolTable, ProbeJob, ProbeSample, probe_glyph_one, probe_one,
};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, TryLockError};

/// Helper threads beside the calling thread: `textures::SYNC_THREADS` less the caller.
pub(crate) const HELPERS: usize = super::SYNC_THREADS - 1;

/// Duration a helper spins on `epoch` before parking on `wake` `Condvar`.
const HELPER_SPIN: std::time::Duration = std::time::Duration::from_micros(25);
/// Duration a caller spins on `remaining` before parking on `done` `Condvar`.
const CALLER_SPIN: std::time::Duration = std::time::Duration::from_micros(25);

/// Whether texture reads use the kept helpers (`BAREMETAL_TEXTURE_HELPERS`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| baremetal_core::switches::TEXTURE_HELPERS.on());
    #[cfg(target_os = "macos")]
    let on = super::super::ab::Switch::TextureHelpers.enabled(on);
    on
}

/// Thin-pointer wrapper around the fat trait-object pointer for [`Pool::task`].
/// `run_always` keeps it on the stack and `Detached` keeps it boxed until `remaining` reaches 0.
struct TaskSlot {
    work: *const (dyn Fn() + Sync + 'static),
}

struct Pool {
    /// Counts the pieces of work handed out; each helper runs every epoch once.
    epoch: AtomicU64,
    /// Current work slot pointer, valid while `remaining > 0`.
    task: AtomicPtr<TaskSlot>,
    /// Helpers that have not finished the current piece of work.
    remaining: AtomicUsize,
    /// Helpers currently parked (or entering park) on `wake`.
    sleeping: AtomicUsize,
    panicked: AtomicBool,
    /// Caller currently parked (or entering park) on `done`.
    done_waiting: AtomicBool,
    wake_lock: Mutex<()>,
    wake: Condvar,
    done_lock: Mutex<()>,
    done: Condvar,
    /// Held by the caller whose work the helpers run.
    busy: Mutex<()>,
    /// Helpers that started.
    helpers: AtomicUsize,
}

impl Pool {
    fn publish(&self, slot: *mut TaskSlot, helpers: usize) {
        self.panicked.store(false, Ordering::Relaxed);
        self.remaining.store(helpers, Ordering::Relaxed);
        self.task.store(slot, Ordering::Release);
        // SeqCst orders the epoch bump before the `sleeping` load (paired with helper's
        // `sleeping.fetch_add(1, SeqCst)` before `epoch.load(SeqCst)`), preventing lost wakes.
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.sleeping.load(Ordering::SeqCst) > 0 {
            let _g = self.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_all();
        }
    }

    fn wait_done(&self) {
        if self.remaining.load(Ordering::Acquire) == 0 {
            return;
        }
        let start = std::time::Instant::now();
        let mut spins: u32 = 0;
        loop {
            std::hint::spin_loop();
            if self.remaining.load(Ordering::Acquire) == 0 {
                return;
            }
            spins = spins.wrapping_add(1);
            if (spins & 63) == 0 && start.elapsed() >= CALLER_SPIN {
                break;
            }
        }
        let mut guard = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.done_waiting.store(true, Ordering::SeqCst);
        while self.remaining.load(Ordering::SeqCst) > 0 {
            guard = self.done.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        self.done_waiting.store(false, Ordering::Release);
    }

    fn wait_for_epoch(&self, seen: u64) -> u64 {
        let mut e = self.epoch.load(Ordering::Acquire);
        if e != seen {
            return e;
        }
        let start = std::time::Instant::now();
        let mut spins: u32 = 0;
        loop {
            std::hint::spin_loop();
            e = self.epoch.load(Ordering::Acquire);
            if e != seen {
                return e;
            }
            spins = spins.wrapping_add(1);
            if (spins & 63) == 0 && start.elapsed() >= HELPER_SPIN {
                break;
            }
        }
        let mut guard = self.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.sleeping.fetch_add(1, Ordering::SeqCst);
        loop {
            e = self.epoch.load(Ordering::SeqCst);
            if e != seen {
                self.sleeping.fetch_sub(1, Ordering::SeqCst);
                return e;
            }
            guard = self.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The helpers, started on first use; `None` if not one could start.
fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<&'static Pool>> = OnceLock::new();
    *POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            epoch: AtomicU64::new(0),
            task: AtomicPtr::new(std::ptr::null_mut()),
            remaining: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            done_waiting: AtomicBool::new(false),
            wake_lock: Mutex::new(()),
            wake: Condvar::new(),
            done_lock: Mutex::new(()),
            done: Condvar::new(),
            busy: Mutex::new(()),
            helpers: AtomicUsize::new(0),
        }));
        let started = (0..HELPERS)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("baremetal texture helper {i}"))
                    .spawn(move || help(pool))
                    .is_ok()
            })
            .count();
        pool.helpers.store(started, Ordering::Release);
        tracing::info!(
            helpers = started,
            "texture reads: kept helper threads (BAREMETAL_TEXTURE_HELPERS)"
        );
        (started > 0).then_some(pool)
    })
}

/// A helper: runs each piece of work once, then spins briefly before parking for the next.
fn help(pool: &'static Pool) {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        // SAFETY: sets QoS class on this persistent texture helper thread only.
        unsafe {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        }
    }
    let mut seen = 0u64;
    loop {
        seen = pool.wait_for_epoch(seen);
        let slot = pool.task.load(Ordering::Acquire);
        let panicked = if !slot.is_null() {
            // A panic must not end the helper: `run` would wait for it for good.
            // SAFETY: `publish` keeps `slot` and its pointee alive until `remaining` reaches 0.
            let work = unsafe { (*slot).work };
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work)() })).is_err()
        } else {
            false
        };
        if panicked {
            pool.panicked.store(true, Ordering::Release);
        }
        if pool.remaining.fetch_sub(1, Ordering::SeqCst) == 1
            && pool.done_waiting.load(Ordering::SeqCst)
        {
            let _g = pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            pool.done.notify_all();
        }
    }
}

/// Runs `work` on the calling thread and on every helper at once, and returns when all of them
/// have returned from it. False (and `work` not run) when the helpers are busy with another
/// caller's work or none could be started.
pub(crate) fn run(work: &(dyn Fn() + Sync)) -> bool {
    run_always(work)
}

/// Runs `work` across the persistent helper threads without checking `BAREMETAL_TEXTURE_HELPERS`.
pub(crate) fn run_always(work: &(dyn Fn() + Sync)) -> bool {
    let Some(pool) = pool() else { return false };
    let _busy = match pool.busy.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    // SAFETY: only the lifetime changes. `Finish` (declared after `task_slot`) waits for every
    // helper to finish before `task_slot` or `work` can be invalidated, including on unwind.
    let task = unsafe {
        std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
            work,
        )
    };
    let task_slot = TaskSlot { work: task };
    struct Finish(&'static Pool);
    impl Drop for Finish {
        fn drop(&mut self) {
            self.0.wait_done();
            self.0.task.store(std::ptr::null_mut(), Ordering::Release);
        }
    }
    let finish = Finish(pool);
    pool.publish(
        (&task_slot as *const TaskSlot).cast_mut(),
        pool.helpers.load(Ordering::Acquire),
    );
    work();
    drop(finish);
    let panicked = pool.panicked.load(Ordering::Acquire);
    assert!(!panicked, "a texture read helper panicked");
    true
}

/// Work the helpers alone run while the caller goes on ([`run_detached`]). Dropping it waits for
/// them; until then the helpers are busy, and other callers do their work their own way.
pub(crate) struct Detached {
    pool: &'static Pool,
    task_slot: *mut TaskSlot,
    work: *mut (dyn Fn() + Sync + Send),
    _busy: MutexGuard<'static, ()>,
}

impl Drop for Detached {
    fn drop(&mut self) {
        self.pool.wait_done();
        self.pool.task.store(std::ptr::null_mut(), Ordering::Release);
        // SAFETY: `wait_done()` joined every helper and cleared `pool.task`, so we hold exclusive
        // ownership of both raw allocations produced by `Box::into_raw` in `run_detached`.
        unsafe {
            drop(Box::from_raw(self.task_slot));
            drop(Box::from_raw(self.work));
        }
        let panicked = self.pool.panicked.load(Ordering::Acquire);
        assert!(!panicked || std::thread::panicking(), "a texture helper panicked");
    }
}

/// Starts `work` once on every helper (not on the caller) and returns at once with the number
/// of helpers that run it; `Err(work)` (not started) when they are busy or none could start.
pub(crate) fn run_detached(
    work: Box<dyn Fn() + Sync + Send>,
) -> Result<(Detached, usize), Box<dyn Fn() + Sync + Send>> {
    let Some(pool) = pool() else { return Err(work) };
    let busy = match pool.busy.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return Err(work),
    };
    // Convert both boxes into raw pointers *before* publishing so moving `Detached` never moves a
    // `Box` (`noalias`) while helpers concurrently dereference it.
    let work_ptr = Box::into_raw(work);
    // SAFETY: `Detached::drop` waits for every helper before reclaiming `task_slot` and `work`.
    let task = unsafe {
        std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
            work_ptr as *const (dyn Fn() + Sync),
        )
    };
    let slot_ptr = Box::into_raw(Box::new(TaskSlot { work: task }));
    let helpers = pool.helpers.load(Ordering::Acquire);
    pool.publish(slot_ptr, helpers);
    Ok((Detached { pool, task_slot: slot_ptr, work: work_ptr, _busy: busy }, helpers))
}

/// Threads a [`run`] spreads its work over: the helpers and the caller.
#[cfg(any(target_os = "macos", test))]
fn threads() -> usize {
    pool().map_or(1, |p| p.helpers.load(Ordering::Acquire) + 1)
}

/// Probes claimed per atomic fetch in [`spread_round_with`] (reduces atomic + clock overhead).
#[cfg(target_os = "macos")]
const PROBE_CHUNK: usize = 8;

/// Cap on scoped fallback worker threads when the persistent helpers are busy.
#[cfg(target_os = "macos")]
const SCOPED_PROBE_THREADS: usize = 4;

#[cfg(target_os = "macos")]
fn spread_round_with(
    memory: &PoolTable,
    round: usize,
    entries: &[ProbeJob],
    budget: std::time::Duration,
    worker_count: usize,
    dispatch: impl FnOnce(&(dyn Fn() + Sync)) -> bool,
) -> Option<Vec<ProbeSample>> {
    use std::cell::UnsafeCell;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    struct ProbeSlotBuf(Vec<UnsafeCell<Option<ProbeSample>>>);
    // SAFETY: workers claim disjoint `start..end` chunks via `next.fetch_add(PROBE_CHUNK, Relaxed)`,
    // so each slot `i < limit` is written by at most one thread; reads happen only after `dispatch`
    // joins all workers.
    unsafe impl Sync for ProbeSlotBuf {}
    impl ProbeSlotBuf {
        #[inline]
        unsafe fn write(&self, i: usize, sample: ProbeSample) {
            // SAFETY: caller guarantees `i < self.0.len()` and exclusive access to index `i`.
            unsafe {
                *self.0.get_unchecked(i).get() = Some(sample);
            }
        }
    }

    thread_local! {
        static SLOT_SCRATCH: std::cell::RefCell<Vec<UnsafeCell<Option<ProbeSample>>>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    let limit = if budget.is_zero() {
        entries.len().min(MIN_SYNC_HOT)
    } else {
        entries.len()
    };
    let until = std::time::Instant::now() + budget / (worker_count.max(1) as u32);
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let mut raw_slots = SLOT_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    raw_slots.clear();
    raw_slots.resize_with(limit, || UnsafeCell::new(None));
    let slots = ProbeSlotBuf(raw_slots);
    let work = || {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            loop {
                let start = next.fetch_add(PROBE_CHUNK, Relaxed);
                if start >= limit {
                    break;
                }
                if start >= MIN_SYNC_HOT
                    && (stop.load(Relaxed) || std::time::Instant::now() >= until)
                {
                    stop.store(true, Relaxed);
                    break;
                }
                let end = (start + PROBE_CHUNK).min(limit);
                for (offset, job) in entries[start..end].iter().enumerate() {
                    let i = start + offset;
                    // Guard a chunk straddling `MIN_SYNC_HOT` if the constants ever stop dividing evenly.
                    if start < MIN_SYNC_HOT
                        && i == MIN_SYNC_HOT
                        && (stop.load(Relaxed) || std::time::Instant::now() >= until)
                    {
                        stop.store(true, Relaxed);
                        return;
                    }
                    let sample = probe_one(memory, round, job, &mut scratch);
                    // SAFETY: `i` lies in this worker's exclusively claimed `start..end` range (< `limit`).
                    unsafe {
                        slots.write(i, sample);
                    }
                }
            }
        });
    };
    let ran = dispatch(&work);
    let mut raw_slots = slots.0;
    if !ran {
        raw_slots.clear();
        SLOT_SCRATCH.with(|cell| *cell.borrow_mut() = raw_slots);
        return None;
    }
    let mut out = Vec::with_capacity(limit);
    for slot in &mut raw_slots {
        match slot.get_mut().take() {
            Some(sample) => out.push(sample),
            None => break,
        }
    }
    raw_slots.clear();
    SLOT_SCRATCH.with(|cell| *cell.borrow_mut() = raw_slots);
    Some(out)
}

/// A round's probes on the kept helpers and the calling thread at once, with the round's time
/// budget divided by the number of threads: the round costs the CPU time it did on one thread,
/// in a fraction of the submitting thread's time. `None` (nothing probed) when the helpers are
/// busy. The probed jobs are a prefix of `entries`, as on one thread: the probes past the first
/// one not probed in time are dropped, and the round resumes there next time.
#[cfg(target_os = "macos")]
pub(super) fn spread_round(
    memory: &PoolTable,
    round: usize,
    entries: &[ProbeJob],
    budget: std::time::Duration,
) -> Option<Vec<ProbeSample>> {
    spread_round_with(memory, round, entries, budget, threads(), run)
}

/// Lock-free synchronous `std::thread::scope` fallback for [`spread_round`] when the kept helper
/// pool is busy with another caller. Preserves exact contiguous prefix order and 0-frame lag.
#[cfg(target_os = "macos")]
pub(super) fn spread_round_scoped(
    memory: &PoolTable,
    round: usize,
    entries: &[ProbeJob],
    budget: std::time::Duration,
) -> Vec<ProbeSample> {
    let workers = SCOPED_PROBE_THREADS
        .min(entries.len().div_ceil(PROBE_CHUNK))
        .max(1);
    spread_round_with(memory, round, entries, budget, workers, |work| {
        std::thread::scope(|s| {
            for _ in 1..workers {
                s.spawn(|| work());
            }
            work();
        });
        true
    })
    .expect("scoped probe round always runs")
}

#[cfg(target_os = "macos")]
fn spread_glyphs_with(
    memory: &PoolTable,
    entries: &[ProbeJob],
    dispatch: impl FnOnce(&(dyn Fn() + Sync)) -> bool,
) -> Option<(Vec<ProbeSample>, [std::time::Duration; 2])> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let next = AtomicUsize::new(0);
    let slots: Vec<OnceLock<ProbeSample>> = (0..entries.len()).map(|_| OnceLock::new()).collect();
    let started = std::time::Instant::now();
    let work = || {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(job) = entries.get(i) else { break };
                let _ = slots[i].set(probe_glyph_one(memory, job, &mut scratch));
            }
        });
    };
    if !dispatch(&work) {
        return None;
    }
    let wall = started.elapsed();
    let samples: Vec<ProbeSample> = slots
        .into_iter()
        .map(|s| s.into_inner().expect("glyph probe written once"))
        .collect();
    let any_blank = entries.iter().any(|j| j.blank);
    let any_whole = entries.iter().any(|j| !j.blank);
    let elapsed = match (any_whole, any_blank) {
        (true, false) => [wall, std::time::Duration::ZERO],
        (false, true) => [std::time::Duration::ZERO, wall],
        _ => [wall / 2, wall / 2],
    };
    Some((samples, elapsed))
}

/// Whole-texture glyph probes spread over the kept helpers and the calling thread in order.
#[cfg(target_os = "macos")]
pub(super) fn spread_glyphs(
    memory: &PoolTable,
    entries: &[ProbeJob],
) -> Option<(Vec<ProbeSample>, [std::time::Duration; 2])> {
    spread_glyphs_with(memory, entries, run)
}

/// Synchronous `std::thread::scope` fallback for [`spread_glyphs`] when the kept helpers are busy.
#[cfg(target_os = "macos")]
pub(super) fn spread_glyphs_scoped(
    memory: &PoolTable,
    entries: &[ProbeJob],
) -> (Vec<ProbeSample>, [std::time::Duration; 2]) {
    let workers = SCOPED_PROBE_THREADS.min(entries.len()).max(1);
    spread_glyphs_with(memory, entries, |work| {
        std::thread::scope(|s| {
            for _ in 1..workers {
                s.spawn(|| work());
            }
            work();
        });
        true
    })
    .expect("scoped glyph probes always run")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_runs_once_on_every_thread_and_run_waits_for_all() {
        for _ in 0..50 {
            let calls = AtomicUsize::new(0);
            let ids = Mutex::new(std::collections::HashSet::new());
            let work = || {
                calls.fetch_add(1, Ordering::Relaxed);
                ids.lock().unwrap().insert(std::thread::current().id());
                std::thread::sleep(std::time::Duration::from_micros(200));
            };
            assert!(run(&work));
            assert_eq!(
                calls.load(Ordering::Relaxed),
                threads(),
                "every helper and the caller, once"
            );
            assert_eq!(
                ids.lock().unwrap().len(),
                threads(),
                "each on its own thread"
            );
        }
    }

    #[test]
    fn detached_work_runs_on_the_helpers_alone_and_its_drop_waits() {
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let (c, caller) = (calls.clone(), std::thread::current().id());
        let mut work: Box<dyn Fn() + Sync + Send> = Box::new(move || {
            assert_ne!(std::thread::current().id(), caller, "not on the caller");
            c.fetch_add(1, Ordering::Relaxed);
        });
        // Another test may hold the helpers for a moment.
        let (detached, helpers) = loop {
            match run_detached(work) {
                Ok(started) => break started,
                Err(back) => {
                    work = back;
                    std::thread::yield_now();
                }
            }
        };
        drop(detached);
        assert_eq!(calls.load(Ordering::Relaxed), helpers, "once on every helper, done by the drop");
        assert_eq!(helpers + 1, threads());
    }

    #[test]
    fn a_second_caller_meanwhile_is_told_to_do_its_own_work() {
        let nested = Mutex::new(Vec::new());
        let work = || {
            let inner = || {};
            nested.lock().unwrap().push(run(&inner));
        };
        assert!(run(&work));
        let nested = nested.into_inner().unwrap();
        assert_eq!(nested.len(), threads());
        assert!(
            nested.iter().all(|&ran| !ran),
            "the helpers are busy with the outer work"
        );
    }

    #[test]
    fn a_panicking_helper_fails_the_batch_and_the_pool_can_run_again() {
        let caller = std::thread::current().id();
        let work = || {
            if std::thread::current().id() != caller {
                panic!("a helper's work fails");
            }
        };
        assert!(std::panic::catch_unwind(|| run(&work)).is_err());
        let calls = AtomicUsize::new(0);
        let count = || {
            calls.fetch_add(1, Ordering::Relaxed);
        };
        assert!(run(&count), "the helpers live on");
        assert_eq!(calls.load(Ordering::Relaxed), threads());
    }

    /// Persistent helpers stay at `QOS_CLASS_USER_INTERACTIVE` (P-cores / full clock).
    #[cfg(target_os = "macos")]
    #[test]
    fn helper_threads_are_user_interactive_qos() {
        unsafe extern "C" {
            fn pthread_self() -> usize;
            fn pthread_get_qos_class_np(
                thread: usize,
                qos: *mut u32,
                relative_priority: *mut i32,
            ) -> i32;
        }
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        let caller = std::thread::current().id();
        let helper_qos = Mutex::new(Vec::new());
        let work = || {
            if std::thread::current().id() == caller {
                return;
            }
            let (mut qos, mut rel) = (0u32, 0i32);
            // SAFETY: `pthread_self()` names this helper; local out-pointers.
            unsafe {
                pthread_get_qos_class_np(pthread_self(), &mut qos, &mut rel);
            }
            helper_qos.lock().unwrap().push(qos);
        };
        assert!(run_always(&work));
        let helper_qos = helper_qos.into_inner().unwrap();
        assert_eq!(helper_qos.len(), HELPERS, "one sample per helper");
        assert!(
            helper_qos
                .iter()
                .all(|&q| q == QOS_CLASS_USER_INTERACTIVE),
            "helpers should be QOS_CLASS_USER_INTERACTIVE (0x21), got {helper_qos:?}"
        );
    }

    #[test]
    fn spin_fast_path_sleep_wake_and_caller_panic_unwind() {
        let p = pool().expect("helper pool starts");
        // Back-to-back tiny dispatches exercise the lock-free spin path.
        for _ in 0..200 {
            let calls = AtomicUsize::new(0);
            let work = || {
                calls.fetch_add(1, Ordering::Relaxed);
            };
            assert!(run(&work));
            assert_eq!(calls.load(Ordering::Relaxed), threads());
        }
        // Sleep well past HELPER_SPIN so helpers park on `wake` Condvar, then wake cleanly.
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(
            p.sleeping.load(Ordering::Acquire) > 0,
            "idle helpers should park on wake condvar after HELPER_SPIN"
        );
        let calls = AtomicUsize::new(0);
        let caller_slow = std::thread::current().id();
        let slow_work = || {
            // Exercise caller `done` condvar fallback by sleeping longer than CALLER_SPIN on helpers.
            if std::thread::current().id() != caller_slow {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            calls.fetch_add(1, Ordering::Relaxed);
        };
        assert!(run(&slow_work));
        assert_eq!(calls.load(Ordering::Relaxed), threads());

        // Caller panic must wait for slow helpers before unwinding, leaving pool clean.
        let caller = std::thread::current().id();
        let helper_done = AtomicUsize::new(0);
        let panic_caller = || {
            if std::thread::current().id() == caller {
                panic!("caller panics while helpers run");
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
            helper_done.fetch_add(1, Ordering::Release);
        };
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&panic_caller))).is_err());
        assert_eq!(
            helper_done.load(Ordering::Acquire),
            HELPERS,
            "Finish::drop must wait for every helper even when caller unwinds"
        );
        assert!(p.task.load(Ordering::Acquire).is_null());
        assert_eq!(p.remaining.load(Ordering::Acquire), 0);
    }

    /// Texture reads give the same results on the kept helpers as on the threads made per batch
    /// and on the submitting thread alone.
    #[cfg(target_os = "macos")]
    mod same_reads {
        use super::super::super::*;
        use super::super::{spread_glyphs_scoped, spread_round_scoped};
        use baremetal_formats::texture::{Desc, Swizzle};

        fn layout() -> Arc<Layout> {
            Arc::new(
                Layout::new(&Desc {
                    dimension: Dimension::Tex2d,
                    width: 8,
                    height: 8,
                    depth: 1,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::LINEAR,
                })
                .unwrap(),
            )
        }

        /// 200 textures of 256 bytes; every fifth one blank.
        fn memory() -> Vec<Vec<u8>> {
            (0..200u32)
                .map(|k| {
                    (0..256u32)
                        .map(|i| {
                            if k % 5 == 0 {
                                0
                            } else {
                                (i * 31 + k * 7) as u8
                            }
                        })
                        .collect()
                })
                .collect()
        }

        fn probe_jobs(memory: &[Vec<u8>], budget: std::time::Duration) -> ProbeJobs {
            let round = |blank: bool| {
                memory
                    .iter()
                    .enumerate()
                    .map(|(key, m)| ProbeJob {
                        key,
                        serial: 1,
                        last: None,
                        uploads: 0,
                        at: m.as_ptr() as usize,
                        size: m.len(),
                        layout: layout(),
                        partial: false,
                        blank,
                        priority: false,
                        write_hinted: false,
                    })
                    .collect::<Vec<_>>()
            };
            ProbeJobs {
                memory: Arc::new(PoolTable::default()),
                serial: 3,
                frame: 0,
                budget,
                glyphs: Vec::new(),
                rounds: [round(false), round(true)],
            }
        }

        fn samples(r: &ProbeResults, round: usize) -> Vec<(usize, ProbeSample)> {
            r.rounds[round].iter().map(|(j, s)| (j.key, *s)).collect()
        }

        #[test]
        fn spread_probe_rounds_give_what_one_thread_gives() {
            let memory = memory();
            let ample = std::time::Duration::from_secs(30);
            let one = read_probes_with(probe_jobs(&memory, ample), false);
            let spread = read_probes_with(probe_jobs(&memory, ample), true);
            for round in 0..2 {
                assert_eq!(samples(&one, round).len(), memory.len());
                assert_eq!(
                    samples(&spread, round),
                    samples(&one, round),
                    "round {round}"
                );
            }
            assert!(
                samples(&spread, 1)
                    .iter()
                    .any(|&(_, s)| s == ProbeSample::Blank(false))
            );
            assert!(
                samples(&spread, 1)
                    .iter()
                    .any(|&(_, s)| s == ProbeSample::Blank(true))
            );
        }

        /// Out of time, a spread round still probes `MIN_SYNC_HOT` textures, and what it probed is
        /// a prefix of the round, so the cursor resumes after it as on one thread.
        #[test]
        fn a_spread_round_out_of_time_keeps_a_prefix() {
            let memory = memory();
            let spread = read_probes_with(probe_jobs(&memory, std::time::Duration::ZERO), true);
            for round in 0..2 {
                let keys: Vec<usize> = spread.rounds[round].iter().map(|(j, _)| j.key).collect();
                assert!(
                    keys.len() >= MIN_SYNC_HOT,
                    "round {round}: {} probed",
                    keys.len()
                );
                assert_eq!(keys, (0..keys.len()).collect::<Vec<_>>(), "round {round}");
            }
        }

        #[test]
        fn batches_read_on_the_helpers_match_batches_read_on_their_own_threads() {
            let memory = memory();
            let jobs: Vec<Job> = memory
                .iter()
                .enumerate()
                .map(|(key, m)| Job {
                    #[cfg(target_os = "macos")]
                    snapshot: None,
                    #[cfg(target_os = "macos")]
                    rows: false,
                    key,
                    serial: 1,
                    pools: Arc::new(PoolTable::default()),
                    memory: m.as_ptr() as usize,
                    size: m.len(),
                    format: 28,
                    dimension: Dimension::Tex2d,
                    layout: layout(),
                    last: None,
                    parts: None,
                    uploaded_mips: 0,
                    partial: false,
                    skip: 0,
                })
                .collect();
            let summary = |p: Prepared| -> Vec<_> {
                p.ready
                    .into_iter()
                    .map(|r| (r.key, r.hash, r.probe, r.blank, r.unreadable))
                    .collect()
            };
            let own = summary(prepare_with(&jobs, false));
            let kept = summary(prepare_with(&jobs, true));
            assert_eq!(own.len(), jobs.len());
            assert_eq!(kept, own);
        }

        #[test]
        fn spread_glyphs_matches_serial_glyph_probes() {
            let memory = memory();
            let make = || {
                let mut jobs = probe_jobs(&memory, std::time::Duration::from_secs(5));
                jobs.glyphs = jobs.rounds[0].drain(..12).enumerate().map(|(i, mut j)| {
                    j.blank = i % 2 == 1;
                    j
                }).collect();
                jobs.rounds = [Vec::new(), Vec::new()];
                jobs
            };
            let serial = read_probes_with(make(), false);
            let parallel = read_probes_with(make(), true);
            let summary = |r: ProbeResults| -> Vec<_> {
                r.glyphs.into_iter().map(|(j, s)| (j.key, s)).collect()
            };
            assert_eq!(summary(parallel), summary(serial));
        }

        #[test]
        fn parallel_read_probes_matches_serial_bit_for_bit_across_64_plus_jobs() {
            let memory = memory();
            assert!(memory.len() >= 64);
            let ample = std::time::Duration::from_secs(30);
            let make = || {
                let mut jobs = probe_jobs(&memory, ample);
                jobs.glyphs = jobs.rounds[0][..16]
                    .iter()
                    .enumerate()
                    .map(|(i, j)| ProbeJob {
                        key: j.key,
                        serial: j.serial,
                        last: j.last,
                        uploads: j.uploads,
                        at: j.at,
                        size: j.size,
                        layout: Arc::clone(&j.layout),
                        partial: j.partial,
                        blank: i % 3 == 0,
                        priority: false,
                        write_hinted: false,
                    })
                    .collect();
                jobs
            };

            let serial = read_probes_with(make(), false);
            let parallel = read_probes_with(make(), true);

            let glyph_pairs = |r: &ProbeResults| -> Vec<(usize, ProbeSample)> {
                r.glyphs.iter().map(|(j, s)| (j.key, *s)).collect()
            };
            assert_eq!(glyph_pairs(&serial).len(), 16);
            assert_eq!(glyph_pairs(&parallel), glyph_pairs(&serial));
            for round in 0..2 {
                assert_eq!(samples(&serial, round).len(), memory.len());
                assert_eq!(
                    samples(&parallel, round),
                    samples(&serial, round),
                    "helper-pool parallel round {round} must match serial bit-for-bit in order"
                );
            }

            // Exercise the scoped fallback directly (used when the persistent helper pool is busy).
            let scoped_jobs = make();
            let (scoped_glyphs, _) = spread_glyphs_scoped(&scoped_jobs.memory, &scoped_jobs.glyphs);
            let scoped_glyph_pairs: Vec<(usize, ProbeSample)> = scoped_jobs
                .glyphs
                .iter()
                .zip(scoped_glyphs)
                .map(|(j, s)| (j.key, s))
                .collect();
            assert_eq!(scoped_glyph_pairs, glyph_pairs(&serial));
            for round in 0..2 {
                let scoped = spread_round_scoped(
                    &scoped_jobs.memory,
                    round,
                    &scoped_jobs.rounds[round],
                    ample,
                );
                let scoped_pairs: Vec<(usize, ProbeSample)> = scoped_jobs.rounds[round]
                    .iter()
                    .zip(scoped)
                    .map(|(j, s)| (j.key, s))
                    .collect();
                assert_eq!(
                    scoped_pairs,
                    samples(&serial, round),
                    "scoped parallel round {round} must match serial bit-for-bit in order"
                );
            }
        }
    }
}
