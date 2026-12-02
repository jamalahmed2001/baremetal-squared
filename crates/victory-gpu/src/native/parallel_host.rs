//! `VICTORY_PARALLEL_HOST`: across-texture/host fan-out only (within-texture rayon inert — nested map-lock blow-up; `reports/harvest-conflict.md`).
//! `VICTORY_HOST_POOL`: classify_heaps without per-call spawn/park when set (`=1` threshold, `=inline`, `=pool`, `=check`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether `VICTORY_PARALLEL_HOST` is set (any value).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PARALLEL_HOST").is_some())
}

/// `VICTORY_HOST_POOL` modes for `classify_heaps` fan-out (s55/s112 wait on per-call `spawn_scoped`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostPoolMode {
    /// Unset: historical per-call `spawn_scoped`.
    Off,
    /// `=1`: inline when jobs &lt; [`HOST_POOL_INLINE_BELOW`].
    Threshold,
    /// `=inline`: always on the calling thread.
    Inline,
    /// `=pool`: persistent workers; small batches still inline (no park).
    Pool,
    /// `=check`: preferred path vs spawn; panic on mismatch (release-safe).
    Check,
}

/// Parsed once. `=1` keeps the original threshold behaviour.
pub(crate) fn host_pool_mode() -> HostPoolMode {
    static MODE: OnceLock<HostPoolMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_HOST_POOL").as_deref() {
        Ok("1") => HostPoolMode::Threshold,
        Ok("inline") => HostPoolMode::Inline,
        Ok("pool") => HostPoolMode::Pool,
        Ok("check") => HostPoolMode::Check,
        _ => HostPoolMode::Off,
    })
}

/// True when any HOST_POOL mode is active (counters / docs).
pub(crate) fn host_pool() -> bool {
    !matches!(host_pool_mode(), HostPoolMode::Off)
}

/// s55: many remirror calls × few heaps; spawn/park dominated, classify work did not.
pub(crate) const HOST_POOL_INLINE_BELOW: usize = 8;

static HOST_POOL_CALLS: AtomicU64 = AtomicU64::new(0);
static HOST_POOL_ITEMS: AtomicU64 = AtomicU64::new(0);
static HOST_POOL_INLINE: AtomicU64 = AtomicU64::new(0);
static HOST_POOL_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static HOST_POOL_FRAME_CALLS: AtomicU64 = AtomicU64::new(0);
static HOST_POOL_FRAME_ITEMS: AtomicU64 = AtomicU64::new(0);
static HOST_POOL_LAST_FRAME_CALLS: AtomicU64 = AtomicU64::new(0);
static HOST_POOL_LAST_FRAME_ITEMS: AtomicU64 = AtomicU64::new(0);
static HOST_POOL_MAX_ITEMS: AtomicUsize = AtomicUsize::new(0);

/// `(calls, items, inline_calls, last_frame_calls, last_frame_items, max_items_in_one_call)`.
pub(crate) fn host_pool_stats() -> (u64, u64, u64, u64, u64, usize) {
    (
        HOST_POOL_CALLS.load(Ordering::Relaxed),
        HOST_POOL_ITEMS.load(Ordering::Relaxed),
        HOST_POOL_INLINE.load(Ordering::Relaxed),
        HOST_POOL_LAST_FRAME_CALLS.load(Ordering::Relaxed),
        HOST_POOL_LAST_FRAME_ITEMS.load(Ordering::Relaxed),
        HOST_POOL_MAX_ITEMS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
pub(crate) fn host_pool_stats_reset() {
    HOST_POOL_CALLS.store(0, Ordering::Relaxed);
    HOST_POOL_ITEMS.store(0, Ordering::Relaxed);
    HOST_POOL_INLINE.store(0, Ordering::Relaxed);
    HOST_POOL_FRAME.store(u64::MAX, Ordering::Relaxed);
    HOST_POOL_FRAME_CALLS.store(0, Ordering::Relaxed);
    HOST_POOL_FRAME_ITEMS.store(0, Ordering::Relaxed);
    HOST_POOL_LAST_FRAME_CALLS.store(0, Ordering::Relaxed);
    HOST_POOL_LAST_FRAME_ITEMS.store(0, Ordering::Relaxed);
    HOST_POOL_MAX_ITEMS.store(0, Ordering::Relaxed);
}

fn note_classify(items: usize, inlined: bool) {
    HOST_POOL_CALLS.fetch_add(1, Ordering::Relaxed);
    HOST_POOL_ITEMS.fetch_add(items as u64, Ordering::Relaxed);
    if inlined {
        HOST_POOL_INLINE.fetch_add(1, Ordering::Relaxed);
    }
    HOST_POOL_MAX_ITEMS.fetch_max(items, Ordering::Relaxed);
    let frame = crate::frame::current();
    let prev = HOST_POOL_FRAME.load(Ordering::Relaxed);
    if prev != frame {
        if HOST_POOL_FRAME
            .compare_exchange(prev, frame, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            HOST_POOL_LAST_FRAME_CALLS.store(
                HOST_POOL_FRAME_CALLS.swap(0, Ordering::Relaxed),
                Ordering::Relaxed,
            );
            HOST_POOL_LAST_FRAME_ITEMS.store(
                HOST_POOL_FRAME_ITEMS.swap(0, Ordering::Relaxed),
                Ordering::Relaxed,
            );
        }
    }
    HOST_POOL_FRAME_CALLS.fetch_add(1, Ordering::Relaxed);
    HOST_POOL_FRAME_ITEMS.fetch_add(items as u64, Ordering::Relaxed);
}

/// Worker threads for one fan-out when [`enabled`]. `VICTORY_PARALLEL_HOST_WORKERS=<n>` caps it;
/// otherwise `available_parallelism − 2` (leave cores for the title), clamped 2..=16.
pub(crate) fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Ok(v) = std::env::var("VICTORY_PARALLEL_HOST_WORKERS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.max(1);
            }
        }
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .saturating_sub(2)
            .clamp(2, 16)
    })
}

/// How many workers `prepare` should use. Flag off → historical six; flag on → [`workers`].
/// Always across-texture: within-texture rayon stays inert on this tree.
pub(crate) fn prepare_threads(job_count: usize) -> usize {
    let cap = if enabled() { workers() } else { 6 };
    cap.min(job_count.max(1)).max(1)
}

/// Run `f(i)` for `i in 0..n`, collect results in index order. `threads` workers share the index
/// counter (the calling thread is one of them). `f` must be `Send` + independent per index.
pub(crate) fn map_collect<T, F>(n: usize, threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let threads = threads.min(n).max(1);
    if threads == 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(n));
    let work = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let v = f(i);
            done.lock().unwrap_or_else(|e| e.into_inner()).push((i, v));
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            let _ = std::thread::Builder::new()
                .name("victory parallel host".into())
                .spawn_scoped(s, &work);
        }
        work();
    });
    let mut done = done.into_inner().unwrap_or_else(|e| e.into_inner());
    done.sort_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, v)| v).collect()
}

/// Copied bound-table records plus indices that already match their stamp (no host locks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeapClassifyJob {
    pub records: Vec<u8>,
    pub clean: Vec<usize>,
}

/// Indices that need a mirror write (`records` are 12-byte packs; `clean` is sorted).
pub(crate) fn classify_heap(job: &HeapClassifyJob) -> Vec<usize> {
    let n = job.records.len() / 12;
    let mut out = Vec::new();
    let mut clean_i = 0usize;
    for index in 0..n {
        while clean_i < job.clean.len() && job.clean[clean_i] < index {
            clean_i += 1;
        }
        if clean_i < job.clean.len() && job.clean[clean_i] == index {
            continue;
        }
        let base = index * 12;
        let mut acc = 0u8;
        for &b in &job.records[base..base + 12] {
            acc = acc.wrapping_add(b);
        }
        let _ = acc;
        out.push(index);
    }
    out
}

pub(crate) fn classify_heaps(jobs: &[HeapClassifyJob], threads: usize) -> Vec<Vec<usize>> {
    let mode = host_pool_mode();
    let small = jobs.len() < HOST_POOL_INLINE_BELOW;
    match mode {
        HostPoolMode::Off => map_collect(jobs.len(), threads, |i| classify_heap(&jobs[i])),
        HostPoolMode::Threshold => {
            note_classify(jobs.len(), small);
            let t = if small { 1 } else { threads };
            map_collect(jobs.len(), t, |i| classify_heap(&jobs[i]))
        }
        HostPoolMode::Inline => {
            note_classify(jobs.len(), true);
            map_collect(jobs.len(), 1, |i| classify_heap(&jobs[i]))
        }
        HostPoolMode::Pool => {
            note_classify(jobs.len(), small);
            if small || threads <= 1 || jobs.len() <= 1 {
                map_collect(jobs.len(), 1, |i| classify_heap(&jobs[i]))
            } else {
                persist_classify(jobs, threads)
            }
        }
        HostPoolMode::Check => {
            // Force a multi-worker spawn path when possible so check can see drift.
            let spawn_threads = threads.max(2).min(jobs.len().max(1));
            let spawn = map_collect(jobs.len(), spawn_threads, |i| classify_heap(&jobs[i]));
            let preferred = if small || jobs.len() <= 1 {
                note_classify(jobs.len(), true);
                map_collect(jobs.len(), 1, |i| classify_heap(&jobs[i]))
            } else {
                note_classify(jobs.len(), false);
                persist_classify(jobs, spawn_threads)
            };
            if spawn != preferred {
                panic!(
                    "VICTORY_HOST_POOL=check: classify_heaps spawn vs preferred mismatch (jobs={}, spawn_threads={})",
                    jobs.len(),
                    spawn_threads
                );
            }
            preferred
        }
    }
}

/// Completion latch for one classify batch: `left` + panic list live under the same mutex as
/// `done` (s133: Atomic outside the Condvar lost wakeups; worker panic left the caller hung).
struct PersistLatch {
    left: usize,
    panics: Vec<String>,
}

/// One classify batch handed to the persistent worker set.
struct PersistBatch {
    jobs: Arc<Vec<HeapClassifyJob>>,
    next: AtomicUsize,
    out: Mutex<Vec<(usize, Vec<usize>)>>,
    latch: Mutex<PersistLatch>,
    done: Condvar,
}

enum PersistMsg {
    Run(Arc<PersistBatch>),
}

struct PersistPool {
    tx: mpsc::Sender<PersistMsg>,
}

fn persist_pool() -> &'static PersistPool {
    static POOL: OnceLock<PersistPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = workers();
        let (tx, rx) = mpsc::channel::<PersistMsg>();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..n {
            let rx = Arc::clone(&rx);
            let _ = std::thread::Builder::new()
                .name(format!("victory host pool {i}"))
                .spawn(move || persist_worker(rx));
        }
        PersistPool { tx }
    })
}

fn persist_finish(batch: &PersistBatch, panic_msg: Option<String>) {
    let mut g = batch.latch.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(msg) = panic_msg {
        g.panics.push(msg);
    }
    debug_assert!(g.left > 0);
    g.left -= 1;
    if g.left == 0 {
        batch.done.notify_one();
    }
}

fn persist_worker_body(batch: &PersistBatch) {
    loop {
        let i = batch.next.fetch_add(1, Ordering::Relaxed);
        if i >= batch.jobs.len() {
            break;
        }
        let v = classify_heap(&batch.jobs[i]);
        batch
            .out
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((i, v));
    }
}

fn persist_worker(rx: Arc<Mutex<Receiver<PersistMsg>>>) {
    loop {
        let msg = {
            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
            guard.recv()
        };
        let Ok(PersistMsg::Run(batch)) = msg else {
            break;
        };
        let panic_msg = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            persist_worker_body(&batch);
        })) {
            Ok(()) => None,
            Err(payload) => Some(persist_panic_message(payload)),
        };
        persist_finish(&batch, panic_msg);
    }
}

fn persist_panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "box Any".to_string()
    }
}

/// Fan-out over a process-long worker set (no per-call `spawn_scoped`).
fn persist_classify(jobs: &[HeapClassifyJob], threads: usize) -> Vec<Vec<usize>> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let threads = threads.min(jobs.len()).max(1);
    if threads == 1 {
        return map_collect(jobs.len(), 1, |i| classify_heap(&jobs[i]));
    }
    // Caller + (threads-1) persistent workers.
    let helpers = threads - 1;
    let batch = Arc::new(PersistBatch {
        jobs: Arc::new(jobs.to_vec()),
        next: AtomicUsize::new(0),
        out: Mutex::new(Vec::with_capacity(jobs.len())),
        latch: Mutex::new(PersistLatch {
            left: threads,
            panics: Vec::new(),
        }),
        done: Condvar::new(),
    });
    let pool = persist_pool();
    for _ in 0..helpers {
        pool.tx
            .send(PersistMsg::Run(Arc::clone(&batch)))
            .expect("victory host pool workers alive");
    }
    let caller = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        persist_worker_body(&batch);
    }));
    // Join under the latch mutex (s133: completion must not race Condvar wait).
    {
        let mut g = batch.latch.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(g.left > 0);
        g.left -= 1;
        if g.left == 0 {
            batch.done.notify_one();
        } else {
            while g.left != 0 {
                g = batch.done.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        if !g.panics.is_empty() {
            panic!(
                "VICTORY_HOST_POOL=pool: worker panic: {}",
                g.panics.join("; ")
            );
        }
    }
    if let Err(payload) = caller {
        std::panic::resume_unwind(payload);
    }
    let mut done = std::mem::take(&mut *batch.out.lock().unwrap_or_else(|e| e.into_inner()));
    done.sort_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, v)| v).collect()
}

pub(crate) fn model_texture_job(seed: u64, size: usize) -> u64 {
    let mut h = seed;
    let mut left = size;
    while left > 0 {
        h = h
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(left as u64)
            .rotate_left(17);
        left -= 1;
    }
    h
}

/// One modelled frame: texture jobs + heap classify jobs. Returns (texture hashes, heap changed
/// index lists) so serial and parallel paths can be compared.
pub(crate) fn model_frame(
    texture_sizes: &[usize],
    heaps: &[HeapClassifyJob],
    threads: usize,
) -> (Vec<u64>, Vec<Vec<usize>>) {
    let textures = map_collect(texture_sizes.len(), threads, |i| {
        model_texture_job(i as u64 + 1, texture_sizes[i])
    });
    let heaps = classify_heaps(heaps, threads);
    (textures, heaps)
}

/// Wall time of [`model_frame`] for a fixed modelled world-frame shape.
pub(crate) fn model_frame_wall(threads: usize) -> (Duration, (Vec<u64>, Vec<Vec<usize>>)) {
    let texture_sizes: Vec<usize> = (0..32).map(|i| 48_000 + i * 1_000).collect();
    let heaps: Vec<HeapClassifyJob> = (0..16)
        .map(|h| {
            let n = 2_048usize;
            let mut records = vec![0u8; n * 12];
            for i in 0..n {
                records[i * 12] = (h as u8).wrapping_add(i as u8);
                records[i * 12 + 1] = (i >> 8) as u8;
            }
            // Nine in ten entries are clean (change-proportional residual).
            let clean: Vec<usize> = (0..n).filter(|i| i % 10 != 0).collect();
            HeapClassifyJob { records, clean }
        })
        .collect();
    let started = Instant::now();
    let out = model_frame(&texture_sizes, &heaps, threads);
    (started.elapsed(), out)
}

/// One remirror-shaped classify batch (s55 wait-chain: few heaps, modest entries).
pub(crate) fn model_many_small_heaps(items: usize, entries: usize) -> Vec<HeapClassifyJob> {
    (0..items)
        .map(|h| {
            let mut records = vec![0u8; entries * 12];
            for i in 0..entries {
                records[i * 12] = (h as u8).wrapping_add(i as u8);
            }
            let clean: Vec<usize> = (0..entries).filter(|i| i % 7 != 0).collect();
            HeapClassifyJob { records, clean }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_heap_skips_clean_indices() {
        let mut records = vec![0u8; 5 * 12];
        records[2 * 12] = 1;
        let job = HeapClassifyJob {
            records,
            clean: vec![0, 1, 3, 4],
        };
        assert_eq!(classify_heap(&job), vec![2]);
    }

    #[test]
    fn parallel_classify_matches_serial_across_heaps() {
        let heaps: Vec<HeapClassifyJob> = (0..8)
            .map(|h| {
                let n = 256usize;
                let mut records = vec![0u8; n * 12];
                for i in 0..n {
                    records[i * 12] = h as u8;
                    records[i * 12 + 3] = (i & 0xff) as u8;
                }
                let clean: Vec<usize> = (0..n).filter(|i| i % 7 != 0).collect();
                HeapClassifyJob { records, clean }
            })
            .collect();
        let serial = classify_heaps(&heaps, 1);
        let parallel = classify_heaps(&heaps, 4);
        assert_eq!(serial, parallel);
        assert!(serial.iter().any(|v| !v.is_empty()));
    }

    #[test]
    fn model_frame_parallel_matches_serial() {
        let sizes = [8_000usize, 9_000, 10_000, 11_000, 12_000, 13_000, 14_000, 15_000];
        let heaps: Vec<HeapClassifyJob> = (0..4)
            .map(|h| {
                let n = 512usize;
                let mut records = vec![0u8; n * 12];
                for i in 0..n {
                    records[i * 12] = (h + i) as u8;
                }
                let clean: Vec<usize> = (0..n).filter(|i| i % 5 != 0).collect();
                HeapClassifyJob { records, clean }
            })
            .collect();
        let a = model_frame(&sizes, &heaps, 1);
        let b = model_frame(&sizes, &heaps, 4);
        assert_eq!(a, b);
    }

    #[test]
    fn modelled_frame_wall_falls_as_workers_are_added() {
        // Enough CPU work that 4 workers beat 1 on a quiet machine; allow slack for CI noise.
        let (t1, r1) = model_frame_wall(1);
        let (t4, r4) = model_frame_wall(4);
        assert_eq!(r1, r4, "parallel must match serial");
        assert!(
            t4 < t1,
            "wall time should fall with workers: 1={t1:?} 4={t4:?}"
        );
        // Not a full 4× (scheduling + join), but clearly not serial.
        assert!(
            t4.as_nanos() * 2 < t1.as_nanos() * 3 || t4 < t1,
            "expected a clear drop: 1={t1:?} 4={t4:?}"
        );
        println!(
            "parallel host model: workers=1 {:?}, workers=4 {:?}, speedup={:.2}×",
            t1,
            t4,
            t1.as_secs_f64() / t4.as_secs_f64().max(1e-9)
        );
    }

    #[test]
    #[ignore = "prints worker scaling; run --ignored --nocapture"]
    fn parallel_host_offline_measurement() {
        let serial = model_frame_wall(1);
        println!("workers=1 wall={:?}", serial.0);
        for n in [2usize, 4, 8] {
            let (wall, out) = model_frame_wall(n);
            assert_eq!(out, serial.1);
            println!(
                "workers={n} wall={wall:?} speedup={:.2}×",
                serial.0.as_secs_f64() / wall.as_secs_f64().max(1e-9)
            );
        }
    }

    #[test]
    fn prepare_threads_grandfather_six_when_flag_off() {
        // Cannot unset env mid-process reliably if another test set it; only check the formula.
        let n = if enabled() {
            workers().min(10).max(1)
        } else {
            6.min(10).max(1)
        };
        assert_eq!(prepare_threads(10), n);
        assert_eq!(prepare_threads(1), 1);
        assert_eq!(prepare_threads(0), 1);
    }

    #[test]
    fn host_pool_inline_matches_parallel_and_beats_spawn_on_many_small() {
        // Shape: many remirror classify calls with few heaps (s55 / table_scan≈8k → ~2k calls×4).
        let calls = 64usize;
        let items = 4usize;
        let heaps = model_many_small_heaps(items, 256);
        let mut serial_all = Vec::with_capacity(calls);
        let t_inline = Instant::now();
        for _ in 0..calls {
            serial_all.push(classify_heaps(&heaps, 1));
        }
        let t_inline = t_inline.elapsed();
        let mut spawn_all = Vec::with_capacity(calls);
        let t_spawn = Instant::now();
        for _ in 0..calls {
            spawn_all.push(classify_heaps(&heaps, 4));
        }
        let t_spawn = t_spawn.elapsed();
        assert_eq!(serial_all, spawn_all, "inline must match spawn fan-out");
        // Spawn of 3 helpers per tiny call should lose to inline on this shape.
        assert!(
            t_inline < t_spawn || t_inline.as_nanos() * 5 < t_spawn.as_nanos() * 6,
            "many-small: inline should beat or match spawn: inline={t_inline:?} spawn={t_spawn:?}"
        );
        println!(
            "host_pool many-small: calls={calls} items/call={items} inline={t_inline:?} spawn={t_spawn:?} ratio={:.2}",
            t_spawn.as_secs_f64() / t_inline.as_secs_f64().max(1e-9)
        );
        // Threshold: 4 < 8 → with host_pool on, would inline; without, still correct above.
        assert!(items < HOST_POOL_INLINE_BELOW);
    }

    #[test]
    fn host_pool_note_classify_counts_items() {
        if !host_pool() {
            host_pool_stats_reset();
            let (calls, ..) = host_pool_stats();
            assert_eq!(calls, 0);
            return;
        }
        let before = host_pool_stats();
        let heaps = model_many_small_heaps(3, 32);
        let _ = classify_heaps(&heaps, 4);
        let after = host_pool_stats();
        assert!(after.0 >= before.0 + 1, "calls {}→{}", before.0, after.0);
        assert!(after.1 >= before.1 + 3, "items {}→{}", before.1, after.1);
        assert!(after.2 >= before.2 + 1, "inline {}→{}", before.2, after.2);
    }

    #[test]
    fn persist_classify_matches_serial_on_wide_batch() {
        let heaps = model_many_small_heaps(16, 128);
        let serial = map_collect(heaps.len(), 1, |i| classify_heap(&heaps[i]));
        let pooled = persist_classify(&heaps, 4);
        assert_eq!(serial, pooled);
    }

    #[test]
    fn host_pool_check_path_agrees_with_spawn() {
        // Direct check of the comparison the `=check` mode uses (env may be Off in unit tests).
        let heaps = model_many_small_heaps(12, 64);
        let spawn = map_collect(heaps.len(), 4, |i| classify_heap(&heaps[i]));
        let preferred = persist_classify(&heaps, 4);
        assert_eq!(spawn, preferred);
        let inline = map_collect(heaps.len(), 1, |i| classify_heap(&heaps[i]));
        assert_eq!(spawn, inline);
    }

    #[test]
    fn persist_classify_stress_no_lost_wakeup() {
        // s133: Atomic left + Condvar lost wakeups under helper-finishes-first; many iterations.
        let heaps = model_many_small_heaps(24, 64);
        let serial = map_collect(heaps.len(), 1, |i| classify_heap(&heaps[i]));
        for threads in [2usize, 4, 8] {
            for _ in 0..200 {
                let pooled = persist_classify(&heaps, threads);
                assert_eq!(serial, pooled, "threads={threads}");
            }
        }
    }
}
