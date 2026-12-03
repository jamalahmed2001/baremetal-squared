//! `VICTORY_TRACE_PERF=<every>`: a line every that many frames saying where the frame's time
//! went: recording (each draw, dispatch and indirect execution as the host prepares it),
//! presenting, and shader translation, with the GPU's own time and the cache's hits. Off unless
//! set.
//!
//! The counters are process-wide: the title records on its own threads, presents on the queue's,
//! and translates ahead on the prefetch threads, so one line covers them all. The first line
//! after start has no interval to divide by and is skipped.
//!
//! Diagnostics only: every timer is a pair of clock reads on a path the title already walks
//! thousands of times a frame, so it is off unless asked for.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static RECORD_NS: AtomicU64 = AtomicU64::new(0);
static RECORD_N: AtomicU64 = AtomicU64::new(0);
static PRESENT_NS: AtomicU64 = AtomicU64::new(0);
static PRESENT_N: AtomicU64 = AtomicU64::new(0);
static TRANSLATE_NS: AtomicU64 = AtomicU64::new(0);
static TRANSLATE_N: AtomicU64 = AtomicU64::new(0);
static LAST: Mutex<Option<Instant>> = Mutex::new(None);

/// `VICTORY_TRACE_PERF=<every>`: every that many frames; `None` (off) when unset or 0.
pub fn every() -> Option<u64> {
    static EVERY: OnceLock<Option<u64>> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_TRACE_PERF")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&n| n > 0)
    })
}

/// Times the rest of this scope as one recorded command (a draw, a dispatch, an indirect
/// execution): the host's preparation and encoding for it.
pub fn record() -> Option<Timer> {
    Timer::started(&RECORD_NS, &RECORD_N)
}

/// Times the rest of this scope as one shader translation (a cache miss that translated).
pub fn translate() -> Option<Timer> {
    Timer::started(&TRANSLATE_NS, &TRANSLATE_N)
}

/// Nanoseconds spent waiting for the host's own lock (`glue::with_title`). `record()` is taken
/// before the lock, so without this the record time cannot be told apart from waiting for it.
static LOCK_NS: AtomicU64 = AtomicU64::new(0);
static LOCK_N: AtomicU64 = AtomicU64::new(0);

/// Times one acquisition of the host lock; dropped when it is held.
pub fn lock_wait() -> Option<LockTimer> {
    every().map(|_| LockTimer(Instant::now()))
}

pub struct LockTimer(Instant);

impl Drop for LockTimer {
    fn drop(&mut self) {
        LOCK_NS.fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        LOCK_N.fetch_add(1, Ordering::Relaxed);
    }
}

/// Counts a present that started at `at`.
pub fn presented(at: Instant) {
    if every().is_none() {
        return;
    }
    PRESENT_NS.fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
    PRESENT_N.fetch_add(1, Ordering::Relaxed);
}

/// A scope's duration into one pair of counters when it ends.
pub struct Timer(&'static AtomicU64, &'static AtomicU64, Instant);

impl Timer {
    fn started(ns: &'static AtomicU64, n: &'static AtomicU64) -> Option<Self> {
        every().map(|_| Timer(ns, n, Instant::now()))
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        self.0.fetch_add(self.2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.1.fetch_add(1, Ordering::Relaxed);
    }
}

/// One line for the frames since the last one. `recorded` and `encoded` are the draw counters the
/// frame log already carries; the difference is what the host dropped.
pub fn log(frame: u64, recorded: u64, encoded: u64) {
    let dropped = recorded.saturating_sub(encoded);
    let Some(every) = every() else { return };
    if frame % every != 0 {
        return;
    }
    let now = Instant::now();
    let interval = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let interval = last.map(|at| now.duration_since(at));
        *last = Some(now);
        interval
    };
    let Some(interval) = interval else { return };
    let secs = interval.as_secs_f64().max(1e-9);
    let per_frame = secs * 1000.0 / every as f64;
    let record = RECORD_NS.swap(0, Ordering::Relaxed);
    let record_n = RECORD_N.swap(0, Ordering::Relaxed);
    let present = PRESENT_NS.swap(0, Ordering::Relaxed);
    let present_n = PRESENT_N.swap(0, Ordering::Relaxed);
    let translate = TRANSLATE_NS.swap(0, Ordering::Relaxed);
    let translate_n = TRANSLATE_N.swap(0, Ordering::Relaxed);
    let lock = LOCK_NS.swap(0, Ordering::Relaxed);
    let lock_n = LOCK_N.swap(0, Ordering::Relaxed);
    let (hits, misses) = crate::shader_cache::counts();
    #[cfg(target_os = "macos")]
    let gpu_ms = {
        // A monotonic total: the interval's GPU time is this sample's minus the last, so the window
        // title's own read no longer steals it (a destructive read had the two disagree).
        static LAST_GPU_US: AtomicU64 = AtomicU64::new(0);
        let total = victory_metal::gfx::gpu_us_total();
        total.saturating_sub(LAST_GPU_US.swap(total, Ordering::Relaxed)) as f64 / 1000.0
    };
    #[cfg(not(target_os = "macos"))]
    let gpu_ms = 0.0;
    tracing::info!(
        frames = every,
        ms_frame = per_frame,
        // The title's own frame clock, which free-runs: it starts its next frame at once on the
        // origin's time-out, so this ticks at the interval rate however slow the work is. It is
        // NOT the frame rate; use `present_fps` for that.
        clock_fps = every as f64 / secs,
        // Frames actually presented in the interval, the honest frame rate.
        present_fps = present_n as f64 / secs,
        record_ms = record as f64 / 1e6,
        record_n,
        record_us_each = record as f64 / 1e3 / record_n.max(1) as f64,
        lock_ms = lock as f64 / 1e6,
        lock_n,
        lock_us_each = lock as f64 / 1e3 / lock_n.max(1) as f64,
        present_ms = present as f64 / 1e6,
        present_n,
        translate_ms = translate as f64 / 1e6,
        translate_n,
        gpu_ms,
        cache_hits = hits,
        cache_misses = misses,
        recorded,
        encoded,
        dropped,
        "perf"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_is_off_when_unset() {
        // The process may already have read the variable; only the unset case is asserted here
        // when the OnceLock has not been primed by another test.
        if std::env::var_os("VICTORY_TRACE_PERF").is_none() {
            assert_eq!(every(), None);
            assert!(record().is_none());
            assert!(translate().is_none());
        }
    }
}
