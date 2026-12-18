//! Frame-boundary in-flight command-buffer pacing.
//!
//! When the CPU encodes frames faster than the GPU finishes them (especially in headless runs
//! without a drawable semaphore or right after shader-compile bursts), queuing multiple frames of
//! command buffers simultaneously pushes Apple AGX past its ~48–64 in-flight command-buffer
//! scheduling cliff and disables GPU value-wait lowering (`MAX_GLOBAL_GPU_WAIT_FLIGHTS`).
//!
//! Pacing ONLY at the frame boundary (`present_now`, outside `TITLE.lock()`, after every command
//! list of the frame has already been submitted) avoids any mid-frame cross-queue wait deadlock
//! while keeping global in-flight command buffers comfortably below AGX's scheduling cliff.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::frame_time::{Metric, Timer};

/// Target in-flight CB ceiling at a frame boundary before starting the next frame's submissions.
/// With ~30 CBs a frame, 8 let the GPU run dry while the next frame was prepared (7.5 ms a frame
/// idle for the CPU with ray tracing); 16 keeps it fed, and the pre-commit ceiling below still
/// holds the count under AGX's ~48–56 CB scheduling cliff. Above ~20 the presents come in
/// bursts (long and short frames by turns).
pub const FRAME_BOUNDARY_TARGET_FLIGHTS: u64 = 16;

/// Pre-commit hysteresis ceiling checked right before committing a Metal command buffer.
/// Because every already-committed CB only waits on earlier committed events and completion
/// handlers never acquire `TITLE.lock()`, waiting here is deadlock-free and prevents a single
/// 60–96 CB frame from crossing AGX's ~48-CB cliff mid-frame while keeping normal frames
/// (`in_flight < 42`) on the single-atomic-load zero-sleep fast path.
pub const PRE_COMMIT_HIGH_WATER: u64 = 42;
pub const PRE_COMMIT_TARGET: u64 = 38;
pub const PRE_COMMIT_TIMEOUT: Duration = Duration::from_millis(500);

/// Mid-frame hysteresis parameters (kept for unit-test coverage; production mid-frame capping runs
/// outside `TITLE.lock()` in `submit_now` via [`pace_submit_flights`] using [`PRE_COMMIT_HIGH_WATER`]).
#[cfg(test)]
pub const SUBMIT_PACE_HIGH_WATER: u64 = 38;
#[cfg(test)]
pub const SUBMIT_PACE_TARGET: u64 = 30;

/// Global flight ceiling below which `frame_overlap` may split long submissions across 2 CBs.
pub const PARALLEL_SPLIT_MAX_FLIGHTS: u64 = 20;

/// Bounded wait so shutdown or GPU-loss recovery can never wedge the submit thread, while still
/// long enough to let a cold-GPU post-shader-warmup burst (which can take 550–700 ms if a single
/// frame transiently crosses AGX's 48-CB cliff) drain cleanly back to `<= target` instead of
/// timing out early and trapping subsequent frames above 48 CBs (`stop()` wakes waiters immediately
/// on shutdown).
pub const FRAME_BOUNDARY_PACE_TIMEOUT: Duration = Duration::from_millis(2000);

pub(super) struct FramePacer {
    in_flight: AtomicU64,
    waiters: AtomicUsize,
    stopped: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

impl FramePacer {
    pub(super) const fn new() -> Self {
        Self {
            in_flight: AtomicU64::new(0),
            waiters: AtomicUsize::new(0),
            stopped: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// Updates the current global in-flight count and wakes a frame-boundary waiter when it drops.
    #[inline]
    pub(super) fn note_in_flight(&self, count: u64) {
        self.in_flight.store(count, Ordering::Release);
        if self.waiters.load(Ordering::Acquire) != 0 {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    /// Waits until global in-flight command buffers drop to `<= target` (or `stop` / `timeout`).
    /// Fast path takes a single atomic load with zero locking when already at or below `target`.
    pub(super) fn pace(&self, target: u64, timeout: Duration) {
        if self.in_flight.load(Ordering::Acquire) <= target
            || self.stopped.load(Ordering::Acquire)
        {
            return;
        }
        let deadline = Instant::now() + timeout;
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::AcqRel);
        while self.in_flight.load(Ordering::Acquire) > target
            && !self.stopped.load(Ordering::Acquire)
        {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, res) = self
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
            if res.timed_out() {
                break;
            }
        }
        self.waiters.fetch_sub(1, Ordering::AcqRel);
    }

    /// Hysteresis pacing: fast-returns whenever `in_flight < high_water`, and otherwise waits
    /// until `in_flight <= target` (or `stop` / `timeout`).
    pub(super) fn pace_if_above(&self, high_water: u64, target: u64, timeout: Duration) {
        if self.in_flight.load(Ordering::Acquire) < high_water
            || self.stopped.load(Ordering::Acquire)
        {
            return;
        }
        self.pace(target, timeout);
    }

    /// Marks shutdown active and immediately wakes any pacing waiter.
    pub(super) fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }
}

pub(super) static GLOBAL_FRAME_PACER: FramePacer = FramePacer::new();

/// Current global in-flight command buffer count.
#[inline]
pub(crate) fn current_in_flight() -> u64 {
    GLOBAL_FRAME_PACER.in_flight.load(Ordering::Acquire)
}

/// Frame-boundary pace hook called from `present_now` outside `TITLE.lock()`.
pub fn pace_frame_flights(target: u64, timeout: Duration) {
    // Counts only the presents that wait: `pace` returns at once at or below `target`.
    let _wait = (current_in_flight() > target)
        .then(|| Timer::counted(Metric::PaceFrame, Metric::PaceFrameWaits));
    GLOBAL_FRAME_PACER.pace(target, timeout);
}

/// Mid-frame submission pace hook called from `submit_now` outside `TITLE.lock()`.
/// Single-load fast path below [`PRE_COMMIT_HIGH_WATER`] (42); drains to [`PRE_COMMIT_TARGET`]
/// (38) whenever global flights approach AGX's ~48-CB scheduling cliff, without ever holding
/// `TITLE.lock()` during a slow-frame wait and covering parallel chunk commits via `FLIGHTS`.
pub fn pace_submit_flights() {
    let _wait = (current_in_flight() >= PRE_COMMIT_HIGH_WATER)
        .then(|| Timer::counted(Metric::PaceSubmit, Metric::PaceSubmitWaits));
    GLOBAL_FRAME_PACER.pace_if_above(PRE_COMMIT_HIGH_WATER, PRE_COMMIT_TARGET, PRE_COMMIT_TIMEOUT);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn fast_path_returns_immediately_when_at_or_below_target() {
        let pacer = FramePacer::new();
        pacer.note_in_flight(24);
        let t0 = Instant::now();
        pacer.pace(24, Duration::from_secs(5));
        assert!(t0.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn waits_until_in_flight_drops_to_target() {
        let pacer = FramePacer::new();
        pacer.note_in_flight(40);
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel();
            let p = &pacer;
            s.spawn(move || {
                p.pace(24, Duration::from_secs(5));
                tx.send(()).unwrap();
            });
            assert_eq!(
                rx.recv_timeout(Duration::from_millis(20)),
                Err(mpsc::RecvTimeoutError::Timeout)
            );
            pacer.note_in_flight(25);
            assert_eq!(
                rx.recv_timeout(Duration::from_millis(20)),
                Err(mpsc::RecvTimeoutError::Timeout)
            );
            pacer.note_in_flight(24);
            rx.recv_timeout(Duration::from_secs(2))
                .expect("waiter must wake once in_flight <= target");
        });
    }

    #[test]
    fn stop_wakes_waiter_immediately_without_timeout() {
        let pacer = FramePacer::new();
        pacer.note_in_flight(50);
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel();
            let p = &pacer;
            s.spawn(move || {
                p.pace(24, Duration::from_secs(5));
                tx.send(()).unwrap();
            });
            assert_eq!(
                rx.recv_timeout(Duration::from_millis(20)),
                Err(mpsc::RecvTimeoutError::Timeout)
            );
            let t0 = Instant::now();
            pacer.stop();
            rx.recv_timeout(Duration::from_secs(2))
                .expect("stop must wake waiter immediately");
            assert!(t0.elapsed() < Duration::from_secs(1));
        });
    }

    #[test]
    fn timeout_bounds_wait_when_no_completions_arrive() {
        let pacer = FramePacer::new();
        pacer.note_in_flight(50);
        let t0 = Instant::now();
        pacer.pace(24, Duration::from_millis(25));
        assert!(t0.elapsed() >= Duration::from_millis(20));
    }

    #[test]
    fn hysteresis_fast_returns_below_high_water_and_drains_to_target_at_high_water() {
        let pacer = FramePacer::new();
        pacer.note_in_flight(SUBMIT_PACE_HIGH_WATER - 1);
        let t0 = Instant::now();
        pacer.pace_if_above(SUBMIT_PACE_HIGH_WATER, SUBMIT_PACE_TARGET, Duration::from_secs(5));
        assert!(t0.elapsed() < Duration::from_millis(50), "below high_water must not block");

        pacer.note_in_flight(SUBMIT_PACE_HIGH_WATER);
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel();
            let p = &pacer;
            s.spawn(move || {
                p.pace_if_above(SUBMIT_PACE_HIGH_WATER, SUBMIT_PACE_TARGET, Duration::from_secs(5));
                tx.send(()).unwrap();
            });
            assert_eq!(rx.recv_timeout(Duration::from_millis(20)), Err(mpsc::RecvTimeoutError::Timeout));
            pacer.note_in_flight(SUBMIT_PACE_TARGET + 1);
            assert_eq!(rx.recv_timeout(Duration::from_millis(20)), Err(mpsc::RecvTimeoutError::Timeout));
            pacer.note_in_flight(SUBMIT_PACE_TARGET);
            rx.recv_timeout(Duration::from_secs(2))
                .expect("waiter must wake once in_flight drains to target");
        });
    }

    #[test]
    fn pre_commit_ceiling_stays_strictly_below_agx_cliff_and_wakes_on_stop() {
        const {
            assert!(PRE_COMMIT_TARGET < PRE_COMMIT_HIGH_WATER);
            assert!(PRE_COMMIT_HIGH_WATER < 44);
        }
        let pacer = FramePacer::new();
        pacer.note_in_flight(PRE_COMMIT_HIGH_WATER - 1);
        let t0 = Instant::now();
        pacer.pace_if_above(PRE_COMMIT_HIGH_WATER, PRE_COMMIT_TARGET, Duration::from_secs(5));
        assert!(t0.elapsed() < Duration::from_millis(50));

        pacer.note_in_flight(PRE_COMMIT_HIGH_WATER);
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel();
            let p = &pacer;
            s.spawn(move || {
                p.pace_if_above(PRE_COMMIT_HIGH_WATER, PRE_COMMIT_TARGET, Duration::from_secs(5));
                tx.send(()).unwrap();
            });
            assert_eq!(rx.recv_timeout(Duration::from_millis(20)), Err(mpsc::RecvTimeoutError::Timeout));
            pacer.stop();
            rx.recv_timeout(Duration::from_secs(2))
                .expect("stop_gpu must immediately wake pre-commit waiters");
        });
    }
}
