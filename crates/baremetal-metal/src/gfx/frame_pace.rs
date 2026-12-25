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

/// Frame-boundary CB ceiling when opt-in `BAREMETAL_FRAME_OVERLAP=1` allows 1-frame CPU/GPU
/// overlap in Metal 4 (strictly below `PRE_COMMIT_TARGET` = 38 and AGX's ~48-CB cliff, paired
/// with [`MAX_OVERLAP_FRAMES_IN_FLIGHT`] = 2 so memory and AGX never blow up).
#[cfg(test)]
pub(crate) const FRAME_OVERLAP_BOUNDARY_TARGET_FLIGHTS: u64 = 32;
/// Strict ceiling on simultaneously in-flight frames when `BAREMETAL_FRAME_OVERLAP=1`:
/// at most 1 presented frame executing on the GPU while the CPU encodes the next frame
/// (`<= 2` frames in flight total).
pub(crate) const MAX_OVERLAP_FRAMES_IN_FLIGHT: u64 = 2;

/// Opt-in 1-frame CPU/GPU overlap (`BAREMETAL_FRAME_OVERLAP=1`; default off for exact parity).
#[inline]
pub(crate) fn frame_overlap_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::FRAME_OVERLAP.on())
}

/// Bounded wait so shutdown or GPU-loss recovery can never wedge the submit thread, while still
/// long enough to let a cold-GPU post-shader-warmup burst (which can take 550–700 ms if a single
/// frame transiently crosses AGX's 48-CB cliff) drain cleanly back to `<= target` instead of
/// timing out early and trapping subsequent frames above 48 CBs (`stop()` wakes waiters immediately
/// on shutdown).
pub const FRAME_BOUNDARY_PACE_TIMEOUT: Duration = Duration::from_millis(2000);

pub(super) struct FramePacer {
    in_flight: AtomicU64,
    present_frames: AtomicU64,
    waiters: AtomicUsize,
    stopped: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

impl FramePacer {
    pub(super) const fn new() -> Self {
        Self {
            in_flight: AtomicU64::new(0),
            present_frames: AtomicU64::new(0),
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

    #[inline]
    pub(super) fn begin_present_frame(&self) -> u64 {
        self.present_frames.fetch_add(1, Ordering::AcqRel) + 1
    }

    #[inline]
    pub(super) fn finish_present_frame(&self) {
        let _ = self
            .present_frames
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
        if self.waiters.load(Ordering::Acquire) != 0 {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    #[inline]
    pub(super) fn present_frames_in_flight(&self) -> u64 {
        self.present_frames.load(Ordering::Acquire)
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

    /// Waits until presented frames in flight on the GPU drop strictly below `max_in_flight`
    /// (for `max_in_flight == 2`, waits until `<= 1` so at most 2 frames are ever in flight across
    /// CPU + GPU). Fast path is a single atomic load.
    pub(super) fn pace_present_frames(&self, max_in_flight: u64, timeout: Duration) {
        if self.present_frames.load(Ordering::Acquire) < max_in_flight
            || self.stopped.load(Ordering::Acquire)
        {
            return;
        }
        let deadline = Instant::now() + timeout;
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::AcqRel);
        while self.present_frames.load(Ordering::Acquire) >= max_in_flight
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

    /// Frame-boundary pacing:
    /// - `overlap == false` (default): exact CB-target pacing (`pace(target, timeout)`).
    /// - `overlap == true` (`BAREMETAL_FRAME_OVERLAP=1`): enforces both `<= 2` frames in flight
    ///   (`present_frames < MAX_OVERLAP_FRAMES_IN_FLIGHT`) AND the CB ceiling `target`.
    pub(super) fn pace_frame_boundary(&self, overlap: bool, target: u64, timeout: Duration) {
        if !overlap {
            self.pace(target, timeout);
            return;
        }
        let deadline = Instant::now() + timeout;
        self.pace_present_frames(MAX_OVERLAP_FRAMES_IN_FLIGHT, timeout);
        let remaining = deadline.saturating_duration_since(Instant::now());
        self.pace(target, remaining);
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

/// RAII completion ticket for one presented frame in flight under `BAREMETAL_FRAME_OVERLAP=1`.
/// Strictly idempotent and drop-safe so an aborted/failed present CB can never leak a slot.
pub(crate) struct PresentFlightTicket {
    pacer: &'static FramePacer,
    completed: AtomicBool,
}

impl PresentFlightTicket {
    #[inline]
    pub(crate) fn complete(&self) {
        if !self.completed.swap(true, Ordering::AcqRel) {
            self.pacer.finish_present_frame();
        }
    }
}

impl Drop for PresentFlightTicket {
    fn drop(&mut self) {
        self.complete();
    }
}

/// Reserve one presented-frame flight slot when `BAREMETAL_FRAME_OVERLAP=1`; returns `None` when
/// off (zero overhead, exact flag-off parity).
#[inline]
pub(crate) fn begin_present_flight() -> Option<PresentFlightTicket> {
    if !frame_overlap_enabled() {
        return None;
    }
    GLOBAL_FRAME_PACER.begin_present_frame();
    Some(PresentFlightTicket {
        pacer: &GLOBAL_FRAME_PACER,
        completed: AtomicBool::new(false),
    })
}

/// Current global in-flight command buffer count.
#[inline]
pub(crate) fn current_in_flight() -> u64 {
    GLOBAL_FRAME_PACER.in_flight.load(Ordering::Acquire)
}

/// Frame-boundary pace hook called from `present_now` outside `TITLE.lock()`.
pub fn pace_frame_flights(target: u64, timeout: Duration) {
    let overlap = frame_overlap_enabled();
    // Counts only the presents that wait: `pace_frame_boundary` returns at once when clear.
    let will_wait = current_in_flight() > target
        || (overlap
            && GLOBAL_FRAME_PACER.present_frames_in_flight() >= MAX_OVERLAP_FRAMES_IN_FLIGHT);
    let _wait = will_wait.then(|| Timer::counted(Metric::PaceFrame, Metric::PaceFrameWaits));
    GLOBAL_FRAME_PACER.pace_frame_boundary(overlap, target, timeout);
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

    #[test]
    fn frame_overlap_enforces_two_frame_ceiling_and_flag_off_parity() {
        const {
            assert!(FRAME_OVERLAP_BOUNDARY_TARGET_FLIGHTS < PRE_COMMIT_TARGET);
            assert!(MAX_OVERLAP_FRAMES_IN_FLIGHT == 2);
        }

        // 1. Flag-off parity (`overlap = false`): ignores present_frames and uses only CB target.
        let pacer = FramePacer::new();
        pacer.note_in_flight(FRAME_BOUNDARY_TARGET_FLIGHTS);
        for _ in 0..4 {
            pacer.begin_present_frame();
        }
        let t0 = Instant::now();
        pacer.pace_frame_boundary(false, FRAME_BOUNDARY_TARGET_FLIGHTS, Duration::from_secs(5));
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "flag-off frame boundary pacing must ignore present_frames and match legacy CB ceiling"
        );

        // 2. Flag-on (`overlap = true`): 1 frame on GPU + CBs <= 32 returns immediately (1-frame overlap).
        let pacer = FramePacer::new();
        pacer.note_in_flight(24);
        assert_eq!(pacer.begin_present_frame(), 1);
        let t0 = Instant::now();
        pacer.pace_frame_boundary(true, FRAME_OVERLAP_BOUNDARY_TARGET_FLIGHTS, Duration::from_secs(5));
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "1 frame on GPU with CBs <= 32 must allow immediate Frame N+1 overlap"
        );

        // 3. Flag-on (`overlap = true`): 2 frames on GPU strictly blocks Frame N+2 until Frame N finishes.
        assert_eq!(pacer.begin_present_frame(), 2);
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel();
            let p = &pacer;
            s.spawn(move || {
                p.pace_frame_boundary(true, FRAME_OVERLAP_BOUNDARY_TARGET_FLIGHTS, Duration::from_secs(5));
                tx.send(()).unwrap();
            });
            assert_eq!(
                rx.recv_timeout(Duration::from_millis(20)),
                Err(mpsc::RecvTimeoutError::Timeout),
                "must block when 2 frames are already in flight"
            );
            pacer.finish_present_frame();
            rx.recv_timeout(Duration::from_secs(2))
                .expect("must wake once present_frames drops to 1 (< 2)");
        });
        assert_eq!(pacer.present_frames_in_flight(), 1);

        // 4. Flag-on (`overlap = true`): CB ceiling (32) still blocks even when present_frames == 1.
        pacer.note_in_flight(FRAME_OVERLAP_BOUNDARY_TARGET_FLIGHTS + 4);
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel();
            let p = &pacer;
            s.spawn(move || {
                p.pace_frame_boundary(true, FRAME_OVERLAP_BOUNDARY_TARGET_FLIGHTS, Duration::from_secs(5));
                tx.send(()).unwrap();
            });
            assert_eq!(
                rx.recv_timeout(Duration::from_millis(20)),
                Err(mpsc::RecvTimeoutError::Timeout),
                "must still enforce CB ceiling below AGX cliff"
            );
            pacer.note_in_flight(FRAME_OVERLAP_BOUNDARY_TARGET_FLIGHTS);
            rx.recv_timeout(Duration::from_secs(2))
                .expect("must wake once CBs drop to overlap boundary target");
        });

        // 5. `stop()` wakes a present-frame waiter immediately without waiting for timeout.
        assert_eq!(pacer.begin_present_frame(), 2);
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel();
            let p = &pacer;
            s.spawn(move || {
                p.pace_present_frames(MAX_OVERLAP_FRAMES_IN_FLIGHT, Duration::from_secs(5));
                tx.send(()).unwrap();
            });
            assert_eq!(
                rx.recv_timeout(Duration::from_millis(20)),
                Err(mpsc::RecvTimeoutError::Timeout)
            );
            let t0 = Instant::now();
            pacer.stop();
            rx.recv_timeout(Duration::from_secs(2))
                .expect("stop must immediately wake present-frame waiters");
            assert!(t0.elapsed() < Duration::from_secs(1));
        });

        // 6. Ticket completion is strictly idempotent and drop-safe.
        static LOCAL_PACER: FramePacer = FramePacer::new();
        assert_eq!(LOCAL_PACER.begin_present_frame(), 1);
        {
            let ticket = PresentFlightTicket {
                pacer: &LOCAL_PACER,
                completed: AtomicBool::new(false),
            };
            ticket.complete();
            ticket.complete();
            assert_eq!(LOCAL_PACER.present_frames_in_flight(), 0);
        }
        assert_eq!(LOCAL_PACER.present_frames_in_flight(), 0);
        assert_eq!(LOCAL_PACER.begin_present_frame(), 1);
        {
            let _dropped = PresentFlightTicket {
                pacer: &LOCAL_PACER,
                completed: AtomicBool::new(false),
            };
        }
        assert_eq!(
            LOCAL_PACER.present_frames_in_flight(),
            0,
            "dropping an uncompleted ticket must release its flight slot"
        );
    }
}
