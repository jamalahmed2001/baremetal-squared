//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn effective_interval(requested: Duration) -> Duration {
    static OVERRIDE: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    let override_iv = *OVERRIDE.get_or_init(|| {
        let raw = baremetal_core::switches::MAX_FPS.var().ok()?;
        let fps: u64 = raw.trim().parse().ok()?;
        Some(
            1_000_000_000u64
                .checked_div(fps)
                .map_or(Duration::ZERO, |ns| Duration::from_nanos(ns.max(1))),
        )
    });
    match override_iv {
        Some(cap) if cap < requested => cap,
        _ => requested,
    }
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let requested = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    let interval = effective_interval(requested);
    tracing::info!(?interval, ?requested, "frame interval");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub(crate) fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The tick a wait for `kind` ends on, and how long until it: the first
/// one after the last a wait for `kind` took (an event happens once per
/// tick: a wait woken a little early must not let the next one end on the
/// same tick), the latest one passed if that is later. A wait begun after
/// its tick passed (a frame slower than the interval) so ends at once, as
/// an event signalled at the tick and left signalled until a wait takes it
/// would (assumed: nothing we have says what a late wait does); waiting for
/// the next tick instead cost the cutscene's frames 0-33 ms each (4 % of
/// the frame thread, run perf3). A wait that
/// comes within `limit` takes the tick here, under the clock's lock, so two
/// threads waiting for one kind never take the same tick.
fn next_tick(kind: u32, limit: Duration) -> (u64, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval.as_nanos();
    if interval == 0 {
        let tick = last(kind).fetch_add(1, Ordering::Relaxed) + 1;
        return (tick, Duration::ZERO);
    }
    let tick = (c.first + (elapsed / interval) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval;
    let wait = Duration::from_nanos(at.saturating_sub(elapsed) as u64);
    if wait <= limit {
        last(kind).fetch_max(tick, Ordering::Relaxed);
    }
    (tick, wait)
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    let origin = kind == ORIGIN;
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // The tick is only logged (diagnostics); taking it is what counts.
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (tick, wait) = next_tick(kind, limit);
    #[cfg(target_os = "macos")]
    baremetal_metal::frame_time::waited(baremetal_metal::frame_time::Wait::Origin, wait.min(limit));
    let hr = if wait > limit {
        std::thread::sleep(limit);
        TIMEOUT
    } else {
        std::thread::sleep(wait);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        WAITS[0].fetch_add(1, Ordering::Relaxed);
        if hr == S_OK && wait.is_zero() {
            WAITS[1].fetch_add(1, Ordering::Relaxed);
        }
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::debug!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait"
    );
    hr
}

/// Diagnostics: frame waits, and those that ended at once (their tick had
/// passed); presents whose flip tick was the previous present's.
#[cfg(feature = "diagnostics")]
static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(feature = "diagnostics")]
static PRESENT_TICK: AtomicU64 = AtomicU64::new(0);

/// Diagnostics: a frame was presented (counts presents sharing a flip tick).
#[cfg(feature = "diagnostics")]
pub(crate) fn presented() {
    let flip = LAST[2].load(Ordering::Relaxed);
    if flip != 0 && PRESENT_TICK.swap(flip, Ordering::Relaxed) == flip {
        WAITS[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// Diagnostics: logs [`WAITS`] since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn log() {
    let [waits, at_once, shared] = [0, 1, 2].map(|i| WAITS[i].swap(0, Ordering::Relaxed));
    tracing::info!("frame waits: {waits}, {at_once} of them ended at once; presents sharing a flip tick: {shared}");
}

/// Device method (`GetFrameStatistics`): for the frame `token`, one 0x38-byte record per kind
/// asked for in `kinds` (0x10000 flip, 0x1000 vblank, 0x100), `count` in as the room and out as
/// the number written; the record's type is at +0, a "dropped" byte at +8, the token at +0x10
/// and the event's time (nanoseconds, as the host's `QueryPerformanceCounter`) at +0x18.
/// The title feeds these to its frame-timing ring, and its load waits for the ring's
/// current slot to complete, which no statistics never did. Taken to be now: the event happened
/// no later than this call, and the frame is over (the title asks about frames it presented).
/// shortcut: every kind answers at once, with the time of the call.
#[cfg(target_os = "macos")]
pub(crate) extern "system" fn statistics(
    _: This,
    token: u64,
    kinds: u32,
    count: *mut u32,
    out: *mut u8,
) -> HRESULT {
    if count.is_null() || out.is_null() {
        return S_OK;
    }
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let now = EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1;
    // SAFETY: the title passes its count and room for that many records.
    let room = unsafe { count.read() } as usize;
    let mut written = 0;
    for kind in [0x10000u32, 0x1000, 0x100] {
        if kinds & kind == 0 || written == room {
            continue;
        }
        // SAFETY: inside the `room` records the title passed.
        unsafe {
            let at = out.add(written * 0x38);
            std::ptr::write_bytes(at, 0, 0x38);
            at.cast::<u32>().write_unaligned(kind);
            at.add(0x10).cast::<u64>().write_unaligned(token);
            at.add(0x18).cast::<u64>().write_unaligned(now);
        }
        written += 1;
    }
    // SAFETY: as above.
    unsafe { count.write(written as u32) };
    S_OK
}

/// Device method: no statistics are kept, so none are returned.
#[cfg(not(target_os = "macos"))]
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clock, the ticks taken and the frame count are process-wide, so
    /// these tests run one at a time, each from a fresh clock.
    fn exclusive() -> std::sync::MutexGuard<'static, ()> {
        static SERIAL: Mutex<()> = Mutex::new(());
        let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        *clock() = None;
        LAST.iter().for_each(|t| t.store(0, Ordering::Relaxed));
        guard
    }

    #[test]
    fn waits_end_on_ticks_and_count_frames() {
        let _serial = exclusive();
        let null = std::ptr::null();
        assert_eq!(set_interval(null, null, 2_000, 1, 0), S_OK);
        let mut first = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut first), S_OK);
        let before = Instant::now();
        let mut second = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut second), S_OK);
        assert!(second > first);
        // Bounded by the 1 s time-out, not the 2 ms tick: loose for slow hosts.
        assert!(before.elapsed() < Duration::from_millis(500), "{:?}", before.elapsed());
        // A 1 s interval starts after the last tick taken, so its first tick is
        // a whole second away and a 0 ms poll cannot race past it (with 2 ms
        // ticks an oversleeping host found the tick passed and ended at once).
        assert_eq!(set_interval(null, null, 1_000_000, 1, 0), S_OK);
        assert_eq!(wait(null, 0, 0, std::ptr::null(), 0, &mut second), TIMEOUT);
        // Tokens count frames, a frame started early on a time-out too.
        let mut early = 0;
        let flags = TOKEN_ON_TIMEOUT;
        assert_eq!(
            wait(null, 0, 0, std::ptr::null(), flags, &mut early),
            TIMEOUT
        );
        // Time-outs took no tick: back on 2 ms ticks the next one is near.
        assert_eq!(set_interval(null, null, 2_000, 1, 0), S_OK);
        let mut next = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut next), S_OK);
        assert!(early == second + 1 && next == early + 1);
        assert!(LAST[0].load(Ordering::Relaxed) >= 2);

        // The title's loop (the clock is global, so in the same test): an
        // origin poll that times out (and starts the frame), then a
        // blocking flip wait. Each flip takes its own tick.
        const FLIP: u32 = 2;
        // 50 ms ticks: a thread woken 15-30 ms late on a busy host (seen with
        // 5 ms ticks) still makes its tick.
        assert_eq!(set_interval(null, null, 50_000, 3, 0), S_OK);
        let mut token = 0;
        let flips: Vec<u64> = (0..4)
            .map(|_| {
                let _ = wait(null, 0, 0, std::ptr::null(), TOKEN_ON_TIMEOUT, &mut token);
                assert_eq!(
                    wait(null, FLIP, u32::MAX, std::ptr::null(), 0, &mut token),
                    S_OK
                );
                LAST[2].load(Ordering::Relaxed)
            })
            .collect();
        // Each flip takes its own tick. A stalled host may skip ticks (a late
        // wait takes the latest one passed), so only distinct and rising.
        assert!(flips.windows(2).all(|w| w[1] > w[0]), "{flips:?}");
        // Even when a flip wait begins on the tick another just ended on.
        let (tick, _) = next_tick(FLIP, Duration::ZERO);
        assert!(tick > flips[3]);
        // A flip wait begun after its tick passed (two ticks missed) ends at
        // once, on the latest tick passed; the next one waits for the next.
        // 200 ms ticks: waiting for the next tick would take another ~150 ms,
        // far above any scheduler jitter in the 100 ms bound below.
        let base = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
        assert_eq!(set_interval(null, null, 200_000, 3, 0), S_OK);
        std::thread::sleep(Duration::from_millis(450));
        let before = Instant::now();
        assert_eq!(wait(null, FLIP, u32::MAX, std::ptr::null(), 0, &mut token), S_OK);
        assert!(before.elapsed() < Duration::from_millis(100), "{:?}", before.elapsed());
        let late = LAST[2].load(Ordering::Relaxed);
        assert!(late >= base + 2, "{late} after {base}");
        assert_eq!(wait(null, FLIP, u32::MAX, std::ptr::null(), 0, &mut token), S_OK);
        assert_eq!(LAST[2].load(Ordering::Relaxed), late + 1);
    }

    /// Two waits for one kind that begin together (two threads) take two
    /// ticks: the first takes its tick before it sleeps. A time-out takes
    /// none. The old code marked the tick after the sleep, so both got it.
    #[test]
    fn waits_begun_together_take_different_ticks() {
        let _serial = exclusive();
        const VBLANK: u32 = 1;
        // 1 s ticks: no stall can let the third (0 ms) call find its tick
        // passed and take it. `next_tick` never sleeps, so this stays fast.
        let null = std::ptr::null();
        assert_eq!(set_interval(null, null, 1_000_000, 1, 0), S_OK);
        let long = Duration::from_secs(10);
        let (first, _) = next_tick(VBLANK, long);
        let (second, _) = next_tick(VBLANK, long);
        assert!(second > first, "{second} after {first}");
        next_tick(VBLANK, Duration::ZERO);
        assert_eq!(last(VBLANK).load(Ordering::Relaxed), second);
    }

    #[test]
    fn zero_interval_returns_immediate_monotonic_ticks() {
        let _serial = exclusive();
        *clock() = Some(Clock {
            start: Instant::now(),
            interval: Duration::ZERO,
            first: 0,
        });
        let (t1, w1) = next_tick(ORIGIN, Duration::from_millis(10));
        let (t2, w2) = next_tick(ORIGIN, Duration::from_millis(10));
        assert_eq!(w1, Duration::ZERO);
        assert_eq!(w2, Duration::ZERO);
        assert_eq!(t2, t1 + 1);
    }
}
