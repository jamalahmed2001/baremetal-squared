//! Sleep(0)/SwitchToThread storm control (`VICTORY_SLEEP_YIELD`, `VICTORY_TRACE_SLEEP`).

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Consecutive Sleep(0)/SwitchToThread calls before the first park.
const STREAK_START: u32 = 32;
/// Cap any single park (never block a runnable thread >1 ms).
const MAX_PARK_US: u32 = 1_000;
const BASE_PARK_US: u32 = 50;
const MAX_BACKOFF_PARK_US: u32 = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    Park,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SLEEP_YIELD").ok().as_deref() {
        None | Some("" | "0" | "off") => Mode::Off,
        Some("check") => Mode::Check,
        Some("1" | "park") => Mode::Park,
        Some(other) => {
            tracing::warn!(
                "VICTORY_SLEEP_YIELD={other:?} unknown; expected park|check|0 (off)"
            );
            Mode::Off
        }
    })
}

fn trace_sleep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(
        std::env::var("VICTORY_TRACE_SLEEP").ok().as_deref(),
        Some("1" | "true" | "yes")
    ))
}

/// Pure backoff: park µs after `streak` consecutive zero yields; `None` = yield only.
pub(crate) fn park_us_for_streak(streak: u32) -> Option<u32> {
    if streak < STREAK_START {
        return None;
    }
    let steps = (streak - STREAK_START) / STREAK_START;
    let shift = steps.min(2);
    let us = BASE_PARK_US
        .saturating_mul(1u32 << shift)
        .min(MAX_BACKOFF_PARK_US);
    Some(us.min(MAX_PARK_US))
}

thread_local! {
    static ZERO_STREAK: Cell<u32> = const { Cell::new(0) };
}

fn bump_zero_streak() -> (u32, Option<u32>) {
    ZERO_STREAK.with(|c| {
        let next = c.get().saturating_add(1);
        c.set(next);
        (next, park_us_for_streak(next))
    })
}

pub(crate) fn reset_zero_streak() {
    ZERO_STREAK.with(|c| c.set(0));
}

fn apply_zero_yield(kind: YieldKind) {
    note_trace(kind);
    let mode = mode();
    if mode == Mode::Off {
        std::thread::yield_now();
        return;
    }
    let (streak, park_us) = bump_zero_streak();
    match mode {
        Mode::Off => unreachable!(),
        Mode::Check => {
            if let Some(us) = park_us {
                assert!(
                    us <= MAX_PARK_US,
                    "VICTORY_SLEEP_YIELD=check: park_us={us} > {MAX_PARK_US} at streak={streak}"
                );
            }
            std::thread::yield_now();
        }
        Mode::Park => match park_us {
            None => std::thread::yield_now(),
            Some(us) => std::thread::sleep(Duration::from_micros(u64::from(us))),
        },
    }
}

#[derive(Clone, Copy)]
enum YieldKind {
    Sleep0,
    Sleep1,
    SleepOther,
    SwitchToThread,
}

fn note_trace(kind: YieldKind) {
    if !trace_sleep() {
        return;
    }
    static ARG0: AtomicU64 = AtomicU64::new(0);
    static ARG1: AtomicU64 = AtomicU64::new(0);
    static ARG_OTHER: AtomicU64 = AtomicU64::new(0);
    static SWT: AtomicU64 = AtomicU64::new(0);
    static LAST_LOG: Mutex<Option<Instant>> = Mutex::new(None);
    static PER_THREAD: OnceLock<Mutex<HashMap<u64, ThreadSleepStats>>> = OnceLock::new();
    static STARTED: AtomicBool = AtomicBool::new(false);

    match kind {
        YieldKind::Sleep0 => {
            ARG0.fetch_add(1, Ordering::Relaxed);
        }
        YieldKind::Sleep1 => {
            ARG1.fetch_add(1, Ordering::Relaxed);
        }
        YieldKind::SleepOther => {
            ARG_OTHER.fetch_add(1, Ordering::Relaxed);
        }
        YieldKind::SwitchToThread => {
            SWT.fetch_add(1, Ordering::Relaxed);
        }
    }

    let tid = u64::from(victory_platform::thread::current_id());
    let name = std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .to_string();
    {
        let map = PER_THREAD.get_or_init(|| Mutex::new(HashMap::new()));
        let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
        let e = g.entry(tid).or_insert_with(|| ThreadSleepStats {
            name: name.clone(),
            n: 0,
        });
        e.name = name;
        e.n = e.n.saturating_add(1);
    }

    if !STARTED.swap(true, Ordering::Relaxed) {
        *LAST_LOG.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        return;
    }
    let mut last = LAST_LOG.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t0) = *last else {
        return;
    };
    if t0.elapsed() < Duration::from_secs(1) {
        return;
    }
    *last = Some(Instant::now());
    let a0 = ARG0.swap(0, Ordering::Relaxed);
    let a1 = ARG1.swap(0, Ordering::Relaxed);
    let ao = ARG_OTHER.swap(0, Ordering::Relaxed);
    let sw = SWT.swap(0, Ordering::Relaxed);
    let mut rows: Vec<_> = {
        let map = PER_THREAD.get_or_init(|| Mutex::new(HashMap::new()));
        let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
        g.drain()
            .map(|(tid, s)| (tid, s.name, s.n))
            .collect()
    };
    rows.sort_by_key(|(_, _, n)| std::cmp::Reverse(*n));
    rows.truncate(12);
    let top = rows
        .into_iter()
        .map(|(tid, name, n)| format!("{name}/tid={tid} n={n}/s"))
        .collect::<Vec<_>>()
        .join("; ");
    tracing::warn!(
        "sleep trace: Sleep(0)={a0}/s Sleep(1)={a1}/s Sleep(other)={ao}/s SwitchToThread={sw}/s top=[{top}]"
    );
}

struct ThreadSleepStats {
    name: String,
    n: u64,
}

/// Record Sleep argument and handle ms==0; timed Sleep still runs in the caller.
pub(crate) fn on_sleep(ms: u32) {
    match ms {
        0 => apply_zero_yield(YieldKind::Sleep0),
        1 => {
            reset_zero_streak();
            note_trace(YieldKind::Sleep1);
        }
        _ => {
            reset_zero_streak();
            note_trace(YieldKind::SleepOther);
        }
    }
}

pub(crate) fn switch_to_thread() {
    apply_zero_yield(YieldKind::SwitchToThread);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streak_below_start_does_not_park() {
        for s in [0, 1, STREAK_START - 1] {
            assert_eq!(park_us_for_streak(s), None, "streak={s}");
        }
    }

    #[test]
    fn streak_grows_park_then_caps_at_200us() {
        assert_eq!(park_us_for_streak(STREAK_START), Some(50));
        assert_eq!(park_us_for_streak(STREAK_START * 2), Some(100));
        assert_eq!(park_us_for_streak(STREAK_START * 3), Some(200));
        assert_eq!(park_us_for_streak(STREAK_START * 10), Some(200));
        assert!(park_us_for_streak(u32::MAX).unwrap() <= MAX_PARK_US);
    }

    #[test]
    fn park_never_exceeds_one_millisecond() {
        for s in [STREAK_START, 100, 1_000, 1_000_000, u32::MAX] {
            if let Some(us) = park_us_for_streak(s) {
                assert!(us <= MAX_PARK_US, "streak={s} park={us}");
            }
        }
    }

    #[test]
    fn reset_clears_tls_streak() {
        ZERO_STREAK.with(|c| c.set(99));
        reset_zero_streak();
        ZERO_STREAK.with(|c| assert_eq!(c.get(), 0));
    }
}
