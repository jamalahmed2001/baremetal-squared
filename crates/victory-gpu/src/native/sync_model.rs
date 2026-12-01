//! Johnny sync model (`VICTORY_SYNC_MODEL=1`): guest `hold_segments` only; worker pumps. Off by default.
//! Guest posts and returns. Named pins hand off after that pump. `SUBMIT` owns the pump generation;
//! TITLE is taken only per piece so record can run between pieces.

use std::cell::Cell;
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

thread_local! {
    static ON_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// True on the `victory native submit` worker (device-mirror flush runs here under SYNC_MODEL).
pub(crate) fn on_worker() -> bool {
    ON_WORKER.with(|c| c.get())
}

/// Orders the submit worker's pump generation (record uses TITLE between pieces).
pub(crate) static SUBMIT: Mutex<()> = Mutex::new(());

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("VICTORY_SYNC_MODEL").as_deref(),
            Ok("1") | Ok("fence") | Ok("async")
        )
    })
}

struct PumpState {
    posted: u64,
    done: u64,
}

struct Pending {
    named: VecDeque<(u64, HashSet<usize>)>,
}

static PUMP: Mutex<PumpState> = Mutex::new(PumpState { posted: 0, done: 0 });
static PUMP_CV: Condvar = Condvar::new();
static PENDING: Mutex<Pending> = Mutex::new(Pending {
    named: VecDeque::new(),
});
static WORKER_STARTED: OnceLock<()> = OnceLock::new();
static PUMPS: AtomicU64 = AtomicU64::new(0);
static STOP: AtomicBool = AtomicBool::new(false);

/// Guest must not hold TITLE. Posts a pump generation and returns; the worker owns the pump.
pub(crate) fn post_pump(named: HashSet<usize>) {
    if !enabled() {
        return;
    }
    ensure_worker();
    let generation = {
        let mut s = PUMP.lock().unwrap_or_else(|e| e.into_inner());
        s.posted = s.posted.wrapping_add(1);
        let g = s.posted;
        PUMP_CV.notify_all();
        g
    };
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .named
        .push_back((generation, named));
}

/// Posts without waiting (ARCH P2). Prefer [`post_pump`] when named pins must hand off.
pub(crate) fn pump_async() {
    post_pump(HashSet::new());
}

#[cfg(test)]
pub(crate) fn wait_idle() {
    if !enabled() {
        return;
    }
    let mut s = PUMP.lock().unwrap_or_else(|e| e.into_inner());
    while s.done < s.posted && !STOP.load(Ordering::Acquire) {
        s = PUMP_CV.wait(s).unwrap_or_else(|e| e.into_inner());
    }
}

fn ensure_worker() {
    WORKER_STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory native submit".into())
            .spawn(|| {
                ON_WORKER.with(|c| c.set(true));
                while !STOP.load(Ordering::Acquire) {
                    let target = {
                        let mut s = PUMP.lock().unwrap_or_else(|e| e.into_inner());
                        while s.posted == s.done && !STOP.load(Ordering::Acquire) {
                            s = PUMP_CV.wait(s).unwrap_or_else(|e| e.into_inner());
                        }
                        if STOP.load(Ordering::Acquire) {
                            break;
                        }
                        s.posted
                    };
                    let _submit = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
                    while super::glue::sync_model_pump_once() {}
                    if super::heap_mirror::ahead_on() {
                        let budget =
                            super::heap_mirror::pause().unwrap_or(std::time::Duration::from_millis(8));
                        let started = std::time::Instant::now();
                        let _ = super::glue::sync_model_ahead(|t| {
                            t.host.sync_heaps_ahead(&|| started.elapsed() >= budget);
                        });
                    }
                    let release = {
                        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
                        let mut out = Vec::new();
                        while p.named.front().is_some_and(|(g, _)| *g <= target) {
                            if let Some((_, named)) = p.named.pop_front() {
                                out.push(named);
                            }
                        }
                        out
                    };
                    if !release.is_empty() {
                        let _ = super::glue::sync_model_release_named(release);
                    }
                    drop(_submit);
                    {
                        let mut s = PUMP.lock().unwrap_or_else(|e| e.into_inner());
                        s.done = target;
                        PUMPS.fetch_add(1, Ordering::Relaxed);
                        PUMP_CV.notify_all();
                    }
                }
            });
    });
}

#[cfg(test)]
pub(crate) fn pumps_done() -> u64 {
    PUMPS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_leaves_generation_open_for_the_worker() {
        STOP.store(true, Ordering::Release);
        {
            let mut s = PUMP.lock().unwrap_or_else(|e| e.into_inner());
            s.posted = 0;
            s.done = 0;
        }
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).named.clear();
        let generation = {
            let mut s = PUMP.lock().unwrap_or_else(|e| e.into_inner());
            s.posted = s.posted.wrapping_add(1);
            let g = s.posted;
            PUMP_CV.notify_all();
            g
        };
        PENDING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .named
            .push_back((generation, HashSet::new()));
        let s = PUMP.lock().unwrap_or_else(|e| e.into_inner());
        assert!(s.done < s.posted);
        assert_eq!(s.posted, generation);
        let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(p.named.len(), 1);
        assert_eq!(p.named[0].0, generation);
    }
}
