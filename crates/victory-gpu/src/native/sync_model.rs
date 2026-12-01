//! Johnny sync model (`VICTORY_SYNC_MODEL=1`): guest submit holds TITLE only for `hold_segments`;
//! a "victory native submit" worker pumps under TITLE. Off by default. MTLFence always-on lives in
//! `victory_metal::gfx` when this flag is set. Not TITLE yield mid-piece.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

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

static PUMP: Mutex<PumpState> = Mutex::new(PumpState { posted: 0, done: 0 });
static PUMP_CV: Condvar = Condvar::new();
static WORKER_STARTED: OnceLock<()> = OnceLock::new();
static PUMPS: AtomicU64 = AtomicU64::new(0);
static STOP: AtomicBool = AtomicBool::new(false);

/// Guest must not hold TITLE. Waits until the worker finishes this generation's pump.
pub(crate) fn pump_async() {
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
    let mut s = PUMP.lock().unwrap_or_else(|e| e.into_inner());
    while s.done < generation && !STOP.load(Ordering::Acquire) {
        s = PUMP_CV.wait(s).unwrap_or_else(|e| e.into_inner());
    }
}

fn ensure_worker() {
    WORKER_STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory native submit".into())
            .spawn(|| {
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
                    while super::glue::sync_model_pump_once() {}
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
