//! Deferred host→guest writes: capture pool generation at schedule time; at write time
//! detect release/remap/recommit and optionally drop (`VICTORY_TRACE_GUEST_WRITES`,
//! `VICTORY_GUEST_WRITE_GUARD`). Both off by default.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static POOL_GENERATION: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static FORCE_TRACE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static FORCE_GUARD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn env_on(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0")
}

fn tracing_on() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE_TRACE.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_TRACE_GUEST_WRITES"))
}

fn guard_on() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE_GUARD.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_GUEST_WRITE_GUARD"))
}

pub fn active() -> bool {
    #[cfg(test)]
    if FORCE_TRACE.with(|c| c.get()).is_some() || FORCE_GUARD.with(|c| c.get()).is_some() {
        return tracing_on() || guard_on();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| tracing_on() || guard_on())
}

pub fn publish_generation(generation: u64) {
    POOL_GENERATION.store(generation, Ordering::Release);
}

pub fn generation() -> u64 {
    POOL_GENERATION.load(Ordering::Acquire)
}

#[derive(Clone, Debug)]
pub struct Capture {
    pub site: &'static str,
    pub addr: u64,
    pub len: u64,
    pub pool_gen: u64,
    pub at: Instant,
}

pub fn capture(site: &'static str, addr: u64, len: u64) -> Option<Capture> {
    if !active() || len == 0 {
        return None;
    }
    Some(Capture {
        site,
        addr,
        len,
        pool_gen: generation(),
        at: Instant::now(),
    })
}

pub fn allow(c: &Capture) -> bool {
    let now = generation();
    if now == c.pool_gen {
        return true;
    }
    if tracing_on() {
        tracing::warn!(
            site = c.site,
            range = format_args!("{:#x}+{:#x}", c.addr, c.len),
            age_ms = c.at.elapsed().as_millis() as u64,
            then = c.pool_gen,
            now,
            "guest-write: deferred write destination released, remapped or re-committed"
        );
    }
    !guard_on()
}

#[inline]
pub fn guarded(cap: Option<&Capture>, write: impl FnOnce()) {
    if let Some(c) = cap
        && !allow(c)
    {
        return;
    }
    write();
}

#[cfg(test)]
pub fn force_flags(trace: bool, guard: bool) -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE_TRACE.with(|c| c.set(None));
            FORCE_GUARD.with(|c| c.set(None));
        }
    }
    FORCE_TRACE.with(|c| c.set(Some(trace)));
    FORCE_GUARD.with(|c| c.set(Some(guard)));
    Guard
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn guard_drops_stale_write_when_generation_moves() {
        let _lock = serial();
        let _flags = force_flags(true, true);
        publish_generation(10);
        let c = capture("test owed recover", 0x1_0000_0000, 8).expect("active");
        assert_eq!(c.pool_gen, 10);
        assert!(allow(&c), "same generation keeps the write");
        publish_generation(11);
        assert!(!allow(&c), "guard drops when pool generation moved");
        drop(_flags);
        let _trace_only = force_flags(true, false);
        assert!(allow(&c), "trace alone still performs the write");
    }
}
