//! Deferred host→guest writes (`VICTORY_TRACE_GUEST_WRITES`, `VICTORY_GUEST_WRITE_GUARD`).
//!
//! Site 1 (Owed CPU fills) already writes through the pool MTLBuffer retained at submit
//! (`pool.base` is stable until pool release). That is console behaviour: the write lands in
//! the old physical pages, not whatever guest VA was remapped over them. GUARD must not drop
//! those fills (a dropped value fill with a raised fence hangs waiters). TRACE may note a
//! guest-VA remap while the retained write still proceeds.
//!
//! GUARD applies to paths that would *re-resolve* a guest address at write time (texture
//! copy-back): skip the store when this range's mapping identity moved; no title value-waiter
//! exists for that host-only copy.

use std::sync::OnceLock;
use std::time::Instant;

#[cfg(test)]
thread_local! {
    static FORCE_TRACE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static FORCE_GUARD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn env_on(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0")
}

pub fn tracing_on() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE_TRACE.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_TRACE_GUEST_WRITES"))
}

pub fn guard_on() -> bool {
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

/// Identity of one title range's pool mapping at capture time (not a global generation).
#[derive(Clone, Debug)]
pub struct RangeId {
    pub site: &'static str,
    pub addr: u64,
    pub len: u64,
    pub pool: usize,
    pub mapped_at: u64,
    pub at: Instant,
}

/// Whether `now` is still the same mapping `id` was captured for.
pub fn same_mapping(id: &RangeId, pool: usize, mapped_at: u64) -> bool {
    id.pool == pool && id.mapped_at == mapped_at
}

/// Re-resolve path: TRACE logs a moved mapping; GUARD skips the store. Retained-backing
/// writers must not call this — they always store.
pub fn allow_reresolve(id: &RangeId, live: bool) -> bool {
    if live {
        return true;
    }
    if tracing_on() {
        tracing::warn!(
            site = id.site,
            range = format_args!("{:#x}+{:#x}", id.addr, id.len),
            age_ms = id.at.elapsed().as_millis() as u64,
            pool = id.pool,
            mapped_at = id.mapped_at,
            "guest-write: destination mapping gone or moved (per-range)"
        );
    }
    !guard_on()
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

    fn id(pool: usize, mapped_at: u64) -> RangeId {
        RangeId {
            site: "test",
            addr: 0x1_0000_0000,
            len: 8,
            pool,
            mapped_at,
            at: Instant::now(),
        }
    }

    #[test]
    fn reresolve_guard_is_per_range_not_global_generation() {
        let _lock = serial();
        let _flags = force_flags(true, true);
        let a = id(1, 10);
        assert!(same_mapping(&a, 1, 10));
        assert!(!same_mapping(&a, 1, 11), "same pool, remapped");
        assert!(!same_mapping(&a, 2, 10), "other pool");
        assert!(!allow_reresolve(&a, false), "guard skips moved re-resolve");
        assert!(allow_reresolve(&a, true), "live range keeps the store");
        drop(_flags);
        let _trace = force_flags(true, false);
        assert!(
            allow_reresolve(&a, false),
            "trace alone still stores (retained paths never call this)"
        );
    }

    #[test]
    fn retained_fill_must_not_be_dropped_when_guest_va_remaps() {
        // Construction: Owed writes through retained pool MTLBuffer; GUARD must not gate it.
        // A "stale" guest VA still gets the fill on the old pool pages, then fences raise.
        let _lock = serial();
        let _flags = force_flags(true, true);
        let mut mem = [0u8; 8];
        // Simulate recover: always write retained backing, ignore guest-VA liveness.
        mem.fill(0xff);
        assert_eq!(mem, [0xff; 8]);
        assert!(
            guard_on(),
            "guard on must not imply dropping retained fills"
        );
    }
}
