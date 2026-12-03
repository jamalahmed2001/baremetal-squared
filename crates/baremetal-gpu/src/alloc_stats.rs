//! `BAREMETAL_ALLOC_STATS`: per call-site host heap bytes (allocated and live), printed at exit.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const SITES: &[&str] = &[
    "sync_tiled",
    "sync_detile",
    "shader_held",
    "mirror_cache",
    "descriptor_snap",
    "trace_buf",
    "texture_never_sampled",
];

static ON: AtomicBool = AtomicBool::new(false);
static ALLOCATED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static LIVE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static PEAK: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Call once after switches are readable. Off by default.
pub fn init() {
    let on = baremetal_core::switches::ALLOC_STATS.on();
    ON.store(on, Relaxed);
    if on {
        tracing::info!("host alloc stats on (BAREMETAL_ALLOC_STATS); table prints at exit");
    }
}

#[inline]
fn enabled() -> bool {
    ON.load(Relaxed)
}

fn bump(site: usize, bytes: u64, live_delta: i64) {
    if !enabled() || site >= SITES.len() {
        return;
    }
    ALLOCATED[site].fetch_add(bytes, Relaxed);
    if live_delta >= 0 {
        let live = LIVE[site].fetch_add(live_delta as u64, Relaxed) + live_delta as u64;
        PEAK[site].fetch_max(live, Relaxed);
    } else {
        let sub = (-live_delta) as u64;
        loop {
            let cur = LIVE[site].load(Relaxed);
            let next = cur.saturating_sub(sub);
            if LIVE[site].compare_exchange_weak(cur, next, Relaxed, Relaxed).is_ok() {
                break;
            }
        }
    }
}

pub fn sync_tiled(bytes: usize) {
    bump(0, bytes as u64, bytes as i64);
}

pub fn sync_tiled_release(bytes: usize) {
    bump(0, 0, -(bytes as i64));
}

pub fn sync_detile(bytes: usize) {
    bump(1, bytes as u64, bytes as i64);
}

pub fn sync_detile_release(bytes: usize) {
    bump(1, 0, -(bytes as i64));
}

pub fn shader_held_set(bytes: u64) {
    if !enabled() {
        return;
    }
    LIVE[2].store(bytes, Relaxed);
    ALLOCATED[2].fetch_max(bytes, Relaxed);
    PEAK[2].fetch_max(bytes, Relaxed);
}

pub fn mirror_cache_set(entries: usize, bytes_est: u64) {
    if !enabled() {
        return;
    }
    LIVE[3].store(bytes_est, Relaxed);
    ALLOCATED[3].store(entries as u64, Relaxed);
    PEAK[3].fetch_max(bytes_est, Relaxed);
}

pub fn descriptor_snap_set(entries: usize, bytes_est: u64) {
    if !enabled() {
        return;
    }
    LIVE[4].store(bytes_est, Relaxed);
    ALLOCATED[4].store(entries as u64, Relaxed);
    PEAK[4].fetch_max(bytes_est, Relaxed);
}

pub fn trace_buf(bytes: usize) {
    bump(5, bytes as u64, bytes as i64);
}

pub fn texture_never_sampled_set(bytes: u64) {
    if !enabled() {
        return;
    }
    LIVE[6].store(bytes, Relaxed);
    PEAK[6].fetch_max(bytes, Relaxed);
}

/// Prints the table once. Safe to call from atexit / shutdown.
pub fn print_table() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !enabled() {
            return;
        }
        eprintln!("BAREMETAL_ALLOC_STATS (bytes): site  allocated  live  peak");
        for (i, name) in SITES.iter().enumerate() {
            eprintln!(
                "  {name:<24} {:>12} {:>12} {:>12}",
                ALLOCATED[i].load(Relaxed),
                LIVE[i].load(Relaxed),
                PEAK[i].load(Relaxed),
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_off_records_nothing() {
        ON.store(false, Relaxed);
        for a in &ALLOCATED {
            a.store(0, Relaxed);
        }
        for l in &LIVE {
            l.store(0, Relaxed);
        }
        sync_tiled(1 << 20);
        assert_eq!(ALLOCATED[0].load(Relaxed), 0);
        assert_eq!(LIVE[0].load(Relaxed), 0);
    }

    #[test]
    fn flag_on_tracks_live_and_peak() {
        ON.store(true, Relaxed);
        for a in &ALLOCATED {
            a.store(0, Relaxed);
        }
        for l in &LIVE {
            l.store(0, Relaxed);
        }
        for p in &PEAK {
            p.store(0, Relaxed);
        }
        sync_tiled(100);
        sync_tiled(50);
        assert_eq!(LIVE[0].load(Relaxed), 150);
        assert_eq!(PEAK[0].load(Relaxed), 150);
        sync_tiled_release(100);
        assert_eq!(LIVE[0].load(Relaxed), 50);
        assert_eq!(PEAK[0].load(Relaxed), 150);
        ON.store(false, Relaxed);
    }
}
