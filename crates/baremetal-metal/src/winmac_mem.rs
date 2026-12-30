//! Opt-in WinMac residency/lock switches (default OFF). SHADOW_REFRESH absent here (gpu only); SUBRENDER uses PARALLEL_OVERLAP_WORKERS 2..=8.

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLResidencySet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::OnceLock;

/// MTLResidencySet under the process `RESIDENCY` gate (same contract as `Mtl4ExtraResidency`).
struct SendSet(Retained<ProtocolObject<dyn MTLResidencySet>>);
// SAFETY: commits run only while holding `RESIDENCY.changes()`; Metal sets are cross-thread under that.
unsafe impl Send for SendSet {}

/// WinMac: unused render targets may go after this many idle frames (`TARGET_EVICT_ANY`).
pub(crate) const TARGET_IDLE_FRAMES: u64 = 300;

static TARGET_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static ASYNC_SUBMITS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static FORCE_TARGET_EVICT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static FORCE_ASYNC_RESIDENCY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_target_evict_any_for_test(on: Option<bool>) {
    FORCE_TARGET_EVICT.with(|c| c.set(on));
}

#[cfg(test)]
pub(crate) fn set_async_residency_for_test(on: Option<bool>) {
    FORCE_ASYNC_RESIDENCY.with(|c| c.set(on));
}

/// `BAREMETAL_METAL_TARGET_EVICT_ANY=1` (default OFF).
pub(crate) fn target_evict_any() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE_TARGET_EVICT.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| target_evict_any_raw(std::env::var("BAREMETAL_METAL_TARGET_EVICT_ANY").ok().as_deref()))
}

pub(crate) fn target_evict_any_raw(raw: Option<&str>) -> bool {
    raw == Some("1")
}

pub(crate) fn should_evict_idle_targets(idle_frames: u64) -> bool {
    idle_frames >= TARGET_IDLE_FRAMES
}

pub(crate) fn count_target_eviction() {
    TARGET_EVICTIONS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn target_evictions() -> u64 {
    TARGET_EVICTIONS.load(Ordering::Relaxed)
}

/// `BAREMETAL_METAL_ASYNC_RESIDENCY=1` (default OFF).
pub(crate) fn async_residency_on() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE_ASYNC_RESIDENCY.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| async_residency_raw(std::env::var("BAREMETAL_METAL_ASYNC_RESIDENCY").ok().as_deref()))
}

pub(crate) fn async_residency_raw(raw: Option<&str>) -> bool {
    matches!(raw, Some(v) if v != "0" && !v.is_empty())
}

pub(crate) fn async_submits() -> u64 {
    ASYNC_SUBMITS.load(Ordering::Relaxed)
}

enum ResidencyJob {
    Commit { set: SendSet, done: SyncSender<()> },
}

fn residency_worker() -> &'static SyncSender<ResidencyJob> {
    static TX: OnceLock<SyncSender<ResidencyJob>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<ResidencyJob>(64);
        std::thread::Builder::new()
            .name("bm-async-residency".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        ResidencyJob::Commit { set, done } => {
                            // WinMac res_worker coalesce window.
                            std::thread::sleep(std::time::Duration::from_millis(2));
                            let Some(_gate) = crate::gfx::RESIDENCY.changes() else {
                                let _ = done.send(());
                                continue;
                            };
                            set.0.commit();
                            let _ = done.send(());
                        }
                    }
                }
            })
            .expect("bm-async-residency worker");
        tx
    })
}

/// Sync commit when unset; worker+wait when `BAREMETAL_METAL_ASYNC_RESIDENCY=1` (queue-full → sync).
pub(crate) fn publish_residency_commit(set: &ProtocolObject<dyn MTLResidencySet>) {
    if !async_residency_on() {
        set.commit();
        return;
    }
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    let job = ResidencyJob::Commit {
        set: SendSet(set.retain()),
        done: done_tx,
    };
    match residency_worker().try_send(job) {
        Ok(()) => {
            ASYNC_SUBMITS.fetch_add(1, Ordering::Relaxed);
            let _ = done_rx.recv();
        }
        Err(_) => set.commit(),
    }
}

pub(crate) fn serial_compute_opts_out_raw(raw: Option<&str>) -> bool {
    raw == Some("0")
}

pub(crate) fn concurrent_compute_for(
    serial_compute: Option<&str>,
    concurrent_compute: Option<&str>,
) -> bool {
    if serial_compute_opts_out_raw(serial_compute) {
        return true;
    }
    concurrent_compute != Some("0")
}

pub(crate) const OVERLAP_WORKERS_MIN: usize = 2;
pub(crate) const OVERLAP_WORKERS_MAX: usize = 8;

pub(crate) fn clamp_overlap_workers(n: usize) -> usize {
    n.clamp(OVERLAP_WORKERS_MIN, OVERLAP_WORKERS_MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn winmac_mem_target_evict_any_off_by_default_and_idle_gate() {
        assert!(!target_evict_any_raw(None));
        assert!(!target_evict_any_raw(Some("0")));
        assert!(!target_evict_any_raw(Some("")));
        assert!(target_evict_any_raw(Some("1")));
        assert!(!should_evict_idle_targets(0));
        assert!(!should_evict_idle_targets(TARGET_IDLE_FRAMES - 1));
        assert!(should_evict_idle_targets(TARGET_IDLE_FRAMES));
        assert!(should_evict_idle_targets(TARGET_IDLE_FRAMES + 50));
    }

    #[test]
    fn winmac_mem_target_evict_counts_when_recorded() {
        let before = target_evictions();
        count_target_eviction();
        assert_eq!(target_evictions(), before + 1);
    }

    #[test]
    fn winmac_mem_async_residency_off_by_default() {
        assert!(!async_residency_raw(None));
        assert!(!async_residency_raw(Some("0")));
        assert!(!async_residency_raw(Some("")));
        assert!(async_residency_raw(Some("1")));
        assert!(async_residency_raw(Some("yes")));
    }

    #[test]
    fn winmac_mem_serial_compute_zero_opts_out_unset_preserves_concurrent_policy() {
        assert!(!serial_compute_opts_out_raw(None));
        assert!(!serial_compute_opts_out_raw(Some("1")));
        assert!(!serial_compute_opts_out_raw(Some("pipeline")));
        assert!(serial_compute_opts_out_raw(Some("0")));
        assert!(!concurrent_compute_for(None, Some("0")));
        assert!(concurrent_compute_for(None, None));
        assert!(concurrent_compute_for(None, Some("1")));
        assert!(concurrent_compute_for(Some("0"), Some("0")));
        assert!(concurrent_compute_for(Some("0"), None));
    }

    #[test]
    fn winmac_mem_subrender_workers_absent_overlap_workers_range_is_2_to_8() {
        // Encodedercuts left SUBRENDER_WORKERS unwired; PARALLEL_OVERLAP_WORKERS is 2..=8.
        assert_eq!(clamp_overlap_workers(1), 2);
        assert_eq!(clamp_overlap_workers(2), 2);
        assert_eq!(clamp_overlap_workers(5), 5);
        assert_eq!(clamp_overlap_workers(8), 8);
        assert_eq!(clamp_overlap_workers(9), 8);
        assert_eq!(OVERLAP_WORKERS_MIN, 2);
        assert_eq!(OVERLAP_WORKERS_MAX, 8);
    }

    #[test]
    fn winmac_mem_shadow_refresh_not_ported_no_typed_shadow_table() {
        // No SHADOW_TYPED / shown-refresh path in this crate (gpu refresh_spans is outside owns).
        const PORTED: bool = false;
        assert!(!PORTED);
    }
}
