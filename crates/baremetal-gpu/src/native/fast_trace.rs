//! Counters and `verify` reports of the host's fast paths (`BAREMETAL_MEMORY_TABLE_FAST`,
//! `BAREMETAL_TWIN_FAST`, `BAREMETAL_DRAIN_DEFERRED_FAST`), kept out of `host.rs` and `glue.rs`.
#[cfg(target_os = "macos")]
use baremetal_metal::frame_time::{self, Metric};

/// A memory page table built by `BAREMETAL_MEMORY_TABLE_FAST`; `reused`: its words or a retired
/// table's buffer were taken again.
pub(crate) fn memory_table_built(reused: bool) {
    #[cfg(target_os = "macos")]
    frame_time::count(if reused { Metric::MemoryTableFastReused } else { Metric::MemoryTableFastBuilds }, 1);
    #[cfg(not(target_os = "macos"))]
    let _ = reused;
}

/// `BAREMETAL_MEMORY_TABLE_FAST=verify`: whether the fast page table matched the legacy one.
pub(crate) fn memory_table_verified(legacy: &[u32], fast: &[u32]) {
    memory_table_built(false);
    if legacy != fast {
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::MemoryTableFastMismatch, 1);
        tracing::warn!(
            legacy_len = legacy.len(),
            fast_len = fast.len(),
            "BAREMETAL_MEMORY_TABLE_FAST=verify: fast page table disagreed with legacy"
        );
    }
}

/// `BAREMETAL_TWIN_FAST`: a fast twin pass over `cmds` commands.
pub(crate) fn twin_fast_pass(cmds: usize) {
    #[cfg(target_os = "macos")]
    frame_time::count(Metric::TwinFastHits, cmds as u64);
    #[cfg(not(target_os = "macos"))]
    let _ = cmds;
}

/// `BAREMETAL_TWIN_FAST=verify`: the fast twin pass disagreed with the legacy one.
pub(crate) fn twin_fast_mismatch(cmds: usize, same_pre: bool, cut_eq: bool, copies_eq: bool, newer_eq: bool) {
    #[cfg(target_os = "macos")]
    frame_time::count(Metric::TwinFastMismatch, 1);
    tracing::warn!(
        cmds,
        same_pre,
        cut_eq,
        copies_eq,
        newer_eq,
        "BAREMETAL_TWIN_FAST=verify: fast twin pass disagreed with legacy"
    );
}

/// `BAREMETAL_DRAIN_DEFERRED_FAST`: `ops` deferred descriptor ops drained, `skipped` of them
/// superseded by a later op on the same slot.
#[cfg(target_os = "macos")]
pub(crate) fn drain_deferred(ops: usize, skipped: u64) {
    frame_time::count(Metric::DrainDeferredFastOps, ops as u64);
    if skipped != 0 {
        frame_time::count(Metric::DrainDeferredFastSkipped, skipped);
    }
}
