//! Skip / ordering helpers for `BAREMETAL_SYNC_APPLY_FAST` (offline proof).

/// Whether bookkeep should queue a Metal upload for this prepared texture.
/// Fail closed: serial mismatch, kept-from-memory, or same content hash → no upload.
pub fn should_queue_upload(serial_match: bool, kept_from_memory: bool, last_eq_hash: bool) -> bool {
    serial_match && !kept_from_memory && !last_eq_hash
}

/// Bookkeep stamps `uploads` before offlock `replaceRegion`; ordering must stay stamp-then-write.
pub fn stamp_before_upload(uploads_after_bookkeep: u64, uploads_before: u64) -> bool {
    uploads_after_bookkeep == uploads_before.saturating_add(1)
}

/// FAST must stamp every prepared batch in one HoldSync take (not one take per batch).
/// Per-batch takes released TITLE between stamps; REFRESH_DUE pumps on each drop inflated
/// hold_sync and timer_pump together (s329 all-on vs control).
pub fn fast_hold_sync_takes(prepared_batches: usize) -> usize {
    if prepared_batches == 0 {
        0
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skip_unchanged_and_stale_serial_fail_closed() {
        assert!(!should_queue_upload(true, false, true), "same hash skips");
        assert!(!should_queue_upload(false, false, false), "serial mismatch skips");
        assert!(!should_queue_upload(true, true, false), "kept-from-memory skips");
        assert!(should_queue_upload(true, false, false), "changed content queues");
    }

    #[test]
    fn stamp_ordering_requires_bookkeep_before_upload() {
        assert!(stamp_before_upload(1, 0));
        assert!(!stamp_before_upload(0, 0), "upload before stamp is wrong order");
    }

    #[test]
    fn fast_stamps_all_batches_in_one_hold_sync_take() {
        assert_eq!(fast_hold_sync_takes(0), 0);
        assert_eq!(fast_hold_sync_takes(1), 1);
        assert_eq!(fast_hold_sync_takes(17), 1, "world submits ~17; must not be 17 takes");
    }
}
