//! Per-title-fence completed-value cells, outside the title lock.
//!
//! The Metal backend raises each fence's `Arc<AtomicU64>` when the GPU (or a CPU signal / recovery)
//! completes it. Pollers (`fence_wait`, the refresh loop) load those cells without taking
//! `glue::TITLE`, so they no longer contend with recording.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

static CELLS: OnceLock<Mutex<HashMap<usize, Arc<AtomicU64>>>> = OnceLock::new();
/// Whether any title queue holds work: `fence_wait` / refresh take the title lock to `pump` only then.
static HELD: AtomicBool = AtomicBool::new(false);
/// Whether GPU-written textures await copy-back: refresh takes the lock for `copy_back` only then.
static BACK: AtomicBool = AtomicBool::new(false);

fn cells() -> std::sync::MutexGuard<'static, HashMap<usize, Arc<AtomicU64>>> {
    CELLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Remembers the backend cell for title fence `key` (its object address).
pub(crate) fn remember(key: usize, cell: Arc<AtomicU64>) {
    cells().insert(key, cell);
}

/// Drops the cell for a released title fence.
pub(crate) fn forget(key: usize) {
    cells().remove(&key);
}

/// The cell for `key`, if the host has made a backend fence for it.
pub(crate) fn get(key: usize) -> Option<Arc<AtomicU64>> {
    cells().get(&key).cloned()
}

/// Every remembered fence and its cell (for the refresh loop's lock-free raises).
pub(crate) fn all() -> Vec<(usize, Arc<AtomicU64>)> {
    cells().iter().map(|(&k, c)| (k, c.clone())).collect()
}

pub(crate) fn set_held(held: bool) {
    HELD.store(held, Ordering::Release);
}

pub(crate) fn held() -> bool {
    HELD.load(Ordering::Acquire)
}

pub(crate) fn set_back_pending(pending: bool) {
    BACK.store(pending, Ordering::Release);
}

pub(crate) fn back_pending() -> bool {
    BACK.load(Ordering::Acquire)
}
