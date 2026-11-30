//! Completed-value cells outside TITLE; `VICTORY_FENCE_OFFLOCK=1` pollers load them lock-free.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

static CELLS: OnceLock<Mutex<HashMap<usize, Arc<AtomicU64>>>> = OnceLock::new();
/// Whether any title queue holds work: offlock wait/poll take TITLE to `pump` only then.
static HELD: AtomicBool = AtomicBool::new(false);
/// Whether GPU-written textures await copy-back: offlock refresh takes TITLE for `copy_back` then.
static BACK: AtomicBool = AtomicBool::new(false);

fn cells() -> std::sync::MutexGuard<'static, HashMap<usize, Arc<AtomicU64>>> {
    CELLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn remember(key: usize, cell: Arc<AtomicU64>) {
    cells().insert(key, cell);
}

pub(crate) fn forget(key: usize) {
    cells().remove(&key);
}

pub(crate) fn get(key: usize) -> Option<Arc<AtomicU64>> {
    cells().get(&key).cloned()
}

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
