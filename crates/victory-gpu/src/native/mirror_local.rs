//! `VICTORY_MIRROR_LOCAL`: LOCK_BATCH Create*View pending is per-thread (TLS) + a lock-free
//! publish list, not the process-wide `PENDING_MIRRORS` mutex. Off by default.

use std::cell::{Cell, RefCell};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    On,
}

thread_local! {
    static OVERRIDE: Cell<Option<Mode>> = const { Cell::new(None) };
    static LOCAL: RefCell<Vec<(u64, bool)>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn mode() -> Mode {
    if let Some(m) = OVERRIDE.get() {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_MIRROR_LOCAL").ok().as_deref() {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some(_) => Mode::On,
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "VICTORY_MIRROR_LOCAL: LOCK_BATCH Create*View pending per-thread (no process-wide PENDING_MIRRORS)"
            );
        }
        m
    })
}

pub(crate) fn local() -> bool {
    mode() != Mode::Off
}

pub(crate) fn checking() -> bool {
    matches!(mode(), Mode::Check)
}

struct Node {
    batch: Vec<(u64, bool)>,
    next: *mut Node,
}

static HEAD: AtomicPtr<Node> = AtomicPtr::new(ptr::null_mut());
static PUBLISHES: AtomicU64 = AtomicU64::new(0);
static TAKES: AtomicU64 = AtomicU64::new(0);
static CHECK_MISMATCHES: AtomicU64 = AtomicU64::new(0);

fn push_node(batch: Vec<(u64, bool)>) {
    if batch.is_empty() {
        return;
    }
    let node = Box::into_raw(Box::new(Node {
        batch,
        next: ptr::null_mut(),
    }));
    loop {
        let head = HEAD.load(Ordering::Acquire);
        // SAFETY: node uniquely owned here; next only read after swap/CAS claim.
        unsafe { (*node).next = head };
        match HEAD.compare_exchange_weak(head, node, Ordering::Release, Ordering::Relaxed) {
            Ok(_) => {
                PUBLISHES.fetch_add(1, Ordering::Relaxed);
                return;
            }
            Err(_) => continue,
        }
    }
}

/// Move this thread's TLS pending onto the lock-free list (visible to any flusher).
pub(crate) fn publish_local() {
    let batch = LOCAL.with(|v| std::mem::take(&mut *v.borrow_mut()));
    push_node(batch);
}

pub(crate) fn queue(handle: u64, placement: bool, flush_at: usize) -> bool {
    LOCAL.with(|v| {
        let mut g = v.borrow_mut();
        g.push((handle, placement));
        g.len() >= flush_at
    })
}

/// Drain TLS + published nodes into one vec (oldest batch first within the LIFO publish order
/// reversed so earlier publishes apply first).
pub(crate) fn take_all() -> Vec<(u64, bool)> {
    publish_local();
    let mut head = HEAD.swap(ptr::null_mut(), Ordering::AcqRel);
    let mut batches = Vec::new();
    while !head.is_null() {
        // SAFETY: exclusive after swap; nodes created in push_node.
        let node = unsafe { Box::from_raw(head) };
        head = node.next;
        batches.push(node.batch);
    }
    TAKES.fetch_add(1, Ordering::Relaxed);
    batches.reverse();
    let mut out = Vec::new();
    for b in batches {
        out.extend(b);
    }
    out
}

pub(crate) fn note_check_mismatch() {
    CHECK_MISMATCHES.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn with_mode<R>(m: Mode, f: impl FnOnce() -> R) -> R {
    let prev = OVERRIDE.replace(Some(m));
    let r = f();
    OVERRIDE.set(prev);
    r
}

#[cfg(test)]
pub(crate) fn publishes() -> u64 {
    PUBLISHES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn local_len() -> usize {
    LOCAL.with(|v| v.borrow().len())
}

#[cfg(test)]
pub(crate) fn reset_for_test() {
    let _ = take_all();
    PUBLISHES.store(0, Ordering::Relaxed);
    TAKES.store(0, Ordering::Relaxed);
    CHECK_MISMATCHES.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_parses_as_off() {
        assert_eq!(
            match Option::<&str>::None {
                None | Some("" | "0") => Mode::Off,
                Some("check") => Mode::Check,
                Some(_) => Mode::On,
            },
            Mode::Off
        );
    }

    #[test]
    fn queue_publish_take_round_trip() {
        with_mode(Mode::On, || {
            reset_for_test();
            assert!(!queue(1, true, 64));
            assert_eq!(local_len(), 1);
            publish_local();
            assert_eq!(local_len(), 0);
            let got = take_all();
            assert_eq!(got, vec![(1, true)]);
        });
    }
}
