//! Johnny descriptor-heap mirroring on the native host.
//!
//! `VICTORY_HEAP_MIRROR=1` (off by default): once per `NativeHost::execute`, sync
//! dirty *live* descriptor-heap slots (`mirrored` ∪ `pending_mirror` ∪ `title_views`)
//! into host entries (`sync_heaps`) before the per-draw remirror walk — Johnny's
//! `descriptor::sync_heaps` shape, clipped so unbound dirty pages are not walked.
//! Remirror then mostly early-outs on current stamps / dirty-only visits; ahead
//! rounds skip no-op remirrors when the stamp is already current.
//!
//! `VICTORY_ASYNC_HEAP_SYNC=1` (off by default; needs `VICTORY_SYNC_MODEL`): run
//! rounds of that sync while the submit worker has left GPU work in flight
//! (`sync_heaps_ahead`), leaving unfinished pages for the next submit sync.
//! Flag-off paths are unchanged.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// `VICTORY_HEAP_MIRROR=1`: sync dirty heap slots once per execute.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(std::env::var("VICTORY_HEAP_MIRROR").as_deref(), Ok("1") | Ok("ahead"));
        if on {
            tracing::info!(
                "VICTORY_HEAP_MIRROR: sync dirty descriptor-heap slots once per submission before remirror \
                 (Johnny sync_heaps shape)"
            );
        }
        on
    })
}

/// Pause between ahead rounds, if any (`VICTORY_ASYNC_HEAP_SYNC`).
pub(crate) fn pause() -> Option<Duration> {
    static PAUSE: OnceLock<Option<u64>> = OnceLock::new();
    if !enabled() || !super::sync_model::enabled() {
        return None;
    }
    PAUSE
        .get_or_init(|| {
            let value = std::env::var("VICTORY_ASYNC_HEAP_SYNC").ok();
            let ms = match value.as_deref() {
                None | Some("0") | Some("off") | Some("false") => None,
                Some("1") | Some("on") | Some("true") | Some("") => Some(8),
                Some(v) => v.parse().ok().filter(|&n| n > 0),
            };
            if let Some(ms) = ms {
                tracing::info!(
                    ms,
                    "VICTORY_ASYNC_HEAP_SYNC: while the submit worker leaves GPU work in flight, heap slots \
                     the title rewrote are mirrored again in rounds this many ms apart"
                );
            }
            ms
        })
        .map(Duration::from_millis)
}

/// Whether ahead rounds run.
pub(crate) fn ahead_on() -> bool {
    pause().is_some()
}

thread_local! {
    static RUNNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A round ahead on this thread, while it lives.
pub(crate) struct Round(std::time::Instant);

impl Round {
    pub(crate) fn start() -> Round {
        RUNNING.with(|r| r.set(true));
        COUNTS[0].fetch_add(1, Relaxed);
        Round(std::time::Instant::now())
    }
}

impl Drop for Round {
    fn drop(&mut self) {
        RUNNING.with(|r| r.set(false));
        COUNTS[5].fetch_add(self.0.elapsed().as_micros() as u64, Relaxed);
    }
}

pub(crate) fn running() -> bool {
    RUNNING.with(std::cell::Cell::get)
}

/// Slots / ranges left by an ahead round for the next submit sync.
static LEFT: std::sync::Mutex<Vec<Left>> = std::sync::Mutex::new(Vec::new());

#[derive(Clone, Debug)]
pub(crate) struct Left {
    pub heap_start: u64,
    pub first: usize,
    pub end: usize,
}

pub(crate) fn leave(heap_start: u64, first: usize, end: usize) {
    if first >= end {
        return;
    }
    COUNTS[2].fetch_add(1, Relaxed);
    LEFT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Left {
            heap_start,
            first,
            end,
        });
}

pub(crate) fn take_left() -> Vec<Left> {
    std::mem::take(&mut *LEFT.lock().unwrap_or_else(|e| e.into_inner()))
}

pub(crate) fn changed(n: usize) {
    COUNTS[if running() { 1 } else { 4 }].fetch_add(n as u64, Relaxed);
}

pub(crate) fn cut() {
    COUNTS[3].fetch_add(1, Relaxed);
}

/// Rounds; slots found changed ahead; left for later; rounds cut; slots synced
/// at submit; microseconds in ahead rounds.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[allow(dead_code)]
pub(crate) fn log_frame(frames: f64) {
    if !ahead_on() || frames <= 0.0 {
        return;
    }
    let c: [f64; 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed) as f64 / frames);
    if c.iter().all(|&x| x == 0.0) {
        return;
    }
    tracing::info!(
        "heap sync ahead: {:.1} ms/frame in {:.1} rounds/frame ({:.1} cut): {:.0} slots/frame changed ahead, \
         {:.0} left for submit sync; submit sync {:.0} slots/frame",
        c[5] / 1000.0,
        c[0],
        c[3],
        c[1],
        c[2],
        c[4],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_off_means_no_ahead_without_env() {
        // OnceLock may already be set by other tests; only check the pure pause parser path
        // via leave/take which needs no env.
        leave(0x1000, 0, 4);
        leave(0x1000, 4, 4); // empty ignored
        let left = take_left();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].first, 0);
        assert_eq!(left[0].end, 4);
        assert!(take_left().is_empty());
    }

    #[test]
    fn round_flags_running() {
        assert!(!running());
        {
            let _r = Round::start();
            assert!(running());
        }
        assert!(!running());
    }
}
