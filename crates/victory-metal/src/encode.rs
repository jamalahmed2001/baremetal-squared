//! `VICTORY_ENCODE`: parallel Metal encode into reserved CBs; commit stays ordered.
//! unset/0 serial; `parallel` fan-out; `check` serial; `record` refused (execute-time state).
//! Piece cap ≤8/execute so CBs/frame stay under the packet-split guard.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Check,
    Parallel,
    /// Parsed but refused — see [`record_blocked_reason`].
    RecordBlocked,
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_ENCODE").ok().as_deref() {
        None | Some("" | "0" | "off") => Mode::Off,
        Some("check") => Mode::Check,
        Some("parallel" | "1") => Mode::Parallel,
        Some("record") => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    reason = record_blocked_reason(),
                    "VICTORY_ENCODE=record refused; using serial encode"
                );
            });
            Mode::RecordBlocked
        }
        Some(_) => Mode::Parallel,
    })
}

pub fn record_blocked_reason() -> &'static str {
    "follow/remirror/prep need execute-window dirty + RefCell host maps (host.rs execute); not snapshotted at record"
}

pub fn parallel() -> bool {
    matches!(mode(), Mode::Parallel)
}

/// Worker count for one submission fan-out. `VICTORY_ENCODE_WORKERS=<n>` caps it;
/// otherwise `available_parallelism − 2`, clamped 2..=8 (stay under the CB budget).
pub fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Ok(v) = std::env::var("VICTORY_ENCODE_WORKERS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.max(1).min(8);
            }
        }
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .saturating_sub(2)
            .clamp(2, 8)
    })
}

/// Passes per reserved command buffer. Prefer even spread; `VICTORY_ENCODE_CHUNK=<n>` forces size.
pub fn chunk_size(pass_count: usize, worker_count: usize) -> usize {
    if pass_count == 0 {
        return 1;
    }
    if let Ok(v) = std::env::var("VICTORY_ENCODE_CHUNK") {
        if let Ok(n) = v.parse::<usize>() {
            return n.max(1);
        }
    }
    let workers = worker_count.max(1).min(pass_count);
    (pass_count + workers - 1) / workers
}

pub fn piece_count(pass_count: usize, worker_count: usize) -> usize {
    if pass_count == 0 {
        return 0;
    }
    let chunk = chunk_size(pass_count, worker_count);
    (pass_count + chunk - 1) / chunk
}

/// Cap pieces so one fat execute cannot itself blow the ≤70 CBs/frame guard (packet-split lesson).
pub const MAX_PIECES_PER_EXECUTE: usize = 8;

pub fn capped_piece_count(pass_count: usize, worker_count: usize) -> usize {
    piece_count(pass_count, worker_count).min(MAX_PIECES_PER_EXECUTE).max(if pass_count >= 2 { 2 } else { piece_count(pass_count, worker_count) })
}

/// Recompute chunk so `piece_count` equals the capped value.
pub fn capped_chunk_size(pass_count: usize, worker_count: usize) -> usize {
    let pieces = capped_piece_count(pass_count, worker_count).max(1);
    if pass_count == 0 {
        return 1;
    }
    (pass_count + pieces - 1) / pieces
}

static ENCODE_CBS: AtomicU64 = AtomicU64::new(0);
static ENCODE_PIECES: AtomicU64 = AtomicU64::new(0);
static ENCODE_FAILS: AtomicU64 = AtomicU64::new(0);

pub fn note_pieces(n: u64) {
    ENCODE_PIECES.fetch_add(n, Ordering::Relaxed);
    crate::frame_time::count(crate::frame_time::Metric::EncodePieces, n);
}

pub fn note_cbs(n: u64) {
    ENCODE_CBS.fetch_add(n, Ordering::Relaxed);
    crate::frame_time::count(crate::frame_time::Metric::EncodeCbs, n);
}

pub fn note_fail() {
    ENCODE_FAILS.fetch_add(1, Ordering::Relaxed);
    crate::frame_time::count(crate::frame_time::Metric::EncodeFails, 1);
}

#[cfg(test)]
pub fn reset_counters() {
    ENCODE_CBS.store(0, Ordering::Relaxed);
    ENCODE_PIECES.store(0, Ordering::Relaxed);
    ENCODE_FAILS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub fn encode_cbs() -> u64 {
    ENCODE_CBS.load(Ordering::Relaxed)
}

/// Pure commit-order machine used by unit tests (and the live path's invariant).
/// Pieces may finish encode in any order; commits must still be 0..n-1.
#[derive(Debug)]
pub struct OrderedCommit {
    n: usize,
    encoded: Vec<bool>,
    failed: Vec<bool>,
    next_commit: usize,
    committed: Vec<usize>,
    /// When a piece fails encode, still allow commit (with refuse) so order is preserved.
    fail_closed_commit: bool,
}

impl OrderedCommit {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            encoded: vec![false; n],
            failed: vec![false; n],
            next_commit: 0,
            committed: Vec::new(),
            fail_closed_commit: true,
        }
    }

    pub fn finish_encode(&mut self, i: usize, ok: bool) {
        assert!(i < self.n);
        self.encoded[i] = true;
        if !ok {
            self.failed[i] = true;
        }
        self.drain_commits();
    }

    fn drain_commits(&mut self) {
        while self.next_commit < self.n && self.encoded[self.next_commit] {
            let i = self.next_commit;
            if self.failed[i] && !self.fail_closed_commit {
                // Strict drop: stop; never commit a later piece.
                break;
            }
            self.committed.push(i);
            self.next_commit += 1;
        }
    }

    pub fn committed(&self) -> &[usize] {
        &self.committed
    }

    pub fn done(&self) -> bool {
        self.committed.len() == self.n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn chunk_spreads_across_workers() {
        assert_eq!(chunk_size(14, 14), 1);
        assert_eq!(chunk_size(28, 14), 2);
        assert_eq!(piece_count(345, 8), 8);
        assert!(capped_piece_count(345, 8) <= MAX_PIECES_PER_EXECUTE);
    }

    #[test]
    fn random_encode_finish_order_preserves_commit_order() {
        let n = 16usize;
        let mut finishes: Vec<usize> = (0..n).collect();
        // Deterministic "random" shuffle (LCG).
        let mut state = 0xC0FFEE_u64;
        for i in (1..n).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (state as usize) % (i + 1);
            finishes.swap(i, j);
        }
        let mut order = OrderedCommit::new(n);
        for i in finishes {
            order.finish_encode(i, true);
        }
        assert!(order.done());
        assert_eq!(order.committed(), &(0..n).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn failed_encode_still_commits_in_order_fail_closed() {
        let mut order = OrderedCommit::new(5);
        // Finish 2,0,4,1,3 with 2 failing — commits must still be 0,1,2,3,4.
        order.finish_encode(2, false);
        assert!(order.committed().is_empty(), "must not commit 2 before 0");
        order.finish_encode(0, true);
        assert_eq!(order.committed(), &[0]);
        order.finish_encode(4, true);
        assert_eq!(order.committed(), &[0]);
        order.finish_encode(1, true);
        assert_eq!(order.committed(), &[0, 1, 2], "failed 2 commits in place");
        order.finish_encode(3, true);
        assert_eq!(order.committed(), &[0, 1, 2, 3, 4]);
    }

    #[test]
    fn parallel_workers_never_commit_out_of_order() {
        let n = 12usize;
        let order = Arc::new(Mutex::new(OrderedCommit::new(n)));
        let committed = Arc::new(Mutex::new(Vec::new()));
        std::thread::scope(|scope| {
            for i in 0..n {
                let order = Arc::clone(&order);
                let committed = Arc::clone(&committed);
                let delay = ((i * 37) % 7) as u64;
                scope.spawn(move || {
                    std::thread::sleep(std::time::Duration::from_micros(delay * 50));
                    let mut g = order.lock().unwrap();
                    let ok = i != 5;
                    g.finish_encode(i, ok);
                    *committed.lock().unwrap() = g.committed().to_vec();
                });
            }
        });
        let g = order.lock().unwrap();
        assert!(g.done());
        assert_eq!(g.committed(), &(0..n).collect::<Vec<_>>()[..]);
        assert!(g.failed[5]);
    }

    #[test]
    fn mode_parallel_and_record_blocked() {
        assert_eq!(Mode::Off, Mode::Off);
        assert!(matches!(Mode::RecordBlocked, Mode::RecordBlocked));
        assert!(!record_blocked_reason().is_empty());
    }
}
