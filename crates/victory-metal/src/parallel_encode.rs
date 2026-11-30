//! `VICTORY_PARALLEL_ENCODE`: fan-out pass pieces to workers; commit stays ordered. Off by default.

use std::sync::OnceLock;

/// `VICTORY_PARALLEL_ENCODE=1`.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PARALLEL_ENCODE").as_deref() == Ok("1"))
}

/// Worker threads for one submission fan-out. `VICTORY_PARALLEL_ENCODE_WORKERS=<n>` caps it;
/// otherwise `available_parallelism − 2` (leave cores for the title), clamped 2..=14.
pub fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Ok(v) = std::env::var("VICTORY_PARALLEL_ENCODE_WORKERS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.max(1).min(14);
            }
        }
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .saturating_sub(2)
            .clamp(2, 14)
    })
}

/// Passes per command buffer when parallel encode is on. Prefer even spread across workers;
/// `VICTORY_PARALLEL_ENCODE_CHUNK=<n>` forces a fixed piece size (minimum 1).
pub fn chunk_size(pass_count: usize, worker_count: usize) -> usize {
    if pass_count == 0 {
        return 1;
    }
    if let Ok(v) = std::env::var("VICTORY_PARALLEL_ENCODE_CHUNK") {
        if let Ok(n) = v.parse::<usize>() {
            return n.max(1);
        }
    }
    let workers = worker_count.max(1).min(pass_count);
    (pass_count + workers - 1) / workers
}

/// How many pieces a submission of `pass_count` passes becomes.
pub fn piece_count(pass_count: usize, worker_count: usize) -> usize {
    if pass_count == 0 {
        return 0;
    }
    let chunk = chunk_size(pass_count, worker_count);
    (pass_count + chunk - 1) / chunk
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_spreads_across_workers() {
        assert_eq!(chunk_size(14, 14), 1);
        assert_eq!(chunk_size(28, 14), 2);
        assert_eq!(chunk_size(1, 14), 1);
        assert_eq!(piece_count(345, 12), 12);
        assert_eq!(piece_count(0, 12), 0);
    }

    #[test]
    fn piece_ranges_cover_every_pass_in_order() {
        let passes = 21usize;
        let chunk = chunk_size(passes, 8);
        let mut covered = Vec::new();
        let mut start = 0;
        while start < passes {
            let end = (start + chunk).min(passes);
            covered.extend(start..end);
            start = end;
        }
        assert_eq!(covered, (0..passes).collect::<Vec<_>>());
    }
}
