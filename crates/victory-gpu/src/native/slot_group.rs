//! One remirror of a heap's bound spans per submission (`VICTORY_SLOT_GROUP=1`, off by default).

use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
}

/// `VICTORY_SLOT_GROUP`: unset or `0` off, else on.
pub(crate) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_SLOT_GROUP").as_deref() {
            Err(_) | Ok("") | Ok("0") => Mode::Off,
            Ok(_) => Mode::On,
        };
        if mode != Mode::Off {
            tracing::info!(
                ?mode,
                "table spans remirrored once per heap per submission (VICTORY_SLOT_GROUP)"
            );
        }
        mode
    })
}

pub(crate) fn enabled() -> bool {
    mode() == Mode::On
}

/// Merge overlapping or adjacent half-open ranges; input need not be sorted.
pub(crate) fn merge_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|(a, b)| a < b);
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable_by_key(|&(a, _)| a);
    let mut out = Vec::with_capacity(ranges.len());
    let (mut lo, mut hi) = ranges[0];
    for &(a, b) in &ranges[1..] {
        if a <= hi {
            hi = hi.max(b);
        } else {
            out.push((lo, hi));
            lo = a;
            hi = b;
        }
    }
    out.push((lo, hi));
    out
}

#[derive(Clone, Copy)]
enum N {
    Heaps,
    Windows,
    Merged,
}

const COUNT: usize = N::Merged as usize + 1;
static C: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

pub(crate) fn took(heaps: usize, windows: usize, merged: usize) {
    C[N::Heaps as usize].fetch_add(heaps as u64, Ordering::Relaxed);
    C[N::Windows as usize].fetch_add(windows as u64, Ordering::Relaxed);
    C[N::Merged as usize].fetch_add(merged as u64, Ordering::Relaxed);
}

pub(crate) fn log(frames: f64) {
    if !enabled() || frames <= 0.0 {
        return;
    }
    let heaps = C[N::Heaps as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let windows = C[N::Windows as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let merged = C[N::Merged as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    if heaps == 0.0 && windows == 0.0 {
        return;
    }
    tracing::info!(
        heaps = format!("{heaps:.1}"),
        windows = format!("{windows:.1}"),
        merged = format!("{merged:.1}"),
        "slot group"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_joins_overlap_and_adjacent() {
        assert_eq!(
            merge_ranges(vec![(0, 16), (16, 32), (100, 116)]),
            vec![(0, 32), (100, 116)]
        );
        assert_eq!(merge_ranges(vec![(10, 20), (0, 12), (18, 25)]), vec![(0, 25)]);
        assert_eq!(merge_ranges(vec![(5, 5), (1, 2)]), vec![(1, 2)]);
        assert!(merge_ranges(vec![]).is_empty());
    }
}
