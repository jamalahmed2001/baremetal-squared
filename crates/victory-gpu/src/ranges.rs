//! Sets of byte ranges, for the memory a submission has brought up to date
//! and what it still has to (`crate::host`'s batch of refreshes).
//!
//! Also: opt-in disjoint refresh sub-intervals for bindless heap buffer views
//! (`VICTORY_DISJOINT_SPANS=1`, off by default). From pragyaangaur/VIctory-macOS
//! #689 (`ranges.rs` coalesce + switch); measured with QUICK_SYNC + CENSUS_FAST
//! as −5.4 % frame on an M5 Pro (`docs/m5-pro.md` there).

/// Maximum gap between adjacent heap buffer views of the same host copy that
/// are coalesced into one refresh sub-interval (256 KiB, 4 × 64 KiB pages).
/// Larger gaps stay disjoint so sparse endpoint views on large buffers never
/// flatten into one envelope across untouched holes.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) const MERGE_GAP_BYTES: u64 = 256 * 1024;

/// Maximum number of disjoint sub-intervals kept per `(host copy, uav)` pair.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) const MAX_INTERVALS_PER_COPY: usize = 16;

/// Parses `VICTORY_DISJOINT_SPANS` (opt-in, off by default; `"1"` keeps >256 KiB
/// gaps disjoint instead of collapsing to a single `(min, max)` envelope).
pub(crate) fn disjoint_spans_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

/// Whether disjoint heap buffer refresh sub-intervals are enabled
/// (`VICTORY_DISJOINT_SPANS=1`, off by default).
#[cfg(windows)]
pub(crate) fn disjoint_spans_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = disjoint_spans_value(std::env::var_os("VICTORY_DISJOINT_SPANS").as_deref());
        if on {
            tracing::info!(
                "disjoint heap buffer refresh spans enabled (VICTORY_DISJOINT_SPANS=1)"
            );
        }
        on
    })
}

/// Coalesces an ascending sequence of half-open `[from, to)` intervals whose
/// gaps are within `gap_threshold`, capping the output to `max_intervals` by
/// merging the smallest adjacent gaps first.
pub(crate) fn coalesce_intervals(
    sorted: impl Iterator<Item = (u64, u64)>,
    gap_threshold: u64,
    max_intervals: usize,
) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (from, to) in sorted {
        if from >= to {
            continue;
        }
        if let Some(last) = out.last_mut()
            && from <= last.1.saturating_add(gap_threshold)
        {
            last.1 = last.1.max(to);
            continue;
        }
        out.push((from, to));
    }
    let cap = max_intervals.max(1);
    while out.len() > cap {
        let mut best_i = 0usize;
        let mut best_gap = u64::MAX;
        for i in 0..out.len() - 1 {
            let gap = out[i + 1].0.saturating_sub(out[i].1);
            if gap < best_gap {
                best_gap = gap;
                best_i = i;
            }
        }
        let next_to = out[best_i + 1].1;
        out[best_i].1 = out[best_i].1.max(next_to);
        out.remove(best_i + 1);
    }
    out
}

/// Byte ranges `[from, to)`, in order and apart: ranges that touch or
/// overlap are one. A few per host copy, so a vector is the cheapest set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ranges(Vec<(usize, usize)>);

impl Ranges {
    /// The ranges, in order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.0.iter().copied()
    }

    /// Adds `[from, to)`, joined with the ranges that overlap it or lie
    /// within `gap` bytes of it (the bytes between are then in the set).
    pub(crate) fn insert(&mut self, from: usize, to: usize, gap: usize) {
        if from >= to {
            return;
        }
        // The ranges to join: those ending within `gap` of `from` on, and
        // starting within `gap` of `to` before.
        let first = self
            .0
            .partition_point(|&(_, e)| e.saturating_add(gap) < from);
        let last = first + self.0[first..].partition_point(|&(s, _)| s <= to.saturating_add(gap));
        if first == last {
            self.0.insert(first, (from, to));
            return;
        }
        self.0[first] = (self.0[first].0.min(from), self.0[last - 1].1.max(to));
        self.0.drain(first + 1..last);
    }

    /// Takes `[from, to)` out (a range around it falls in two).
    pub(crate) fn remove(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let first = self.0.partition_point(|&(_, e)| e <= from);
        let last = first + self.0[first..].partition_point(|&(s, _)| s < to);
        if first == last {
            return;
        }
        let (s, e) = (self.0[first].0, self.0[last - 1].1);
        let left = (s < from).then_some((s, from));
        let right = (to < e).then_some((to, e));
        self.0.splice(first..last, left.into_iter().chain(right));
    }

    /// The parts of `[from, to)` not in the set, in order.
    pub(crate) fn missing(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(s, e) in &self.0[self.0.partition_point(|&(_, e)| e <= from)..] {
            if s >= to {
                break;
            }
            if s > at {
                out.push((at, s));
            }
            at = at.max(e);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(ranges: &[(usize, usize)]) -> Ranges {
        let mut r = Ranges::default();
        for &(a, b) in ranges {
            r.insert(a, b, 0);
        }
        r
    }

    fn all(r: &Ranges) -> Vec<(usize, usize)> {
        r.iter().collect()
    }

    #[test]
    fn ranges_that_touch_or_overlap_are_one() {
        let mut r = set(&[(10, 20), (30, 40)]);
        assert_eq!(all(&r), [(10, 20), (30, 40)]);
        r.insert(20, 30, 0);
        assert_eq!(all(&r), [(10, 40)], "touching both");
        r.insert(5, 12, 0);
        r.insert(38, 50, 0);
        assert_eq!(all(&r), [(5, 50)], "overlapping");
        r.insert(60, 60, 0);
        assert_eq!(all(&r), [(5, 50)], "nothing added");
    }

    #[test]
    fn a_gap_joins_ranges_close_together() {
        let mut r = Ranges::default();
        r.insert(0, 10, 5);
        r.insert(15, 20, 5);
        assert_eq!(
            all(&r),
            [(0, 20)],
            "5 bytes apart, joined with the bytes between"
        );
        r.insert(26, 30, 5);
        assert_eq!(all(&r), [(0, 20), (26, 30)], "6 bytes apart");
        r.insert(22, 24, 5);
        assert_eq!(all(&r), [(0, 30)], "within 5 of both");
        r.insert(usize::MAX - 10, usize::MAX, usize::MAX);
        assert_eq!(all(&r), [(0, usize::MAX)], "no overflow");
    }

    #[test]
    fn removing_cuts_ranges_and_splits_one_it_is_inside() {
        let mut r = set(&[(0, 100)]);
        r.remove(40, 60);
        assert_eq!(all(&r), [(0, 40), (60, 100)], "split");
        r.remove(0, 10);
        r.remove(90, 200);
        assert_eq!(all(&r), [(10, 40), (60, 90)], "ends cut");
        r.remove(30, 70);
        assert_eq!(
            all(&r),
            [(10, 30), (70, 90)],
            "a range across two, and what is between"
        );
        r.remove(0, 1000);
        assert_eq!(all(&r), [], "all of it");
        let mut r = set(&[(0, 10)]);
        r.remove(5, 5);
        r.remove(7, 3);
        assert_eq!(all(&r), [(0, 10)], "nothing taken out");
    }

    #[test]
    fn missing_lists_the_parts_not_in_the_set() {
        let r = set(&[(10, 20), (30, 40)]);
        assert_eq!(r.missing(0, 50), [(0, 10), (20, 30), (40, 50)]);
        assert_eq!(r.missing(12, 18), []);
        assert_eq!(r.missing(15, 35), [(20, 30)]);
        assert_eq!(r.missing(5, 12), [(5, 10)]);
        assert_eq!(r.missing(38, 45), [(40, 45)]);
        assert_eq!(r.missing(50, 60), [(50, 60)]);
        assert_eq!(r.missing(25, 25), []);
        assert_eq!(Ranges::default().missing(3, 9), [(3, 9)]);
    }

    /// Every operation against a bitmap, on a long run of random ones.
    #[test]
    fn disjoint_spans_switch_is_off_unless_exact_one() {
        use std::ffi::OsStr;
        assert!(!disjoint_spans_value(None));
        assert!(!disjoint_spans_value(Some(OsStr::new("0"))));
        assert!(!disjoint_spans_value(Some(OsStr::new("true"))));
        assert!(disjoint_spans_value(Some(OsStr::new("1"))));
    }

    #[test]
    fn coalesce_keeps_wide_gaps_and_caps_interval_count() {
        let far = MERGE_GAP_BYTES + 1_000;
        let out = coalesce_intervals(
            [(0, 10), (20, 30), (far, far + 10)].into_iter(),
            MERGE_GAP_BYTES,
            MAX_INTERVALS_PER_COPY,
        );
        assert_eq!(
            out,
            [(0, 30), (far, far + 10)],
            "20-byte gap joins; gap past MERGE_GAP_BYTES stays"
        );
        let many = (0..32u64).map(|i| (i * 1_000_000, i * 1_000_000 + 10));
        let capped = coalesce_intervals(many, 0, 4);
        assert_eq!(capped.len(), 4);
    }

    #[test]
    fn ranges_match_a_bitmap() {
        const N: usize = 200;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let mut r = Ranges::default();
        let mut bits = [false; N];
        for step in 0..20_000 {
            let (a, b) = (next(N + 1), next(N + 1));
            let (from, to) = (a.min(b), a.max(b));
            match next(4) {
                0 | 1 => {
                    r.insert(from, to, 0);
                    bits[from..to].fill(true);
                }
                2 => {
                    r.remove(from, to);
                    bits[from..to].fill(false);
                }
                _ => {
                    let mut gaps = [false; N];
                    for (s, e) in r.missing(from, to) {
                        assert!(
                            from <= s && s < e && e <= to,
                            "step {step}: a gap inside the question"
                        );
                        gaps[s..e].fill(true);
                    }
                    for i in 0..N {
                        assert_eq!(
                            gaps[i],
                            (from..to).contains(&i) && !bits[i],
                            "step {step}: byte {i}"
                        );
                    }
                }
            }
            let mut rebuilt = [false; N];
            let mut last_end = None;
            for (s, e) in r.iter() {
                assert!(
                    s < e && last_end.is_none_or(|l| l < s),
                    "step {step}: in order, apart, not empty"
                );
                rebuilt[s..e].fill(true);
                last_end = Some(e);
            }
            assert_eq!(rebuilt, bits, "step {step}");
        }
    }
}
