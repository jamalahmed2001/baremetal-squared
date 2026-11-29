//! Host simdgroup vs console wave counts (`reports/gpu-structural-gap.md`).

/// `(host_simdgroups, console_waves)` for one direct dispatch (`wave64` = FSPX flag).
pub fn wave_counts(threads_per_group: usize, groups: usize, wave64: bool) -> (usize, usize) {
    let host = groups.saturating_mul(threads_per_group.div_ceil(32));
    let console_lane = if wave64 { 64 } else { 32 };
    let console = groups.saturating_mul(threads_per_group.div_ceil(console_lane));
    (host, console)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave64_tpg64_is_two_host_simdgroups_per_console_wave() {
        let (host, console) = wave_counts(64, 100, true);
        assert_eq!((host, console), (200, 100));
        assert_eq!(host as f64 / console as f64, 2.0);
    }

    #[test]
    fn wave32_tpg32_matches_one_to_one() {
        let (host, console) = wave_counts(32, 50, false);
        assert_eq!((host, console), (50, 50));
    }

    #[test]
    fn wave32_tpg64_is_still_one_to_one() {
        // Two console wave32s in one group; Metal also launches two simdgroups.
        let (host, console) = wave_counts(64, 10, false);
        assert_eq!((host, console), (20, 20));
    }

    #[test]
    fn wave64_share_of_three_quarters_yields_near_1_6x() {
        // 77% of host_sg at 2× and 23% at 1× → host/console = 1 / (0.77/2 + 0.23) ≈ 1.62.
        let host_w64 = 771_000usize;
        let host_w32 = 229_000usize;
        let console = host_w64 / 2 + host_w32;
        let host = host_w64 + host_w32;
        let ratio = host as f64 / console as f64;
        assert!((ratio - 1.62).abs() < 0.01, "ratio={ratio}");
        // Same identity via wave_counts on equal-sized groups.
        let (h64, c64) = wave_counts(64, host_w64 / 2, true);
        let (h32, c32) = wave_counts(32, host_w32, false);
        assert_eq!(h64 + h32, host);
        assert_eq!(c64 + c32, console);
    }
}
