//! `VICTORY_CHANGE_PROPORTIONAL`: remirror / texture work scaled to pages that changed, not to
//! everything bound. Off by default. See `reports/change-proportional.md`.
//!
//! Descriptor heaps: under the flag the platform write watch records dirty pages; remirror skips
//! clean pages that already have a stamp. Texture pools are not armed under Rosetta here (issue
//! #1); [`texture_bytes`] measures what a correct dirty oracle would read.

use std::sync::OnceLock;

/// Whether `VICTORY_CHANGE_PROPORTIONAL` is set (any value).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CHANGE_PROPORTIONAL").is_some())
}

/// Work a remirror or texture sync would do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Work {
    pub records_checked: u64,
    pub records_mirrored: u64,
    pub bytes_read: u64,
}

/// Records in `at..end` whose pages intersect `dirty` (page bases), and how many of those are in
/// `changed` (indices that need a mirror write). `step` is the descriptor stride; `page` the OS
/// page. With an empty `dirty` and `require_dirty`, every record is skipped (checked = 0).
pub(crate) fn descriptor_work(
    at: usize,
    end: usize,
    start: u64,
    step: usize,
    page: usize,
    dirty: &[usize],
    changed: &[usize],
    require_dirty: bool,
) -> Work {
    let mut work = Work::default();
    for index in at..end {
        let handle = start as usize + index * step;
        if require_dirty && !record_dirty(handle, step, page, dirty) {
            continue;
        }
        work.records_checked += 1;
        work.bytes_read += 12;
        if changed.binary_search(&index).is_ok() {
            work.records_mirrored += 1;
        }
    }
    work
}

fn record_dirty(handle: usize, step: usize, page: usize, dirty: &[usize]) -> bool {
    let last = handle + step.saturating_sub(1);
    let first_page = handle & !(page - 1);
    let last_page = last & !(page - 1);
    dirty.binary_search(&first_page).is_ok()
        || (last_page != first_page && dirty.binary_search(&last_page).is_ok())
}

/// Bytes of `ranges` (`[start, end)` title staging) that overlap `dirty` page bases. With
/// `require_dirty` false, the sum of range lengths (today's whole-buffer path).
pub(crate) fn texture_bytes(
    ranges: &[(usize, usize)],
    page: usize,
    dirty: &[usize],
    require_dirty: bool,
) -> u64 {
    if !require_dirty {
        return ranges.iter().map(|&(s, e)| e.saturating_sub(s) as u64).sum();
    }
    let mut bytes = 0u64;
    for &(start, end) in ranges {
        if end <= start {
            continue;
        }
        let mut at = start & !(page - 1);
        while at < end {
            let next = at.saturating_add(page);
            if dirty.binary_search(&at).is_ok() {
                let lo = start.max(at);
                let hi = end.min(next);
                bytes += hi.saturating_sub(lo) as u64;
            }
            at = next;
        }
    }
    bytes
}

/// Whether remirror may skip a record at `handle` because its page is clean.
///
/// False (must check) when the switch is off, the watch was never armed, the dirty table
/// overflowed, or the page faulted. The caller still checks never-mirrored entries.
#[cfg(target_os = "macos")]
pub(crate) fn skip_clean_record(handle: u64, step: usize) -> bool {
    if !enabled() {
        return false;
    }
    if !victory_platform::watch::armed() || victory_platform::watch::dirty_overflowed() {
        return false;
    }
    let page = victory_platform::mem::page_size();
    let start = handle as usize;
    let last = start + step.saturating_sub(1);
    let first_page = start & !(page - 1);
    let last_page = last & !(page - 1);
    !victory_platform::watch::page_dirty(first_page)
        && (last_page == first_page || !victory_platform::watch::page_dirty(last_page))
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn skip_clean_record(_handle: u64, _step: usize) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_work_falls_from_all_bound_to_dirty_pages() {
        // 4 KiB pages, 32-byte records: 128 records / page. Two pages bound, one dirty.
        let page = 4096;
        let step = 32;
        let start = 0x10_0000u64;
        let at = 0;
        let end = 256; // two pages
        let dirty = [0x10_0000usize]; // first page only
        let changed: Vec<usize> = (0..10).collect(); // ten records rewritten on the dirty page
        let all = descriptor_work(at, end, start, step, page, &[], &changed, false);
        let only = descriptor_work(at, end, start, step, page, &dirty, &changed, true);
        assert_eq!(all.records_checked, 256);
        assert_eq!(all.records_mirrored, 10);
        assert_eq!(all.bytes_read, 256 * 12);
        assert_eq!(only.records_checked, 128, "one dirty page of records");
        assert_eq!(only.records_mirrored, 10);
        assert_eq!(only.bytes_read, 128 * 12);
        assert!(only.records_checked < all.records_checked);
        assert!(only.bytes_read < all.bytes_read);
    }

    #[test]
    fn texture_bytes_fall_from_all_bound_to_dirty_pages() {
        let page = 4096;
        // Three textures, 64 KiB each (16 pages): ~192 KiB bound; two pages dirty.
        let ranges = [
            (0x20_0000, 0x20_0000 + 64 * 1024),
            (0x30_0000, 0x30_0000 + 64 * 1024),
            (0x40_0000, 0x40_0000 + 64 * 1024),
        ];
        let dirty = [0x20_0000usize, 0x30_1000];
        let all = texture_bytes(&ranges, page, &[], false);
        let only = texture_bytes(&ranges, page, &dirty, true);
        assert_eq!(all, 3 * 64 * 1024);
        assert_eq!(only, 2 * page as u64);
        assert!(only < all);
        let saved = all - only;
        assert_eq!(saved, all - 2 * page as u64);
        println!(
            "change-proportional texture model: bound {all} B, dirty {only} B, saved {saved} B ({:.1}%)",
            100.0 * saved as f64 / all as f64
        );
        println!(
            "change-proportional descriptor model: see descriptor_work_falls_from_all_bound_to_dirty_pages"
        );
    }

    #[test]
    #[ignore = "prints the offline change-proportional ceilings; run --ignored --nocapture"]
    fn change_proportional_offline_measurement() {
        let page = 4096usize;
        let step = 32usize;
        // World-like: ~532k entries checked → model as 532_000 / 16 tables worth of 16-entry
        // spans is awkward; use one heap span covering ~532k records and ~40k changed on ~40k/128
        // dirty pages.
        let checked_all = 532_000usize;
        let changed_n = 40_000usize;
        let start = 0x1000_0000u64;
        let dirty_pages = changed_n.div_ceil(page / step);
        let dirty: Vec<usize> = (0..dirty_pages)
            .map(|i| start as usize + i * page)
            .collect();
        let changed: Vec<usize> = (0..changed_n).collect();
        let all = descriptor_work(0, checked_all, start, step, page, &[], &changed, false);
        let only = descriptor_work(0, checked_all, start, step, page, &dirty, &changed, true);
        println!(
            "descriptors: checked {} → {}, mirrored {}, bytes {} → {}",
            all.records_checked,
            only.records_checked,
            only.records_mirrored,
            all.bytes_read,
            only.bytes_read
        );
        // Textures: ~110 MiB bound, ~1/10 of pages dirty (illustrative).
        let tex_len = 110 * 1024 * 1024usize;
        let ranges = [(0x2000_0000, 0x2000_0000 + tex_len)];
        let tex_dirty_pages = (tex_len / page) / 10;
        let tex_dirty: Vec<usize> = (0..tex_dirty_pages)
            .map(|i| 0x2000_0000 + i * page)
            .collect();
        let tall = texture_bytes(&ranges, page, &[], false);
        let tony = texture_bytes(&ranges, page, &tex_dirty, true);
        println!(
            "textures: bytes {tall} → {tony} ({:.1}% of bound)",
            100.0 * tony as f64 / tall as f64
        );
        assert!(only.records_checked < all.records_checked);
        assert!(tony < tall);
    }
}
