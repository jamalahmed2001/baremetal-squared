//! `VICTORY_CHANGE_PROPORTIONAL` / `VICTORY_PERSISTENT_DESC`: remirror scaled to pages the title
//! wrote. Both off by default. See `reports/change-proportional.md`, `reports/arm-store-hook.md`,
//! `reports/persistent-desc.md`.

use std::sync::{Mutex, OnceLock};

/// Whether `VICTORY_CHANGE_PROPORTIONAL` is set (any value).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CHANGE_PROPORTIONAL").is_some())
}

/// Whether `VICTORY_PERSISTENT_DESC` is set: keep host heap entries and remirror dirty ranges only.
pub(crate) fn persistent_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PERSISTENT_DESC").is_some())
}

/// Heap dirty tracking / arming for either descriptor flag.
pub(crate) fn descriptor_signal() -> bool {
    enabled() || persistent_enabled()
}

/// Whether texture staging may be write-watched and skipped when clean.
///
/// Requires CHANGE_PROPORTIONAL and aarch64: under Rosetta (x86_64 host) masked-store straddles hang
/// (issue #1); on arm64 native + lift, faults resume and textures are safe to arm.
pub(crate) fn textures_ok() -> bool {
    enabled() && cfg!(target_arch = "aarch64")
}

/// Texture keys whose staging ranges were included in the last [`arm`] call (heaps may have
/// taken slots first; keys left out are fully dirty next sync).
static ARMED_TEXTURES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Heap record ranges actually published to the watch (unarmed heaps stay fully dirty).
static ARMED_HEAPS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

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

/// Inclusive-exclusive index ranges in `at..end` whose records overlap `dirty` page bases.
///
/// `dirty` must be sorted ascending. Empty `dirty` → no ranges (visit nothing). Used by
/// `VICTORY_PERSISTENT_DESC` so remirror does not walk clean pages when deps still match.
pub(crate) fn dirty_index_ranges(
    at: usize,
    end: usize,
    heap_start: u64,
    step: usize,
    page: usize,
    dirty: &[usize],
) -> Vec<(usize, usize)> {
    if at >= end || step == 0 || page == 0 || dirty.is_empty() {
        return Vec::new();
    }
    let start = heap_start as usize;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for &pg in dirty {
        let page_end = pg.saturating_add(page);
        if page_end <= start {
            continue;
        }
        let i_lo = if pg < start.saturating_add(step) {
            0
        } else {
            (pg - start) / step
        };
        let i_hi = (page_end - start).div_ceil(step);
        let lo = i_lo.max(at);
        let hi = i_hi.min(end);
        if lo >= hi {
            continue;
        }
        if let Some(last) = ranges.last_mut() {
            if lo <= last.1 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        ranges.push((lo, hi));
    }
    ranges
}

/// Sorted unique page bases from the platform dirty table (most-first order → address order).
#[cfg(target_os = "macos")]
pub(crate) fn sorted_dirty_pages() -> Vec<usize> {
    let (pages, _) = victory_platform::watch::dirty_pages();
    let mut out: Vec<usize> = pages.into_iter().map(|(p, _)| p as usize).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Whether remirror may visit only dirty index ranges for a table whose persistent deps still match.
#[cfg(target_os = "macos")]
pub(crate) fn dirty_only_ok() -> bool {
    persistent_enabled()
        && victory_platform::watch::armed()
        && !victory_platform::watch::dirty_overflowed()
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn dirty_only_ok() -> bool {
    false
}

/// Whether heap `[start, end)` was in the last armed range set (exact start match from [`arm`]).
pub(crate) fn heap_armed(start: usize, end: usize) -> bool {
    let armed = ARMED_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    armed.binary_search_by_key(&start, |&(s, _)| s).is_ok_and(|i| armed[i].1 == end)
}

/// Whether a descriptor handle lies in an armed heap range. Unarmed → must full-check.
pub(crate) fn record_heap_armed(handle: usize) -> bool {
    let armed = ARMED_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    match armed.binary_search_by_key(&handle, |&(s, _)| s) {
        Ok(_) => true,
        Err(0) => false,
        Err(i) => {
            let (s, e) = armed[i - 1];
            handle >= s && handle < e
        }
    }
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

/// Bound texture bytes that a **key-level** dirty oracle would read: each range is read whole if
/// any of its pages is in `dirty`, else skipped. Models the shipped arm64 skip (not page-level
/// partial reads).
pub(crate) fn texture_bytes_key_level(
    ranges: &[(usize, usize)],
    page: usize,
    dirty: &[usize],
    require_dirty: bool,
) -> u64 {
    if !require_dirty {
        return ranges.iter().map(|&(s, e)| e.saturating_sub(s) as u64).sum();
    }
    ranges
        .iter()
        .map(|&(start, end)| {
            if end <= start {
                return 0;
            }
            if range_has_dirty_page(start, end, page, dirty) {
                (end - start) as u64
            } else {
                0
            }
        })
        .sum()
}

fn range_has_dirty_page(start: usize, end: usize, page: usize, dirty: &[usize]) -> bool {
    if dirty.is_empty() || end <= start || page == 0 {
        return false;
    }
    // O(log D): first dirty page base ≥ the range's first page overlaps iff it is still < end.
    let first = start & !(page - 1);
    let i = dirty.partition_point(|&p| p < first);
    i < dirty.len() && dirty[i] < end
}

/// One-shot snapshot for texture skip decisions in a single sync/submit.
///
/// Built once per submission: armed keys + sorted dirty page bases. Empty dirty ⇒ every armed
/// texture may skip without a page walk. Unarmed keys and overflow/never-armed never skip.
#[derive(Clone, Debug)]
pub(crate) struct TextureSkip {
    armed_keys: Vec<usize>,
    dirty: Vec<usize>,
    page: usize,
    ok: bool,
}

impl TextureSkip {
    /// Capture armed texture keys and the platform dirty table (macOS). Off / unarmed → never skip.
    #[cfg(target_os = "macos")]
    pub(crate) fn capture() -> Self {
        if !textures_ok() {
            return Self::inert();
        }
        if !victory_platform::watch::armed() || victory_platform::watch::dirty_overflowed() {
            return Self::inert();
        }
        let armed_keys = ARMED_TEXTURES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let dirty = sorted_dirty_pages();
        Self {
            armed_keys,
            dirty,
            page: victory_platform::mem::page_size(),
            ok: true,
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn capture() -> Self {
        Self::inert()
    }

    fn inert() -> Self {
        Self {
            armed_keys: Vec::new(),
            dirty: Vec::new(),
            page: 0,
            ok: false,
        }
    }

    /// Test helper: build a skip oracle from known armed keys + dirty pages.
    #[cfg(test)]
    pub(crate) fn from_parts(armed_keys: Vec<usize>, dirty: Vec<usize>, page: usize) -> Self {
        let mut armed_keys = armed_keys;
        armed_keys.sort_unstable();
        armed_keys.dedup();
        let mut dirty = dirty;
        dirty.sort_unstable();
        dirty.dedup();
        Self {
            armed_keys,
            dirty,
            page,
            ok: true,
        }
    }

    /// Whether an already-uploaded texture may be left alone this submission.
    /// False when inert, unarmed, or a staging page is dirty. Empty dirty + armed → skip, no walk.
    pub(crate) fn skip_clean(&self, key: usize, base: usize, size: usize) -> bool {
        if !self.ok {
            return false;
        }
        if self.armed_keys.binary_search(&key).is_err() {
            return false;
        }
        if size == 0 {
            return true;
        }
        if self.dirty.is_empty() {
            return true;
        }
        !range_has_dirty_page(base, base.saturating_add(size), self.page, &self.dirty)
    }
}

/// Keep this key in the sync set? Unloaded / confirmed-content changes never skip; else ask `skip`.
pub(crate) fn keep_texture_key(
    key: usize,
    unloaded: bool,
    confirmed: bool,
    skip: &TextureSkip,
    base: usize,
    size: usize,
) -> bool {
    unloaded || confirmed || !skip.skip_clean(key, base, size)
}

/// Whether remirror may skip a record at `handle` because its page is clean.
///
/// False (must check) when both descriptor flags are off, the watch was never armed, the dirty
/// table overflowed, or the page faulted. The caller still checks never-mirrored entries.
#[cfg(target_os = "macos")]
pub(crate) fn skip_clean_record(handle: u64, step: usize) -> bool {
    if !descriptor_signal() {
        return false;
    }
    if !victory_platform::watch::armed() || victory_platform::watch::dirty_overflowed() {
        return false;
    }
    let start = handle as usize;
    // Unwatched heap ⇒ fully dirty (never assume clean).
    if !record_heap_armed(start) {
        return false;
    }
    let page = victory_platform::mem::page_size();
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

/// Whether texture sync may skip an already-uploaded texture: armed, no dirty page in staging.
///
/// Prefer [`TextureSkip::capture`] + [`TextureSkip::skip_clean`] once per submission (one lock, one
/// dirty snapshot, empty-dirty early-out). This one-shot form is for tests and rare call sites.
#[cfg(target_os = "macos")]
pub(crate) fn skip_clean_texture(key: usize, base: usize, size: usize) -> bool {
    TextureSkip::capture().skip_clean(key, base, size)
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn skip_clean_texture(_key: usize, _base: usize, _size: usize) -> bool {
    false
}

/// Arm heaps then as many texture staging ranges as fit in the platform watch's range table.
/// Records which texture keys were included; keys left out are fully dirty next sync.
///
/// `textures` is `(key, start, end)` with `end` exclusive. Call when [`descriptor_signal`].
#[cfg(target_os = "macos")]
pub(crate) fn arm(heaps: &[(usize, usize)], textures: &[(usize, usize, usize)]) {
    let cap = victory_platform::watch::RANGES;
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(cap);
    let mut armed_heaps: Vec<(usize, usize)> = Vec::new();
    let mut armed_keys: Vec<usize> = Vec::new();
    for &r in heaps {
        if ranges.len() >= cap {
            break;
        }
        // Skip unmapped / NO_ACCESS spans: watch would refuse them; treat as fully dirty.
        if !victory_platform::watch::range_armable(r.0, r.1) {
            continue;
        }
        ranges.push(r);
        armed_heaps.push(r);
    }
    if textures_ok() {
        for &(key, start, end) in textures {
            if ranges.len() >= cap {
                break;
            }
            if end <= start || !victory_platform::watch::range_armable(start, end) {
                continue;
            }
            ranges.push((start, end));
            armed_keys.push(key);
        }
    }
    armed_heaps.sort_unstable_by_key(|&(s, _)| s);
    armed_heaps.dedup_by_key(|r| r.0);
    *ARMED_HEAPS.lock().unwrap_or_else(|e| e.into_inner()) = armed_heaps;
    armed_keys.sort_unstable();
    armed_keys.dedup();
    *ARMED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()) = armed_keys;
    // On aarch64 with the lift store hook registered, arm without mprotect (reports/arm-store-hook.md).
    #[cfg(target_arch = "aarch64")]
    victory_platform::watch::prefer_store_hook(victory_platform::watch::store_hook_available());
    #[cfg(not(target_arch = "aarch64"))]
    victory_platform::watch::prefer_store_hook(false);
    victory_platform::watch::watch(&ranges);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_index_ranges_cover_only_overlapping_records_and_merge() {
        let page = 4096usize;
        let step = 32usize;
        let start = 0x10_0000u64;
        // Two pages bound (256 records); only the first page dirty → indices 0..128.
        let dirty = [0x10_0000usize];
        let ranges = dirty_index_ranges(0, 256, start, step, page, &dirty);
        assert_eq!(ranges, vec![(0, 128)]);
        let visited: usize = ranges.iter().map(|&(a, b)| b - a).sum();
        assert_eq!(visited, 128);
        // Empty dirty → visit nothing (persistent leave-alone).
        assert!(dirty_index_ranges(0, 256, start, step, page, &[]).is_empty());
        // Adjacent dirty pages merge.
        let both = [0x10_0000usize, 0x10_1000];
        assert_eq!(dirty_index_ranges(0, 256, start, step, page, &both), vec![(0, 256)]);
        // Bound span clips the page.
        assert_eq!(dirty_index_ranges(100, 120, start, step, page, &dirty), vec![(100, 120)]);
        // Offline ceiling vs full bound (arm64 16 KiB / ~40k writes).
        let page16 = 16 * 1024;
        let checked_all = 532_000usize;
        let changed_n = 40_000usize;
        let dirty_n = changed_n.div_ceil(page16 / step);
        let dirty16: Vec<usize> = (0..dirty_n).map(|i| start as usize + i * page16).collect();
        let only = dirty_index_ranges(0, checked_all, start, step, page16, &dirty16);
        let visited16: usize = only.iter().map(|&(a, b)| b - a).sum();
        assert!(visited16 < checked_all);
        assert!(visited16 >= changed_n);
        println!(
            "persistent-desc offline: indices {checked_all} → {visited16} (dirty pages {dirty_n})"
        );
    }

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
        // Key-level: two textures touched → two full 64 KiB reads.
        let key = texture_bytes_key_level(&ranges, page, &dirty, true);
        assert_eq!(key, 2 * 64 * 1024);
        assert!(key > only, "key-level reads whole textures; page-level is the ceiling");
        println!(
            "change-proportional texture model: bound {all} B, page-dirty {only} B, key-dirty {key} B, page saved {saved} B ({:.1}%)",
            100.0 * saved as f64 / all as f64
        );
    }

    #[test]
    fn arm64_page_descriptor_and_texture_work_falls_to_dirty_only() {
        // Native arm64 page: 16 KiB. 32-byte records → 512 / page.
        let page = 16 * 1024;
        let step = 32;
        let start = 0x10_0000u64;
        let end = 1024; // two pages
        let dirty = [0x10_0000usize];
        let changed: Vec<usize> = (0..20).collect();
        let all = descriptor_work(0, end, start, step, page, &[], &changed, false);
        let only = descriptor_work(0, end, start, step, page, &dirty, &changed, true);
        assert_eq!(all.records_checked, 1024);
        assert_eq!(only.records_checked, 512);
        assert_eq!(only.records_mirrored, 20);
        assert!(only.records_checked < all.records_checked);

        let ranges = [
            (0x20_0000, 0x20_0000 + 256 * 1024),
            (0x30_0000, 0x30_0000 + 256 * 1024),
            (0x40_0000, 0x40_0000 + 256 * 1024),
        ];
        // One dirty page in the first texture only.
        let dirty = [0x20_0000usize];
        let all_b = texture_bytes(&ranges, page, &[], false);
        let page_b = texture_bytes(&ranges, page, &dirty, true);
        let key_b = texture_bytes_key_level(&ranges, page, &dirty, true);
        assert_eq!(all_b, 3 * 256 * 1024);
        assert_eq!(page_b, page as u64);
        assert_eq!(key_b, 256 * 1024);
        assert!(page_b < key_b && key_b < all_b);
        println!(
            "arm64 16 KiB model: descriptors {} → {}; textures bound {all_b} → key {key_b} → page {page_b}",
            all.records_checked, only.records_checked
        );
    }

    #[test]
    fn unwatched_texture_is_not_skipped_in_key_level_model() {
        // require_dirty with empty dirty ⇒ 0 bytes (all clean). The runtime path must not use
        // that for unwatched keys: skip_clean_texture returns false when the key was not armed.
        let page = 16 * 1024;
        let ranges = [(0x50_0000, 0x50_0000 + page)];
        assert_eq!(texture_bytes_key_level(&ranges, page, &[], true), 0);
        assert_eq!(texture_bytes_key_level(&ranges, page, &[], false), page as u64);
    }

    #[test]
    fn unarmed_heap_never_skips_and_heap_armed_matches_arm_list() {
        // Simulate arm's bookkeeping without touching the platform watch.
        *ARMED_HEAPS.lock().unwrap() = vec![(0x10_0000, 0x10_0000 + 256 * 32)];
        assert!(heap_armed(0x10_0000, 0x10_0000 + 256 * 32));
        assert!(record_heap_armed(0x10_0000 + 64));
        assert!(!record_heap_armed(0x20_0000), "other heap unarmed");
        assert!(!heap_armed(0x20_0000, 0x20_1000));
        *ARMED_HEAPS.lock().unwrap() = Vec::new();
    }

    #[test]
    fn texture_skip_empty_dirty_skips_armed_without_page_walk() {
        let page = 16 * 1024;
        let skip = TextureSkip::from_parts(vec![10, 20], vec![], page);
        // Armed + empty dirty → skip (no per-page probe).
        assert!(skip.skip_clean(10, 0x20_0000, 256 * page));
        assert!(skip.skip_clean(20, 0x30_0000, page));
        // Unarmed → must read.
        assert!(!skip.skip_clean(99, 0x20_0000, page));
    }

    #[test]
    fn texture_skip_dirty_page_forces_read_only_for_overlapping_key() {
        let page = 16 * 1024;
        let dirty = vec![0x20_0000 + 3 * page];
        let skip = TextureSkip::from_parts(vec![1, 2], dirty, page);
        assert!(!skip.skip_clean(1, 0x20_0000, 8 * page), "staging overlaps dirty page");
        assert!(skip.skip_clean(2, 0x40_0000, 8 * page), "other armed texture stays clean");
        // Range before the dirty page only.
        assert!(skip.skip_clean(1, 0x20_0000, 2 * page));
    }

    #[test]
    fn range_has_dirty_page_is_log_in_dirty_count() {
        let page = 4096usize;
        let dirty: Vec<usize> = (0..100).map(|i| 0x1000_0000 + i * page).collect();
        assert!(range_has_dirty_page(0x1000_0000 + 50 * page, 0x1000_0000 + 51 * page, page, &dirty));
        assert!(!range_has_dirty_page(0x2000_0000, 0x2000_0000 + page, page, &dirty));
        assert!(!range_has_dirty_page(0x1000_0000, 0x1000_0000 + page, page, &[]));
    }

    #[test]
    fn confirmed_content_change_is_never_skipped_when_pages_look_clean() {
        let page = 16 * 1024;
        let skip = TextureSkip::from_parts(vec![7], vec![], page);
        assert!(skip.skip_clean(7, 0x20_0000, page), "oracle alone would skip");
        assert!(
            keep_texture_key(7, false, true, &skip, 0x20_0000, page),
            "probe/scanner-confirmed write must still sync"
        );
        assert!(
            !keep_texture_key(7, false, false, &skip, 0x20_0000, page),
            "whole-verify-only may skip when pages are clean"
        );
        assert!(keep_texture_key(7, true, false, &skip, 0x20_0000, page));
    }

    #[test]
    fn key_level_unarmed_range_reads_full_when_not_requiring_dirty() {
        // Fail-toward-full-read: without a dirty oracle (`require_dirty` false) every bound
        // byte is read; with an empty dirty set and require_dirty, nothing is (armed clean).
        let page = 16 * 1024;
        let ranges = [(0x60_0000, 0x60_0000 + 2 * page), (0x70_0000, 0x70_0000 + page)];
        assert_eq!(texture_bytes_key_level(&ranges, page, &[], false), 3 * page as u64);
        assert_eq!(texture_bytes_key_level(&ranges, page, &[], true), 0);
        let dirty = [0x70_0000usize];
        assert_eq!(texture_bytes_key_level(&ranges, page, &dirty, true), page as u64);
    }

    #[test]
    #[ignore = "prints the offline change-proportional ceilings; run --ignored --nocapture"]
    fn change_proportional_offline_measurement() {
        for &(label, page) in &[("rosetta-4KiB", 4096usize), ("arm64-16KiB", 16 * 1024)] {
            let step = 32usize;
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
                "{label} descriptors: checked {} → {}, mirrored {}, bytes {} → {}",
                all.records_checked,
                only.records_checked,
                only.records_mirrored,
                all.bytes_read,
                only.bytes_read
            );
            // Textures: ~110 MiB bound. Page-level: 1/10 pages dirty. Key-level: 1/10 of ten
            // equal textures dirty (same byte ratio when dirtiness is uniform per texture).
            let tex_len = 110 * 1024 * 1024usize;
            let ranges = [(0x2000_0000, 0x2000_0000 + tex_len)];
            let tex_dirty_pages = (tex_len / page) / 10;
            let tex_dirty: Vec<usize> = (0..tex_dirty_pages)
                .map(|i| 0x2000_0000 + i * page)
                .collect();
            let tall = texture_bytes(&ranges, page, &[], false);
            let tony = texture_bytes(&ranges, page, &tex_dirty, true);
            // Ten equal textures; first is fully dirty (its pages all in tex_dirty prefix).
            let per = tex_len / 10;
            let key_ranges: Vec<(usize, usize)> = (0..10)
                .map(|i| {
                    let s = 0x2000_0000 + i * per;
                    (s, s + per)
                })
                .collect();
            // Dirty pages only cover the first texture's span when tex_dirty_pages == pages/10.
            let key_only = texture_bytes_key_level(&key_ranges, page, &tex_dirty, true);
            println!(
                "{label} textures: bytes {tall} → page {tony} ({:.1}%); key-level {key_only} ({:.1}%)",
                100.0 * tony as f64 / tall as f64,
                100.0 * key_only as f64 / tall as f64
            );
            assert!(only.records_checked < all.records_checked);
            assert!(tony < tall);
            assert_eq!(key_only, per as u64);
        }
    }
}
