//! Dirty-driven guest range sync for `BAREMETAL_PIPELINE_DIRTY` (s317). Fail closed to a full walk.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const PAGE: u64 = 64 << 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncPlan {
    Full,
    None,
    Ranges(usize),
}

#[derive(Clone, Debug, Default)]
struct State {
    version: u64,
    dirty: BTreeMap<u64, u64>,
    pages: BTreeMap<u64, u64>,
    taken: u64,
    encoding: bool,
    wrote_during_encode: bool,
    doubt: bool,
    /// Set after a full walk or a successful dirty take; until then remirror stays Full.
    armed: bool,
    /// Owned notes landed since arm; empty+armed may skip, empty+!notes stays Full via !armed path.
    noted: bool,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static DIRTY_SYNCED: AtomicU64 = AtomicU64::new(0);
static ENABLED_LOG: AtomicBool = AtomicBool::new(false);

fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| Mutex::new(State::default()))
}

fn lock() -> std::sync::MutexGuard<'static, State> {
    state().lock().unwrap_or_else(|e| e.into_inner())
}

fn page_of(addr: u64) -> u64 {
    addr & !(PAGE - 1)
}

fn pages_covering(addr: u64, len: u64) -> impl Iterator<Item = u64> {
    let end = addr.saturating_add(len.max(1));
    let first = page_of(addr);
    let last = page_of(end.saturating_sub(1));
    (0..=(last - first) / PAGE).map(move |i| first + i * PAGE)
}

fn merge_range(map: &mut BTreeMap<u64, u64>, mut start: u64, mut end: u64) {
    if end <= start {
        return;
    }
    let mut before = map.range(..=start).next_back().map(|(&a, &b)| (a, b));
    if let Some((a, b)) = before {
        if b >= start {
            start = a;
            end = end.max(b);
            map.remove(&a);
        } else {
            before = None;
        }
    }
    let overlap: Vec<u64> = map.range(start..end).map(|(&a, _)| a).collect();
    for a in overlap {
        if let Some(b) = map.remove(&a) {
            end = end.max(b);
        }
    }
    if let Some((&a, &b)) = map.range(end..).next() {
        if a <= end {
            map.remove(&a);
            end = end.max(b);
        }
    }
    let _ = before;
    map.insert(start, end);
}

/// Record a guest write from an owned source (recording, DirectStorage, dirty scan).
pub fn note_write(addr: u64, len: u64) {
    if len == 0 {
        return;
    }
    let end = match addr.checked_add(len) {
        Some(e) => e,
        None => {
            let mut g = lock();
            g.doubt = true;
            g.version = g.version.wrapping_add(1);
            return;
        }
    };
    let mut g = lock();
    if g.encoding {
        g.wrote_during_encode = true;
        g.doubt = true;
    }
    merge_range(&mut g.dirty, addr, end);
    g.noted = true;
    g.version = g.version.wrapping_add(1);
    let ver = g.version;
    for p in pages_covering(addr, len) {
        g.pages.insert(p, ver);
    }
}

/// DirectStorage completion: same owned note path.
pub fn note_direct_storage(addr: u64, len: u64) {
    note_write(addr, len);
}

/// Dirty scan hit (stamp/bytes differ) for a heap entry range.
#[allow(dead_code)]
pub fn note_scan(addr: u64, len: u64) {
    note_write(addr, len);
}

pub fn begin_encode() {
    let mut g = lock();
    g.encoding = true;
    g.wrote_during_encode = false;
}

pub fn end_encode() {
    let mut g = lock();
    g.encoding = false;
}

#[allow(dead_code)]
pub fn global_version() -> u64 {
    lock().version
}

pub fn page_version(addr: u64) -> u64 {
    lock().pages.get(&page_of(addr)).copied().unwrap_or(0)
}

/// Guest tuple for PassPacket: (addr, len, version).
pub fn guest_tuple(addr: u64, len: u64) -> (u64, u64, u64) {
    (addr, len, page_version(addr))
}

/// Validate Pass `guest` versions. Any mismatch or encode-time write → fail closed.
pub fn validate_guest(guest: &[(u64, u64, u64)]) -> bool {
    let g = lock();
    if g.doubt || g.wrote_during_encode {
        return false;
    }
    for &(addr, _len, ver) in guest {
        let now = g.pages.get(&page_of(addr)).copied().unwrap_or(0);
        if now != ver {
            return false;
        }
    }
    true
}

fn plan_from(g: &State) -> SyncPlan {
    if g.doubt || g.wrote_during_encode || !g.armed {
        return SyncPlan::Full;
    }
    if g.dirty.is_empty() {
        return SyncPlan::None;
    }
    SyncPlan::Ranges(g.dirty.len())
}

/// Plan for the next remirror: Full on doubt, None if clean, else dirty range count.
pub fn sync_plan() -> SyncPlan {
    plan_from(&lock())
}

/// Whether handle `addr` (descriptor entry) overlaps any dirty range.
#[allow(dead_code)]
pub fn entry_dirty(addr: u64, step: u64) -> bool {
    let end = addr.saturating_add(step.max(1));
    let g = lock();
    if let Some((&a, &b)) = g.dirty.range(..=addr).next_back() {
        if b > addr {
            return true;
        }
    }
    g.dirty.range(addr..end).next().is_some()
}

/// Indices in `[start, end)` overlapping dirty ranges. `None` = fail closed to full walk.
pub fn dirty_indices(heap_start: u64, step: u64, start: usize, end: usize) -> Option<Vec<usize>> {
    let g = lock();
    if g.doubt || g.wrote_during_encode || !g.armed || !g.noted {
        return None;
    }
    if g.dirty.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for i in start..end {
        let addr = heap_start.saturating_add(i as u64 * step);
        let e = addr.saturating_add(step.max(1));
        let hit = g
            .dirty
            .range(..=addr)
            .next_back()
            .is_some_and(|(_, &b)| b > addr)
            || g.dirty.range(addr..e).next().is_some();
        if hit {
            out.push(i);
        }
    }
    Some(out)
}

/// Consume dirty ranges after a successful dirty sync.
pub fn take_dirty() -> Vec<(u64, u64)> {
    let mut g = lock();
    let ranges: Vec<(u64, u64)> = g.dirty.iter().map(|(&a, &b)| (a, b - a)).collect();
    g.dirty.clear();
    g.doubt = false;
    g.wrote_during_encode = false;
    g.noted = false;
    g.armed = true;
    g.taken = g.version;
    DIRTY_SYNCED.fetch_add(ranges.len() as u64, Ordering::Relaxed);
    ranges
}

pub fn mark_full_fallback() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    let mut g = lock();
    g.doubt = false;
    g.wrote_during_encode = false;
    g.dirty.clear();
    g.noted = false;
    g.armed = true;
    g.taken = g.version;
}

/// Arm after an owned dirty scan so subsequent remirrors may use noted ranges.
pub fn arm_after_scan() {
    let mut g = lock();
    g.armed = true;
}

#[allow(dead_code)]
pub fn fallbacks() -> u64 {
    FALLBACKS.load(Ordering::Relaxed)
}

#[allow(dead_code)]
pub fn dirty_synced() -> u64 {
    DIRTY_SYNCED.load(Ordering::Relaxed)
}

pub fn note_enabled_once() {
    if ENABLED_LOG
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        tracing::info!("BAREMETAL_PIPELINE_DIRTY: dirty-driven guest sync (s317)");
    }
}

/// Pure remirror selection over DescSnap-like records: dirty path vs full walk must agree.
pub fn select_indices_full(n: usize) -> Vec<usize> {
    (0..n).collect()
}

pub fn select_indices_dirty(
    heap_start: u64,
    step: u64,
    n: usize,
    dirty: &[(u64, u64)],
) -> Vec<usize> {
    let mut map = BTreeMap::new();
    for &(a, l) in dirty {
        merge_range(&mut map, a, a.saturating_add(l));
    }
    (0..n)
        .filter(|&i| {
            let addr = heap_start.saturating_add(i as u64 * step);
            let e = addr.saturating_add(step.max(1));
            map.range(..=addr)
                .next_back()
                .is_some_and(|(_, &b)| b > addr)
                || map.range(addr..e).next().is_some()
        })
        .collect()
}

/// Stream hash of which entries a walk would remirror (for capture check).
pub fn remirror_set_hash(indices: &[usize], records: &[[u8; 12]]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    indices.len().hash(&mut h);
    for &i in indices {
        i.hash(&mut h);
        if let Some(r) = records.get(i) {
            r.hash(&mut h);
        }
    }
    h.finish()
}

/// Args/memory_table pure fold over DescSnap records (worker-safe).
pub fn translate_desc_pure(records: &[[u8; 12]], ranges: &[(u32, u32)]) -> (u64, u64) {
    let mut args = std::collections::hash_map::DefaultHasher::new();
    let mut mem = std::collections::hash_map::DefaultHasher::new();
    records.len().hash(&mut args);
    ranges.len().hash(&mut mem);
    for (i, r) in records.iter().enumerate() {
        r.hash(&mut args);
        if let Some(&(a, b)) = ranges.get(i) {
            a.hash(&mut mem);
            b.hash(&mut mem);
            r.hash(&mut mem);
        }
    }
    (args.finish(), mem.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reset() {
        let mut g = lock();
        *g = State::default();
        FALLBACKS.store(0, Ordering::Relaxed);
        DIRTY_SYNCED.store(0, Ordering::Relaxed);
    }

    #[test]
    fn note_write_marks_pages_and_merges() {
        reset();
        arm_after_scan();
        note_write(0x1000, 0x100);
        note_write(0x1080, 0x100);
        let plan = sync_plan();
        assert!(matches!(plan, SyncPlan::Ranges(1)));
        let ranges = take_dirty();
        assert_eq!(ranges, vec![(0x1000, 0x180)]);
        assert!(matches!(sync_plan(), SyncPlan::None));
    }

    #[test]
    fn wrap_addr_len_fail_closed() {
        reset();
        note_write(u64::MAX - 8, 32);
        assert!(matches!(sync_plan(), SyncPlan::Full));
        assert!(lock().doubt);
    }

    #[test]
    fn write_during_encode_fail_closed() {
        reset();
        begin_encode();
        note_write(0x2000, 0x40);
        end_encode();
        assert!(matches!(sync_plan(), SyncPlan::Full));
        assert!(!validate_guest(&[(0x2000, 0x40, page_version(0x2000))]));
    }

    #[test]
    fn stale_guest_version_fail_closed() {
        reset();
        note_write(0x3000, 16);
        let tup = guest_tuple(0x3000, 16);
        assert!(validate_guest(&[tup]));
        note_write(0x3000, 16);
        assert!(!validate_guest(&[tup]));
    }

    #[test]
    fn overlapping_writes_merge_and_bump_version() {
        reset();
        arm_after_scan();
        note_write(0x4000, 0x100);
        let v1 = page_version(0x4000);
        let guest = guest_tuple(0x4000, 0x100);
        note_write(0x4080, 0x100);
        let v2 = page_version(0x4000);
        assert!(v2 > v1);
        assert!(!validate_guest(&[guest]));
        let ranges = take_dirty();
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].0, 0x4000);
        assert_eq!(ranges[0].1, 0x180);
    }

    #[test]
    fn dirty_indices_match_full_on_all_dirty() {
        reset();
        arm_after_scan();
        let heap = 0x10_0000;
        let step = 32u64;
        let n = 8usize;
        for i in 0..n {
            note_write(heap + i as u64 * step, step);
        }
        let idxs = dirty_indices(heap, step, 0, n).expect("armed+noted");
        let full = select_indices_full(n);
        assert_eq!(full, idxs);
        let dirty = take_dirty();
        let only = select_indices_dirty(heap, step, n, &dirty);
        assert_eq!(full, only);
        let records = vec![[1u8; 12]; n];
        assert_eq!(
            remirror_set_hash(&full, &records),
            remirror_set_hash(&only, &records)
        );
    }

    #[test]
    fn dirty_subset_differs_from_full_when_sparse() {
        reset();
        arm_after_scan();
        let heap = 0x20_0000;
        let step = 32u64;
        note_write(heap + 2 * step, step);
        let idxs = dirty_indices(heap, step, 0, 8).unwrap();
        assert_eq!(idxs, vec![2]);
        let dirty = take_dirty();
        let full = select_indices_full(8);
        let only = select_indices_dirty(heap, step, 8, &dirty);
        assert_eq!(only, vec![2]);
        assert_ne!(full, only);
    }

    #[test]
    fn unarmed_or_unnoted_fail_closed_to_full() {
        reset();
        assert!(dirty_indices(0, 32, 0, 4).is_none());
        arm_after_scan();
        assert!(dirty_indices(0, 32, 0, 4).is_none());
        note_write(0, 32);
        assert_eq!(dirty_indices(0, 32, 0, 4).unwrap(), vec![0]);
    }

    #[test]
    fn translate_desc_pure_stable() {
        let records = [[9u8; 12], [8u8; 12]];
        let ranges = [(0, 4), (4, 8)];
        let a = translate_desc_pure(&records, &ranges);
        let b = translate_desc_pure(&records, &ranges);
        assert_eq!(a, b);
        assert_ne!(a.0, 0);
        assert_ne!(a.1, 0);
    }
}
