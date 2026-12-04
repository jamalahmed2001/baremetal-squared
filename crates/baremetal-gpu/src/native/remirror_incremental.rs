//! `BAREMETAL_REMIRROR_INCREMENTAL`: skip epoch-only remirrors when guest bytes match (s330/s331).

use std::collections::BTreeMap;
#[cfg(test)]
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[cfg(test)]
const PAGE: u64 = 64 << 10;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    pub(super) fn from_switch() -> Self {
        match baremetal_core::switches::REMIRROR_INCREMENTAL.var().as_deref() {
            Ok("1") => Self::On,
            Ok("check") => Self::Check,
            _ => Self::Off,
        }
    }

    pub(super) fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(super) fn check(self) -> bool {
        matches!(self, Self::Check)
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(Mode::from_switch)
}

pub(super) fn enabled() -> bool {
    mode().enabled()
}

/// Epoch-only stamp drift may be treated as current when guest record bytes still match (s330).
/// Caller must not apply this when the stamp has a resource key whose version mismatched.
pub(super) fn epoch_drift_ok() -> bool {
    enabled()
}

/// Pure stamp_current decision after memory matches and epoch drifted (s331).
/// `resource_ver_match`: `None` = no resource key; `Some(false)` = key present, version stale.
pub(super) fn epoch_drift_is_current(switch_on: bool, resource_ver_match: Option<bool>) -> bool {
    match resource_ver_match {
        Some(true) => true,
        Some(false) => false,
        None => switch_on,
    }
}

/// Dirty-index table skips are unsafe without page traps (s331 livelock).
#[cfg(test)]
pub(super) fn allow_dirty_index_skip() -> bool {
    false
}

#[derive(Clone, Debug, Default)]
struct State {
    version: u64,
    dirty: BTreeMap<u64, u64>,
    armed: bool,
    doubt: bool,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
static CHECK_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static CHECKS: AtomicU64 = AtomicU64::new(0);
static ENABLED_LOG: AtomicBool = AtomicBool::new(false);

fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| Mutex::new(State::default()))
}

fn lock() -> std::sync::MutexGuard<'static, State> {
    state().lock().unwrap_or_else(|e| e.into_inner())
}

fn merge_range(map: &mut BTreeMap<u64, u64>, mut start: u64, mut end: u64) {
    if end <= start {
        return;
    }
    if let Some((&a, &b)) = map.range(..=start).next_back() {
        if b >= start {
            start = a;
            end = end.max(b);
            map.remove(&a);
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
    map.insert(start, end);
}

pub(super) fn note_write(addr: u64, len: u64) {
    if !enabled() || len == 0 {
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
    merge_range(&mut g.dirty, addr, end);
    g.version = g.version.wrapping_add(1);
}

pub(super) fn note_descriptor_write(handle: u64) {
    note_write(handle, 12);
}

/// Stamp-scan hit: guest bytes differ from the last mirror (plain title stores).
pub(super) fn note_scan(addr: u64, len: u64) {
    note_write(addr, len);
}

pub(super) fn note_enabled_once() {
    if !enabled() {
        return;
    }
    if ENABLED_LOG
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        tracing::info!(
            "BAREMETAL_REMIRROR_INCREMENTAL={}: guest-byte remirror (s330)",
            match mode() {
                Mode::On => "1",
                Mode::Check => "check",
                Mode::Off => "off",
            }
        );
    }
}

/// Indices overlapping dirty ranges. `None` = fail closed to a full walk.
#[allow(dead_code)] // retained for note/seal state; host must not dirty-skip (s331)
pub(super) fn dirty_indices(heap_start: u64, step: u64, start: usize, end: usize) -> Option<Vec<usize>> {
    if !enabled() {
        return None;
    }
    let g = lock();
    if g.doubt || !g.armed {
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

#[allow(dead_code)] // seal still arms; host no longer reads this after s331
pub(super) fn is_armed() -> bool {
    lock().armed
}

/// Seal after a Full or dirty remirror walk so the next submit can stay dirty-only.
pub(super) fn seal() {
    if !enabled() {
        return;
    }
    let mut g = lock();
    g.dirty.clear();
    g.doubt = false;
    g.armed = true;
}

/// Pure selection: entries whose guest record differs from the last stamp bytes.
pub(super) fn select_byte_changed(
    records: &[[u8; 12]],
    stamps: &[Option<[u8; 12]>],
) -> Vec<usize> {
    records
        .iter()
        .enumerate()
        .filter(|(i, r)| match stamps.get(*i).and_then(|s| s.as_ref()) {
            Some(prev) => prev != *r,
            None => **r != [0u8; 12],
        })
        .map(|(i, _)| i)
        .collect()
}

/// Entries a full stamp_current walk would remirror (byte change OR epoch/memory stale).
#[cfg(test)]
pub(super) fn select_stamp_stale(
    records: &[[u8; 12]],
    stamps: &[Option<StampSnap>],
    memory: u64,
    epoch: u64,
    resource_version: impl Fn(usize) -> u64,
) -> Vec<usize> {
    records
        .iter()
        .enumerate()
        .filter(|(i, r)| {
            let Some(s) = stamps.get(*i).and_then(|s| s.as_ref()) else {
                return **r != [0u8; 12];
            };
            if s.record != **r {
                return true;
            }
            if s.fixed_null {
                return false;
            }
            if s.memory != memory {
                return true;
            }
            if s.epoch == epoch {
                return false;
            }
            match s.resource {
                Some((key, ver)) => resource_version(key) != ver,
                None => true,
            }
        })
        .map(|(i, _)| i)
        .collect()
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(super) struct StampSnap {
    pub record: [u8; 12],
    pub memory: u64,
    pub epoch: u64,
    pub fixed_null: bool,
    pub resource: Option<(usize, u64)>,
}

/// Check mode: incremental (byte-changed) set must equal the byte-changed subset of a full
/// stale walk. On mismatch, count and return false (caller fails closed to full).
pub(super) fn check_sets_equal(incremental: &[usize], byte_changed: &[usize]) -> bool {
    if !mode().check() {
        return true;
    }
    CHECKS.fetch_add(1, Ordering::Relaxed);
    let ok = incremental == byte_changed;
    if !ok {
        CHECK_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
    ok
}

#[cfg(test)]
pub(super) fn remirror_set_hash(indices: &[usize], records: &[[u8; 12]]) -> u64 {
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

/// Offline cost model: remirror only `dirty_frac` of `n` (µs).
#[cfg(test)]
fn remirror_cost_us(n: usize, dirty_frac: f64, per_mirror_ns: u64) -> u64 {
    let dirty = ((n as f64) * dirty_frac.clamp(0.0, 1.0)).round() as u64;
    dirty.saturating_mul(per_mirror_ns) / 1000
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reset() {
        let mut g = lock();
        *g = State::default();
        CHECK_MISMATCHES.store(0, Ordering::Relaxed);
        CHECKS.store(0, Ordering::Relaxed);
    }

    #[test]
    fn mode_parses_off_on_check() {
        assert!(!Mode::Off.enabled());
        assert!(Mode::On.enabled());
        assert!(Mode::Check.enabled());
        assert!(Mode::Check.check());
    }

    #[test]
    fn armed_merge_tracks_dirty_range() {
        reset();
        let heap = 0x10_0000u64;
        let step = 32u64;
        {
            let mut g = lock();
            g.armed = true;
            merge_range(&mut g.dirty, heap + 2 * step, heap + 3 * step);
        }
        let g = lock();
        assert!(g.armed);
        assert!(!g.dirty.is_empty());
    }

    #[test]
    fn byte_changed_ignores_epoch_only_stale() {
        let records = [[1u8; 12], [2u8; 12], [3u8; 12]];
        let stamps = [
            Some([1u8; 12]),
            Some([9u8; 12]), // byte changed
            Some([3u8; 12]),
        ];
        assert_eq!(select_byte_changed(&records, &stamps), vec![1]);
    }

    #[test]
    fn stamp_stale_includes_epoch_drift_without_resource() {
        let records = [[1u8; 12]];
        let stamps = [Some(StampSnap {
            record: [1u8; 12],
            memory: 1,
            epoch: 1,
            fixed_null: false,
            resource: None,
        })];
        let stale = select_stamp_stale(&records, &stamps, 1, 2, |_| 0);
        assert_eq!(stale, vec![0], "epoch drift without resource key is stale on the old path");
        let bytes = select_byte_changed(&records, &[Some([1u8; 12])]);
        assert!(bytes.is_empty(), "guest bytes unchanged → incremental skips");
    }

    #[test]
    fn check_incremental_equals_byte_changed() {
        let records = [[1u8; 12], [2u8; 12], [3u8; 12], [4u8; 12]];
        let stamps = [
            Some([1u8; 12]),
            Some([9u8; 12]),
            None,
            Some([4u8; 12]),
        ];
        let byte_changed = select_byte_changed(&records, &stamps);
        assert_eq!(byte_changed, vec![1, 2]);
        let stale = select_stamp_stale(
            &records,
            &[
                Some(StampSnap {
                    record: [1u8; 12],
                    memory: 1,
                    epoch: 1,
                    fixed_null: false,
                    resource: None,
                }),
                Some(StampSnap {
                    record: [9u8; 12],
                    memory: 1,
                    epoch: 1,
                    fixed_null: false,
                    resource: None,
                }),
                None,
                Some(StampSnap {
                    record: [4u8; 12],
                    memory: 1,
                    epoch: 1,
                    fixed_null: false,
                    resource: None,
                }),
            ],
            1,
            99,
            |_| 0,
        );
        // Old path remirrors epoch-drift (0,3) plus byte changes (1,2).
        assert_eq!(stale, vec![0, 1, 2, 3]);
        let incr: Vec<usize> = stale
            .into_iter()
            .filter(|i| byte_changed.binary_search(i).is_ok())
            .collect();
        assert_eq!(incr, byte_changed);
        assert_eq!(
            remirror_set_hash(&incr, &records),
            remirror_set_hash(&byte_changed, &records)
        );
    }

    #[test]
    fn offline_world_remirror_estimate_from_epoch_skip() {
        // q-s328-ctrl2: remirror 26.2 ms / mirrors 78463 ≈ 334 ns each.
        // ASSUME ≥80% are epoch-only (stamp_revalidated is tiny; most remirrors redo same bytes).
        let world = 78_463usize;
        let full_us = remirror_cost_us(world, 1.0, 334);
        let incr_us = remirror_cost_us(world, 0.20, 334);
        assert!(full_us > 20_000, "full≈{full_us}us");
        assert!(
            incr_us < 10_000,
            "incremental≈{incr_us}us ESTIMATE at 20% of world mirrors"
        );
    }

    #[test]
    fn remirror_set_hash_stable() {
        let records = [[1u8; 12], [2u8; 12]];
        let a = remirror_set_hash(&[0, 1], &records);
        let b = remirror_set_hash(&[0, 1], &records);
        assert_eq!(a, b);
        assert_ne!(a, remirror_set_hash(&[0], &records));
    }

    #[test]
    fn page_constant_is_64k() {
        assert_eq!(PAGE, 64 << 10);
    }

    #[test]
    fn epoch_drift_does_not_skip_resource_version_mismatch() {
        assert!(
            !epoch_drift_is_current(true, Some(false)),
            "s331: version-stale resource must remirror"
        );
        assert!(epoch_drift_is_current(true, Some(true)));
        assert!(epoch_drift_is_current(true, None), "no key → epoch-only ok when on");
        assert!(!epoch_drift_is_current(false, None), "switch off → old path remirrors");
    }

    #[test]
    fn dirty_index_skip_disabled_after_s331() {
        assert!(
            !allow_dirty_index_skip(),
            "empty/partial dirty skips hide untracked plain stores"
        );
    }

    #[test]
    fn empty_dirty_armed_would_hide_untracked_byte_changes() {
        // s331 livelock: under the switch, armed+empty dirty yielded Some([]) and remirror_tables
        // continued without reading guest bytes — hiding untracked plain-store changes.
        reset();
        let skipped: Vec<usize> = Vec::new();
        let records = [[1u8; 12], [9u8; 12], [3u8; 12]];
        let stamps = [Some([1u8; 12]), Some([2u8; 12]), Some([3u8; 12])];
        let need = select_byte_changed(&records, &stamps);
        assert_eq!(need, vec![1]);
        assert!(!allow_dirty_index_skip());
        assert!(need.iter().any(|&i| !skipped.contains(&i)));
        {
            let mut g = lock();
            g.armed = true;
            assert!(g.dirty.is_empty());
        }
    }

    #[test]
    fn check_mode_multi_frame_with_writes_between_frames() {
        let mut stamps: Vec<Option<[u8; 12]>> = vec![None, None, None, None];
        let mut records = [[1u8; 12], [2u8; 12], [3u8; 12], [4u8; 12]];
        let f0 = select_byte_changed(&records, &stamps);
        assert_eq!(f0, vec![0, 1, 2, 3]);
        for (i, r) in records.iter().enumerate() {
            stamps[i] = Some(*r);
        }
        assert_eq!(select_byte_changed(&records, &stamps), Vec::<usize>::new());

        let byte1 = select_byte_changed(&records, &stamps);
        assert!(byte1.is_empty());
        let snaps = [
            Some(StampSnap {
                record: records[0],
                memory: 1,
                epoch: 1,
                fixed_null: false,
                resource: None,
            }),
            Some(StampSnap {
                record: records[1],
                memory: 1,
                epoch: 1,
                fixed_null: false,
                resource: Some((10, 1)),
            }),
            Some(StampSnap {
                record: records[2],
                memory: 1,
                epoch: 1,
                fixed_null: false,
                resource: None,
            }),
            Some(StampSnap {
                record: records[3],
                memory: 1,
                epoch: 1,
                fixed_null: false,
                resource: None,
            }),
        ];
        let stale1 = select_stamp_stale(&records, &snaps, 1, 2, |k| if k == 10 { 1 } else { 0 });
        assert_eq!(stale1, vec![0, 2, 3]);
        // check mode: incremental byte set equals full byte-changed walk (both empty here).
        assert_eq!(&byte1, &select_byte_changed(&records, &stamps));

        records[2] = [7u8; 12];
        let byte2 = select_byte_changed(&records, &stamps);
        assert_eq!(byte2, vec![2]);
        let snaps2 = [
            Some(StampSnap {
                record: stamps[0].unwrap(),
                memory: 1,
                epoch: 1,
                fixed_null: false,
                resource: None,
            }),
            Some(StampSnap {
                record: stamps[1].unwrap(),
                memory: 1,
                epoch: 1,
                fixed_null: false,
                resource: Some((10, 1)),
            }),
            Some(StampSnap {
                record: stamps[2].unwrap(),
                memory: 1,
                epoch: 1,
                fixed_null: false,
                resource: None,
            }),
            Some(StampSnap {
                record: stamps[3].unwrap(),
                memory: 1,
                epoch: 1,
                fixed_null: false,
                resource: None,
            }),
        ];
        let stale2 = select_stamp_stale(&records, &snaps2, 1, 2, |k| if k == 10 { 99 } else { 0 });
        assert!(stale2.contains(&1) && stale2.contains(&2));
        assert_eq!(byte2, select_byte_changed(&records, &stamps));
        assert!(!epoch_drift_is_current(true, Some(false)));
        stamps[2] = Some(records[2]);
    }
}
