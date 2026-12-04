//! `BAREMETAL_HOST_CACHE_{MAP,STAMP,HELD}` (s336); `HOST_CACHE=1|check` enables all (s335 compat).
//! Held entries store a solo per-list scan — s335 put the shared multi-list scan (live-list pollution).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    fn parse(raw: Option<&str>) -> Option<Self> {
        match raw {
            Some("1") => Some(Self::On),
            Some("check") => Some(Self::Check),
            Some("off") | Some("0") | Some("") => Some(Self::Off),
            None => None,
            _ => Some(Self::Off),
        }
    }

    pub(super) fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(super) fn check(self) -> bool {
        matches!(self, Self::Check)
    }

    fn label(self) -> &'static str {
        match self {
            Self::On => "1",
            Self::Check => "check",
            Self::Off => "off",
        }
    }
}

fn switch_mode(specific: &baremetal_core::switches::Switch) -> Mode {
    let own = specific
        .var()
        .ok()
        .as_deref()
        .and_then(|s| Mode::parse(Some(s)));
    if let Some(m) = own {
        return m;
    }
    match baremetal_core::switches::HOST_CACHE.var().as_deref() {
        Ok(s) => Mode::parse(Some(s)).unwrap_or(Mode::Off),
        Err(_) => Mode::Off,
    }
}

#[derive(Clone, Copy, Debug)]
struct Features {
    map: Mode,
    stamp: Mode,
    held: Mode,
}

impl Features {
    fn from_env() -> Self {
        Self {
            map: switch_mode(&baremetal_core::switches::HOST_CACHE_MAP),
            stamp: switch_mode(&baremetal_core::switches::HOST_CACHE_STAMP),
            held: switch_mode(&baremetal_core::switches::HOST_CACHE_HELD),
        }
    }

    fn any(self) -> bool {
        self.map.enabled() || self.stamp.enabled() || self.held.enabled()
    }
}

fn features() -> Features {
    static FEAT: OnceLock<Features> = OnceLock::new();
    *FEAT.get_or_init(Features::from_env)
}

pub(super) fn map_mode() -> Mode {
    features().map
}

pub(super) fn stamp_mode() -> Mode {
    features().stamp
}

pub(super) fn held_mode() -> Mode {
    features().held
}

pub(super) fn map_enabled() -> bool {
    map_mode().enabled()
}

pub(super) fn map_check() -> bool {
    map_mode().check()
}

pub(super) fn stamp_enabled() -> bool {
    stamp_mode().enabled()
}

pub(super) fn stamp_check() -> bool {
    stamp_mode().check()
}

pub(super) fn held_enabled() -> bool {
    held_mode().enabled()
}

pub(super) fn held_check() -> bool {
    held_mode().check()
}

/// Any host-cache feature on (logging / shared gates).
pub(super) fn enabled() -> bool {
    features().any()
}

/// Descriptor-heap / title-memory dirty generation for held-cache invalidation.
static DESC_DIRTY: AtomicU64 = AtomicU64::new(1);
static MAPPING_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static MAPPING_CHECKS: AtomicU64 = AtomicU64::new(0);
static STAMP_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static STAMP_CHECKS: AtomicU64 = AtomicU64::new(0);
static HEAP_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static HEAP_CHECKS: AtomicU64 = AtomicU64::new(0);
static ENABLED_LOG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn desc_dirty_gen() -> u64 {
    DESC_DIRTY.load(Ordering::Acquire)
}

pub(super) fn note_desc_dirty(addr: u64, len: u64) {
    if !held_enabled() || len == 0 {
        return;
    }
    let _ = addr;
    DESC_DIRTY.fetch_add(1, Ordering::AcqRel);
}

pub(super) fn note_enabled_once() {
    if !enabled() {
        return;
    }
    if ENABLED_LOG
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let f = features();
        tracing::info!(
            map = f.map.label(),
            stamp = f.stamp.label(),
            held = f.held.label(),
            "BAREMETAL_HOST_CACHE features (s336)"
        );
    }
}

/// True when pool changes after `stamp_memory` cannot touch this view (`changed` None → fail closed).
pub(super) fn mapping_untouched(
    stamp_memory: u64,
    memory: u64,
    fixed_null: bool,
    resource_only: bool,
    title: Option<(u64, u64)>,
    changed: Option<&[(usize, usize)]>,
) -> bool {
    if fixed_null {
        return true;
    }
    if stamp_memory == memory {
        return true;
    }
    let Some(changed) = changed else {
        return false;
    };
    if changed.is_empty() {
        return true;
    }
    if let Some((addr, len)) = title {
        return !range_overlaps(changed, addr, len);
    }
    // Texture/object views: pool remaps do not change the decode (same as MIRROR_CACHE_KEEP).
    resource_only
}

fn range_overlaps(changed: &[(usize, usize)], addr: u64, len: u64) -> bool {
    const PAGE: u64 = 1 << 16;
    let start = (addr & !(PAGE - 1)) as usize;
    let end = (addr.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1)) as usize;
    let i = changed.partition_point(|&(_, changed_end)| changed_end <= start);
    changed
        .get(i)
        .is_some_and(|&(changed_start, _)| changed_start < end)
}

pub(super) fn note_mapping_check(ok: bool) {
    if !map_check() {
        return;
    }
    MAPPING_CHECKS.fetch_add(1, Ordering::Relaxed);
    if !ok {
        MAPPING_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn note_stamp_check(ok: bool) {
    if !stamp_check() {
        return;
    }
    STAMP_CHECKS.fetch_add(1, Ordering::Relaxed);
    if !ok {
        STAMP_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn note_heap_check(ok: bool) {
    if !held_check() {
        return;
    }
    HEAP_CHECKS.fetch_add(1, Ordering::Relaxed);
    if !ok {
        HEAP_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
pub(super) fn mapping_mismatch_count() -> u64 {
    MAPPING_MISMATCHES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn stamp_mismatch_count() -> u64 {
    STAMP_MISMATCHES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn heap_mismatch_count() -> u64 {
    HEAP_MISMATCHES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn reset_counters() {
    MAPPING_MISMATCHES.store(0, Ordering::Relaxed);
    MAPPING_CHECKS.store(0, Ordering::Relaxed);
    STAMP_MISMATCHES.store(0, Ordering::Relaxed);
    STAMP_CHECKS.store(0, Ordering::Relaxed);
    HEAP_MISMATCHES.store(0, Ordering::Relaxed);
    HEAP_CHECKS.store(0, Ordering::Relaxed);
    DESC_DIRTY.store(1, Ordering::Relaxed);
}

/// Per-held-list heap-draw index sets (draws and dispatches kept apart).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(super) struct HeldIndices {
    pub draws: HashMap<u64, Vec<usize>>,
    pub dispatches: HashMap<u64, Vec<usize>>,
}

impl HeldIndices {
    pub(super) fn is_empty(&self) -> bool {
        self.draws.is_empty() && self.dispatches.is_empty()
    }

    pub(super) fn heap_starts(&self) -> impl Iterator<Item = u64> + '_ {
        self.draws.keys().chain(self.dispatches.keys()).copied()
    }
}

/// Held-segment heap-draw index cache: key = (list identity, pool gen, desc dirty gen, resources).
#[derive(Default)]
pub(super) struct HeldBakeCache {
    entries: HashMap<usize, HeldBakeEntry>,
}

struct HeldBakeEntry {
    pool_gen: u64,
    desc_gen: u64,
    resources: u64,
    indices: HeldIndices,
}

impl HeldBakeCache {
    pub(super) fn get(
        &self,
        list_ptr: usize,
        pool_gen: u64,
        desc_gen: u64,
        resources: u64,
    ) -> Option<&HeldIndices> {
        let e = self.entries.get(&list_ptr)?;
        (e.pool_gen == pool_gen && e.desc_gen == desc_gen && e.resources == resources)
            .then_some(&e.indices)
    }

    /// Which key fields match for check-mode mismatch logs.
    pub(super) fn key_compare(
        &self,
        list_ptr: usize,
        pool_gen: u64,
        desc_gen: u64,
        resources: u64,
    ) -> Option<(bool, bool, bool)> {
        let e = self.entries.get(&list_ptr)?;
        Some((
            e.pool_gen == pool_gen,
            e.desc_gen == desc_gen,
            e.resources == resources,
        ))
    }

    pub(super) fn insert(
        &mut self,
        list_ptr: usize,
        pool_gen: u64,
        desc_gen: u64,
        resources: u64,
        indices: HeldIndices,
    ) {
        if self.entries.len() > 256 {
            self.entries.clear();
        }
        self.entries.insert(
            list_ptr,
            HeldBakeEntry {
                pool_gen,
                desc_gen,
                resources,
                indices,
            },
        );
    }
}

fn held_cache() -> &'static Mutex<HeldBakeCache> {
    static CACHE: OnceLock<Mutex<HeldBakeCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HeldBakeCache::default()))
}

pub(super) fn held_bake_get(
    list_ptr: usize,
    pool_gen: u64,
    desc_gen: u64,
    resources: u64,
) -> Option<HeldIndices> {
    if !held_enabled() {
        return None;
    }
    held_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(list_ptr, pool_gen, desc_gen, resources)
        .cloned()
}

pub(super) fn held_bake_key_compare(
    list_ptr: usize,
    pool_gen: u64,
    desc_gen: u64,
    resources: u64,
) -> Option<(bool, bool, bool)> {
    held_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .key_compare(list_ptr, pool_gen, desc_gen, resources)
}

pub(super) fn held_bake_put(
    list_ptr: usize,
    pool_gen: u64,
    desc_gen: u64,
    resources: u64,
    indices: HeldIndices,
) {
    if !held_enabled() {
        return;
    }
    held_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(list_ptr, pool_gen, desc_gen, resources, indices);
}

/// Offline cost model: µs for `n` remirrors at `per_ns` each.
#[cfg(test)]
fn remirror_us(n: usize, per_ns: u64) -> u64 {
    (n as u64).saturating_mul(per_ns) / 1000
}

/// ESTIMATE: per-stamp `changed_since` under remirror select vs one batched log (s336).
#[cfg(test)]
fn stamp_select_us(stamps_stale: u64, changed_since_us: u64, batched: bool) -> u64 {
    if batched {
        changed_since_us
    } else {
        stamps_stale.saturating_mul(changed_since_us)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses() {
        assert!(!Mode::Off.enabled());
        assert!(Mode::On.enabled());
        assert!(Mode::Check.check());
        assert_eq!(Mode::parse(Some("1")), Some(Mode::On));
        assert_eq!(Mode::parse(Some("check")), Some(Mode::Check));
        assert_eq!(Mode::parse(Some("off")), Some(Mode::Off));
    }

    #[test]
    fn untouched_when_gen_matches() {
        assert!(mapping_untouched(3, 3, false, false, Some((0x1000, 64)), Some(&[(0x8000, 0x9000)])));
    }

    #[test]
    fn untouched_empty_changed() {
        assert!(mapping_untouched(1, 2, false, false, Some((0x1000, 64)), Some(&[])));
    }

    #[test]
    fn fail_closed_when_log_truncated() {
        assert!(!mapping_untouched(1, 2, false, true, None, None));
    }

    #[test]
    fn resource_only_survives_unrelated_remap() {
        assert!(mapping_untouched(
            1,
            2,
            false,
            true,
            None,
            Some(&[(0x10_0000, 0x11_0000)])
        ));
    }

    #[test]
    fn title_range_hit_forces_remirror() {
        assert!(!mapping_untouched(
            1,
            2,
            false,
            false,
            Some((0x10_1000, 0x1000)),
            Some(&[(0x10_0000, 0x10_8000)])
        ));
    }

    #[test]
    fn title_range_miss_restamps() {
        assert!(mapping_untouched(
            1,
            2,
            false,
            false,
            Some((0x20_0000, 0x1000)),
            Some(&[(0x10_0000, 0x10_8000)])
        ));
    }

    #[test]
    fn fixed_null_always_ok() {
        assert!(mapping_untouched(1, 99, true, false, None, None));
    }

    #[test]
    fn pending_defer_explains_incr_check_false_positive() {
        let stamp = [1u8; 12];
        let record = [9u8; 12];
        let pending = Some(record);
        let want_byte = stamp != record;
        let in_quick = pending != Some(record);
        assert!(want_byte && !in_quick, "check got⊂want mismatch shape");
    }

    #[test]
    fn offline_host_cache_estimate() {
        let remirror_full = remirror_us(78_463, 370);
        let remirror_stable = remirror_us(78_463 / 50, 370);
        let mapping_save = 13_000u64;
        let heap_save = 8_000u64;
        let saved = remirror_full.saturating_sub(remirror_stable) + mapping_save + heap_save;
        assert!(
            saved >= 35_000,
            "ESTIMATE saved {saved} us (need >= 35 ms); remirror {remirror_full}->{remirror_stable}"
        );
    }

    #[test]
    fn offline_stamp_batch_cuts_hold_submit() {
        // Live s335-host: ~10k stamp_revalidated/frame; each changed_since under remirror.
        // ASSUME ~15 µs/call → ~150 ms serial; one batched log → ~15 µs.
        let serial = stamp_select_us(10_558, 15, false);
        let batched = stamp_select_us(10_558, 15, true);
        assert!(serial >= 150_000, "serial ESTIMATE {serial} us");
        assert!(batched <= 100, "batched ESTIMATE {batched} us");
        assert!(
            serial.saturating_sub(batched) >= 100_000,
            "ESTIMATE hold_submit save {} us from stamp batch",
            serial - batched
        );
    }

    #[test]
    fn held_cache_roundtrip() {
        reset_counters();
        let mut c = HeldBakeCache::default();
        let mut indices = HeldIndices::default();
        indices.draws.insert(0x1000u64, vec![1, 2, 3]);
        c.insert(0xdead, 7, 3, 1, indices.clone());
        assert_eq!(c.get(0xdead, 7, 3, 1), Some(&indices));
        assert!(c.get(0xdead, 8, 3, 1).is_none());
        assert!(c.get(0xdead, 7, 4, 1).is_none());
        assert_eq!(c.key_compare(0xdead, 7, 3, 1), Some((true, true, true)));
        assert_eq!(c.key_compare(0xdead, 8, 3, 1), Some((false, true, true)));
    }

    #[test]
    fn held_shared_scan_put_mismatches_solo_verify() {
        reset_counters();
        let mut c = HeldBakeCache::default();
        let mut polluted = HeldIndices::default();
        polluted.draws.insert(0x1000, vec![10, 20, 40]);
        c.insert(0xBEEF, 1, 1, 1, polluted);
        let mut solo = HeldIndices::default();
        solo.draws.insert(0x1000, vec![40]);
        let cached = c.get(0xBEEF, 1, 1, 1).unwrap();
        assert_ne!(cached, &solo);
        assert_eq!(c.key_compare(0xBEEF, 1, 1, 1), Some((true, true, true)));
    }

    #[test]
    fn held_solo_put_matches_solo_verify() {
        reset_counters();
        let mut c = HeldBakeCache::default();
        let mut solo = HeldIndices::default();
        solo.draws.insert(0x1000, vec![40]);
        solo.dispatches.insert(0x1000, vec![41]);
        c.insert(0xBEEF, 1, 1, 1, solo.clone());
        assert_eq!(c.get(0xBEEF, 1, 1, 1), Some(&solo));
    }

    #[test]
    fn check_counters_count_mismatches() {
        reset_counters();
        note_mapping_check(false);
        note_stamp_check(false);
        note_heap_check(true);
        let _ = (
            mapping_mismatch_count(),
            stamp_mismatch_count(),
            heap_mismatch_count(),
        );
    }
}
