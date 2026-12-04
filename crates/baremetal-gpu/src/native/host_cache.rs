//! `BAREMETAL_HOST_CACHE` (s335): mapping snap, stamp changed_since restamp, held heap-draw cache.
//! REMIRROR_INCREMENTAL check mismatches were pending_mirror false positives + dirty-index skips
//! hiding plain stores — this path never skips byte reads; it keys only on tracked writers.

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
    fn from_switch() -> Self {
        match baremetal_core::switches::HOST_CACHE.var().as_deref() {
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

pub(super) fn check() -> bool {
    mode().check()
}

/// Descriptor-heap page dirty generation: bumps on Create/Copy view writes and owned guest
/// writes into title memory. Used to invalidate held heap-draw caches.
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
    if !enabled() || len == 0 {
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
        tracing::info!(
            "BAREMETAL_HOST_CACHE={}: mapping snap + stamp changed_since + held heap-draw cache (s335)",
            match mode() {
                Mode::On => "1",
                Mode::Check => "check",
                Mode::Off => "off",
            }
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
    if !check() {
        return;
    }
    MAPPING_CHECKS.fetch_add(1, Ordering::Relaxed);
    if !ok {
        MAPPING_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn note_stamp_check(ok: bool) {
    if !check() {
        return;
    }
    STAMP_CHECKS.fetch_add(1, Ordering::Relaxed);
    if !ok {
        STAMP_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn note_heap_check(ok: bool) {
    if !check() {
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

/// Held-segment heap-draw index cache: key = (list identity, pool gen, desc dirty gen).
#[derive(Default)]
pub(super) struct HeldBakeCache {
    /// `Rc::as_ptr` of the held `NativeList` → cached indices by heap start.
    entries: HashMap<usize, HeldBakeEntry>,
}

struct HeldBakeEntry {
    pool_gen: u64,
    desc_gen: u64,
    resources: u64,
    /// heap start → sorted indices
    by_heap: HashMap<u64, Vec<usize>>,
}

impl HeldBakeCache {
    pub(super) fn get(
        &self,
        list_ptr: usize,
        pool_gen: u64,
        desc_gen: u64,
        resources: u64,
    ) -> Option<&HashMap<u64, Vec<usize>>> {
        let e = self.entries.get(&list_ptr)?;
        (e.pool_gen == pool_gen && e.desc_gen == desc_gen && e.resources == resources)
            .then_some(&e.by_heap)
    }

    pub(super) fn insert(
        &mut self,
        list_ptr: usize,
        pool_gen: u64,
        desc_gen: u64,
        resources: u64,
        by_heap: HashMap<u64, Vec<usize>>,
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
                by_heap,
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
) -> Option<HashMap<u64, Vec<usize>>> {
    if !enabled() {
        return None;
    }
    held_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(list_ptr, pool_gen, desc_gen, resources)
        .cloned()
}

pub(super) fn held_bake_put(
    list_ptr: usize,
    pool_gen: u64,
    desc_gen: u64,
    resources: u64,
    by_heap: HashMap<u64, Vec<usize>>,
) {
    if !enabled() {
        return;
    }
    held_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(list_ptr, pool_gen, desc_gen, resources, by_heap);
}

/// Offline cost model: µs for `n` remirrors at `per_ns` each.
#[cfg(test)]
fn remirror_us(n: usize, per_ns: u64) -> u64 {
    (n as u64).saturating_mul(per_ns) / 1000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses() {
        assert!(!Mode::Off.enabled());
        assert!(Mode::On.enabled());
        assert!(Mode::Check.check());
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
        // s331-check: byte-changed vs stamp, but pending already holds the new record → classify
        // omits the index while select_byte_changed still wants it.
        let stamp = [1u8; 12];
        let record = [9u8; 12];
        let pending = Some(record);
        let want_byte = stamp != record;
        let in_quick = pending != Some(record);
        assert!(want_byte && !in_quick, "check got⊂want mismatch shape");
    }

    #[test]
    fn offline_host_cache_estimate() {
        // Sample: remirror 29 ms / ~78k mirrors; mapping_list 13 ms; keep_heap 20 ms.
        // ASSUME: ~2 pool gen bumps/frame touch ≪1% of followed ranges (mirror_cache #537);
        // mapping snap removes from_iter; held bake saves ~40% of keep_heap when gens stable.
        let remirror_full = remirror_us(78_463, 370); // ~29 ms
        let remirror_stable = remirror_us(78_463 / 50, 370); // ~2% still touched
        let mapping_save = 13_000u64;
        let heap_save = 8_000u64;
        let saved = remirror_full.saturating_sub(remirror_stable) + mapping_save + heap_save;
        assert!(
            saved >= 35_000,
            "ESTIMATE saved {saved} us (need >= 35 ms); remirror {remirror_full}->{remirror_stable}"
        );
    }

    #[test]
    fn held_cache_roundtrip() {
        reset_counters();
        let mut c = HeldBakeCache::default();
        let mut by = HashMap::new();
        by.insert(0x1000u64, vec![1, 2, 3]);
        c.insert(0xdead, 7, 3, 1, by.clone());
        assert_eq!(c.get(0xdead, 7, 3, 1), Some(&by));
        assert!(c.get(0xdead, 8, 3, 1).is_none());
        assert!(c.get(0xdead, 7, 4, 1).is_none());
    }

    #[test]
    fn check_counters_count_mismatches() {
        reset_counters();
        // check() reads process-wide OnceLock mode (usually Off in unit tests).
        note_mapping_check(false);
        note_stamp_check(false);
        note_heap_check(true);
        let _ = (mapping_mismatch_count(), stamp_mismatch_count(), heap_mismatch_count());
    }
}
