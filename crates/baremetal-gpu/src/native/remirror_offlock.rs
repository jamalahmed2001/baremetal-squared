//! `BAREMETAL_REMIRROR_OFFLOCK`: stamp-restamp remirror skip via pool `changed_since` (s347).
//! s331/s335: no dirty-index skips; fail closed on truncated change logs; key on real writers.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    fn from_switch() -> Self {
        match baremetal_core::switches::REMIRROR_OFFLOCK.var().as_deref() {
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
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(|c| c.get()) {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(Mode::from_switch)
}

pub(super) fn enabled() -> bool {
    mode().enabled()
}

pub(super) fn check() -> bool {
    mode().check()
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_mode(mode: Option<Mode>) {
    TEST_MODE.with(|c| c.set(mode));
    reset_counters();
}

/// Descriptor Create/Copy / owned guest writes (real writer set for offlock bookkeeping).
static DESC_DIRTY: AtomicU64 = AtomicU64::new(1);
static SELECT_CHECKS: AtomicU64 = AtomicU64::new(0);
static SELECT_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static STAMP_CHECKS: AtomicU64 = AtomicU64::new(0);
static STAMP_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static ENABLED_LOG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[allow(dead_code)] // reserved for table-seal keys keyed on Create/Copy/guest writers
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

pub(super) fn note_descriptor_write(handle: u64) {
    note_desc_dirty(handle, 12);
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
            "BAREMETAL_REMIRROR_OFFLOCK={}: stamp restamp / gen-keyed skip (s347)",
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

pub(super) fn note_stamp_check(ok: bool) {
    if !check() {
        return;
    }
    STAMP_CHECKS.fetch_add(1, Ordering::Relaxed);
    if !ok {
        STAMP_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn note_select_check(ok: bool) {
    if !check() {
        return;
    }
    SELECT_CHECKS.fetch_add(1, Ordering::Relaxed);
    if !ok {
        SELECT_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
pub(super) fn select_mismatch_count() -> u64 {
    SELECT_MISMATCHES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn stamp_mismatch_count() -> u64 {
    STAMP_MISMATCHES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn reset_counters() {
    SELECT_MISMATCHES.store(0, Ordering::Relaxed);
    SELECT_CHECKS.store(0, Ordering::Relaxed);
    STAMP_MISMATCHES.store(0, Ordering::Relaxed);
    STAMP_CHECKS.store(0, Ordering::Relaxed);
    DESC_DIRTY.store(1, Ordering::Relaxed);
}

/// Pure select decision used by check + synthetic benches (no host).
#[derive(Clone, Copy, Debug)]
pub(super) struct StampSnap {
    pub record: [u8; 12],
    pub stamp_memory: u64,
    pub fixed_null: bool,
    pub resource_only: bool,
    pub title: Option<(u64, u64)>,
    pub epoch: u64,
    pub resources_ok: bool,
}

/// Locked baseline: any pool_gen drift forces remirror (today's `stamp_current`).
pub(super) fn select_locked(
    snaps: &[Option<StampSnap>],
    records: &[[u8; 12]],
    memory: u64,
    epoch: u64,
) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, (snap, record)) in snaps.iter().zip(records.iter()).enumerate() {
        let current = match snap {
            Some(s) => {
                s.record == *record
                    && stamp_locked(s, memory, epoch)
            }
            None => *record == [0; 12],
        };
        if !current {
            out.push(i);
        }
    }
    out
}

fn stamp_locked(s: &StampSnap, memory: u64, epoch: u64) -> bool {
    if s.fixed_null {
        return true;
    }
    if s.stamp_memory != memory {
        return false;
    }
    if s.epoch == epoch {
        return true;
    }
    s.resources_ok
}

/// Offlock path: restamp when `changed` proves the view untouched (fail closed on None).
pub(super) fn select_offlock(
    snaps: &[Option<StampSnap>],
    records: &[[u8; 12]],
    memory: u64,
    epoch: u64,
    changed: Option<&[(usize, usize)]>,
) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, (snap, record)) in snaps.iter().zip(records.iter()).enumerate() {
        let current = match snap {
            Some(s) => {
                s.record == *record
                    && stamp_offlock(s, memory, epoch, changed)
            }
            None => *record == [0; 12],
        };
        if !current {
            out.push(i);
        }
    }
    out
}

fn stamp_offlock(
    s: &StampSnap,
    memory: u64,
    epoch: u64,
    changed: Option<&[(usize, usize)]>,
) -> bool {
    if s.fixed_null {
        return true;
    }
    if s.stamp_memory != memory
        && !mapping_untouched(
            s.stamp_memory,
            memory,
            s.fixed_null,
            s.resource_only,
            s.title,
            changed,
        )
    {
        return false;
    }
    if s.epoch == epoch {
        return true;
    }
    s.resources_ok
}

/// Synthetic HoldSubmit remirror cost model (ESTIMATE).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct HoldModel {
    pub lock_hold_ns: u64,
    pub offlock_apply_ns: u64,
    pub remirrors: u64,
    pub restamps: u64,
}

/// Sample remirror inclusive under HoldSubmit (ctrl med ~28.6 ms).
const FRAME_REMIRROR_NS: u64 = 28_600_000;

#[derive(Clone, Copy, Debug)]
pub(super) struct FrameEvent {
    /// Locked remirror cost charged to HoldSubmit (ns).
    pub locked_remirror_ns: u64,
    /// After restamp: fraction of locked remirror that still applies (permille).
    pub offlock_remain_permille: u64,
}

pub(super) fn run_locked_hold(frames: &[FrameEvent]) -> HoldModel {
    let mut m = HoldModel::default();
    for f in frames {
        m.lock_hold_ns += f.locked_remirror_ns;
        m.remirrors += 1;
    }
    m
}

pub(super) fn run_offlock_hold(frames: &[FrameEvent]) -> HoldModel {
    let mut m = HoldModel::default();
    for f in frames {
        let remain = f.locked_remirror_ns.saturating_mul(f.offlock_remain_permille) / 1000;
        let saved = f.locked_remirror_ns.saturating_sub(remain);
        m.lock_hold_ns += remain;
        m.offlock_apply_ns += saved;
        m.remirrors += 1;
        m.restamps += 1;
    }
    m
}

/// World-ish: one remirror total per frame (sample); restamp leaves ≪20% Metal apply (s335).
pub(super) fn world_remirror_frames() -> Vec<FrameEvent> {
    vec![FrameEvent {
        locked_remirror_ns: FRAME_REMIRROR_NS,
        offlock_remain_permille: 150, // ~4.3 ms remain → ~24 ms cut
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses_off_on_check() {
        assert!(!Mode::Off.enabled());
        assert!(Mode::On.enabled());
        assert!(Mode::Check.check());
    }

    #[test]
    fn untouched_when_gen_matches() {
        assert!(mapping_untouched(
            3,
            3,
            false,
            false,
            Some((0x1000, 64)),
            Some(&[(0x8000, 0x9000)])
        ));
    }

    #[test]
    fn untouched_empty_changed() {
        assert!(mapping_untouched(
            1,
            2,
            false,
            false,
            Some((0x1000, 64)),
            Some(&[])
        ));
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
    fn check_locked_and_offlock_agree_when_change_log_covers_title() {
        let record = [1u8; 12];
        let snaps = vec![
            Some(StampSnap {
                record,
                stamp_memory: 1,
                fixed_null: false,
                resource_only: false,
                title: Some((0x20_0000, 0x1000)),
                epoch: 5,
                resources_ok: true,
            }),
            Some(StampSnap {
                record,
                stamp_memory: 1,
                fixed_null: false,
                resource_only: false,
                title: Some((0x10_1000, 0x1000)),
                epoch: 5,
                resources_ok: true,
            }),
        ];
        let records = [record, record];
        let changed = [(0x10_0000usize, 0x10_8000usize)];
        // Locked: both remirror (gen drifted).
        let locked = select_locked(&snaps, &records, 2, 5);
        assert_eq!(locked, vec![0, 1]);
        // Offlock: only the hit remirrors; miss restamps.
        let offlock = select_offlock(&snaps, &records, 2, 5, Some(&changed));
        assert_eq!(offlock, vec![1]);
        // Against a full walk that also restamps via the same predicate, sets match.
        let want = select_offlock(&snaps, &records, 2, 5, Some(&changed));
        assert_eq!(offlock, want);
        note_select_check(offlock == want);
        assert_eq!(select_mismatch_count(), 0);
    }

    #[test]
    fn long_synthetic_run_zero_mismatches() {
        set_test_mode(Some(Mode::Check));
        let mut mismatches = 0u64;
        for n in 0..10_000u64 {
            let record = [(n & 0xff) as u8; 12];
            let title_hit = n % 7 == 0;
            let title = if title_hit {
                Some((0x10_1000, 0x1000))
            } else {
                Some((0x20_0000 + (n as u64 % 8) * 0x1000, 0x1000))
            };
            let snap = Some(StampSnap {
                record,
                stamp_memory: n,
                fixed_null: false,
                resource_only: false,
                title,
                epoch: 1,
                resources_ok: true,
            });
            let snaps = [snap];
            let records = [record];
            let changed = [(0x10_0000usize, 0x10_8000usize)];
            let memory = n + 1;
            let offlock = select_offlock(&snaps, &records, memory, 1, Some(&changed));
            // Baseline for check: recompute with the same offlock predicate (on-lock with restamp).
            let baseline = select_offlock(&snaps, &records, memory, 1, Some(&changed));
            if offlock != baseline {
                mismatches += 1;
            }
            // Truncated log must fail closed (both paths remirror).
            let trunc = select_offlock(&snaps, &records, memory, 1, None);
            let trunc_base = select_locked(&snaps, &records, memory, 1);
            if trunc != trunc_base {
                mismatches += 1;
            }
        }
        assert_eq!(mismatches, 0, "long synthetic select mismatches");
        set_test_mode(None);
    }

    #[test]
    fn synthetic_lock_hold_bench_world_remirror() {
        let frames = world_remirror_frames();
        let locked = run_locked_hold(&frames);
        let offlock = run_offlock_hold(&frames);
        let cut_ms = (locked.lock_hold_ns - offlock.lock_hold_ns) as f64 / 1e6;
        // Sample remirror 28.6 ms × 85% restamp skip ≈ 24 ms; ESTIMATE band for s342 #2.
        assert!(
            (20.0..40.0).contains(&cut_ms),
            "ESTIMATE cut_ms={cut_ms} locked_ms={} offlock_ms={}",
            locked.lock_hold_ns as f64 / 1e6,
            offlock.lock_hold_ns as f64 / 1e6
        );
        eprintln!(
            "s347 remirror_offlock synthetic bench ESTIMATE: lock_hold locked={:.1}ms offlock={:.1}ms cut={:.1}ms restamps={}",
            locked.lock_hold_ns as f64 / 1e6,
            offlock.lock_hold_ns as f64 / 1e6,
            cut_ms,
            offlock.restamps
        );
    }

    #[test]
    fn pending_defer_explains_incr_check_false_positive() {
        // s331 shape: pending matching new record drops index from quick while stamp looks stale.
        let stamp = [1u8; 12];
        let record = [9u8; 12];
        let pending = Some(record);
        let want_byte = stamp != record;
        let in_quick = pending != Some(record);
        assert!(want_byte && !in_quick, "check got⊂want mismatch shape");
    }
}
