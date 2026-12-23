//! BAREMETAL_OFFLOCK_PREP / BAREMETAL_TITLE_SPLIT: remirror stamp-select with TITLE released.
//!
//! `BAREMETAL_TITLE_SPLIT=1` enables TITLE unlock for remirror select (same path as OFFLOCK_PREP).
//! Flag-off (unset / `0`) keeps the base path: `with_title_unlocked` is a no-op and the prep gate
//! is never entered.
//!
//! PREP_GATE: while an off-lock prep section holds the gate, no other thread may hold `TITLE`.
//! Waiters re-check the gate **after** acquiring `TITLE` and release+wait if prep re-entered
//! (closes the TOCTOU that previously allowed concurrent TITLE access during `unlock_while`).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    Check,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match baremetal_core::switches::OFFLOCK_PREP.var().as_deref() {
        Ok("1") | Ok("on") | Ok("true") => Mode::On,
        Ok("check") => Mode::Check,
        _ => Mode::Off,
    })
}

pub(crate) fn enabled() -> bool {
    !matches!(mode(), Mode::Off)
}

pub(crate) fn checking() -> bool {
    matches!(mode(), Mode::Check)
}

/// Parse `BAREMETAL_TITLE_SPLIT`: only `1`/`on`/`true`/`check` enable unlock.
/// Unset, `0`, `off`, `false`, or anything else → base path (flag-off).
pub(crate) fn title_split_from_env(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("on") | Some("true") | Some("check"))
}

/// `BAREMETAL_TITLE_SPLIT=1` (opt-in): unlock TITLE for remirror stamp-select / encode-ack.
/// Unset or `0`/`off`/`false` → base path (no unlock from this switch alone).
pub(crate) fn title_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| title_split_from_env(std::env::var("BAREMETAL_TITLE_SPLIT").ok().as_deref()))
}

pub(crate) fn title_split_checking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("BAREMETAL_TITLE_SPLIT").as_deref(), Ok("check")))
}

#[cfg(test)]
thread_local! {
    static TEST_UNLOCK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Test-only scope that forces `unlock_enabled()` on or off without mutating process env.
#[cfg(test)]
pub(crate) fn with_unlock_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    TEST_UNLOCK.with(|c| {
        let prev = c.replace(Some(on));
        let out = f();
        c.set(prev);
        out
    })
}

/// Unlock path active: OFFLOCK_PREP or TITLE_SPLIT.
pub(crate) fn unlock_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_UNLOCK.with(|c| c.get()) {
        return on;
    }
    enabled() || title_split_enabled()
}

pub(crate) fn unlock_checking() -> bool {
    checking() || title_split_checking()
}

/// Whether `remirror_tables` should route straight to the 6-thread parallel
/// `classify_changes_tiled_guest` path (which releases `TITLE` under `PREP_GATE` around its
/// worker scan when `unlock_enabled()` is on) instead of the single-threaded
/// `select_changed_offlock` + `classify_changes` fallback.
#[inline]
pub(crate) fn prefer_parallel_tiled_guest(
    checking: bool,
    loads: bool,
    guest_heap: bool,
    in_bounds: bool,
    has_ordered: bool,
) -> bool {
    !checking && loads && guest_heap && in_bounds && !has_ordered
}

/// Minimum slots in a sorted `ordered_slice` before `remirror_tables` coalesces the sparse indices
/// into contiguous `Range<usize>` runs and routes them through the 6-thread `classify_spans_guest`
/// path (which also releases `TITLE` under `PREP_GATE` for `>= 512` slots).
pub(crate) const PARALLEL_ORDERED_MIN_SLOTS: usize = 256;

/// Whether `remirror_tables` should route a large `ordered_slice` (`>= 256` slots) through the
/// 6-thread parallel `classify_spans_guest` path instead of single-threaded scanning.
#[inline]
pub(crate) fn prefer_parallel_ordered_guest(
    checking: bool,
    loads: bool,
    guest_heap: bool,
    in_bounds: bool,
    ordered_len: usize,
) -> bool {
    !checking && loads && guest_heap && in_bounds && ordered_len >= PARALLEL_ORDERED_MIN_SLOTS
}

/// Whether parallel bake-source scans (`visit_lists_heap_draws`, `fresh_found_parallel`,
/// `prehash_held_reval`) should release `TITLE` under `PREP_GATE` while worker threads run.
#[inline]
pub(crate) fn should_unlock_bake_scan(unlock_on: bool, work_items: usize) -> bool {
    unlock_on && work_items >= 24
}

/// Whether `parallel_prep_fill_inner` should release `TITLE` under `PREP_GATE` while workers
/// build POD root args / heap ranges / CBV reads.
#[inline]
pub(crate) fn should_unlock_parallel_prep(unlock_on: bool, candidates: usize) -> bool {
    unlock_on && candidates >= 64
}

/// Minimum slots before `classify_changes_tiled_guest_with` releases `TITLE` under `PREP_GATE`
/// around its parallel worker scan (small 128..511-slot spans finish in ~2 us; bouncing `TITLE`
/// + `PREP_GATE` costs more than the scan itself).
#[inline]
pub(crate) fn should_unlock_parallel_remirror(unlock_on: bool, total_slots: usize) -> bool {
    unlock_on && total_slots >= 512
}

/// Whether `remirror_tables` should run the owned-snapshot `select_changed_offlock` path:
/// gates on the *actual* slot count to scan (`ordered_slice.len()` on `mark_partial` tables, else
/// `end - at`), so 1–3-slot `ordered_batch` tables never pay Vec allocs + TITLE/PREP_GATE bounce.
#[inline]
pub(crate) fn should_use_offlock_select(
    unlock_on: bool,
    checking: bool,
    slots_to_scan: usize,
) -> bool {
    unlock_on && (slots_to_scan >= 128 || checking)
}

struct PrepGate {
    /// Nested off-lock prep sections currently active.
    active: Mutex<u32>,
    cv: Condvar,
}

impl PrepGate {
    const fn new() -> Self {
        Self {
            active: Mutex::new(0),
            cv: Condvar::new(),
        }
    }
}

static PREP_GATE: PrepGate = PrepGate::new();
/// Fast-path busy flag (avoids taking the mutex when idle on the common path).
static PREP_BUSY: AtomicU32 = AtomicU32::new(0);

pub(crate) fn gate_enter() {
    let mut g = PREP_GATE.active.lock().unwrap_or_else(|e| e.into_inner());
    *g = g.saturating_add(1);
    PREP_BUSY.store(*g, Ordering::Release);
}

pub(crate) fn gate_leave() {
    let mut g = PREP_GATE.active.lock().unwrap_or_else(|e| e.into_inner());
    *g = g.saturating_sub(1);
    let left = *g;
    PREP_BUSY.store(left, Ordering::Release);
    if left == 0 {
        PREP_GATE.cv.notify_all();
    }
}

pub(crate) fn gate_busy() -> bool {
    PREP_BUSY.load(Ordering::Acquire) != 0
}

/// Wait until no off-lock prep section is active. Callers that then take TITLE must re-check
/// `gate_busy()` after the lock (see `glue::lock`) — wait alone is not enough.
pub(crate) fn wait_gate() {
    if !gate_busy() {
        return;
    }
    let mut g = PREP_GATE.active.lock().unwrap_or_else(|e| e.into_inner());
    while *g != 0 {
        g = PREP_GATE.cv.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

/// Correct TITLE+gate acquire: wait → lock → re-check → release+retry until idle under TITLE.
pub(crate) fn with_title_respecting_gate<R>(
    lock: impl Fn() -> R,
    unlock: impl Fn(R),
    mut body: impl FnMut(&mut R),
) {
    loop {
        wait_gate();
        let mut guard = lock();
        if !gate_busy() {
            body(&mut guard);
            unlock(guard);
            return;
        }
        unlock(guard);
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct StampSnap {
    pub record: [u8; 12],
    pub memory: u64,
    pub fixed_null: bool,
    pub direct_pool: bool,
    pub resources: Option<(usize, u64)>,
    pub epoch: u64,
}

/// Pure remirror select over owned snaps (no Host / TITLE).
pub(crate) fn select_changed(
    indices: &[usize],
    records: &[[u8; 12]],
    stamps: &[Option<StampSnap>],
    pending: &[(usize, [u8; 12], u64, u64)],
    memory: u64,
    epoch: u64,
    versions: &baremetal_core::fast_hash::HashMap<usize, u64>,
    epoch_drift_ok: bool,
) -> Vec<usize> {
    select_changed_with_foreign(
        indices,
        records,
        stamps,
        pending,
        memory,
        epoch,
        versions,
        epoch_drift_ok,
        |_, _| false,
    )
}

/// [`select_changed`] with an optional caller-supplied predicate for skipping known-foreign or
/// already-cleared un-stamped slots (`stamps[i].is_none()`) without taking `TITLE`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_changed_with_foreign(
    indices: &[usize],
    records: &[[u8; 12]],
    stamps: &[Option<StampSnap>],
    pending: &[(usize, [u8; 12], u64, u64)],
    memory: u64,
    epoch: u64,
    versions: &baremetal_core::fast_hash::HashMap<usize, u64>,
    epoch_drift_ok: bool,
    skip_foreign: impl Fn(usize, &[u8; 12]) -> bool,
) -> Vec<usize> {
    let mut out = Vec::new();
    select_changed_with_foreign_into(
        indices,
        records,
        stamps,
        pending,
        memory,
        epoch,
        versions,
        epoch_drift_ok,
        skip_foreign,
        &mut out,
    );
    out
}

/// Allocation-free [`select_changed_with_foreign`] writing selected slot positions into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_changed_with_foreign_into(
    indices: &[usize],
    records: &[[u8; 12]],
    stamps: &[Option<StampSnap>],
    pending: &[(usize, [u8; 12], u64, u64)],
    memory: u64,
    epoch: u64,
    versions: &baremetal_core::fast_hash::HashMap<usize, u64>,
    epoch_drift_ok: bool,
    skip_foreign: impl Fn(usize, &[u8; 12]) -> bool,
    out: &mut Vec<usize>,
) {
    out.clear();
    let has_pending = !pending.is_empty();
    let monotonic = has_pending
        && indices.windows(2).all(|w| w[0] < w[1])
        && pending.windows(2).all(|w| w[0].0 < w[1].0);
    let mut p_cur = 0usize;
    for (i, (&index, record)) in indices.iter().zip(records.iter()).enumerate() {
        let current = match &stamps[i] {
            Some(snap) => {
                same_record(&snap.record, record)
                    && stamp_current(
                        snap.fixed_null,
                        snap.direct_pool,
                        snap.memory,
                        snap.epoch,
                        snap.resources,
                        memory,
                        epoch,
                        versions,
                        epoch_drift_ok,
                    )
            }
            None => same_record(record, &[0; 12]) || skip_foreign(i, record),
        };
        if current {
            continue;
        }
        let pending_hit = if !has_pending {
            false
        } else if monotonic {
            while p_cur < pending.len() && pending[p_cur].0 < index {
                p_cur += 1;
            }
            pending
                .get(p_cur)
                .is_some_and(|(idx, rec, mem, res)| {
                    *idx == index && rec == record && *mem == memory && *res == epoch
                })
        } else {
            pending.iter().any(|(idx, rec, mem, res)| {
                *idx == index && rec == record && *mem == memory && *res == epoch
            })
        };
        if !pending_hit {
            out.push(i);
        }
    }
}

fn same_record(a: &[u8; 12], b: &[u8; 12]) -> bool {
    a == b
}

fn stamp_current(
    fixed_null: bool,
    direct_pool: bool,
    stamp_memory: u64,
    stamp_epoch: u64,
    stamp_resources: Option<(usize, u64)>,
    memory: u64,
    epoch: u64,
    versions: &baremetal_core::fast_hash::HashMap<usize, u64>,
    epoch_drift_ok: bool,
) -> bool {
    let _ = epoch_drift_ok;
    if fixed_null {
        return true;
    }
    if stamp_memory != memory {
        return false;
    }
    if direct_pool {
        return true;
    }
    if stamp_epoch == epoch {
        return true;
    }
    if let Some((key, version)) = stamp_resources
        && versions.get(&key).copied().unwrap_or(0) == version
    {
        return true;
    }
    false
}

pub(crate) fn check_sets_equal(a: &[usize], b: &[usize]) -> bool {
    a == b
}

pub(crate) fn select_cost_us(n: usize, per_ns: u64) -> u64 {
    (n as u64).saturating_mul(per_ns) / 1_000
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as Ord};
    use std::sync::{Arc, Barrier, Mutex};

    fn snap(record: [u8; 12], epoch: u64) -> StampSnap {
        StampSnap {
            record,
            memory: 1,
            fixed_null: false,
            direct_pool: false,
            resources: None,
            epoch,
        }
    }

    #[test]
    fn offlock_prep_defaults_off() {
        assert_eq!(mode(), Mode::Off);
        assert!(!enabled());
    }

    #[test]
    fn title_split_defaults_off_matching_base() {
        // Unset in unit tests → opt-in only; base `dcb818631` path when both switches off.
        assert!(
            !title_split_enabled() || std::env::var_os("BAREMETAL_TITLE_SPLIT").is_some(),
            "unset BAREMETAL_TITLE_SPLIT must leave title_split off (base path)"
        );
        // Flag-off values must not enable unlock (exact unchanged with_title_unlocked path).
        assert!(!title_split_from_env(None));
        assert!(!title_split_from_env(Some("0")));
        assert!(!title_split_from_env(Some("off")));
        assert!(!title_split_from_env(Some("false")));
        assert!(title_split_from_env(Some("1")));
    }

    #[test]
    fn select_skips_matching_stamp_and_pending() {
        let indices = vec![0usize, 1, 2];
        let records = vec![[1; 12], [2; 12], [3; 12]];
        let stamps = vec![Some(snap([1; 12], 5)), None, Some(snap([9; 12], 5))];
        let pending = vec![(2usize, [3; 12], 1u64, 5u64)];
        let versions = baremetal_core::fast_hash::HashMap::default();
        let got = select_changed(
            &indices,
            &records,
            &stamps,
            &pending,
            1,
            5,
            &versions,
            false,
        );
        assert_eq!(got, vec![1]);
    }

    #[test]
    fn check_sets_detect_mismatch() {
        assert!(check_sets_equal(&[0, 2], &[0, 2]));
        assert!(!check_sets_equal(&[0, 2], &[0, 1]));
    }

    #[test]
    fn offline_world_select_estimate() {
        const N: usize = 78_463;
        const PER_NS: u64 = 180;
        let locked_us = select_cost_us(N, PER_NS);
        assert!(locked_us > 10_000, "model should show >10 ms select: {locked_us}");
        eprintln!(
            "ESTIMATE offlock_prep select: locked {locked_us} us -> offlock 0 us \
             (TITLE released for remirror scan share of ~78k entries)"
        );
    }

    #[test]
    fn gate_blocks_until_leave() {
        assert!(!gate_busy());
        gate_enter();
        assert!(gate_busy());
        gate_leave();
        assert!(!gate_busy());
    }

    #[test]
    fn toctou_window_lets_naive_hold_title_during_prep() {
        while gate_busy() {
            gate_leave();
        }
        // Deterministic TOCTOU: wait sees idle, prep enters, naive lock proceeds while busy.
        wait_gate();
        assert!(!gate_busy());
        gate_enter();
        assert!(gate_busy(), "prep active after enter");
        // Naive path would TITLE.lock() here without re-check:
        assert!(gate_busy(), "naive acquire would hold TITLE while prep_active");
        gate_leave();
        assert!(!gate_busy());
    }

    #[test]
    fn fixed_acquire_retries_when_prep_enters_after_wait() {
        while gate_busy() {
            gate_leave();
        }
        let title = Arc::new(Mutex::new(0u32));
        let held_during_prep = Arc::new(AtomicU64::new(0));
        let injected = Arc::new(AtomicBool::new(false));

        // Inject prep inside lock() on the first attempt; leave it when that guard is unlocked.
        let title2 = Arc::clone(&title);
        let held = Arc::clone(&held_during_prep);
        let injected2 = Arc::clone(&injected);
        with_title_respecting_gate(
            || {
                if !injected2.swap(true, Ord::AcqRel) {
                    gate_enter();
                }
                title2.lock().unwrap_or_else(|e| e.into_inner())
            },
            |g| {
                drop(g);
                // End the injected prep so the retry's wait_gate can proceed.
                if gate_busy() {
                    gate_leave();
                }
            },
            |g| {
                **g += 1;
                if gate_busy() {
                    held.fetch_add(1, Ord::Relaxed);
                }
            },
        );
        assert_eq!(held_during_prep.load(Ord::Relaxed), 0);
        assert_eq!(*title.lock().unwrap(), 1);
        assert!(!gate_busy());
    }

    #[test]
    fn prep_gate_title_acquire_stress_rejects_toctou() {
        while gate_busy() {
            gate_leave();
        }
        const WATCHDOG: std::time::Duration = std::time::Duration::from_secs(10);
        const ROUNDS: u32 = 200;
        let started = std::time::Instant::now();
        let title = Arc::new(Mutex::new(false));
        let holding_during_prep = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        // Prep models unlock_while: hold TITLE → gate_enter → drop TITLE → work → re-lock → leave.
        for _ in 0..2 {
            let title = Arc::clone(&title);
            let stop = Arc::clone(&stop);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let mut i = 0u32;
                while !stop.load(Ord::Relaxed) && i < ROUNDS && started.elapsed() < WATCHDOG {
                    // Take TITLE via the same re-check loop waiters use.
                    with_title_respecting_gate(
                        || title.lock().unwrap_or_else(|e| e.into_inner()),
                        |g| drop(g),
                        |g| {
                            **g = true;
                            gate_enter();
                            **g = false;
                        },
                    );
                    // TITLE released by unlock above; gate still held — off-lock work.
                    std::thread::yield_now();
                    let mut g = title.lock().unwrap_or_else(|e| e.into_inner());
                    *g = true;
                    *g = false;
                    drop(g);
                    gate_leave();
                    i += 1;
                }
            }));
        }
        for _ in 0..2 {
            let title = Arc::clone(&title);
            let holding_during_prep = Arc::clone(&holding_during_prep);
            let stop = Arc::clone(&stop);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let mut i = 0u32;
                while !stop.load(Ord::Relaxed) && i < ROUNDS && started.elapsed() < WATCHDOG {
                    with_title_respecting_gate(
                        || {
                            let mut g = title.lock().unwrap_or_else(|e| e.into_inner());
                            *g = true;
                            g
                        },
                        |mut g| {
                            *g = false;
                        },
                        |g| {
                            assert!(**g);
                            if gate_busy() {
                                holding_during_prep.fetch_add(1, Ord::Relaxed);
                            }
                        },
                    );
                    i += 1;
                }
                stop.store(true, Ord::Relaxed);
            }));
        }
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for h in handles {
                let _ = h.join();
            }
            let _ = done_tx.send(());
        });
        if done_rx.recv_timeout(WATCHDOG).is_err() {
            stop.store(true, Ord::Relaxed);
            while gate_busy() {
                gate_leave();
            }
            panic!("stress watchdog: threads did not finish within {WATCHDOG:?}");
        }
        while gate_busy() {
            gate_leave();
        }
        assert!(
            started.elapsed() <= WATCHDOG,
            "stress exceeded watchdog ({:?})",
            started.elapsed()
        );
        assert_eq!(
            holding_during_prep.load(Ord::Relaxed),
            0,
            "fixed acquire must never hold TITLE while prep_active"
        );
    }

    #[test]
    fn offlock_select_uses_ordered_slot_count_not_full_table_span() {
        assert!(!should_use_offlock_select(true, false, 1));
        assert!(!should_use_offlock_select(true, false, 3));
        assert!(!should_use_offlock_select(true, false, 127));
        assert!(should_use_offlock_select(true, false, 128));
        assert!(should_use_offlock_select(true, true, 1));
        assert!(!should_use_offlock_select(false, false, 512));
        assert!(!should_use_offlock_select(false, true, 512));
    }

    #[test]
    fn should_unlock_parallel_prep_gates_on_flag_and_candidates() {
        assert!(!should_unlock_parallel_prep(false, 0));
        assert!(!should_unlock_parallel_prep(false, 64));
        assert!(!should_unlock_parallel_prep(true, 0));
        assert!(!should_unlock_parallel_prep(true, 1));
        assert!(!should_unlock_parallel_prep(true, 63));
        assert!(should_unlock_parallel_prep(true, 64));
    }

    #[test]
    fn should_unlock_parallel_remirror_skips_small_spans() {
        assert!(!should_unlock_parallel_remirror(false, 1024));
        assert!(!should_unlock_parallel_remirror(true, 128));
        assert!(!should_unlock_parallel_remirror(true, 511));
        assert!(should_unlock_parallel_remirror(true, 512));
        assert!(should_unlock_parallel_remirror(true, 768));
    }

    #[test]
    fn prefer_parallel_ordered_guest_gates_on_threshold_and_safety() {
        assert!(!prefer_parallel_ordered_guest(false, true, true, true, 0));
        assert!(!prefer_parallel_ordered_guest(false, true, true, true, 255));
        assert!(prefer_parallel_ordered_guest(false, true, true, true, 256));
        assert!(prefer_parallel_ordered_guest(false, true, true, true, 1024));
        assert!(!prefer_parallel_ordered_guest(true, true, true, true, 512));
        assert!(!prefer_parallel_ordered_guest(false, false, true, true, 512));
        assert!(!prefer_parallel_ordered_guest(false, true, false, true, 512));
        assert!(!prefer_parallel_ordered_guest(false, true, true, false, 512));
    }

    #[test]
    fn should_unlock_bake_scan_gates_on_flag_and_work_items() {
        assert!(!should_unlock_bake_scan(false, 128));
        assert!(!should_unlock_bake_scan(true, 0));
        assert!(!should_unlock_bake_scan(true, 23));
        assert!(should_unlock_bake_scan(true, 24));
        assert!(should_unlock_bake_scan(true, 512));
    }
}
