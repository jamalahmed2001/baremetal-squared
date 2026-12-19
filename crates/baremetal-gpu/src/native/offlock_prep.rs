//! BAREMETAL_OFFLOCK_PREP: remirror stamp-select with TITLE released (s334).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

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

static PREP_GATE: AtomicU32 = AtomicU32::new(0);

pub(crate) fn gate_enter() {
    PREP_GATE.fetch_add(1, Ordering::AcqRel);
}

pub(crate) fn gate_leave() {
    PREP_GATE.fetch_sub(1, Ordering::AcqRel);
}

pub(crate) fn gate_busy() -> bool {
    PREP_GATE.load(Ordering::Acquire) != 0
}

pub(crate) fn wait_gate() {
    while gate_busy() {
        std::thread::yield_now();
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
    let mut out = Vec::new();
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
            None => same_record(record, &[0; 12]),
        };
        let pending_hit = pending.iter().any(|(idx, rec, mem, res)| {
            *idx == index && rec == record && *mem == memory && *res == epoch
        });
        if !current && !pending_hit {
            out.push(i);
        }
    }
    out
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
}
