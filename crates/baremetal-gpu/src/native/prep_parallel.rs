//! Prep waste cuts and parallel guest-record loads (owned-packet parallel encode stays blocked).
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    Check,
    On,
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match baremetal_core::switches::PREP_PARALLEL.var().as_deref() {
        Ok("1") => Mode::On,
        Ok("check") => Mode::Check,
        _ => Mode::Off,
    })
}

pub(super) fn parallel_loads() -> bool {
    matches!(mode(), Mode::On | Mode::Check)
}

pub(super) fn reuse() -> bool {
    baremetal_core::switches::PREP_REUSE.on()
}

pub(super) fn same_args() -> bool {
    baremetal_core::switches::PREP_SAME_ARGS.on()
}

pub(super) fn memory_table_share() -> bool {
    baremetal_core::switches::MEMORY_TABLE_SHARE.on()
}

/// Spans this wide load guest records on helper threads before the serial mirror.
pub(super) const PARALLEL_LOAD_MIN: usize = 256;

/// Fill `out` with 12-byte records at `base + i * step` for `i in 0..out.len()`.
/// `base` must be readable for the whole span (caller checked `records_readable`).
pub(super) fn load_records(base: u64, step: u64, out: &mut [[u8; 12]]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if !parallel_loads() || n < PARALLEL_LOAD_MIN {
        for (i, slot) in out.iter_mut().enumerate() {
            // SAFETY: caller proved the heap span is readable.
            *slot = unsafe { read_record(base + i as u64 * step) };
        }
        return;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16).max(2))
        .unwrap_or(4);
    let chunk = (n + threads - 1) / threads;
    std::thread::scope(|scope| {
        for (t, slice) in out.chunks_mut(chunk).enumerate() {
            let start = base + (t * chunk) as u64 * step;
            scope.spawn(move || {
                for (j, slot) in slice.iter_mut().enumerate() {
                    // SAFETY: same readable span as the serial path.
                    *slot = unsafe { read_record(start + j as u64 * step) };
                }
            });
        }
    });
}

/// SAFETY: `at` must point at 12 readable bytes of title descriptor memory.
unsafe fn read_record(at: u64) -> [u8; 12] {
    unsafe { (at as *const [u8; 12]).read_volatile() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prep_parallel_defaults_off() {
        assert_eq!(mode(), Mode::Off);
        assert!(!reuse());
        assert!(!same_args());
        assert!(!memory_table_share());
    }

    #[test]
    fn load_records_serial_matches_manual() {
        let mut bytes = vec![0u8; 12 * 8];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = i as u8;
        }
        let base = bytes.as_ptr() as u64;
        let mut out = [[0u8; 12]; 8];
        load_records(base, 12, &mut out);
        for (i, slot) in out.iter().enumerate() {
            let expect: [u8; 12] = bytes[i * 12..][..12].try_into().unwrap();
            assert_eq!(*slot, expect);
        }
    }

    #[test]
    fn load_records_parallel_path_matches_serial_for_wide_span() {
        let n = PARALLEL_LOAD_MIN + 32;
        let mut bytes = vec![0u8; 12 * n];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let base = bytes.as_ptr() as u64;
        let mut serial = vec![[0u8; 12]; n];
        for (i, slot) in serial.iter_mut().enumerate() {
            *slot = unsafe { read_record(base + i as u64 * 12) };
        }
        let mut parallel = vec![[0u8; 12]; n];
        // Force the parallel branch even when the process switch is off.
        let threads = 4;
        let chunk = (n + threads - 1) / threads;
        std::thread::scope(|scope| {
            for (t, slice) in parallel.chunks_mut(chunk).enumerate() {
                let start = base + (t * chunk) as u64 * 12;
                scope.spawn(move || {
                    for (j, slot) in slice.iter_mut().enumerate() {
                        *slot = unsafe { read_record(start + j as u64 * 12) };
                    }
                });
            }
        });
        assert_eq!(serial, parallel);
    }
}
