//! `VICTORY_MAPPED_READ`: title reads via PoolTable (no mach_vm when mapped).

use std::sync::OnceLock;

use super::memory::PoolTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Use,
    Check,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_MAPPED_READ").ok().as_deref() {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some(_) => Mode::Use,
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "VICTORY_MAPPED_READ: title reads via PoolTable (no mach_vm_read_overwrite when mapped)"
            );
        }
        m
    })
}

pub(crate) fn wanted() -> bool {
    mode() != Mode::Off
}

pub(crate) fn on() -> bool {
    mode() == Mode::Use
}

pub(crate) fn checking() -> bool {
    mode() == Mode::Check
}

/// Whether `[at, at + len)` is fully covered by the host map table at a stable generation.
pub(crate) fn span_mapped(memory: &PoolTable, at: u64, len: u64) -> bool {
    if len == 0 {
        return true;
    }
    let before = memory.generation();
    if !memory.fully_mapped(at, len) {
        return false;
    }
    memory.generation() == before
}

/// Direct memcpy of a host-mapped title span.
pub(crate) fn copy_mapped(at: usize, out: &mut [u8]) {
    // SAFETY: caller established the range is host-mapped; generation recheck fails closed.
    unsafe {
        std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), out.len());
    }
}

/// Fills `out` from title `at` when the pool table covers the whole range (no kernel, no zero-fill).
/// `None` = not fully mapped or generation moved → caller uses `safe_read`.
pub(crate) fn read_whole(memory: &PoolTable, at: usize, out: &mut [u8]) -> Option<bool> {
    let before = memory.generation();
    let whole = memory.read_mapped_whole_with(at, out, |span_at, dst| {
        copy_mapped(span_at, dst);
        true
    })?;
    if memory.generation() != before {
        return None;
    }
    Some(whole)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};

    fn pool(id: usize) -> PoolInfo {
        PoolInfo {
            id,
            base: 0x1000_0000 * id,
            len: 0x100_0000,
            memory_entry: None,
        }
    }

    #[test]
    fn span_mapped_tracks_host_maps_without_kernel() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x8000_0000, 0x2_0000, &p, 0);
        assert!(span_mapped(&t, 0x8000_0000, 0x2_0000));
        assert!(!span_mapped(&t, 0x8000_0000, 0x3_0000));
        assert!(!span_mapped(&t, 0x8001_0000, 0x2_0000));
    }

    #[test]
    fn read_whole_copies_without_zero_fill_and_fails_closed_on_gap() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x8000_0000, 0x1_0000, &p, 0);
        t.mapped(0x8002_0000, 0x1_0000, &p, 0x1_0000);

        let mut gap = vec![0xAAu8; 0x3_0000];
        assert!(read_whole(&t, 0x8000_0000, &mut gap).is_none(), "gap ⇒ None, no zero-fill");
        assert!(gap.iter().all(|&b| b == 0xAA), "buffer untouched on refuse");

        let mut pages = vec![0u8; 0x2000];
        for (i, b) in pages.iter_mut().enumerate() {
            *b = (i.wrapping_mul(17) & 0xff) as u8;
        }
        let at = pages.as_mut_ptr() as usize;
        let p2 = PoolInfo {
            id: 2,
            base: at,
            len: pages.len(),
            memory_entry: None,
        };
        let t2 = PoolTable::default();
        t2.pool_created(&p2);
        t2.mapped(at, 0x2000, &p2, 0);
        let mut out = vec![0u8; 0x1800];
        assert_eq!(read_whole(&t2, at + 0x100, &mut out), Some(true));
        assert_eq!(out, pages[0x100..0x100 + 0x1800]);
    }

    #[test]
    fn fully_mapped_false_after_unmap() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x8000_0000, 0x2_0000, &p, 0);
        assert!(t.fully_mapped(0x8000_0000, 0x2_0000));
        t.unmapped(0x8001_0000, 0x1_0000);
        assert!(!t.fully_mapped(0x8000_0000, 0x2_0000));
        assert!(t.fully_mapped(0x8000_0000, 0x1_0000));
    }
}
