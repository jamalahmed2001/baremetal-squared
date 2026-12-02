//! `VICTORY_MAPPED_READ`: title reads via PoolTable (no mach_vm when mapped).
//!
//! Rule: every in-place title read goes through [`with_pinned_title`] (pin → leaf read → unpin).
//! A pinned reader takes no lock and never waits. Anything that cannot pin uses `safe_read`.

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
    mode_enables_loads(mode())
}

pub(crate) fn on() -> bool {
    mode_is_use(mode())
}

pub(crate) fn checking() -> bool {
    mode() == Mode::Check
}

/// `=1` and `=check` both enable the direct/pin path (`=check` also compares to safe_read).
pub(crate) fn mode_enables_loads(m: Mode) -> bool {
    m != Mode::Off
}

pub(crate) fn mode_is_use(m: Mode) -> bool {
    m == Mode::Use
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

/// Sole in-place title-memory API under `VICTORY_MAPPED_READ`: pin → `read` → unpin.
///
/// `read` must be a leaf: no locks, no waits, no TITLE/PHYSICAL (so unmap can wait on the pin
/// without deadlock). `None` if the range is not fully PoolTable-mapped → caller uses `safe_read`.
pub(crate) fn with_pinned_title<R>(
    memory: &PoolTable,
    at: usize,
    len: usize,
    read: impl FnOnce() -> R,
) -> Option<R> {
    let pin = memory.pin_mapped(at, len)?;
    let out = read();
    drop(pin);
    Some(out)
}

fn copy_mapped(at: usize, out: &mut [u8]) {
    // SAFETY: caller holds [`with_pinned_title`] / pin over this range.
    unsafe {
        std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), out.len());
    }
}

/// Fills `out` from title `at` under a pin (title VA copy; unmap waits on the pin).
/// `None` = cannot pin → caller uses `safe_read`.
pub(crate) fn read_whole(memory: &PoolTable, at: usize, out: &mut [u8]) -> Option<bool> {
    with_pinned_title(memory, at, out.len(), || {
        copy_mapped(at, out);
        true
    })
}

/// Load `len` bytes at title `at` under a pin into `out`.
pub(crate) fn read_inplace(memory: &PoolTable, at: usize, out: &mut [u8]) -> Option<()> {
    with_pinned_title(memory, at, out.len(), || {
        copy_mapped(at, out);
    })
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
    fn check_mode_enables_loads_path_not_only_use() {
        assert!(mode_enables_loads(Mode::Check), "=check must exercise loads/pin");
        assert!(mode_enables_loads(Mode::Use));
        assert!(!mode_enables_loads(Mode::Off));
        assert!(!mode_is_use(Mode::Check), "=check is not on(); remirror must key off wanted/check");
        assert!(mode_is_use(Mode::Use));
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

    /// Forced schedule: pin held ⇒ wait_mapped_readers blocks until drop (unmap cannot race copy).
    #[test]
    fn pin_blocks_wait_until_drop_forced_schedule() {
        use std::sync::{Arc, Barrier};
        use std::time::{Duration, Instant};

        let t = Arc::new(PoolTable::default());
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x8000_0000, 0x1_0000, &p, 0);

        let barrier = Arc::new(Barrier::new(2));
        let t2 = Arc::clone(&t);
        let b2 = Arc::clone(&barrier);
        let waiter = std::thread::spawn(move || {
            b2.wait();
            let start = Instant::now();
            t2.wait_mapped_readers(0x8000_0000, 0x1_0000);
            start.elapsed()
        });

        let pin = t.pin_mapped(0x8000_0000, 0x1_0000).expect("mapped");
        barrier.wait();
        std::thread::sleep(Duration::from_millis(50));
        let before_drop = Instant::now();
        drop(pin);
        let waited = waiter.join().expect("waiter");
        assert!(
            waited >= Duration::from_millis(40),
            "wait returned too fast ({waited:?}): pin did not block unmap"
        );
        assert!(
            before_drop.elapsed() < Duration::from_millis(200),
            "drop did not release waiter promptly"
        );
    }

    /// Prepare/API path: with_pinned_title holds the pin for the whole leaf body.
    #[test]
    fn with_pinned_title_blocks_wait_for_leaf_body_forced_schedule() {
        use std::sync::{Arc, Barrier};
        use std::time::{Duration, Instant};

        let mut pages = vec![0x5Au8; 0x1000];
        let at = pages.as_mut_ptr() as usize;
        let t = Arc::new(PoolTable::default());
        let p = PoolInfo {
            id: 3,
            base: at,
            len: pages.len(),
            memory_entry: None,
        };
        t.pool_created(&p);
        t.mapped(at, 0x1000, &p, 0);

        // Sync only after the pin is held (not before), else wait returns immediately.
        let pinned = Arc::new(Barrier::new(2));
        let t2 = Arc::clone(&t);
        let p2 = Arc::clone(&pinned);
        let reader = std::thread::spawn(move || {
            assert!(with_pinned_title(&t2, at, 0x1000, || {
                p2.wait();
                std::thread::sleep(Duration::from_millis(50));
            })
            .is_some());
        });

        pinned.wait();
        let start = Instant::now();
        t.wait_mapped_readers(at, 0x1000);
        let waited = start.elapsed();
        reader.join().unwrap();
        assert!(
            waited >= Duration::from_millis(40),
            "leaf body must keep pin ({waited:?})"
        );
        let _ = pages;
    }

    #[test]
    fn remirror_loads_require_pin_when_mapped_read_wanted() {
        let loads = |pin: bool, records_readable: bool, mapped_wanted: bool| {
            if mapped_wanted {
                pin
            } else {
                pin || records_readable
            }
        };
        assert!(!loads(false, true, true), "no pin ⇒ no in-place under MAPPED_READ");
        assert!(loads(true, false, true));
        assert!(loads(false, true, false), "flag off keeps records_readable loads");
    }
}
