//! `VICTORY_MAPPED_READ`: title reads via PoolTable (no mach_vm when mapped).
//!
//! Rule: every in-place title read goes through [`with_pinned_title`] (pin → leaf read → unpin).
//! A pinned reader takes no lock and never waits. Anything that cannot pin uses `safe_read`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use super::memory::PoolTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Use,
    Check,
}

static CHECKS: AtomicU64 = AtomicU64::new(0);
static AGREES: AtomicU64 = AtomicU64::new(0);
static RACES: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);

fn note_check(outcome: CheckCompare) {
    CHECKS.fetch_add(1, Ordering::Relaxed);
    match outcome {
        CheckCompare::Agree => {
            AGREES.fetch_add(1, Ordering::Relaxed);
        }
        CheckCompare::Race => {
            RACES.fetch_add(1, Ordering::Relaxed);
        }
        CheckCompare::Persistent => {
            ERRORS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

extern "C" fn print_check_summary() {
    let checks = CHECKS.load(Ordering::Relaxed);
    if checks == 0 {
        return;
    }
    tracing::warn!(
        checks,
        agree = AGREES.load(Ordering::Relaxed),
        race = RACES.load(Ordering::Relaxed),
        error = ERRORS.load(Ordering::Relaxed),
        "VICTORY_MAPPED_READ=check summary"
    );
}

fn install_check_summary() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        // SAFETY: libc atexit; handler only loads atomics and logs.
        unsafe extern "C" {
            fn atexit(f: Option<unsafe extern "C" fn()>) -> i32;
        }
        unsafe {
            let _ = atexit(Some(print_check_summary));
        }
    });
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
        if m == Mode::Check {
            install_check_summary();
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
    #[cfg(target_os = "macos")]
    if super::title_tex_release::wanted() {
        super::title_tex_release::ensure_present(at, len);
    }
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

/// Result of a `=check` compare of `safe_read` vs title memcpy under one pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckCompare {
    /// Both passes agreed on the first try (quiet span).
    Agree,
    /// Title memory moved between passes — keep the direct (mapped) view; not an ERROR.
    Race,
    /// Both sides stable across re-read and still unequal — real mismatch (fail closed to safe).
    Persistent,
}

/// After a disagreeing first pass: race if either side moved or the re-read settled; ERROR only
/// when both snapshots are unchanged and still unequal.
pub(crate) fn classify_check(
    safe1: &[u8],
    direct1: &[u8],
    ok2: bool,
    safe2: &[u8],
    direct2: &[u8],
) -> CheckCompare {
    if ok2 && safe2 == direct2 {
        return CheckCompare::Race;
    }
    if ok2 && (safe2 != safe1 || direct2 != direct1) {
        return CheckCompare::Race;
    }
    CheckCompare::Persistent
}

/// Under one pin: `safe_read` into `out`, memcpy into a side buffer, compare.
/// A title write between the two passes is a compare race — re-read both; if either side still
/// moves, keep direct. Mapping cannot change while pinned.
pub(crate) fn compare_safe_and_direct_under_pin(
    at: usize,
    out: &mut [u8],
    between_first_passes: impl FnOnce(),
) -> CheckCompare {
    let mut direct = vec![0u8; out.len()];
    let safe_ok = crate::native::safe_read(at as *const u8, out);
    between_first_passes();
    copy_mapped(at, &mut direct);
    if safe_ok && out == direct.as_slice() {
        return CheckCompare::Agree;
    }
    let safe1 = out.to_vec();
    let direct1 = direct;
    let mut safe2 = vec![0u8; out.len()];
    let mut direct2 = vec![0u8; out.len()];
    let ok2 = crate::native::safe_read(at as *const u8, &mut safe2);
    copy_mapped(at, &mut direct2);
    let outcome = classify_check(&safe1, &direct1, ok2, &safe2, &direct2);
    match outcome {
        CheckCompare::Agree => {}
        CheckCompare::Race => out.copy_from_slice(&direct2),
        CheckCompare::Persistent if ok2 => out.copy_from_slice(&safe2),
        CheckCompare::Persistent => {}
    }
    outcome
}

/// `VICTORY_MAPPED_READ=check` prepare path: pin, compare safe vs direct, stable re-read on
/// disagreement. `None` = cannot pin → caller falls back. Race keeps direct; Persistent keeps safe.
pub(crate) fn check_read_whole(memory: &PoolTable, at: usize, out: &mut [u8]) -> Option<bool> {
    with_pinned_title(memory, at, out.len(), || {
        let outcome = compare_safe_and_direct_under_pin(at, out, || {});
        note_check(outcome);
        match outcome {
            CheckCompare::Agree | CheckCompare::Race => true,
            CheckCompare::Persistent => {
                tracing::error!(
                    at = format_args!("{at:#x}"),
                    len = out.len(),
                    "VICTORY_MAPPED_READ=check mismatch; using safe_read"
                );
                true
            }
        }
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

    #[test]
    fn check_compare_race_cleared_by_stable_reread() {
        let mut pages = vec![0x11u8; 0x1000];
        let at = pages.as_mut_ptr() as usize;
        let t = PoolTable::default();
        let p = PoolInfo {
            id: 9,
            base: at,
            len: pages.len(),
            memory_entry: None,
        };
        t.pool_created(&p);
        t.mapped(at, 0x1000, &p, 0);

        let mut out = vec![0u8; 0x800];
        let outcome = with_pinned_title(&t, at, out.len(), || {
            compare_safe_and_direct_under_pin(at, &mut out, || {
                pages[..0x800].fill(0x22);
            })
        });
        assert_eq!(outcome, Some(CheckCompare::Race), "settled re-read is a race, not ERROR");
        assert!(out.iter().all(|&b| b == 0x22), "out keeps the direct/fresh bytes");
    }

    #[test]
    fn classify_moving_between_passes_is_race_not_error() {
        let safe1 = [1u8, 1, 1, 1];
        let direct1 = [2u8, 2, 2, 2];
        let safe2 = [3u8, 3, 3, 3];
        let direct2 = [4u8, 4, 4, 4];
        assert_eq!(
            classify_check(&safe1, &direct1, true, &safe2, &direct2),
            CheckCompare::Race
        );
    }

    #[test]
    fn classify_frozen_unequal_is_persistent_error() {
        let safe = [1u8, 1, 1, 1];
        let direct = [2u8, 2, 2, 2];
        assert_eq!(
            classify_check(&safe, &direct, true, &safe, &direct),
            CheckCompare::Persistent
        );
    }

    #[test]
    fn check_read_whole_agrees_on_quiet_mapped_span() {
        let mut pages = vec![0x33u8; 0x1000];
        let at = pages.as_mut_ptr() as usize;
        let t = PoolTable::default();
        let p = PoolInfo {
            id: 10,
            base: at,
            len: pages.len(),
            memory_entry: None,
        };
        t.pool_created(&p);
        t.mapped(at, 0x1000, &p, 0);
        let mut out = vec![0u8; 0x400];
        assert_eq!(check_read_whole(&t, at, &mut out), Some(true));
        assert_eq!(out, pages[..0x400]);
        let _ = pages;
    }
}
