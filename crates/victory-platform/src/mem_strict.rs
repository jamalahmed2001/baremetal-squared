//! `VICTORY_MEM_STRICT=1|check`: zero on recommit, VA quarantine, clamp past-end (off by default).
//!
//! `=check` keeps flag-off live behaviour, runs On’s decisions on a shadow, and panics on a difference.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemStrictMode {
    Off,
    Check,
    On,
}

impl MemStrictMode {
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v == "1" || v.eq_ignore_ascii_case("on") => Self::On,
            Some(v) if v.eq_ignore_ascii_case("check") => Self::Check,
            _ => Self::Off,
        }
    }

    pub fn configured() -> Self {
        static MODE: OnceLock<MemStrictMode> = OnceLock::new();
        *MODE.get_or_init(|| Self::from_env_value(std::env::var("VICTORY_MEM_STRICT").ok().as_deref()))
    }

    pub fn applies(self) -> bool {
        matches!(self, Self::Check | Self::On)
    }
}

static FRESH_NONZERO: AtomicU64 = AtomicU64::new(0);
static WRITE_PAST: AtomicU64 = AtomicU64::new(0);
static QUARANTINED: AtomicU64 = AtomicU64::new(0);
static CHECK_MISMATCH: AtomicU64 = AtomicU64::new(0);

const QUARANTINE_HOLD: Duration = Duration::from_secs(2);
const QUARANTINE_CAP: usize = 64;

struct QuarantineEntry {
    base: usize,
    len: usize,
    at: Instant,
}

static QUARANTINE: Mutex<VecDeque<QuarantineEntry>> = Mutex::new(VecDeque::new());
/// VAs On would still hold after Check took the Off (immediate release) path.
static SHADOW_QUARANTINE: Mutex<VecDeque<QuarantineEntry>> = Mutex::new(VecDeque::new());

pub fn fresh_nonzero_count() -> u64 {
    FRESH_NONZERO.load(Ordering::Relaxed)
}

pub fn write_past_count() -> u64 {
    WRITE_PAST.load(Ordering::Relaxed)
}

pub fn quarantined_count() -> u64 {
    QUARANTINED.load(Ordering::Relaxed)
}

pub fn check_mismatch_count() -> u64 {
    CHECK_MISMATCH.load(Ordering::Relaxed)
}

fn check_mismatch(site: &str, detail: &str) -> ! {
    CHECK_MISMATCH.fetch_add(1, Ordering::Relaxed);
    panic!("VICTORY_MEM_STRICT=check mismatch at {site}: {detail}");
}

/// Whether zeroing `[addr, addr+len)` is safe (no other live mapping of these pages).
///
/// Default true (anonymous). `victory-hle` registers a checker over the physical-page
/// `shown` table so aliased pool pages refuse zero (same rule as decommit).
pub type MayZeroChecker = unsafe fn(addr: *mut u8, len: usize) -> bool;

static MAY_ZERO: OnceLock<MayZeroChecker> = OnceLock::new();

pub fn set_may_zero_checker(f: MayZeroChecker) {
    let _ = MAY_ZERO.set(f);
}

/// # Safety
/// `addr` must cover `len` readable/writable bytes of a title mapping the caller owns.
pub unsafe fn may_zero_range(addr: *mut u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    match MAY_ZERO.get() {
        // SAFETY: checker contract matches the caller’s mapping.
        Some(f) => unsafe { f(addr, len) },
        None => true,
    }
}

/// # Safety
/// `[addr, addr+len)` must be mapped writable by the caller.
pub unsafe fn after_fresh_commit(addr: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    let mode = MemStrictMode::configured();
    if mode == MemStrictMode::Off {
        return;
    }
    // Page-sized steps so may_zero / On zero / check probe agree over the whole range.
    let page = crate::mem::page_size().max(1);
    let mut off = 0usize;
    while off < len {
        let at = (addr as usize).wrapping_add(off);
        let n = {
            let mis = at % page;
            if mis == 0 {
                page.min(len - off)
            } else {
                (page - mis).min(len - off)
            }
        };
        // SAFETY: within the caller's mapping.
        let p = unsafe { addr.add(off) };
        // SAFETY: as above.
        let allowed = unsafe { may_zero_range(p, n) };
        match mode {
            MemStrictMode::Off => {}
            MemStrictMode::On => {
                if allowed {
                    // SAFETY: writable fresh commit range; alone (or anonymous).
                    unsafe { std::ptr::write_bytes(p, 0, n) };
                }
            }
            MemStrictMode::Check => {
                // Off leaves bytes; On zeros only when may_zero. Whole chunk, not a 4 KiB sample.
                // SAFETY: readable mapping.
                let stale = unsafe { page_has_nonzero(p, n) };
                if allowed && stale {
                    FRESH_NONZERO.fetch_add(1, Ordering::Relaxed);
                    check_mismatch(
                        "after_fresh_commit",
                        &format!("On would zero non-zero fresh page at {p:p} len={n:#x}"),
                    );
                }
            }
        }
        off += n;
    }
}

/// Off returns `len`; On clamps. Check panics when they differ (live stays Off).
pub fn clamp_write_len(site: &'static str, base: usize, len: usize, alloc_len: usize) -> usize {
    match MemStrictMode::configured() {
        MemStrictMode::Off => len,
        MemStrictMode::On => {
            if len <= alloc_len {
                return len;
            }
            WRITE_PAST.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "victory: VICTORY_MEM_STRICT write past end site={site} base={base:#x} len={len:#x} alloc={alloc_len:#x}"
            );
            alloc_len
        }
        MemStrictMode::Check => {
            if len > alloc_len {
                WRITE_PAST.fetch_add(1, Ordering::Relaxed);
                check_mismatch(
                    site,
                    &format!(
                        "On would clamp write past end base={base:#x} len={len:#x} alloc={alloc_len:#x}"
                    ),
                );
            }
            len
        }
    }
}

/// Off: false. On: true when pads (force staging). Check panics when On would stage.
pub fn note_wrap_past(site: &'static str, pad_before: usize, pad_after: usize) -> bool {
    let pads = pad_before > 0 || pad_after > 0;
    match MemStrictMode::configured() {
        MemStrictMode::Off => false,
        MemStrictMode::On => {
            if !pads {
                return false;
            }
            WRITE_PAST.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "victory: VICTORY_MEM_STRICT wrap past end site={site} pad_before={pad_before} pad_after={pad_after}"
            );
            true
        }
        MemStrictMode::Check => {
            if pads {
                WRITE_PAST.fetch_add(1, Ordering::Relaxed);
                check_mismatch(
                    site,
                    &format!(
                        "On would stage wrap past end pad_before={pad_before} pad_after={pad_after}"
                    ),
                );
            }
            false
        }
    }
}

/// # Safety
/// As [`crate::mem::release`].
pub unsafe fn release_or_quarantine(addr: *mut u8, len: usize) -> std::io::Result<()> {
    flush_quarantine(false);
    flush_shadow_quarantine(false);
    if len == 0 {
        return Ok(());
    }
    match MemStrictMode::configured() {
        MemStrictMode::Off | MemStrictMode::Check => {
            if MemStrictMode::configured() == MemStrictMode::Check {
                // On would quarantine; record the shadow while live takes Off.
                let mut q = SHADOW_QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
                q.push_back(QuarantineEntry {
                    base: addr as usize,
                    len,
                    at: Instant::now(),
                });
                QUARANTINED.fetch_add(1, Ordering::Relaxed);
                if q.len() > QUARANTINE_CAP {
                    drop(q);
                    flush_shadow_quarantine(true);
                }
            }
            // SAFETY: forwarded (Off live path).
            unsafe { crate::mem::release(addr, len) }
        }
        MemStrictMode::On => {
            // SAFETY: caller owns the range.
            if let Err(e) = unsafe { crate::mem::protect(addr, len, crate::mem::Protect::NO_ACCESS) }
            {
                eprintln!("victory: MEM_STRICT quarantine protect failed ({e}); releasing");
                return unsafe { crate::mem::release(addr, len) };
            }
            crate::mem::note_mem_event("quarantine", addr as usize, len);
            let mut q = QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back(QuarantineEntry {
                base: addr as usize,
                len,
                at: Instant::now(),
            });
            QUARANTINED.fetch_add(1, Ordering::Relaxed);
            let over = q.len() > QUARANTINE_CAP;
            drop(q);
            if over {
                flush_quarantine(true);
            }
            Ok(())
        }
    }
}

/// Under `=check`, Off reused a VA that On would still quarantine → panic.
pub fn note_alloc(addr: usize, len: usize) {
    if MemStrictMode::configured() != MemStrictMode::Check || len == 0 {
        return;
    }
    flush_shadow_quarantine(false);
    let hit = {
        let q = SHADOW_QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
        let end = addr.saturating_add(len);
        q.iter().find_map(|e| {
            let e_end = e.base.saturating_add(e.len);
            (addr < e_end && e.base < end).then_some((e.base, e_end))
        })
    };
    if let Some((held, held_end)) = hit {
        let end = addr.saturating_add(len);
        check_mismatch(
            "alloc_reuse",
            &format!(
                "Off reused [{addr:#x},{end:#x}) while On would still quarantine [{held:#x},{held_end:#x})"
            ),
        );
    }
}

pub fn flush_quarantine(force: bool) {
    let mut q = QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    while let Some(front) = q.front() {
        if !force && now.duration_since(front.at) < QUARANTINE_HOLD {
            break;
        }
        let Some(entry) = q.pop_front() else { break };
        // SAFETY: held no-access since quarantine.
        let _ = unsafe { crate::mem::release(entry.base as *mut u8, entry.len) };
    }
}

fn flush_shadow_quarantine(force: bool) {
    let mut q = SHADOW_QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    while let Some(front) = q.front() {
        if !force && now.duration_since(front.at) < QUARANTINE_HOLD {
            break;
        }
        let _ = q.pop_front();
    }
}

/// # Safety
/// `addr` must cover `len` readable bytes. Scans the whole range (s175).
unsafe fn page_has_nonzero(addr: *const u8, len: usize) -> bool {
    let mut i = 0usize;
    // Word-stride then byte tail — still covers every byte of `len`.
    while i + std::mem::size_of::<usize>() <= len {
        // SAFETY: aligned or unaligned read within the mapping.
        let w = unsafe { addr.add(i).cast::<usize>().read_unaligned() };
        if w != 0 {
            return true;
        }
        i += std::mem::size_of::<usize>();
    }
    while i < len {
        // SAFETY: within the caller's mapping.
        if unsafe { addr.add(i).read() } != 0 {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses_off_check_on() {
        assert_eq!(MemStrictMode::from_env_value(None), MemStrictMode::Off);
        assert_eq!(MemStrictMode::from_env_value(Some("0")), MemStrictMode::Off);
        assert_eq!(MemStrictMode::from_env_value(Some("check")), MemStrictMode::Check);
        assert_eq!(MemStrictMode::from_env_value(Some("1")), MemStrictMode::On);
        assert_eq!(MemStrictMode::from_env_value(Some("on")), MemStrictMode::On);
    }

    #[test]
    fn nonzero_probe_sees_stale_byte() {
        let mut buf = [0u8; 64];
        buf[17] = 0xaa;
        // SAFETY: stack buffer we own.
        assert!(unsafe { page_has_nonzero(buf.as_ptr(), buf.len()) });
        buf[17] = 0;
        assert!(!unsafe { page_has_nonzero(buf.as_ptr(), buf.len()) });
    }

    #[test]
    fn nonzero_probe_covers_past_first_page() {
        let mut buf = vec![0u8; 0x1800];
        buf[0x1400] = 1;
        // SAFETY: owned buffer; must not stop at 0x1000.
        assert!(unsafe { page_has_nonzero(buf.as_ptr(), buf.len()) });
        buf[0x1400] = 0;
        assert!(!unsafe { page_has_nonzero(buf.as_ptr(), buf.len()) });
    }

    #[test]
    fn may_zero_defaults_true_without_checker() {
        // SAFETY: null+0 is the empty range.
        assert!(unsafe { may_zero_range(std::ptr::null_mut(), 0) });
    }

    #[test]
    fn clamp_passes_through_when_off() {
        if MemStrictMode::configured() != MemStrictMode::Off {
            return;
        }
        assert_eq!(clamp_write_len("t", 0x1000, 0x200, 0x100), 0x200);
        assert_eq!(clamp_write_len("t", 0x1000, 0x80, 0x100), 0x80);
        assert!(!note_wrap_past("t", 1, 0));
    }

    #[test]
    fn shadow_quarantine_overlaps() {
        // Pure geometry: Off reuse into an On-held window is a mismatch shape.
        let held = QuarantineEntry {
            base: 0x1000,
            len: 0x1000,
            at: Instant::now(),
        };
        let addr = 0x1800usize;
        let len = 0x100usize;
        let end = addr + len;
        let e_end = held.base + held.len;
        assert!(addr < e_end && held.base < end);
    }
}
