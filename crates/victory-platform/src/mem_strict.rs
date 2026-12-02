//! `VICTORY_MEM_STRICT=1|check`: zero on recommit, VA quarantine, clamp past-end writes (off by default).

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

const QUARANTINE_HOLD: Duration = Duration::from_secs(2);
const QUARANTINE_CAP: usize = 64;

struct QuarantineEntry {
    base: usize,
    len: usize,
    at: Instant,
}

static QUARANTINE: Mutex<VecDeque<QuarantineEntry>> = Mutex::new(VecDeque::new());

pub fn fresh_nonzero_count() -> u64 {
    FRESH_NONZERO.load(Ordering::Relaxed)
}

pub fn write_past_count() -> u64 {
    WRITE_PAST.load(Ordering::Relaxed)
}

pub fn quarantined_count() -> u64 {
    QUARANTINED.load(Ordering::Relaxed)
}

/// # Safety
/// `[addr, addr+len)` must be mapped writable by the caller.
pub unsafe fn after_fresh_commit(addr: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    match MemStrictMode::configured() {
        MemStrictMode::Off => {}
        MemStrictMode::Check => {
            // SAFETY: caller owns a readable mapping of this range.
            if unsafe { page_has_nonzero(addr, len) } {
                let n = FRESH_NONZERO.fetch_add(1, Ordering::Relaxed);
                if n < 64 {
                    eprintln!(
                        "victory: VICTORY_MEM_STRICT=check non-zero fresh page at={addr:p} len={len:#x}"
                    );
                }
            }
        }
        MemStrictMode::On => {
            // SAFETY: caller owns a writable mapping of this range.
            unsafe { std::ptr::write_bytes(addr, 0, len) };
        }
    }
}

/// `=check`/`=1` count overruns; both refuse the excess (fail closed).
pub fn clamp_write_len(site: &'static str, base: usize, len: usize, alloc_len: usize) -> usize {
    if len <= alloc_len || !MemStrictMode::configured().applies() {
        return len;
    }
    let n = WRITE_PAST.fetch_add(1, Ordering::Relaxed);
    if n < 64 {
        eprintln!(
            "victory: VICTORY_MEM_STRICT write past end site={site} base={base:#x} len={len:#x} alloc={alloc_len:#x}"
        );
    }
    alloc_len
}

/// True when a page-rounded host wrap would cover bytes outside the titled span.
pub fn note_wrap_past(site: &'static str, pad_before: usize, pad_after: usize) -> bool {
    if (pad_before == 0 && pad_after == 0) || !MemStrictMode::configured().applies() {
        return false;
    }
    let n = WRITE_PAST.fetch_add(1, Ordering::Relaxed);
    if n < 64 {
        eprintln!(
            "victory: VICTORY_MEM_STRICT wrap past end site={site} pad_before={pad_before} pad_after={pad_after}"
        );
    }
    true
}

/// # Safety
/// As [`crate::mem::release`].
pub unsafe fn release_or_quarantine(addr: *mut u8, len: usize) -> std::io::Result<()> {
    flush_quarantine(false);
    if MemStrictMode::configured() != MemStrictMode::On || len == 0 {
        // SAFETY: forwarded.
        return unsafe { crate::mem::release(addr, len) };
    }
    // SAFETY: caller owns the range.
    if let Err(e) = unsafe { crate::mem::protect(addr, len, crate::mem::Protect::NO_ACCESS) } {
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

/// # Safety
/// `addr` must cover `len` readable bytes.
unsafe fn page_has_nonzero(addr: *const u8, len: usize) -> bool {
    let probe = len.min(0x1000);
    for i in 0..probe {
        // SAFETY: within the caller's mapping.
        if unsafe { addr.add(i).read() } != 0 {
            return true;
        }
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
    fn clamp_passes_through_when_off() {
        if MemStrictMode::configured() != MemStrictMode::Off {
            return;
        }
        assert_eq!(clamp_write_len("t", 0x1000, 0x200, 0x100), 0x200);
        assert_eq!(clamp_write_len("t", 0x1000, 0x80, 0x100), 0x80);
    }
}
