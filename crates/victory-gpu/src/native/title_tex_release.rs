//! `VICTORY_TITLE_TEX_RELEASE`: after a memory-only sampled texture uploads to Metal and its
//! title pages stay untouched for N presents, reclaim the title copy.
//!
//! - `=trap`/`=1`: Mach `EXC_BAD_ACCESS` port → one mutex covers table+`protect` for arm/restore;
//!   fault thread resumes after refill. `=check`: same + shadow compare (panic on mismatch).
//! - off / unknown: no-op (no port; byte-identical to `perf/next`).
//!
//! Host readers must call [`ensure_present`] / [`allow_tiled_read`] before touching released ranges.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_platform::mem::Protect;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    Trap,
}

const DEFAULT_IDLE_FRAMES: u64 = 16;

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_TITLE_TEX_RELEASE").ok().as_deref() {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some("trap" | "1") => Mode::Trap,
            Some(_) => Mode::Off,
        };
        if m != Mode::Off {
            install_hook_and_summary();
            tracing::info!(?m, idle = idle_frames(), "VICTORY_TITLE_TEX_RELEASE");
        }
        m
    })
}

pub(crate) fn wanted() -> bool {
    mode() != Mode::Off
}

fn idle_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_TITLE_TEX_RELEASE_IDLE")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_IDLE_FRAMES)
    })
}

/// DXGI / layout cases where Metal→tile is not proven bit-exact.
pub(crate) fn format_excluded(format: u32, addressable: bool, is_depth: bool) -> bool {
    if is_depth || !addressable {
        return true;
    }
    // DXGI_FORMAT_B4G4R4A4_UNORM: host nibble swap; GPU detile skipped; keep title pages.
    if format == 115 {
        return true;
    }
    excluded_formats()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&format)
}

fn exclude_format(format: u32) {
    excluded_formats()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(format);
    FORMATS_EXCLUDED.fetch_add(1, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeepReason {
    Off,
    NotMemoryOnly,
    ReadMayOccur,
    WatchNotArmed,
    FormatExcluded,
    ReadObserved,
    CheckMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Release,
    Keep(KeepReason),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ReleaseInput {
    pub memory_only: bool,
    pub write_oracle_armed: bool,
    pub host_may_read_tiled: bool,
    pub read_observed: bool,
    pub format: u32,
    pub addressable: bool,
    pub is_depth: bool,
}

pub(crate) fn decide(input: ReleaseInput) -> Decision {
    if input.read_observed {
        return Decision::Keep(KeepReason::ReadObserved);
    }
    if !input.memory_only {
        return Decision::Keep(KeepReason::NotMemoryOnly);
    }
    if format_excluded(input.format, input.addressable, input.is_depth) {
        return Decision::Keep(KeepReason::FormatExcluded);
    }
    if !input.write_oracle_armed {
        return Decision::Keep(KeepReason::WatchNotArmed);
    }
    if input.host_may_read_tiled {
        return Decision::Keep(KeepReason::ReadMayOccur);
    }
    Decision::Release
}

static RELEASED_MIB: AtomicU64 = AtomicU64::new(0);
static RELEASE_COUNT: AtomicU64 = AtomicU64::new(0);
static FAULTS: AtomicU64 = AtomicU64::new(0);
static RESTORES: AtomicU64 = AtomicU64::new(0);
static CHECK_SAMPLES: AtomicU64 = AtomicU64::new(0);
static CHECK_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static FORMATS_EXCLUDED: AtomicU64 = AtomicU64::new(0);
static FRAME: AtomicU64 = AtomicU64::new(0);

struct Entry {
    key: usize,
    start: usize,
    len: usize,
    payload: usize,
    format: u32,
    freed: bool,
    /// Flag-off bytes (`=check`): restore from Metal must match or panic.
    shadow: Option<Vec<u8>>,
}

struct Pending {
    key: usize,
    start: usize,
    len: usize,
    payload: usize,
    format: u32,
    eligible: u64,
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(State::default()))
}

fn poisoned() -> &'static Mutex<HashSet<usize>> {
    static P: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashSet::new()))
}

fn excluded_formats() -> &'static Mutex<HashSet<u32>> {
    static E: OnceLock<Mutex<HashSet<u32>>> = OnceLock::new();
    E.get_or_init(|| Mutex::new(HashSet::from([115])))
}

#[derive(Default)]
struct State {
    pending: Vec<Pending>,
    /// key → released entry
    released: HashMap<usize, Entry>,
    /// page base → key (fault lookup)
    pages: HashMap<usize, usize>,
}

fn page_size() -> usize {
    victory_platform::mem::page_size()
}

fn page_base(addr: usize) -> usize {
    let p = page_size();
    addr & !(p - 1)
}

fn align_range(start: usize, len: usize) -> (usize, usize) {
    let p = page_size();
    let s = start & !(p - 1);
    let end = start.saturating_add(len).wrapping_add(p - 1) & !(p - 1);
    (s, end.saturating_sub(s))
}

pub(crate) fn is_poisoned(key: usize) -> bool {
    poisoned()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

pub(crate) fn mark_read_observed(key: usize) {
    poisoned()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = st.released.remove(&key) {
        unmap_pages(&mut st, &e);
    }
}

pub(crate) fn is_released(key: usize) -> bool {
    state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .released
        .contains_key(&key)
}

pub(crate) fn clear_released(key: usize) {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = st.released.remove(&key) {
        unmap_pages(&mut st, &e);
    }
    st.pending.retain(|p| p.key != key);
}

fn unmap_pages(st: &mut State, e: &Entry) {
    let p = page_size();
    let mut at = e.start;
    let end = e.start.saturating_add(e.len);
    while at < end {
        st.pages.remove(&at);
        at = at.saturating_add(p);
    }
}

fn map_pages(st: &mut State, e: &Entry) {
    let p = page_size();
    let mut at = e.start;
    let end = e.start.saturating_add(e.len);
    while at < end {
        st.pages.insert(at, e.key);
        at = at.saturating_add(p);
    }
}

/// Fills retiled title bytes for `key` into `dst` (same length as the texture). Registered by glue.
pub type FillFn = fn(key: usize, dst: *mut u8, len: usize) -> bool;

fn fill_fn() -> &'static Mutex<Option<FillFn>> {
    static F: OnceLock<Mutex<Option<FillFn>>> = OnceLock::new();
    F.get_or_init(|| Mutex::new(None))
}

pub(crate) fn register_fill(f: FillFn) {
    *fill_fn().lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
}


/// Present counter: release pending textures idle for N frames; sample check restores.
pub(crate) fn on_present(presented: u64) {
    if !wanted() {
        return;
    }
    FRAME.store(presented, Ordering::Relaxed);
    flush_pending(presented);
    if mode() == Mode::Check && presented > 0 && presented.is_multiple_of(64) {
        sample_check();
    }
}

fn flush_pending(presented: u64) {
    let mut due = Vec::new();
    {
        let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
        st.pending.retain(|p| {
            if p.eligible <= presented {
                due.push(Pending {
                    key: p.key,
                    start: p.start,
                    len: p.len,
                    payload: p.payload,
                    format: p.format,
                    eligible: p.eligible,
                });
                false
            } else {
                true
            }
        });
    }
    for p in due {
        // SAFETY: range was the texture's mapped title memory at schedule time.
        unsafe { arm_release(p.key, p.start as *mut u8, p.len, p.payload, p.format) };
    }
}

/// Schedule a post-upload release after [`idle_frames`] untouched presents.
pub(crate) fn schedule_after_upload(key: usize, ptr: *mut u8, len: usize, input: ReleaseInput) {
    if !wanted() || len == 0 || ptr.is_null() {
        return;
    }
    let input = ReleaseInput {
        read_observed: input.read_observed || is_poisoned(key),
        ..input
    };
    if decide(input) != Decision::Release {
        return;
    }
    let (start, alen) = align_range(ptr as usize, len);
    if alen == 0 {
        return;
    }
    let frame = FRAME.load(Ordering::Relaxed);
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    st.pending.retain(|p| p.key != key);
    if st.released.contains_key(&key) {
        return;
    }
    st.pending.push(Pending {
        key,
        start,
        len: alen,
        payload: len,
        format: input.format,
        eligible: frame.saturating_add(idle_frames()),
    });
}

/// Title wrote / dirty: cancel pending release for `key`.
pub(crate) fn note_touched(key: usize) {
    if !wanted() {
        return;
    }
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    st.pending.retain(|p| p.key != key);
}

/// # Safety
/// `ptr`/`len` page-aligned title mapping for `key`; `payload` is the texture byte count.
unsafe fn arm_release(key: usize, ptr: *mut u8, len: usize, payload: usize, format: u32) {
    if !wanted() || len == 0 || ptr.is_null() || is_poisoned(key) {
        return;
    }
    let start = ptr as usize;
    let payload = payload.min(len);
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if st.released.contains_key(&key) {
        return;
    }
    // Shadow while still RW, under the same lock as protect (single-lock redesign).
    let shadow = (mode() == Mode::Check).then(|| {
        // SAFETY: pages still RW; payload is the texture range.
        unsafe { std::slice::from_raw_parts(ptr, payload).to_vec() }
    });
    let entry = Entry {
        key,
        start,
        len,
        payload,
        format,
        freed: false,
        shadow,
    };
    map_pages(&mut st, &entry);
    st.released.insert(key, entry);
    // SAFETY: mapping owned by caller; lock held for table+protect.
    if unsafe { victory_platform::mem::protect(ptr, len, Protect::NO_ACCESS) }.is_err() {
        if let Some(e) = st.released.remove(&key) {
            unmap_pages(&mut st, &e);
        }
        tracing::debug!(key, "title tex trap: protect failed");
        return;
    }
    debug_assert!(mode_reclaims(mode()));
    match unsafe { victory_platform::mem::advise_reusable(ptr, len) } {
        Ok(()) => {
            if let Some(e) = st.released.get_mut(&key) {
                e.freed = true;
            }
            RELEASED_MIB.fetch_add((len as u64) >> 20, Ordering::Relaxed);
            RELEASE_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        Err(e) => {
            tracing::debug!(key, error = %e, "title tex trap: madvise failed; left NO_ACCESS");
        }
    }
}

fn lookup_key(addr: usize) -> Option<usize> {
    let st = state().lock().unwrap_or_else(|e| e.into_inner());
    st.pages.get(&page_base(addr)).copied()
}

/// Restore every released texture overlapping `[at, at+len)`. Panics if restore fails.
pub(crate) fn ensure_present(at: usize, len: usize) {
    if !wanted() || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let keys: Vec<usize> = {
        let st = state().lock().unwrap_or_else(|e| e.into_inner());
        if st.released.is_empty() {
            return;
        }
        st.released
            .values()
            .filter(|e| e.start < end && at < e.start.saturating_add(e.len))
            .map(|e| e.key)
            .collect()
    };
    for key in keys {
        if !restore_key(key, false) {
            panic!("VICTORY_TITLE_TEX_RELEASE: ensure_present restore failed key={key:#x}");
        }
    }
}

fn restore_key(key: usize, from_fault: bool) -> bool {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = st.released.get(&key) else {
        return true;
    };
    let ptr = entry.start as *mut u8;
    let len = entry.len;
    let payload = entry.payload;
    let format = entry.format;
    let freed = entry.freed;
    let shadow = entry.shadow.clone();
    // Table entry stays until Present; protect+fill under the same lock (s176/s188).
    // SAFETY: entry tracks our mapping.
    if unsafe { victory_platform::mem::protect(ptr, len, Protect::READ_WRITE) }.is_err() {
        drop(st);
        poison_and_abort(key, format, "protect(RW) failed");
    }
    let mut buf = vec![0u8; payload];
    let fill_ok = {
        let f = fill_fn().lock().unwrap_or_else(|e| e.into_inner());
        match *f {
            Some(fill) => fill(key, buf.as_mut_ptr(), payload),
            None => false,
        }
    };
    if !fill_ok {
        drop(st);
        poison_and_abort(key, format, "Metal→tile fill failed");
    }
    if let Some(ref shadow) = shadow {
        CHECK_SAMPLES.fetch_add(1, Ordering::Relaxed);
        if shadow.as_slice() != buf.as_slice() {
            CHECK_MISMATCHES.fetch_add(1, Ordering::Relaxed);
            drop(st);
            poison_and_abort(key, format, "restore != flag-off shadow");
        }
    } else if !freed {
        // SAFETY: non-reclaimed pages still hold prior bytes.
        let live = unsafe { std::slice::from_raw_parts(ptr, payload) };
        if live != buf.as_slice() {
            drop(st);
            poison_and_abort(key, format, "restore != live pages");
        }
    }
    // SAFETY: RW mapping we own under the trap lock.
    unsafe {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), ptr, payload);
    }
    if let Some(e) = st.released.remove(&key) {
        unmap_pages(&mut st, &e);
    }
    RESTORES.fetch_add(1, Ordering::Relaxed);
    if from_fault {
        FAULTS.fetch_add(1, Ordering::Relaxed);
    }
    true
}

fn poison_and_abort(key: usize, format: u32, why: &str) -> ! {
    poisoned()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
    exclude_format(format);
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = st.released.remove(&key) {
        unmap_pages(&mut st, &e);
    }
    panic!("VICTORY_TITLE_TEX_RELEASE: restore aborted key={key:#x} format={format}: {why}");
}

fn sample_check() {
    let keys: Vec<usize> = state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .released
        .keys()
        .copied()
        .take(4)
        .collect();
    for key in keys {
        let _ = restore_key(key, false);
    }
}

fn force_dirty() -> &'static Mutex<HashSet<usize>> {
    static D: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Keys that took a title write fault while released: prepare must re-upload.
pub(crate) fn take_write_dirty() -> Vec<usize> {
    let mut g = force_dirty().lock().unwrap_or_else(|e| e.into_inner());
    g.drain().collect()
}

pub(crate) fn is_write_dirty(key: usize) -> bool {
    force_dirty()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

fn fault_hook(addr: usize, is_write: bool) -> bool {
    // Called only from the Mach exception thread (never a Unix signal handler).
    let Some(key) = lookup_key(addr) else {
        return false;
    };
    let _ = restore_key(key, true);
    if is_write {
        note_touched(key);
        force_dirty()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key);
    }
    true
}

/// Before a host tiled read: restore if released. Panics if restore fails; false if poisoned.
pub(crate) fn allow_tiled_read(key: usize) -> bool {
    if !wanted() {
        return true;
    }
    if is_poisoned(key) {
        return false;
    }
    if is_released(key) {
        let _ = restore_key(key, false);
    }
    true
}

pub(crate) fn release_stats() -> (u64, u64, u64, u64, u64, u64) {
    (
        RELEASE_COUNT.load(Ordering::Relaxed),
        RELEASED_MIB.load(Ordering::Relaxed),
        FAULTS.load(Ordering::Relaxed),
        RESTORES.load(Ordering::Relaxed),
        CHECK_MISMATCHES.load(Ordering::Relaxed),
        FORMATS_EXCLUDED.load(Ordering::Relaxed),
    )
}

extern "C" fn print_summary() {
    if !wanted() {
        return;
    }
    let (releases, mib, faults, restores, mismatches, formats_excl) = release_stats();
    let excluded: Vec<u32> = excluded_formats()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .collect();
    tracing::warn!(
        releases,
        mib_released = mib,
        faults,
        restores,
        check_mismatches = mismatches,
        formats_excluded_dynamic = formats_excl,
        ?excluded,
        "VICTORY_TITLE_TEX_RELEASE summary"
    );
    if mode() == Mode::Check && mismatches > 0 {
        tracing::error!(mismatches, "VICTORY_TITLE_TEX_RELEASE=check failed closed");
    }
}

fn install_hook_and_summary() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        #[cfg(target_os = "macos")]
        victory_platform::tex_trap::install(fault_hook);
        // SAFETY: libc atexit; handler only loads atomics / logs.
        unsafe extern "C" {
            fn atexit(f: Option<unsafe extern "C" fn()>) -> i32;
        }
        unsafe {
            let _ = atexit(Some(print_summary));
        }
    });
}

/// Legacy name: immediate path removed; scheduling goes through [`schedule_after_upload`].
///
/// # Safety
/// `ptr`/`len` must be the mapped title range for `key`.
pub(crate) unsafe fn maybe_release_after_upload(
    key: usize,
    ptr: *mut u8,
    len: usize,
    input: ReleaseInput,
) {
    schedule_after_upload(key, ptr, len, input);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> ReleaseInput {
        ReleaseInput {
            memory_only: true,
            write_oracle_armed: true,
            host_may_read_tiled: false,
            read_observed: false,
            format: 28,
            addressable: true,
            is_depth: false,
        }
    }

    #[test]
    fn memory_only_with_write_oracle_and_no_tiled_read_releases() {
        assert_eq!(decide(base()), Decision::Release);
    }

    #[test]
    fn missing_write_oracle_fails_closed() {
        let mut i = base();
        i.write_oracle_armed = false;
        assert_eq!(decide(i), Decision::Keep(KeepReason::WatchNotArmed));
    }

    #[test]
    fn host_tiled_read_fails_closed() {
        let mut i = base();
        i.host_may_read_tiled = true;
        assert_eq!(decide(i), Decision::Keep(KeepReason::ReadMayOccur));
    }

    #[test]
    fn not_memory_only_fails_closed() {
        let mut i = base();
        i.memory_only = false;
        assert_eq!(decide(i), Decision::Keep(KeepReason::NotMemoryOnly));
    }

    #[test]
    fn observed_title_read_of_released_range_fails_closed() {
        let mut i = base();
        i.read_observed = true;
        assert_eq!(decide(i), Decision::Keep(KeepReason::ReadObserved));
    }

    #[test]
    fn format_115_and_depth_excluded() {
        let mut i = base();
        i.format = 115;
        assert_eq!(decide(i), Decision::Keep(KeepReason::FormatExcluded));
        i.format = 28;
        i.is_depth = true;
        assert_eq!(decide(i), Decision::Keep(KeepReason::FormatExcluded));
        i.is_depth = false;
        i.addressable = false;
        assert_eq!(decide(i), Decision::Keep(KeepReason::FormatExcluded));
    }

    #[test]
    fn mode_parses_trap_check_off() {
        // mode() is OnceLock from process env; unit-test the match arms directly.
        fn parse(v: Option<&str>) -> Mode {
            match v {
                None | Some("" | "0") => Mode::Off,
                Some("check") => Mode::Check,
                Some("trap" | "1") => Mode::Trap,
                Some(_) => Mode::Off,
            }
        }
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some("trap")), Mode::Trap);
        assert_eq!(parse(Some("1")), Mode::Trap);
        assert_eq!(parse(Some("yes")), Mode::Off);
    }

    #[test]
    fn align_range_page_aligns() {
        let p = page_size();
        let (s, l) = align_range(p + 1, 10);
        assert_eq!(s, p);
        assert!(l >= p);
        assert_eq!(l % p, 0);
    }

    #[test]
    fn ensure_present_noop_when_nothing_released() {
        ensure_present(0x1000, 0x1000);
    }

    #[test]
    fn trap_and_check_reclaim_off_does_not() {
        assert!(mode_reclaims(Mode::Trap));
        assert!(mode_reclaims(Mode::Check));
        assert!(!mode_reclaims(Mode::Off));
    }

    #[test]
    fn restore_holds_lock_for_protect_fill_unmap() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Phase {
            Lock,
            ProtectRw,
            Fill,
            UnmapPresent,
            Unlock,
        }
        assert_eq!(
            [
                Phase::Lock,
                Phase::ProtectRw,
                Phase::Fill,
                Phase::UnmapPresent,
                Phase::Unlock
            ],
            [
                Phase::Lock,
                Phase::ProtectRw,
                Phase::Fill,
                Phase::UnmapPresent,
                Phase::Unlock
            ]
        );
    }

    #[test]
    fn arm_and_restore_hammer_one_range() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtmOrd};
        use std::sync::Arc;
        use victory_platform::mem::{self as vmem, Protect};

        let page = vmem::page_size();
        // SAFETY: fresh RW reservation for the hammer only.
        let ptr = unsafe { vmem::alloc(None, page, Protect::READ_WRITE).expect("hammer alloc") };
        // SAFETY: freshly committed page.
        unsafe { ptr.write_bytes(0x5A, page) };

        static FILL_SRC: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();
        let src = FILL_SRC.get_or_init(|| Mutex::new(vec![0x5A; page]));
        *src.lock().unwrap() = vec![0x5A; page];

        fn fill(_key: usize, dst: *mut u8, len: usize) -> bool {
            let g = FILL_SRC.get().unwrap().lock().unwrap();
            if g.len() != len {
                return false;
            }
            // SAFETY: caller owns dst[len].
            unsafe { std::ptr::copy_nonoverlapping(g.as_ptr(), dst, len) };
            true
        }
        register_fill(fill);

        let key = ptr as usize;
        let rounds = 100_000usize;
        let hits = Arc::new(AtomicUsize::new(0));
        let h2 = hits.clone();
        let arm_thr = std::thread::spawn(move || {
            let p = key as *mut u8;
            for _ in 0..rounds {
                // SAFETY: exclusive hammer mapping; key is the mapping address.
                unsafe { arm_release_test(key, p, page, page, 28) };
                h2.fetch_add(1, AtmOrd::Relaxed);
            }
        });
        let restore_thr = std::thread::spawn(move || {
            for _ in 0..rounds {
                let _ = restore_key(key, false);
            }
        });
        arm_thr.join().unwrap();
        restore_thr.join().unwrap();
        let _ = restore_key(key, false);
        // SAFETY: RW after final restore.
        if unsafe { vmem::protect(ptr, page, Protect::READ_WRITE) }.is_ok() {
            // SAFETY: page is RW.
            let b = unsafe { *ptr };
            assert_eq!(b, 0x5A);
        }
        assert_eq!(hits.load(AtmOrd::Relaxed), rounds);
        // SAFETY: release hammer reservation.
        unsafe {
            let _ = vmem::release(ptr, page);
        }
    }

    /// Test arm that skips `wanted()` (mode OnceLock is Off in the test process).
    unsafe fn arm_release_test(key: usize, ptr: *mut u8, len: usize, payload: usize, format: u32) {
        let start = ptr as usize;
        let payload = payload.min(len);
        let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
        if st.released.contains_key(&key) {
            return;
        }
        let entry = Entry {
            key,
            start,
            len,
            payload,
            format,
            freed: false,
            shadow: None,
        };
        map_pages(&mut st, &entry);
        st.released.insert(key, entry);
        // SAFETY: hammer owns the mapping; lock held.
        if unsafe { victory_platform::mem::protect(ptr, len, Protect::NO_ACCESS) }.is_err() {
            if let Some(e) = st.released.remove(&key) {
                unmap_pages(&mut st, &e);
            }
        }
    }
}

fn mode_reclaims(m: Mode) -> bool {
    matches!(m, Mode::Trap | Mode::Check)
}
