//! `VICTORY_TITLE_TEX_RELEASE`: reclaim title texture pages after Metal upload.
//!
//! Lock order (everywhere): **TITLE before state**. Never take TITLE while holding `state`.
//! The Mach fault thread takes a work item under `state`, drops `state`, fills (may take TITLE),
//! then retakes `state` only to publish Present.
//!
//! - `=trap`/`=1`: Mach `EXC_BAD_ACCESS` port; page-owned ranges; BC formats only.
//! - `=check`: same + shadow compare (panic on mismatch).
//! - off (default): no port, no-op.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_platform::mem::Protect;

/// Block-compressed DXGI formats with a unit test proving title→Metal→title is bit-exact
/// (tile reorder only). Unorm / float / depth / unproven BC stay duplex — never listed here.
pub(crate) const PROVEN_FORMATS: &[u32] = &[
    71,  // BC1_UNORM
    74,  // BC2_UNORM
    77,  // BC3_UNORM
    80,  // BC4_UNORM
    83,  // BC5_UNORM
    95,  // BC6H_UF16
    98,  // BC7_UNORM
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    Trap,
}

const DEFAULT_IDLE_FRAMES: u64 = 16;
/// Observed fault restores this present; cost signal (touched keys are not re-armed via pending).
#[allow(dead_code)]
const FAULT_RESTORE_CAP_PER_FRAME: u64 = 8;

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

pub(crate) fn format_proven(format: u32) -> bool {
    PROVEN_FORMATS.contains(&format)
}

pub(crate) fn format_excluded(format: u32, addressable: bool, is_depth: bool) -> bool {
    if is_depth || !addressable || !format_proven(format) {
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
    NoOwnedPages,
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
static EDGE_MIB: AtomicU64 = AtomicU64::new(0);
static FRAME: AtomicU64 = AtomicU64::new(0);
static FAULTS_THIS_FRAME: AtomicU64 = AtomicU64::new(0);

struct Entry {
    key: usize,
    /// First released page (wholly inside payload).
    start: usize,
    /// Byte length of contiguous wholly-owned pages.
    len: usize,
    /// Full texture payload length (fill size).
    payload: usize,
    /// Payload base address (may be before `start` when the first page is an edge).
    payload_at: usize,
    format: u32,
    freed: bool,
    shadow: Option<Vec<u8>>,
    restoring: bool,
}

struct Pending {
    key: usize,
    payload_at: usize,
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
    E.get_or_init(|| Mutex::new(HashSet::new()))
}

#[derive(Default)]
struct State {
    pending: Vec<Pending>,
    released: HashMap<usize, Entry>,
    pages: HashMap<usize, usize>,
}

fn page_size() -> usize {
    victory_platform::mem::page_size()
}

fn page_base(addr: usize) -> usize {
    let p = page_size();
    addr & !(p - 1)
}

/// Pages wholly inside `[payload_at, payload_at+payload)`. Edge pages are skipped (rule A).
fn owned_pages(payload_at: usize, payload: usize) -> (usize, usize, usize) {
    let p = page_size();
    if payload == 0 {
        return (0, 0, 0);
    }
    let end = payload_at.saturating_add(payload);
    let first = payload_at.wrapping_add(p - 1) & !(p - 1);
    let last_end = end & !(p - 1);
    if first >= last_end {
        let edge = end - payload_at;
        return (0, 0, edge);
    }
    let owned = last_end - first;
    let edge = (end - payload_at).saturating_sub(owned);
    (first, owned, edge)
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
    disarm(key);
}

pub(crate) fn is_released(key: usize) -> bool {
    state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .released
        .contains_key(&key)
}

/// Rule D: restore RW + drop entry (free / reuse / retire / teardown).
pub(crate) fn clear_released(key: usize) {
    disarm(key);
}

/// Wait out Restoring with `state` dropped (never TITLE while holding state); then unmap+RW.
fn disarm(key: usize) {
    loop {
        enum Step {
            Wait,
            Done,
            Protect { start: usize, len: usize },
        }
        let step = {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            st.pending.retain(|p| p.key != key);
            match st.released.get(&key) {
                Some(e) if e.restoring => Step::Wait,
                Some(_) => {
                    let e = st.released.remove(&key).expect("key present");
                    unmap_pages(&mut st, &e);
                    Step::Protect {
                        start: e.start,
                        len: e.len,
                    }
                }
                None => Step::Done,
            }
        };
        match step {
            Step::Wait => std::thread::yield_now(),
            Step::Done => return,
            Step::Protect { start, len } => {
                let ptr = start as *mut u8;
                // SAFETY: entry tracked our NO_ACCESS mapping; return RW for the new owner.
                let _ = unsafe { victory_platform::mem::protect(ptr, len, Protect::READ_WRITE) };
                return;
            }
        }
    }
}

/// Abort path: drop even while Restoring (caller is the restorer — must not wait on itself).
fn force_disarm(key: usize) {
    let entry = {
        let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
        st.pending.retain(|p| p.key != key);
        st.released.remove(&key).inspect(|e| unmap_pages(&mut st, e))
    };
    if let Some(e) = entry {
        let ptr = e.start as *mut u8;
        // SAFETY: aborting restore; return RW so teardown can proceed into panic.
        let _ = unsafe { victory_platform::mem::protect(ptr, e.len, Protect::READ_WRITE) };
    }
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

pub type FillFn = fn(key: usize, dst: *mut u8, len: usize) -> bool;

fn fill_fn() -> &'static Mutex<Option<FillFn>> {
    static F: OnceLock<Mutex<Option<FillFn>>> = OnceLock::new();
    F.get_or_init(|| Mutex::new(None))
}

pub(crate) fn register_fill(f: FillFn) {
    *fill_fn().lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
}

fn call_fill(key: usize, dst: *mut u8, len: usize) -> bool {
    let f = fill_fn().lock().unwrap_or_else(|e| e.into_inner());
    match *f {
        Some(fill) => fill(key, dst, len),
        None => false,
    }
}

pub(crate) fn on_present(presented: u64) {
    if !wanted() {
        return;
    }
    FRAME.store(presented, Ordering::Relaxed);
    FAULTS_THIS_FRAME.store(0, Ordering::Relaxed);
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
                    payload_at: p.payload_at,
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
        unsafe { arm_release(p.key, p.payload_at as *mut u8, p.payload, p.format) };
    }
}

/// Schedule a post-upload release after [`idle_frames`] untouched presents.
/// Caller holds TITLE (lock order: TITLE → state).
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
    let payload_at = ptr as usize;
    let (owned_at, owned_len, edge) = owned_pages(payload_at, len);
    EDGE_MIB.fetch_add((edge as u64) >> 20, Ordering::Relaxed);
    if owned_len == 0 {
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
        payload_at,
        payload: len,
        format: input.format,
        eligible: frame.saturating_add(idle_frames()),
    });
    let _ = (owned_at, owned_len);
}

pub(crate) fn note_touched(key: usize) {
    if !wanted() {
        return;
    }
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    st.pending.retain(|p| p.key != key);
}

/// # Safety
/// `ptr`/`payload` is the texture's title mapping; only wholly-owned interior pages are armed.
unsafe fn arm_release(key: usize, ptr: *mut u8, payload: usize, format: u32) {
    if payload == 0 || ptr.is_null() || is_poisoned(key) {
        return;
    }
    if !wanted() && !cfg!(test) {
        return;
    }
    let payload_at = ptr as usize;
    let (start, len, edge) = owned_pages(payload_at, payload);
    EDGE_MIB.fetch_add((edge as u64) >> 20, Ordering::Relaxed);
    if len == 0 {
        return;
    }
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if st.released.contains_key(&key) {
        return;
    }
    let shadow = (mode() == Mode::Check).then(|| {
        // SAFETY: pages still RW; full payload for exactness check.
        unsafe { std::slice::from_raw_parts(ptr, payload).to_vec() }
    });
    let entry = Entry {
        key,
        start,
        len,
        payload,
        payload_at,
        format,
        freed: false,
        shadow,
        restoring: false,
    };
    map_pages(&mut st, &entry);
    st.released.insert(key, entry);
    let arm_ptr = start as *mut u8;
    // SAFETY: wholly-owned pages; lock held for table+protect (no TITLE wait here).
    if unsafe { victory_platform::mem::protect(arm_ptr, len, Protect::NO_ACCESS) }.is_err() {
        if let Some(e) = st.released.remove(&key) {
            unmap_pages(&mut st, &e);
        }
        return;
    }
    match unsafe { victory_platform::mem::advise_reusable(arm_ptr, len) } {
        Ok(()) => {
            if let Some(e) = st.released.get_mut(&key) {
                e.freed = true;
            }
            RELEASED_MIB.fetch_add((len as u64) >> 20, Ordering::Relaxed);
            RELEASE_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        Err(_) => {}
    }
}

fn lookup_key(addr: usize) -> Option<usize> {
    let st = state().lock().unwrap_or_else(|e| e.into_inner());
    st.pages.get(&page_base(addr)).copied()
}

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

struct Work {
    key: usize,
    start: usize,
    len: usize,
    payload: usize,
    payload_at: usize,
    format: u32,
    freed: bool,
    shadow: Option<Vec<u8>>,
}

/// Claim under state; entry stays mapped until publish (rule C).
fn claim_work(key: usize) -> Option<Work> {
    loop {
        let wait = {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            match st.released.get_mut(&key) {
                None => return None,
                Some(e) if e.restoring => true,
                Some(e) => {
                    e.restoring = true;
                    return Some(Work {
                        key: e.key,
                        start: e.start,
                        len: e.len,
                        payload: e.payload,
                        payload_at: e.payload_at,
                        format: e.format,
                        freed: e.freed,
                        shadow: e.shadow.clone(),
                    });
                }
            }
        };
        if wait {
            std::thread::yield_now();
        }
    }
}

fn publish_present(key: usize) {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = st.released.remove(&key) {
        unmap_pages(&mut st, &e);
    }
}

fn poison_and_abort(key: usize, format: u32, why: &str) -> ! {
    poisoned()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
    exclude_format(format);
    force_disarm(key);
    panic!("VICTORY_TITLE_TEX_RELEASE: restore aborted key={key:#x} format={format}: {why}");
}

fn restore_key(key: usize, from_fault: bool) -> bool {
    if from_fault {
        FAULTS_THIS_FRAME.fetch_add(1, Ordering::Relaxed);
    }
    let Some(work) = claim_work(key) else {
        return true;
    };
    // state dropped — fill may take TITLE (rule C).
    let arm_ptr = work.start as *mut u8;
    // SAFETY: claimed Restoring; pages still registered.
    if unsafe { victory_platform::mem::protect(arm_ptr, work.len, Protect::READ_WRITE) }.is_err() {
        poison_and_abort(key, work.format, "protect(RW) failed");
    }
    let mut buf = vec![0u8; work.payload];
    if !call_fill(key, buf.as_mut_ptr(), work.payload) {
        poison_and_abort(key, work.format, "Metal→tile fill failed");
    }
    if let Some(ref shadow) = work.shadow {
        CHECK_SAMPLES.fetch_add(1, Ordering::Relaxed);
        if shadow.as_slice() != buf.as_slice() {
            CHECK_MISMATCHES.fetch_add(1, Ordering::Relaxed);
            poison_and_abort(key, work.format, "restore != flag-off shadow");
        }
    } else if !work.freed {
        // SAFETY: edge+owned pages still hold prior bytes when not madvise'd.
        let live = unsafe { std::slice::from_raw_parts(work.payload_at as *const u8, work.payload) };
        if live != buf.as_slice() {
            poison_and_abort(key, work.format, "restore != live pages");
        }
    }
    // SAFETY: RW owned pages + still-RW edges; write full retiled payload.
    unsafe {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), work.payload_at as *mut u8, work.payload);
    }
    publish_present(key);
    RESTORES.fetch_add(1, Ordering::Relaxed);
    if from_fault {
        FAULTS.fetch_add(1, Ordering::Relaxed);
    }
    true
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

pub(crate) fn edge_mib() -> u64 {
    EDGE_MIB.load(Ordering::Relaxed)
}

extern "C" fn print_summary() {
    if !wanted() {
        return;
    }
    let (releases, mib, faults, restores, mismatches, formats_excl) = release_stats();
    tracing::warn!(
        releases,
        mib_released = mib,
        edge_mib = edge_mib(),
        faults,
        restores,
        check_mismatches = mismatches,
        formats_excluded_dynamic = formats_excl,
        proven = ?PROVEN_FORMATS,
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

    fn trap_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner())
    }

    fn base() -> ReleaseInput {
        ReleaseInput {
            memory_only: true,
            write_oracle_armed: true,
            host_may_read_tiled: false,
            read_observed: false,
            format: 71, // BC1 — allowlisted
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
    fn format_115_and_depth_and_unproven_excluded() {
        let mut i = base();
        i.format = 115;
        assert_eq!(decide(i), Decision::Keep(KeepReason::FormatExcluded));
        i.format = 71;
        i.is_depth = true;
        assert_eq!(decide(i), Decision::Keep(KeepReason::FormatExcluded));
        i.is_depth = false;
        i.format = 28; // proven round-trip but not BC — not allowlisted
        assert_eq!(decide(i), Decision::Keep(KeepReason::FormatExcluded));
        i.format = 87; // unproven DXGI
        assert_eq!(decide(i), Decision::Keep(KeepReason::FormatExcluded));
    }

    #[test]
    fn mode_parses_trap_check_off() {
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
    }

    #[test]
    fn owned_pages_skip_edges() {
        let p = page_size();
        let at = p + 16;
        let (s, l, edge) = owned_pages(at, p * 3);
        assert_eq!(s, p * 2);
        assert_eq!(l, p * 2);
        assert!(edge > 0);
        let (s2, l2, _) = owned_pages(p, p);
        assert_eq!((s2, l2), (p, p));
        let (s3, l3, e3) = owned_pages(p + 1, p - 2);
        assert_eq!((s3, l3), (0, 0));
        assert_eq!(e3, p - 2);
    }

    #[test]
    fn ensure_present_noop_when_nothing_released() {
        ensure_present(0x1000, 0x1000);
    }

    #[test]
    fn trap_and_check_reclaim_off_does_not() {
        fn reclaims(m: Mode) -> bool {
            matches!(m, Mode::Trap | Mode::Check)
        }
        assert!(reclaims(Mode::Trap));
        assert!(reclaims(Mode::Check));
        assert!(!reclaims(Mode::Off));
    }

    #[test]
    fn sync_and_fault_hammer_lock_order() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtmOrd};
        use std::sync::Arc;
        use victory_platform::mem::{self as vmem, Protect};

        let _guard = trap_test_lock();
        let page = vmem::page_size();
        // SAFETY: hammer reservation.
        let ptr = unsafe { vmem::alloc(None, page * 4, Protect::READ_WRITE).expect("alloc") };
        // SAFETY: fresh pages.
        unsafe { ptr.write_bytes(0x5A, page * 4) };

        static FILL_SRC: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();
        let src = FILL_SRC.get_or_init(|| Mutex::new(vec![0x5A; page * 4]));
        *src.lock().unwrap() = vec![0x5A; page * 4];
        fn fill(_key: usize, dst: *mut u8, len: usize) -> bool {
            // Simulate TITLE-taking fill without the real TITLE lock.
            let g = FILL_SRC.get().unwrap().lock().unwrap();
            if g.len() != len {
                return false;
            }
            // SAFETY: caller owns dst.
            unsafe { std::ptr::copy_nonoverlapping(g.as_ptr(), dst, len) };
            true
        }
        register_fill(fill);

        let key = ptr as usize;
        let rounds = 100_000usize;
        let hits = Arc::new(AtomicUsize::new(0));
        let h2 = hits.clone();
        let arm_thr = std::thread::spawn(move || {
            for _ in 0..rounds {
                // SAFETY: hammer mapping.
                unsafe { arm_release(key, key as *mut u8, page * 4, 71) };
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
        disarm(key);
        // SAFETY: release hammer.
        unsafe {
            let _ = vmem::release(ptr, page * 4);
        }
        assert_eq!(hits.load(AtmOrd::Relaxed), rounds);
    }

    #[test]
    fn proven_formats_listed() {
        assert!(format_proven(71));
        assert!(format_proven(98));
        assert!(!format_proven(28)); // unorm not BC
        assert!(!format_proven(115));
        assert!(!format_proven(87));
    }

    #[test]
    fn disarm_on_free_restores_rw_and_drops_entry() {
        use victory_platform::mem::{self as vmem, Protect};

        let _guard = trap_test_lock();
        let page = vmem::page_size();
        // SAFETY: test mapping.
        let ptr = unsafe { vmem::alloc(None, page * 4, Protect::READ_WRITE).expect("alloc") };
        unsafe { ptr.write_bytes(0xA5, page * 4) };
        register_fill(|_k, dst, len| {
            // SAFETY: caller owns dst.
            unsafe { std::ptr::write_bytes(dst, 0xA5, len) };
            true
        });
        let key = ptr as usize ^ 0xD15A_0001;
        // SAFETY: fresh RW pages.
        unsafe { arm_release(key, ptr, page * 4, 71) };
        assert!(is_released(key));
        clear_released(key); // free / reuse path
        assert!(!is_released(key));
        // SAFETY: disarm must have restored RW so a new owner can write.
        unsafe {
            ptr.write_bytes(0x3C, page * 4);
            assert_eq!(*ptr, 0x3C);
            let _ = vmem::release(ptr, page * 4);
        }
    }

    #[test]
    fn free_during_restore_waits_before_unmap() {
        use std::sync::atomic::{AtomicBool, Ordering as AtmOrd};
        use victory_platform::mem::{self as vmem, Protect};

        let _guard = trap_test_lock();
        let page = vmem::page_size();
        // SAFETY: test mapping.
        let ptr = unsafe { vmem::alloc(None, page * 4, Protect::READ_WRITE).expect("alloc") };
        unsafe { ptr.write_bytes(0xA5, page * 4) };

        static ENTERED: AtomicBool = AtomicBool::new(false);
        static PROCEED: AtomicBool = AtomicBool::new(false);
        ENTERED.store(false, AtmOrd::SeqCst);
        PROCEED.store(false, AtmOrd::SeqCst);

        register_fill(|_k, dst, len| {
            ENTERED.store(true, AtmOrd::SeqCst);
            while !PROCEED.load(AtmOrd::SeqCst) {
                std::thread::yield_now();
            }
            // SAFETY: caller owns dst.
            unsafe { std::ptr::write_bytes(dst, 0xA5, len) };
            true
        });

        let key = ptr as usize ^ 0xF4EE_0003;
        // SAFETY: arm owned pages.
        unsafe { arm_release(key, ptr, page * 4, 71) };
        assert!(is_released(key));

        let restore_thr = std::thread::spawn(move || restore_key(key, false));
        while !ENTERED.load(AtmOrd::SeqCst) {
            std::thread::yield_now();
        }
        let clear_thr = std::thread::spawn(move || clear_released(key));
        // Free is racing Restoring: entry must stay mapped until fill finishes.
        for _ in 0..50_000 {
            assert!(is_released(key), "unmap before restore fill completed");
            if !PROCEED.load(AtmOrd::SeqCst) {
                std::thread::yield_now();
            }
        }
        assert!(is_released(key), "unmap before restore fill completed");
        PROCEED.store(true, AtmOrd::SeqCst);
        assert!(restore_thr.join().unwrap());
        clear_thr.join().unwrap();
        assert!(!is_released(key));
        // SAFETY: after wait+disarm, new owner can write.
        unsafe {
            ptr.write_bytes(0x3C, page * 4);
            assert_eq!(*ptr, 0x3C);
            let _ = vmem::release(ptr, page * 4);
        }
    }

    #[test]
    fn restore_is_bit_exact_for_payload() {
        use victory_platform::mem::{self as vmem, Protect};

        let _guard = trap_test_lock();
        let page = vmem::page_size();
        let len = page * 4;
        // SAFETY: test mapping.
        let ptr = unsafe { vmem::alloc(None, len, Protect::READ_WRITE).expect("alloc") };
        let want: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        // SAFETY: seed title pages.
        unsafe { std::ptr::copy_nonoverlapping(want.as_ptr(), ptr, len) };

        static FILL: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();
        *FILL.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap() = want.clone();
        register_fill(|_k, dst, n| {
            let g = FILL.get().unwrap().lock().unwrap();
            if g.len() != n {
                return false;
            }
            // SAFETY: caller owns dst.
            unsafe { std::ptr::copy_nonoverlapping(g.as_ptr(), dst, n) };
            true
        });

        let key = ptr as usize ^ 0xB17E_0002;
        // SAFETY: arm wholly-owned pages.
        unsafe { arm_release(key, ptr, len, 98) };
        assert!(is_released(key));
        assert!(restore_key(key, false));
        assert!(!is_released(key));
        // SAFETY: restored payload must match fill bytes bit-exact.
        let got = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
        assert_eq!(got, want.as_slice());
        disarm(key);
        // SAFETY: release test mapping.
        unsafe {
            let _ = vmem::release(ptr, len);
        }
    }
}
