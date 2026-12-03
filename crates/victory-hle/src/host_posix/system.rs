//! The rest of what title code (and the DLLs it ships) calls in kernel32 and
//! its API sets, advapi32, bcrypt, crypt32 and the window and message
//! calls of user32, on POSIX: time and time zones, strings and locales,
//! system information, processes and threads, mutexes, waitable timers,
//! the thread pool, FLS, interlocked lists, and stubs where the console
//! has nothing to answer (registry, ETW, COM, named pipes, window messages).
//!
//! Stubs say so in their failure: the registry has no keys, a COM class is
//! not registered, no window ever receives a message. Real work is only
//! where a title cannot go on without it.
//!
//! The C runtime (`api-ms-win-crt-*`) is not here.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use victory_gpu::clock;
use victory_loader::native::{self, seh, teb};
use victory_platform::mem::{self, Protect};
use victory_platform::sync::{Event, Semaphore};
use victory_platform::thread;

use super::{Object, ThreadObject, files, lock, new_handle, set_error};

thread_local! {
    static CURRENT_PRIORITY: Cell<i32> = const { Cell::new(0) };
    // Pseudo-handle (-2) affinity when no ThreadObject tid match yet.
    static CURRENT_AFFINITY: Cell<u64> = const { Cell::new(0) };
    // Assigned virtual processor id under VICTORY_CPU_TOPOLOGY=unique (and tracked under =1).
    static CURRENT_VCPU: Cell<Option<u32>> = const { Cell::new(None) };
}

fn is_current_thread(thread: *mut c_void) -> bool {
    thread as isize == -2
}

fn thread_object(thread: *mut c_void) -> Option<Arc<ThreadObject>> {
    if is_current_thread(thread) {
        return None;
    }
    match lock(&super::HANDLES).get(&(thread as usize)) {
        Some(Object::Thread(t)) => Some(t.clone()),
        _ => None,
    }
}

fn thread_object_by_tid(tid: u32) -> Option<Arc<ThreadObject>> {
    if tid == 0 {
        return None;
    }
    for obj in lock(&super::HANDLES).values() {
        if let Object::Thread(t) = obj
            && t.tid.load(Ordering::Relaxed) == tid
        {
            return Some(t.clone());
        }
    }
    None
}

fn affinity_thread_object(thread: *mut c_void) -> Option<Arc<ThreadObject>> {
    if is_current_thread(thread) {
        thread_object_by_tid(thread::current_id())
    } else {
        thread_object(thread)
    }
}

// VICTORY_CPU_TOPOLOGY: honour stored affinity; =1 uses ctz(mask) as APIC; =unique pins narrow masks exclusively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TopologyMode {
    Off,
    Check,
    On,
    Unique,
    UniqueCheck,
}

/// Series S/X Zen 2 logical processors (CPUID leaf 1 already advertises 16).
const CONSOLE_LOGICAL_CPUS: u32 = 16;

#[cfg(test)]
static TEST_TOPOLOGY_MODE: AtomicU32 = AtomicU32::new(u32::MAX);

fn topology_mode() -> TopologyMode {
    #[cfg(test)]
    match TEST_TOPOLOGY_MODE.load(Ordering::Relaxed) {
        0 => return TopologyMode::Off,
        1 => return TopologyMode::On,
        2 => return TopologyMode::Check,
        3 => return TopologyMode::Unique,
        4 => return TopologyMode::UniqueCheck,
        _ => {}
    }
    static MODE: OnceLock<TopologyMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_CPU_TOPOLOGY").ok().as_deref() {
        None | Some("" | "0" | "off") => TopologyMode::Off,
        Some("check") => TopologyMode::Check,
        Some("1" | "on") => TopologyMode::On,
        Some("unique") => TopologyMode::Unique,
        Some("unique-check") => TopologyMode::UniqueCheck,
        Some(other) => {
            tracing::warn!(
                "VICTORY_CPU_TOPOLOGY={other:?} unknown; expected 1|on|unique|unique-check|check|0 (off)"
            );
            TopologyMode::Off
        }
    })
}

fn topology_publishes(mode: TopologyMode) -> bool {
    matches!(
        mode,
        TopologyMode::On | TopologyMode::Unique | TopologyMode::UniqueCheck
    )
}

fn topology_unique(mode: TopologyMode) -> bool {
    matches!(mode, TopologyMode::Unique | TopologyMode::UniqueCheck)
}

fn resolve_affinity_get(stored: Option<u64>, legacy: u64, mode: TopologyMode) -> u64 {
    let stored = stored.unwrap_or(legacy);
    match mode {
        TopologyMode::Off => legacy,
        TopologyMode::On | TopologyMode::Unique | TopologyMode::UniqueCheck => stored,
        TopologyMode::Check => {
            if stored != legacy {
                tracing::error!(
                    stored = format_args!("{stored:#x}"),
                    legacy = format_args!("{legacy:#x}"),
                    "VICTORY_CPU_TOPOLOGY=check: GetThreadGroupAffinity stored≠full; returning full"
                );
            }
            legacy
        }
    }
}

fn guest_logical_cpus() -> u32 {
    if topology_unique(topology_mode()) {
        CONSOLE_LOGICAL_CPUS
    } else {
        cpus().min(64)
    }
}

fn full_affinity_mask() -> u64 {
    let n = guest_logical_cpus().min(64);
    if n == 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

fn stored_affinity(thread: *mut c_void) -> Option<u64> {
    if let Some(t) = affinity_thread_object(thread) {
        let m = t.affinity.load(Ordering::Relaxed);
        if m != 0 {
            return Some(m);
        }
    }
    if is_current_thread(thread) {
        let m = CURRENT_AFFINITY.with(|c| c.get());
        if m != 0 {
            return Some(m);
        }
    }
    None
}

fn vcpu_from_mask(mask: u64) -> u32 {
    if mask == 0 {
        0
    } else {
        mask.trailing_zeros()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VcpuEntry {
    id: u32,
    pinned: bool,
}

/// Overflow APIC range: exclusive of console job workers (0..15), fits librt `id &= 0xff`.
const OVERFLOW_ID_BASE: u32 = CONSOLE_LOGICAL_CPUS;
const OVERFLOW_ID_END: u32 = 256;
/// Spare console ids for unpinned threads (outside the 14 job-worker pins 0..13 on Series).
const FLOAT_SHARE_LO: u32 = CONSOLE_LOGICAL_CPUS - 2;
const FLOAT_SHARE_HI: u32 = CONSOLE_LOGICAL_CPUS - 1;

struct VcpuTable {
    by_tid: HashMap<u32, VcpuEntry>,
    /// Live owner per id. Pinned ids are exclusive; float-share ids may be shared.
    owner: HashMap<u32, u32>,
    /// Threads that took an overflow id (no free id of their class).
    overflow_hits: u64,
}

static VCPU_TABLE: LazyLock<Mutex<VcpuTable>> = LazyLock::new(|| {
    Mutex::new(VcpuTable {
        by_tid: HashMap::new(),
        owner: HashMap::new(),
        overflow_hits: 0,
    })
});

fn id_is_float_share(id: u32) -> bool {
    id == FLOAT_SHARE_LO || id == FLOAT_SHARE_HI
}

fn vcpu_stats(table: &VcpuTable) -> (u32, u32, u32, u64, u32, u32, u32) {
    let live = table.by_tid.len() as u32;
    let mut id_counts: HashMap<u32, u32> = HashMap::new();
    let mut pinned_live = 0u32;
    let mut pinned_ids: HashMap<u32, u32> = HashMap::new();
    for entry in table.by_tid.values() {
        *id_counts.entry(entry.id).or_insert(0) += 1;
        if entry.pinned {
            pinned_live += 1;
            *pinned_ids.entry(entry.id).or_insert(0) += 1;
        }
    }
    let distinct = id_counts.len() as u32;
    let sharing = table
        .by_tid
        .values()
        .filter(|e| id_counts.get(&e.id).copied().unwrap_or(0) > 1)
        .count() as u32;
    let pinned_distinct = pinned_ids.len() as u32;
    let pinned_sharing = pinned_ids.values().filter(|&&c| c > 1).count() as u32;
    (
        distinct,
        live,
        sharing,
        table.overflow_hits,
        pinned_live,
        pinned_distinct,
        pinned_sharing,
    )
}

fn maybe_start_vcpu_jobwake_sampler() {
    static START: Once = Once::new();
    START.call_once(|| {
        let on = match std::env::var("VICTORY_TRACE_JOBWAKE") {
            Ok(v) => v != "0",
            Err(_) => false,
        };
        if !on {
            return;
        }
        std::thread::spawn(|| loop {
            std::thread::sleep(Duration::from_secs(1));
            let (distinct, live, sharing, overflow, pinned, pinned_distinct, pinned_sharing) = {
                let table = lock(&VCPU_TABLE);
                vcpu_stats(&table)
            };
            if live == 0 {
                continue;
            }
            tracing::warn!(
                distinct,
                live,
                sharing,
                overflow,
                pinned,
                pinned_distinct,
                pinned_sharing,
                "jobwake vcpu"
            );
        });
    });
}

fn release_vcpu_locked(table: &mut VcpuTable, tid: u32) {
    if let Some(entry) = table.by_tid.remove(&tid) {
        if table.owner.get(&entry.id) == Some(&tid) {
            table.owner.remove(&entry.id);
            if id_is_float_share(entry.id) {
                if let Some((&other, _)) = table
                    .by_tid
                    .iter()
                    .find(|(_, e)| e.id == entry.id && !e.pinned)
                {
                    table.owner.insert(entry.id, other);
                }
            }
        }
    }
}

/// Drop this thread's virtual processor id (CreateThread finish path).
pub(crate) fn release_vcpu() {
    let tid = thread::current_id();
    {
        let mut table = lock(&VCPU_TABLE);
        release_vcpu_locked(&mut table, tid);
    }
    CURRENT_VCPU.with(|c| c.set(None));
    victory_rt::clear_vcpu();
}

fn mask_is_pinned(allow: u64, full: u64) -> bool {
    allow != 0 && allow != full
}

fn take_overflow_id(table: &mut VcpuTable, tid: u32) -> u32 {
    table.overflow_hits = table.overflow_hits.saturating_add(1);
    let mut chosen: Option<u32> = None;
    for id in OVERFLOW_ID_BASE..OVERFLOW_ID_END {
        if !table.owner.contains_key(&id) {
            chosen = Some(id);
            break;
        }
    }
    let id = match chosen {
        Some(id) => id,
        None => {
            tracing::error!(
                tid,
                hits = table.overflow_hits,
                "VICTORY_CPU_TOPOLOGY=unique: overflow id pool exhausted"
            );
            if topology_mode() == TopologyMode::UniqueCheck {
                panic!(
                    "VICTORY_CPU_TOPOLOGY=unique-check: overflow id pool exhausted, tid={tid}"
                );
            }
            // Fail closed: do not mint an id that wraps into job-worker APIC 0..15.
            panic!("VICTORY_CPU_TOPOLOGY=unique: overflow id pool exhausted, tid={tid}");
        }
    };
    // librt publishes `id & 0xff`; overflow must never equal a console job-worker id.
    assert!(
        id >= OVERFLOW_ID_BASE && id < OVERFLOW_ID_END,
        "overflow id {id} aliases job-worker APIC range 0..{}",
        CONSOLE_LOGICAL_CPUS - 1
    );
    table.owner.insert(id, tid);
    tracing::warn!(
        tid,
        id,
        hits = table.overflow_hits,
        "VICTORY_CPU_TOPOLOGY=unique: overflow id (free list empty for class)"
    );
    id
}

fn migrate_floaters_off_id(table: &mut VcpuTable, id: u32) {
    let victims: Vec<u32> = table
        .by_tid
        .iter()
        .filter(|(_, e)| e.id == id && !e.pinned)
        .map(|(&tid, _)| tid)
        .collect();
    for victim in victims {
        release_vcpu_locked(table, victim);
        let new_id = take_float_shared_id(table, victim, Some(id));
        table.by_tid.insert(
            victim,
            VcpuEntry {
                id: new_id,
                pinned: false,
            },
        );
    }
}

fn take_float_shared_id(table: &mut VcpuTable, tid: u32, avoid: Option<u32>) -> u32 {
    let mut counts = [0u32; 2];
    let slots = [FLOAT_SHARE_LO, FLOAT_SHARE_HI];
    for entry in table.by_tid.values() {
        if entry.id == FLOAT_SHARE_LO {
            counts[0] += 1;
        } else if entry.id == FLOAT_SHARE_HI {
            counts[1] += 1;
        }
    }
    let mut best: Option<(u32, u32)> = None;
    for (i, &id) in slots.iter().enumerate() {
        if avoid == Some(id) {
            continue;
        }
        if let Some(&owner) = table.owner.get(&id) {
            if table.by_tid.get(&owner).is_some_and(|e| e.pinned) {
                continue;
            }
        }
        let c = counts[i];
        if best.is_none_or(|(bc, _)| c < bc) {
            best = Some((c, id));
        }
    }
    let id = match best {
        Some((_, id)) => id,
        None => return take_overflow_id(table, tid),
    };
    table.owner.entry(id).or_insert(tid);
    id
}

fn claim_pinned_id(table: &mut VcpuTable, tid: u32, id: u32) -> u32 {
    if let Some(&other) = table.owner.get(&id) {
        if other != tid {
            let other_pinned = table.by_tid.get(&other).is_some_and(|e| e.pinned);
            if other_pinned {
                tracing::error!(
                    apic = id,
                    tid,
                    other,
                    "VICTORY_CPU_TOPOLOGY: refused to steal live pinned id"
                );
                if topology_mode() == TopologyMode::UniqueCheck {
                    panic!(
                        "VICTORY_CPU_TOPOLOGY=unique-check: id {id} still owned by pinned {other}, tid={tid}"
                    );
                }
                return take_overflow_id(table, tid);
            }
            migrate_floaters_off_id(table, id);
        }
    }
    table.owner.insert(id, tid);
    id
}

fn allocate_unique_vcpu_for(tid: u32, mask: u64) -> u32 {
    let full = full_affinity_mask();
    let allow = if mask == 0 { full } else { mask & full };
    let allow = if allow == 0 { full } else { allow };
    let pinned = mask_is_pinned(allow, full);
    let mut table = lock(&VCPU_TABLE);
    if let Some(entry) = table.by_tid.get(&tid).copied() {
        if entry.pinned == pinned {
            let in_mask = entry.id < 64 && allow & (1u64 << entry.id) != 0;
            let overflow = entry.id >= CONSOLE_LOGICAL_CPUS;
            let still_ours = table.owner.get(&entry.id) == Some(&tid)
                || (!pinned && id_is_float_share(entry.id));
            if still_ours && (!pinned || in_mask || overflow) {
                return entry.id;
            }
        }
        release_vcpu_locked(&mut table, tid);
    }

    let id = if pinned {
        let mut chosen: Option<u32> = None;
        if allow.count_ones() == 1 {
            let bit = allow.trailing_zeros();
            let blocked_by_pinned = table
                .owner
                .get(&bit)
                .and_then(|owner| table.by_tid.get(owner))
                .is_some_and(|e| e.pinned && table.owner.get(&bit) != Some(&tid));
            if !blocked_by_pinned {
                chosen = Some(bit);
            }
        }
        if chosen.is_none() {
            for bit in 0u32..64 {
                if allow & (1u64 << bit) == 0 {
                    continue;
                }
                let blocked_by_pinned = table
                    .owner
                    .get(&bit)
                    .and_then(|owner| table.by_tid.get(owner))
                    .is_some_and(|e| e.pinned && table.owner.get(&bit) != Some(&tid));
                if !blocked_by_pinned {
                    chosen = Some(bit);
                    break;
                }
            }
        }
        match chosen {
            Some(bit) => claim_pinned_id(&mut table, tid, bit),
            None => take_overflow_id(&mut table, tid),
        }
    } else {
        // Unpinned: never consume job-worker pins 0..13; share spare console ids 14..15.
        take_float_shared_id(&mut table, tid, None)
    };

    table.by_tid.insert(tid, VcpuEntry { id, pinned });
    if tid == thread::current_id() {
        CURRENT_VCPU.with(|c| c.set(Some(id)));
    }
    maybe_start_vcpu_jobwake_sampler();
    id
}

fn allocate_unique_vcpu(mask: u64) -> u32 {
    allocate_unique_vcpu_for(thread::current_id(), mask)
}

fn track_on_vcpu(id: u32) {
    let tid = thread::current_id();
    let mut table = lock(&VCPU_TABLE);
    if let Some(old) = table.by_tid.get(&tid).copied() {
        if old.id == id && !old.pinned {
            return;
        }
        release_vcpu_locked(&mut table, tid);
    }
    // =1 path: ctz may collide; still record for JOBWAKE stats without exclusive claim.
    table.by_tid.insert(
        tid,
        VcpuEntry {
            id,
            pinned: false,
        },
    );
    CURRENT_VCPU.with(|c| c.set(Some(id)));
    maybe_start_vcpu_jobwake_sampler();
}

fn check_vcpu_collisions(mask: u64) {
    let ctz = vcpu_from_mask(mask);
    // HANDLES before VCPU_TABLE (same order as store_affinity → publish).
    let mut buckets: HashMap<u32, u32> = HashMap::new();
    for obj in lock(&super::HANDLES).values() {
        if let Object::Thread(t) = obj {
            let m = t.affinity.load(Ordering::Relaxed);
            if m != 0 {
                *buckets.entry(vcpu_from_mask(m)).or_insert(0) += 1;
            }
        }
    }
    let cur = CURRENT_AFFINITY.with(|c| c.get());
    if cur != 0 {
        *buckets.entry(vcpu_from_mask(cur)).or_insert(0) += 1;
    }
    let preferred = {
        let table = lock(&VCPU_TABLE);
        let allow = if mask == 0 {
            full_affinity_mask()
        } else {
            mask
        };
        let tid = thread::current_id();
        let mut free: Option<u32> = None;
        for bit in 0u32..64 {
            if allow & (1u64 << bit) == 0 {
                continue;
            }
            let taken = match table.owner.get(&bit) {
                None => false,
                Some(&owner) => owner != tid,
            };
            if !taken {
                free = Some(bit);
                break;
            }
        }
        free.unwrap_or(allow.trailing_zeros())
    };
    if preferred != ctz {
        tracing::error!(
            mask = format_args!("{mask:#x}"),
            ctz,
            unique = preferred,
            "VICTORY_CPU_TOPOLOGY=check: ctz≠unique; keeping legacy APIC path"
        );
    }
    for (id, n) in buckets {
        if n > 1 {
            tracing::error!(
                apic = id,
                threads = n,
                "VICTORY_CPU_TOPOLOGY=check: ctz APIC collision"
            );
        }
    }
}

fn publish_vcpu(mask: u64) {
    match topology_mode() {
        TopologyMode::Off => {}
        TopologyMode::Check => check_vcpu_collisions(mask),
        TopologyMode::On => {
            let id = vcpu_from_mask(mask);
            track_on_vcpu(id);
            victory_rt::set_vcpu(id);
        }
        TopologyMode::Unique | TopologyMode::UniqueCheck => {
            let id = allocate_unique_vcpu(mask);
            victory_rt::set_vcpu(id);
        }
    }
}

fn current_vcpu_id(mask: u64) -> u32 {
    match topology_mode() {
        TopologyMode::Off | TopologyMode::Check => 0,
        TopologyMode::On => vcpu_from_mask(mask),
        TopologyMode::Unique | TopologyMode::UniqueCheck => CURRENT_VCPU
            .with(|c| c.get())
            .unwrap_or_else(|| allocate_unique_vcpu(mask)),
    }
}

fn store_affinity(thread: *mut c_void, mask: u64) {
    if let Some(t) = affinity_thread_object(thread) {
        t.affinity.store(mask, Ordering::Relaxed);
    }
    if is_current_thread(thread) {
        CURRENT_AFFINITY.with(|c| c.set(mask));
        publish_vcpu(mask);
    } else if let Some(t) = affinity_thread_object(thread) {
        // Parent set the child's handle: apply when that thread is current later via sync.
        let _ = t;
    }
}

/// Call on a title thread after its tid is known so a mask set on its handle becomes this thread's APIC id.
pub(crate) fn sync_vcpu_from_thread_affinity() {
    if !topology_publishes(topology_mode()) && topology_mode() != TopologyMode::Check {
        return;
    }
    let mask = stored_affinity((-2isize) as *mut c_void).unwrap_or(0);
    if mask != 0 {
        CURRENT_AFFINITY.with(|c| c.set(mask));
        publish_vcpu(mask);
    }
}

fn affinity_for_get(thread: *mut c_void) -> u64 {
    let mode = topology_mode();
    let mask = resolve_affinity_get(stored_affinity(thread), full_affinity_mask(), mode);
    if topology_publishes(mode) && is_current_thread(thread) {
        if let Some(stored) = stored_affinity(thread) {
            publish_vcpu(stored);
        }
    }
    mask
}

const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_NOT_OWNER: u32 = 288;
const ERROR_INVALID_FLAGS: u32 = 1004;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;

/// 100 ns ticks from 1601 to 1970.
const EPOCH_DIFFERENCE: u64 = 116_444_736_000_000_000;
const TICKS_PER_SECOND: u64 = 10_000_000;
const TICKS_PER_DAY: u64 = 86_400 * TICKS_PER_SECOND;
/// Days from 1601-01-01 to 1970-01-01.
const DAYS_1601_TO_1970: i64 = 134_774;

unsafe extern "C" {
    fn arc4random_buf(buf: *mut c_void, len: usize);
    fn localtime_r(time: *const i64, out: *mut Tm) -> *mut Tm;
}

/// libc's `struct tm` on macOS.
#[repr(C)]
struct Tm {
    sec: i32,
    min: i32,
    hour: i32,
    mday: i32,
    mon: i32,
    year: i32,
    wday: i32,
    yday: i32,
    isdst: i32,
    gmtoff: i64,
    zone: *const u8,
}

// SAFETY (every function below): the title passes the pointers its Windows
// call takes, valid for the structures named in each signature.

// Strings.

/// `n` units at `p`, or up to the NUL if `n` is negative.
unsafe fn units<'a, T: Copy + Default + PartialEq>(p: *const T, n: i32) -> &'a [T] {
    // SAFETY: as above.
    unsafe {
        let len = if n < 0 {
            (0..).take_while(|&i| *p.add(i) != T::default()).count()
        } else {
            n as usize
        };
        std::slice::from_raw_parts(p, len)
    }
}

/// Copies `text` out as `WideCharToMultiByte` and friends do: the count
/// needed if `size` is 0, else the count written, 0 with
/// `ERROR_INSUFFICIENT_BUFFER` if it does not fit.
fn copy_out<T: Copy>(text: &[T], out: *mut T, size: i32) -> i32 {
    if size < 0 {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if size == 0 {
        return text.len() as i32;
    }
    if out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if text.len() > size as usize {
        set_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the title's buffer of `size` elements.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len()) };
    text.len() as i32
}

// shortcut: every code page is read and written as UTF-8 (or Latin-1 for
// 28591 and 1252); the title's own text is ASCII or UTF-8.
pub extern "system" fn MultiByteToWideChar(
    code_page: u32,
    _flags: u32,
    src: *const u8,
    src_len: i32,
    out: *mut u16,
    size: i32,
) -> i32 {
    if src.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: see above.
    let bytes = unsafe { units(src, if src_len < 0 { -1 } else { src_len }) };
    let mut text: Vec<u16> = if matches!(code_page, 1252 | 28591) {
        bytes.iter().map(|&b| u16::from(b)).collect()
    } else {
        String::from_utf8_lossy(bytes).encode_utf16().collect()
    };
    if src_len < 0 {
        text.push(0);
    }
    copy_out(&text, out, size)
}

pub extern "system" fn WideCharToMultiByte(
    code_page: u32,
    _flags: u32,
    src: *const u16,
    src_len: i32,
    out: *mut u8,
    size: i32,
    default: *const u8,
    used_default: *mut i32,
) -> i32 {
    if src.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !used_default.is_null() {
        // SAFETY: see above.
        unsafe { used_default.write(0) };
    }
    // SAFETY: see above.
    let text =
        String::from_utf16_lossy(unsafe { units(src, if src_len < 0 { -1 } else { src_len }) });
    let mut replaced = false;
    let fallback = if default.is_null() {
        b'?'
    } else {
        // SAFETY: the title passes a pointer to a single default byte.
        unsafe { default.read() }
    };
    let mut bytes: Vec<u8> = if matches!(code_page, 1252 | 28591) {
        text.chars()
            .map(|c| match u8::try_from(u32::from(c)) {
                Ok(b) => b,
                Err(_) => {
                    replaced = true;
                    fallback
                }
            })
            .collect()
    } else {
        text.into_bytes()
    };
    if replaced && !used_default.is_null() {
        // SAFETY: see above.
        unsafe { used_default.write(1) };
    }
    if src_len < 0 {
        bytes.push(0);
    }
    copy_out(&bytes, out, size)
}

pub extern "system" fn lstrcmpW(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: see above.
    let (a, b) = unsafe { (units(a, -1), units(b, -1)) };
    a.cmp(b) as i32
}

const NORM_IGNORECASE: u32 = 1;
const LINGUISTIC_IGNORECASE: u32 = 0x10;

fn fold(unit: u16) -> u16 {
    char::from_u32(u32::from(unit))
        .and_then(|c| c.to_lowercase().next())
        .map_or(unit, |c| c as u32 as u16)
}

// shortcut: code unit order, with case folded when asked; no linguistic
// collation.
pub extern "system" fn CompareStringEx(
    _locale: *const u16,
    flags: u32,
    a: *const u16,
    a_len: i32,
    b: *const u16,
    b_len: i32,
    _version: *const c_void,
    _reserved: *const c_void,
    _param: isize,
) -> i32 {
    // SAFETY: see above.
    let (a, b) = unsafe { (units(a, a_len), units(b, b_len)) };
    let ignore = flags & (NORM_IGNORECASE | LINGUISTIC_IGNORECASE) != 0;
    let key = |s: &[u16]| -> Vec<u16> {
        s.iter()
            .map(|&u| if ignore { fold(u) } else { u })
            .collect()
    };
    match key(a).cmp(&key(b)) {
        std::cmp::Ordering::Less => 1,
        std::cmp::Ordering::Equal => 2,
        std::cmp::Ordering::Greater => 3,
    }
}

const CT_CTYPE1: u32 = 1;

pub extern "system" fn GetStringTypeW(kind: u32, src: *const u16, len: i32, out: *mut u16) -> i32 {
    if kind != CT_CTYPE1 || src.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: see above.
    for (i, &unit) in unsafe { units(src, len) }.iter().enumerate() {
        let c = char::from_u32(u32::from(unit)).unwrap_or('\0');
        let mut t = 0u16;
        if c.is_uppercase() {
            t |= 1;
        }
        if c.is_lowercase() {
            t |= 2;
        }
        if c.is_ascii_digit() {
            t |= 4;
        }
        if c.is_whitespace() {
            t |= 8;
        }
        if c.is_ascii_punctuation() {
            t |= 0x10;
        }
        if c.is_control() {
            t |= 0x20;
        }
        if c == ' ' || c == '\t' {
            t |= 0x40;
        }
        if c.is_ascii_hexdigit() {
            t |= 0x80;
        }
        if c.is_alphabetic() {
            t |= 0x100;
        }
        // SAFETY: the title's output array has one word per unit.
        unsafe { out.add(i).write(t) };
    }
    1
}

pub extern "system" fn GetCPInfo(code_page: u32, info: *mut u8) -> i32 {
    if info.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // CPINFO: MaxCharSize u32, DefaultChar[2], LeadByte[12].
    // SAFETY: a 18-byte structure.
    unsafe {
        std::ptr::write_bytes(info, 0, 18);
        info.cast::<u32>()
            .write_unaligned(if code_page == 65001 { 4 } else { 1 });
        info.add(4).write(b'?');
    }
    1
}

const LCMAP_LOWERCASE: u32 = 0x100;
const LCMAP_UPPERCASE: u32 = 0x200;

pub extern "system" fn LCMapStringEx(
    _locale: *const u16,
    flags: u32,
    src: *const u16,
    len: i32,
    out: *mut u16,
    size: i32,
    _version: *const c_void,
    _reserved: *const c_void,
    _param: isize,
) -> i32 {
    if src.is_null() || len == 0 {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: see above.
    let mut text = unsafe { units(src, len) }.to_vec();
    for unit in &mut text {
        let Some(c) = char::from_u32(u32::from(*unit)) else {
            continue;
        };
        let mapped = if flags & LCMAP_LOWERCASE != 0 {
            c.to_lowercase().next()
        } else if flags & LCMAP_UPPERCASE != 0 {
            c.to_uppercase().next()
        } else {
            None
        };
        if let Some(m) = mapped.filter(|m| (*m as u32) < 0x1_0000) {
            *unit = m as u32 as u16;
        }
    }
    if len < 0 {
        text.push(0);
    }
    copy_out(&text, out, size)
}

fn write_wide(text: &str, out: *mut u16, size: i32) -> i32 {
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    copy_out(&units, out, size)
}

pub extern "system" fn GetUserDefaultLocaleName(out: *mut u16, size: i32) -> i32 {
    write_wide("en-US", out, size)
}

pub extern "system" fn GetUserDefaultGeoName(out: *mut u16, size: i32) -> i32 {
    write_wide("US", out, size)
}

pub extern "system" fn LocaleNameToLCID(_name: *const u16, _flags: u32) -> u32 {
    0x0409
}

const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;

// shortcut: en-US; only the separators and names titles format with.
pub extern "system" fn GetLocaleInfoEx(
    _name: *const u16,
    kind: u32,
    out: *mut u16,
    size: i32,
) -> i32 {
    let text = match kind & !LOCALE_RETURN_NUMBER {
        0x0E => ".",
        0x0F => ",",
        0x10 => "3;0",
        0x5C | 0x59 => "en-US",
        0x02 | 0x04 => "English (United States)",
        _ => {
            set_error(ERROR_INVALID_FLAGS);
            return 0;
        }
    };
    write_wide(text, out, size)
}

/// `FormatMessage` with no message table: the id as text.
pub extern "system" fn FormatMessageA(
    flags: u32,
    _source: *const c_void,
    id: u32,
    _language: u32,
    out: *mut u8,
    size: u32,
    _args: *const c_void,
) -> u32 {
    const ALLOCATE_BUFFER: u32 = 0x100;
    let text = format!("Error {id}\0");
    if flags & ALLOCATE_BUFFER != 0 {
        // The title frees it with `LocalFree`, which keeps nothing to free.
        let leaked: &'static mut [u8] = Box::leak(text.into_bytes().into_boxed_slice());
        // SAFETY: with ALLOCATE_BUFFER `out` is a `char **`.
        unsafe { out.cast::<*mut u8>().write(leaked.as_mut_ptr()) };
        return (leaked.len() - 1) as u32;
    }
    if text.len() > size as usize {
        set_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the title's buffer of `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len()) };
    (text.len() - 1) as u32
}

/// `FormatMessageW`, the part a library uses (Microsoft Learn): `FROM_SYSTEM`, `FROM_STRING`
/// with `%1`..`%99` inserts, `IGNORE_INSERTS`, `ARGUMENT_ARRAY`, `ALLOCATE_BUFFER` and
/// `MAX_WIDTH_MASK` (other widths do not wrap: guess, `docs/native-host.md`). Other sources
/// (`FROM_HMODULE`) or flags fail with `ERROR_INVALID_PARAMETER`.
pub extern "system" fn FormatMessageW(
    flags: u32,
    source: *const c_void,
    id: u32,
    _language: u32,
    out: *mut u16,
    size: u32,
    args: *const c_void,
) -> u32 {
    const ALLOCATE_BUFFER: u32 = 0x100;
    const IGNORE_INSERTS: u32 = 0x200;
    const FROM_STRING: u32 = 0x400;
    const FROM_SYSTEM: u32 = 0x1000;
    const ARGUMENT_ARRAY: u32 = 0x2000;
    const MAX_WIDTH_MASK: u32 = 0xFF;
    let known = ALLOCATE_BUFFER | IGNORE_INSERTS | FROM_STRING | FROM_SYSTEM | ARGUMENT_ARRAY;
    let text = match flags & (FROM_STRING | FROM_SYSTEM) {
        _ if flags & !(known | MAX_WIDTH_MASK) != 0 || out.is_null() => None,
        FROM_SYSTEM => {
            let text = system_message(id);
            Some(if flags & MAX_WIDTH_MASK == MAX_WIDTH_MASK {
                text.trim_end_matches("\r\n").to_owned()
            } else {
                text
            })
        }
        FROM_STRING if !source.is_null() => {
            let format = files::wide_str(source.cast());
            let args = match () {
                () if flags & IGNORE_INSERTS != 0 => None,
                () if flags & ARGUMENT_ARRAY != 0 => Some(args.cast::<u64>()),
                // SAFETY: without `ARGUMENT_ARRAY`, `args` is a `va_list *`.
                () if !args.is_null() => Some(unsafe { args.cast::<*const u64>().read() }),
                () => Some(std::ptr::null()),
            };
            expand(&format, args)
        }
        _ => None,
    };
    let Some(text) = text else {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    let len = (units.len() - 1) as u32;
    if flags & ALLOCATE_BUFFER != 0 {
        // shortcut: leaked, as `FormatMessageA`'s, since `LocalFree` keeps nothing to free; give
        // them a heap if a title formats many messages.
        let leaked: &'static mut [u16] = Box::leak(units.into_boxed_slice());
        // SAFETY: with ALLOCATE_BUFFER `out` is a `wchar_t **`.
        unsafe { out.cast::<*mut u16>().write(leaked.as_mut_ptr()) };
        return len;
    }
    if units.len() > size as usize {
        set_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the title's buffer of `size` UTF-16 units.
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len()) };
    len
}

/// `FROM_SYSTEM`'s text for `id`, a Win32 error or the `HRESULT` of one, ending in "\r\n" as
/// Windows' do: its English text for common errors, else "Error 0x%08X". Guess: Windows fails
/// with `ERROR_MR_MID_NOT_FOUND` for an id it has no text for; a title that logs it is better
/// served by the number.
fn system_message(id: u32) -> String {
    let code = if id & 0xFFFF_0000 == 0x8007_0000 {
        id & 0xFFFF
    } else {
        id
    };
    let text = match code {
        0 => "The operation completed successfully.",
        1 => "Incorrect function.",
        2 => "The system cannot find the file specified.",
        3 => "The system cannot find the path specified.",
        4 => "The system cannot open the file.",
        5 => "Access is denied.",
        6 => "The handle is invalid.",
        8 => "Not enough memory resources are available to process this command.",
        14 => "Not enough memory resources are available to complete this operation.",
        50 => "The request is not supported.",
        87 => "The parameter is incorrect.",
        120 => "This function is not supported on this system.",
        122 => "The data area passed to a system call is too small.",
        0x8000_4001 => "Not implemented",
        0x8000_4002 => "No such interface supported",
        0x8000_4003 => "Invalid pointer",
        0x8000_4005 => "Unspecified error",
        _ => return format!("Error 0x{id:08X}\r\n"),
    };
    format!("{text}\r\n")
}

/// Expands a `FROM_STRING` message: `%1`..`%99` with an optional `!printf!` of `s`, `ls`, `ws`,
/// `d`, `i`, `u`, `x` or `X` (`!s!` when absent), and the escapes `%0` (ends the text), `%n`,
/// `%t`, `%%`, `%.`, `%!` and `% `. Arguments are 64-bit slots from `args`; `None` passes the
/// inserts through (`IGNORE_INSERTS`). `None` back for another `printf` or no arguments.
fn expand(format: &[u16], args: Option<*const u64>) -> Option<String> {
    let chars: Vec<char> = String::from_utf16_lossy(format).chars().collect();
    let mut text = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        if c != '%' {
            text.push(c);
            continue;
        }
        let Some(&next) = chars.get(i) else {
            text.push('%');
            break;
        };
        i += 1;
        match next {
            '0' => return Some(text),
            'n' => text.push_str("\r\n"),
            't' => text.push('\t'),
            '1'..='9' => {
                let start = i - 2;
                let mut n = next as usize - '0' as usize;
                if let Some(d) = chars.get(i).and_then(|c| c.to_digit(10)) {
                    n = n * 10 + d as usize;
                    i += 1;
                }
                let mut spec = String::from("s");
                if chars.get(i) == Some(&'!') {
                    let end = chars[i + 1..].iter().position(|&c| c == '!')? + i + 1;
                    spec = chars[i + 1..end].iter().collect();
                    i = end + 1;
                }
                let Some(args) = args else {
                    text.extend(&chars[start..i]);
                    continue;
                };
                if args.is_null() {
                    return None;
                }
                // SAFETY: the title passes an argument for each insert it uses.
                let arg = unsafe { args.add(n - 1).read_unaligned() };
                match spec.as_str() {
                    "s" | "ls" | "ws" if arg == 0 => return None,
                    "s" | "ls" | "ws" => {
                        text.push_str(&String::from_utf16_lossy(&files::wide_str(arg as _)));
                    }
                    "d" | "i" => text.push_str(&(arg as u32 as i32).to_string()),
                    "u" => text.push_str(&(arg as u32).to_string()),
                    "x" => text.push_str(&format!("{:x}", arg as u32)),
                    "X" => text.push_str(&format!("{:X}", arg as u32)),
                    _ => return None,
                }
            }
            other => text.push(other),
        }
    }
    Some(text)
}

pub extern "system" fn LocalFree(memory: *mut c_void) -> *mut c_void {
    let _ = memory;
    std::ptr::null_mut()
}

pub extern "system" fn GlobalFree(memory: *mut c_void) -> *mut c_void {
    LocalFree(memory)
}

pub extern "system" fn EncodePointer(pointer: *mut c_void) -> *mut c_void {
    pointer
}

pub extern "system" fn DecodePointer(pointer: *mut c_void) -> *mut c_void {
    pointer
}

// Time.

pub(super) fn now_ticks() -> u64 {
    EPOCH_DIFFERENCE + (clock::unix_time().as_nanos() / 100) as u64
}

/// Seconds east of UTC at the current time.
fn local_offset() -> i64 {
    let now = (now_ticks() - EPOCH_DIFFERENCE) / TICKS_PER_SECOND;
    let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
    // SAFETY: `localtime_r` fills the structure it is given.
    unsafe {
        localtime_r(&raw const now as *const i64, tm.as_mut_ptr());
        tm.assume_init().gmtoff
    }
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = i64::from(if m > 2 { m - 3 } else { m + 9 });
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `SYSTEMTIME`: year, month, day of week, day, hour, minute, second, ms.
type SystemTimeFields = [u16; 8];

fn to_system_time(ticks: u64) -> SystemTimeFields {
    let days = (ticks / TICKS_PER_DAY) as i64;
    let rest = ticks % TICKS_PER_DAY;
    let (y, m, d) = civil_from_days(days - DAYS_1601_TO_1970);
    let seconds = rest / TICKS_PER_SECOND;
    [
        y as u16,
        m as u16,
        ((days + 1) % 7) as u16,
        d as u16,
        (seconds / 3600) as u16,
        (seconds / 60 % 60) as u16,
        (seconds % 60) as u16,
        (rest % TICKS_PER_SECOND / 10_000) as u16,
    ]
}

fn days_in_month(year: u16, month: u16) -> u16 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap =
                (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
            if leap { 29 } else { 28 }
        }
        _ => 0,
    }
}

fn from_system_time(t: &SystemTimeFields) -> Option<u64> {
    let [y, m, _, d, h, mi, s, ms] = *t;
    if !(1601..=30827).contains(&y)
        || !(1..=12).contains(&m)
        || d == 0
        || d > days_in_month(y, m)
        || h > 23
        || mi > 59
        || s > 59
        || ms > 999
    {
        return None;
    }
    let days = days_from_civil(i64::from(y), u32::from(m), u32::from(d)) + DAYS_1601_TO_1970;
    let days = u64::try_from(days).ok()?;
    let seconds = u64::from(h) * 3600 + u64::from(mi) * 60 + u64::from(s);
    Some(days * TICKS_PER_DAY + seconds * TICKS_PER_SECOND + u64::from(ms) * 10_000)
}

pub extern "system" fn GetSystemTimeAsFileTime(out: *mut u64) {
    // SAFETY: a FILETIME (two words, 4-byte aligned).
    unsafe { out.write_unaligned(now_ticks()) };
}

pub extern "system" fn GetSystemTimePreciseAsFileTime(out: *mut u64) {
    GetSystemTimeAsFileTime(out);
}

pub extern "system" fn GetSystemTime(out: *mut SystemTimeFields) {
    // SAFETY: a SYSTEMTIME.
    unsafe { out.write_unaligned(to_system_time(now_ticks())) };
}

pub extern "system" fn GetLocalTime(out: *mut SystemTimeFields) {
    let ticks = now_ticks().wrapping_add_signed(local_offset() * TICKS_PER_SECOND as i64);
    // SAFETY: a SYSTEMTIME.
    unsafe { out.write_unaligned(to_system_time(ticks)) };
}

pub extern "system" fn FileTimeToSystemTime(ft: *const u64, out: *mut SystemTimeFields) -> i32 {
    if ft.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: a FILETIME and a SYSTEMTIME.
    unsafe { out.write_unaligned(to_system_time(ft.read_unaligned())) };
    1
}

pub extern "system" fn SystemTimeToFileTime(st: *const SystemTimeFields, out: *mut u64) -> i32 {
    if st.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: a SYSTEMTIME and a FILETIME.
    let fields = unsafe { st.read_unaligned() };
    match from_system_time(&fields) {
        Some(ticks) => {
            // SAFETY: as above.
            unsafe { out.write_unaligned(ticks) };
            1
        }
        None => {
            set_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

pub extern "system" fn FileTimeToLocalFileTime(ft: *const u64, out: *mut u64) -> i32 {
    if ft.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: two FILETIMEs.
    unsafe {
        out.write_unaligned(
            ft.read_unaligned()
                .wrapping_add_signed(local_offset() * TICKS_PER_SECOND as i64),
        )
    };
    1
}

pub extern "system" fn LocalFileTimeToFileTime(ft: *const u64, out: *mut u64) -> i32 {
    if ft.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: two FILETIMEs.
    unsafe {
        out.write_unaligned(
            ft.read_unaligned()
                .wrapping_add_signed(-local_offset() * TICKS_PER_SECOND as i64),
        )
    };
    1
}

/// `GetDateFormatEx` and `GetTimeFormatEx`: ISO 8601, whatever the format
/// asked for.
fn format_time(time: *const SystemTimeFields, date: bool, out: *mut u16, size: i32) -> i32 {
    let t = if time.is_null() {
        to_system_time(now_ticks().wrapping_add_signed(local_offset() * TICKS_PER_SECOND as i64))
    } else {
        // SAFETY: a SYSTEMTIME.
        unsafe { time.read_unaligned() }
    };
    let text = if date {
        format!("{:04}-{:02}-{:02}", t[0], t[1], t[3])
    } else {
        format!("{:02}:{:02}:{:02}", t[4], t[5], t[6])
    };
    write_wide(&text, out, size)
}

pub extern "system" fn GetDateFormatEx(
    _locale: *const u16,
    _flags: u32,
    time: *const SystemTimeFields,
    _format: *const u16,
    out: *mut u16,
    size: i32,
    _calendar: *const u16,
) -> i32 {
    format_time(time, true, out, size)
}

pub extern "system" fn GetTimeFormatEx(
    _locale: *const u16,
    _flags: u32,
    time: *const SystemTimeFields,
    _format: *const u16,
    out: *mut u16,
    size: i32,
) -> i32 {
    format_time(time, false, out, size)
}

// System information.

fn cpus() -> u32 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as u32)
}

pub extern "system" fn GetNativeSystemInfo(out: *mut u8) {
    // SYSTEM_INFO, 48 bytes.
    let n = guest_logical_cpus();
    let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    // SAFETY: the title's SYSTEM_INFO.
    unsafe {
        std::ptr::write_bytes(out, 0, 48);
        out.cast::<u16>().write_unaligned(9); // PROCESSOR_ARCHITECTURE_AMD64
        out.add(4).cast::<u32>().write_unaligned(4096);
        out.add(8).cast::<u64>().write_unaligned(0x1_0000);
        out.add(16).cast::<u64>().write_unaligned(0x7FFF_FFFE_FFFF);
        out.add(24).cast::<u64>().write_unaligned(mask);
        out.add(32).cast::<u32>().write_unaligned(n.min(64));
        out.add(36).cast::<u32>().write_unaligned(8664);
        out.add(40).cast::<u32>().write_unaligned(0x1_0000);
        out.add(44).cast::<u16>().write_unaligned(0x17);
    }
    super::jobgate::note_sysinfo(n.min(64), mask, "GetSystemInfo");
}

pub extern "system" fn GetSystemInfo(out: *mut u8) {
    GetNativeSystemInfo(out);
}

pub extern "system" fn GlobalMemoryStatusEx(out: *mut u8) -> i32 {
    let (fast, standard) = victory_gpu::console::current().title_memory();
    let total = (fast + standard) as u64;
    // MEMORYSTATUSEX, 64 bytes.
    // SAFETY: the title's structure.
    unsafe {
        out.add(4).cast::<u32>().write_unaligned(25);
        for (at, value) in [
            (8, total),
            (16, total * 3 / 4),
            (24, total),
            (32, total * 3 / 4),
            (40, 0x7FFF_FFFE_0000),
            (48, 0x7FFF_0000_0000),
            (56, 0),
        ] {
            out.add(at).cast::<u64>().write_unaligned(value);
        }
    }
    1
}

pub extern "system" fn GetLogicalProcessorInformation(out: *mut u8, length: *mut u32) -> i32 {
    if length.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION is 32 bytes: one entry per
    // core, and one for the package.
    let n = guest_logical_cpus().min(64);
    let needed = (n + 1) * 32;
    // SAFETY: the title's length word and buffer.
    unsafe {
        if out.is_null() || length.read_unaligned() < needed {
            length.write_unaligned(needed);
            set_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        std::ptr::write_bytes(out, 0, needed as usize);
        for i in 0..n {
            out.add(i as usize * 32)
                .cast::<u64>()
                .write_unaligned(1 << i);
        }
        let package = out.add(n as usize * 32);
        package
            .cast::<u64>()
            .write_unaligned(if n == 64 { u64::MAX } else { (1 << n) - 1 });
        package.add(8).cast::<u32>().write_unaligned(3);
        length.write_unaligned(needed);
    }
    super::jobgate::note_sysinfo(n, full_affinity_mask(), "GetLogicalProcessorInformation");
    1
}

pub extern "system" fn IsProcessorFeaturePresent(feature: u32) -> i32 {
    // SSE and later, RDTSC, NX, cmpxchg16b, XSAVE, AVX2, RDRAND: the console's CPU has them.
    // Not `__fastfail` (23): a failure then goes through `abort`, which we log.
    i32::from(matches!(
        feature,
        6 | 8 | 10 | 12 | 13 | 14 | 17 | 28 | 36 | 37 | 38
    ))
}

pub extern "system" fn IsDebuggerPresent() -> i32 {
    0
}

pub extern "system" fn UnhandledExceptionFilter(_info: *const c_void) -> i32 {
    0 // EXCEPTION_CONTINUE_SEARCH
}

pub extern "system" fn RtlCaptureStackBackTrace(
    _skip: u32,
    _count: u32,
    _frames: *mut *mut c_void,
    hash: *mut u32,
) -> u16 {
    if !hash.is_null() {
        // SAFETY: the title's hash word.
        unsafe { hash.write(0) };
    }
    0
}

/// The old form of `RtlUnwindEx`, with no context to start from.
pub extern "system" fn RtlUnwind(
    target_frame: u64,
    target_ip: usize,
    record: *mut seh::context::ExceptionRecord,
    value: u64,
) {
    // SAFETY: the title's own call; the unwinder checks what it walks.
    unsafe {
        seh::api::unwind_ex(
            target_frame,
            target_ip,
            record,
            value,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
}

pub extern "system" fn WerRegisterFile(_file: *const u16, _kind: u32, _flags: u32) -> i32 {
    0
}

// Processes and threads.

pub extern "system" fn GetCurrentProcess() -> isize {
    -1
}

pub extern "system" fn GetCurrentThread() -> isize {
    -2
}

pub extern "system" fn GetProcessId(_process: isize) -> u32 {
    std::process::id()
}

pub extern "system" fn OpenThread(_access: u32, _inherit: i32, _id: u32) -> *mut c_void {
    set_error(ERROR_ACCESS_DENIED);
    std::ptr::null_mut()
}

pub extern "system" fn GetThreadPriority(thread: *mut c_void) -> i32 {
    match thread_object(thread) {
        Some(t) => t.priority.load(Ordering::Relaxed),
        None if is_current_thread(thread) => CURRENT_PRIORITY.with(|p| p.get()),
        None => {
            set_error(ERROR_INVALID_HANDLE);
            i32::MAX
        }
    }
}

pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    let current = is_current_thread(thread);
    let obj = thread_object(thread);
    if let Some(t) = obj.as_ref() {
        t.priority.store(priority, Ordering::Relaxed);
    } else if current {
        CURRENT_PRIORITY.with(|p| p.set(priority));
    } else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if current {
        CURRENT_PRIORITY.with(|p| p.set(priority));
    }
    let self_tid = thread::current_id();
    let apply = current
        || obj
            .as_ref()
            .is_some_and(|t| t.tid.load(Ordering::Relaxed) == self_tid);
    if apply {
        thread::apply_win_priority(priority);
    }
    if std::env::var_os("VICTORY_TRACE_THREADS").is_some() {
        let tid = if current {
            self_tid
        } else {
            obj.as_ref()
                .map(|t| t.tid.load(Ordering::Relaxed))
                .unwrap_or(0)
        };
        let qos = victory_platform::qos::qos_for_win_priority(priority);
        tracing::warn!(
            tid,
            priority,
            qos = format_args!("{:#x}", qos.class),
            rel = qos.relative,
            current,
            apply,
            "SetThreadPriority"
        );
    }
    let tid = if current {
        self_tid
    } else {
        obj.as_ref()
            .map(|t| t.tid.load(Ordering::Relaxed))
            .unwrap_or(0)
    };
    super::jobgate::note_priority(tid, priority, apply);
    1
}

pub extern "system" fn SetProcessPriorityBoost(_process: isize, _disable: i32) -> i32 {
    1
}

pub extern "system" fn SetThreadIdealProcessorEx(
    thread: *mut c_void,
    ideal: *const u8,
    previous: *mut u8,
) -> i32 {
    if !previous.is_null() {
        // SAFETY: a PROCESSOR_NUMBER (group u16, number u8, reserved u8).
        unsafe { std::ptr::write_bytes(previous, 0, 4) };
    }
    if topology_mode() != TopologyMode::Off && !ideal.is_null() {
        // SAFETY: PROCESSOR_NUMBER: Group u16, Number u8, Reserved u8.
        let number = unsafe { ideal.add(2).read() };
        if u32::from(number) < guest_logical_cpus().min(64) {
            store_affinity(thread, 1u64 << number);
        }
        super::jobgate::note_ideal(thread::current_id(), number);
    }
    1
}

pub extern "system" fn GetThreadGroupAffinity(thread: *mut c_void, out: *mut u8) -> i32 {
    if out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mask = affinity_for_get(thread);
    // GROUP_AFFINITY: Mask u64, Group u16, 6 reserved bytes.
    // SAFETY: the title's structure.
    unsafe {
        std::ptr::write_bytes(out, 0, 16);
        out.cast::<u64>().write_unaligned(mask);
    }
    1
}

pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const u8,
    previous: *mut u8,
) -> i32 {
    if !previous.is_null() {
        GetThreadGroupAffinity(thread, previous);
    }
    let mask = if affinity.is_null() {
        0
    } else {
        // SAFETY: GROUP_AFFINITY starts with Mask u64.
        unsafe { affinity.cast::<u64>().read_unaligned() }
    };
    store_affinity(thread, mask);
    if std::env::var_os("VICTORY_TRACE_THREADS").is_some() {
        tracing::warn!(
            tid = thread::current_id(),
            mask = format_args!("{mask:#x}"),
            current = is_current_thread(thread),
            topology = format_args!("{:?}", topology_mode()),
            "SetThreadGroupAffinity"
        );
    }
    super::jobgate::note_affinity("SetThreadGroupAffinity", thread::current_id(), mask);
    1
}

pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    let previous = affinity_for_get(thread) as usize;
    store_affinity(thread, mask as u64);
    if std::env::var_os("VICTORY_TRACE_THREADS").is_some() {
        tracing::warn!(
            tid = thread::current_id(),
            mask = format_args!("{mask:#x}"),
            current = is_current_thread(thread),
            topology = format_args!("{:?}", topology_mode()),
            "SetThreadAffinityMask"
        );
    }
    super::jobgate::note_affinity("SetThreadAffinityMask", thread::current_id(), mask as u64);
    previous
}

pub extern "system" fn GetCurrentProcessorNumber() -> u32 {
    let cur = (-2isize) as *mut c_void;
    let _ = affinity_for_get(cur);
    let mask = match topology_mode() {
        TopologyMode::On | TopologyMode::Unique | TopologyMode::UniqueCheck => {
            stored_affinity(cur).unwrap_or(0)
        }
        TopologyMode::Off | TopologyMode::Check => 0,
    };
    current_vcpu_id(mask)
}

pub extern "system" fn GetCurrentProcessorNumberEx(out: *mut u8) -> i32 {
    if out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let number = GetCurrentProcessorNumber().min(255) as u8;
    // SAFETY: PROCESSOR_NUMBER (group u16, number u8, reserved u8).
    unsafe {
        std::ptr::write_bytes(out, 0, 4);
        out.add(2).write(number);
    }
    1
}

pub extern "system" fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize) {
    // SAFETY: the calling thread's own TEB, and the title's two words.
    unsafe {
        let teb = teb::current();
        high.write(teb.add(teb::OFF_STACK_BASE).cast::<usize>().read());
        low.write(teb.add(teb::OFF_STACK_LIMIT).cast::<usize>().read());
    }
}

pub extern "system" fn GetStartupInfoW(out: *mut u8) {
    // STARTUPINFOW is 104 bytes, `cb` first.
    // SAFETY: the title's structure.
    unsafe {
        std::ptr::write_bytes(out, 0, 104);
        out.cast::<u32>().write_unaligned(104);
    }
}

fn command_line() -> &'static [u16] {
    static LINE: LazyLock<Vec<u16>> = LazyLock::new(|| {
        let name = crate::runtime::main_image()
            .and_then(crate::runtime::image_path)
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "title.exe".into());
        format!("\"{name}\"").encode_utf16().chain([0]).collect()
    });
    &LINE
}

pub extern "system" fn GetCommandLineW() -> *const u16 {
    command_line().as_ptr()
}

pub extern "system" fn GetCommandLineA() -> *const u8 {
    static LINE: LazyLock<Vec<u8>> = LazyLock::new(|| {
        let text = String::from_utf16_lossy(&command_line()[..command_line().len() - 1]);
        text.into_bytes().into_iter().chain([0]).collect()
    });
    LINE.as_ptr()
}

/// The variable `name` of the process environment, which the C runtime's `getenv` reads too:
/// its own name and its value, matched ignoring case as Windows does.
fn env_entry(name: &str) -> Option<(String, String)> {
    std::env::var(name).ok().map(|v| (name.to_string(), v)).or_else(|| {
        std::env::vars_os()
            .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()))
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
    })
}

/// `GetEnvironmentVariable`'s result for `value` and the title's buffer of `size` units: the
/// units written without the NUL, or the room the value and its NUL need.
fn put_env_value<T: Copy + Default>(value: Option<Vec<T>>, buf: *mut T, size: u32) -> u32 {
    let Some(v) = value else {
        set_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    if buf.is_null() || (size as usize) <= v.len() {
        return v.len() as u32 + 1;
    }
    // SAFETY: the title's buffer of `size` units, which holds the value and its NUL.
    unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), buf, v.len());
        buf.add(v.len()).write(T::default());
    }
    v.len() as u32
}

/// Sets `name` (an existing variable of any case) to `value`, or removes it for `None`.
fn set_env(name: &str, value: Option<&str>) -> i32 {
    // The host's environment takes no `=` in a name (Windows' hidden `=C:` ones included).
    if name.is_empty() || name.contains('=') {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // One title writer at a time, so the name matched ignoring case is still the one set (two
    // threads setting `Foo` and `FOO` would otherwise make two variables).
    static WRITING: Mutex<()> = Mutex::new(());
    let _writing = lock(&WRITING);
    let key = env_entry(name).map_or_else(|| name.to_string(), |(k, _)| k);
    // shortcut: std::env locks around each of its calls, so this cannot race the C runtime's
    // getenv (std::env too) or GetEnvironmentVariable; host C code that calls libc's getenv
    // while a title thread sets a variable still can. Move to a title-private environment if a
    // crash ever points there.
    // SAFETY: the process environment, changed as the title asks, as `_putenv` does.
    unsafe {
        match value {
            Some(v) => std::env::set_var(&key, v),
            None => std::env::remove_var(&key),
        }
    }
    1
}

pub extern "system" fn GetEnvironmentVariableA(name: *const u8, buf: *mut u8, size: u32) -> u32 {
    if name.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: a NUL-terminated name.
    let name = String::from_utf8_lossy(unsafe { units(name, -1) });
    put_env_value(env_entry(&name).map(|(_, v)| v.into_bytes()), buf, size)
}

pub extern "system" fn GetEnvironmentVariableW(name: *const u16, buf: *mut u16, size: u32) -> u32 {
    if name.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: a NUL-terminated name.
    let name = String::from_utf16_lossy(unsafe { units(name, -1) });
    put_env_value(env_entry(&name).map(|(_, v)| v.encode_utf16().collect()), buf, size)
}

pub extern "system" fn SetEnvironmentVariableA(name: *const u8, value: *const u8) -> i32 {
    if name.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: NUL-terminated strings; a null value removes the variable.
    let (name, value) = unsafe {
        (
            String::from_utf8_lossy(units(name, -1)).into_owned(),
            (!value.is_null()).then(|| String::from_utf8_lossy(units(value, -1)).into_owned()),
        )
    };
    set_env(&name, value.as_deref())
}

pub extern "system" fn SetEnvironmentVariableW(name: *const u16, value: *const u16) -> i32 {
    if name.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: NUL-terminated strings; a null value removes the variable.
    let (name, value) = unsafe {
        (
            String::from_utf16_lossy(units(name, -1)),
            (!value.is_null()).then(|| String::from_utf16_lossy(units(value, -1))),
        )
    };
    set_env(&name, value.as_deref())
}

pub extern "system" fn GetModuleHandleExW(
    flags: u32,
    name: *const u16,
    out: *mut *mut c_void,
) -> i32 {
    const FROM_ADDRESS: u32 = 4;
    let module = if flags & FROM_ADDRESS != 0 {
        seh::unwind::image_base_of(name as usize).unwrap_or(0) as *mut c_void
    } else {
        crate::modules::kernel::GetModuleHandleW(name)
    };
    if module.is_null() {
        set_error(ERROR_MOD_NOT_FOUND);
        return 0;
    }
    if !out.is_null() {
        // SAFETY: the title's output word.
        unsafe { out.write(module) };
    }
    1
}

/// `MEMORY_BASIC_INFORMATION` (48 bytes) of the page at `address`.
pub extern "system" fn VirtualQuery(address: *const c_void, out: *mut u8, length: usize) -> usize {
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_FREE: u32 = 0x10000;
    const MEM_PRIVATE: u32 = 0x20000;
    if length < 48 || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let page = mem::page_size();
    let at = address as usize & !(page - 1);
    let (base, size, state, protect) = match mem::next_region(at) {
        Some(r) if r.base <= at => {
            let flags = match r.protect {
                Protect::NO_ACCESS => 0x01,
                Protect::READ => 0x02,
                Protect::READ_WRITE => 0x04,
                Protect::READ_EXECUTE => 0x20,
                _ => 0x40,
            };
            let state = if r.protect == Protect::NO_ACCESS {
                MEM_RESERVE
            } else {
                MEM_COMMIT
            };
            // The allocation: the image or the region of ours around it; the Mach region, a
            // run of one protection, only for memory that is neither.
            let base = seh::unwind::image_base_of(at)
                .or_else(|| super::region_at(at).map(|(base, _)| base))
                .unwrap_or(r.base);
            (base, r.base + r.len - at, state, flags)
        }
        next => (
            at,
            next.map_or(1 << 47, |r| r.base).saturating_sub(at),
            MEM_FREE,
            0x01,
        ),
    };
    // SAFETY: the title's 48-byte structure.
    unsafe {
        std::ptr::write_bytes(out, 0, 48);
        out.cast::<usize>().write_unaligned(at);
        out.add(8)
            .cast::<usize>()
            .write_unaligned(if state == MEM_FREE { 0 } else { base });
        out.add(16)
            .cast::<u32>()
            .write_unaligned(if state == MEM_FREE { 0 } else { protect });
        out.add(24).cast::<usize>().write_unaligned(size);
        out.add(32).cast::<u32>().write_unaligned(state);
        out.add(36)
            .cast::<u32>()
            .write_unaligned(if state == MEM_FREE { 1 } else { protect });
        out.add(40)
            .cast::<u32>()
            .write_unaligned(if state == MEM_FREE { 0 } else { MEM_PRIVATE });
    }
    48
}

pub extern "system" fn VirtualQueryEx(
    _process: isize,
    address: *const c_void,
    out: *mut u8,
    length: usize,
) -> usize {
    VirtualQuery(address, out, length)
}

// Synchronisation objects.

/// A mutex object: owned by a thread, recursive, released by that thread.
pub(crate) struct MutexObject {
    free: Semaphore,
    owner: AtomicU32,
    count: AtomicU32,
}

impl MutexObject {
    pub(super) fn new() -> MutexObject {
        MutexObject {
            free: Semaphore::new(1, 1).expect("semaphore"),
            owner: AtomicU32::new(0),
            count: AtomicU32::new(0),
        }
    }

    /// Takes it for the calling thread (again, if it has it).
    pub(crate) fn acquire(&self, timeout: Option<Duration>) -> bool {
        let me = thread::current_id();
        if self.owner.load(Ordering::Acquire) == me {
            self.count.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if !self.free.wait(timeout) {
            return false;
        }
        self.owner.store(me, Ordering::Release);
        self.count.store(1, Ordering::Relaxed);
        true
    }

    /// One release by the owner: `Some(true)` if the mutex is now free for
    /// another thread, `Some(false)` if still recursively owned, or `None` if
    /// the caller does not own it.
    pub(crate) fn release(&self) -> Option<bool> {
        if self.owner.load(Ordering::Acquire) != thread::current_id() {
            return None;
        }
        if self.count.fetch_sub(1, Ordering::Relaxed) == 1 {
            self.owner.store(0, Ordering::Release);
            self.free.release(1);
            Some(true)
        } else {
            Some(false)
        }
    }
}

pub extern "system" fn CreateMutexW(
    _attributes: *const c_void,
    initial_owner: i32,
    _name: *const u16,
) -> *mut c_void {
    let mutex = Arc::new(MutexObject::new());
    if initial_owner != 0 {
        mutex.acquire(Some(Duration::ZERO));
    }
    new_handle(Object::Mutex(mutex))
}

pub extern "system" fn CreateMutexA(
    attributes: *const c_void,
    initial_owner: i32,
    _name: *const u8,
) -> *mut c_void {
    CreateMutexW(attributes, initial_owner, std::ptr::null())
}

pub extern "system" fn CreateMutexExW(
    attributes: *const c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    CreateMutexW(attributes, i32::from(flags & 1 != 0), name)
}

pub extern "system" fn ReleaseMutex(handle: *mut c_void) -> i32 {
    let mutex = match lock(&super::HANDLES).get(&(handle as usize)) {
        Some(Object::Mutex(m)) => Some(m.clone()),
        _ => None,
    };
    let Some(mutex) = mutex else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let Some(freed) = mutex.release() else {
        set_error(ERROR_NOT_OWNER);
        return 0;
    };
    if freed {
        super::sync::signalled();
    }
    1
}

pub extern "system" fn CreateEventA(
    attributes: *const c_void,
    manual_reset: i32,
    initial: i32,
    _name: *const u8,
) -> *mut c_void {
    super::CreateEventW(attributes, manual_reset, initial, std::ptr::null())
}

pub extern "system" fn CreateEventExW(
    attributes: *const c_void,
    _name: *const u16,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    // CREATE_EVENT_MANUAL_RESET 1, CREATE_EVENT_INITIAL_SET 2.
    super::CreateEventW(
        attributes,
        i32::from(flags & 1 != 0),
        i32::from(flags & 2 != 0),
        std::ptr::null(),
    )
}

pub extern "system" fn CreateSemaphoreExW(
    attributes: *const c_void,
    initial: i32,
    max: i32,
    _name: *const u16,
    _flags: u32,
    _access: u32,
) -> *mut c_void {
    super::CreateSemaphoreW(attributes, initial, max, std::ptr::null())
}

/// A waitable timer: an event driven by at most one worker thread per timer,
/// with `reset`, `set`, re-arm and cancellation serialised under `state`.
pub(crate) struct TimerObject {
    pub(crate) event: Arc<Event>,
    inner: Arc<TimerInner>,
}

struct TimerInner {
    event: Arc<Event>,
    state: Mutex<TimerState>,
    changed: Condvar,
}

#[derive(Default)]
struct TimerState {
    generation: u64,
    arm: Option<(Instant, Duration)>,
    worker_running: bool,
    closed: bool,
}

impl Drop for TimerObject {
    fn drop(&mut self) {
        let mut st = lock(&self.inner.state);
        st.closed = true;
        st.arm = None;
        self.inner.changed.notify_all();
    }
}

fn timer_worker(inner: Arc<TimerInner>) {
    let mut st = lock(&inner.state);
    loop {
        if st.closed {
            st.worker_running = false;
            return;
        }
        let Some((deadline, period)) = st.arm else {
            st.worker_running = false;
            return;
        };
        let generation = st.generation;
        let now = Instant::now();
        if now >= deadline {
            inner.event.set();
            st.arm = (!period.is_zero()).then(|| (now + period, period));
            drop(st);
            super::sync::signalled();
            st = lock(&inner.state);
            continue;
        }
        st = inner
            .changed
            .wait_timeout_while(st, deadline - now, |s| !s.closed && s.generation == generation)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

pub extern "system" fn CreateWaitableTimerW(
    _attributes: *const c_void,
    manual_reset: i32,
    _name: *const u16,
) -> *mut c_void {
    let Ok(event) = Event::new(manual_reset != 0, false) else {
        set_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let event = Arc::new(event);
    let inner = Arc::new(TimerInner {
        event: event.clone(),
        state: Mutex::default(),
        changed: Condvar::new(),
    });
    new_handle(Object::Timer(Arc::new(TimerObject { event, inner })))
}

pub extern "system" fn CreateWaitableTimerExW(
    attributes: *const c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    CreateWaitableTimerW(attributes, i32::from(flags & 1 != 0), name)
}

/// How long until `due` (negative: relative, 100 ns; positive: an absolute FILETIME).
fn until(due: i64) -> Duration {
    let ticks = if due < 0 {
        due.unsigned_abs()
    } else {
        // shortcut: waits use host time at debug rates, scale wait durations if virtual deadlines must match them.
        (due as u64).saturating_sub(now_ticks())
    };
    Duration::from_nanos(ticks.saturating_mul(100))
}

fn timer_of(handle: *mut c_void) -> Option<Arc<TimerObject>> {
    match lock(&super::HANDLES).get(&(handle as usize)) {
        Some(Object::Timer(t)) => Some(t.clone()),
        _ => None,
    }
}

// shortcut: the completion routine of `SetWaitableTimer` never runs (it
// needs an alertable wait); the event is what titles wait on.
pub extern "system" fn SetWaitableTimer(
    handle: *mut c_void,
    due: *const i64,
    period_ms: i32,
    _routine: *const c_void,
    _arg: *const c_void,
    _resume: i32,
) -> i32 {
    if due.is_null() || period_ms < 0 {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(timer) = timer_of(handle) else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: checked non-null; the title's due time.
    let first = until(unsafe { due.read_unaligned() });
    let period = Duration::from_millis(period_ms as u64);
    let now = Instant::now();
    let mut st = lock(&timer.inner.state);
    st.generation = st.generation.wrapping_add(1);
    timer.event.reset();
    let fired_now = first.is_zero();
    if fired_now {
        timer.event.set();
        st.arm = (!period.is_zero()).then(|| (now + period, period));
    } else {
        st.arm = Some((now + first, period));
    }
    if st.arm.is_some() && !st.worker_running {
        st.worker_running = true;
        let inner = timer.inner.clone();
        std::thread::spawn(move || timer_worker(inner));
    } else {
        timer.inner.changed.notify_all();
    }
    drop(st);
    if fired_now {
        super::sync::signalled();
    }
    1
}

pub extern "system" fn SetWaitableTimerEx(
    handle: *mut c_void,
    due: *const i64,
    period_ms: i32,
    routine: *const c_void,
    arg: *const c_void,
    _context: *const c_void,
    _tolerable: u32,
) -> i32 {
    SetWaitableTimer(handle, due, period_ms, routine, arg, 0)
}

pub extern "system" fn CancelWaitableTimer(handle: *mut c_void) -> i32 {
    let Some(timer) = timer_of(handle) else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut st = lock(&timer.inner.state);
    st.generation = st.generation.wrapping_add(1);
    st.arm = None;
    timer.inner.changed.notify_all();
    1
}

// Interlocked singly linked lists: the header is ours (head pointer, depth),
// every access goes through one lock.

static SLISTS: Mutex<()> = Mutex::new(());

pub extern "system" fn InitializeSListHead(head: *mut usize) {
    // SAFETY: a 16-byte SLIST_HEADER.
    unsafe {
        head.write(0);
        head.add(1).write(0);
    }
}

pub extern "system" fn InterlockedPushEntrySList(
    head: *mut usize,
    entry: *mut usize,
) -> *mut usize {
    let _held = lock(&SLISTS);
    // SAFETY: the header and the entry (whose first word links to the next).
    unsafe {
        let first = head.read();
        entry.write(first);
        head.write(entry as usize);
        head.add(1).write(head.add(1).read() + 1);
        first as *mut usize
    }
}

pub extern "system" fn InterlockedPopEntrySList(head: *mut usize) -> *mut usize {
    let _held = lock(&SLISTS);
    // SAFETY: as above.
    unsafe {
        let first = head.read() as *mut usize;
        if !first.is_null() {
            head.write(first.read());
            head.add(1).write(head.add(1).read() - 1);
        }
        first
    }
}

pub extern "system" fn InterlockedFlushSList(head: *mut usize) -> *mut usize {
    let _held = lock(&SLISTS);
    // SAFETY: as above.
    unsafe {
        let first = head.read();
        head.write(0);
        head.add(1).write(0);
        first as *mut usize
    }
}

pub extern "system" fn QueryDepthSList(head: *const usize) -> u16 {
    let _held = lock(&SLISTS);
    // SAFETY: as above.
    unsafe { head.add(1).read() as u16 }
}

/// `InitOnceExecuteOnce`: the word holds 0 (new), 1 (running) or the
/// callback's context with 2 set (done).
pub extern "system" fn InitOnceExecuteOnce(
    once: *mut AtomicU64,
    init: usize,
    parameter: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    // SAFETY: the title's INIT_ONCE, a pointer-sized word.
    let word = unsafe { &*once };
    loop {
        match word.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(state) if state & 3 == 2 => {
                if !context.is_null() {
                    // SAFETY: the title's output word.
                    unsafe { context.write((state & !3) as *mut c_void) };
                }
                return 1;
            }
            Err(_) => std::thread::sleep(Duration::from_micros(200)),
        }
    }
    let mut result: *mut c_void = std::ptr::null_mut();
    // SAFETY: the title's own init routine, `BOOL (INIT_ONCE *, PVOID, PVOID *)`.
    let ok = unsafe {
        crate::title::call_win64(
            init,
            &[once as u64, parameter as u64, &raw mut result as u64],
        )
    } as u32
        != 0;
    if ok {
        word.store(result as u64 | 2, Ordering::Release);
        if !context.is_null() {
            // SAFETY: the title's output word.
            unsafe { context.write(result) };
        }
        1
    } else {
        word.store(0, Ordering::Release);
        0
    }
}

// Fiber local storage, per thread (a fiber is a thread here).

const FLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
const FLS_SLOTS: usize = 4096;

static FLS_USED: Mutex<Vec<bool>> = Mutex::new(Vec::new());

/// Bumped each time a slot is handed out: a thread's value from an earlier owner of the slot
/// reads 0, as Windows clears a freed slot in every thread.
static FLS_GENERATION: [AtomicU32; FLS_SLOTS] = [const { AtomicU32::new(0) }; FLS_SLOTS];

thread_local! {
    /// Each slot's value and the generation it was set in.
    static FLS_VALUES: std::cell::RefCell<Vec<(u32, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

// shortcut: the destructor callback is not called (at thread end or `FlsFree`).
pub extern "system" fn FlsAlloc(_callback: usize) -> u32 {
    let mut used = lock(&FLS_USED);
    let free = used.iter().position(|u| !u).unwrap_or(used.len());
    if free >= FLS_SLOTS {
        set_error(ERROR_INVALID_PARAMETER);
        return FLS_OUT_OF_INDEXES;
    }
    if free == used.len() {
        used.push(true);
    }
    used[free] = true;
    FLS_GENERATION[free].fetch_add(1, Ordering::Relaxed);
    free as u32
}

pub extern "system" fn FlsFree(index: u32) -> i32 {
    match lock(&FLS_USED).get_mut(index as usize) {
        Some(used) if *used => {
            *used = false;
            1
        }
        _ => {
            set_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

pub extern "system" fn FlsGetValue(index: u32) -> usize {
    set_error(0);
    let Some(generation) = FLS_GENERATION.get(index as usize) else {
        return 0;
    };
    let generation = generation.load(Ordering::Relaxed);
    FLS_VALUES.with(|v| match v.borrow().get(index as usize) {
        Some(&(set_in, value)) if set_in == generation => value,
        _ => 0,
    })
}

pub extern "system" fn FlsSetValue(index: u32, value: usize) -> i32 {
    if !lock(&FLS_USED).get(index as usize).is_some_and(|u| *u) {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    FLS_VALUES.with(|v| {
        let mut v = v.borrow_mut();
        if v.len() <= index as usize {
            v.resize(index as usize + 1, (0, 0));
        }
        v[index as usize] = (FLS_GENERATION[index as usize].load(Ordering::Relaxed), value);
    });
    1
}

// One worker per submission or timer arm. Callbacks use the Windows ABI
// (instance, context, object).
pub(crate) struct PoolObject {
    callback: usize,
    context: usize,
    state: Mutex<PoolState>,
    changed: Condvar,
}

#[derive(Default)]
struct PoolState {
    /// Replacing the deadline retires workers still waiting for it.
    timer_generation: u64,
    /// Canceling queued callbacks invalidates their tickets, including after a rearm.
    cancel_generation: u64,
    queued: u32,
    running: u32,
}

impl PoolState {
    fn queue_callback(&mut self) -> u64 {
        self.queued += 1;
        self.cancel_generation
    }

    fn take_queued(&mut self, ticket: u64) -> bool {
        if ticket != self.cancel_generation {
            return false;
        }
        self.queued -= 1;
        true
    }
}

/// What a callback gets as its instance: nothing it can use, but not null.
static INSTANCE: u64 = 0;

fn new_pool_object(callback: usize, context: usize) -> *mut PoolObject {
    Box::into_raw(Box::new(PoolObject {
        callback,
        context,
        state: Mutex::default(),
        changed: Condvar::new(),
    }))
}

impl PoolObject {
    fn submit(&'static self, state: &mut PoolState, delay: Duration, period: Duration) {
        let generation = state.timer_generation;
        let armed = Instant::now();
        // An immediately due callback is queued before the submitting call returns.
        let mut ticket = delay.is_zero().then(|| state.queue_callback());
        std::thread::spawn(move || {
            let mut state = lock(&self.state);
            let mut delay = delay.saturating_sub(armed.elapsed());
            loop {
                let run = if let Some(epoch) = ticket.take() {
                    state.take_queued(epoch)
                } else {
                    (state, _) = self
                        .changed
                        .wait_timeout_while(state, delay, |s| s.timer_generation == generation)
                        .unwrap_or_else(|e| e.into_inner());
                    if state.timer_generation != generation {
                        return;
                    }
                    // The waiting worker starts the callback directly at expiry.
                    true
                };
                if run {
                    state.running += 1;
                    drop(state);
                    // SAFETY: the title's TP_WORK_CALLBACK or TP_TIMER_CALLBACK.
                    unsafe {
                        crate::title::call_win64(
                            self.callback,
                            &[
                                &raw const INSTANCE as u64,
                                self.context as u64,
                                self as *const Self as u64,
                            ],
                        )
                    };
                    state = lock(&self.state);
                    state.running -= 1;
                    self.changed.notify_all();
                }
                if period.is_zero() || state.timer_generation != generation {
                    return;
                }
                delay = period;
            }
        });
    }

    fn wait_idle(&self, cancel: bool) {
        let mut state = lock(&self.state);
        if cancel && state.queued != 0 {
            state.cancel_generation = state.cancel_generation.wrapping_add(1);
            state.queued = 0;
            self.changed.notify_all();
        }
        drop(
            self.changed
                .wait_while(state, |s| s.queued != 0 || s.running != 0)
                .unwrap_or_else(|e| e.into_inner()),
        );
    }
}

pub extern "system" fn CreateThreadpoolWork(
    callback: usize,
    context: usize,
    _environment: *const c_void,
) -> *mut PoolObject {
    new_pool_object(callback, context)
}

pub extern "system" fn SubmitThreadpoolWork(work: *mut PoolObject) {
    // SAFETY: pool objects live for the life of the process.
    let o = unsafe { &*work };
    o.submit(&mut lock(&o.state), Duration::ZERO, Duration::ZERO);
}

pub extern "system" fn WaitForThreadpoolWorkCallbacks(work: *mut PoolObject, cancel: i32) {
    // SAFETY: as above.
    unsafe { &*work }.wait_idle(cancel != 0);
}

pub extern "system" fn CloseThreadpoolWork(work: *mut PoolObject) {
    // SAFETY: as above.
    unsafe { &*work }.wait_idle(false);
}

pub extern "system" fn CreateThreadpoolTimer(
    callback: usize,
    context: usize,
    _environment: *const c_void,
) -> *mut PoolObject {
    new_pool_object(callback, context)
}

pub extern "system" fn SetThreadpoolTimer(
    timer: *mut PoolObject,
    due: *const i64,
    period_ms: u32,
    _window_ms: u32,
) {
    // SAFETY: as above.
    let o = unsafe { &*timer };
    let mut state = lock(&o.state);
    state.timer_generation = state.timer_generation.wrapping_add(1);
    o.changed.notify_all();
    if !due.is_null() {
        // SAFETY: the title's due time.
        let delay = until(unsafe { due.read_unaligned() });
        o.submit(
            &mut state,
            delay,
            Duration::from_millis(u64::from(period_ms)),
        );
    }
}

pub extern "system" fn WaitForThreadpoolTimerCallbacks(timer: *mut PoolObject, cancel: i32) {
    // SAFETY: as above.
    unsafe { &*timer }.wait_idle(cancel != 0);
}

pub extern "system" fn CloseThreadpoolTimer(timer: *mut PoolObject) {
    SetThreadpoolTimer(timer, std::ptr::null(), 0, 0);
    WaitForThreadpoolTimerCallbacks(timer, 1);
}

pub extern "system" fn CallbackMayRunLong(_instance: *const c_void) -> i32 {
    0
}

pub extern "system" fn DisassociateCurrentThreadFromCallback(_instance: *const c_void) {}

pub extern "system" fn FreeLibraryWhenCallbackReturns(
    _instance: *const c_void,
    _module: *mut c_void,
) {
}

// Files the file module has no answer for.

pub extern "system" fn GetFileInformationByHandle(handle: *mut c_void, out: *mut u8) -> i32 {
    let Some(m) = files::metadata_of(handle) else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    use std::os::unix::fs::MetadataExt;
    // BY_HANDLE_FILE_INFORMATION, 52 bytes.
    // SAFETY: the title's structure.
    unsafe {
        let put = |at: usize, v: u32| out.add(at).cast::<u32>().write_unaligned(v);
        let put64 = |at: usize, v: u64| out.add(at).cast::<u64>().write_unaligned(v);
        put(0, files::attributes_of(&m));
        put64(4, files::filetime(m.created()));
        put64(12, files::filetime(m.accessed()));
        put64(20, files::filetime(m.modified()));
        put(28, 1);
        put(32, (m.len() >> 32) as u32);
        put(36, m.len() as u32);
        put(40, m.nlink() as u32);
        put(44, (m.ino() >> 32) as u32);
        put(48, m.ino() as u32);
    }
    1
}

pub extern "system" fn GetFileTime(
    handle: *mut c_void,
    created: *mut u64,
    accessed: *mut u64,
    written: *mut u64,
) -> i32 {
    let Some(m) = files::metadata_of(handle) else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    for (out, time) in [
        (created, m.created()),
        (accessed, m.accessed()),
        (written, m.modified()),
    ] {
        if !out.is_null() {
            // SAFETY: the title's FILETIME or null.
            unsafe { out.write_unaligned(files::filetime(time)) };
        }
    }
    1
}

// shortcut: times and attributes are not changed (the host's own stay).
pub extern "system" fn SetFileTime(
    _handle: *mut c_void,
    _created: *const u64,
    _accessed: *const u64,
    _written: *const u64,
) -> i32 {
    1
}

pub extern "system" fn SetFileAttributesW(_path: *const u16, _attributes: u32) -> i32 {
    1
}

pub extern "system" fn GetDiskFreeSpaceExW(
    _path: *const u16,
    available: *mut u64,
    total: *mut u64,
    free: *mut u64,
) -> i32 {
    const TB: u64 = 1 << 40;
    for (out, value) in [(available, TB / 2), (total, TB), (free, TB / 2)] {
        if !out.is_null() {
            // SAFETY: the title's output word or null.
            unsafe { out.write_unaligned(value) };
        }
    }
    1
}

pub extern "system" fn GetTempPathW(size: u32, out: *mut u16) -> u32 {
    // The console's temporary files drive.
    let text: Vec<u16> = r"T:\".encode_utf16().chain([0]).collect();
    if (size as usize) < text.len() {
        return text.len() as u32;
    }
    if out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: the title's buffer of `size` units.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len()) };
    (text.len() - 1) as u32
}

pub extern "system" fn MoveFileExW(from: *const u16, to: *const u16, _flags: u32) -> i32 {
    let (Some(from), Some(to)) = (files::wide_path(from), files::wide_path(to)) else {
        set_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    match std::fs::rename(&from, &to) {
        Ok(()) => 1,
        Err(e) => {
            set_error(files::win32_error(&e, &from));
            0
        }
    }
}

pub extern "system" fn CreateFile2(
    path: *const u16,
    access: u32,
    share: u32,
    disposition: u32,
    _parameters: *const c_void,
) -> *mut c_void {
    files::CreateFileW(
        path,
        access,
        share,
        std::ptr::null(),
        disposition,
        0,
        std::ptr::null_mut(),
    )
}

pub extern "system" fn CopyFile2(
    from: *const u16,
    to: *const u16,
    _parameters: *const c_void,
) -> i32 {
    let (Some(from), Some(to)) = (files::wide_path(from), files::wide_path(to)) else {
        return 0x8007_0002_u32 as i32; // HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)
    };
    match std::fs::copy(&from, &to) {
        Ok(_) => 0,
        Err(e) => 0x8007_0000_u32 as i32 | files::win32_error(&e, &from) as i32,
    }
}

pub extern "system" fn CreateHardLinkW(
    _link: *const u16,
    _target: *const u16,
    _security: *const c_void,
) -> i32 {
    set_error(ERROR_NOT_SUPPORTED);
    0
}

pub extern "system" fn CreateSymbolicLinkW(
    _link: *const u16,
    _target: *const u16,
    _flags: u32,
) -> u8 {
    set_error(ERROR_NOT_SUPPORTED);
    0
}

// Named pipes: the console has none to connect to.

pub extern "system" fn SetNamedPipeHandleState(
    _pipe: *mut c_void,
    _mode: *const u32,
    _max_collection: *const u32,
    _timeout: *const u32,
) -> i32 {
    set_error(ERROR_INVALID_HANDLE);
    0
}

pub extern "system" fn WaitNamedPipeW(_name: *const u16, _timeout: u32) -> i32 {
    set_error(ERROR_FILE_NOT_FOUND);
    0
}

// Process state notifications: the title is told of nothing.

pub extern "system" fn RegisterAppStateChangeNotification(
    _routine: usize,
    _context: *const c_void,
    registration: *mut *mut c_void,
) -> u32 {
    if !registration.is_null() {
        // SAFETY: the title's output word.
        unsafe { registration.write(0x10 as *mut c_void) };
    }
    0
}

pub extern "system" fn UnregisterAppStateChangeNotification(_registration: *mut c_void) {}

pub extern "system" fn RegisterAppConstrainedChangeNotification(
    routine: usize,
    context: *const c_void,
    registration: *mut *mut c_void,
) -> u32 {
    RegisterAppStateChangeNotification(routine, context, registration)
}

pub extern "system" fn UnregisterAppConstrainedChangeNotification(_registration: *mut c_void) {}

// COM: nothing is registered.

pub extern "system" fn CoInitializeEx(_reserved: *const c_void, _model: u32) -> i32 {
    0
}

pub extern "system" fn CoUninitialize() {}

pub extern "system" fn CoCreateInstance(
    class: *const c_void,
    _outer: *const c_void,
    _context: u32,
    interface: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if let Some(hr) = super::wasapi::create(class, interface, out) {
        return hr;
    }
    static SEEN: Mutex<Vec<([u8; 16], [u8; 16])>> = Mutex::new(Vec::new());
    let guid = |p: *const c_void| {
        let mut g = [0u8; 16];
        if !p.is_null() {
            // SAFETY: a 16-byte GUID.
            g.copy_from_slice(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 16) });
        }
        g
    };
    let key = (guid(class), guid(interface));
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&key) {
        seen.push(key);
        tracing::info!(class = ?key.0, interface = ?key.1, "CoCreateInstance: class not registered");
    }
    drop(seen);
    if !out.is_null() {
        // SAFETY: the title's output pointer.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    0x8004_0154_u32 as i32 // REGDB_E_CLASSNOTREG
}

pub extern "system" fn CoTaskMemFree(_memory: *mut c_void) {}

pub extern "system" fn CoCreateGuid(out: *mut u8) -> i32 {
    // SAFETY: a 16-byte GUID.
    unsafe {
        arc4random_buf(out.cast(), 16);
        // Version 4, variant 1.
        *out.add(7) = *out.add(7) & 0x0F | 0x40;
        *out.add(8) = *out.add(8) & 0x3F | 0x80;
    }
    0
}

pub extern "system" fn StringFromGUID2(guid: *const u8, out: *mut u16, size: i32) -> i32 {
    if guid.is_null() || out.is_null() || size <= 0 {
        return 0;
    }
    // SAFETY: a 16-byte GUID.
    let g = unsafe { std::slice::from_raw_parts(guid, 16) };
    let text = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        u32::from_le_bytes([g[0], g[1], g[2], g[3]]),
        u16::from_le_bytes([g[4], g[5]]),
        u16::from_le_bytes([g[6], g[7]]),
        g[8],
        g[9],
        g[10],
        g[11],
        g[12],
        g[13],
        g[14],
        g[15]
    );
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    if (size as usize) < units.len() {
        return 0;
    }
    // SAFETY: the title's buffer of `size` units.
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len()) };
    units.len() as i32
}

pub extern "system" fn PropVariantClear(variant: *mut u8) -> i32 {
    // SAFETY: a 24-byte PROPVARIANT; clearing leaves VT_EMPTY.
    unsafe { std::ptr::write_bytes(variant, 0, 24) };
    0
}

// Registry: no keys, but the one the title reads its device type from (see
// `modules::xsystem`).

const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32 as i32 as isize;
const OEM_KEY: &str = r"Software\Microsoft\Windows NT\CurrentVersion\OEM";
/// Stands for the opened OEM key.
static OEM: u8 = 0;

fn wide_is(text: *const u16, expected: &str) -> bool {
    if text.is_null() {
        return false;
    }
    // SAFETY: the title passes a NUL-terminated string.
    let text = unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    };
    text.eq_ignore_ascii_case(expected)
}

fn open_key(key: isize, sub: *const u16, result: *mut *mut c_void) -> i32 {
    if key == HKEY_LOCAL_MACHINE && wide_is(sub, OEM_KEY) && !result.is_null() {
        // SAFETY: the title passes room for a key.
        unsafe { result.write((&raw const OEM).cast_mut().cast()) };
        return 0;
    }
    ERROR_FILE_NOT_FOUND as i32
}

pub extern "system" fn RegOpenKeyExW(
    key: isize,
    sub_key: *const u16,
    _options: u32,
    _access: u32,
    result: *mut *mut c_void,
) -> i32 {
    open_key(key, sub_key, result)
}

pub extern "system" fn RegOpenKeyW(
    key: isize,
    sub_key: *const u16,
    result: *mut *mut c_void,
) -> i32 {
    open_key(key, sub_key, result)
}

pub extern "system" fn RegQueryValueExW(
    key: isize,
    name: *const u16,
    _reserved: *const u32,
    kind: *mut u32,
    data: *mut u8,
    size: *mut u32,
) -> i32 {
    if key != (&raw const OEM) as isize || !wide_is(name, "ConsoleMode") {
        return ERROR_FILE_NOT_FOUND as i32;
    }
    const ERROR_MORE_DATA: i32 = 234;
    // SAFETY: the title passes valid or null pointers, sized by `size`.
    unsafe {
        if !kind.is_null() {
            kind.write(4); // REG_DWORD
        }
        if size.is_null() {
            return 0;
        }
        let room = size.read();
        size.write(4);
        if data.is_null() {
            return 0;
        }
        if room < 4 {
            return ERROR_MORE_DATA;
        }
        data.cast::<u32>().write_unaligned(crate::modules::xsystem::console_mode(
            victory_gpu::console::current(),
        ));
    }
    0
}

pub extern "system" fn RegCloseKey(_key: isize) -> i32 {
    0
}

// ETW: no listeners, so every event is dropped.

pub extern "system" fn EventRegister(
    _provider: *const c_void,
    _callback: usize,
    _context: *const c_void,
    handle: *mut u64,
) -> u32 {
    if !handle.is_null() {
        // SAFETY: the title's REGHANDLE.
        unsafe { handle.write(0) };
    }
    0
}

pub extern "system" fn EventUnregister(_handle: u64) -> u32 {
    0
}

pub extern "system" fn EventSetInformation(
    _handle: u64,
    _class: u32,
    _info: *const c_void,
    _len: u32,
) -> u32 {
    0
}

pub extern "system" fn EventWriteTransfer(
    _handle: u64,
    _descriptor: *const c_void,
    _activity: *const c_void,
    _related: *const c_void,
    _count: u32,
    _data: *const c_void,
) -> u32 {
    0
}

// bcrypt.

pub extern "system" fn BCryptOpenAlgorithmProvider(
    handle: *mut *mut c_void,
    _algorithm: *const u16,
    _implementation: *const u16,
    _flags: u32,
) -> i32 {
    // SAFETY: the title's output word. Only the RNG is real: the handle
    // is an opaque non-null value.
    unsafe { handle.write(0x20 as *mut c_void) };
    0
}

pub extern "system" fn BCryptCloseAlgorithmProvider(_handle: *mut c_void, _flags: u32) -> i32 {
    0
}

pub extern "system" fn BCryptGenRandom(
    _algorithm: *mut c_void,
    buffer: *mut u8,
    len: u32,
    _flags: u32,
) -> i32 {
    // SAFETY: the title's buffer of `len` bytes.
    unsafe { arc4random_buf(buffer.cast(), len as usize) };
    0
}

// crypt32: no certificates.

pub extern "system" fn CertOpenSystemStoreW(_provider: usize, _store: *const u16) -> *mut c_void {
    set_error(ERROR_FILE_NOT_FOUND);
    std::ptr::null_mut()
}

pub extern "system" fn CertCloseStore(_store: *mut c_void, _flags: u32) -> i32 {
    1
}

pub extern "system" fn CertFindChainInStore(
    _store: *mut c_void,
    _encoding: u32,
    _flags: u32,
    _kind: u32,
    _parameter: *const c_void,
    _previous: *const c_void,
) -> *const c_void {
    set_error(ERROR_FILE_NOT_FOUND);
    std::ptr::null()
}

pub extern "system" fn CertFreeCertificateChain(_chain: *const c_void) {}

// user32: the console has one window of the title's own; these are for
// libraries that make a message window and pump it.

static WINDOWS: AtomicU64 = AtomicU64::new(1);

pub extern "system" fn RegisterClassExA(_class: *const c_void) -> u16 {
    0xC001
}

pub extern "system" fn CreateWindowExA(
    _ex_style: u32,
    _class: *const u8,
    _name: *const u8,
    _style: u32,
    _x: i32,
    _y: i32,
    _width: i32,
    _height: i32,
    _parent: *mut c_void,
    _menu: *mut c_void,
    _instance: *mut c_void,
    _param: *mut c_void,
) -> *mut c_void {
    ((WINDOWS.fetch_add(1, Ordering::Relaxed) as usize) << 4) as *mut c_void
}

pub extern "system" fn DefWindowProcA(
    _window: *mut c_void,
    _message: u32,
    _w: usize,
    _l: isize,
) -> isize {
    0
}

pub extern "system" fn ShowWindow(_window: *mut c_void, _command: i32) -> i32 {
    0
}

pub extern "system" fn PeekMessageA(
    _message: *mut c_void,
    _window: *mut c_void,
    _min: u32,
    _max: u32,
    _remove: u32,
) -> i32 {
    0
}

pub extern "system" fn TranslateMessage(_message: *const c_void) -> i32 {
    0
}

pub extern "system" fn DispatchMessageA(_message: *const c_void) -> isize {
    0
}

/// The function table of the DLLs this module answers for.
pub(super) fn lookup(dll: &str, name: &str) -> Option<usize> {
    macro_rules! table {
        ($($f:ident),* $(,)?) => {
            match name {
                $(stringify!($f) => Some($f as *const () as usize),)*
                _ => None,
            }
        };
    }
    let kernel = dll == "kernel32.dll"
        || dll == "kernelbase.dll"
        || dll.starts_with("api-ms-win-core-")
        || dll.starts_with("api-ms-win-eventing-");
    if kernel {
        return table!(
            MultiByteToWideChar,
            WideCharToMultiByte,
            lstrcmpW,
            CompareStringEx,
            GetStringTypeW,
            GetCPInfo,
            LCMapStringEx,
            GetUserDefaultLocaleName,
            GetUserDefaultGeoName,
            LocaleNameToLCID,
            GetLocaleInfoEx,
            FormatMessageA,
            FormatMessageW,
            LocalFree,
            GlobalFree,
            EncodePointer,
            DecodePointer,
            GetSystemTimeAsFileTime,
            GetSystemTimePreciseAsFileTime,
            GetSystemTime,
            GetLocalTime,
            FileTimeToSystemTime,
            SystemTimeToFileTime,
            FileTimeToLocalFileTime,
            LocalFileTimeToFileTime,
            GetDateFormatEx,
            GetTimeFormatEx,
            GetNativeSystemInfo,
            GetSystemInfo,
            GlobalMemoryStatusEx,
            GetLogicalProcessorInformation,
            IsProcessorFeaturePresent,
            IsDebuggerPresent,
            UnhandledExceptionFilter,
            RtlCaptureStackBackTrace,
            RtlUnwind,
            WerRegisterFile,
            GetCurrentProcess,
            GetCurrentThread,
            GetProcessId,
            OpenThread,
            GetThreadPriority,
            SetThreadPriority,
            SetProcessPriorityBoost,
            SetThreadIdealProcessorEx,
            GetThreadGroupAffinity,
            SetThreadGroupAffinity,
            SetThreadAffinityMask,
            GetCurrentProcessorNumber,
            GetCurrentProcessorNumberEx,
            GetCurrentThreadStackLimits,
            GetStartupInfoW,
            GetCommandLineW,
            GetCommandLineA,
            GetEnvironmentVariableA,
            GetEnvironmentVariableW,
            SetEnvironmentVariableA,
            SetEnvironmentVariableW,
            GetModuleHandleExW,
            VirtualQuery,
            VirtualQueryEx,
            CreateMutexW,
            CreateMutexA,
            CreateMutexExW,
            ReleaseMutex,
            CreateEventA,
            CreateEventExW,
            CreateSemaphoreExW,
            CreateWaitableTimerW,
            CreateWaitableTimerExW,
            SetWaitableTimer,
            SetWaitableTimerEx,
            CancelWaitableTimer,
            InitializeSListHead,
            InterlockedPushEntrySList,
            InterlockedPopEntrySList,
            InterlockedFlushSList,
            QueryDepthSList,
            InitOnceExecuteOnce,
            FlsAlloc,
            FlsFree,
            FlsGetValue,
            FlsSetValue,
            CreateThreadpoolWork,
            SubmitThreadpoolWork,
            WaitForThreadpoolWorkCallbacks,
            CloseThreadpoolWork,
            CreateThreadpoolTimer,
            SetThreadpoolTimer,
            WaitForThreadpoolTimerCallbacks,
            CloseThreadpoolTimer,
            CallbackMayRunLong,
            DisassociateCurrentThreadFromCallback,
            FreeLibraryWhenCallbackReturns,
            GetFileInformationByHandle,
            GetFileTime,
            SetFileTime,
            SetFileAttributesW,
            GetDiskFreeSpaceExW,
            GetTempPathW,
            MoveFileExW,
            CreateFile2,
            CopyFile2,
            CreateHardLinkW,
            CreateSymbolicLinkW,
            SetNamedPipeHandleState,
            WaitNamedPipeW,
            RegisterAppStateChangeNotification,
            UnregisterAppStateChangeNotification,
            RegisterAppConstrainedChangeNotification,
            UnregisterAppConstrainedChangeNotification,
            CoInitializeEx,
            CoUninitialize,
            CoCreateInstance,
            CoTaskMemFree,
            CoCreateGuid,
            StringFromGUID2,
            PropVariantClear,
            EventRegister,
            EventUnregister,
            EventSetInformation,
            EventWriteTransfer,
        );
    }
    if dll == "advapi32.dll" || dll == "api-ms-win-eventing-provider-l1-1-0.dll" {
        return table!(
            RegOpenKeyExW,
            RegOpenKeyW,
            RegQueryValueExW,
            RegCloseKey,
            EventRegister,
            EventUnregister,
            EventSetInformation,
            EventWriteTransfer,
        );
    }
    if dll == "bcrypt.dll" {
        return table!(
            BCryptOpenAlgorithmProvider,
            BCryptCloseAlgorithmProvider,
            BCryptGenRandom
        );
    }
    if dll == "crypt32.dll" {
        return table!(
            CertOpenSystemStoreW,
            CertCloseStore,
            CertFindChainInStore,
            CertFreeCertificateChain
        );
    }
    if dll.starts_with("ext-ms-win-rtcore-ntuser-") || dll == "user32.dll" {
        return table!(
            RegisterClassExA,
            CreateWindowExA,
            DefWindowProcA,
            ShowWindow,
            PeekMessageA,
            TranslateMessage,
            DispatchMessageA,
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `amd_fidelityfx_upscaler_xbox.dll` imports by these names resolves (#123's run).
    #[test]
    fn the_upscaler_dll_finds_its_debug_localization_and_math_imports() {
        for (dll, name) in [
            ("api-ms-win-core-debug-l1-1-0.dll", "DebugBreak"),
            ("api-ms-win-core-localization-l1-2-0.dll", "FormatMessageW"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_ldsign"),
        ] {
            assert!(super::super::lookup(dll, name).is_some(), "{dll}!{name}");
        }
    }

    /// `FormatMessageW` as a library logs with it: system texts (from an `HRESULT` too), the
    /// inserts of a string with an argument array or a `va_list`, an allocated buffer, and the
    /// documented failures.
    #[test]
    fn format_message_w_formats_system_errors_and_inserts() {
        const SYSTEM: u32 = 0x1000 | 0x200; // FROM_SYSTEM | IGNORE_INSERTS
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let format = |flags, source: &[u16], id, args: *const c_void| {
            let mut out = [0u16; 128];
            let n = FormatMessageW(
                flags,
                source.as_ptr().cast(),
                id,
                0,
                out.as_mut_ptr(),
                128,
                args,
            );
            (n, String::from_utf16_lossy(&out[..n as usize]))
        };
        assert_eq!(
            format(SYSTEM, &[0], 5, std::ptr::null()),
            (19, "Access is denied.\r\n".into())
        );
        let missing = format(SYSTEM, &[0], 0x8007_0002, std::ptr::null()).1;
        assert_eq!(missing, "The system cannot find the file specified.\r\n");
        assert_eq!(
            format(SYSTEM, &[0], 0xDEAD, std::ptr::null()).1,
            "Error 0x0000DEAD\r\n"
        );
        assert_eq!(
            format(SYSTEM | 0xFF, &[0], 5, std::ptr::null()).1,
            "Access is denied."
        );

        // %1 is a wide string by default, %2!d! an int; %n, %t, %% and %0 are escapes.
        let name = wide("dll");
        let args = [name.as_ptr() as u64, u64::from(-3i32 as u32)];
        let source = wide("%1%t%2!d!%n100%%%0 never");
        let expanded = "dll\t-3\r\n100%";
        assert_eq!(
            format(0x400 | 0x2000, &source, 0, args.as_ptr().cast()).1,
            expanded
        );
        let list = args.as_ptr();
        assert_eq!(
            format(0x400, &source, 0, (&raw const list).cast()).1,
            expanded,
            "va_list"
        );
        let kept = format(0x400 | 0x200, &wide("%1!x! %n"), 0, std::ptr::null()).1;
        assert_eq!(kept, "%1!x! \r\n", "IGNORE_INSERTS keeps the inserts");

        let mut allocated: *mut u16 = std::ptr::null_mut();
        let n = FormatMessageW(
            SYSTEM | 0x100,
            std::ptr::null(),
            6,
            0,
            (&raw mut allocated).cast(),
            0,
            std::ptr::null(),
        );
        // SAFETY: `n` units and a NUL, leaked for good.
        let text = unsafe { std::slice::from_raw_parts(allocated, n as usize + 1) };
        assert_eq!(
            String::from_utf16_lossy(text),
            "The handle is invalid.\r\n\0"
        );

        let mut small = [0u16; 4];
        assert_eq!(
            FormatMessageW(
                SYSTEM,
                std::ptr::null(),
                5,
                0,
                small.as_mut_ptr(),
                4,
                std::ptr::null()
            ),
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(
            format(0x800, &[0], 5, std::ptr::null()).0,
            0,
            "FROM_HMODULE"
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
        assert_eq!(
            format(0x400 | 0x2000, &wide("%1!f!"), 0, args.as_ptr().cast()).0,
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn environment_variables_are_set_read_and_removed_ignoring_case() {
        // The AMD upscaler imports them through this API set.
        let api = "api-ms-win-core-processenvironment-l1-1-0.dll";
        assert!(lookup(api, "GetEnvironmentVariableA").is_some());
        assert!(lookup(api, "SetEnvironmentVariableA").is_some());
        let (name, lower) = (b"VICTORY_TEST_ENV_5E2B\0", b"victory_test_env_5e2b\0");
        let get = |size: u32| {
            let mut buf = [b'x'; 8];
            let n = GetEnvironmentVariableA(lower.as_ptr(), buf.as_mut_ptr(), size);
            (n, buf)
        };
        assert_eq!(SetEnvironmentVariableA(name.as_ptr(), c"abc".as_ptr().cast()), 1);
        // The C runtime's getenv reads the same environment.
        assert_eq!(std::env::var("VICTORY_TEST_ENV_5E2B").as_deref(), Ok("abc"));
        assert_eq!(get(8), (3, *b"abc\0xxxx"));
        // Too small for the value and its NUL: the room needed, nothing written.
        assert_eq!(get(3), (4, *b"xxxxxxxx"));
        assert_eq!(GetEnvironmentVariableA(name.as_ptr(), std::ptr::null_mut(), 0), 4);
        let wide: Vec<u16> = "victory_test_env_5e2b".encode_utf16().chain([0]).collect();
        let mut out = [0xFFFFu16; 8];
        assert_eq!(GetEnvironmentVariableW(wide.as_ptr(), out.as_mut_ptr(), 8), 3);
        assert_eq!(out[..4], [97, 98, 99, 0]);
        // Another case names the same variable.
        let value: Vec<u16> = "xyzw".encode_utf16().chain([0]).collect();
        assert_eq!(SetEnvironmentVariableW(wide.as_ptr(), value.as_ptr()), 1);
        assert_eq!(std::env::var("VICTORY_TEST_ENV_5E2B").as_deref(), Ok("xyzw"));
        assert!(std::env::var("victory_test_env_5e2b").is_err());
        assert_eq!(SetEnvironmentVariableA(name.as_ptr(), c"".as_ptr().cast()), 1);
        assert_eq!(get(8), (0, *b"\0xxxxxxx"));
        // A null value removes it.
        assert_eq!(SetEnvironmentVariableA(name.as_ptr(), std::ptr::null()), 1);
        assert_eq!(get(8), (0, *b"xxxxxxxx"));
        assert_eq!(super::super::GetLastError(), ERROR_ENVVAR_NOT_FOUND);
        assert_eq!(SetEnvironmentVariableA(c"".as_ptr().cast(), c"v".as_ptr().cast()), 0);
        assert_eq!(SetEnvironmentVariableA(c"A=B".as_ptr().cast(), c"v".as_ptr().cast()), 0);
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn file_times_and_system_times_round_trip() {
        // 2024-02-29 13:45:07.250, a Thursday.
        let st: SystemTimeFields = [2024, 2, 4, 29, 13, 45, 7, 250];
        let ticks = from_system_time(&st).unwrap();
        assert_eq!(to_system_time(ticks), st);
        // The Unix epoch is 116444736000000000 ticks after 1601.
        assert_eq!(
            from_system_time(&[1970, 1, 4, 1, 0, 0, 0, 0]),
            Some(EPOCH_DIFFERENCE)
        );
        assert_eq!(from_system_time(&[2024, 13, 0, 1, 0, 0, 0, 0]), None);
    }

    #[test]
    fn strings_convert_and_report_the_size_needed() {
        let text = b"h\xC3\xA9llo\0";
        let n = MultiByteToWideChar(65001, 0, text.as_ptr(), -1, std::ptr::null_mut(), 0);
        assert_eq!(n, 6);
        let mut wide = [0u16; 6];
        assert_eq!(
            MultiByteToWideChar(65001, 0, text.as_ptr(), -1, wide.as_mut_ptr(), 6),
            6
        );
        assert_eq!(wide[1], 0xE9);
        let mut small = [0u16; 2];
        assert_eq!(
            MultiByteToWideChar(65001, 0, text.as_ptr(), -1, small.as_mut_ptr(), 2),
            0
        );
        let mut back = [0u8; 8];
        assert_eq!(
            WideCharToMultiByte(
                65001,
                0,
                wide.as_ptr(),
                6,
                back.as_mut_ptr(),
                8,
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            7
        );
        assert_eq!(&back[..7], b"h\xC3\xA9llo\0");
    }

    #[test]
    fn a_mutex_is_recursive_and_only_its_owner_releases_it() {
        let m = Arc::new(MutexObject::new());
        assert!(m.acquire(None));
        assert!(m.acquire(None));
        let other = m.clone();
        let blocked = std::thread::spawn(move || other.acquire(Some(Duration::from_millis(20))));
        assert!(!blocked.join().unwrap());
        assert_eq!(m.release(), Some(false));
        assert_eq!(m.release(), Some(true));
        assert_eq!(m.release(), None);
        let other = m.clone();
        assert!(
            std::thread::spawn(move || other.acquire(Some(Duration::ZERO)))
                .join()
                .unwrap()
        );
    }

    #[test]
    fn interlocked_lists_are_last_in_first_out() {
        let mut head = [0usize; 2];
        let mut a = [0usize; 2];
        let mut b = [0usize; 2];
        InterlockedPushEntrySList(head.as_mut_ptr(), a.as_mut_ptr());
        InterlockedPushEntrySList(head.as_mut_ptr(), b.as_mut_ptr());
        assert_eq!(QueryDepthSList(head.as_ptr()), 2);
        assert_eq!(InterlockedPopEntrySList(head.as_mut_ptr()), b.as_mut_ptr());
        assert_eq!(InterlockedFlushSList(head.as_mut_ptr()), a.as_mut_ptr());
        assert!(InterlockedPopEntrySList(head.as_mut_ptr()).is_null());
    }

    /// `AllocationBase` is the base `VirtualAlloc` returned, not where a run of one protection
    /// starts.
    #[test]
    fn virtual_query_names_the_allocation_base() {
        let g = super::super::GRANULARITY;
        let p = super::super::VirtualAlloc(std::ptr::null_mut(), 2 * g, 0x3000, 0x04);
        assert!(!p.is_null());
        let mut old = 0;
        let second = p.cast::<u8>().wrapping_add(g).cast();
        assert_eq!(super::super::VirtualProtect(second, g, 0x02, &mut old), 1);
        let mut info = [0u8; 48];
        assert_eq!(VirtualQuery(second, info.as_mut_ptr(), 48), 48);
        let field = |at: usize| usize::from_le_bytes(info[at..at + 8].try_into().unwrap());
        assert_eq!((field(0), field(8)), (second as usize, p as usize));
        assert_eq!(super::super::VirtualFree(p, 0, 0x8000), 1);
    }

    #[test]
    fn fiber_local_storage_is_per_thread() {
        let slot = FlsAlloc(0);
        assert_ne!(slot, FLS_OUT_OF_INDEXES);
        assert_eq!(FlsSetValue(slot, 7), 1);
        let other = std::thread::spawn(move || FlsGetValue(slot))
            .join()
            .unwrap();
        assert_eq!((FlsGetValue(slot), other), (7, 0));
        assert_eq!(FlsFree(slot), 1);
        assert_eq!(FlsSetValue(slot, 1), 0);
    }

    /// An FLS slot freed and handed out again reads 0 in every thread, not what it held before.
    #[test]
    fn a_reused_fls_slot_reads_zero_in_every_thread() {
        let slot = FlsAlloc(0);
        assert_ne!(slot, FLS_OUT_OF_INDEXES);
        let (set, go) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<u32>());
        let (set_tx, go_rx) = (set.0, go.1);
        let other = std::thread::spawn(move || {
            assert_eq!(FlsSetValue(slot, 5), 1);
            set_tx.send(()).unwrap();
            FlsGetValue(go_rx.recv().unwrap())
        });
        set.1.recv().unwrap();
        assert_eq!(FlsFree(slot), 1);
        let again = FlsAlloc(0);
        assert_ne!(again, FLS_OUT_OF_INDEXES);
        go.0.send(again).unwrap();
        assert_eq!(other.join().unwrap(), 0);
        assert_eq!(FlsFree(again), 1);
    }

    const ONE_HOUR_DUE: i64 = -3600 * TICKS_PER_SECOND as i64;

    #[test]
    fn disarming_a_threadpool_timer_does_not_wait_for_its_deadline() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        extern "C" fn count(_instance: usize, _context: usize, _timer: usize) {
            CALLS.fetch_add(1, Ordering::Relaxed);
        }

        let (done, result) = std::sync::mpsc::channel();
        let callback = crate::title::host_callbacks(&[(count as *const () as usize, false)]).unwrap()[0];
        std::thread::spawn(move || {
            let timer = CreateThreadpoolTimer(callback, 0, std::ptr::null());
            SetThreadpoolTimer(timer, &ONE_HOUR_DUE, 0, 0);
            SetThreadpoolTimer(timer, std::ptr::null(), 0, 0);
            WaitForThreadpoolTimerCallbacks(timer, 0);
            CloseThreadpoolTimer(timer);
            let _ = done.send(());
        });
        result.recv_timeout(Duration::from_millis(750)).unwrap();
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn canceling_a_queued_timer_callback_preserves_the_armed_deadline() {
        let (done, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            extern "C" fn unused(_instance: usize, _context: usize, _timer: usize) {}
            let callback =
                crate::title::host_callbacks(&[(unused as *const () as usize, false)]).unwrap()[0];
            let timer = CreateThreadpoolTimer(callback, 0, std::ptr::null());
            SetThreadpoolTimer(timer, &ONE_HOUR_DUE, 0, 0);
            WaitForThreadpoolTimerCallbacks(timer, 0);

            // Hold a submission between queueing and dispatch without racing a worker thread.
            // SAFETY: the allocated timer lives through close.
            let o = unsafe { &*timer };
            let (generation, ticket) = {
                let mut state = lock(&o.state);
                (state.timer_generation, state.queue_callback())
            };
            WaitForThreadpoolTimerCallbacks(timer, 1);
            {
                let mut state = lock(&o.state);
                assert_eq!(state.timer_generation, generation);
                assert!(!state.take_queued(ticket));
            }
            CloseThreadpoolTimer(timer);
            let _ = done.send(());
        });
        result.recv_timeout(Duration::from_millis(750)).unwrap();
    }

    #[test]
    fn a_threadpool_timer_waits_for_a_running_callback_after_rearm() {
        use std::sync::mpsc::{self, RecvTimeoutError};

        struct Gate {
            entered: mpsc::Sender<()>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        extern "C" fn block(_instance: usize, context: usize, _timer: usize) {
            // SAFETY: the test keeps this gate alive through close.
            let gate = unsafe { &*(context as *const Gate) };
            let _ = gate.entered.send(());
            let _ = lock(&gate.release).recv();
        }

        let callback = crate::title::host_callbacks(&[(block as *const () as usize, false)]).unwrap()[0];
        for cancel in [0, 1] {
            let (entered, started) = mpsc::channel();
            let (release, resume) = mpsc::channel();
            let gate = Box::leak(Box::new(Gate {
                entered,
                release: Mutex::new(resume),
            }));
            let timer =
                CreateThreadpoolTimer(callback, gate as *const Gate as usize, std::ptr::null());
            SetThreadpoolTimer(timer, &ONE_HOUR_DUE, 0, 0);
            SetThreadpoolTimer(timer, &0, 0, 0);
            started.recv_timeout(Duration::from_secs(1)).unwrap();
            SetThreadpoolTimer(timer, std::ptr::null(), 0, 0);

            let (waiting, ready) = mpsc::sync_channel(0);
            let (done, result) = mpsc::channel();
            let handle = timer as usize;
            let waiter = std::thread::spawn(move || {
                waiting.send(()).unwrap();
                WaitForThreadpoolTimerCallbacks(handle as *mut PoolObject, cancel);
                let _ = done.send(());
            });
            ready.recv().unwrap();
            let before_release = result.recv_timeout(Duration::from_millis(50));
            release.send(()).unwrap();
            assert_eq!(before_release, Err(RecvTimeoutError::Timeout));
            result.recv_timeout(Duration::from_secs(1)).unwrap();
            waiter.join().unwrap();
            CloseThreadpoolTimer(timer);
        }
    }

    #[test]
    fn a_waitable_timer_signals_when_due() {
        let timer = CreateWaitableTimerW(std::ptr::null(), 1, std::ptr::null());
        let due = -(TICKS_PER_SECOND as i64) / 100; // 10 ms
        assert_eq!(
            SetWaitableTimer(timer, &due, 0, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        assert_eq!(super::super::WaitForSingleObject(timer, 5000), 0);
        let start = std::time::Instant::now();
        assert_eq!(CancelWaitableTimer(timer), 1);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(super::super::CloseHandle(timer), 1);
    }

    #[test]
    fn rearming_and_canceling_waitable_timers_retire_old_deadlines_cleanly() {
        assert_eq!(
            SetWaitableTimer(std::ptr::null_mut(), &0, 0, std::ptr::null(), std::ptr::null(), 0),
            0
        );
        let timer = CreateWaitableTimerW(std::ptr::null(), 0, std::ptr::null());
        assert_eq!(
            SetWaitableTimer(timer, std::ptr::null(), 0, std::ptr::null(), std::ptr::null(), 0),
            0
        );
        assert_eq!(
            SetWaitableTimer(timer, &0, -1, std::ptr::null(), std::ptr::null(), 0),
            0
        );

        // Re-arming from a short deadline to a far deadline must prevent the superseded short
        // deadline from signalling the reset event.
        let short_due = -((TICKS_PER_SECOND as i64) * 15 / 1000); // 15 ms
        assert_eq!(
            SetWaitableTimer(timer, &short_due, 0, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        assert_eq!(
            SetWaitableTimer(timer, &ONE_HOUR_DUE, 0, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        assert_eq!(
            super::super::WaitForSingleObject(timer, 35),
            super::super::WAIT_TIMEOUT
        );

        // Re-arming from a far deadline down to a short periodic deadline wakes the existing
        // worker immediately, fires at `due = 0` and on period, and stops on cancel + close.
        assert_eq!(
            SetWaitableTimer(timer, &0, 10, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        assert_eq!(super::super::WaitForSingleObject(timer, 0), 0);
        assert_eq!(super::super::WaitForSingleObject(timer, 5000), 0);
        assert_eq!(CancelWaitableTimer(timer), 1);
        let _ = super::super::WaitForSingleObject(timer, 0);
        assert_eq!(
            super::super::WaitForSingleObject(timer, 30),
            super::super::WAIT_TIMEOUT
        );

        // Closing an armed timer wakes and retires its worker thread promptly.
        assert_eq!(
            SetWaitableTimer(timer, &ONE_HOUR_DUE, 0, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        let inner = timer_of(timer).unwrap().inner.clone();
        assert_eq!(super::super::CloseHandle(timer), 1);
        let deadline = Instant::now() + Duration::from_secs(1);
        while lock(&inner.state).worker_running && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!lock(&inner.state).worker_running);
    }

    #[test]
    fn wait_for_threadpool_work_callbacks_cancels_queued_submissions_when_requested() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        extern "C" fn bump(_instance: usize, _context: usize, _work: usize) {
            CALLS.fetch_add(1, Ordering::Relaxed);
        }

        let (done, result) = std::sync::mpsc::channel();
        let callback = crate::title::host_callbacks(&[(bump as *const () as usize, false)]).unwrap()[0];
        std::thread::spawn(move || {
            let work = CreateThreadpoolWork(callback, 0, std::ptr::null());
            SubmitThreadpoolWork(work);
            WaitForThreadpoolWorkCallbacks(work, 0);
            assert_eq!(CALLS.load(Ordering::Relaxed), 1);

            // Hold a queued work ticket and cancel pending callbacks via `cancel = 1`.
            // SAFETY: `work` lives until `CloseThreadpoolWork` below.
            let o = unsafe { &*work };
            let ticket = lock(&o.state).queue_callback();
            WaitForThreadpoolWorkCallbacks(work, 1);
            assert!(!lock(&o.state).take_queued(ticket));
            assert_eq!(CALLS.load(Ordering::Relaxed), 1);

            CloseThreadpoolWork(work);
            let _ = done.send(());
        });
        result.recv_timeout(Duration::from_millis(750)).unwrap();
    }

    #[test]
    fn system_time_rejects_pre_1601_and_invalid_calendar_dates() {
        let mut ft = 0u64;
        for bad in [
            [1600, 12, 0, 31, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 0, 0, 0],
            [2023, 2, 0, 29, 0, 0, 0, 0],
            [1900, 2, 0, 29, 0, 0, 0, 0],
            [2024, 4, 0, 31, 0, 0, 0, 0],
            [30828, 1, 0, 1, 0, 0, 0, 0],
        ] {
            assert_eq!(SystemTimeToFileTime(&bad, &mut ft), 0, "accepted {bad:?}");
            assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
        }
        // Leap-year 2000-02-29 and epoch 1601-01-01 are valid.
        assert_eq!(SystemTimeToFileTime(&[1601, 1, 0, 1, 0, 0, 0, 0], &mut ft), 1);
        assert_eq!(ft, 0);
        assert_eq!(SystemTimeToFileTime(&[2000, 2, 0, 29, 0, 0, 0, 0], &mut ft), 1);
        assert_eq!(SystemTimeToFileTime(std::ptr::null(), &mut ft), 0);
        assert_eq!(FileTimeToSystemTime(&ft, std::ptr::null_mut()), 0);
    }

    #[test]
    fn string_guid_and_processor_helpers_guard_edge_cases() {
        // LCMapStringEx with len < 0 includes the terminating NUL.
        let src: Vec<u16> = "AbC\0".encode_utf16().collect();
        let mut out = [0xFFFFu16; 8];
        let n = LCMapStringEx(
            std::ptr::null(),
            LCMAP_LOWERCASE,
            src.as_ptr(),
            -1,
            out.as_mut_ptr(),
            8,
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        assert_eq!(n, 4);
        assert_eq!(&out[..4], &[b'a' as u16, b'b' as u16, b'c' as u16, 0]);
        assert_eq!(
            LCMapStringEx(
                std::ptr::null(),
                LCMAP_LOWERCASE,
                src.as_ptr(),
                -1,
                out.as_mut_ptr(),
                -1,
                std::ptr::null(),
                std::ptr::null(),
                0,
            ),
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);

        // WideCharToMultiByte reports used_default and honors a custom default byte.
        let wide: Vec<u16> = "A\u{20AC}B".encode_utf16().collect();
        let mut mb = [0u8; 8];
        let mut used = 0i32;
        let def = b'#';
        assert_eq!(
            WideCharToMultiByte(1252, 0, wide.as_ptr(), 3, mb.as_mut_ptr(), 8, &def, &mut used),
            3
        );
        assert_eq!((&mb[..3], used), (&b"A#B"[..], 1));

        // Negative buffer size in copy_out / StringFromGUID2 and null buffer in GetLogicalProcessorInformation.
        assert_eq!(
            MultiByteToWideChar(65001, 0, c"hi".as_ptr().cast(), -1, out.as_mut_ptr(), -1),
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
        let guid = [0u8; 16];
        assert_eq!(StringFromGUID2(guid.as_ptr(), out.as_mut_ptr(), -1), 0);
        assert_eq!(StringFromGUID2(std::ptr::null(), out.as_mut_ptr(), 64), 0);

        let mut len = 1024u32;
        assert_eq!(GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len), 0);
        assert_eq!(super::super::GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert!(len >= 64);
        assert_eq!(GetLogicalProcessorInformation(std::ptr::null_mut(), std::ptr::null_mut()), 0);
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn resolve_affinity_get_honours_topology_mode() {
        let legacy = 0x3fff;
        assert_eq!(resolve_affinity_get(Some(1 << 3), legacy, TopologyMode::Off), legacy);
        assert_eq!(resolve_affinity_get(Some(1 << 3), legacy, TopologyMode::On), 1 << 3);
        assert_eq!(resolve_affinity_get(Some(1 << 3), legacy, TopologyMode::Check), legacy);
        assert_eq!(resolve_affinity_get(None, legacy, TopologyMode::On), legacy);
    }

    #[test]
    fn vcpu_from_mask_uses_lowest_set_bit() {
        assert_eq!(vcpu_from_mask(0), 0);
        assert_eq!(vcpu_from_mask(0x1), 0);
        assert_eq!(vcpu_from_mask(0x2), 1);
        assert_eq!(vcpu_from_mask(0x8), 3);
        assert_eq!(vcpu_from_mask(0x7), 0);
        assert_eq!(vcpu_from_mask(0x3), 0);
    }

    fn reset_vcpu_table_for_test() {
        let mut table = lock(&VCPU_TABLE);
        table.by_tid.clear();
        table.owner.clear();
        table.overflow_hits = 0;
        CURRENT_VCPU.with(|c| c.set(None));
        CURRENT_AFFINITY.with(|c| c.set(0));
    }

    #[test]
    fn topology_on_returns_stored_group_affinity_for_current_thread() {
        // One test owns TEST_TOPOLOGY_MODE (cargo runs lib tests in parallel).
        let cur = (-2isize) as *mut c_void;
        let mut ga = [0u8; 16];
        ga[..8].copy_from_slice(&(1u64 << 5).to_le_bytes());
        let mut out = [0u8; 16];

        reset_vcpu_table_for_test();
        TEST_TOPOLOGY_MODE.store(1, Ordering::SeqCst);
        assert_eq!(SetThreadGroupAffinity(cur, ga.as_ptr(), std::ptr::null_mut()), 1);
        assert_eq!(GetThreadGroupAffinity(cur, out.as_mut_ptr()), 1);
        assert_eq!(
            u64::from_le_bytes(out[..8].try_into().unwrap()),
            1 << 5,
            "topology on must echo the mask Set stored"
        );
        assert_eq!(GetCurrentProcessorNumber(), 5);
        assert!(lookup("kernel32.dll", "GetCurrentProcessorNumber").is_some());
        assert!(lookup("kernel32.dll", "GetCurrentProcessorNumberEx").is_some());

        TEST_TOPOLOGY_MODE.store(0, Ordering::SeqCst);
        assert_eq!(GetThreadGroupAffinity(cur, out.as_mut_ptr()), 1);
        assert_eq!(
            u64::from_le_bytes(out[..8].try_into().unwrap()),
            full_affinity_mask(),
            "topology off keeps the legacy full mask"
        );
        assert_eq!(GetCurrentProcessorNumber(), 0, "topology off keeps APIC/processor 0");

        TEST_TOPOLOGY_MODE.store(2, Ordering::SeqCst);
        CURRENT_AFFINITY.with(|c| c.set(1 << 4));
        assert_eq!(GetThreadGroupAffinity(cur, out.as_mut_ptr()), 1);
        assert_eq!(
            u64::from_le_bytes(out[..8].try_into().unwrap()),
            full_affinity_mask(),
            "check mode fails closed to the legacy full mask"
        );

        // =unique: single-bit pin keeps named id; narrow mask takes a free exclusive bit.
        reset_vcpu_table_for_test();
        TEST_TOPOLOGY_MODE.store(3, Ordering::SeqCst);
        ga[..8].copy_from_slice(&0x1u64.to_le_bytes());
        assert_eq!(SetThreadGroupAffinity(cur, ga.as_ptr(), std::ptr::null_mut()), 1);
        assert_eq!(GetThreadGroupAffinity(cur, out.as_mut_ptr()), 1);
        assert_eq!(u64::from_le_bytes(out[..8].try_into().unwrap()), 0x1);
        assert_eq!(GetCurrentProcessorNumber(), 0);

        release_vcpu();
        assert_eq!(allocate_unique_vcpu_for(0xffff_ff01, 0x1), 0);
        ga[..8].copy_from_slice(&0x3u64.to_le_bytes());
        assert_eq!(SetThreadGroupAffinity(cur, ga.as_ptr(), std::ptr::null_mut()), 1);
        let id_b = GetCurrentProcessorNumber();
        assert_eq!(id_b, 1, "narrow mask takes free exclusive bit");
        assert_eq!(GetCurrentProcessorNumber(), id_b, "id is stable");

        release_vcpu();
        reset_vcpu_table_for_test();
        TEST_TOPOLOGY_MODE.store(1, Ordering::SeqCst);
        ga[..8].copy_from_slice(&0x7u64.to_le_bytes());
        assert_eq!(SetThreadGroupAffinity(cur, ga.as_ptr(), std::ptr::null_mut()), 1);
        assert_eq!(GetCurrentProcessorNumber(), 0, "=1 keeps ctz");

        assert_eq!(
            resolve_affinity_get(Some(0x7), 0x3fff, TopologyMode::Unique),
            0x7
        );

        // unique-check: floaters first must not steal worker pins; then 14 pinned get 0..13.
        reset_vcpu_table_for_test();
        TEST_TOPOLOGY_MODE.store(4, Ordering::SeqCst);
        assert_eq!(guest_logical_cpus(), 16);
        let full = full_affinity_mask();
        let mut float_ids = Vec::new();
        for i in 0u32..40 {
            float_ids.push(allocate_unique_vcpu_for(2000 + i, full));
        }
        assert!(
            float_ids
                .iter()
                .all(|&id| id_is_float_share(id) || id >= OVERFLOW_ID_BASE),
            "floaters stay on spare 14..15 or overflow, got {float_ids:?}"
        );
        assert!(
            float_ids.iter().all(|&id| id >= 14),
            "floating off worker pins 0..13"
        );
        let mut pinned_ids = Vec::new();
        for i in 0u32..14 {
            let id = allocate_unique_vcpu_for(1000 + i, 1u64 << i);
            assert_eq!(id, i, "pinned worker gets named single-bit id after floaters");
            pinned_ids.push(id);
        }
        pinned_ids.sort_unstable();
        pinned_ids.dedup();
        assert_eq!(pinned_ids.len(), 14, "zero collisions among pinned");
        {
            let table = lock(&VCPU_TABLE);
            for i in 0u32..14 {
                assert_eq!(table.owner.get(&i), Some(&(1000 + i)));
            }
            let (_, _, _, _, pinned_live, pinned_distinct, pinned_sharing) = vcpu_stats(&table);
            assert_eq!(pinned_live, 14);
            assert_eq!(pinned_distinct, 14);
            assert_eq!(pinned_sharing, 0, "job workers must not share ids");
        }

        // Full pinned mask must not steal: 0/1/2 owned → mask 0x7 gets overflow.
        reset_vcpu_table_for_test();
        TEST_TOPOLOGY_MODE.store(3, Ordering::SeqCst);
        assert_eq!(allocate_unique_vcpu_for(10, 0x1), 0);
        assert_eq!(allocate_unique_vcpu_for(11, 0x2), 1);
        assert_eq!(allocate_unique_vcpu_for(12, 0x4), 2);
        let overflow = allocate_unique_vcpu_for(13, 0x7);
        assert!(
            (OVERFLOW_ID_BASE..OVERFLOW_ID_END).contains(&overflow),
            "overflow not in 16..255, got {overflow}"
        );
        assert_eq!(
            lock(&VCPU_TABLE).owner.get(&overflow),
            Some(&13),
            "overflow id is owned"
        );
        assert_eq!(lock(&VCPU_TABLE).owner.get(&0), Some(&10), "did not steal bit 0");
        assert_eq!(lock(&VCPU_TABLE).overflow_hits, 1);
        assert_eq!(
            allocate_unique_vcpu_for(13, 0x7),
            overflow,
            "owned overflow is stable across re-publish"
        );
        assert_eq!(
            lock(&VCPU_TABLE).overflow_hits,
            1,
            "stable reuse must not re-hit overflow"
        );
        assert!(
            (overflow & 0xff) >= CONSOLE_LOGICAL_CPUS,
            "8-bit APIC must never alias job workers 0..15, got {}",
            overflow & 0xff
        );

        // Release returns id to the free list.
        release_vcpu_locked(&mut lock(&VCPU_TABLE), 10);
        assert!(lock(&VCPU_TABLE).owner.get(&0).is_none());
        assert_eq!(allocate_unique_vcpu_for(99, 0x1), 0, "freed id reusable");

        // All console pins taken; further pins overflow; floaters stay on 14..15 share.
        reset_vcpu_table_for_test();
        TEST_TOPOLOGY_MODE.store(3, Ordering::SeqCst);
        let full = full_affinity_mask();
        for i in 0u32..CONSOLE_LOGICAL_CPUS {
            assert_eq!(allocate_unique_vcpu_for(3000 + i, 1u64 << i), i);
        }
        // Float share slots 14/15 are pinned above — new floaters go to overflow.
        let mut overflow_ids = Vec::new();
        for i in 0u32..12 {
            let id = allocate_unique_vcpu_for(4000 + i, full);
            assert!(
                (OVERFLOW_ID_BASE..OVERFLOW_ID_END).contains(&id),
                "floater {i} expected overflow when 14/15 pinned, got {id}"
            );
            overflow_ids.push(id);
        }
        assert_eq!(lock(&VCPU_TABLE).overflow_hits, 12);
        for i in 0u32..12 {
            assert_eq!(
                allocate_unique_vcpu_for(4000 + i, full),
                overflow_ids[i as usize],
                "re-publish must not churn overflow id"
            );
        }
        assert_eq!(lock(&VCPU_TABLE).overflow_hits, 12);

        TEST_TOPOLOGY_MODE.store(u32::MAX, Ordering::SeqCst);
        reset_vcpu_table_for_test();
    }
}

#[cfg(test)]
mod console_mode_tests {
    use super::*;

    #[test]
    fn device_type_key_answers_console_mode() {
        let w = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
        let mut key = std::ptr::null_mut();
        assert_eq!(RegOpenKeyW(HKEY_LOCAL_MACHINE, w("software\\other").as_ptr(), &mut key), 2);
        assert_eq!(RegOpenKeyW(HKEY_LOCAL_MACHINE, w(OEM_KEY).as_ptr(), &mut key), 0);
        let (mut kind, mut value, mut size) = (0u32, 0u32, 4u32);
        let got = RegQueryValueExW(
            key as isize,
            w("ConsoleMode").as_ptr(),
            std::ptr::null(),
            &mut kind,
            (&raw mut value).cast(),
            &mut size,
        );
        assert_eq!((got, kind, size), (0, 4, 4));
        assert_eq!(value, crate::modules::xsystem::console_mode(victory_gpu::console::current()));
    }
}
