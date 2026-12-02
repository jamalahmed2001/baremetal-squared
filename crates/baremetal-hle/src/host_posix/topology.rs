//! Guest CPU topology / unique virtual processor ids (`BAREMETAL_CPU_TOPOLOGY`).
//! Off by default: affinity GET returns the full host mask and processor number is 0.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Once, OnceLock};
use std::time::Duration;

use baremetal_platform::thread;

use super::{Object, ThreadObject, HANDLES, lock};
use super::thread_by_id;

thread_local! {
    static CURRENT_AFFINITY: Cell<u64> = const { Cell::new(0) };
    static CURRENT_VCPU: Cell<Option<u32>> = const { Cell::new(None) };
}

pub(crate) fn is_current_thread(thread: *mut c_void) -> bool {
    thread == (-2isize) as *mut c_void || {
        if let Some(t) = thread_object(thread) {
            t.tid.load(Ordering::Relaxed) == thread::current_id()
        } else {
            false
        }
    }
}

fn thread_object(thread: *mut c_void) -> Option<Arc<ThreadObject>> {
    match lock(&HANDLES).get(&(thread as usize)) {
        Some(Object::Thread(t)) => Some(t.clone()),
        _ => None,
    }
}

fn affinity_thread_object(thread: *mut c_void) -> Option<Arc<ThreadObject>> {
    if is_current_thread(thread) {
        thread_by_id(thread::current_id())
    } else {
        thread_object(thread)
    }
}

fn cpus() -> u32 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as u32)
}

// BAREMETAL_CPU_TOPOLOGY: honour stored affinity; =1 uses ctz(mask) as APIC; =unique pins narrow masks exclusively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TopologyMode {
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

pub(crate) fn topology_mode() -> TopologyMode {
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
    *MODE.get_or_init(|| match std::env::var("BAREMETAL_CPU_TOPOLOGY").ok().as_deref() {
        None | Some("" | "0" | "off") => TopologyMode::Off,
        Some("check") => TopologyMode::Check,
        Some("1" | "on") => TopologyMode::On,
        Some("unique") => TopologyMode::Unique,
        Some("unique-check") => TopologyMode::UniqueCheck,
        Some(other) => {
            tracing::warn!(
                "BAREMETAL_CPU_TOPOLOGY={other:?} unknown; expected 1|on|unique|unique-check|check|0 (off)"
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
                    "BAREMETAL_CPU_TOPOLOGY=check: GetThreadGroupAffinity stored≠full; returning full"
                );
            }
            legacy
        }
    }
}

pub(crate) fn guest_logical_cpus() -> u32 {
    if topology_unique(topology_mode()) {
        CONSOLE_LOGICAL_CPUS
    } else {
        cpus().min(64)
    }
}

pub(crate) fn full_affinity_mask() -> u64 {
    let n = guest_logical_cpus().min(64);
    if n == 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

pub(crate) fn stored_affinity(thread: *mut c_void) -> Option<u64> {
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
        let on = match std::env::var("BAREMETAL_TRACE_JOBWAKE") {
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
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    baremetal_rt::clear_vcpu();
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
                "BAREMETAL_CPU_TOPOLOGY=unique: overflow id pool exhausted"
            );
            if topology_mode() == TopologyMode::UniqueCheck {
                panic!(
                    "BAREMETAL_CPU_TOPOLOGY=unique-check: overflow id pool exhausted, tid={tid}"
                );
            }
            // Fail closed: do not mint an id that wraps into job-worker APIC 0..15.
            panic!("BAREMETAL_CPU_TOPOLOGY=unique: overflow id pool exhausted, tid={tid}");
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
        "BAREMETAL_CPU_TOPOLOGY=unique: overflow id (free list empty for class)"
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
                    "BAREMETAL_CPU_TOPOLOGY: refused to steal live pinned id"
                );
                if topology_mode() == TopologyMode::UniqueCheck {
                    panic!(
                        "BAREMETAL_CPU_TOPOLOGY=unique-check: id {id} still owned by pinned {other}, tid={tid}"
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
    for obj in lock(&HANDLES).values() {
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
            "BAREMETAL_CPU_TOPOLOGY=check: ctz≠unique; keeping legacy APIC path"
        );
    }
    for (id, n) in buckets {
        if n > 1 {
            tracing::error!(
                apic = id,
                threads = n,
                "BAREMETAL_CPU_TOPOLOGY=check: ctz APIC collision"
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
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            baremetal_rt::set_vcpu(id);
        }
        TopologyMode::Unique | TopologyMode::UniqueCheck => {
            let id = allocate_unique_vcpu(mask);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            baremetal_rt::set_vcpu(id);
        }
    }
}

pub(crate) fn current_vcpu_id(mask: u64) -> u32 {
    match topology_mode() {
        TopologyMode::Off | TopologyMode::Check => 0,
        TopologyMode::On => vcpu_from_mask(mask),
        TopologyMode::Unique | TopologyMode::UniqueCheck => CURRENT_VCPU
            .with(|c| c.get())
            .unwrap_or_else(|| allocate_unique_vcpu(mask)),
    }
}

pub(crate) fn store_affinity(thread: *mut c_void, mask: u64) {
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

pub(crate) fn affinity_for_get(thread: *mut c_void) -> u64 {
    let mode = topology_mode();
    let mask = resolve_affinity_get(stored_affinity(thread), full_affinity_mask(), mode);
    if topology_publishes(mode) && is_current_thread(thread) {
        if let Some(stored) = stored_affinity(thread) {
            publish_vcpu(stored);
        }
    }
    mask
}

