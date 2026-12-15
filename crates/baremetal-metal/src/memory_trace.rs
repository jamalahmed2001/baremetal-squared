//! Metal shader activity sampled alongside the host's memory trace.

use baremetal_core::trace_counters::PerMinute;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy)]
pub(crate) enum Activity {
    Library,
    Compute,
    Render,
    Mesh,
}

static ACTIVITY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn record(activity: Activity) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var("BAREMETAL_TRACE_MEMORY").is_ok()) {
        ACTIVITY[activity as usize].fetch_add(1, Relaxed);
    }
}

/// Emits process-wide counts since the previous memory sample. Counts are object activity,
/// including archive hits, and cannot be used as byte sizes or as a live-object census.
pub fn report() {
    let [libraries, compute, render, mesh] = take_activity(&ACTIVITY);
    tracing::info!(
        libraries,
        compute,
        render,
        mesh,
        system_wired_mib = ?wired_mib(),
        "memory by kind: shader activity"
    );
    let (pages, bytes) = crate::dense::pages_live();
    let (sets, largest, sum) = residency_sets();
    let footprint = task_memory().map(|(task, footprint)| {
        tracing::info!("memory by kind: process: {task}");
        footprint
    });
    // #53: the pools that can grow for the run, with their change per minute.
    static GROWTH: PerMinute = PerMinute::new();
    let [dense, largest, sum, footprint] = [bytes as u64, largest, sum, footprint.unwrap_or(0)].map(|b| b >> 20);
    let rate = GROWTH.sample(&[dense, largest, sum, footprint]);
    let [dense_rate, largest_rate, sum_rate, footprint_rate] = &rate[..] else { return };
    tracing::info!("memory by kind: dense pages {pages} ({dense} MiB, {dense_rate} MiB/min)");
    tracing::info!("memory by kind: residency sets: {sets} live, largest {largest} MiB ({largest_rate} MiB/min), all {sum} MiB ({sum_rate} MiB/min; an allocation in several sets counts in each)");
    tracing::info!("memory by kind: footprint {footprint} MiB ({footprint_rate} MiB/min)");
}

/// The live residency sets (each descriptor heap's and the pool's): how many, the bytes of the
/// largest, and their sum, as Metal counts them at each set's last commit.
fn residency_sets() -> (usize, u64, u64) {
    use objc2_metal::MTLResidencySet;
    let sets = crate::gfx::SETS.lock().unwrap_or_else(|e| e.into_inner());
    let (mut count, mut largest, mut sum) = (0, 0u64, 0u64);
    for set in sets.0.iter().filter_map(|w| w.load()) {
        let bytes = set.allocatedSize();
        count += 1;
        largest = largest.max(bytes);
        sum += bytes;
    }
    (count, largest, sum)
}

/// The process's memory as the kernel counts it (`TASK_VM_INFO`: its footprint, what the
/// compressor or swap holds of it, the GPU's share) and by VM tag (`mach_vm_region_recurse`):
/// the 8 tags with the most bytes in memory or swapped out, each `tag resident/swapped/dirty MiB`.
/// Tags are `<mach/vm_statistics.h>`'s `VM_MEMORY_*`: 1-11 malloc, 21 IOKit (Metal's
/// allocations), 0 untagged (the title's own memory and pools).
fn task_memory() -> Option<(String, u64)> {
    const TASK_VM_INFO: u32 = 22;
    const VM_REGION_SUBMAP_INFO_COUNT_64: u32 = 19;
    unsafe extern "C" {
        fn mach_vm_region_recurse(
            task: libc::mach_port_t,
            address: *mut u64,
            size: *mut u64,
            depth: *mut u32,
            info: *mut i32,
            count: *mut u32,
        ) -> libc::kern_return_t;
    }
    // SAFETY: returns the caller's own task port.
    #[allow(deprecated, reason = "the process's own task port without adding a dependency")]
    let task = unsafe { libc::mach_task_self() };
    let mut info = [0u64; 64];
    let mut count = 128u32;
    // SAFETY: a local buffer of `count` 32-bit words for `TASK_VM_INFO`.
    let kr = unsafe { libc::task_info(task, TASK_VM_INFO, info.as_mut_ptr().cast(), &mut count) };
    if kr != libc::KERN_SUCCESS || count < 38 {
        return None;
    }
    let page = u64::from((info[1] >> 32) as u32).max(4096);
    let mib = |b: u64| b >> 20;
    // tag -> (resident, swapped out, dirtied) pages
    let mut tags: std::collections::HashMap<u32, (u64, u64, u64)> = std::collections::HashMap::new();
    let (mut address, mut depth) = (0u64, 0u32);
    loop {
        let (mut size, mut region) = (0u64, [0i32; VM_REGION_SUBMAP_INFO_COUNT_64 as usize]);
        let mut n = VM_REGION_SUBMAP_INFO_COUNT_64;
        // SAFETY: region has room for `n` words of `vm_region_submap_info_64`.
        let kr = unsafe { mach_vm_region_recurse(task, &mut address, &mut size, &mut depth, region.as_mut_ptr(), &mut n) };
        if kr != libc::KERN_SUCCESS {
            break;
        }
        // `vm_region_submap_info_64`, packed to 4: user_tag at word 5, pages resident 6,
        // swapped out 8, dirtied 9; is_submap at word 13.
        if region[13] != 0 {
            depth += 1;
            continue;
        }
        let e = tags.entry(region[5] as u32).or_default();
        e.0 += u64::from(region[6] as u32);
        e.1 += u64::from(region[8] as u32);
        e.2 += u64::from(region[9] as u32);
        address += size;
    }
    let mut tags: Vec<(u32, (u64, u64, u64))> = tags.into_iter().collect();
    tags.sort_by_key(|&(_, (r, s, _))| std::cmp::Reverse(r + s));
    let tags: Vec<String> = tags
        .iter()
        .take(8)
        .map(|&(tag, (r, s, d))| format!("{tag} {}/{}/{}", mib(r * page), mib(s * page), mib(d * page)))
        .collect();
    #[repr(C)]
    struct Mstats {
        bytes_total: usize,
        chunks_used: usize,
        bytes_used: usize,
        chunks_free: usize,
        bytes_free: usize,
    }
    unsafe extern "C" {
        fn mstats() -> Mstats;
    }
    // SAFETY: reads malloc's own counters of every zone.
    let malloc = unsafe { mstats() };
    let crt = &baremetal_core::trace_counters::TITLE_CRT_HEAP;
    Some((format!(
        "footprint {} MiB, compressed or swapped {} MiB, internal {} MiB, external {} MiB, device {} MiB, page {page}; malloc in use {} MiB in {} blocks (the title's C runtime heap {} MiB in {} blocks), held {} MiB; by VM tag (resident/swapped/dirty MiB): {}",
        mib(info[18]),
        mib(info[15]),
        mib(info[6]),
        mib(info[8]),
        mib(info[4]),
        mib(malloc.bytes_used as u64),
        malloc.chunks_used,
        crt[1].load(Relaxed) >> 20,
        crt[0].load(Relaxed),
        mib(malloc.bytes_total as u64),
        tags.join(", "),
    ), info[18]))
}

fn take_activity(counters: &[AtomicU64; 4]) -> [u64; 4] {
    counters.each_ref().map(|counter| counter.swap(0, Relaxed))
}

fn host_pages() -> Option<(libc::mach_port_t, u64)> {
    unsafe extern "C" {
        fn host_page_size(host: libc::mach_port_t, size: *mut libc::vm_size_t) -> libc::kern_return_t;
    }
    // Keep one send right for the process. Mach VM counters use the host page size,
    // which is 16 KiB on Apple Silicon even when a Rosetta process sees 4 KiB.
    static PAGES: OnceLock<Option<(libc::mach_port_t, u64)>> = OnceLock::new();
    *PAGES.get_or_init(|| {
        // SAFETY: mach_host_self takes no arguments and returns the caller's host port.
        #[allow(deprecated, reason = "use the system Mach host port without adding a dependency")]
        let host = unsafe { libc::mach_host_self() };
        let mut bytes: libc::vm_size_t = 0;
        // SAFETY: host is the port returned above and bytes is a writable Mach VM size.
        let result = unsafe { host_page_size(host, &mut bytes) };
        (result == libc::KERN_SUCCESS && bytes != 0).then_some((host, bytes as u64))
    })
}

fn wired_mib() -> Option<u64> {
    let (host, page_bytes) = host_pages()?;
    let mut info = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: info has space for count Mach integers and count is writable.
    let result = unsafe { libc::host_statistics64(host, libc::HOST_VM_INFO64, info.as_mut_ptr().cast(), &mut count) };
    if result != libc::KERN_SUCCESS || count < libc::HOST_VM_INFO64_COUNT {
        return None;
    }
    // SAFETY: a successful full-sized read filled the structure.
    let info = unsafe { info.assume_init() };
    Some((u64::from(info.wire_count) * page_bytes) >> 20)
}

#[test]
fn shader_activity_samples_only_the_new_counts_per_kind() {
    let counters = [const { AtomicU64::new(0) }; 4];
    for kind in [Activity::Library, Activity::Library, Activity::Mesh, Activity::Compute] {
        counters[kind as usize].fetch_add(1, Relaxed);
    }
    assert_eq!(take_activity(&counters), [2, 1, 0, 1]);
    counters[Activity::Render as usize].fetch_add(1, Relaxed);
    assert_eq!(take_activity(&counters), [0, 0, 1, 0]);
}

#[test]
fn the_process_memory_line_counts_this_process() {
    let (line, footprint) = task_memory().expect("TASK_VM_INFO of the own task");
    assert!(footprint > 0);
    assert!(!line.starts_with("footprint 0 MiB"), "{line}");
    assert!(line.contains("by VM tag"), "{line}");
}
