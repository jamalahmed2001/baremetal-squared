//! Persistent workers for the remirror unchanged pre-filter (`BAREMETAL_PARALLEL_REMIRROR`).
//! Workers only read heap bytes / stamps / guest bitsets; candidates are classified on the caller.

use super::guest_descriptors::GuestHeap;
use super::table_clean::Dependencies;
use super::{MirrorStamp, PrepMode, is_zero_record, same_record};
use super::super::entries::Entries;
use super::super::list::NullSlots;
use baremetal_backend::guest_descriptor::Slot;
use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, TryLockError};

/// Spans shorter than this stay on the caller (no index materialization / pool wake).
pub(super) const PARALLEL_THRESHOLD: usize = 1024;
const HELPERS: usize = 3;
const SPIN_ITERS: u32 = 64;

type Pending = Entries<([u8; 12], u64, u64)>;

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = test_override() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    // Opt-in: default off so the single-threaded remirror baseline is the A/B control.
    *ON.get_or_init(|| baremetal_core::switch::env_flag("BAREMETAL_PARALLEL_REMIRROR", false))
}

pub(super) fn should_parallel(span_len: usize) -> bool {
    enabled() && span_len >= PARALLEL_THRESHOLD && helpers_ready()
}

/// Index span for remirror classify: range or borrowed slice (no forced `Vec` materialization).
pub(super) enum Span<'a> {
    Range(Range<usize>),
    Slice(&'a [usize]),
}

impl Span<'_> {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Range(r) => r.len(),
            Self::Slice(s) => s.len(),
        }
    }
}

#[cfg(test)]
fn test_override() -> Option<bool> {
    match TEST_OVERRIDE.load(Ordering::Relaxed) {
        1 => Some(true),
        -1 => Some(false),
        _ => None,
    }
}

#[cfg(test)]
static TEST_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(0);

#[cfg(test)]
pub(super) fn force_for_test(on: Option<bool>) {
    TEST_OVERRIDE.store(
        match on {
            Some(true) => 1,
            Some(false) => -1,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

pub(super) struct GuestFilter<'a> {
    pub heap_start: u64,
    pub step: u64,
    pub deps: Dependencies,
    pub mode: PrepMode,
    pub mirrored: &'a Entries<MirrorStamp>,
    pub guest: &'a GuestHeap,
    pub null_slots: &'a NullSlots,
    pub pending: &'a Pending,
}

pub(super) struct LoadedFilter<'a> {
    pub heap_start: u64,
    pub step: u64,
    pub deps: Dependencies,
    pub inplace_wanted: bool,
    pub mirrored: &'a Entries<MirrorStamp>,
    pub null_slots: &'a NullSlots,
    pub pending: &'a Pending,
}

pub(super) fn prefilter_guest(filter: &GuestFilter<'_>, indices: &[usize], out: &mut Vec<usize>) {
    out.clear();
    if indices.is_empty() {
        return;
    }
    if should_parallel(indices.len()) && scan_guest_parts(filter, indices, out) {
        return;
    }
    // Below threshold / pool busy: classify walks every index itself.
    out.extend_from_slice(indices);
}

/// Range form of [`prefilter_guest`]: never materializes `start..end` as a `Vec<usize>`.
pub(super) fn prefilter_guest_range(
    filter: &GuestFilter<'_>,
    range: Range<usize>,
    out: &mut Vec<usize>,
) {
    out.clear();
    if range.is_empty() {
        return;
    }
    if should_parallel(range.len()) && scan_guest_range_parts(filter, range.clone(), out) {
        return;
    }
    out.extend(range);
}

pub(super) fn prefilter_loaded(filter: &LoadedFilter<'_>, indices: &[usize], out: &mut Vec<usize>) {
    out.clear();
    if indices.is_empty() {
        return;
    }
    if should_parallel(indices.len()) && scan_loaded_parts(filter, indices, out) {
        return;
    }
    out.extend_from_slice(indices);
}

/// Range form of [`prefilter_loaded`]: never materializes `start..end` as a `Vec<usize>`.
pub(super) fn prefilter_loaded_range(
    filter: &LoadedFilter<'_>,
    range: Range<usize>,
    out: &mut Vec<usize>,
) {
    out.clear();
    if range.is_empty() {
        return;
    }
    if should_parallel(range.len()) && scan_loaded_range_parts(filter, range.clone(), out) {
        return;
    }
    out.extend(range);
}

pub(super) fn prefilter_guest_serial(
    filter: &GuestFilter<'_>,
    indices: &[usize],
    out: &mut Vec<usize>,
) {
    out.clear();
    scan_guest_slice(filter, indices, out);
}

pub(super) fn prefilter_loaded_serial(
    filter: &LoadedFilter<'_>,
    indices: &[usize],
    out: &mut Vec<usize>,
) {
    out.clear();
    scan_loaded_slice(filter, indices, out);
}

fn helpers_ready() -> bool {
    pool().is_some_and(|p| p.helpers.load(Ordering::Acquire) > 0)
}

struct PartBuf {
    buf: UnsafeCell<Vec<usize>>,
}
// One writer per partition for a dispatch; merged after join.
unsafe impl Sync for PartBuf {}

#[derive(Clone, Copy)]
struct Task(*const (dyn Fn() + Sync));
unsafe impl Send for Task {}

struct State {
    epoch: u64,
    task: Option<Task>,
    running: usize,
    panicked: bool,
}

struct Pool {
    state: Mutex<State>,
    wake: Condvar,
    done: Condvar,
    busy: Mutex<()>,
    helpers: AtomicUsize,
    published: AtomicU64,
}

impl Pool {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<&'static Pool>> = OnceLock::new();
    *POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State {
                epoch: 0,
                task: None,
                running: 0,
                panicked: false,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
            busy: Mutex::new(()),
            helpers: AtomicUsize::new(0),
            published: AtomicU64::new(0),
        }));
        let started = (0..HELPERS)
            .filter(|&i| {
                std::thread::Builder::new()
                    .name(format!("baremetal remirror {i}"))
                    .spawn(move || help(pool))
                    .is_ok()
            })
            .count();
        pool.helpers.store(started, Ordering::Release);
        (started > 0).then_some(pool)
    })
}

fn help(pool: &'static Pool) {
    let mut seen = 0u64;
    loop {
        let mut spun = 0u32;
        while pool.published.load(Ordering::Acquire) == seen && spun < SPIN_ITERS {
            std::hint::spin_loop();
            spun += 1;
        }
        let task = {
            let mut s = pool.state();
            while s.epoch == seen {
                // Plain blocking wait: idle helpers must use 0% CPU (not a 50µs busy-wake).
                s = pool.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            seen = s.epoch;
            s.task
        };
        let panicked = if let Some(Task(work)) = task {
            // SAFETY: run_pool keeps `work` alive until running hits 0.
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work)() })).is_err()
        } else {
            false
        };
        let mut s = pool.state();
        s.panicked |= panicked;
        s.running = s.running.saturating_sub(1);
        if s.running == 0 {
            pool.done.notify_all();
        }
    }
}

fn partition(len: usize, n: usize, worker: usize) -> (usize, usize) {
    let base = len / n;
    let rem = len % n;
    let lo = worker * base + worker.min(rem);
    let hi = lo + base + usize::from(worker < rem);
    (lo, hi)
}

struct GuestPtrs {
    heap_start: u64,
    step: u64,
    deps: Dependencies,
    mode: PrepMode,
    mirrored: *const Entries<MirrorStamp>,
    guest: *const GuestHeap,
    null_slots: *const NullSlots,
    pending: *const Pending,
    indices: *const usize,
    len: usize,
}
// SAFETY: pointees immutable for the dispatch; Cell only .get()'d on the instant-hit path.
unsafe impl Sync for GuestPtrs {}
unsafe impl Send for GuestPtrs {}

struct LoadedPtrs {
    heap_start: u64,
    step: u64,
    deps: Dependencies,
    inplace_wanted: bool,
    mirrored: *const Entries<MirrorStamp>,
    null_slots: *const NullSlots,
    pending: *const Pending,
    indices: *const usize,
    len: usize,
}
unsafe impl Sync for LoadedPtrs {}
unsafe impl Send for LoadedPtrs {}

fn scan_guest_parts(filter: &GuestFilter<'_>, indices: &[usize], out: &mut Vec<usize>) -> bool {
    let Some(pool) = pool() else {
        return false;
    };
    let _busy = match pool.busy.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    let helpers = pool.helpers.load(Ordering::Acquire);
    if helpers == 0 {
        return false;
    }
    let n = helpers + 1;
    let parts: Vec<PartBuf> = (0..n)
        .map(|_| PartBuf {
            buf: UnsafeCell::new(Vec::with_capacity(indices.len() / n + 8)),
        })
        .collect();
    let ptrs = GuestPtrs {
        heap_start: filter.heap_start,
        step: filter.step,
        deps: filter.deps,
        mode: filter.mode,
        mirrored: filter.mirrored,
        guest: filter.guest,
        null_slots: filter.null_slots,
        pending: filter.pending,
        indices: indices.as_ptr(),
        len: indices.len(),
    };
    let next_id = AtomicUsize::new(0);
    {
        let work = || {
            // Capture whole Sync wrappers (not raw-pointer fields) for dyn Fn + Sync.
            let ptrs = &ptrs;
            let parts = &parts;
            let id = next_id.fetch_add(1, Ordering::Relaxed);
            if id >= n {
                return;
            }
            let (lo, hi) = partition(ptrs.len, n, id);
            // SAFETY: exclusive id → exclusive PartBuf; ptrs live for the dispatch.
            let buf = unsafe { &mut *parts[id].buf.get() };
            buf.clear();
            let filter = GuestFilter {
                heap_start: ptrs.heap_start,
                step: ptrs.step,
                deps: ptrs.deps,
                mode: ptrs.mode,
                mirrored: unsafe { &*ptrs.mirrored },
                guest: unsafe { &*ptrs.guest },
                null_slots: unsafe { &*ptrs.null_slots },
                pending: unsafe { &*ptrs.pending },
            };
            // SAFETY: indices pointee lives for the dispatch; lo..hi within len.
            let slice = unsafe { std::slice::from_raw_parts(ptrs.indices.add(lo), hi - lo) };
            scan_guest_slice(&filter, slice, buf);
        };
        if !run_pool(pool, helpers, &work) {
            return false;
        }
    }
    out.clear();
    let total: usize = (0..n)
        .map(|i| unsafe { (*parts[i].buf.get()).len() })
        .sum();
    out.reserve(total);
    for i in 0..n {
        // SAFETY: helpers finished; exclusive merge on caller.
        out.extend_from_slice(unsafe { &*parts[i].buf.get() });
    }
    true
}

fn scan_loaded_parts(filter: &LoadedFilter<'_>, indices: &[usize], out: &mut Vec<usize>) -> bool {
    let Some(pool) = pool() else {
        return false;
    };
    let _busy = match pool.busy.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    let helpers = pool.helpers.load(Ordering::Acquire);
    if helpers == 0 {
        return false;
    }
    let n = helpers + 1;
    let parts: Vec<PartBuf> = (0..n)
        .map(|_| PartBuf {
            buf: UnsafeCell::new(Vec::with_capacity(indices.len() / n + 8)),
        })
        .collect();
    let ptrs = LoadedPtrs {
        heap_start: filter.heap_start,
        step: filter.step,
        deps: filter.deps,
        inplace_wanted: filter.inplace_wanted,
        mirrored: filter.mirrored,
        null_slots: filter.null_slots,
        pending: filter.pending,
        indices: indices.as_ptr(),
        len: indices.len(),
    };
    let next_id = AtomicUsize::new(0);
    {
        let work = || {
            let ptrs = &ptrs;
            let parts = &parts;
            let id = next_id.fetch_add(1, Ordering::Relaxed);
            if id >= n {
                return;
            }
            let (lo, hi) = partition(ptrs.len, n, id);
            let buf = unsafe { &mut *parts[id].buf.get() };
            buf.clear();
            let filter = LoadedFilter {
                heap_start: ptrs.heap_start,
                step: ptrs.step,
                deps: ptrs.deps,
                inplace_wanted: ptrs.inplace_wanted,
                mirrored: unsafe { &*ptrs.mirrored },
                null_slots: unsafe { &*ptrs.null_slots },
                pending: unsafe { &*ptrs.pending },
            };
            // SAFETY: indices pointee lives for the dispatch; lo..hi within len.
            let slice = unsafe { std::slice::from_raw_parts(ptrs.indices.add(lo), hi - lo) };
            scan_loaded_slice(&filter, slice, buf);
        };
        if !run_pool(pool, helpers, &work) {
            return false;
        }
    }
    out.clear();
    let total: usize = (0..n)
        .map(|i| unsafe { (*parts[i].buf.get()).len() })
        .sum();
    out.reserve(total);
    for i in 0..n {
        out.extend_from_slice(unsafe { &*parts[i].buf.get() });
    }
    true
}

struct GuestRangePtrs {
    heap_start: u64,
    step: u64,
    deps: Dependencies,
    mode: PrepMode,
    mirrored: *const Entries<MirrorStamp>,
    guest: *const GuestHeap,
    null_slots: *const NullSlots,
    pending: *const Pending,
    start: usize,
    len: usize,
}
unsafe impl Sync for GuestRangePtrs {}
unsafe impl Send for GuestRangePtrs {}

struct LoadedRangePtrs {
    heap_start: u64,
    step: u64,
    deps: Dependencies,
    inplace_wanted: bool,
    mirrored: *const Entries<MirrorStamp>,
    null_slots: *const NullSlots,
    pending: *const Pending,
    start: usize,
    len: usize,
}
unsafe impl Sync for LoadedRangePtrs {}
unsafe impl Send for LoadedRangePtrs {}

fn scan_guest_range_parts(
    filter: &GuestFilter<'_>,
    range: Range<usize>,
    out: &mut Vec<usize>,
) -> bool {
    let Some(pool) = pool() else {
        return false;
    };
    let _busy = match pool.busy.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    let helpers = pool.helpers.load(Ordering::Acquire);
    if helpers == 0 {
        return false;
    }
    let n = helpers + 1;
    let len = range.len();
    let parts: Vec<PartBuf> = (0..n)
        .map(|_| PartBuf {
            buf: UnsafeCell::new(Vec::with_capacity(len / n + 8)),
        })
        .collect();
    let ptrs = GuestRangePtrs {
        heap_start: filter.heap_start,
        step: filter.step,
        deps: filter.deps,
        mode: filter.mode,
        mirrored: filter.mirrored,
        guest: filter.guest,
        null_slots: filter.null_slots,
        pending: filter.pending,
        start: range.start,
        len,
    };
    let next_id = AtomicUsize::new(0);
    {
        let work = || {
            let ptrs = &ptrs;
            let parts = &parts;
            let id = next_id.fetch_add(1, Ordering::Relaxed);
            if id >= n {
                return;
            }
            let (lo, hi) = partition(ptrs.len, n, id);
            let buf = unsafe { &mut *parts[id].buf.get() };
            buf.clear();
            let filter = GuestFilter {
                heap_start: ptrs.heap_start,
                step: ptrs.step,
                deps: ptrs.deps,
                mode: ptrs.mode,
                mirrored: unsafe { &*ptrs.mirrored },
                guest: unsafe { &*ptrs.guest },
                null_slots: unsafe { &*ptrs.null_slots },
                pending: unsafe { &*ptrs.pending },
            };
            scan_guest_range(&filter, ptrs.start + lo..ptrs.start + hi, buf);
        };
        if !run_pool(pool, helpers, &work) {
            return false;
        }
    }
    out.clear();
    let total: usize = (0..n)
        .map(|i| unsafe { (*parts[i].buf.get()).len() })
        .sum();
    out.reserve(total);
    for i in 0..n {
        out.extend_from_slice(unsafe { &*parts[i].buf.get() });
    }
    true
}

fn scan_loaded_range_parts(
    filter: &LoadedFilter<'_>,
    range: Range<usize>,
    out: &mut Vec<usize>,
) -> bool {
    let Some(pool) = pool() else {
        return false;
    };
    let _busy = match pool.busy.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    let helpers = pool.helpers.load(Ordering::Acquire);
    if helpers == 0 {
        return false;
    }
    let n = helpers + 1;
    let len = range.len();
    let parts: Vec<PartBuf> = (0..n)
        .map(|_| PartBuf {
            buf: UnsafeCell::new(Vec::with_capacity(len / n + 8)),
        })
        .collect();
    let ptrs = LoadedRangePtrs {
        heap_start: filter.heap_start,
        step: filter.step,
        deps: filter.deps,
        inplace_wanted: filter.inplace_wanted,
        mirrored: filter.mirrored,
        null_slots: filter.null_slots,
        pending: filter.pending,
        start: range.start,
        len,
    };
    let next_id = AtomicUsize::new(0);
    {
        let work = || {
            let ptrs = &ptrs;
            let parts = &parts;
            let id = next_id.fetch_add(1, Ordering::Relaxed);
            if id >= n {
                return;
            }
            let (lo, hi) = partition(ptrs.len, n, id);
            let buf = unsafe { &mut *parts[id].buf.get() };
            buf.clear();
            let filter = LoadedFilter {
                heap_start: ptrs.heap_start,
                step: ptrs.step,
                deps: ptrs.deps,
                inplace_wanted: ptrs.inplace_wanted,
                mirrored: unsafe { &*ptrs.mirrored },
                null_slots: unsafe { &*ptrs.null_slots },
                pending: unsafe { &*ptrs.pending },
            };
            scan_loaded_range(&filter, ptrs.start + lo..ptrs.start + hi, buf);
        };
        if !run_pool(pool, helpers, &work) {
            return false;
        }
    }
    out.clear();
    let total: usize = (0..n)
        .map(|i| unsafe { (*parts[i].buf.get()).len() })
        .sum();
    out.reserve(total);
    for i in 0..n {
        out.extend_from_slice(unsafe { &*parts[i].buf.get() });
    }
    true
}

fn run_pool(pool: &'static Pool, helpers: usize, work: &(dyn Fn() + Sync)) -> bool {
    let task = unsafe {
        std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
            work,
        )
    };
    {
        let mut s = pool.state();
        s.panicked = false;
        s.task = Some(Task(task));
        s.epoch += 1;
        s.running = helpers;
        pool.published.store(s.epoch, Ordering::Release);
    }
    pool.wake.notify_all();

    struct Finish(&'static Pool);
    impl Drop for Finish {
        fn drop(&mut self) {
            let mut s = self.0.state();
            while s.running > 0 {
                s = self.0.done.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            s.task = None;
        }
    }
    let finish = Finish(pool);
    work();
    drop(finish);
    assert!(!pool.state().panicked, "a remirror helper panicked");
    true
}

#[inline(always)]
fn pending_current(
    pending: &Pending,
    pending_empty: bool,
    index: usize,
    record: [u8; 12],
    deps: Dependencies,
) -> bool {
    !pending_empty
        && pending.get(&index).is_some_and(|&(rec, mem, res)| {
            (!crate::descriptor::is_view_record(rec) && !crate::descriptor::is_view_record(record))
                || (same_record(&rec, &record) && mem == deps.memory && res == deps.resources)
        })
}

#[inline(always)]
fn skip_redundant_null(
    null_slots: &NullSlots,
    index: usize,
    record: [u8; 12],
    pending: &Pending,
) -> bool {
    if crate::descriptor::is_view_record(record) || !null_slots.is_set(index) {
        return false;
    }
    pending.is_empty()
        || pending
            .get(&index)
            .is_none_or(|&(rec, ..)| !crate::descriptor::is_view_record(rec))
}

#[inline(always)]
fn cpu_slot_unchanged(
    mirrored: &Entries<MirrorStamp>,
    null_slots: &NullSlots,
    pending: &Pending,
    pending_empty: bool,
    index: usize,
    record: [u8; 12],
    deps: Dependencies,
) -> bool {
    if mirrored.contains_fast(index) {
        if let Some(stamp) = mirrored.get(&index)
            && same_record(&stamp.record, &record)
            && stamp.instant_current(deps.memory, deps.resources)
        {
            return true;
        }
        return pending_current(pending, pending_empty, index, record, deps);
    }
    if is_zero_record(&record) && null_slots.is_set(index) {
        return true;
    }
    if pending_current(pending, pending_empty, index, record, deps) {
        return true;
    }
    skip_redundant_null(null_slots, index, record, pending)
}

#[inline(always)]
fn read_guest_head(heap_start: u64, step: u64, index: usize) -> ([u8; 16], [u8; 12], bool) {
    let ptr = (heap_start + index as u64 * step) as *const u8;
    // SAFETY: caller guarantees records_readable over the scanned span.
    let head = unsafe { ptr.cast::<[u8; 16]>().read_volatile() };
    let record: [u8; 12] = head[..12].try_into().expect("12 bytes");
    let is_guest = baremetal_backend::guest_descriptor::is_view_tag_bytes(&head[..4])
        && head[12..16] != [0; 4];
    (head, record, is_guest)
}

#[inline(always)]
fn read_guest_slot(ptr: *const u8, head: [u8; 16]) -> Slot {
    // SAFETY: guest slot; bytes 16..32 lie in the same live heap entry.
    let tail = unsafe { ptr.cast::<[u8; 16]>().add(1).read_volatile() };
    let mut slot = std::mem::MaybeUninit::<Slot>::uninit();
    unsafe {
        std::ptr::copy_nonoverlapping(head.as_ptr(), slot.as_mut_ptr().cast(), 16);
        std::ptr::copy_nonoverlapping(tail.as_ptr(), slot.as_mut_ptr().cast::<u8>().add(16), 16);
        slot.assume_init()
    }
}

fn guest_needs_main(filter: &GuestFilter<'_>, index: usize) -> bool {
    let pending_empty = filter.pending.is_empty();
    let ptr = (filter.heap_start + index as u64 * filter.step) as *const u8;
    let (head, record, is_guest) = read_guest_head(filter.heap_start, filter.step, index);
    if is_guest {
        let slot = read_guest_slot(ptr, head);
        if filter.guest.is_guest_kept(index, &slot, filter.mode) {
            return filter.mirrored.contains_fast(index);
        }
        if filter.guest.fallback_cpu_unchanged(index, &slot) {
            return !cpu_slot_unchanged(
                filter.mirrored,
                filter.null_slots,
                filter.pending,
                pending_empty,
                index,
                record,
                filter.deps,
            );
        }
        return true;
    }
    if filter.guest.needs_non_guest_claim(index) {
        return true;
    }
    !cpu_slot_unchanged(
        filter.mirrored,
        filter.null_slots,
        filter.pending,
        pending_empty,
        index,
        record,
        filter.deps,
    )
}

fn scan_guest_slice(filter: &GuestFilter<'_>, indices: &[usize], out: &mut Vec<usize>) {
    for &index in indices {
        if guest_needs_main(filter, index) {
            out.push(index);
        }
    }
}

fn scan_guest_range(filter: &GuestFilter<'_>, range: Range<usize>, out: &mut Vec<usize>) {
    for index in range {
        if guest_needs_main(filter, index) {
            out.push(index);
        }
    }
}

fn loaded_needs_main(filter: &LoadedFilter<'_>, index: usize) -> bool {
    let handle = filter.heap_start + index as u64 * filter.step;
    // SAFETY: records_readable covers the scanned span.
    let record = unsafe { super::record_loaded_with(handle, filter.inplace_wanted) };
    let pending_empty = filter.pending.is_empty();
    if let Some(stamp) = filter.mirrored.get(&index) {
        if same_record(&record, &stamp.record)
            && stamp.instant_current(filter.deps.memory, filter.deps.resources)
        {
            return false;
        }
    } else if skip_redundant_null(filter.null_slots, index, record, filter.pending) {
        return false;
    }
    if pending_current(filter.pending, pending_empty, index, record, filter.deps) {
        return false;
    }
    true
}

fn scan_loaded_slice(filter: &LoadedFilter<'_>, indices: &[usize], out: &mut Vec<usize>) {
    for &index in indices {
        if loaded_needs_main(filter, index) {
            out.push(index);
        }
    }
}

fn scan_loaded_range(filter: &LoadedFilter<'_>, range: Range<usize>, out: &mut Vec<usize>) {
    for index in range {
        if loaded_needs_main(filter, index) {
            out.push(index);
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn threshold_and_kill_switch() {
        force_for_test(Some(false));
        assert!(!should_parallel(10_000));
        force_for_test(Some(true));
        assert!(!should_parallel(PARALLEL_THRESHOLD - 1));
        // helpers may or may not be up yet; enabling alone is not enough without pool
        let _ = should_parallel(PARALLEL_THRESHOLD);
        force_for_test(None);
    }

    #[test]
    fn partition_covers_exactly() {
        for len in [0, 1, 3, 4, 7, 512, 84360] {
            for n in [1, 2, 4] {
                let mut covered = 0;
                for w in 0..n {
                    let (lo, hi) = partition(len, n, w);
                    assert!(lo <= hi);
                    assert_eq!(lo, covered);
                    covered = hi;
                }
                assert_eq!(covered, len);
            }
        }
    }
}
