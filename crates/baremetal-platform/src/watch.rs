//! A write watch for diagnostics (`BAREMETAL_TRACE_DESCRIPTORS=sites`, #43): which title
//! instructions store into a set of watched ranges, and how often.
//!
//! [`watch`] publishes the ranges and makes their pages read-only. The loader's signal handler
//! hands every write fault to [`on_write_fault`] first, whoever wrote: a fault in a watched page
//! makes that page writable again, and the store runs again when the handler returns. It is
//! counted as a site only when the writing instruction lies in the title image ([`set_image`]) and
//! the address in a watched range itself, so host writes (the device's view calls) and title
//! stores that only share the page go on unseen. The next [`watch`] closes the pages again, so
//! what is counted is the first write to each page per interval, not every store.
//!
//! Signal safety: the fault path reads atomics, calls `mprotect` and adds to a fixed table
//! ([`Sites`], open addressing, no allocation or lock); a full table counts the sites it could not
//! hold.
//!
//! Updates race with faults: a title store can fault while [`watch`] replaces the ranges. So the
//! ranges live in two tables, each behind a sequence count. [`watch`] writes the table not in use,
//! publishes it, protects its pages, and only then opens the pages neither table holds; the
//! handler classifies against both tables (a table read while it is being written is skipped).
//! Every page read-only by the watch is then in a table the handler reads whole, whenever the
//! fault is handled: during the write, the protected pages are all in the published table; after
//! publication, they are in one of the two.
//!
//! Pages are opened to read-write, not to what they were before. A descriptor heap's records are
//! read-write memory (the device's view calls write them, as the title does), and the page around
//! a record is the record's page.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};

#[repr(C)]
#[derive(Clone, Copy)]
struct SigAction {
    sa_sigaction: usize,
    sa_mask: u32,
    sa_flags: i32,
}

unsafe extern "C" {
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn sigaction(sig: i32, act: *const SigAction, oact: *mut SigAction) -> i32;
}
const READ: i32 = 1;
const READ_WRITE: i32 = 3;
const SIGBUS: i32 = 10;
const SIGSEGV: i32 = 11;
const SA_SIGINFO: i32 = 0x40;
const SIG_DFL: usize = 0;
const SIG_IGN: usize = 1;

/// `mprotect`, which only returns a status (nothing to allocate in a signal handler).
///
/// # Safety
/// The pages are the caller's.
unsafe fn set(at: usize, len: usize, prot: i32) -> bool {
    // SAFETY: forwarded from the caller.
    unsafe { mprotect(at as *mut _, len, prot) == 0 }
}

/// The most ranges watched at once (more are left out).
pub const RANGES: usize = 64;
/// The sites the table holds.
pub const SITES: usize = 4096;

/// Store sites (image offsets, never 0 here: offset 0 is the image header) and their counts.
pub struct Sites<const N: usize> {
    keys: [AtomicU64; N],
    counts: [AtomicU64; N],
    overflow: AtomicU64,
}

impl<const N: usize> Default for Sites<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Sites<N> {
    pub const fn new() -> Self {
        Sites {
            keys: [const { AtomicU64::new(0) }; N],
            counts: [const { AtomicU64::new(0) }; N],
            overflow: AtomicU64::new(0),
        }
    }

    /// One store from `site`. Signal safe.
    pub fn add(&self, site: u64) {
        let start = (site.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % N;
        for i in 0..N {
            let k = (start + i) % N;
            let key = &self.keys[k];
            let found = match key.compare_exchange(0, site, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => true,
                Err(other) => other == site,
            };
            if found {
                self.counts[k].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.overflow.fetch_add(1, Ordering::Relaxed);
    }

    /// Every site and its count, most first (then by site).
    pub fn sorted(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = (0..N)
            .filter_map(|k| {
                let site = self.keys[k].load(Ordering::Acquire);
                (site != 0).then(|| (site, self.counts[k].load(Ordering::Relaxed)))
            })
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// Stores from sites the full table could not hold.
    pub fn overflow(&self) -> u64 {
        self.overflow.load(Ordering::Relaxed)
    }
}

/// What a write fault at `addr` from the instruction at `rip` is to the watch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Not in a watched page: someone else's fault.
    NotOurs,
    /// In a watched page: open the page (its first byte given) and run the store again.
    Open { page: usize },
    /// The same, and a title store into a watched range: count `site` (an image offset).
    Count { page: usize, site: u64 },
}

/// The rule, for ranges `[start, end)`, the title image `[base, end)` and pages of `page` bytes.
pub fn classify(
    addr: usize,
    rip: usize,
    ranges: impl IntoIterator<Item = (usize, usize)>,
    (image, image_end): (usize, usize),
    page: usize,
) -> Fault {
    let first = addr & !(page - 1);
    let mut open = false;
    for (start, end) in ranges {
        let pages = (start & !(page - 1))..(end.saturating_add(page - 1) & !(page - 1));
        if !pages.contains(&addr) {
            continue;
        }
        if (start..end).contains(&addr) && (image..image_end).contains(&rip) {
            return Fault::Count {
                page: first,
                site: (rip - image) as u64,
            };
        }
        open = true;
    }
    if open {
        Fault::Open { page: first }
    } else {
        Fault::NotOurs
    }
}

/// One set of ranges, behind a sequence count (odd while it is being written).
struct Table {
    seq: AtomicUsize,
    len: AtomicUsize,
    starts: [AtomicUsize; RANGES],
    ends: [AtomicUsize; RANGES],
}

impl Table {
    const fn new() -> Table {
        Table {
            seq: AtomicUsize::new(0),
            len: AtomicUsize::new(0),
            starts: [const { AtomicUsize::new(0) }; RANGES],
            ends: [const { AtomicUsize::new(0) }; RANGES],
        }
    }

    /// Copies the table into `out`: how many ranges, or `None` when it is being written. Signal
    /// safe.
    fn read(&self, out: &mut [(usize, usize); RANGES]) -> Option<usize> {
        let before = self.seq.load(Ordering::Acquire);
        if before % 2 == 1 {
            return None;
        }
        let n = self.len.load(Ordering::Relaxed).min(RANGES);
        for (i, r) in out.iter_mut().enumerate().take(n) {
            *r = (
                self.starts[i].load(Ordering::Relaxed),
                self.ends[i].load(Ordering::Relaxed),
            );
        }
        fence(Ordering::Acquire);
        (self.seq.load(Ordering::Relaxed) == before).then_some(n)
    }

    /// Replaces the ranges (one writer at a time).
    fn write(&self, ranges: &[(usize, usize)]) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq + 1, Ordering::Relaxed);
        fence(Ordering::Release);
        for (i, &(s, e)) in ranges.iter().enumerate() {
            self.starts[i].store(s, Ordering::Relaxed);
            self.ends[i].store(e, Ordering::Relaxed);
        }
        self.len.store(ranges.len(), Ordering::Relaxed);
        self.seq.store(seq + 2, Ordering::Release);
    }
}

/// The ranges of the table in use (into `a`) and of the one before it (into `b`), for the
/// handler: how many in each. The one before is skipped if it is being written: the pages
/// read-only then are all in the one in use. The one in use is never written while it is in use,
/// so a read of it that fails means updates went on meanwhile, and the handler reads again. A
/// handler slowed down for two updates found both tables being written in turn, and took a store
/// into a watched page for someone else's fault (#148). Signal safe.
fn read_both(
    tables: &[Table; 2],
    current: &AtomicUsize,
    a: &mut [(usize, usize); RANGES],
    b: &mut [(usize, usize); RANGES],
) -> (usize, usize) {
    loop {
        let c = current.load(Ordering::Acquire);
        if let Some(na) = tables[c].read(a) {
            return (na, tables[1 - c].read(b).unwrap_or(0));
        }
        std::hint::spin_loop();
    }
}

/// The two tables, the one in use, and whether any page may be read-only.
static TABLES: [Table; 2] = [Table::new(), Table::new()];
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static IMAGE: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
static PAGE: AtomicUsize = AtomicUsize::new(0);
static SITES_SEEN: Sites<SITES> = Sites::new();

/// The title image, whose instructions count as store sites (from the loader, at the start).
pub fn set_image(base: usize, len: usize) {
    IMAGE[0].store(base, Ordering::Relaxed);
    IMAGE[1].store(base.saturating_add(len), Ordering::Release);
}

/// Whether anything is watched: the signal handler's one check when the watch is off.
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// A write fault at `addr` from the instruction at `rip`, from the signal handler: true when it
/// was the watch's (the page is writable again and the store is to run again). Signal safe.
pub fn on_write_fault(addr: usize, rip: usize) -> bool {
    let page = PAGE.load(Ordering::Relaxed);
    if page == 0 || !active() {
        return false;
    }
    let image = (
        IMAGE[0].load(Ordering::Relaxed),
        IMAGE[1].load(Ordering::Acquire),
    );
    let (mut a, mut b) = ([(0, 0); RANGES], [(0, 0); RANGES]);
    let (na, nb) = read_both(&TABLES, &CURRENT, &mut a, &mut b);
    let ranges = a[..na].iter().chain(&b[..nb]).copied();
    let at = match classify(addr, rip, ranges, image, page) {
        Fault::NotOurs => return false,
        Fault::Open { page } => page,
        Fault::Count { page, site } => {
            SITES_SEEN.add(site);
            page
        }
    };
    // SAFETY: a page of a range the caller of `watch` owns; it only becomes writable again.
    unsafe { set(at, page, READ_WRITE) }
}

/// Watches `ranges` (each `[start, end)`, read-write memory of the caller's) until the next call:
/// publishes them, then makes their pages read-only. Pages no range covers any more are made
/// writable again; an empty list ends the watch.
pub fn watch(ranges: &[(usize, usize)]) {
    static WRITER: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let page = crate::mem::page_size();
    PAGE.store(page, Ordering::Relaxed);
    let ranges = &ranges[..ranges.len().min(RANGES)];
    let pages =
        |(s, e): (usize, usize)| (s & !(page - 1))..(e.saturating_add(page - 1) & !(page - 1));
    let current = CURRENT.load(Ordering::Relaxed);
    let mut old = [(0, 0); RANGES];
    // Only this writer writes the tables, so the one in use reads whole.
    let n = TABLES[current].read(&mut old).unwrap_or(0);
    let old = &old[..n];
    // The table not in use: its pages are all in the one in use, whose pages the handler sees.
    TABLES[1 - current].write(ranges);
    if !ranges.is_empty() {
        ACTIVE.store(true, Ordering::Release);
    }
    CURRENT.store(1 - current, Ordering::Release);
    for &r in ranges {
        let p = pages(r);
        // SAFETY: the caller's read-write memory; a write to it faults and reopens its page.
        unsafe { set(p.start, p.end - p.start, READ) };
    }
    // Only now, with both tables readable, the pages the new ranges leave out.
    for &r in old.iter().filter(|r| !ranges.contains(r)) {
        for at in pages(r).step_by(page) {
            if !ranges.iter().any(|&n| pages(n).contains(&at)) {
                // SAFETY: a page this watch made read-only; it only becomes writable again.
                unsafe { set(at, page, READ_WRITE) };
            }
        }
    }
    if ranges.is_empty() {
        ACTIVE.store(false, Ordering::Release);
    }
}

/// Every store site counted so far (image offsets), most first, and the stores the full table
/// could not hold.
pub fn sites() -> (Vec<(u64, u64)>, u64) {
    (SITES_SEEN.sorted(), SITES_SEEN.overflow())
}

// ---------------------------------------------------------------------------
// Per-16 KiB-page descriptor heap write-watch
// ---------------------------------------------------------------------------

/// Maximum number of descriptor heaps watched simultaneously.
const MAX_HEAP_WATCHES: usize = 64;

const SLOT_EMPTY: u8 = 0;
const SLOT_BUSY: u8 = 1;
const SLOT_ACTIVE: u8 = 2;

struct HeapSlot {
    state: AtomicU8,
    base: AtomicUsize,
    end: AtomicUsize,
    page_shift: AtomicU32,
    dirty_ptr: AtomicPtr<AtomicU64>,
    armed_ptr: AtomicPtr<AtomicU64>,
}

impl HeapSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_EMPTY),
            base: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
            page_shift: AtomicU32::new(0),
            dirty_ptr: AtomicPtr::new(std::ptr::null_mut()),
            armed_ptr: AtomicPtr::new(std::ptr::null_mut()),
        }
    }
}

struct SyncPrev(UnsafeCell<SigAction>);
// SAFETY: written once inside `SIGNAL_ONCE` before installing our handler; read-only afterwards.
unsafe impl Sync for SyncPrev {}

impl SyncPrev {
    const fn new() -> Self {
        Self(UnsafeCell::new(SigAction {
            sa_sigaction: SIG_DFL,
            sa_mask: 0,
            sa_flags: 0,
        }))
    }
}

static HEAP_SLOTS: [HeapSlot; MAX_HEAP_WATCHES] = [const { HeapSlot::new() }; MAX_HEAP_WATCHES];
static HEAP_WATCH_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static HEAP_WRITER: std::sync::Mutex<()> = std::sync::Mutex::new(());
static SIGNAL_ONCE: std::sync::Once = std::sync::Once::new();
static PREV_SIGBUS: SyncPrev = SyncPrev::new();
static PREV_SIGSEGV: SyncPrev = SyncPrev::new();

#[inline]
fn wait_in_flight_zero(max_spins: usize) -> bool {
    for _ in 0..max_spins {
        if IN_FLIGHT.load(Ordering::Acquire) == 0 {
            return true;
        }
        std::hint::spin_loop();
    }
    IN_FLIGHT.load(Ordering::Acquire) == 0
}

unsafe extern "C" fn heap_signal_handler(sig: i32, si: *mut c_void, uctx: *mut c_void) {
    // SAFETY: called by kernel on SIGBUS / SIGSEGV with POSIX siginfo_t + ucontext_t.
    let handled = unsafe {
        if !si.is_null() {
            #[cfg(target_arch = "aarch64")]
            let (is_write, pc) = if !uctx.is_null() {
                let mctx = *(uctx as *const u8).add(48).cast::<*const u8>();
                if !mctx.is_null() {
                    let esr = *mctx.add(8).cast::<u32>();
                    let pc = *mctx.add(272).cast::<u64>() as usize;
                    ((esr & 0x40) != 0, pc)
                } else {
                    (true, 0)
                }
            } else {
                (true, 0)
            };
            #[cfg(not(target_arch = "aarch64"))]
            let (is_write, pc) = (true, 0usize);

            let addr = *(si as *const u8).add(24).cast::<usize>();
            if is_write && HEAP_WATCH_ACTIVE.load(Ordering::Acquire) != 0 {
                IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
                let mut hit = false;
                for slot in &HEAP_SLOTS {
                    if slot.state.load(Ordering::Acquire) != SLOT_ACTIVE {
                        continue;
                    }
                    let base = slot.base.load(Ordering::Relaxed);
                    let end = slot.end.load(Ordering::Relaxed);
                    if addr >= base && addr < end {
                        let shift = slot.page_shift.load(Ordering::Relaxed);
                        let page_idx = (addr - base) >> shift;
                        let word = page_idx >> 6;
                        let bit = 1u64 << (page_idx & 63);
                        let armed_ptr = slot.armed_ptr.load(Ordering::Relaxed);
                        if (*armed_ptr.add(word)).load(Ordering::Acquire) & bit != 0 {
                            let dirty_ptr = slot.dirty_ptr.load(Ordering::Relaxed);
                            // Set dirty BEFORE reopening so no store commits while dirty == 0.
                            (*dirty_ptr.add(word)).fetch_or(bit, Ordering::Release);
                            let page_addr = base + (page_idx << shift);
                            set(page_addr, 1usize << shift, READ_WRITE);
                            hit = true;
                        }
                        break;
                    }
                }
                IN_FLIGHT.fetch_sub(1, Ordering::Release);
                if hit {
                    if active() {
                        let _ = on_write_fault(addr, pc);
                    }
                    true
                } else {
                    active() && on_write_fault(addr, pc)
                }
            } else {
                is_write && active() && on_write_fault(addr, pc)
            }
        } else {
            false
        }
    };
    if handled {
        return;
    }
    // Not ours: chain to the previous handler (e.g. `baremetal-recomp`'s `rt_host.c:on_fault`).
    // SAFETY: `PREV_SIG*` was populated before our handler was installed.
    unsafe {
        let prev = match sig {
            SIGBUS => *PREV_SIGBUS.0.get(),
            SIGSEGV => *PREV_SIGSEGV.0.get(),
            _ => return,
        };
        if prev.sa_flags & SA_SIGINFO != 0 && prev.sa_sigaction != SIG_DFL && prev.sa_sigaction != SIG_IGN {
            let f: unsafe extern "C" fn(i32, *mut c_void, *mut c_void) =
                std::mem::transmute(prev.sa_sigaction);
            f(sig, si, uctx);
        } else if prev.sa_sigaction == SIG_IGN {
        } else if prev.sa_sigaction == SIG_DFL {
            sigaction(sig, &prev, std::ptr::null_mut());
        } else {
            let f: unsafe extern "C" fn(i32) = std::mem::transmute(prev.sa_sigaction);
            f(sig);
        }
    }
}

fn ensure_signal_handler() {
    SIGNAL_ONCE.call_once(|| {
        let sa = SigAction {
            sa_sigaction: heap_signal_handler as *const () as usize,
            sa_mask: 0,
            sa_flags: SA_SIGINFO,
        };
        // Read previous actions BEFORE installing ours so no concurrent signal sees stale PREV.
        // SAFETY: valid POSIX sigaction pointers.
        unsafe {
            sigaction(SIGBUS, std::ptr::null(), PREV_SIGBUS.0.get());
            sigaction(SIGSEGV, std::ptr::null(), PREV_SIGSEGV.0.get());
            fence(Ordering::Release);
            sigaction(SIGBUS, &sa, std::ptr::null_mut());
            sigaction(SIGSEGV, &sa, std::ptr::null_mut());
        }
    });
}

/// Signal-safe per-page write-watch covering the strictly interior full host pages of one
/// descriptor heap. Dropping `HeapPages` restores `PROT_READ | PROT_WRITE` on all armed pages and
/// waits for any in-flight signal handler to exit before freeing its bitsets.
pub struct HeapPages {
    slot: usize,
    base: usize,
    page_size: usize,
    num_pages: usize,
    dirty: Box<[AtomicU64]>,
    armed: Box<[AtomicU64]>,
}

impl HeapPages {
    /// Registers strictly interior full pages inside `[start, start + len)`.
    /// Returns `None` if no full page fits inside the range or all watch slots are occupied.
    pub fn register(start: usize, len: usize) -> Option<Self> {
        let page_size = crate::mem::page_size();
        if !page_size.is_power_of_two() || page_size == 0 {
            return None;
        }
        let end_raw = start.checked_add(len)?;
        let base = start.checked_add(page_size - 1)? & !(page_size - 1);
        let end = end_raw & !(page_size - 1);
        if base >= end {
            return None;
        }
        let num_pages = (end - base) / page_size;
        let words = num_pages.div_ceil(64);
        let dirty: Box<[AtomicU64]> = (0..words).map(|_| AtomicU64::new(u64::MAX)).collect();
        let armed: Box<[AtomicU64]> = (0..words).map(|_| AtomicU64::new(0)).collect();

        ensure_signal_handler();

        let _guard = HEAP_WRITER.lock().unwrap_or_else(|e| e.into_inner());
        let slot_idx = HEAP_SLOTS
            .iter()
            .position(|s| s.state.load(Ordering::Relaxed) == SLOT_EMPTY)?;
        let slot = &HEAP_SLOTS[slot_idx];
        slot.state.store(SLOT_BUSY, Ordering::Relaxed);
        fence(Ordering::Release);
        slot.base.store(base, Ordering::Relaxed);
        slot.end.store(end, Ordering::Relaxed);
        slot.page_shift.store(page_size.trailing_zeros(), Ordering::Relaxed);
        slot.dirty_ptr.store(dirty.as_ptr() as *mut AtomicU64, Ordering::Relaxed);
        slot.armed_ptr.store(armed.as_ptr() as *mut AtomicU64, Ordering::Relaxed);
        HEAP_WATCH_ACTIVE.fetch_add(1, Ordering::Release);
        slot.state.store(SLOT_ACTIVE, Ordering::Release);

        Some(Self {
            slot: slot_idx,
            base,
            page_size,
            num_pages,
            dirty,
            armed,
        })
    }

    #[inline]
    pub fn base(&self) -> usize {
        self.base
    }

    #[inline]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    #[inline]
    pub fn num_pages(&self) -> usize {
        self.num_pages
    }

    #[inline]
    pub fn is_dirty(&self, page_idx: usize) -> bool {
        debug_assert!(page_idx < self.num_pages);
        (self.dirty[page_idx >> 6].load(Ordering::Acquire) & (1u64 << (page_idx & 63))) != 0
    }

    #[inline]
    pub fn is_armed(&self, page_idx: usize) -> bool {
        debug_assert!(page_idx < self.num_pages);
        (self.armed[page_idx >> 6].load(Ordering::Acquire) & (1u64 << (page_idx & 63))) != 0
    }

    #[inline]
    pub fn mark_dirty(&self, page_idx: usize) {
        if page_idx < self.num_pages {
            self.dirty[page_idx >> 6].fetch_or(1u64 << (page_idx & 63), Ordering::Release);
        }
    }

    /// Clears `armed` on a page that already faulted (`is_dirty() == true`), once no signal
    /// handler is in flight. Returns `true` if the page is now unarmed.
    pub fn reclaim_faulted(&self, page_idx: usize) -> bool {
        debug_assert!(page_idx < self.num_pages);
        if !self.is_armed(page_idx) {
            return true;
        }
        if !self.is_dirty(page_idx) {
            return false;
        }
        if !wait_in_flight_zero(256) {
            return false;
        }
        self.armed[page_idx >> 6].fetch_and(!(1u64 << (page_idx & 63)), Ordering::Release);
        true
    }

    /// Arms a contiguous run of currently-unarmed pages `[first_page .. first_page + count)`
    /// with a single `mprotect(PROT_READ)` call.
    ///
    /// Strictly enforces: `IN_FLIGHT == 0` -> clear `dirty` -> set `armed` -> `mprotect(PROT_READ)`.
    /// Returns `false` (leaving all pages dirty and unarmed) if any handler is in flight or
    /// `mprotect` fails.
    pub fn arm_range(&self, first_page: usize, count: usize) -> bool {
        if count == 0 || first_page + count > self.num_pages {
            return false;
        }
        if !wait_in_flight_zero(1024) {
            return false;
        }
        for p in first_page..first_page + count {
            let bit = 1u64 << (p & 63);
            self.dirty[p >> 6].fetch_and(!bit, Ordering::SeqCst);
            self.armed[p >> 6].fetch_or(bit, Ordering::Release);
        }
        let addr = self.base + first_page * self.page_size;
        let len = count * self.page_size;
        // SAFETY: strictly interior pages owned by the caller's read-write descriptor heap;
        // `HEAP_SLOTS[self.slot]` is active and `armed` is published before `mprotect`.
        if unsafe { set(addr, len, READ) } {
            true
        } else {
            // Fail closed: mark dirty and disarm.
            for p in first_page..first_page + count {
                let bit = 1u64 << (p & 63);
                self.dirty[p >> 6].fetch_or(bit, Ordering::Release);
            }
            // SAFETY: restoring RW on pages this watch owns after a failed `PROT_READ` call.
            let _ = unsafe { set(addr, len, READ_WRITE) };
            while !wait_in_flight_zero(1024) {}
            for p in first_page..first_page + count {
                let bit = 1u64 << (p & 63);
                self.armed[p >> 6].fetch_and(!bit, Ordering::Release);
            }
            false
        }
    }

    /// Restores `PROT_READ | PROT_WRITE` on every armed page of this heap.
    pub fn disarm_all(&self) {
        let mut p = 0;
        while p < self.num_pages {
            if !self.is_armed(p) {
                p += 1;
                continue;
            }
            let start = p;
            while p < self.num_pages && self.is_armed(p) {
                p += 1;
            }
            let addr = self.base + start * self.page_size;
            let len = (p - start) * self.page_size;
            // SAFETY: restoring RW on pages this watch made read-only.
            unsafe { set(addr, len, READ_WRITE) };
            for q in start..p {
                self.dirty[q >> 6].fetch_or(1u64 << (q & 63), Ordering::Release);
            }
        }
        while !wait_in_flight_zero(1024) {}
        for word in self.armed.iter() {
            word.store(0, Ordering::Release);
        }
    }
}

impl Drop for HeapPages {
    fn drop(&mut self) {
        self.disarm_all();
        let _guard = HEAP_WRITER.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &HEAP_SLOTS[self.slot];
        slot.state.store(SLOT_BUSY, Ordering::Release);
        while !wait_in_flight_zero(1024) {}
        slot.base.store(0, Ordering::Relaxed);
        slot.end.store(0, Ordering::Relaxed);
        slot.dirty_ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
        slot.armed_ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
        HEAP_WATCH_ACTIVE.fetch_sub(1, Ordering::Release);
        slot.state.store(SLOT_EMPTY, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sites_count_and_overflow() {
        let s = Sites::<4>::new();
        for site in [0x10, 0x20, 0x10, 0x30, 0x10, 0x20, 0x40] {
            s.add(site);
        }
        assert_eq!(s.sorted(), [(0x10, 3), (0x20, 2), (0x30, 1), (0x40, 1)]);
        assert_eq!(s.overflow(), 0);
        // Full: a fifth site is counted as overflow, the four keep counting.
        s.add(0x50);
        s.add(0x50);
        s.add(0x30);
        assert_eq!(s.overflow(), 2);
        assert_eq!(s.sorted()[2], (0x30, 2));
    }

    #[test]
    fn only_title_stores_into_a_range_count() {
        let page = 0x1000;
        let image = (0x1_4000_0000, 0x1_5000_0000);
        let ranges = [(0x10_0100, 0x10_0200), (0x20_0000, 0x20_2000)];
        let title = 0x1_4000_1234;
        // In a range, from the title: counted, its page opened.
        assert_eq!(
            classify(0x10_0180, title, ranges, image, page),
            Fault::Count {
                page: 0x10_0000,
                site: 0x1234
            }
        );
        // The same page outside the range, or a host instruction: opened only.
        assert_eq!(
            classify(0x10_0080, title, ranges, image, page),
            Fault::Open { page: 0x10_0000 }
        );
        assert_eq!(
            classify(0x10_0180, 0x7000_0000, ranges, image, page),
            Fault::Open { page: 0x10_0000 }
        );
        // A range's last page, and pages no range touches.
        assert_eq!(
            classify(0x20_1ff8, title, ranges, image, page),
            Fault::Count {
                page: 0x20_1000,
                site: 0x1234
            }
        );
        assert_eq!(
            classify(0x20_2000, title, ranges, image, page),
            Fault::NotOurs
        );
        assert_eq!(
            classify(0x10_1000, title, ranges, image, page),
            Fault::NotOurs
        );
        assert_eq!(classify(0x10_0180, title, [], image, page), Fault::NotOurs);
    }

    /// An update moves the watch from page 0x10_0000 to 0x30_0000. Until the old page is opened,
    /// a store into it must still be the watch's: classified against the new table alone it was
    /// not (and became a title exception); against both tables, as the handler does, it is.
    #[test]
    fn a_store_into_the_old_tables_page_during_an_update_is_the_watchs() {
        let page = 0x1000;
        let image = (0x1_4000_0000, 0x1_5000_0000);
        let (old, new) = ([(0x10_0100, 0x10_0200)], [(0x30_0000, 0x30_0040)]);
        let title = 0x1_4000_0010;
        assert_eq!(classify(0x10_0180, title, new, image, page), Fault::NotOurs);
        let both = new.iter().chain(&old).copied();
        assert_eq!(
            classify(0x10_0180, title, both, image, page),
            Fault::Count {
                page: 0x10_0000,
                site: 0x10
            }
        );
    }

    #[test]
    fn a_table_being_written_is_not_read() {
        let t = Table::new();
        let mut out = [(0, 0); RANGES];
        t.write(&[(1, 2), (3, 4)]);
        assert_eq!(t.read(&mut out), Some(2));
        assert_eq!(out[..2], [(1, 2), (3, 4)]);
        // Mid-write (odd sequence): skipped, whatever its words hold.
        t.seq.fetch_add(1, Ordering::Relaxed);
        assert_eq!(t.read(&mut out), None);
        t.seq.fetch_add(1, Ordering::Relaxed);
        assert_eq!(t.read(&mut out), Some(2));
    }

    /// A handler slowed down across two updates finds each table being written in turn (#148).
    /// Here both are mid-write when it reads, and the one in use is finished a moment later: the
    /// handler must wait for it, not take the fault for someone else's.
    #[test]
    fn a_handler_that_finds_both_tables_being_written_reads_again() {
        let tables = [Table::new(), Table::new()];
        let current = AtomicUsize::new(0);
        tables[0].write(&[(0x10_0000, 0x10_0040)]);
        tables[1].write(&[(0x20_0000, 0x20_0040)]);
        tables[0].seq.fetch_add(1, Ordering::Relaxed);
        tables[1].seq.fetch_add(1, Ordering::Relaxed);
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(20));
                tables[0].seq.fetch_add(1, Ordering::Release);
            });
            let (mut a, mut b) = ([(0, 0); RANGES], [(0, 0); RANGES]);
            let (na, nb) = read_both(&tables, &current, &mut a, &mut b);
            assert_eq!(a[..na], [(0x10_0000, 0x10_0040)]);
            assert_eq!(nb, 0, "the other table is still being written");
        });
    }

    #[test]
    fn heap_pages_arm_fault_rearm_and_concurrent_stores() {
        let page = crate::mem::page_size();
        // Allocate 6 pages via aligned Vec so at least 4 interior pages exist.
        let mut buf = vec![0u8; page * 6];
        let start = buf.as_mut_ptr() as usize;
        let len = buf.len();
        let watch = HeapPages::register(start, len).expect("must have interior pages");
        assert!(watch.num_pages() >= 4);
        assert_eq!(watch.base() % page, 0);
        assert!(watch.base() >= start);
        assert!(watch.base() + watch.num_pages() * page <= start + len);

        // Freshly registered pages start dirty and unarmed.
        for p in 0..watch.num_pages() {
            assert!(watch.is_dirty(p));
            assert!(!watch.is_armed(p));
        }

        // Arm all pages: dirty clears, armed sets.
        assert!(watch.arm_range(0, watch.num_pages()));
        for p in 0..watch.num_pages() {
            assert!(!watch.is_dirty(p));
            assert!(watch.is_armed(p));
        }

        // Read from armed page does NOT fault or mark dirty.
        let p1_addr = watch.base() + page;
        // SAFETY: interior page inside `buf`.
        assert_eq!(unsafe { *(p1_addr as *const u8) }, 0);
        assert!(!watch.is_dirty(1));

        // Write to page 1 faults -> marks dirty, reopens page 1 only, store succeeds!
        // SAFETY: interior page inside `buf`.
        unsafe { *(p1_addr as *mut u64) = 0xDEAD_BEEF_CAFE_BABEu64 };
        assert!(watch.is_dirty(1), "write to armed page must mark dirty");
        assert!(!watch.is_dirty(0), "untouched page 0 must stay clean");
        assert!(!watch.is_dirty(2), "untouched page 2 must stay clean");
        // SAFETY: interior page inside `buf`.
        assert_eq!(unsafe { *(p1_addr as *const u64) }, 0xDEAD_BEEF_CAFE_BABEu64);

        // Reclaim faulted page 1 and re-arm it; next write must fault again.
        assert!(watch.reclaim_faulted(1));
        assert!(!watch.is_armed(1));
        assert!(watch.arm_range(1, 1));
        assert!(!watch.is_dirty(1));
        assert!(watch.is_armed(1));
        // SAFETY: interior page inside `buf`.
        unsafe { *(p1_addr as *mut u64) = 0x1122_3344_5566_7788u64 };
        assert!(watch.is_dirty(1));
        // SAFETY: interior page inside `buf`.
        assert_eq!(unsafe { *(p1_addr as *const u64) }, 0x1122_3344_5566_7788u64);

        // Concurrent multi-threaded writes into the same armed page 2 all succeed cleanly.
        let p2_addr = watch.base() + 2 * page;
        assert!(!watch.is_dirty(2));
        std::thread::scope(|s| {
            for t in 0..4usize {
                s.spawn(move || {
                    for i in 0..64usize {
                        let ptr = (p2_addr + (t * 64 + i) * 8) as *mut u64;
                        // SAFETY: disjoint 8-byte slots inside page 2 of `buf`.
                        unsafe { ptr.write_volatile(((t as u64) << 32) | i as u64) };
                    }
                });
            }
        });
        assert!(watch.is_dirty(2));
        for t in 0..4usize {
            for i in 0..64usize {
                let ptr = (p2_addr + (t * 64 + i) * 8) as *const u64;
                // SAFETY: inside page 2 of `buf`.
                assert_eq!(unsafe { ptr.read_volatile() }, ((t as u64) << 32) | i as u64);
            }
        }

        // Drop restores RW on all remaining armed pages (e.g. page 0 and page 3).
        let p0_addr = watch.base();
        let p3_addr = watch.base() + 3 * page;
        drop(watch);
        // SAFETY: inside `buf`; pages must be RW after drop.
        unsafe {
            *(p0_addr as *mut u64) = 0xAAAA;
            *(p3_addr as *mut u64) = 0xBBBB;
        }
        // SAFETY: `p0_addr` and `p3_addr` are interior pages inside `buf`.
        assert_eq!(unsafe { *(p0_addr as *const u64) }, 0xAAAA);
        // SAFETY: `p3_addr` is an interior page inside `buf`.
        assert_eq!(unsafe { *(p3_addr as *const u64) }, 0xBBBB);
    }

    #[test]
    fn heap_pages_subpage_range_returns_none() {
        let mut small = [0u8; 256];
        assert!(HeapPages::register(small.as_mut_ptr() as usize, small.len()).is_none());
    }
}
