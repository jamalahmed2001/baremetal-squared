//! `xmem.dll`'s physical pages, over `victory-platform`'s [`PagePool`]; on
//! Windows and on macOS.
//!
//! On the console a title allocates 64 KiB physical pages and maps them into
//! its own reservations, at more than one address if it likes. Here each
//! allocation is one pool, its pages are 64 KiB slices of it, and a mapping
//! is a view of consecutive slices in place of what the title's reservation
//! holds there:
//!
//! * macOS: the pool is one Mach memory entry, mapped at title addresses
//!   with `mach_vm_map` (one call for a run, however many pages), and once,
//!   for good, at [`PoolInfo::base`], where our own writes (DirectStorage)
//!   go and a GPU backend wraps the pool as one buffer. Nothing is ever a
//!   placeholder; an unmapped title page is no access.
//! * Windows (and Wine): the pool is a section, and a mapping is one view
//!   of a run of consecutive slices in place of a placeholder, which is what
//!   the title's reservation of 64 KiB pages is.
//!
//! The GPU side hears of mappings and pools through an [`Observer`] (on
//! Windows it is also told through `victory_gpu`'s change tracking, as
//! before).
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap, hash_map::Entry};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use victory_platform::mem::{self, PagePool, Protect, Window};

#[cfg(windows)]
use super::xmem::{commit_refused, on_wine};

pub(super) const PAGE: usize = 64 << 10;

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: Grand Theft Auto VI keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// What a GPU backend needs to know of a pool: where the whole of it is
/// mapped, for good while the pool lives, and what stands behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolInfo {
    /// A number for the pool, never reused.
    pub id: usize,
    /// The pool's own mapping of all of it, read-write, 16 KiB aligned, which
    /// is never moved, protected or unmapped until [`Observer::pool_released`]
    /// (0 on Windows when the host would not map it).
    pub base: usize,
    pub len: usize,
    /// macOS: the Mach memory entry (a send right the pool owns), which
    /// `mach_vm_map` can map elsewhere too.
    pub memory_entry: Option<u32>,
}

/// Told, synchronously and with the title's page table locked (so it must
/// not call back into `xmem`), of what happens to pools and their mappings.
/// The GPU layer keeps its `title page -> (pool buffer, offset)` table from
/// these (what `title_memory_remapped` is on Windows).
pub trait Observer: Send + Sync {
    /// A pool was allocated (`XMemAllocatePhysicalPages`), before any page of
    /// it is handed out.
    fn pool_created(&self, _pool: &PoolInfo) {}
    /// Every page of the pool is freed and unmapped. Under `VICTORY_POOL_RELEASE_HOLD` the pool's
    /// own mapping stays live through this call when [`Self::holds_released_pools`] until
    /// [`let_go_of_pool`].
    fn pool_released(&self, _pool: &PoolInfo) {}
    /// `[at, at + len)` of title memory now shows `[offset, offset + len)` of
    /// the pool (what it showed before is gone, see `unmapped`), before the
    /// title can use the address.
    fn mapped(&self, _at: usize, _len: usize, _pool: &PoolInfo, _offset: usize) {}
    /// `[at, at + len)` of title memory shows no pool any more.
    fn unmapped(&self, _at: usize, _len: usize) {}
    /// After [`Self::unmapped`], wait until direct mapped readers of `[at, at + len)` drop so
    /// the physical unmap cannot fault a concurrent host memcpy. Default: no-op.
    fn wait_mapped_readers(&self, _at: usize, _len: usize) {}
    /// Whether a released pool's own mapping stays until [`let_go_of_pool`] is called with its
    /// id, rather than going when [`Self::pool_released`] returns: for a GPU backend whose queued
    /// work may still reach the pool through a buffer over that mapping.
    fn holds_released_pools(&self) -> bool {
        false
    }
}

/// Released pools whose own mapping an observer holds ([`Observer::holds_released_pools`]).
static HELD: Mutex<BTreeMap<usize, PagePool>> = Mutex::new(BTreeMap::new());

#[cfg(target_os = "macos")]
static HELD_METAL: Mutex<BTreeMap<usize, std::sync::Arc<victory_gpu::MetalPhysicalHeap>>> =
    Mutex::new(BTreeMap::new());

/// Unmaps the own mapping of released pool `id`, which the observer held until now
/// ([`Observer::holds_released_pools`]). Nothing for a pool not held.
pub fn let_go_of_pool(id: usize) {
    let gone = HELD.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    drop(gone);
    #[cfg(target_os = "macos")]
    {
        let gone = HELD_METAL.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        drop(gone);
    }
}

/// Released pools whose mapping is still held, and their bytes.
pub fn held_pools() -> (usize, usize) {
    let held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let mut n = held.len();
    let mut bytes: usize = held.values().map(PagePool::len).sum();
    #[cfg(target_os = "macos")]
    {
        let metal = HELD_METAL.lock().unwrap_or_else(|e| e.into_inner());
        n += metal.len();
        bytes += metal.values().map(|m| m.len()).sum::<usize>();
    }
    (n, bytes)
}

static OBSERVER: Mutex<Option<Arc<dyn Observer>>> = Mutex::new(None);

/// Sets who hears of pools and mappings (`None`: nobody), returning who did.
pub fn set_observer(observer: Option<Arc<dyn Observer>>) -> Option<Arc<dyn Observer>> {
    std::mem::replace(
        &mut *OBSERVER.lock().unwrap_or_else(|e| e.into_inner()),
        observer,
    )
}

fn observer() -> Option<Arc<dyn Observer>> {
    OBSERVER.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The pools that exist.
static POOLS: Mutex<BTreeMap<usize, PoolInfo>> = Mutex::new(BTreeMap::new());

/// Every pool that exists now, oldest first: a backend that starts late
/// wraps these, then hears of the rest.
pub fn pools() -> Vec<PoolInfo> {
    POOLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .copied()
        .collect()
}

/// One allocation of physical pages.
struct Pool {
    /// Given up in `drop`, or handed to [`HELD`]. Absent when [`metal`] backs the section.
    pool: Option<std::mem::ManuallyDrop<PagePool>>,
    /// Johnny shared-MTLBuffer backing (`VICTORY_METAL_PHYSICAL_HEAPS`).
    #[cfg(target_os = "macos")]
    metal: Option<std::sync::Arc<victory_gpu::MetalPhysicalHeap>>,
    info: PoolInfo,
    /// Who allocated it (`VICTORY_TRACE_OWNERS`).
    owner: Option<Owner>,
    /// Committed `XMemVirtualAlloc` memory ([`back_with_pool`]): no page numbers reach it.
    #[cfg(target_os = "macos")]
    backs: bool,
}

impl Pool {
    fn new(size: usize) -> std::io::Result<Pool> {
        static IDS: AtomicUsize = AtomicUsize::new(1);
        let id = IDS.fetch_add(1, Ordering::Relaxed);
        #[cfg(target_os = "macos")]
        if victory_gpu::metal_physical_heaps() {
            let metal = victory_gpu::MetalPhysicalHeap::new(size).ok_or_else(|| {
                std::io::Error::other("MetalPhysicalHeap::new refused the section size")
            })?;
            let metal = std::sync::Arc::new(metal);
            let info = PoolInfo {
                id,
                base: metal.cpu_address(),
                len: metal.len(),
                memory_entry: None,
            };
            POOLS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(info.id, info);
            if let Some(observer) = observer() {
                observer.pool_created(&info);
            }
            return Ok(Pool {
                pool: None,
                metal: Some(metal),
                info,
                owner: tracing_owners().then(Owner::now),
                backs: false,
            });
        }
        // Pages are committed when first mapped or written (`commit`) where
        // the host can be asked to (Grand Theft Auto VI asks for 6.1 GiB at
        // once, which a busy Windows host often cannot commit: error 1450).
        // Under Wine a committed section is a sparse file, free until
        // touched, and committing a reserved one page by page costs a
        // wineserver request each that scans every range committed so far:
        // it is committed whole there. On macOS pages are committed when
        // first touched whichever way.
        #[cfg(windows)]
        let pool = (if on_wine() {
            PagePool::new(size)
        } else {
            PagePool::new_lazy(size)
        })?;
        #[cfg(not(windows))]
        let pool = PagePool::new(size)?;
        let info = PoolInfo {
            id,
            base: pool.base().map_or(0, |b| b as usize),
            len: pool.len(),
            #[cfg(target_os = "macos")]
            memory_entry: Some(pool.memory_entry()),
            #[cfg(not(target_os = "macos"))]
            memory_entry: None,
        };
        POOLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(info.id, info);
        if let Some(observer) = observer() {
            observer.pool_created(&info);
        }
        Ok(Pool {
            pool: Some(std::mem::ManuallyDrop::new(pool)),
            #[cfg(target_os = "macos")]
            metal: None,
            info,
            owner: tracing_owners().then(Owner::now),
            #[cfg(target_os = "macos")]
            backs: false,
        })
    }

    fn window(&self, offset: usize, len: usize) -> std::io::Result<Window> {
        #[cfg(target_os = "macos")]
        if let Some(metal) = &self.metal {
            if offset.checked_add(len).is_none_or(|end| end > metal.len()) {
                return Err(std::io::Error::other("range outside the metal physical heap"));
            }
            return Ok(Window::from_address(metal.cpu_address() + offset));
        }
        self.pool
            .as_ref()
            .ok_or_else(|| std::io::Error::other("pool has no page backing"))?
            .window(offset, len)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        POOLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.info.id);
        let hold_first = pool_release_hold();
        let obs = observer();
        let will_hold = obs.as_ref().is_some_and(|o| o.holds_released_pools());
        if hold_first && will_hold {
            // Insert into HELD before notify so an immediate let_go_of_pool in the callback finds it
            // (baremetal `ad3d5c799`).
            #[cfg(target_os = "macos")]
            if let Some(metal) = self.metal.take() {
                HELD_METAL
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(self.info.id, metal);
            }
            if let Some(mut slot) = self.pool.take() {
                // SAFETY: `pool` is not used after this.
                let pool = unsafe { std::mem::ManuallyDrop::take(&mut slot) };
                HELD.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(self.info.id, pool);
            }
            if let Some(observer) = obs {
                observer.pool_released(&self.info);
            }
            return;
        }
        let mut held = false;
        if let Some(observer) = obs {
            observer.pool_released(&self.info);
            held = observer.holds_released_pools();
        }
        #[cfg(target_os = "macos")]
        if let Some(metal) = self.metal.take() {
            if held {
                HELD_METAL
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(self.info.id, metal);
            }
        }
        if let Some(mut slot) = self.pool.take() {
            // SAFETY: `pool` is not used after this.
            let pool = unsafe { std::mem::ManuallyDrop::take(&mut slot) };
            if held {
                HELD.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(self.info.id, pool);
            }
        }
    }
}

fn pool_release_hold() -> bool {
    #[cfg(test)]
    if let Some(force) = test_pool_release_hold() {
        return force;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_POOL_RELEASE_HOLD").as_deref() {
        Ok("1") | Ok("check") => true,
        _ => false,
    })
}

#[cfg(test)]
fn test_pool_release_hold() -> Option<bool> {
    match TEST_POOL_RELEASE_HOLD.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

#[cfg(test)]
static TEST_POOL_RELEASE_HOLD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Where a page lives, or what a view starts with: a pool and a page index
/// in it.
#[derive(Clone)]
struct Slice {
    pool: Arc<Pool>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Freed page numbers no view shows, given again lowest first: numbers stay as low as the
    /// pages live at once allow (the title keeps them in 25 bits, [`FRAMES`]).
    free: BTreeSet<usize>,
    /// Freed page numbers a view still shows, by the key of their slice in `shown`: free once
    /// the last view showing it goes (`unmap`).
    pinned: HashMap<(usize, usize), usize>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Where each slice (pool, page index) is mapped: the addresses of
    /// its page in every view showing it (the GPU side's change tracking
    /// follows writes through one view to the others, `aliases`).
    shown: HashMap<(usize, usize), Addresses>,
    /// Who made each view, by address (`VICTORY_TRACE_OWNERS` only).
    owners: BTreeMap<usize, Owner>,
}

enum Addresses {
    One(usize),
    Two([usize; 2]),
    // shortcut: three or more mappings use a Vec, use shared storage if that becomes common.
    Many(Vec<usize>),
}

impl Addresses {
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::One(at) => std::slice::from_ref(at),
            Self::Two(addresses) => addresses,
            Self::Many(addresses) => addresses,
        }
    }

    fn push(&mut self, at: usize) {
        match self {
            Self::One(first) => *self = Self::Two([*first, at]),
            Self::Two([first, second]) => *self = Self::Many(vec![*first, *second, at]),
            Self::Many(addresses) => addresses.push(at),
        }
    }

    /// Returns whether this was the last address.
    fn remove(&mut self, at: usize) -> bool {
        match self {
            Self::One(first) => *first == at,
            Self::Two([first, second]) => {
                if *first == at {
                    *self = Self::One(*second);
                } else if *second == at {
                    *self = Self::One(*first);
                }
                false
            }
            Self::Many(addresses) => {
                addresses.retain(|&shown| shown != at);
                addresses.is_empty()
            }
        }
    }
}

impl Physical {
    /// Numbers the first `n` pages of `pool`: freed numbers first, then new ones.
    fn number(&mut self, pool: &Arc<Pool>, n: usize) -> Vec<usize> {
        (0..n)
            .map(|index| {
                let number = self.free.pop_first().unwrap_or_else(|| {
                    self.next_page += FRAMES;
                    self.next_page - FRAMES
                });
                let pool = pool.clone();
                self.pages.insert(number, Slice { pool, index });
                number
            })
            .collect()
    }

    /// Forgets page `number`; the number is free once no view shows the page.
    fn free_number(&mut self, number: usize) {
        if let Some(slice) = self.pages.remove(&number) {
            if self.shown.contains_key(&slice.key(0)) {
                self.pinned.insert(slice.key(0), number);
            } else {
                self.free.insert(number);
            }
        }
    }
}

impl Slice {
    /// The key of page `k` of the slices from this one on in `shown`.
    fn key(&self, k: usize) -> (usize, usize) {
        (Arc::as_ptr(&self.pool) as usize, self.index + k)
    }
}

/// Every address of a title view showing a page that title memory at
/// `[at, at + len)` shows, except the page's own address: pushed to `out`
/// as (page address, other address). The GPU side's change tracking
/// (`victory_gpu::watch`) marks writes there too.
pub fn aliases(at: usize, len: usize, out: &mut Vec<(usize, usize)>) {
    if len == 0 {
        return;
    }
    let physical = physical();
    let end = at.saturating_add(len);
    let first = physical
        .views
        .range(..at)
        .next_back()
        .filter(|(base, (size, _))| *base + size > at);
    for (&base, (size, slice)) in first.into_iter().chain(physical.views.range(at..end)) {
        let (from, to) = (at.max(base), end.min(base + size));
        for page in (from / PAGE..to.div_ceil(PAGE)).map(|p| p * PAGE) {
            let k = (page - base) / PAGE;
            if let Some(addresses) = physical.shown.get(&slice.key(k)) {
                out.extend(
                    addresses
                        .as_slice()
                        .iter()
                        .copied()
                        .filter(|&a| a != page)
                        .map(|a| (page, a)),
                );
            }
        }
    }
}

/// The addresses of title views showing `pages` (page numbers): writes into
/// them through our own views must be reported there.
fn shown_at(pages: &[usize]) -> Vec<usize> {
    let physical = physical();
    pages
        .iter()
        .filter_map(|p| physical.pages.get(p))
        .filter_map(|slice| physical.shown.get(&slice.key(0)).map(Addresses::as_slice))
        .flatten()
        .copied()
        .collect()
}

/// Reports writes into physical pages through our own views at every title
/// view showing them (DirectStorage's page destinations).
fn report_written(shown: &[usize]) {
    for &page in shown {
        #[cfg(test)]
        tests::REPORTED.with(|r| r.borrow_mut().push(page));
        #[cfg(windows)]
        drop(victory_gpu::kernel_will_write(page, PAGE));
        #[cfg(not(windows))]
        let _ = page; // the GPU reads title memory itself
    }
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

fn physical() -> MutexGuard<'static, Physical> {
    ensure_may_zero_checker();
    // shortcut: fixed-address VM changes and observer updates share this lock, use range locks if
    // unrelated concurrent mappings contend. Readers must not see stale mappings after a change.
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn ensure_may_zero_checker() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        victory_platform::mem_strict::set_may_zero_checker(may_zero_checker);
    });
}

/// True when zeroing `[addr, addr+len)` cannot corrupt another live title mapping of the same
/// pool pages (MEM_STRICT / decommit share this rule — s151/s175).
unsafe fn may_zero_checker(addr: *mut u8, len: usize) -> bool {
    let physical = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    range_may_zero_with(&physical, addr as usize, len)
}

fn range_may_zero_with(physical: &Physical, addr: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let end = match addr.checked_add(len) {
        Some(e) => e,
        None => return false,
    };
    let first = physical
        .views
        .range(..addr)
        .next_back()
        .filter(|(at, (size, _))| *at + *size > addr);
    for (&at, (size, slice)) in first.into_iter().chain(physical.views.range(addr..end)) {
        let from = at.max(addr);
        let to = (at + size).min(end);
        if from >= to {
            continue;
        }
        // Only pool-backed alone pages may be zeroed (matches prior decommit alone guard).
        if !slice.pool.backs {
            return false;
        }
        for k in (from - at) / PAGE..(to - at).div_ceil(PAGE) {
            match physical.shown.get(&slice.key(k)) {
                Some(a) if a.as_slice().len() == 1 => {}
                _ => return false,
            }
        }
    }
    true
}

// `VICTORY_TRACE_OWNERS=1` (docs/native-host.md, "Bring-up diagnostics"): who made the views,
// pools and regions that come to share pages, logged when they do (#15).

/// Whether owners are kept and conflicts logged: the switch, and always in this crate's tests.
pub(crate) fn tracing_owners() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_TRACE_OWNERS").is_some());
    cfg!(test) || *ON
}

thread_local! {
    /// The outermost public call this thread is in, for [`Owner::now`].
    static CALL: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
}

/// Names the public call owners made on this thread come from, while it lives.
pub(crate) struct Entered(bool);

/// Enters `call` (an outer call keeps its name).
pub(crate) fn enter(call: &'static str) -> Entered {
    Entered(
        tracing_owners()
            && CALL.with(|c| {
                let outermost = c.get().is_empty();
                if outermost {
                    c.set(call);
                }
                outermost
            }),
    )
}

impl Drop for Entered {
    fn drop(&mut self) {
        if self.0 {
            CALL.with(|c| c.set(""));
        }
    }
}

/// Who made a view, a pool or a region.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Owner {
    call: &'static str,
    /// Order of making, over all owners.
    seq: u64,
    /// The title's return address from the host call (0 if none).
    ret: usize,
}

impl Owner {
    pub(crate) fn now() -> Owner {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        Owner {
            call: CALL.with(std::cell::Cell::get),
            seq: SEQ.fetch_add(1, Ordering::Relaxed),
            ret: title_return(),
        }
    }
}

/// Where title code called the host call this thread is in, as the bridge left it.
fn title_return() -> usize {
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        use victory_loader::native::teb;
        // SAFETY: a word inside the calling thread's TEB block.
        unsafe {
            teb::current()
                .add(teb::OFF_IN_HOST_RET)
                .cast::<usize>()
                .read_volatile()
        }
    }
    #[cfg(not(all(target_os = "macos", target_arch = "x86_64")))]
    0
}

/// One side of a conflict: `[base, base + len)` (for pages: the first number and the count),
/// what holds it and who made that.
pub(crate) struct Held {
    pub(crate) what: &'static str,
    pub(crate) owner: Option<Owner>,
    pub(crate) base: usize,
    pub(crate) len: usize,
    /// [`PoolInfo::id`], 0 for none.
    pub(crate) pool: usize,
    pub(crate) index: usize,
}

impl Held {
    fn view(owner: Option<Owner>, base: usize, len: usize, slice: &Slice) -> Held {
        Held {
            what: "view",
            owner,
            base,
            len,
            pool: slice.pool.info.id,
            index: slice.index,
        }
    }
}

impl std::fmt::Display for Held {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} [{:#x}, +{:#x})", self.what, self.base, self.len)?;
        if self.pool != 0 {
            write!(f, " pool {} page {}", self.pool, self.index)?;
        }
        match self.owner {
            Some(o) => {
                write!(f, " made by {} #{}", if o.call.is_empty() { "?" } else { o.call }, o.seq)?;
                #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
                if let Some(image) = victory_loader::native::seh::unwind::image_base_of(o.ret) {
                    return write!(f, " from {image:#x}+{:#x}", o.ret - image);
                }
                write!(f, " from {:#x}", o.ret)
            }
            None if self.len == 0 => Ok(()),
            None => write!(f, " made before tracing"),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The conflicts this thread logged: case, and the pools of both sides.
    pub(crate) static TRIPS: std::cell::RefCell<Vec<(&'static str, usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The pool of a page (tests compare pools, not addresses other tests may reuse).
#[cfg(all(test, not(windows)))]
pub(crate) fn pool_of(page: usize) -> usize {
    physical().pages[&page].pool.info.id
}

/// Logs two owners that come to share pages.
pub(crate) fn conflict(case: &'static str, first: &Held, second: &Held) {
    #[cfg(test)]
    TRIPS.with(|t| t.borrow_mut().push((case, first.pool, second.pool)));
    tracing::warn!(case, %first, %second, "VICTORY_TRACE_OWNERS");
}

/// Host objects covering `at` for av-trace: physical views + VirtualAlloc regions (try-lock).
pub fn owners_covering(at: usize) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut checked: Vec<&str> = vec!["views"];

    match PHYSICAL.try_lock() {
        Ok(physical) => {
            if let Some((&base, &(size, ref slice))) = physical
                .views
                .range(..=at)
                .next_back()
                .filter(|(base, (size, _))| at < *base + size)
            {
                let held = Held::view(physical.owners.get(&base).copied(), base, size, slice);
                parts.push(held.to_string());
            }
        }
        Err(_) => parts.push("views=busy".into()),
    }

    #[cfg(target_os = "macos")]
    {
        checked.push("regions");
        if let Some(held) = crate::host_posix::region_covering(at) {
            parts.push(held.to_string());
        }
    }

    if parts.is_empty() {
        format!("owners=none-checked:{}", checked.join(","))
    } else {
        format!("owners=[{}]", parts.join("; "))
    }
}

/// `owners_covering` plus GPU describe (for `OWNERS_AT` / av-trace).
pub fn av_owners_line(at: u64) -> String {
    let mut s = owners_covering(at as usize);
    let gpu = victory_gpu::native::describe(at);
    let useful = gpu.as_ref().is_some_and(|g| {
        g.contains("in a pool")
            || (g.contains("buffer views over it") && !g.contains("0 buffer views"))
    });
    match (useful, gpu) {
        (true, Some(g)) if s.starts_with("owners=none-checked:") => {
            format!("owners=[gpu:{g}]")
        }
        (true, Some(g)) => {
            s.pop();
            format!("{s}; gpu:{g}]")
        }
        _ if s.starts_with("owners=none-checked:") => {
            s.push_str(",gpu");
            s
        }
        _ => s,
    }
}

/// The first view overlapping `[base, base + len)`.
fn overlapping(physical: &Physical, base: usize, len: usize) -> Option<(usize, usize, &Slice)> {
    let end = base.saturating_add(len);
    physical
        .views
        .range(..base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .or_else(|| physical.views.range(base..end).next())
        .map(|(&at, (size, slice))| (at, *size, slice))
}

/// The page number Grand Theft Auto VI rebuilds from `number` (21 bits of `number >> 4`, then
/// `<< 4`, see [`FRAMES`]) when that is another number.
fn number_kept(number: usize) -> Option<usize> {
    let kept = number & ((1 << 25) - 1);
    (kept != number).then_some(kept)
}

/// `VirtualFree` of `region` (`case` says how): logs the first view still in it.
#[cfg(target_os = "macos")]
pub(crate) fn freeing(case: &'static str, region: &Held) {
    let physical = physical();
    if let Some((at, size, slice)) = overlapping(&physical, region.base, region.len) {
        let view = Held::view(physical.owners.get(&at).copied(), at, size, slice);
        conflict(case, region, &view);
    }
}

/// A title mapping of `slice` at `[base, base + len)` outside every region `VirtualAlloc` or
/// `XMemVirtualAlloc` made: logs it and the nearest region below.
fn check_region(base: usize, len: usize, slice: &Slice) {
    #[cfg(target_os = "macos")]
    if tracing_owners()
        && let Err(near) = crate::host_posix::region_of(base, len)
    {
        let view = Held::view(Some(Owner::now()), base, len, slice);
        conflict("a mapping outside every region", &view, &near);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (base, len, slice);
}

/// Whether title pages may be mapped over `[base, base + len)`: a range in one region
/// `VirtualAlloc` or `XMemVirtualAlloc` made, or whose pages are each a view of ours or free.
/// macOS maps with `VM_FLAGS_OVERWRITE`, so anything else there (the host's heap, a library, a
/// thread's stack) would be replaced without a word; such a mapping is refused, logged once.
fn may_map(physical: &Physical, base: usize, len: usize) -> bool {
    #[cfg(target_os = "macos")]
    {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if crate::host_posix::region_of(base, len).is_ok() {
            return true;
        }
        let ours = |at: usize| {
            view_at(physical, at).is_some()
                || mem::next_region(at).is_none_or(|r| r.base >= at + PAGE)
        };
        if (base..base.saturating_add(len)).step_by(PAGE).all(ours) {
            return true;
        }
        if !LOGGED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                "refused to map physical pages over memory that is not the title's (logged once)"
            );
        }
        false
    }
    #[cfg(not(target_os = "macos"))]
    {
        // Windows maps only into a placeholder, and fails anywhere else.
        let _ = (physical, base, len);
        true
    }
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> i32 {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    let _call = enter("XMemAllocatePhysicalPages");
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    let pool = match Pool::new(size) {
        Ok(pool) => Arc::new(pool),
        Err(error) => {
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        }
    };
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    let mut physical = physical();
    let numbers = physical.number(&pool, n);
    if tracing_owners()
        && let Some((index, number, kept)) = numbers
            .iter()
            .enumerate()
            .find_map(|(i, &number)| number_kept(number).map(|kept| (i, number, kept)))
    {
        let new = Held {
            what: "page numbers",
            owner: pool.owner,
            base: number,
            len: n - index,
            pool: pool.info.id,
            index,
        };
        let old = physical.pages.get(&kept);
        let old = Held {
            what: "the page number kept",
            owner: old.and_then(|s| s.pool.owner),
            base: kept,
            len: 1,
            pool: old.map_or(0, |s| s.pool.info.id),
            index: old.map_or(0, |s| s.index),
        };
        conflict("a page number past 25 bits", &new, &old);
    }
    // SAFETY: the title passes room for `n` page numbers.
    unsafe { pages.copy_from_nonoverlapping(numbers.as_ptr(), n) };
    1
}

/// How many of `pages` are no allocated page (diagnostics: a DirectStorage
/// destination that could not be written).
pub fn unknown_pages(pages: &[usize]) -> usize {
    let physical = physical();
    pages
        .iter()
        .filter(|p| !physical.pages.contains_key(p))
        .count()
}

/// Pages still mapped stay readable through their views until unmapped, and their numbers
/// are given again only then.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> i32 {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        physical.free_number(unsafe { *pages.add(i) });
    }
    1
}

/// Backs the reserved `[base, base + len)` (a multiple of the page size) with
/// a pool of its own, as committed `XMemVirtualAlloc` memory is on the
/// console: physical pages the GPU reaches, here through the pool table.
/// macOS: the GPU backend resolves title addresses by pool only.
#[cfg(not(windows))]
pub(super) fn back_with_pool(base: usize, len: usize) -> bool {
    let Ok(mut pool) = Pool::new(len) else {
        return false;
    };
    #[cfg(target_os = "macos")]
    {
        pool.backs = true;
    }
    let slice = Slice {
        pool: Arc::new(pool),
        index: 0,
    };
    map(&mut physical(), base, len, slice)
}

/// Backs the parts of `[base, base + len)` (inside a reservation, page
/// aligned) that no view shows and nothing has committed yet with pools of
/// their own, as [`back_with_pool`] does for a whole reservation: memory the
/// title reserves first and commits later is GPU memory too. Parts already
/// committed otherwise are left as they are. False if a part could not be
/// backed (it is then committed plainly by the caller).
#[cfg(not(windows))]
pub(super) fn back_uncovered_with_pools(base: usize, len: usize) -> bool {
    let mut physical = physical();
    let end = base + len;
    let mut at = base;
    let mut all = true;
    while at < end {
        // A view showing `at`: skip it.
        if let Some((v, vlen)) = physical.views.range(..=at).next_back().map(|(&v, (l, _))| (v, *l))
            && at < v + vlen
        {
            at = v + vlen;
            continue;
        }
        let next = physical.views.range(at + 1..end).next().map_or(end, |(&v, _)| v);
        // Committed by other means already (a plain commit): leave it.
        let region = mem::query(at);
        if let Some(r) = region.as_ref().filter(|r| r.protect != mem::Protect::NO_ACCESS) {
            at = (r.base + r.len).min(next).max(at + mem::page_size());
            continue;
        }
        let run_end = region.map_or(next, |r| (r.base + r.len).min(next)).max(at + mem::page_size()).min(end);
        let run = run_end - at;
        let backed = Pool::new(run).ok().is_some_and(|pool| {
            let slice = Slice {
                pool: Arc::new(pool),
                index: 0,
            };
            map(&mut physical, at, run, slice)
        });
        all &= backed;
        at = run_end;
    }
    all
}

/// Gives back what [`back_with_pool`] mapped, before the range is released.
#[cfg(not(windows))]
pub(super) fn release_pool_backing(base: usize, len: usize) {
    let detach = {
        let mut physical = physical();
        unmap(&mut physical, base, len)
    };
    finish_unmap_detach(detach);
}

/// Sub-ranges of `[base, end)` (both multiples of `PAGE`) where no physical-page
/// view is mapped yet.
#[cfg(not(windows))]
pub(super) fn unbacked_ranges(base: usize, end: usize) -> Vec<(usize, usize)> {
    let physical = physical();
    let mut gaps = Vec::new();
    let mut cur = base;
    let first = physical
        .views
        .range(..base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base);
    for (&at, &(size, _)) in first.into_iter().chain(physical.views.range(base..end)) {
        if cur < at {
            gaps.push((cur, at.min(end)));
        }
        cur = cur.max(at + size);
        if cur >= end {
            return gaps;
        }
    }
    if cur < end {
        gaps.push((cur, end));
    }
    gaps
}

/// `VirtualFree(MEM_DECOMMIT)` of `[base, base + len)`: the physical-page views there stay, so the
/// GPU's pool table and the aliases keep showing what the title address shows, and are made no
/// access; the rest of the range is decommitted. Decommitting over the views put anonymous pages
/// in their place while the pool stayed in the books (issue #15).
///
/// Windows only promises that a page committed again reads zeros. A page is zeroed only if it is
/// `XMemVirtualAlloc`'s pool backing and no other address shows it, so only this address could
/// read it again. Other pages keep their bytes: a page shown elsewhere (aliases, `map_alias`) is
/// still read there, and pages `XMemAllocatePhysicalPages` made outlive their mappings, since
/// the title may map them again. Guess: the console keeps those pages' contents too; what it does
/// is unknown, and `VICTORY_TRACE_OWNERS` names such a decommit.
#[cfg(target_os = "macos")]
pub(crate) fn decommit(base: usize, len: usize) -> bool {
    let decommit = |at: usize, len| {
        // SAFETY: the title decommits inside its own reservation.
        len == 0 || unsafe { mem::decommit(at as *mut u8, len) }.is_ok()
    };
    let physical = physical();
    let end = base + len;
    let first = physical
        .views
        .range(..base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base);
    let (mut done, mut ok) = (base, true);
    for (&at, (size, slice)) in first.into_iter().chain(physical.views.range(base..end)) {
        let (from, to) = (at.max(base), (at + size).min(end));
        ok &= decommit(done, from - done);
        done = to;
        // SAFETY: a view in the title's own reservation, which it gives up.
        if unsafe { mem::protect(from as *mut u8, to - from, Protect::READ_WRITE) }.is_err() {
            ok = false;
            continue;
        }
        // Zero alone pool pages only — same `range_may_zero_with` as MEM_STRICT fresh commit (s175).
        for k in (from - at) / PAGE..(to - at).div_ceil(PAGE) {
            let (a, b) = ((at + k * PAGE).max(from), (at + (k + 1) * PAGE).min(to));
            if range_may_zero_with(&physical, a, b - a) {
                // SAFETY: read-write just above; alone in `shown`.
                unsafe { std::ptr::write_bytes(a as *mut u8, 0, b - a) };
            }
        }
        // SAFETY: as above.
        ok &= unsafe { mem::protect(from as *mut u8, to - from, Protect::NO_ACCESS) }.is_ok();
    }
    ok && decommit(done, end - done)
}

/// The pool a physical-page view shows at `at`, if any (its id: a new pool never has an old one's).
#[cfg(all(test, not(windows)))]
pub(crate) fn pool_shown_at(at: usize) -> Option<usize> {
    let physical = physical();
    let (&base, (len, slice)) = physical.views.range(..=at).next_back()?;
    (at < base + len).then_some(slice.pool.info.id)
}

/// Consecutive slices of one pool, committed and writable: through the
/// pool's own mapping of all of it, or a view of their own if the host would
/// not map all of it.
struct View {
    window: Window,
    len: usize,
    /// Keeps the pool, and with it the mapping, while this lives.
    _pool: Arc<Pool>,
}

impl View {
    /// `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        let (offset, len) = (slice.index * PAGE, n * PAGE);
        let pool = slice.pool.clone();
        let window = pool.window(offset, len).ok()?;
        let view = View {
            window,
            len,
            _pool: pool,
        };
        commit(view.at(), len).then_some(view)
    }

    fn at(&self) -> usize {
        self.window.as_mut_ptr() as usize
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at() as *mut u8, self.len) }
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one pool: each run's first
/// slice and its length in pages. One look at the page table, which the
/// title's own mapping calls share with every DirectStorage worker. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let physical = physical();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let slice = physical.pages.get(page)?;
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.pool, &slice.pool) && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// Through each pool's own mapping ([`View`]), one run of consecutive
/// pages at a time. False if a page is unknown or the host fails.
pub fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let Some(mut view) = View::map(slice, *n) else {
            return false;
        };
        let k = (n * PAGE - within).min(data.len() - done);
        view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        (within, done) = (0, done + k);
    }
    // Where the pages show once written (see `PageWindow`).
    report_written(&shown_at(
        pages
            .get(offset / PAGE..(offset + data.len()).div_ceil(PAGE))
            .unwrap_or(&[]),
    ));
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub struct PageWindow {
    view: View,
    within: usize,
    len: usize,
    /// The pages (page numbers) the bytes reach: the title views showing
    /// them when the window is done are told. Looked up then, not when the
    /// window opens: a decode takes milliseconds, and the title may map a
    /// page at another address meanwhile (its GPU heap); a copy that took
    /// the page there before the bytes landed would never hear of them. An
    /// address that stops showing a page meanwhile was told by the unmap.
    pages: Vec<usize>,
}

impl Drop for PageWindow {
    fn drop(&mut self) {
        report_written(&shown_at(&self.pages));
    }
}

impl PageWindow {
    pub fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        &mut self.view.bytes()[within..within + len]
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    Some(PageWindow {
        view: View::map(slice, *n)?,
        within: offset % PAGE,
        len,
        pages: pages
            .get(offset / PAGE..(offset + len).div_ceil(PAGE))
            .unwrap_or(&[])
            .to_vec(),
    })
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let _call = enter("XMemMapPhysicalPages");
    let base = address as usize;
    // A title reserves 64 KiB pages on 64 KiB boundaries (Windows insists).
    if !base.is_multiple_of(PAGE) {
        return std::ptr::null_mut();
    }
    let mut physical = physical();
    if !pages.is_null() {
        // SAFETY: the title passes `n` page numbers.
        let pages = unsafe { std::slice::from_raw_parts(pages, n) };
        if pages.iter().zip((base..).step_by(PAGE)).all(|(page, at)| {
            physical
                .pages
                .get(page)
                .is_some_and(|slice| shows(&physical, at, slice))
        }) {
            return address;
        }
        if !may_map(&physical, base, n * PAGE) {
            return std::ptr::null_mut();
        }
    }
    let detach = unmap(&mut physical, base, n * PAGE);
    drop(physical);
    finish_unmap_detach(detach);
    let mut physical = self::physical();
    if pages.is_null() {
        return address;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut i = 0;
    while i < n {
        let Some(first) = physical.pages.get(&pages[i]).cloned() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one pool.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.pages.get(page).is_some_and(|s| {
                    Arc::ptr_eq(&s.pool, &first.pool) && s.index == first.index + k
                })
            })
            .count();
        check_region(base + i * PAGE, run * PAGE, &first);
        if !map(&mut physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (Grand Theft Auto VI passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> i32 {
    if addresses.is_null() {
        return 0;
    }
    let _call = enter("XMemMapPhysicalPagesScatter");
    let mut i = 0;
    while i < n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` page numbers.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        // shortcut: keep Windows scatter views separate, batch if the destination is known to
        // be one placeholder. Even contiguous addresses can be separate placeholders today.
        #[cfg(target_os = "macos")]
        if !address.is_null()
            && (address as usize).is_multiple_of(PAGE)
            && !page.is_null()
            && i + 1 < n
        {
            // SAFETY: both lists have `n - i` entries remaining.
            let (destinations, numbers) = unsafe {
                (
                    std::slice::from_raw_parts(addresses.add(i), n - i),
                    std::slice::from_raw_parts(page, n - i),
                )
            };
            if let Some((run, mapped)) = map_fresh_scatter(destinations, numbers) {
                if !mapped {
                    return 0;
                }
                i += run;
                continue;
            }
        }
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
        i += 1;
    }
    1
}

/// Maps consecutive, previously unbacked scatter destinations with one Mach call.
#[cfg(target_os = "macos")]
fn map_fresh_scatter(addresses: &[*mut c_void], pages: &[usize]) -> Option<(usize, bool)> {
    let base = addresses[0] as usize;
    // shortcut: replacements and clears stay page by page, batch them if we can preserve
    // unchanged protection and the scatter call's ordered partial results on failure.
    // Pages are told apart by their slices: freed numbers come back in any order.
    if base.checked_add(PAGE) != Some(addresses[1] as usize) {
        return None;
    }
    let mut physical = physical();
    if view_at(&physical, base).is_some() {
        return None;
    }
    let next_view = physical
        .views
        .range(base..)
        .next()
        .map_or(usize::MAX, |(&at, _)| at);
    let first = physical.pages.get(&pages[0])?;
    let run = 1 + addresses[1..]
        .iter()
        .zip(&pages[1..])
        .zip(1..)
        .take_while(|&((&at, page), k)| {
            let at = at as usize;
            base.checked_add(k * PAGE) == Some(at)
                && at.checked_add(PAGE).is_some_and(|end| end <= next_view)
                && *page != 0
                && physical.pages.get(page).is_some_and(|s| {
                    Arc::ptr_eq(&s.pool, &first.pool) && s.index == first.index + k
                })
        })
        .count();
    if run < 2 {
        return None;
    }
    // Keep reading one entry at a time if the operation itself replaces either input list.
    let end = base.checked_add(run * PAGE)?;
    let inputs = [addresses.as_ptr() as usize, pages.as_ptr() as usize];
    if inputs
        .into_iter()
        .any(|start| start < end && base < start + std::mem::size_of_val(pages))
    {
        return None;
    }
    if !may_map(&physical, base, run * PAGE) {
        return Some((run, false));
    }
    let first = first.clone();
    let slice_at = |k| Slice {
        pool: first.pool.clone(),
        index: first.index + k,
    };
    check_region(base, run * PAGE, &first);
    // If the host rejects the run, retry one page at a time so a failing scatter keeps
    // its successful prefix. Successful pages still extend into one view when adjacent.
    if host_map(base, run * PAGE, &first).is_err() {
        let mapped = (0..run).all(|k| map(&mut physical, base + k * PAGE, PAGE, slice_at(k)));
        return Some((run, mapped));
    }
    finish_map(&mut physical, base, run * PAGE, first);
    Some((run, true))
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`): Grand Theft Auto
/// VI maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let _call = enter("map_alias");
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let mut physical = physical();
    if from != 0
        && (0..len).step_by(PAGE).all(|k| {
            slice_at(&physical, from + k).is_some_and(|slice| shows(&physical, to + k, &slice))
        })
    {
        return true;
    }
    if from != 0 && !may_map(&physical, to, len) {
        return false;
    }
    let detach = unmap(&mut physical, to, len);
    drop(physical);
    finish_unmap_detach(detach);
    let mut physical = self::physical();
    let mut k = 0;
    while k < len {
        if from == 0 {
            break;
        }
        let Some(first) = slice_at(&physical, from + k) else {
            return false;
        };
        // One map per contiguous pool run, so aliases do not leave one Mach region per page.
        let run = PAGE
            + (k + PAGE..len)
                .step_by(PAGE)
                .take_while(|&off| {
                    slice_at(&physical, from + off).is_some_and(|s| {
                        Arc::ptr_eq(&s.pool, &first.pool)
                            && s.index == first.index + (off - k) / PAGE
                    })
                })
                .count()
                * PAGE;
        check_region(to + k, run, &first);
        if !map(&mut physical, to + k, run, first) {
            return false;
        }
        k += run;
    }
    true
}

/// The page a title view shows at `at`, if any.
fn slice_at(physical: &Physical, at: usize) -> Option<Slice> {
    let (index, s) = view_at(physical, at)?;
    Some(Slice {
        index,
        pool: s.pool.clone(),
    })
}

fn view_at(physical: &Physical, at: usize) -> Option<(usize, &Slice)> {
    physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| at < *base + size)
        .map(|(base, (_, s))| (s.index + (at - base) / PAGE, s))
}

/// Whether a title view shows `slice` at `at` already. Mapping it there
/// again would change nothing, and would cost an unmap and a map, which
/// under Wine each hold the process's one virtual-memory lock across a
/// wineserver request: every page fault and protection change on other
/// threads waits for them (#50).
fn shows(physical: &Physical, at: usize, slice: &Slice) -> bool {
    view_at(physical, at)
        .is_some_and(|(index, s)| index == slice.index && Arc::ptr_eq(&s.pool, &slice.pool))
}

/// Records `slice` and the slices after it as the view at `[base, base + len)`
/// and where each page shows.
fn record(physical: &mut Physical, base: usize, len: usize, slice: Slice) {
    if tracing_owners() {
        let owner = Owner::now();
        if let Some((at, size, other)) = overlapping(physical, base, len) {
            let old = Held::view(physical.owners.get(&at).copied(), at, size, other);
            conflict("a view over another", &Held::view(Some(owner), base, len, &slice), &old);
        }
        physical.owners.insert(base, owner);
    }
    record_pages(physical, base, len, &slice);
    physical.views.insert(base, (len, slice));
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in the title's reservation (on Windows, one placeholder).
///
/// On macOS, when the range continues a preceding view in title address, pool
/// offset and READ_WRITE protection, the preceding mapping is remapped once to
/// cover both (one Mach region) instead of a second `mach_vm_map`. A later
/// unmap, protect or decommit of part of that run splits it again.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    #[cfg(target_os = "macos")]
    if len > 0
        && let Some(ok) = extend_adjacent(physical, base, len, &slice)
    {
        return ok;
    }
    if let Err(error) = host_map(base, len, &slice) {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            %error,
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    if !commit(base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        let _ = unsafe { mem::unmap_over(base as *mut u8, len) };
        return false;
    }
    #[cfg(target_os = "macos")]
    let for_succ = slice.clone();
    finish_map(physical, base, len, slice);
    #[cfg(target_os = "macos")]
    absorb_successor(physical, base, len, &for_succ);
    true
}

/// Whether `[at, at + len)` is still one READ_WRITE Mach region (a protect or
/// decommit of part of a coalesced run would have split it).
#[cfg(target_os = "macos")]
fn region_is_one_read_write(at: usize, len: usize) -> bool {
    mem::query(at).is_some_and(|r| {
        r.protect == Protect::READ_WRITE && r.base <= at && r.base + r.len >= at + len
    })
}

/// Grows the view ending at `base` over `[base, base + len)` with one remap of
/// the combined run. `None` when the range does not continue that view.
#[cfg(target_os = "macos")]
fn extend_adjacent(
    physical: &mut Physical,
    base: usize,
    len: usize,
    slice: &Slice,
) -> Option<bool> {
    let (&prev_at, &(prev_size, ref prev)) = physical.views.range(..base).next_back()?;
    if prev_at + prev_size != base
        || !Arc::ptr_eq(&prev.pool, &slice.pool)
        || prev.index + prev_size / PAGE != slice.index
        || !region_is_one_read_write(prev_at, prev_size)
    {
        return None;
    }
    let combined = prev_size + len;
    if host_map(prev_at, combined, prev).is_err() {
        return Some(false);
    }
    if !commit(base, len) {
        // SAFETY: only the new pages were added; put them back to no access.
        let _ = unsafe { mem::unmap_over(base as *mut u8, len) };
        return Some(false);
    }
    let (_, prev_slice) = physical.views.remove(&prev_at).expect("predecessor view");
    record_pages(physical, base, len, slice);
    physical.views.insert(prev_at, (combined, prev_slice.clone()));
    if let Some(observer) = observer() {
        // One event for the whole run so the pool table keeps a single entry.
        observer.mapped(
            prev_at,
            combined,
            &prev_slice.pool.info,
            prev_slice.index * PAGE,
        );
    }
    absorb_successor(physical, prev_at, combined, &prev_slice);
    Some(true)
}

/// If a view starts exactly at the end of the run just mapped and continues the
/// same pool inside one title reservation, remap once more to join them.
#[cfg(target_os = "macos")]
fn absorb_successor(physical: &mut Physical, at: usize, len: usize, slice: &Slice) {
    let Some(end) = at.checked_add(len) else {
        return;
    };
    let Some((succ_size, succ)) = physical.views.remove(&end) else {
        return;
    };
    let combined = len + succ_size;
    // Do not join across two VirtualAlloc reservations (aliases can sit in adjacent ones).
    if !Arc::ptr_eq(&succ.pool, &slice.pool)
        || succ.index != slice.index + len / PAGE
        || !region_is_one_read_write(end, succ_size)
        || crate::host_posix::region_of(at, combined).is_err()
    {
        physical.views.insert(end, (succ_size, succ));
        return;
    }
    if host_map(at, combined, slice).is_err() {
        physical.views.insert(end, (succ_size, succ));
        return;
    }
    physical.views.insert(at, (combined, slice.clone()));
    if let Some(observer) = observer() {
        observer.mapped(at, combined, &slice.pool.info, slice.index * PAGE);
    }
}

/// Where each page of `[base, base + len)` shows; the caller owns the view entry.
fn record_pages(physical: &mut Physical, base: usize, len: usize, slice: &Slice) {
    for k in 0..len / PAGE {
        let at = base + k * PAGE;
        match physical.shown.entry(slice.key(k)) {
            Entry::Vacant(entry) => {
                #[cfg(windows)]
                victory_gpu::title_memory_aliased(at, &[]);
                entry.insert(Addresses::One(at));
            }
            Entry::Occupied(mut entry) => {
                let shown = entry.get_mut();
                #[cfg(windows)]
                victory_gpu::title_memory_aliased(at, shown.as_slice());
                shown.push(at);
            }
        }
    }
}

fn host_map(base: usize, len: usize, slice: &Slice) -> std::io::Result<()> {
    #[cfg(test)]
    tests::MAPS.with(|m| m.set(m.get() + 1));
    #[cfg(target_os = "macos")]
    if let Some(metal) = &slice.pool.metal {
        // SAFETY: title reservation owned by the caller; metal heap lives in the pool.
        return if unsafe { metal.alias_view(base, slice.index * PAGE, len) } {
            Ok(())
        } else {
            Err(std::io::Error::other("mach_vm_remap onto MetalPhysicalHeap failed"))
        };
    }
    let Some(pool) = slice.pool.pool.as_ref() else {
        return Err(std::io::Error::other("pool has no page backing"));
    };
    // SAFETY: the title's own reservation; the range is its to give.
    unsafe { pool.map_over(slice.index * PAGE, len, base, Protect::READ_WRITE) }
}

fn finish_map(physical: &mut Physical, base: usize, len: usize, slice: Slice) {
    // New contents, read-write: the GPU side's copies no longer guard it.
    #[cfg(windows)]
    victory_gpu::title_memory_remapped(base, len);
    if let Some(observer) = observer() {
        observer.mapped(base, len, &slice.pool.info, slice.index * PAGE);
    }
    record(physical, base, len, slice);
}

/// Commits the pool pages a view shows (once per page, whichever view).
/// Only a Windows host that was asked for reserved pages needs it.
fn commit(base: usize, len: usize) -> bool {
    #[cfg(windows)]
    {
        if on_wine() {
            return true; // sections are committed whole there
        }
        // SAFETY: `[base, base + len)` is a view of a reserved section.
        match unsafe { mem::commit(base as *mut u8, len, Protect::READ_WRITE) } {
            Ok(()) => true,
            Err(error) => {
                commit_refused(len, "physical pages", error);
                false
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (base, len);
        true
    }
}

/// Title range to detach after pins drain (wait happens without [`PHYSICAL`]).
struct UnmapDetach {
    from: usize,
    len: usize,
    metal: bool,
}

/// Wait for mapped readers, then detach title VAs. Must not run under [`PHYSICAL`]:
/// pinned readers are leaf (no PHYSICAL/TITLE); holding PHYSICAL here deadlocks.
fn finish_unmap_detach(detach: Vec<UnmapDetach>) {
    if let Some(obs) = observer() {
        for d in &detach {
            obs.wait_mapped_readers(d.from, d.len);
        }
    }
    for d in detach {
        if d.metal {
            // SAFETY: view we aliased onto a MetalPhysicalHeap; detach to private anon pages.
            let _ = unsafe { victory_gpu::metal_detach_view(d.from, d.len) };
        } else {
            // SAFETY: a view we mapped; it becomes a placeholder, or no access, again.
            let _ = unsafe { mem::unmap_over(d.from as *mut u8, d.len) };
        }
    }
}

/// Returns `[base, base + len)` to what a reservation is (a placeholder on
/// Windows); views reaching past it keep the rest of their mapping.
/// Caller must [`finish_unmap_detach`] the result **after** dropping [`PHYSICAL`].
fn unmap(physical: &mut Physical, base: usize, len: usize) -> Vec<UnmapDetach> {
    // A zero-length unmap must not split the view containing `base`.
    if len == 0 {
        return Vec::new();
    }
    let end = base + len;
    let mut detach = Vec::new();
    // Pinned page numbers whose page went from `shown` (Windows may show it again, `remap`).
    let mut unpinned = Vec::new();
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let mut preceding = physical
        .views
        .range(..base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    while let Some(at) = preceding
        .take()
        .or_else(|| physical.views.range(base..end).next().map(|(&at, _)| at))
    {
        let (size, slice) = physical.views.remove(&at).expect("overlapping view");
        let owner = if tracing_owners() {
            physical.owners.remove(&at)
        } else {
            None
        };
        // A Windows view goes whole and what lies outside the range is
        // mapped again; a Mach mapping is cut where the range is.
        let (from, to) = if cfg!(windows) {
            (at, at + size)
        } else {
            (at.max(base), (at + size).min(end))
        };
        for k in (from - at) / PAGE..(to - at) / PAGE {
            if let Entry::Occupied(mut entry) = physical.shown.entry(slice.key(k))
                && entry.get_mut().remove(at + k * PAGE)
            {
                entry.remove();
                if physical.pinned.contains_key(&slice.key(k)) {
                    unpinned.push(slice.key(k));
                }
            }
        }
        #[cfg(windows)]
        victory_gpu::title_memory_remapped(from, to - from);
        if let Some(observer) = observer() {
            observer.unmapped(from, to - from);
        }
        #[cfg(target_os = "macos")]
        let metal = slice.pool.metal.is_some();
        #[cfg(not(target_os = "macos"))]
        let metal = false;
        detach.push(UnmapDetach {
            from,
            len: to - from,
            metal,
        });
        if at < base {
            let left = (at, base - at, slice.clone());
            remap(physical, left);
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            remap(physical, (end, at + size - end, Slice { index, ..slice }));
        }
        // What stays of the view keeps its owner.
        for (keep, from) in [(at < base, at), (at + size > end, end)] {
            if let Some(owner) = owner.filter(|_| keep) {
                physical.owners.insert(from, owner);
            }
        }
    }
    for key in unpinned {
        if !physical.shown.contains_key(&key)
            && let Some(number) = physical.pinned.remove(&key)
        {
            physical.free.insert(number);
        }
    }
    detach
}

/// What lies outside an unmapped range of a view, mapped again on Windows
/// and merely recorded under its own address on macOS (it never went).
fn remap(physical: &mut Physical, (at, len, slice): (usize, usize, Slice)) {
    #[cfg(windows)]
    map(physical, at, len, slice);
    #[cfg(not(windows))]
    {
        // The cut kept the pages' own entries in `shown`; only the view is
        // new.
        physical.views.insert(at, (len, slice));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Views this thread mapped for the title (`map`).
        pub(super) static MAPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// The title addresses this thread's writes into physical pages reported.
        pub(super) static REPORTED: std::cell::RefCell<Vec<usize>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// A reservation of `n` 64 KiB pages, as titles make them for mapping (a region of ours, so
    /// physical pages may be mapped there).
    fn reserve(n: usize) -> *mut c_void {
        use super::super::xmem::{PAGES_64K, XMemVirtualAlloc};
        #[cfg(windows)]
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_READWRITE};
        #[cfg(not(windows))]
        use super::super::xmem_posix::{MEM_RESERVE, PAGE_READWRITE};
        XMemVirtualAlloc(
            std::ptr::null_mut(),
            n * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        )
    }

    /// Whether a page is mapped (a placeholder, or a reservation, is not).
    fn mapped(p: *mut c_void) -> bool {
        mem::query(p as usize).is_some_and(|r| r.protect == Protect::READ_WRITE)
    }

    fn at(p: *mut c_void, page: usize) -> *mut c_void {
        p.wrapping_byte_add(page * PAGE)
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through the pool's mapping.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = physical().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "synthetic release benchmark; run with --release --ignored --nocapture"]
    fn physical_mapping_timing() {
        use std::time::{Duration, Instant};
        use victory_gpu::native::memory::{PoolObserver, PoolTable};

        #[derive(Default)]
        struct Feed(PoolTable);

        impl Observer for Feed {
            fn mapped(&self, at: usize, len: usize, pool: &PoolInfo, offset: usize) {
                self.0.mapped(
                    at,
                    len,
                    &victory_gpu::native::memory::PoolInfo {
                        id: pool.id,
                        base: pool.base,
                        len: pool.len,
                        memory_entry: pool.memory_entry,
                    },
                    offset,
                );
            }

            fn unmapped(&self, at: usize, len: usize) {
                self.0.unmapped(at, len);
            }
        }

        const BACKGROUND: usize = 29_000;
        const SAMPLES: u32 = 500;
        let feed = Arc::new(Feed::default());
        let old_observer = set_observer(Some(feed.clone()));
        let base = reserve(BACKGROUND + 64);
        let pages = allocate(BACKGROUND + 64);
        // Put the measured range above a populated GPU table, as during boot.
        for (i, page) in pages[..BACKGROUND].iter().enumerate() {
            let address = at(base, i);
            assert_eq!(XMemMapPhysicalPages(address, 1, page), address);
        }
        let base_under_test = at(base, BACKGROUND);
        let contiguous = &pages[BACKGROUND..];
        let scattered: Vec<_> = contiguous.iter().step_by(2).copied().collect();
        let dense_va: Vec<_> = (0..32).map(|i| at(base_under_test, i)).collect();
        let sparse_va: Vec<_> = (0..32).map(|i| at(base_under_test, 2 * i)).collect();

        for with_gpu in [true, false] {
            if !with_gpu {
                set_observer(None);
            }
            for (label, pages, addresses) in [
                ("64 KiB contiguous", &contiguous[..1], None),
                ("64 KiB scatter", &scattered[..1], Some(&sparse_va[..1])),
                ("2 MiB contiguous", &contiguous[..32], None),
                ("2 MiB scattered physical", &scattered[..], None),
                (
                    "2 MiB scatter, dense run",
                    &contiguous[..32],
                    Some(&dense_va[..]),
                ),
                (
                    "2 MiB scatter, sparse VAs",
                    &scattered[..],
                    Some(&sparse_va[..]),
                ),
            ] {
                let change = |numbers| match addresses {
                    Some(addresses) => assert_eq!(
                        XMemMapPhysicalPagesScatter(addresses.as_ptr(), pages.len(), numbers),
                        1
                    ),
                    None => assert_eq!(
                        XMemMapPhysicalPages(base_under_test, pages.len(), numbers),
                        base_under_test
                    ),
                };
                let (mut map_time, mut unmap_time) = (Duration::ZERO, Duration::ZERO);
                for i in 0..SAMPLES + 50 {
                    let start = Instant::now();
                    change(pages.as_ptr());
                    let mapped = Instant::now();
                    change(std::ptr::null());
                    let end = Instant::now();
                    if i >= 50 {
                        map_time += mapped - start;
                        unmap_time += end - mapped;
                    }
                }
                eprintln!(
                    "GPU={with_gpu:<5} {label:<25} map {:8.2} us  unmap {:8.2} us",
                    map_time.as_secs_f64() * 1e6 / f64::from(SAMPLES),
                    unmap_time.as_secs_f64() * 1e6 / f64::from(SAMPLES),
                );
            }
        }
        set_observer(old_observer);
        assert_eq!(
            XMemMapPhysicalPages(base, BACKGROUND, std::ptr::null()),
            base
        );
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_what_shows_already_maps_nothing() {
        let pages = allocate(2);
        let (a, b) = (reserve(2), reserve(2));
        assert!(!a.is_null() && !b.is_null());
        let maps = || MAPS.with(std::cell::Cell::get);
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        let before = maps();
        // The same pages at the same address: nothing to do.
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        let scattered = [a, at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(scattered.as_ptr(), 2, pages.as_ptr()),
            1
        );
        assert_eq!(maps(), before);
        // Contiguous alias pages are one host map (one run), not one per page.
        assert!(map_alias(b as u64, a as u64, 2 * PAGE as u64));
        assert_eq!(maps(), before + 1);
        assert!(map_alias(b as u64, a as u64, 2 * PAGE as u64));
        assert!(map_alias(at(b, 1) as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(maps(), before + 1);
        // Another page, or one page of the range changed, maps again.
        assert!(map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(maps(), before + 2);
        // SAFETY: both mapped read-write, showing the second page.
        unsafe {
            at(a, 1).cast::<u8>().write(6);
            assert_eq!(b.cast::<u8>().read(), 6);
        }
        // Pages swapped at `a`: both differ, so both map again.
        let swapped = [pages[1], pages[0]];
        assert_eq!(XMemMapPhysicalPages(a, 2, swapped.as_ptr()), a);
        assert_eq!(maps(), before + 4);
        // SAFETY: mapped read-write; `a` shows the second page now.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 6);
        for p in [a, b] {
            assert_eq!(XMemMapPhysicalPages(p, 2, std::ptr::null()), p);
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        let (a, b) = (reserve(3), reserve(3));
        assert!(!a.is_null() && !b.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Each mapping knows the other (the GPU side's change tracking).
        let others = |p: *mut c_void| {
            let mut out = Vec::new();
            aliases(p as usize, PAGE, &mut out);
            out.into_iter().map(|(_, a)| a).collect::<Vec<_>>()
        };
        assert_eq!(others(at(a, 2)), [at(b, 1) as usize]);
        assert_eq!(others(at(b, 1)), [at(a, 2) as usize]);
        assert!(others(a).is_empty());
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert!(!mapped(at(a, 1)));
        assert!(mapped(a));
        assert!(mapped(at(a, 2)));
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);
        assert_eq!(
            others(at(a, 2)),
            [at(b, 1) as usize],
            "the kept pages still alias"
        );

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert!(!mapped(at(a, 1)));
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        let mut both = others(at(a, 2));
        both.sort_unstable();
        assert_eq!(both, [b as usize, at(b, 1) as usize]);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(
            others(at(a, 2)),
            [at(b, 1) as usize],
            "unmapped views are forgotten"
        );
        assert!(!mapped(b));
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = reserve(2);
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = at(a, 1);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for p in [a, second, at(a, 2)] {
            assert_eq!(XMemMapPhysicalPages(p, 0, pages.as_ptr()), p);
            assert_eq!(XMemMapPhysicalPages(p, 0, std::ptr::null()), p);
            assert!(map_alias(p as u64, a as u64, 0));
            assert!(map_alias(p as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert!(mapped(a) && mapped(second));
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert!(!mapped(second));
        assert!(mapped(a));
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// Mach regions covering `[at, at + len)`.
    #[cfg(target_os = "macos")]
    fn region_count(at: usize, len: usize) -> usize {
        let end = at + len;
        let mut n = 0;
        let mut cur = at;
        while cur < end {
            let Some(r) = mem::next_region(cur) else {
                break;
            };
            if r.base >= end {
                break;
            }
            n += 1;
            cur = r.base.saturating_add(r.len).max(cur + 1);
        }
        n
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn adjacent_page_maps_coalesce_into_one_view_and_region() {
        let pages = allocate(4);
        let a = reserve(4);
        let base = a as usize;
        let view_at = |at| physical().views.get(&at).map(|(len, _)| *len);
        let before = MAPS.with(std::cell::Cell::get);
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, pages[1..].as_ptr()),
            at(a, 1)
        );
        assert_eq!(
            XMemMapPhysicalPages(at(a, 2), 1, pages[2..].as_ptr()),
            at(a, 2)
        );
        // First map + two extends (each a remap of the growing run).
        assert_eq!(MAPS.with(std::cell::Cell::get) - before, 3);
        assert_eq!(
            view_at(base),
            Some(3 * PAGE),
            "adjacent same-pool pages must be one view"
        );
        assert!(view_at(base + PAGE).is_none());
        assert!(view_at(base + 2 * PAGE).is_none());
        let regions = region_count(base, 3 * PAGE);
        assert!(
            regions <= 2,
            "coalesced run should be ~1 Mach region, got {regions}"
        );
        // Unmap of the middle splits the run (split-on-unmap).
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert!(!mapped(at(a, 1)));
        assert!(mapped(a) && mapped(at(a, 2)));
        assert_eq!(view_at(base), Some(PAGE));
        assert_eq!(view_at(base + 2 * PAGE), Some(PAGE));
        // Protect of one end must not change the other.
        // SAFETY: both ends remain mapped.
        unsafe { mem::protect(a.cast(), PAGE, Protect::READ) }.unwrap();
        assert_eq!(mem::query(base).unwrap().protect, Protect::READ);
        assert_eq!(
            mem::query(base + 2 * PAGE).unwrap().protect,
            Protect::READ_WRITE
        );
        // A page mapped after a protect split must not remake the READ pages as RW.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, pages[1..].as_ptr()),
            at(a, 1)
        );
        assert_eq!(mem::query(base).unwrap().protect, Protect::READ);
        assert!(mapped(at(a, 1)));
        assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decommit_over_a_coalesced_run_keeps_pool_views_no_access() {
        let pages = allocate(3);
        let a = reserve(3);
        let base = a as usize;
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        assert_eq!(physical().views.get(&base).map(|(len, _)| *len), Some(3 * PAGE));
        assert!(decommit(base + PAGE, PAGE));
        assert_eq!(
            physical().views.get(&base).map(|(len, _)| *len),
            Some(3 * PAGE),
            "decommit does not drop the view"
        );
        assert_eq!(
            mem::query(base + PAGE).unwrap().protect,
            Protect::NO_ACCESS
        );
        assert!(mapped(a) && mapped(at(a, 2)));
        // SAFETY: ends stay read-write.
        unsafe {
            a.cast::<u8>().write(1);
            at(a, 2).cast::<u8>().write(2);
        }
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn scatter_batches_fresh_runs_and_keeps_page_views() {
        let pages = allocate(6);
        let (a, b) = (reserve(6), reserve(6));
        assert_eq!(XMemMapPhysicalPages(a, 6, pages.as_ptr()), a);
        let addresses = [0, 1, 3, 4, 5].map(|i| at(b, i));
        let scattered = [pages[0], pages[1], pages[4], pages[5], pages[2]];
        let before = MAPS.with(std::cell::Cell::get);
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 5, scattered.as_ptr()),
            1
        );
        assert_eq!(MAPS.with(std::cell::Cell::get) - before, 3);
        assert!(!mapped(at(b, 2)));
        // SAFETY: `a` and every destination in `addresses` are mapped read-write.
        unsafe {
            for (i, &p) in [0, 1, 4, 5, 2].iter().zip(&addresses) {
                p.cast::<u8>().write(*i as u8 + 1);
                assert_eq!(at(a, *i).cast::<u8>().read(), *i as u8 + 1);
            }
            mem::protect(b.cast(), PAGE, Protect::READ).unwrap();
        }

        // The first entry is unchanged, the second replaces an existing mapping and
        // the third writes the second destination again. Keep order and protection.
        let addresses = [b, at(b, 1), at(b, 1)];
        let replacements = [pages[0], pages[2], pages[3]];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 3, replacements.as_ptr()),
            1
        );
        assert_eq!(mem::query(b as usize).unwrap().protect, Protect::READ);
        // SAFETY: both destinations remain mapped and readable.
        unsafe {
            at(a, 3).cast::<u8>().write(0x42);
            assert_eq!(at(b, 1).cast::<u8>().read(), 0x42);
        }
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, std::ptr::null()),
            at(b, 1)
        );
        assert_eq!(
            mem::query(at(b, 1) as usize).unwrap().protect,
            Protect::NO_ACCESS
        );
        assert_eq!(mem::query(b as usize).unwrap().protect, Protect::READ);
        assert!(mapped(at(b, 3)));
        for p in [a, b] {
            assert_eq!(XMemMapPhysicalPages(p, 6, std::ptr::null()), p);
        }
        assert_eq!(XMemFreePhysicalPages(6, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_errors_keep_the_successful_prefix() {
        let pages = allocate(3);
        let a = reserve(3);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        assert!(XMemMapPhysicalPages(a.wrapping_byte_add(1), 1, pages.as_ptr()).is_null());
        assert_eq!(
            XMemMapPhysicalPagesScatter(std::ptr::null(), 0, std::ptr::null()),
            0
        );
        // The contiguous call clears its entire destination before mapping the prefix.
        let unknown = [pages[0], 0x10, pages[2]];
        assert!(XMemMapPhysicalPages(a, 3, unknown.as_ptr()).is_null());
        assert!(mapped(a) && !mapped(at(a, 1)) && !mapped(at(a, 2)));
        assert_eq!(
            XMemMapPhysicalPages(at(a, 2), 1, pages[2..].as_ptr()),
            at(a, 2)
        );

        // Scatter clears the failing destination, then stops without touching later entries.
        let addresses = [at(a, 1), a, at(a, 2)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 3, unknown.as_ptr()),
            0
        );
        assert!(!mapped(a) && mapped(at(a, 1)) && mapped(at(a, 2)));
        // The kernel rejects a fixed mapping outside user address space.
        let addresses = [a, (1usize << 63) as *mut c_void, at(a, 2)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 3, pages.as_ptr()),
            0
        );
        assert!(mapped(a) && mapped(at(a, 2)));
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another pool starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// A page mapped at a second address while a window writes it is
    /// reported there too when the window is done (the title maps streamed
    /// pages into its GPU heap while their reads decode); an address that
    /// stopped showing it meanwhile is not.
    #[test]
    fn page_windows_report_where_the_pages_show_when_done() {
        let pages = allocate(1);
        let (a, b) = (reserve(1), reserve(1));
        assert!(!a.is_null() && !b.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        REPORTED.with(|r| r.borrow_mut().clear());
        let mut window = page_window(&pages, 0, 16).expect("one run");
        // Mapped at `b`, unmapped from `a`, while the bytes are written.
        assert_eq!(XMemMapPhysicalPages(b, 1, pages.as_ptr()), b);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        window.bytes().fill(3);
        drop(window);
        assert_eq!(REPORTED.with(|r| r.borrow().clone()), [b as usize]);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 3);
        // `write_physical` the same way.
        REPORTED.with(|r| r.borrow_mut().clear());
        assert!(write_physical(&pages, 0, &[4]));
        assert_eq!(REPORTED.with(|r| r.borrow().clone()), [b as usize]);
        assert_eq!(XMemMapPhysicalPages(b, 1, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn page_writes_share_one_view_of_their_pool() {
        let a = allocate(3);
        let slice = |p| physical().pages.get(&p).cloned().expect("known page");
        let pool = Arc::downgrade(&slice(a[0]).pool);
        // Every request on the pool goes through the same mapping, each
        // page at its place in it, with no view of its own to map and unmap.
        let (first, third) = (
            View::map(&slice(a[0]), 1).expect("mapped"),
            View::map(&slice(a[2]), 1).expect("mapped"),
        );
        assert_eq!(third.at() - first.at(), 2 * PAGE);
        let at = first.at();
        drop((first, third));
        assert_eq!(View::map(&slice(a[1]), 2).expect("mapped").at(), at + PAGE);
        assert!(write_physical(&a, 2 * PAGE + 3, &[4, 5]));
        assert_eq!(page_bytes(a[2])[3..5], [4, 5]);
        // The mapping lives as long as the pool: until its pages are freed.
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert!(pool.upgrade().is_none());
    }

    /// macOS: the pool's own mapping shows what the title writes at any of
    /// its addresses, whatever is mapped and unmapped (a GPU buffer over it
    /// stays valid), and a cut of a view leaves the rest in place.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_pool_base_follows_title_mappings() {
        let pages = allocate(4);
        let info = physical().pages[&pages[0]].pool.info;
        let (a, b) = (reserve(4), reserve(4));
        assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
        // Pages 1 and 2, scattered at `b`.
        let to = [b, at(b, 3)];
        let which = [pages[1], pages[2]];
        assert_eq!(
            XMemMapPhysicalPagesScatter(to.as_ptr(), 2, which.as_ptr()),
            1
        );
        // SAFETY: all mapped read-write; the base is the pool's whole.
        unsafe {
            at(a, 2).cast::<u8>().write(0x42);
            assert_eq!(at(b, 3).cast::<u8>().read(), 0x42);
            assert_eq!((info.base as *const u8).add(2 * PAGE).read(), 0x42);
            (info.base as *mut u8).add(PAGE + 9).write(0x24);
            assert_eq!(b.cast::<u8>().add(9).read(), 0x24);
            assert_eq!(at(a, 1).cast::<u8>().add(9).read(), 0x24);
        }
        // Cut the middle of `a`; the ends stay, and so does the pool.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 2, std::ptr::null()),
            at(a, 1)
        );
        assert!(mapped(a) && mapped(at(a, 3)));
        assert!(!mapped(at(a, 1)) && !mapped(at(a, 2)));
        assert_eq!(pools().iter().find(|p| p.id == info.id), Some(&info));
        // Mapped again, in the other order.
        let swapped = [pages[2], pages[1]];
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 2, swapped.as_ptr()),
            at(a, 1)
        );
        // SAFETY: mapped read-write.
        unsafe {
            assert_eq!(at(a, 1).cast::<u8>().read(), 0x42);
            assert_eq!(at(a, 2).cast::<u8>().add(9).read(), 0x24);
        }
        for p in [a, b] {
            assert_eq!(XMemMapPhysicalPages(p, 4, std::ptr::null()), p);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Records what an observer is told on this thread, per test.
    #[derive(Default)]
    struct Log;

    thread_local! {
        static EVENTS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
        /// Whether [`Log`] holds released pools on this thread.
        static HOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Acknowledge the next release immediately inside `pool_released`.
        static ACK_ON_RELEASE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Makes [`Log`] the observer (once for every test).
    fn log_observer() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            set_observer(Some(Arc::new(Log)));
        });
    }

    impl Observer for Log {
        fn pool_created(&self, pool: &PoolInfo) {
            EVENTS.with(|e| e.borrow_mut().push(format!("created {}", pool.len)));
        }
        fn pool_released(&self, pool: &PoolInfo) {
            EVENTS.with(|e| e.borrow_mut().push(format!("released {}", pool.len)));
            if ACK_ON_RELEASE.with(|ack| ack.replace(false)) {
                let_go_of_pool(pool.id);
            }
        }
        fn mapped(&self, at: usize, len: usize, pool: &PoolInfo, offset: usize) {
            EVENTS.with(|e| {
                e.borrow_mut()
                    .push(format!("mapped {at:#x} {len:#x} {} {offset:#x}", pool.id));
            });
        }
        fn unmapped(&self, at: usize, len: usize) {
            EVENTS.with(|e| e.borrow_mut().push(format!("unmapped {at:#x} {len:#x}")));
        }
        fn holds_released_pools(&self) -> bool {
            HOLD.with(std::cell::Cell::get)
        }
    }

    #[test]
    fn an_immediate_release_acknowledgement_leaves_no_held_pool() {
        log_observer();
        TEST_POOL_RELEASE_HOLD.store(2, std::sync::atomic::Ordering::Relaxed);
        let pool = Pool::new(PAGE).unwrap();
        let id = pool.info.id;
        HOLD.with(|hold| hold.set(true));
        ACK_ON_RELEASE.with(|ack| ack.set(true));
        drop(pool);
        HOLD.with(|hold| hold.set(false));
        TEST_POOL_RELEASE_HOLD.store(0, std::sync::atomic::Ordering::Relaxed);
        assert!(!ACK_ON_RELEASE.with(std::cell::Cell::get), "observer saw the release");
        assert!(!HELD.lock().unwrap().contains_key(&id), "acknowledged pool still held");
    }

    /// An observer that holds released pools keeps a pool's own mapping, and its bytes, after the
    /// title frees it, until it lets go of the pool: GPU work queued before the release may still
    /// write the pool through a buffer over that mapping (docs/hang-notes.md).
    #[test]
    fn a_held_pool_stays_mapped_until_let_go() {
        log_observer();
        HOLD.with(|h| h.set(true));
        // A size no other test uses, to find the pool.
        let pages = allocate(11);
        let info = pools()
            .into_iter()
            .find(|p| p.len == 11 * PAGE)
            .expect("the pool is listed");
        let a = reserve(11);
        assert_eq!(XMemMapPhysicalPages(a, 11, pages.as_ptr()), a);
        // SAFETY: mapped just above.
        unsafe { (a as *mut u8).add(5).write(0x5a) };
        assert_eq!(XMemMapPhysicalPages(a, 11, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(11, pages.as_ptr()), 1);
        HOLD.with(|h| h.set(false));
        assert!(pools().iter().all(|p| p.id != info.id), "released");
        assert!(HELD.lock().unwrap().contains_key(&info.id), "but held");
        if info.base != 0 {
            // SAFETY: the held pool's own mapping is still there.
            assert_eq!(unsafe { (info.base as *const u8).add(5).read() }, 0x5a);
        }
        let_go_of_pool(info.id);
        assert!(!HELD.lock().unwrap().contains_key(&info.id), "let go");
    }

    #[test]
    fn the_observer_hears_of_pools_and_mappings() {
        log_observer();
        EVENTS.with(|e| e.borrow_mut().clear());
        // A size no other test uses, to find the pool.
        let pages = allocate(7);
        let info = pools()
            .into_iter()
            .find(|p| p.len == 7 * PAGE)
            .expect("the pool is listed");
        assert_ne!(info.id, 0);
        #[cfg(target_os = "macos")]
        {
            assert_ne!(info.base, 0);
            assert_eq!(info.base % 0x4000, 0);
            assert!(info.memory_entry.is_some());
        }
        let a = reserve(7);
        assert_eq!(XMemMapPhysicalPages(a, 7, pages.as_ptr()), a);
        // One run, one mapping.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        let (x, id) = (a as usize, info.id);
        let events = EVENTS.with(|e| e.borrow().clone());
        let mut want = vec![
            format!("created {}", 7 * PAGE),
            format!("mapped {x:#x} {:#x} {id} 0x0", 7 * PAGE),
        ];
        if cfg!(windows) {
            // A view goes whole, and the parts outside the range come back.
            want.push(format!("unmapped {x:#x} {:#x}", 7 * PAGE));
            want.push(format!("mapped {x:#x} {PAGE:#x} {id} 0x0"));
            want.push(format!(
                "mapped {:#x} {:#x} {id} {:#x}",
                at(a, 2) as usize,
                5 * PAGE,
                2 * PAGE
            ));
        } else {
            want.push(format!("unmapped {:#x} {PAGE:#x}", at(a, 1) as usize));
        }
        assert_eq!(events, want);
        assert_eq!(XMemMapPhysicalPages(a, 7, std::ptr::null()), a);
        EVENTS.with(|e| e.borrow_mut().clear());
        assert_eq!(XMemFreePhysicalPages(7, pages.as_ptr()), 1);
        assert_eq!(
            EVENTS.with(|e| e.borrow().clone()),
            [format!("released {}", 7 * PAGE)]
        );
        assert!(pools().iter().all(|p| p.id != info.id));
    }

    /// The conflicts of `case` this thread logged: the pools of both sides.
    #[cfg(not(windows))]
    fn trips(case: &str) -> Vec<(usize, usize)> {
        TRIPS.with(|t| {
            t.borrow()
                .iter()
                .filter(|(c, ..)| *c == case)
                .map(|&(_, first, second)| (first, second))
                .collect()
        })
    }

    #[cfg(not(windows))]
    #[test]
    fn owners_covering_names_a_mapped_view() {
        let p = reserve(1) as usize;
        let pages = allocate(1);
        {
            let mut physical = physical();
            let slice = physical.pages[&pages[0]].clone();
            assert!(map(&mut physical, p, PAGE, slice));
        }
        let line = owners_covering(p + 16);
        assert!(
            line.starts_with("owners=[view "),
            "expected a view owner, got {line}"
        );
        assert!(line.contains(&format!("{p:#x}")), "{line}");
        {
            let mut physical = physical();
            unmap(&mut physical, p, PAGE);
        }
        let after = owners_covering(p + 16);
        assert!(
            !after.contains("view "),
            "view must be gone after unmap, got {after}"
        );
        assert!(
            after.contains("region ") || after.starts_with("owners=none-checked:"),
            "expected region or none-checked after unmap, got {after}"
        );
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    // Windows maps only over a placeholder: a view over another fails there before any bookkeeping.
    #[cfg(not(windows))]
    #[test]
    fn owners_name_a_view_mapped_over_another() {
        let p = reserve(2) as usize;
        let (a, b) = (allocate(2), allocate(1));
        let (first, second) = (pool_of(a[0]), pool_of(b[0]));
        {
            let mut physical = physical();
            let slice = |page| physical.pages[&page].clone();
            let (old, new) = (slice(a[0]), slice(b[0]));
            assert!(map(&mut physical, p, 2 * PAGE, old));
            assert!(trips("a view over another").is_empty());
            // Over the second page of the first view: the mapping paths unmap first, this does not.
            assert!(map(&mut physical, p + PAGE, PAGE, new));
            let detach = unmap(&mut physical, p, 2 * PAGE);
            drop(physical);
            finish_unmap_detach(detach);
        }
        assert_eq!(trips("a view over another"), [(second, first)]);
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn freed_page_numbers_are_given_again_once_unmapped() {
        // A physical page table of its own: other tests allocate and free at the same time.
        let mut physical = Physical {
            next_page: 0x10_0000,
            ..Default::default()
        };
        let pool = |n| Arc::new(Pool::new(n * PAGE).expect("pool"));
        let a = physical.number(&pool(2), 2);
        assert_eq!(a, [0x10_0000, 0x10_0010]);
        physical.free_number(a[1]);
        physical.free_number(a[0]);
        let b = physical.number(&pool(3), 3);
        assert_eq!(b, [a[0], a[1], 0x10_0020], "freed numbers first, lowest first");

        let p = reserve(1) as usize;
        let slice = physical.pages[&b[0]].clone();
        assert!(map(&mut physical, p, PAGE, slice));
        physical.free_number(b[0]);
        assert!(!physical.pages.contains_key(&b[0]));
        assert_eq!(
            physical.number(&pool(1), 1),
            [0x10_0030],
            "a number still mapped is not given again"
        );
        let detach = unmap(&mut physical, p, PAGE);
        finish_unmap_detach(detach);
        assert_eq!(physical.number(&pool(1), 1), [b[0]], "unmapped, it is");
    }

    #[test]
    fn page_numbers_past_25_bits_are_named() {
        assert_eq!(number_kept(0x10_0000), None);
        assert_eq!(number_kept((1 << 25) - FRAMES), None);
        assert_eq!(number_kept(1 << 25), Some(0));
        assert_eq!(number_kept((1 << 25) + 0x10_0000), Some(0x10_0000));
    }

    /// Forced schedule: pin held across unmap; wait runs only after PHYSICAL is dropped.
    #[cfg(target_os = "macos")]
    #[test]
    fn unmap_waits_for_pins_without_holding_physical() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};
        use std::time::Duration;
        use victory_gpu::native::memory::{PoolObserver, PoolTable};

        struct Feed {
            table: PoolTable,
            waited_free: AtomicBool,
        }
        impl Observer for Feed {
            fn pool_created(&self, pool: &PoolInfo) {
                self.table.pool_created(&victory_gpu::native::memory::PoolInfo {
                    id: pool.id,
                    base: pool.base,
                    len: pool.len,
                    memory_entry: pool.memory_entry,
                });
            }
            fn mapped(&self, at: usize, len: usize, pool: &PoolInfo, offset: usize) {
                self.table.mapped(
                    at,
                    len,
                    &victory_gpu::native::memory::PoolInfo {
                        id: pool.id,
                        base: pool.base,
                        len: pool.len,
                        memory_entry: pool.memory_entry,
                    },
                    offset,
                );
            }
            fn unmapped(&self, at: usize, len: usize) {
                self.table.unmapped(at, len);
            }
            fn wait_mapped_readers(&self, at: usize, len: usize) {
                match PHYSICAL.try_lock() {
                    Ok(_g) => self.waited_free.store(true, Ordering::SeqCst),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        panic!("wait_mapped_readers must not run under PHYSICAL")
                    }
                    Err(std::sync::TryLockError::Poisoned(e)) => {
                        drop(e.into_inner());
                        self.waited_free.store(true, Ordering::SeqCst);
                    }
                }
                self.table.wait_mapped_readers(at, len);
            }
        }

        let feed = Arc::new(Feed {
            table: PoolTable::default(),
            waited_free: AtomicBool::new(false),
        });
        let old = set_observer(Some(feed.clone()));
        let pages = allocate(1);
        let a = reserve(1);
        let addr = a as usize;
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        let pin = feed.table.pin_mapped(addr, PAGE).expect("PoolTable mapped");
        let barrier = Arc::new(Barrier::new(2));
        let b2 = Arc::clone(&barrier);
        let unmapper = std::thread::spawn(move || {
            b2.wait();
            let p = addr as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(p, 1, std::ptr::null()), p);
        });
        barrier.wait();
        std::thread::sleep(Duration::from_millis(50));
        drop(pin);
        unmapper.join().unwrap();
        assert!(
            feed.waited_free.load(Ordering::SeqCst),
            "unmap must wait_mapped_readers"
        );
        set_observer(old);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }
}
