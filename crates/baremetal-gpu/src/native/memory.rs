//! Title memory for the native host: which physical-page pool a title address shows.
//!
//! On the native host a GPU buffer wraps a pool's own mapping (one `MTLBuffer` per pool, zero copy),
//! so title writes and GPU writes are the same bytes. There is no shadow copy, no write guard, no
//! copy-back: `shadow.rs`, `watch.rs` and the page bitmaps of `baremetal_shader::emit` are Windows
//! only and never reached from here. What is left is a table from title pages to
//! `(pool, offset)`, which the pool observer of `baremetal_hle::modules::xmem_physical` (branch
//! `native/host-mem`, merged by `native/xmem-rest`) keeps current. The types below have the
//! observer's shape, so the host implements `PoolObserver` for [`PoolTable`] with a one-line
//! forward per method; this crate does not depend on `baremetal-hle`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// The mapped prefix of `[addr, addr + len)` in [`PoolTable`].
#[derive(Debug, PartialEq, Eq)]
pub enum ResolvedPrefix {
    /// Every mapped byte of `[addr, addr + len)` up to `addr + len` (or the first unmapped gap)
    /// lies in one contiguous physical run of `PoolInfo`.
    Linear(PoolInfo, *const u8),
    /// The mapped prefix `[addr, addr + covered)` crosses non-adjacent pool pages or multiple
    /// pools without an unmapped gap.
    Scattered(u64),
}

/// `xmem_physical::PoolInfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolInfo {
    pub id: usize,
    /// The pool's own read-write mapping, 16 KiB aligned, never moved until `pool_released`.
    pub base: usize,
    pub len: usize,
    pub memory_entry: Option<u32>,
}

/// `xmem_physical::Observer`.
pub trait PoolObserver: Send + Sync {
    fn pool_created(&self, pool: &PoolInfo);
    fn pool_released(&self, pool: &PoolInfo);
    fn mapped(&self, at: usize, len: usize, pool: &PoolInfo, offset: usize);
    fn unmapped(&self, at: usize, len: usize);
}

/// Called with a released pool's id once the GPU work submitted before the host heard of the
/// release has finished: the runtime then unmaps the pool's own mapping, which it kept until now
/// (`xmem_physical::let_go_of_pool`). The runtime sets it with the pool observer; without one,
/// pools are unmapped when the title releases them.
static POOL_HOOK: std::sync::OnceLock<fn(usize)> = std::sync::OnceLock::new();

pub fn set_pool_release_hook(hook: fn(usize)) {
    let _ = POOL_HOOK.set(hook);
}

#[cfg(test)]
thread_local! {
    /// The pools let go on this thread, for tests.
    pub(crate) static LET_GO: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn let_go_of_pool(id: usize) {
    #[cfg(test)]
    LET_GO.with(|l| l.borrow_mut().push(id));
    if let Some(hook) = POOL_HOOK.get() {
        // The hook unmaps the pool's own mapping: wait for copies out of it ([`PoolTable::read_pool`]).
        let _gate = UNMAP_GATE.write().unwrap_or_else(|e| e.into_inner());
        hook(id);
    }
}

/// Held for reading while [`PoolTable::read_pool`] copies out of a pool's own mapping, for writing
/// while [`let_go_of_pool`] unmaps one.
static UNMAP_GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[derive(Clone, Copy)]
struct Map {
    len: usize,
    pool: usize,
    offset: usize,
    mapped_at: u64,
}

fn hash_mapping(hash: &mut impl std::hash::Hasher, at: usize, len: usize, pool: usize, offset: usize) {
    use std::hash::Hash;
    (at, len, pool, offset).hash(hash);
}

/// Piecewise-constant reference count over physical byte offsets of one pool.
/// Each entry `(x, c)` means offsets `[x, next_x)` have refcount `c`; before the first key
/// and from the last key (whose value is always `0`) onward, the refcount is `0`.
/// Invariant: adjacent entries never have equal values, the first entry (if any) is > 0,
/// and `aliased_spans` equals the count of entries with `c >= 2`.
#[derive(Default)]
struct PhysCoverage {
    points: BTreeMap<usize, u32>,
    aliased_spans: usize,
}

impl PhysCoverage {
    fn ensure_point(&mut self, x: usize) {
        if !self.points.contains_key(&x) {
            let prev = self.points.range(..x).next_back().map_or(0, |(_, &c)| c);
            self.points.insert(x, prev);
            if prev >= 2 {
                self.aliased_spans += 1;
            }
        }
    }

    fn coalesce_at(&mut self, x: usize) {
        let Some(&val) = self.points.get(&x) else {
            return;
        };
        let prev = self.points.range(..x).next_back().map_or(0, |(_, &c)| c);
        if val == prev {
            self.points.remove(&x);
            if val >= 2 {
                self.aliased_spans -= 1;
            }
        }
    }

    /// Updates refcounts on `[start, end)` by `+1` (`add = true`) or `-1` (`add = false`).
    /// Returns the signed change in `self.aliased_spans`.
    fn update(&mut self, start: usize, end: usize, add: bool) -> isize {
        if start >= end {
            return 0;
        }
        let before = self.aliased_spans;
        self.ensure_point(start);
        self.ensure_point(end);
        for (_, c) in self.points.range_mut(start..end) {
            let old = *c;
            let new = if add { old + 1 } else { old.saturating_sub(1) };
            if old < 2 && new >= 2 {
                self.aliased_spans += 1;
            } else if old >= 2 && new < 2 {
                self.aliased_spans -= 1;
            }
            *c = new;
        }
        self.coalesce_at(end);
        self.coalesce_at(start);
        self.aliased_spans as isize - before as isize
    }

    /// True if any physical byte in `[start, end)` is mapped by two or more virtual ranges.
    fn has_alias_in(&self, start: usize, end: usize) -> bool {
        if self.aliased_spans == 0 || start >= end {
            return false;
        }
        if self
            .points
            .range(..=start)
            .next_back()
            .is_some_and(|(_, &c)| c >= 2)
        {
            return true;
        }
        self.points
            .range((
                std::ops::Bound::Excluded(start),
                std::ops::Bound::Excluded(end),
            ))
            .any(|(_, &c)| c >= 2)
    }
}

/// Sorts and merges overlapping or adjacent `[start, end)` title ranges in place.
pub fn coalesce_ranges(ranges: &mut Vec<(usize, usize)>) {
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    for read in 0..ranges.len() {
        let (a, b) = ranges[read];
        if write > 0 && a <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(b);
        } else {
            ranges[write] = (a, b);
            write += 1;
        }
    }
    ranges.truncate(write);
}

#[derive(Default)]
struct Inner {
    pools: BTreeMap<usize, PoolInfo>,
    /// Title address of a mapping to what it shows; mappings never overlap.
    maps: BTreeMap<usize, Map>,
    /// Per-pool physical byte coverage refcounts for exact VA-alias detection.
    phys_cov: BTreeMap<usize, PhysCoverage>,
    /// Sum of `PhysCoverage::aliased_spans` across all live pools.
    total_aliased_spans: usize,
    /// Pools released since the last [`PoolTable::take_released`]: their GPU buffers must go.
    released: Vec<usize>,
    /// Counts every change to pools and mappings ([`PoolTable::generation`]).
    generation: u64,
    /// The title ranges mappings changed over, with the generation of each change, oldest first
    /// ([`PoolTable::changed_since`]); at most [`CHANGES_KEPT`]. `changes_floor`: the generation
    /// from which the log is whole.
    changes: std::collections::VecDeque<(u64, usize, usize)>,
    changes_floor: u64,
}

const CHANGES_KEPT: usize = 16_384;

/// Upper bound of the 40-bit title address space indexed by the 2-level page table.
const LIMIT_40BIT: usize = 1usize << 40;
/// Span of one L1 entry / 32 KiB L2 block (256 MiB = 4096 * 64 KiB pages).
const L1_SHIFT: usize = 28;
const L1_SPAN: usize = 1usize << L1_SHIFT;

impl Inner {
    fn phys_add(&mut self, pool: usize, start: usize, end: usize) {
        if start >= end {
            return;
        }
        let delta = self.phys_cov.entry(pool).or_default().update(start, end, true);
        self.total_aliased_spans = self.total_aliased_spans.saturating_add_signed(delta);
    }

    fn phys_sub(&mut self, pool: usize, start: usize, end: usize) {
        if start >= end {
            return;
        }
        if let Some(cov) = self.phys_cov.get_mut(&pool) {
            let delta = cov.update(start, end, false);
            self.total_aliased_spans = self.total_aliased_spans.saturating_add_signed(delta);
            if cov.points.is_empty() {
                self.phys_cov.remove(&pool);
            }
        }
    }

    fn dirty_l2_blocks(&self, since_gen: u64) -> Option<Vec<u16>> {
        if since_gen < self.changes_floor {
            return None;
        }
        if since_gen >= self.generation {
            return Some(Vec::new());
        }
        let mut seen = [0u64; 64];
        let first = self.changes.partition_point(|c| c.0 <= since_gen);
        for &(_, start, end) in self.changes.range(first..) {
            let s = start.min(LIMIT_40BIT);
            let e = end.min(LIMIT_40BIT);
            if s < e {
                let b0 = s >> L1_SHIFT;
                let b1 = (e - 1) >> L1_SHIFT;
                for b in b0..=b1 {
                    seen[b >> 6] |= 1u64 << (b & 63);
                }
            }
        }
        let mut out = Vec::new();
        for (word_idx, &word) in seen.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push((word_idx * 64 + bit) as u16);
            }
        }
        Some(out)
    }

    fn mappings_in_l2_block(&self, l1: u16) -> Vec<super::addr::Mapping> {
        let block_start = (l1 as usize) << L1_SHIFT;
        let block_end = block_start.saturating_add(L1_SPAN);
        let first = self
            .maps
            .range(..block_start)
            .next_back()
            .filter(|&(&a, m)| a.saturating_add(m.len) > block_start)
            .map(|(&a, _)| a)
            .unwrap_or(block_start);
        self.maps
            .range(first..block_end)
            .filter_map(|(&at, m)| {
                let pool = self.pools.get(&m.pool)?;
                Some(super::addr::Mapping {
                    at: at as u64,
                    len: m.len as u64,
                    pool: pool.id,
                    base: pool.base,
                    pool_len: pool.len as u64,
                    offset: m.offset as u64,
                })
            })
            .collect()
    }

    fn note_change(&mut self, start: usize, end: usize) {
        if self.changes.len() == CHANGES_KEPT
            && let Some((g, ..)) = self.changes.pop_front()
        {
            self.changes_floor = g;
        }
        self.changes.push_back((self.generation, start, end));
    }

    /// Removes `[at, at + len)` from the mappings, keeping what is left of any it cuts.
    fn cut(&mut self, at: usize, len: usize) {
        self.generation += 1;
        let end = at.saturating_add(len);
        // Only the immediate predecessor can overlap the start of the cut.
        let mut preceding = self
            .maps
            .range(..at)
            .next_back()
            .filter(|&(&a, m)| a + m.len > at)
            .map(|(&a, _)| a);
        while let Some(a) = preceding
            .take()
            .or_else(|| self.maps.range(at..end).next().map(|(&a, _)| a))
        {
            let m = self.maps.remove(&a).expect("overlapping mapping");
            if m.len > 0 {
                let lo = a.max(at);
                let hi = (a + m.len).min(end);
                if lo < hi {
                    let p_lo = m.offset.saturating_add(lo - a);
                    let p_hi = m.offset.saturating_add(hi - a);
                    self.phys_sub(m.pool, p_lo, p_hi);
                }
            }
            if a < at {
                self.maps.insert(a, Map { len: at - a, ..m });
            }
            if a + m.len > end {
                let cut = end - a;
                self.maps.insert(
                    end,
                    Map {
                        len: m.len - cut,
                        offset: m.offset + cut,
                        ..m
                    },
                );
                break;
            }
        }
    }
}

/// A contiguous linear title-to-host mapping valid for the lifetime of a [`PoolReadView`].
#[derive(Clone, Copy)]
pub(in crate::native) struct LinearRange {
    title_start: usize,
    title_end: usize,
    host_base: usize,
}

impl LinearRange {
    #[inline(always)]
    pub(in crate::native) fn ptr_for(&self, addr: usize, end: usize) -> Option<*const u8> {
        (addr >= self.title_start && end <= self.title_end)
            .then(|| (self.host_base + (addr - self.title_start)) as *const u8)
    }
}

/// Read-locked view over [`PoolTable`] mappings shared across threads inside [`PoolTable::with_read_view`].
pub(in crate::native) struct PoolReadView<'a>(&'a Inner);

impl PoolReadView<'_> {
    #[inline(always)]
    pub(in crate::native) fn generation(&self) -> u64 {
        self.0.generation
    }

    /// Resolves a contiguous linear mapping covering `[addr, addr + len)` under the already-held
    /// read lock, returning the full maximal `[title_start, title_end)` run for caller TLB reuse.
    #[inline]
    pub(in crate::native) fn linear_range(&self, addr: u64, len: u64) -> Option<LinearRange> {
        let (addr, len) = (
            usize::try_from(addr).ok()?,
            usize::try_from(len.max(1)).ok()?,
        );
        let (&at, m) = self.0.maps.range(..=addr).next_back()?;
        if addr >= at + m.len {
            return None;
        }
        let end = addr.checked_add(len)?;
        let (mut title_end, mut pool_end) = (at + m.len, m.offset + m.len);
        while end > title_end {
            let next = self.0.maps.get(&title_end)?;
            if next.len == 0 || next.pool != m.pool || next.offset != pool_end {
                return None;
            }
            title_end += next.len;
            pool_end += next.len;
        }
        let pool = self.0.pools.get(&m.pool)?;
        Some(LinearRange {
            title_start: at,
            title_end,
            host_base: pool.base + m.offset,
        })
    }
}

static NEXT_POOL_TABLE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The title page to pool table. Thread safe: the observer is called from title threads.
pub struct PoolTable {
    id: u64,
    inner: RwLock<Inner>,
    /// Separate mutex for cached [`PoolTable::signature`]s so readers only take `inner.read()`.
    signatures: Mutex<(u64, baremetal_core::fast_hash::HashMap<(usize, usize), Option<u64>>)>,
    has_released: AtomicBool,
    /// True whenever two or more distinct title VA ranges currently alias the same physical pool bytes.
    has_va_aliases: AtomicBool,
    published_generation: std::sync::atomic::AtomicU64,
    #[cfg(target_os = "macos")]
    mapping_hull: [std::sync::atomic::AtomicUsize; 2],
}

impl Default for PoolTable {
    fn default() -> Self {
        Self {
            id: NEXT_POOL_TABLE_ID.fetch_add(1, Ordering::Relaxed),
            inner: RwLock::default(),
            signatures: Mutex::default(),
            has_released: AtomicBool::new(false),
            has_va_aliases: AtomicBool::new(false),
            published_generation: std::sync::atomic::AtomicU64::new(0),
            #[cfg(target_os = "macos")]
            mapping_hull: [
                std::sync::atomic::AtomicUsize::new(0),
                std::sync::atomic::AtomicUsize::new(0),
            ],
        }
    }
}

impl PoolTable {
    #[inline]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
    fn read(&self) -> RwLockReadGuard<'_, Inner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, Inner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether any two title virtual address ranges currently alias the same physical pool page.
    /// Lock-free atomic read: when `false`, disjoint title VA spans are guaranteed to refer to
    /// disjoint physical pool memory.
    #[inline]
    pub fn has_va_aliases(&self) -> bool {
        self.has_va_aliases.load(Ordering::Acquire)
    }

    /// Exact per-range check: true only if some mapped physical page backing `[at, at + len)` is
    /// simultaneously mapped at another title virtual address. Returns `false` immediately when
    /// no aliases exist anywhere (`!has_va_aliases()`).
    pub fn range_has_va_alias(&self, at: usize, len: usize) -> bool {
        if len == 0 || !self.has_va_aliases() {
            return false;
        }
        let end = at.saturating_add(len);
        let g = self.read();
        if g.total_aliased_spans == 0 {
            return false;
        }
        if let Some((&m_at, m)) = g.maps.range(..=at).next_back() {
            let m_end = m_at.saturating_add(m.len);
            if m_end > at {
                let ov_lo = at - m_at;
                let ov_hi = end.min(m_end) - m_at;
                if g.phys_cov
                    .get(&m.pool)
                    .is_some_and(|cov| cov.has_alias_in(m.offset + ov_lo, m.offset + ov_hi))
                {
                    return true;
                }
            }
        }
        for (&m_at, m) in g.maps.range((
            std::ops::Bound::Excluded(at),
            std::ops::Bound::Excluded(end),
        )) {
            let m_end = m_at.saturating_add(m.len);
            let ov_hi = end.min(m_end) - m_at;
            if g.phys_cov
                .get(&m.pool)
                .is_some_and(|cov| cov.has_alias_in(m.offset, m.offset + ov_hi))
            {
                return true;
            }
        }
        false
    }

    /// Sorted L1/L2 block indices (`0..4096`, each a 256 MiB title VA window / 32 KiB L2 block)
    /// whose mappings changed after `since_gen`, or `None` if the change log no longer reaches
    /// back to `since_gen` (caller must perform a full page-table build).
    pub fn changed_l2_blocks(&self, since_gen: u64) -> Option<Vec<u16>> {
        if since_gen == self.generation_published() {
            return Some(Vec::new());
        }
        self.read().dirty_l2_blocks(since_gen)
    }

    /// Atomic single-lock snapshot of `(generation, dirty_l2_blocks_with_mappings)` since
    /// `since_gen`. Returns `(gen, None)` when the change log wrapped past `since_gen`.
    pub(super) fn l2_diff_since(
        &self,
        since_gen: u64,
    ) -> (u64, Option<Vec<(u16, Vec<super::addr::Mapping>)>>) {
        if since_gen == self.generation_published() {
            return (since_gen, Some(Vec::new()));
        }
        let g = self.read();
        let generation = g.generation;
        let Some(blocks) = g.dirty_l2_blocks(since_gen) else {
            return (generation, None);
        };
        let entries = blocks
            .into_iter()
            .map(|l1| (l1, g.mappings_in_l2_block(l1)))
            .collect();
        (generation, Some(entries))
    }

    /// Snapshot of `(generation, mappings)` in [`super::addr::Mapping`] form without cloning
    /// [`PoolInfo`]s.
    pub(super) fn mappings_addr(&self) -> (u64, Vec<super::addr::Mapping>) {
        let g = self.read();
        let maps = g
            .maps
            .iter()
            .filter_map(|(&at, m)| {
                let pool = g.pools.get(&m.pool)?;
                Some(super::addr::Mapping {
                    at: at as u64,
                    len: m.len as u64,
                    pool: pool.id,
                    base: pool.base,
                    pool_len: pool.len as u64,
                    offset: m.offset as u64,
                })
            })
            .collect();
        (g.generation, maps)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn may_intersect_mapping(&self, at: usize, len: usize) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        at < self.mapping_hull[1].load(Relaxed)
            && at.saturating_add(len) > !self.mapping_hull[0].load(Relaxed)
    }

    /// The pool `[addr, addr + len)` lies in, and the pool-mapping address of `addr`. The range may
    /// run over several mappings when each follows the one before it both in title memory and in
    /// the same pool (the pages of one allocation are reported one mapping at a time, and titles
    /// build buffer views across them). A range over a gap, over two pools, or over mappings that
    /// are not next to each other in the pool is refused: one pointer cannot show it.
    pub fn resolve(&self, addr: u64, len: u64) -> Option<(PoolInfo, *const u8)> {
        self.with_linear_mapping(addr, len, |pool, ptr, _| (pool.clone(), ptr))
    }

    /// Runs with the mapped pool held stable against observer changes. The mapping version
    /// changes when any byte in the range is remapped, even to the same physical pages.
    pub(super) fn with_linear_mapping<T>(
        &self, addr: u64, len: u64, use_mapping: impl FnOnce(&PoolInfo, *const u8, u64) -> T,
    ) -> Option<T> {
        let (addr, len) = (
            usize::try_from(addr).ok()?,
            usize::try_from(len.max(1)).ok()?,
        );
        let g = self.read();
        let (&at, m) = g.maps.range(..=addr).next_back()?;
        if addr >= at + m.len {
            return None;
        }
        let end = addr.checked_add(len)?;
        let (mut title_end, mut pool_end) = (at + m.len, m.offset + m.len);
        let mut mapped_at = m.mapped_at;
        while end > title_end {
            let next = g.maps.get(&title_end)?;
            // An empty mapping continues nothing: without this the walk would not advance.
            if next.len == 0 || next.pool != m.pool || next.offset != pool_end {
                return None;
            }
            title_end += next.len;
            pool_end += next.len;
            mapped_at = mapped_at.max(next.mapped_at);
        }
        let pool = g.pools.get(&m.pool)?;
        Some(use_mapping(pool, (pool.base + m.offset + (addr - at)) as *const u8, mapped_at))
    }

    /// Runs `f` under one shared `PoolTable` read lock so batched/parallel callers can resolve
    /// many ranges with a local TLB instead of re-acquiring the `RwLock` per range.
    pub(in crate::native) fn with_read_view<T>(&self, f: impl FnOnce(&PoolReadView<'_>) -> T) -> T {
        let g = self.read();
        let view = PoolReadView(&g);
        f(&view)
    }

    /// The mappings over `[start, end)`, cut to it, in title order: `(title address, length,
    /// pool id, the address of those bytes in the pool's own mapping)`. Mappings of pools the
    /// table does not know are left out, as are empty ones.
    pub fn covering(&self, start: usize, end: usize) -> Vec<(usize, usize, usize, usize)> {
        let g = self.read();
        let first = g
            .maps
            .range(..start)
            .next_back()
            .filter(|&(&at, m)| at + m.len > start)
            .map(|(&at, _)| at)
            .unwrap_or(start);
        g.maps
            .range(first..end)
            .filter_map(|(&at, m)| {
                let pool = g.pools.get(&m.pool)?;
                let (from, to) = (at.max(start), (at + m.len).min(end));
                (from < to).then(|| (from, to - from, m.pool, pool.base + m.offset + (from - at)))
            })
            .collect()
    }

    /// Mapped `(pool.id, offset, len)` chunks covering `[addr, addr + len)`, coalescing adjacent
    /// contiguous chunks in the same pool. Unmapped gaps are skipped cleanly.
    pub fn pool_ranges(&self, addr: u64, len: u64) -> Vec<(usize, u64, u64)> {
        let Ok(addr) = usize::try_from(addr) else {
            return Vec::new();
        };
        let Ok(len) = usize::try_from(len) else {
            return Vec::new();
        };
        let Some(end) = addr.checked_add(len) else {
            return Vec::new();
        };
        if len == 0 {
            return Vec::new();
        }
        #[cfg(test)]
        POOL_RANGES_ASKED.with(|n| n.set(n.get() + 1));
        let g = self.read();
        let start_map = g
            .maps
            .range(..addr)
            .next_back()
            .filter(|&(&a, m)| a + m.len > addr)
            .map(|(&a, _)| a)
            .unwrap_or(addr);
        let mut out: Vec<(usize, u64, u64)> = Vec::new();
        for (&a, m) in g.maps.range(start_map..end) {
            if !g.pools.contains_key(&m.pool) {
                continue;
            }
            let lo = addr.max(a);
            let hi = end.min(a + m.len);
            if lo < hi {
                let off = (m.offset + (lo - a)) as u64;
                let clen = (hi - lo) as u64;
                if let Some((pid, last_off, last_len)) = out.last_mut()
                    && *pid == m.pool
                    && *last_off + *last_len == off
                {
                    *last_len += clen;
                } else {
                    out.push((m.pool, off, clen));
                }
            }
        }
        out
    }

    /// Whether any byte in `[addr, addr + len)` is currently mapped in a pool.
    pub fn any_mapped(&self, addr: u64, len: u64) -> bool {
        self.first_pool_in(addr, len).is_some()
    }

    /// Pool id of the first mapped page overlapping `[addr, addr + len)`, if any.
    /// Used for sparse/streamed placed textures whose leading mips at `addr` are unmapped
    /// while their coarse mip tail is already mapped in a pool.
    pub fn first_pool_in(&self, addr: u64, len: u64) -> Option<usize> {
        let addr = usize::try_from(addr).ok()?;
        let len = usize::try_from(len).ok()?;
        let end = addr.checked_add(len)?;
        if len == 0 {
            return None;
        }
        let g = self.read();
        if let Some((&a, m)) = g.maps.range(..addr).next_back()
            && a + m.len > addr
            && g.pools.contains_key(&m.pool)
        {
            return Some(m.pool);
        }
        g.maps
            .range(addr..end)
            .find(|(_, m)| g.pools.contains_key(&m.pool))
            .map(|(_, m)| m.pool)
    }

    /// Resolves the contiguous mapped prefix of `[addr, addr + len)`: returns
    /// [`ResolvedPrefix::Linear`] when all mapped pages up to `addr + len` (or the first unmapped
    /// gap) follow linearly in one pool, or [`ResolvedPrefix::Scattered`] with the mapped prefix
    /// byte length when they cross non-adjacent pool offsets or multiple pools without a gap.
    pub fn resolve_prefix(&self, addr: u64, len: u64) -> Option<ResolvedPrefix> {
        let (addr, len) = (
            usize::try_from(addr).ok()?,
            usize::try_from(len.max(1)).ok()?,
        );
        let g = self.read();
        let (&at, m) = g.maps.range(..=addr).next_back()?;
        if addr >= at + m.len {
            return None;
        }
        let pool = g.pools.get(&m.pool)?;
        let end = addr.saturating_add(len);
        let (mut title_end, mut pool_end) = (at + m.len, m.offset + m.len);
        let mut linear = true;
        while end > title_end {
            let Some(next) = g
                .maps
                .get(&title_end)
                .filter(|n| n.len > 0 && g.pools.contains_key(&n.pool))
            else {
                break;
            };
            if next.pool != m.pool || next.offset != pool_end {
                linear = false;
            }
            title_end += next.len;
            pool_end = next.offset + next.len;
        }
        if linear {
            Some(ResolvedPrefix::Linear(
                pool.clone(),
                (pool.base + m.offset + (addr - at)) as *const u8,
            ))
        } else {
            Some(ResolvedPrefix::Scattered((title_end.min(end) - addr) as u64))
        }
    }

    /// What the title maps at `[addr, addr + len)`, as a number that changes when any mapping in
    /// it does: a hash of the mappings it crosses (title address, length, pool, offset), which
    /// must follow one another in title addresses. `None` where part of it is not mapped.
    pub fn signature(&self, addr: u64, len: u64) -> Option<u64> {
        use std::hash::Hasher;
        let (addr, len) = (usize::try_from(addr).ok()?, usize::try_from(len.max(1)).ok()?);
        let end = addr.checked_add(len)?;
        let g = self.read();
        let generation = g.generation;
        {
            let sigs = self.signatures.lock().unwrap_or_else(|e| e.into_inner());
            if sigs.0 == generation
                && let Some(&known) = sigs.1.get(&(addr, len))
            {
                return known;
            }
        }
        let walk = |g: &Inner| -> Option<u64> {
            let (&at, m) = g.maps.range(..=addr).next_back()?;
            if addr >= at + m.len {
                return None;
            }
            let mut h = std::collections::hash_map::DefaultHasher::new();
            hash_mapping(&mut h, at, m.len, m.pool, m.offset);
            let mut title_end = at + m.len;
            while end > title_end {
                let next = g.maps.get(&title_end).filter(|n| n.len > 0)?;
                hash_mapping(&mut h, title_end, next.len, next.pool, next.offset);
                title_end += next.len;
            }
            Some(h.finish())
        };
        let signature = walk(&g);
        drop(g);
        let mut sigs = self.signatures.lock().unwrap_or_else(|e| e.into_inner());
        if sigs.0 != generation {
            sigs.0 = generation;
            sigs.1.clear();
        }
        if sigs.1.len() < 1 << 16 {
            sigs.1.insert((addr, len), signature);
        }
        signature
    }

    /// The same hash as `signature` for a range wholly within this captured mapping.
    pub(super) fn single_mapping_signature(m: &super::addr::Mapping) -> u64 {
        use std::hash::Hasher;
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        hash_mapping(&mut hash, m.at as usize, m.len as usize, m.pool, m.offset as usize);
        hash.finish()
    }

    /// A number that changes whenever a pool or a mapping does: what a table built from
    /// [`PoolTable::mappings`] is current for.
    pub fn generation(&self) -> u64 {
        self.generation_published()
    }

    /// The title ranges whose mappings changed after generation `since` (merged, sorted), or
    /// `None` when the log no longer reaches back that far.
    pub fn changed_since(&self, since: u64) -> Option<Vec<(usize, usize)>> {
        let g = self.read();
        if since < g.changes_floor {
            return None;
        }
        let first = g.changes.partition_point(|c| c.0 <= since);
        let mut r: Vec<(usize, usize)> = g.changes.range(first..).map(|c| (c.1, c.2)).collect();
        drop(g);
        coalesce_ranges(&mut r);
        Some(r)
    }

    fn generation_published(&self) -> u64 {
        self.published_generation.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Delta change ranges since `since_gen` if the log still covers `since_gen` and affects at
    /// most `max_pages` 64 KiB pages; returns `(generation, Some(ranges))` or `(generation, None)`.
    fn tlb_delta_since(
        &self,
        since_gen: u64,
        max_pages: usize,
    ) -> (u64, Option<Vec<(usize, usize)>>) {
        let g = self.read();
        let generation = g.generation;
        if since_gen < g.changes_floor {
            return (generation, None);
        }
        if since_gen >= generation {
            return (generation, Some(Vec::new()));
        }
        let first = g.changes.partition_point(|c| c.0 <= since_gen);
        let mut pages = 0usize;
        let mut ranges = Vec::new();
        for &(_, start, end) in g.changes.range(first..) {
            if start < end {
                let p0 = start >> TLB_PAGE_SHIFT;
                let p1 = (end - 1) >> TLB_PAGE_SHIFT;
                pages = pages.saturating_add(p1 - p0 + 1);
                if pages > max_pages {
                    return (generation, None);
                }
                ranges.push((start, end));
            }
        }
        (generation, Some(ranges))
    }

    /// Resolves a single 64 KiB aligned virtual page `vp = va >> 16` for [`PoolTlb`].
    fn tlb_resolve_page(&self, vp: u64) -> (u64, TlbSlot) {
        let Some(page_start) = usize::try_from(vp << TLB_PAGE_SHIFT).ok() else {
            return (self.generation(), TlbSlot::UNMAPPED);
        };
        let Some(page_end) = page_start.checked_add(TLB_PAGE_SIZE as usize) else {
            return (self.generation(), TlbSlot::COMPLEX);
        };
        let g = self.read();
        let generation = g.generation;
        if let Some((&at, m)) = g.maps.range(..=page_start).next_back()
            && at + m.len > page_start
        {
            if at <= page_start && at + m.len >= page_end {
                if let Some(pool) = g.pools.get(&m.pool)
                    && pool.base != 0
                {
                    let pool_offset = (m.offset + (page_start - at)) as u64;
                    if pool_offset.saturating_add(TLB_PAGE_SIZE) <= pool.len as u64
                        && let Some(host_base) = pool.base.checked_add(pool_offset as usize)
                        && host_base >= TLB_HOST_BASE_MIN
                    {
                        return (
                            generation,
                            TlbSlot {
                                host_base,
                                pool: pool.id,
                            },
                        );
                    }
                }
                return (generation, TlbSlot::COMPLEX);
            }
            return (generation, TlbSlot::COMPLEX);
        }
        // No predecessor covers `page_start`; check if any mapping begins inside `[page_start, page_end)`.
        if g.maps.range(page_start..page_end).next().is_some() {
            return (generation, TlbSlot::COMPLEX);
        }
        (generation, TlbSlot::UNMAPPED)
    }

    /// The mapping containing title address `addr`, if any, without copying the table.
    pub(crate) fn mapping_at(&self, addr: u64) -> Option<super::addr::Mapping> {
        let addr_usize = usize::try_from(addr).ok()?;
        let g = self.read();
        let (&at, m) = g.maps.range(..=addr_usize).next_back()?;
        if addr_usize - at >= m.len {
            return None;
        }
        let pool = g.pools.get(&m.pool)?;
        Some(super::addr::Mapping {
            at: at as u64,
            len: m.len as u64,
            pool: pool.id,
            base: pool.base,
            pool_len: pool.len as u64,
            offset: m.offset as u64,
        })
    }

    /// Every mapping, by title address: `(at, len, pool, offset in the pool)`.
    pub fn mappings(&self) -> (u64, Vec<(usize, usize, PoolInfo, usize)>) {
        let g = self.read();
        let maps = g
            .maps
            .iter()
            .filter_map(|(&at, m)| Some((at, m.len, g.pools.get(&m.pool)?.clone(), m.offset)))
            .collect();
        (g.generation, maps)
    }

    /// Whether a pool was released that [`Self::take_released`] has not handed out yet.
    pub fn released_pending(&self) -> bool {
        self.has_released.load(Ordering::Acquire)
    }

    /// Pools released since the last call; the host drops their buffers.
    pub fn take_released(&self) -> Vec<usize> {
        if !self.has_released.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut g = self.write();
        self.has_released.store(false, Ordering::Release);
        std::mem::take(&mut g.released)
    }

    /// Reads `[addr, addr + out.len())` across the title-address spans mapped in this table,
    /// coalescing adjacent mappings (even across different pools or out-of-order physical pages)
    /// into one `read_span` call each and zeroing unmapped gaps without calling `read_span` or
    /// querying VM regions. Returns `None` when no mapping overlaps `[addr, addr + out.len())`,
    /// `Some(true)` when the entire range was mapped and read cleanly, and `Some(false)` when part
    /// of the range was unmapped or `read_span` reported a partial/failed span.
    pub fn read_mapped_with(
        &self,
        addr: usize,
        out: &mut [u8],
        mut read_span: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<bool> {
        if out.is_empty() {
            return Some(true);
        }
        let end = addr.checked_add(out.len())?;
        let mut inline = [(0usize, 0usize); 8];
        let mut inline_len = 0usize;
        let mut extra: Vec<(usize, usize)> = Vec::new();
        {
            let g = self.read();
            let before = g
                .maps
                .range(..addr)
                .next_back()
                .filter(|&(&a, m)| a.saturating_add(m.len) > addr);
            for (&a, m) in before.into_iter().chain(g.maps.range(addr..end)) {
                if m.len == 0 || !g.pools.contains_key(&m.pool) {
                    continue;
                }
                let start = addr.max(a);
                let stop = end.min(a.saturating_add(m.len));
                if start >= stop {
                    continue;
                }
                let merged = if !extra.is_empty() {
                    extra.last_mut()
                } else if inline_len > 0 {
                    Some(&mut inline[inline_len - 1])
                } else {
                    None
                };
                if let Some(last) = merged.filter(|last| last.1 == start) {
                    last.1 = stop;
                } else if inline_len < inline.len() {
                    inline[inline_len] = (start, stop);
                    inline_len += 1;
                } else {
                    extra.push((start, stop));
                }
            }
            if inline_len == 0 {
                return None;
            }
        }
        let mut cur = addr;
        let mut whole = true;
        for &(start, stop) in inline[..inline_len].iter().chain(extra.iter()) {
            if cur < start {
                out[cur - addr..start - addr].fill(0);
                whole = false;
            }
            if !read_span(start, &mut out[start - addr..stop - addr]) {
                whole = false;
            }
            cur = stop;
        }
        if cur < end {
            out[cur - addr..].fill(0);
            whole = false;
        }
        Some(whole)
    }

    /// Reads `[addr, addr + out.len())` directly from pool backing memory in `PLAIN_READ_MAX`
    /// chunks when pools back the range, zeroing unmapped gaps and invoking `fallback_span` only
    /// for mapped segments whose pool lacks a host `base`.
    ///
    /// Returns `None` without modifying `out` when no pool mapping overlaps `[addr, end)`,
    /// `Some(true)` when every byte was mapped and read cleanly, and `Some(false)` otherwise.
    pub fn read_mapped_plain(
        &self,
        addr: usize,
        out: &mut [u8],
        mut fallback_span: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<bool> {
        if out.is_empty() {
            return Some(true);
        }
        let end = addr.checked_add(out.len())?;
        let mut any_mapping = false;
        let mut whole = true;
        #[cfg(target_os = "macos")]
        let mut plain_spans = 0u64;
        let mut chunk_start = addr;
        let mut fallbacks: Vec<(usize, usize)> = Vec::new();
        while chunk_start < end {
            let chunk_end = end.min(chunk_start.saturating_add(PLAIN_READ_MAX));
            fallbacks.clear();
            let mut cur = chunk_start;
            let mut next_chunk = chunk_end;
            {
                let g = self.read();
                let before = g
                    .maps
                    .range(..chunk_start)
                    .next_back()
                    .filter(|&(&a, m)| a.saturating_add(m.len) > chunk_start);
                for (&a, m) in before.into_iter().chain(g.maps.range(chunk_start..chunk_end)) {
                    let Some(pool) = (m.len > 0).then(|| g.pools.get(&m.pool)).flatten() else {
                        continue;
                    };
                    let start = chunk_start.max(a).max(cur);
                    let stop = chunk_end.min(a.saturating_add(m.len));
                    if start >= stop {
                        continue;
                    }
                    if !any_mapping {
                        if start > addr {
                            out[..start - addr].fill(0);
                            whole = false;
                        }
                        any_mapping = true;
                    } else if cur < start {
                        out[cur - addr..start - addr].fill(0);
                        whole = false;
                    }
                    let rel = start - a;
                    let seg_len = stop - start;
                    if pool.base != 0
                        && let Some(pool_off) = m.offset.checked_add(rel)
                        && pool_off.checked_add(seg_len).is_some_and(|e| e <= pool.len)
                    {
                        // SAFETY: `pool.base + pool_off..+seg_len` is inside the pool's live
                        // read-write mapping held stable while `g` is held.
                        unsafe {
                            copy_volatile(
                                (pool.base + pool_off) as *const u8,
                                &mut out[start - addr..stop - addr],
                            );
                        }
                        #[cfg(target_os = "macos")]
                        {
                            plain_spans += 1;
                        }
                    } else {
                        fallbacks.push((start, stop));
                    }
                    cur = stop;
                }
                if !any_mapping {
                    match g.maps.range(chunk_end..end).next() {
                        Some((&next_a, _)) => next_chunk = next_a,
                        None => return None,
                    }
                }
            }
            if any_mapping && cur < chunk_end {
                out[cur - addr..chunk_end - addr].fill(0);
                whole = false;
            }
            for &(start, stop) in &fallbacks {
                if !fallback_span(start, &mut out[start - addr..stop - addr]) {
                    whole = false;
                }
            }
            chunk_start = next_chunk;
        }
        #[cfg(target_os = "macos")]
        if plain_spans > 0 {
            baremetal_metal::frame_time::count(
                baremetal_metal::frame_time::Metric::PlainReads,
                plain_spans,
            );
        }
        any_mapping.then_some(whole)
    }

    /// Streams `[addr, addr + size)` in `scratch.len().min(PLAIN_READ_MAX)` chunks directly from
    /// pool backing memory into `scratch` and feeds each chunk to `on_chunk` outside the lock.
    ///
    /// Returns `None` without calling `on_chunk` when `scratch` is empty, no mapping overlaps the
    /// range, or any overlapping pool lacks a host `base`. Otherwise returns `Some(whole)` once
    /// all bytes are visited or `on_chunk` returns `ControlFlow::Break(())`.
    pub fn visit_mapped_plain(
        &self,
        addr: usize,
        size: usize,
        scratch: &mut [u8],
        mut on_chunk: impl FnMut(&[u8]) -> std::ops::ControlFlow<()>,
    ) -> Option<bool> {
        if size == 0 {
            return Some(true);
        }
        if scratch.is_empty() {
            return None;
        }
        let end = addr.checked_add(size)?;
        {
            let g = self.read();
            let before = g
                .maps
                .range(..addr)
                .next_back()
                .filter(|&(&a, m)| a.saturating_add(m.len) > addr);
            let mut any = false;
            for (&a, m) in before.into_iter().chain(g.maps.range(addr..end)) {
                let Some(pool) = (m.len > 0).then(|| g.pools.get(&m.pool)).flatten() else {
                    continue;
                };
                let start = addr.max(a);
                let stop = end.min(a.saturating_add(m.len));
                if start >= stop {
                    continue;
                }
                let rel = start - a;
                let seg_len = stop - start;
                if pool.base == 0
                    || m.offset
                        .checked_add(rel)
                        .and_then(|o| o.checked_add(seg_len))
                        .is_none_or(|e| e > pool.len)
                {
                    return None;
                }
                any = true;
            }
            if !any {
                return None;
            }
        }
        let chunk_cap = scratch.len().min(PLAIN_READ_MAX);
        let mut whole = true;
        #[cfg(target_os = "macos")]
        let mut plain_spans = 0u64;
        let mut chunk_start = addr;
        while chunk_start < end {
            let chunk_end = end.min(chunk_start.saturating_add(chunk_cap));
            let n = chunk_end - chunk_start;
            let buf = &mut scratch[..n];
            let mut cur = chunk_start;
            {
                let g = self.read();
                let before = g
                    .maps
                    .range(..chunk_start)
                    .next_back()
                    .filter(|&(&a, m)| a.saturating_add(m.len) > chunk_start);
                for (&a, m) in before.into_iter().chain(g.maps.range(chunk_start..chunk_end)) {
                    let Some(pool) = (m.len > 0).then(|| g.pools.get(&m.pool)).flatten() else {
                        continue;
                    };
                    let start = chunk_start.max(a).max(cur);
                    let stop = chunk_end.min(a.saturating_add(m.len));
                    if start >= stop {
                        continue;
                    }
                    if cur < start {
                        buf[cur - chunk_start..start - chunk_start].fill(0);
                        whole = false;
                    }
                    let rel = start - a;
                    let seg_len = stop - start;
                    if pool.base != 0
                        && let Some(pool_off) = m.offset.checked_add(rel)
                        && pool_off.checked_add(seg_len).is_some_and(|e| e <= pool.len)
                    {
                        // SAFETY: `pool.base + pool_off..+seg_len` is inside the pool's live
                        // read-write mapping held stable while `g` is held.
                        unsafe {
                            copy_volatile(
                                (pool.base + pool_off) as *const u8,
                                &mut buf[start - chunk_start..stop - chunk_start],
                            );
                        }
                        #[cfg(target_os = "macos")]
                        {
                            plain_spans += 1;
                        }
                    } else {
                        buf[start - chunk_start..stop - chunk_start].fill(0);
                        whole = false;
                    }
                    cur = stop;
                }
            }
            if cur < chunk_end {
                buf[cur - chunk_start..n].fill(0);
                whole = false;
            }
            if on_chunk(buf).is_break() {
                break;
            }
            chunk_start = chunk_end;
        }
        #[cfg(target_os = "macos")]
        if plain_spans > 0 {
            baremetal_metal::frame_time::count(
                baremetal_metal::frame_time::Metric::PlainReads,
                plain_spans,
            );
        }
        Some(whole)
    }

    /// Copies `[addr, addr + out.len())` of title memory out of the pool's own mapping when one
    /// pool shows all of it in one contiguous run ([`Self::with_linear_mapping`]); false when it
    /// does not (unmapped bytes, two pools, a gap), when `out` is empty or longer than
    /// [`PLAIN_READ_MAX`], or when the pool has no mapping of its own. The caller then reads the
    /// way it did before (`safe_read`'s kernel call), so a refusal changes nothing.
    ///
    /// Why it is safe without a kernel check: the copy runs while `inner` is held. A pool's own
    /// mapping is never moved, protected or unmapped before `pool_released`, which needs `inner`,
    /// and the runtime unmaps it only after that call returns (or later, at `let_go_of_pool`). So
    /// the bytes stay mapped and readable for the whole copy. The title's view of the pool at
    /// `addr` may change meanwhile; then the copy shows the bytes it showed a moment before, as a
    /// kernel read that ran a moment earlier would.
    ///
    /// What differs from the kernel read: a title view the title protected against reads (none is
    /// known) reads as its bytes here, which is what the GPU sees through the pool's buffer.
    pub fn read_plain(&self, addr: usize, out: &mut [u8]) -> bool {
        if out.is_empty() || out.len() > PLAIN_READ_MAX {
            return false;
        }
        self.with_linear_mapping(addr as u64, out.len() as u64, |pool, src, _| {
            if pool.base == 0 {
                return false;
            }
            // SAFETY: `src` points into the pool's own read-write mapping for `out.len()` bytes
            // (`with_linear_mapping` walked mappings covering the whole range in that pool), and
            // the mapping stays mapped while `inner` is held (see above). Title threads and the
            // GPU may store into those bytes concurrently: volatile reads take whatever is there
            // and never let the compiler assume the memory is unchanged. `[u8; N]` has alignment 1.
            unsafe { copy_volatile(src, out) };
            true
        }) == Some(true)
    }

    /// Reads multiple small `sample_len`-byte windows at `offsets` relative to `addr` under a
    /// single [`Self::read`] lock, feeding each window to `seen` until it returns `Break(())` or
    /// all windows are visited.
    ///
    /// Returns `false` (without ever calling `seen`) if any window cannot be served from a single
    /// pool mapping with non-zero host `base`, so callers can fall back to [`super::safe_read`].
    pub fn read_plain_samples(
        &self,
        addr: usize,
        size: usize,
        offsets: &[usize],
        sample_len: usize,
        scratch: &mut [u8],
        mut seen: impl FnMut(&[u8]) -> std::ops::ControlFlow<()>,
    ) -> bool {
        if size == 0 || offsets.is_empty() {
            return true;
        }
        // Pre-validate every offset so an out-of-bounds offset never underflows or invokes `seen`.
        if offsets.iter().any(|&off| off > size) {
            return false;
        }
        let Some(end) = addr.checked_add(size) else {
            return false;
        };
        let count_hits = |_visited: usize| {
            #[cfg(target_os = "macos")]
            if _visited > 0 {
                baremetal_metal::frame_time::count(
                    baremetal_metal::frame_time::Metric::PlainReads,
                    _visited as u64,
                );
            }
        };
        let g = self.read();
        // Fast path: the entire range lives in one contiguous pool mapping.
        if let Some((&at, m)) = g.maps.range(..=addr).next_back()
            && m.len > 0
            && addr >= at
            && end <= at.saturating_add(m.len)
            && let Some(pool) = g.pools.get(&m.pool)
            && pool.base != 0
        {
            let base = pool.base + m.offset + (addr - at);
            let mut visited = 0usize;
            for &off in offsets {
                let Some(rem) = size.checked_sub(off) else {
                    return false;
                };
                let n = sample_len.min(rem).min(scratch.len());
                // SAFETY: `off < size` and `base..base + size` sits inside one pool mapping held
                // stable under `g`; `copy_volatile` reads at byte granularity.
                unsafe { copy_volatile((base + off) as *const u8, &mut scratch[..n]) };
                visited += 1;
                if seen(&scratch[..n]).is_break() {
                    break;
                }
            }
            count_hits(visited);
            return true;
        }
        // Scatter-mapped fallback: resolve every sample window onto the stack before invoking
        // `seen`, so any missing/partial page aborts cleanly before any callback fires.
        if offsets.len() > 64 {
            return false;
        }
        let mut ptrs = [(std::ptr::null::<u8>(), 0usize); 64];
        let mut cached: Option<(usize, usize, usize)> = None;
        for (slot, &off) in ptrs.iter_mut().zip(offsets.iter()) {
            let Some(sample_addr) = addr.checked_add(off) else {
                return false;
            };
            let Some(rem) = size.checked_sub(off) else {
                return false;
            };
            let n = sample_len.min(rem).min(scratch.len());
            let Some(sample_end) = sample_addr.checked_add(n) else {
                return false;
            };
            if let Some((c_at, c_end, c_base)) = cached
                && sample_addr >= c_at
                && sample_end <= c_end
            {
                *slot = ((c_base + (sample_addr - c_at)) as *const u8, n);
                continue;
            }
            let Some((&at, m)) = g.maps.range(..=sample_addr).next_back() else {
                return false;
            };
            let m_end = at.saturating_add(m.len);
            if m.len == 0 || sample_addr < at || sample_end > m_end {
                return false;
            }
            let Some(pool) = g.pools.get(&m.pool) else {
                return false;
            };
            if pool.base == 0 {
                return false;
            }
            let c_base = pool.base + m.offset;
            cached = Some((at, m_end, c_base));
            *slot = ((c_base + (sample_addr - at)) as *const u8, n);
        }
        let mut visited = 0usize;
        for &(src, n) in &ptrs[..offsets.len()] {
            // SAFETY: every `(src, n)` pair was validated against a live pool mapping held under `g`.
            unsafe { copy_volatile(src, &mut scratch[..n]) };
            visited += 1;
            if seen(&scratch[..n]).is_break() {
                break;
            }
        }
        count_hits(visited);
        true
    }

    /// Reads multiple small `sample_len`-byte probe windows at `offsets` relative to `addr` under
    /// a single [`Self::read`] lock, handling single-pool, multi-pool scatter-mapped, and
    /// partially-mapped (unmapped sparse/streaming top-mip) title GPU textures without kernel
    /// syscalls.
    ///
    /// Fail-closed soundness invariant: returns `false` (without calling `seen`) whenever
    /// `[addr, addr + size)` has zero overlapping live pool mappings or any overlapping pool lacks
    /// a valid host `base` (`pool.base == 0` / out-of-bounds offset), so non-pool readable host
    /// memory always falls back to [`super::safe_read`]. When `[addr, addr + size)` overlaps at
    /// least one live pool mapping, unmapped sample windows inside that GPU texture reservation
    /// invoke `seen(None, n)` with zero syscalls; mapped/partial windows invoke
    /// `seen(Some(&scratch[..n]), n)`.
    pub fn read_probe_samples(
        &self,
        addr: usize,
        size: usize,
        offsets: &[usize],
        sample_len: usize,
        scratch: &mut [u8],
        mut seen: impl FnMut(Option<&[u8]>, usize) -> std::ops::ControlFlow<()>,
    ) -> bool {
        if size == 0 || offsets.is_empty() {
            return true;
        }
        if scratch.is_empty() || offsets.iter().any(|&off| off >= size) {
            return false;
        }
        let Some(end) = addr.checked_add(size) else {
            return false;
        };
        let count_hits = |_visited: usize| {
            #[cfg(target_os = "macos")]
            if _visited > 0 {
                baremetal_metal::frame_time::count(
                    baremetal_metal::frame_time::Metric::PlainReads,
                    _visited as u64,
                );
            }
        };
        let g = self.read();
        // Fast path: entire `[addr, end)` lives in one contiguous pool mapping.
        if let Some((&at, m)) = g.maps.range(..=addr).next_back()
            && m.len > 0
            && addr >= at
            && end <= at.saturating_add(m.len)
            && let Some(pool) = g.pools.get(&m.pool)
            && pool.base != 0
            && m.offset
                .checked_add(addr - at)
                .and_then(|o| o.checked_add(size))
                .is_some_and(|e| e <= pool.len)
        {
            let base = pool.base + m.offset + (addr - at);
            let mut visited = 0usize;
            for &off in offsets {
                let n = sample_len.min(size - off).min(scratch.len());
                // SAFETY: `base + off..+n` sits inside the validated live pool mapping held under `g`.
                unsafe { copy_volatile((base + off) as *const u8, &mut scratch[..n]) };
                visited += 1;
                if seen(Some(&scratch[..n]), n).is_break() {
                    break;
                }
            }
            count_hits(visited);
            return true;
        }
        // Fail-closed check: `[addr, end)` must overlap at least one live pool mapping and every
        // overlapping pool must have a valid host backing range.
        let before = g
            .maps
            .range(..addr)
            .next_back()
            .filter(|&(&a, m)| a.saturating_add(m.len) > addr);
        let mut any_pool = false;
        for (&a, m) in before.into_iter().chain(g.maps.range(addr..end)) {
            let Some(pool) = (m.len > 0).then(|| g.pools.get(&m.pool)).flatten() else {
                continue;
            };
            let start = addr.max(a);
            let stop = end.min(a.saturating_add(m.len));
            if start >= stop {
                continue;
            }
            let rel = start - a;
            let seg_len = stop - start;
            if pool.base == 0
                || m.offset
                    .checked_add(rel)
                    .and_then(|o| o.checked_add(seg_len))
                    .is_none_or(|e| e > pool.len)
            {
                return false;
            }
            any_pool = true;
        }
        if !any_pool {
            return false;
        }
        // Multi-pool or partially-mapped GPU texture: read mapped spans via `copy_volatile`,
        // zero-fill partial unmapped gaps, and report fully unmapped windows as `None` (0 syscalls).
        let mut visited = 0usize;
        let mut cached: Option<(usize, usize, usize)> = None;
        for &off in offsets {
            let sample_addr = addr + off;
            let n = sample_len.min(size - off).min(scratch.len());
            let sample_end = sample_addr + n;
            if let Some((c_at, c_end, c_base)) = cached
                && sample_addr >= c_at
                && sample_end <= c_end
            {
                // SAFETY: `[sample_addr, sample_end)` lies in the cached validated mapping under `g`.
                unsafe { copy_volatile((c_base + (sample_addr - c_at)) as *const u8, &mut scratch[..n]) };
                visited += 1;
                if seen(Some(&scratch[..n]), n).is_break() {
                    break;
                }
                continue;
            }
            if let Some((&a, m)) = g.maps.range(..=sample_addr).next_back()
                && m.len > 0
                && sample_addr >= a
                && sample_end <= a.saturating_add(m.len)
                && let Some(pool) = g.pools.get(&m.pool)
                && pool.base != 0
            {
                let c_base = pool.base + m.offset;
                cached = Some((a, a.saturating_add(m.len), c_base));
                // SAFETY: validated above and held stable under `g`.
                unsafe { copy_volatile((c_base + (sample_addr - a)) as *const u8, &mut scratch[..n]) };
                visited += 1;
                if seen(Some(&scratch[..n]), n).is_break() {
                    break;
                }
                continue;
            }
            let s_before = g
                .maps
                .range(..sample_addr)
                .next_back()
                .filter(|&(&a, m)| a.saturating_add(m.len) > sample_addr);
            let mut cur = sample_addr;
            let mut any_in_sample = false;
            for (&a, m) in s_before.into_iter().chain(g.maps.range(sample_addr..sample_end)) {
                let Some(pool) = (m.len > 0).then(|| g.pools.get(&m.pool)).flatten() else {
                    continue;
                };
                let start = sample_addr.max(a).max(cur);
                let stop = sample_end.min(a.saturating_add(m.len));
                if start >= stop {
                    continue;
                }
                if cur < start {
                    scratch[cur - sample_addr..start - sample_addr].fill(0);
                }
                let rel = start - a;
                let seg_len = stop - start;
                // SAFETY: every overlapping pool mapping in `[addr, end)` was bounds-checked above.
                unsafe {
                    copy_volatile(
                        (pool.base + m.offset + rel) as *const u8,
                        &mut scratch[start - sample_addr..stop - sample_addr],
                    );
                }
                visited += 1;
                any_in_sample = true;
                cur = stop;
            }
            let flow = if any_in_sample {
                if cur < sample_end {
                    scratch[cur - sample_addr..n].fill(0);
                }
                seen(Some(&scratch[..n]), n)
            } else {
                seen(None, n)
            };
            if flow.is_break() {
                break;
            }
        }
        count_hits(visited);
        true
    }

    /// [`Self::read_plain`] of any length without holding the table's lock while copying
    /// (`BAREMETAL_POOL_READS=1`): title threads that map and unmap memory never wait for it.
    ///
    /// Why the mapping stays: the gate is taken before the lookup, so a pool the lookup finds
    /// (`pools` still holds it, so it is not released, let alone let go) cannot be let go, and so
    /// not unmapped, until the copy is done ([`let_go_of_pool`] takes the gate for writing).
    pub fn read_pool(&self, addr: usize, out: &mut [u8]) -> bool {
        let Some(end) = addr.checked_add(out.len()) else { return false };
        if out.is_empty() {
            return false;
        }
        let _gate = UNMAP_GATE.read().unwrap_or_else(|e| e.into_inner());
        // `(offset in out, pool-mapping address, length)`: a texture's pages map one by one, from
        // anywhere in a pool (or several), so the range is copied piece by piece.
        let mut pieces: Vec<(usize, usize, usize)> = Vec::with_capacity(4);
        {
            let g = self.read();
            let first = g.maps.range(..=addr).next_back().map_or(addr, |(&at, _)| at);
            let mut cur = addr;
            for (&at, m) in g.maps.range(first..end) {
                let stop = (at + m.len).min(end);
                if stop <= cur {
                    continue;
                }
                let Some(pool) = g.pools.get(&m.pool).filter(|p| p.base != 0) else { return false };
                if at > cur {
                    return false;
                }
                pieces.push((cur - addr, pool.base + m.offset + (cur - at), stop - cur));
                cur = stop;
            }
            if cur != end {
                return false;
            }
        }
        for (off, src, len) in pieces {
            // SAFETY: each piece lies in a pool's own read-write mapping (the walk above), which
            // stays mapped while the gate is held (see above). Concurrent stores by title threads
            // or the GPU are read as they come, as in `read_plain`.
            unsafe { copy_volatile(src as *const u8, &mut out[off..off + len]) };
        }
        true
    }

    /// Bytes of `[addr, addr + len)` currently mapped in a live pool, coalescing adjacent
    /// mappings like [`Self::read_mapped_with`]. 0 when no mapping overlaps the range.
    pub fn mapped_len(&self, addr: usize, len: usize) -> usize {
        let Some(end) = addr.checked_add(len) else { return 0 };
        if len == 0 {
            return 0;
        }
        let g = self.read();
        let before = g
            .maps
            .range(..addr)
            .next_back()
            .filter(|&(&a, m)| a.saturating_add(m.len) > addr);
        let mut total = 0usize;
        for (&a, m) in before.into_iter().chain(g.maps.range(addr..end)) {
            if m.len == 0 || !g.pools.contains_key(&m.pool) {
                continue;
            }
            let start = addr.max(a);
            let stop = end.min(a.saturating_add(m.len));
            if start < stop {
                total += stop - start;
            }
        }
        total
    }
}

/// The longest read [`PoolTable::read_plain`] serves. It copies while holding the pool table's
/// lock, which title threads take to map and unmap memory: 64 KiB is a few microseconds. Longer
/// reads (whole textures, in 1 MiB chunks) pay one kernel call per chunk, which is little next to
/// the copy itself.
pub const PLAIN_READ_MAX: usize = 64 << 10;

const TLB_PAGE_SHIFT: u32 = 16; // 64 KiB virtual pages
const TLB_PAGE_SIZE: u64 = 1 << TLB_PAGE_SHIFT;
const TLB_PAGE_MASK: u64 = TLB_PAGE_SIZE - 1;
const TLB_SIZE: usize = 4096;
const TLB_MASK: usize = TLB_SIZE - 1;
const TLB_EMPTY_VP: u64 = u64::MAX;
const TLB_DELTA_MAX_PAGES: usize = 256;

const TLB_HOST_UNMAPPED: usize = 0;
const TLB_HOST_COMPLEX: usize = 1;
const TLB_HOST_BASE_MIN: usize = 2;

/// Compact 16-byte page translation value:
/// - `host_base == 0`: unmapped page
/// - `host_base == 1`: partially mapped / complex page (fall back to `PoolTable::with_linear_mapping`)
/// - `host_base >= 2`: full 64 KiB linear page starting at `host_base` in `pool`
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct TlbSlot {
    host_base: usize,
    pool: usize,
}

impl TlbSlot {
    const UNMAPPED: Self = Self {
        host_base: TLB_HOST_UNMAPPED,
        pool: 0,
    };
    const COMPLEX: Self = Self {
        host_base: TLB_HOST_COMPLEX,
        pool: 0,
    };
}

/// 24-byte direct-mapped TLB entry (`4,096 * 24 = 96 KiB`, fits inside Apple Silicon 128 KiB L1D).
#[derive(Clone, Copy, Debug)]
struct TlbEntry {
    vp: u64,
    slot: TlbSlot,
}

impl TlbEntry {
    const EMPTY: Self = Self {
        vp: TLB_EMPTY_VP,
        slot: TlbSlot::UNMAPPED,
    };
}

/// 4,096-entry direct-mapped lock-free software TLB backed by a delta-synced Fibonacci-hashed
/// `FlatPageMap` (`FlatU64Map<TlbSlot>` with Knuth Algorithm R backward-shift deletion).
///
/// Serves steady-state 64 KiB page VA translations in O(1) with zero `RwLock` / `BTreeMap` probes
/// and delta-invalidates only changed 64 KiB pages on `PoolTable::generation()` bumps.
pub(crate) struct PoolTlb {
    pt_id: u64,
    synced_gen: u64,
    tlb: Box<[TlbEntry; TLB_SIZE]>,
    flat_pages: super::interval_index::FlatU64Map<TlbSlot>,
}

impl Default for PoolTlb {
    fn default() -> Self {
        Self::new()
    }
}

impl PoolTlb {
    pub(crate) fn new() -> Self {
        Self {
            pt_id: 0,
            synced_gen: u64::MAX,
            tlb: Box::new([TlbEntry::EMPTY; TLB_SIZE]),
            flat_pages: super::interval_index::FlatU64Map::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn synced_gen(&self) -> u64 {
        self.synced_gen
    }

    #[inline]
    fn sync(&mut self, memory: &PoolTable) {
        let cur_gen = memory.generation();
        if self.pt_id == memory.id() && self.synced_gen == cur_gen {
            return;
        }
        self.sync_slow(memory);
    }

    #[cold]
    fn sync_slow(&mut self, memory: &PoolTable) {
        if self.pt_id == memory.id() && self.synced_gen != u64::MAX {
            let (new_gen, delta) = memory.tlb_delta_since(self.synced_gen, TLB_DELTA_MAX_PAGES);
            if let Some(ranges) = delta {
                for (start, end) in ranges {
                    let p0 = (start >> TLB_PAGE_SHIFT) as u64;
                    let p1 = ((end - 1) >> TLB_PAGE_SHIFT) as u64;
                    for vp in p0..=p1 {
                        self.flat_pages.remove(vp);
                        let slot = (vp as usize) & TLB_MASK;
                        // SAFETY: `slot <= TLB_MASK < TLB_SIZE`.
                        let entry = unsafe { self.tlb.get_unchecked_mut(slot) };
                        if entry.vp == vp {
                            *entry = TlbEntry::EMPTY;
                        }
                    }
                }
                self.synced_gen = new_gen;
                return;
            }
            self.synced_gen = new_gen;
        } else {
            self.pt_id = memory.id();
            self.synced_gen = memory.generation();
        }
        self.tlb.fill(TlbEntry::EMPTY);
        self.flat_pages.clear();
    }

    #[inline(always)]
    fn lookup_page(&mut self, memory: &PoolTable, vp: u64) -> TlbSlot {
        let idx = (vp as usize) & TLB_MASK;
        // SAFETY: `idx <= TLB_MASK < TLB_SIZE`.
        let entry = unsafe { *self.tlb.get_unchecked(idx) };
        if entry.vp == vp {
            return entry.slot;
        }
        if let Some(slot) = self.flat_pages.get(vp) {
            // SAFETY: `idx <= TLB_MASK < TLB_SIZE`.
            unsafe {
                *self.tlb.get_unchecked_mut(idx) = TlbEntry { vp, slot };
            }
            return slot;
        }
        self.lookup_page_miss(memory, vp, idx)
    }

    #[cold]
    fn lookup_page_miss(&mut self, memory: &PoolTable, vp: u64, idx: usize) -> TlbSlot {
        let (pt_gen, slot) = memory.tlb_resolve_page(vp);
        if pt_gen == self.synced_gen {
            self.flat_pages.insert(vp, slot);
            // SAFETY: `idx <= TLB_MASK < TLB_SIZE`.
            unsafe {
                *self.tlb.get_unchecked_mut(idx) = TlbEntry { vp, slot };
            }
        }
        slot
    }

    /// Resolves `[addr, addr + len)` to `(pool_id, host_ptr)` when the range lies in a single
    /// linear pool mapping, using the 4,096-entry lock-free software TLB on the hot path.
    #[inline]
    pub(crate) fn resolve_linear(
        &mut self,
        memory: &PoolTable,
        addr: u64,
        len: u64,
    ) -> Option<(usize, *const u8)> {
        if len == 0 {
            return None;
        }
        self.sync(memory);
        let off = addr & TLB_PAGE_MASK;
        let span = off.checked_add(len)?;
        if span <= TLB_PAGE_SIZE {
            let vp = addr >> TLB_PAGE_SHIFT;
            let s = self.lookup_page(memory, vp);
            if s.host_base >= TLB_HOST_BASE_MIN {
                return Some((s.pool, (s.host_base + off as usize) as *const u8));
            }
            if s.host_base == TLB_HOST_UNMAPPED {
                return None;
            }
        } else if span <= 2 * TLB_PAGE_SIZE {
            let vp = addr >> TLB_PAGE_SHIFT;
            if let Some(vp1) = vp.checked_add(1) {
                let s0 = self.lookup_page(memory, vp);
                let s1 = self.lookup_page(memory, vp1);
                if s0.host_base >= TLB_HOST_BASE_MIN
                    && s1.host_base >= TLB_HOST_BASE_MIN
                    && s0.pool == s1.pool
                    && s0.host_base.saturating_add(TLB_PAGE_SIZE as usize) == s1.host_base
                {
                    return Some((s0.pool, (s0.host_base + off as usize) as *const u8));
                }
                if s0.host_base == TLB_HOST_UNMAPPED || s1.host_base == TLB_HOST_UNMAPPED {
                    return None;
                }
            }
        }
        Self::resolve_linear_fallback(memory, addr, len)
    }

    #[cold]
    fn resolve_linear_fallback(
        memory: &PoolTable,
        addr: u64,
        len: u64,
    ) -> Option<(usize, *const u8)> {
        memory.with_linear_mapping(addr, len, |pool, ptr, _| {
            (pool.base != 0).then_some((pool.id, ptr))
        })?
    }
}

/// Copies `out.len()` bytes from `src` with volatile 64-byte / 8-byte (then 1-byte) loads.
///
/// # Safety
/// `src..src + out.len()` must be mapped and readable for the whole call.
unsafe fn copy_volatile(mut src: *const u8, mut out: &mut [u8]) {
    if (src as usize) & 15 == 0 && out.len() >= 64 {
        let (blocks, rest) = out.as_chunks_mut::<64>();
        let mut p = src.cast::<u128>();
        for dst in blocks {
            // SAFETY: in range by the caller's contract and 16-byte aligned.
            unsafe {
                let w0 = p.read_volatile().to_ne_bytes();
                let w1 = p.add(1).read_volatile().to_ne_bytes();
                let w2 = p.add(2).read_volatile().to_ne_bytes();
                let w3 = p.add(3).read_volatile().to_ne_bytes();
                dst[0..16].copy_from_slice(&w0);
                dst[16..32].copy_from_slice(&w1);
                dst[32..48].copy_from_slice(&w2);
                dst[48..64].copy_from_slice(&w3);
                p = p.add(4);
            }
        }
        src = p.cast::<u8>();
        out = rest;
    }
    let (words, tail) = out.as_chunks_mut::<8>();
    if (src as usize) & 7 == 0 {
        let p = src.cast::<u64>();
        for (i, dst) in words.iter_mut().enumerate() {
            // SAFETY: in range by the caller's contract and 8-byte aligned.
            *dst = unsafe { p.add(i).read_volatile().to_ne_bytes() };
        }
    } else {
        for (i, dst) in words.iter_mut().enumerate() {
            // SAFETY: in range by the caller's contract; `[u8; 8]` has alignment 1.
            *dst = unsafe { src.add(i * 8).cast::<[u8; 8]>().read_volatile() };
        }
    }
    let base = words.len() * 8;
    for (j, b) in tail.iter_mut().enumerate() {
        // SAFETY: in range by the caller's contract.
        *b = unsafe { src.add(base + j).read_volatile() };
    }
}

#[cfg(test)]
thread_local! {
    /// [`PoolTable::pool_ranges`] questions asked on this thread (tests: what a check costs).
    pub(crate) static POOL_RANGES_ASKED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl PoolObserver for PoolTable {
    fn pool_created(&self, pool: &PoolInfo) {
        let mut g = self.write();
        g.generation += 1;
        if let Some(old) = g.pools.insert(pool.id, pool.clone())
            && (old.base != pool.base || old.len != pool.len)
        {
            // Reusing a pool id with a different host base/len invalidates cached TLB entries.
            g.changes_floor = g.generation;
        }
        self.published_generation.store(g.generation, std::sync::atomic::Ordering::Release);
    }

    fn pool_released(&self, pool: &PoolInfo) {
        let mut g = self.write();
        g.generation += 1;
        g.pools.remove(&pool.id);
        let gone: Vec<(usize, usize)> = g.maps.iter().filter(|(_, m)| m.pool == pool.id).map(|(&at, m)| (at, at + m.len)).collect();
        for (a, b) in gone {
            g.note_change(a, b);
        }
        g.maps.retain(|_, m| m.pool != pool.id);
        if let Some(cov) = g.phys_cov.remove(&pool.id) {
            g.total_aliased_spans = g.total_aliased_spans.saturating_sub(cov.aliased_spans);
        }
        g.released.push(pool.id);
        self.has_va_aliases.store(g.total_aliased_spans > 0, Ordering::Release);
        self.has_released.store(true, Ordering::Release);
        self.published_generation.store(g.generation, std::sync::atomic::Ordering::Release);
    }

    fn mapped(&self, at: usize, len: usize, pool: &PoolInfo, offset: usize) {
        #[cfg(target_os = "macos")]
        if super::textures::write_watch::mode() != super::textures::write_watch::Mode::Off {
            use std::sync::atomic::Ordering::Relaxed;
            // Store the complemented lower bound so Default is an empty hull.
            self.mapping_hull[0].fetch_max(!at, Relaxed);
            self.mapping_hull[1].fetch_max(at.saturating_add(len), Relaxed);
        }
        let mut g = self.write();
        g.pools.entry(pool.id).or_insert_with(|| pool.clone());
        g.cut(at, len);
        g.note_change(at, at.saturating_add(len));
        let mapped_at = g.generation;
        g.maps.insert(
            at,
            Map {
                len,
                pool: pool.id,
                offset,
                mapped_at,
            },
        );
        if len > 0 {
            g.phys_add(pool.id, offset, offset.saturating_add(len));
        }
        self.has_va_aliases.store(g.total_aliased_spans > 0, Ordering::Release);
        self.published_generation.store(g.generation, std::sync::atomic::Ordering::Release);
    }

    fn unmapped(&self, at: usize, len: usize) {
        let mut g = self.write();
        g.cut(at, len);
        g.note_change(at, at.saturating_add(len));
        self.has_va_aliases.store(g.total_aliased_spans > 0, Ordering::Release);
        self.published_generation.store(g.generation, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(id: usize) -> PoolInfo {
        PoolInfo {
            id,
            base: 0x1000_0000 * id,
            len: 0x100_0000,
            memory_entry: None,
        }
    }

    /// A cached signature is never served after the table changed: remapping or unmapping what a
    /// range shows gives a freshly walked value.
    #[test]
    fn linear_mapping_version_changes_only_for_remapped_bytes() {
        let table = PoolTable::default();
        let pool = PoolInfo { id: 1, base: 0x8000, len: 0x4000, memory_entry: None };
        table.pool_created(&pool);
        table.mapped(0x10000, 0x3000, &pool, 0);
        let version = || table.with_linear_mapping(0x11000, 0x2000, |_, _, mapped_at| mapped_at);
        let initial = version().unwrap();

        table.mapped(0x10000, 0x1000, &pool, 0);
        assert_eq!(version(), Some(initial), "remapping adjacent bytes preserves the version");

        table.unmapped(0x12000, 0x1000);
        assert_eq!(version(), None, "part of the range is unmapped");
        table.mapped(0x12000, 0x1000, &pool, 0x2000);
        assert_ne!(version().unwrap(), initial, "the same physical offset is a fresh mapping");
    }

    #[test]
    fn a_signature_follows_every_change_of_the_table() {
        let t = PoolTable::default();
        let (p, q) = (pool(1), pool(2));
        t.pool_created(&p);
        t.pool_created(&q);
        t.mapped(0x7000_0000, 0x20_0000, &p, 0);
        let first = t.signature(0x7000_0000, 0x20_0000);
        assert!(first.is_some());
        assert_eq!(t.signature(0x7000_0000, 0x20_0000), first, "unchanged table: the same value");
        // Another pool's pages under part of the range.
        t.mapped(0x7010_0000, 0x1000, &q, 0);
        let remapped = t.signature(0x7000_0000, 0x20_0000);
        assert!(remapped.is_some() && remapped != first, "a remap changes it");
        // The same pages again (now in three mappings, so a value of its own): not the stale
        // remapped one.
        t.mapped(0x7010_0000, 0x1000, &p, 0x10_0000);
        let back = t.signature(0x7000_0000, 0x20_0000);
        assert!(back.is_some() && back != remapped, "a cached value is not served after a change");
        t.unmapped(0x7010_0000, 0x1000);
        assert_eq!(t.signature(0x7000_0000, 0x20_0000), None, "a hole gives none");
    }

    #[test]
    fn every_observer_mutation_publishes_the_snapshot_generation() {
        let t = PoolTable::default();
        let p = pool(1);
        let check = |previous| {
            let generation = t.generation();
            assert!(generation > previous);
            assert_eq!(generation, t.mappings().0);
            generation
        };
        t.pool_created(&p);
        let generation = check(0);
        t.mapped(0x7000_0000, 65536, &p, 0);
        let generation = check(generation);
        t.unmapped(0x7000_0000, 32768);
        let generation = check(generation);
        t.pool_released(&p);
        check(generation);
    }

    #[test]
    fn maps_cut_and_resolve() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x7000_0000, 0x40_0000, &p, 0x1_0000);
        let (info, ptr) = t.resolve(0x7000_0100, 16).unwrap();
        assert_eq!((info.id, ptr as usize), (1, p.base + 0x1_0100));
        // Unmapping the middle leaves both ends, still showing the right offsets.
        t.unmapped(0x7010_0000, 0x10_0000);
        assert!(t.resolve(0x7010_0000, 1).is_none());
        let (_, ptr) = t.resolve(0x7020_0000, 4).unwrap();
        assert_eq!(ptr as usize, p.base + 0x1_0000 + 0x20_0000);
        // A range across the hole is refused; a remap over it replaces what it showed.
        assert!(t.resolve(0x700F_FFF0, 0x20).is_none());
        let q = pool(2);
        t.mapped(0x7000_0000, 0x1000, &q, 0);
        assert_eq!(t.resolve(0x7000_0010, 1).unwrap().0.id, 2);
        assert_eq!(t.resolve(0x7000_1000, 1).unwrap().0.id, 1);
        t.pool_released(&p);
        assert!(t.resolve(0x7000_1000, 1).is_none());
        assert_eq!(t.take_released(), vec![1]);
    }

    #[test]
    fn a_range_over_adjacent_mappings_resolves_when_the_pool_continues() {
        let t = PoolTable::default();
        let (p, q) = (pool(1), pool(2));
        t.pool_created(&p);
        t.pool_created(&q);
        // Three 64 KiB pages of one allocation, reported one at a time, in pool order.
        for i in 0..3 {
            t.mapped(0x7000_0000 + i * 0x1_0000, 0x1_0000, &p, 0x4_0000 + i * 0x1_0000);
        }
        // Over one boundary, and over all three.
        let (info, ptr) = t.resolve(0x7000_fff0, 0x20).unwrap();
        assert_eq!((info.id, ptr as usize), (1, p.base + 0x4_fff0));
        let (_, ptr) = t.resolve(0x7000_8000, 0x2_0000).unwrap();
        assert_eq!(ptr as usize, p.base + 0x4_8000);
        // Up to the last byte, not past it.
        assert!(t.resolve(0x7000_0000, 0x3_0000).is_some());
        assert!(t.resolve(0x7000_0000, 0x3_0001).is_none());
        // The next title page shows the same pool, but not the bytes that follow in it.
        t.mapped(0x7003_0000, 0x1_0000, &p, 0x9_0000);
        assert!(t.resolve(0x7002_fff0, 0x20).is_none());
        assert!(t.resolve(0x7003_0000, 0x10).is_some());
        // The next title page shows another pool at the offset that would follow.
        t.mapped(0x7003_0000, 0x1_0000, &q, 0x7_0000);
        assert!(t.resolve(0x7002_fff0, 0x20).is_none());
        // A length that wraps is refused, not followed.
        assert!(t.resolve(0x7000_0000, u64::MAX).is_none());
    }

    #[test]
    fn an_empty_mapping_ends_the_walk() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x7000_0000, 0x1_0000, &p, 0x4_0000);
        // Empty, at the next address, with the pool and offset that would continue the first.
        t.mapped(0x7001_0000, 0, &p, 0x5_0000);
        assert!(t.resolve(0x7000_fff0, 0x20).is_none());
        // What lies wholly in the first mapping still resolves.
        assert_eq!(t.resolve(0x7000_fff0, 0x10).unwrap().1 as usize, p.base + 0x4_fff0);
        // An address in the empty mapping is in no mapping.
        t.unmapped(0x7000_0000, 0x1_0000);
        assert!(t.resolve(0x7001_0000, 1).is_none());
    }

    #[test]
    fn changed_since_lists_the_ranges_changed_after_a_generation_merged() {
        let t = PoolTable::default();
        let pool = pool(1);
        t.mapped(0x10000, 0x1000, &pool, 0);
        let g = t.generation();
        t.mapped(0x20000, 0x1000, &pool, 0x1000);
        t.unmapped(0x20800, 0x1000);
        t.mapped(0x40000, 0x1000, &pool, 0x2000);
        assert_eq!(t.changed_since(g), Some(vec![(0x20000, 0x21800), (0x40000, 0x41000)]));
        assert_eq!(t.changed_since(t.generation()), Some(vec![]));
    }

    #[test]
    fn cut_spans_multiple_mappings_and_keeps_their_edges() {
        let t = PoolTable::default();
        let p = pool(1);
        for (base, offset) in [(0x1000, 0), (0x3000, 0x4000), (0x6000, 0x8000)] {
            t.mapped(base, 0x2000, &p, offset);
        }
        let before = t.generation();
        t.unmapped(0x2000, 0x5000);
        assert_eq!(t.generation(), before + 1);
        assert_eq!(t.resolve(0x1fff, 1).unwrap().1 as usize, p.base + 0xfff);
        for addr in [0x2000, 0x3000, 0x6000, 0x6fff] {
            assert!(t.resolve(addr, 1).is_none());
        }
        assert_eq!(t.resolve(0x7000, 1).unwrap().1 as usize, p.base + 0x9000);
    }

    #[test]
    fn mapped_len_sums_overlaps_and_ignores_gaps_and_dead_pools() {
        let t = PoolTable::default();
        let (p, q) = (pool(1), pool(2));
        t.pool_created(&p);
        t.pool_created(&q);
        t.mapped(0x2000, 0x1000, &p, 0x400);
        t.mapped(0x5000, 0x2000, &q, 0x800);
        // Whole ranges, partial overlaps at both edges, the gap, and outside.
        assert_eq!(t.mapped_len(0x2000, 0x1000), 0x1000);
        assert_eq!(t.mapped_len(0x2800, 0x1000), 0x800);
        assert_eq!(t.mapped_len(0x1000, 0x1800), 0x800);
        assert_eq!(t.mapped_len(0x3000, 0x2000), 0);
        assert_eq!(t.mapped_len(0x5800, 0x1000), 0x1000);
        assert_eq!(t.mapped_len(0x1000, 0x6000), 0x3000);
        assert_eq!(t.mapped_len(0x9000, 0x1000), 0);
        assert_eq!(t.mapped_len(0x2000, 0), 0);
        // A mapping whose pool was released counts nothing.
        t.pool_released(&q);
        assert_eq!(t.mapped_len(0x5000, 0x2000), 0);
        assert_eq!(t.mapped_len(0x2000, 0x1000), 0x1000);
    }

    #[test]
    fn mapping_at_finds_single_address_without_snapshot() {
        let t = PoolTable::default();
        let (p, q) = (pool(1), pool(2));
        t.mapped(0x2000, 0x1000, &p, 0x400);
        t.mapped(0x5000, 0x2000, &q, 0x800);
        assert!(t.mapping_at(0x1fff).is_none());
        let first = t.mapping_at(0x2000).unwrap();
        assert_eq!((first.at, first.len, first.pool, first.offset), (0x2000, 0x1000, 1, 0x400));
        assert!(t.mapping_at(0x2fff).is_some());
        assert!(t.mapping_at(0x3000).is_none());
        let second = t.mapping_at(0x6fff).unwrap();
        assert_eq!((second.at, second.len, second.pool, second.offset), (0x5000, 0x2000, 2, 0x800));
        assert!(t.mapping_at(0x7000).is_none());
    }

    #[test]
    fn read_mapped_with_coalesces_adjacent_pages_across_pools_and_zeroes_gaps() {
        let t = PoolTable::default();
        let (pa, pb) = (pool(1), pool(2));
        t.pool_created(&pa);
        t.pool_created(&pb);

        // No mapping yet: returns None so callers can fall back to non-pool memory reads.
        let mut out = vec![0xffu8; 6 * 0x1_0000];
        assert_eq!(
            t.read_mapped_with(0x9000_0000, &mut out, |_, _| panic!("should not be called")),
            None
        );
        assert!(out.iter().all(|&b| b == 0xff));

        // Map scattered pages in descending pool order across two pools, leaving page 1 and pages
        // 4..6 unmapped (mip-streamed texture with an unmapped hole and unmapped fine mips).
        t.mapped(0x9000_0000, 0x1_0000, &pa, 5 * 0x1_0000);
        t.mapped(0x9002_0000, 0x1_0000, &pb, 2 * 0x1_0000);
        t.mapped(0x9003_0000, 0x1_0000, &pa, 0x1_0000);

        let mut spans_seen = Vec::new();
        assert_eq!(
            t.read_mapped_with(0x9000_0000, &mut out, |at, dst| {
                spans_seen.push((at, dst.len()));
                dst.fill(((at - 0x9000_0000) >> 16) as u8 + 0x21);
                true
            }),
            Some(false)
        );
        // Pages 2 and 3 come from different pools (`pb` then `pa`) at out-of-order pool offsets,
        // yet coalesce into one contiguous title-address span `(0x9002_0000, 0x2_0000)`.
        assert_eq!(
            spans_seen,
            vec![(0x9000_0000, 0x1_0000), (0x9002_0000, 0x2_0000)]
        );
        assert!(out[..0x1_0000].iter().all(|&b| b == 0x21));
        assert!(out[0x1_0000..0x2_0000].iter().all(|&b| b == 0));
        assert!(out[0x2_0000..0x4_0000].iter().all(|&b| b == 0x23));
        assert!(out[0x4_0000..].iter().all(|&b| b == 0));

        // Mapping the remaining pages coalesces all 6 pages into a single whole read (`Some(true)`).
        t.mapped(0x9001_0000, 0x1_0000, &pa, 7 * 0x1_0000);
        t.mapped(0x9004_0000, 0x2_0000, &pb, 0);
        out.fill(0xff);
        spans_seen.clear();
        assert_eq!(
            t.read_mapped_with(0x9000_0000, &mut out, |at, dst| {
                spans_seen.push((at, dst.len()));
                dst.fill(0x5a);
                true
            }),
            Some(true)
        );
        assert_eq!(spans_seen, vec![(0x9000_0000, 6 * 0x1_0000)]);
        assert!(out.iter().all(|&b| b == 0x5a));
    }

    #[test]
    fn resolve_prefix_handles_linear_descending_and_partially_mapped_spans() {
        let t = PoolTable::default();
        let (p, q) = (pool(1), pool(2));
        t.pool_created(&p);
        t.pool_created(&q);

        // Two contiguous pages in pool 1, then a descending page in pool 1, then a page in pool 2,
        // followed by an unmapped gap.
        t.mapped(0x7000_0000, 0x1_0000, &p, 0x4_0000);
        t.mapped(0x7001_0000, 0x1_0000, &p, 0x5_0000);
        t.mapped(0x7002_0000, 0x1_0000, &p, 0x2_0000);
        t.mapped(0x7003_0000, 0x1_0000, &q, 0x1_0000);

        // Linear span inside the first two pages stays on the pool buffer.
        assert_eq!(
            t.resolve_prefix(0x7000_8000, 0x1_8000),
            Some(ResolvedPrefix::Linear(p.clone(), (p.base + 0x4_8000) as *const u8))
        );
        // Crossing into the descending page reports Scattered with the requested length.
        assert_eq!(
            t.resolve_prefix(0x7001_FFF0, 0x40),
            Some(ResolvedPrefix::Scattered(0x40))
        );
        // Partially mapped reserved range stops cleanly at the unmapped gap (0x7004_0000).
        assert_eq!(
            t.resolve_prefix(0x7000_1000, 0x10_0000),
            Some(ResolvedPrefix::Scattered(0x3_F000))
        );
        // Partially mapped range whose mapped prefix is linear stays Linear.
        t.unmapped(0x7002_0000, 0x2_0000);
        assert_eq!(
            t.resolve_prefix(0x7000_1000, 0x10_0000),
            Some(ResolvedPrefix::Linear(p, (0x1000_0000 + 0x4_1000) as *const u8))
        );
        assert_eq!(t.resolve_prefix(0x7002_0000, 0x100), None);
    }

    #[test]
    fn changed_l2_blocks_tracks_dirty_256mib_blocks_and_ignores_above_40bit() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        let g0 = t.generation();
        assert_eq!(t.changed_l2_blocks(g0), Some(vec![]));

        // Map across L1 boundary 0x1000_0000 (blocks 0 and 1) and block 16 (0x1_0000_0000).
        t.mapped(0x0FFF_0000, 0x2_0000, &p, 0);
        t.mapped(0x1_0000_0000, 0x1_0000, &p, 0x2_0000);
        // Above 40-bit limit: ignored by the 40-bit page table.
        t.mapped(1usize << 40, 0x1_0000, &p, 0x3_0000);
        assert_eq!(t.changed_l2_blocks(g0), Some(vec![0, 1, 16]));

        let g1 = t.generation();
        assert_eq!(t.changed_l2_blocks(g1), Some(vec![]));
        t.unmapped(0x1_0000_0000, 0x1_0000);
        assert_eq!(t.changed_l2_blocks(g1), Some(vec![16]));
    }

    #[test]
    fn has_va_aliases_tracks_exact_physical_overlap_across_map_cut_unmap_and_release() {
        let t = PoolTable::default();
        let (p1, p2) = (pool(1), pool(2));
        t.pool_created(&p1);
        t.pool_created(&p2);
        assert!(!t.has_va_aliases());

        // Adjacent non-overlapping physical slices coalesce cleanly with zero aliases.
        t.mapped(0x1000_0000, 0x1_0000, &p1, 0);
        t.mapped(0x1001_0000, 0x1_0000, &p1, 0x1_0000);
        t.mapped(0x2000_0000, 0x1_0000, &p2, 0);
        assert!(!t.has_va_aliases());

        // Remapping the same VA to the same physical offset replaces it (no alias).
        t.mapped(0x1000_0000, 0x1_0000, &p1, 0);
        assert!(!t.has_va_aliases());

        // Second VA aliasing part of p1's physical range flips has_va_aliases -> true.
        t.mapped(0x3000_0000, 0x1_0000, &p1, 0x8000);
        assert!(t.has_va_aliases());

        // Cutting only half of the alias keeps the remaining 16 KiB alias active.
        t.unmapped(0x3000_0000, 0x8000);
        assert!(t.has_va_aliases());

        // Cutting the rest clears the alias back to false.
        t.unmapped(0x3000_8000, 0x8000);
        assert!(!t.has_va_aliases());

        // Releasing a pool that held an alias also clears has_va_aliases.
        t.mapped(0x4000_0000, 0x1_0000, &p2, 0);
        assert!(t.has_va_aliases());
        t.pool_released(&p2);
        assert!(!t.has_va_aliases());
    }
}

/// A regression measure, run by hand (`cargo test --release -p baremetal-gpu --lib
/// signature_walks_of_a_follow_pass -- --ignored --nocapture`): `PoolTable::signature` over the
/// ranges `NativeHost::follow_title_pages` checks at each look, in a pool table laid out like the
/// world's (synthetic addresses and sizes, no title data). M5 Pro, 27 November: 36-78 us for the
/// 174 MiB view; a look over the entries a world run had (one range per entry) 2.7-3.1 ms; the
/// same look walking each distinct range once, as `follow_title_pages` does, 60-90 us.
#[cfg(test)]
mod signature_timing {
    use super::*;

    const PAGE: usize = 1 << 16;

    /// A table of `others` scattered one-page mappings, plus the world's three large views as
    /// one-page mappings from pools in descending page order (the 174 MiB one over three runs
    /// of pool pages apart).
    fn world(others: usize) -> (PoolTable, [(u64, u64); 3]) {
        let t = PoolTable::default();
        let pool = |id: usize, len: usize| PoolInfo { id, base: 0x1000_0000_0000 + id * (1 << 34), len, memory_entry: None };
        let views = [(0x2000_0000u64, 182_452_224u64), (0xd_0000_0000, 52_428_800), (0xd_4000_0000, 25_165_824)];
        for (k, &(at, len)) in views.iter().enumerate() {
            let pages = (len as usize).div_ceil(PAGE);
            let p = pool(1 + k, 4 * pages * PAGE);
            t.pool_created(&p);
            for n in 0..pages {
                // Three runs of descending pool pages, apart from one another.
                let run = n * 3 / pages;
                let offset = (run * 2 * pages + (pages - n)) * PAGE;
                t.mapped(at as usize + n * PAGE, PAGE, &p, offset);
            }
        }
        let p = pool(9, others * PAGE);
        t.pool_created(&p);
        for n in 0..others {
            t.mapped(0x8_0000_0000 + 2 * n * PAGE, PAGE, &p, n * PAGE);
        }
        (t, views)
    }

    fn time(what: &str, n: u32, mut f: impl FnMut()) -> f64 {
        f();
        let start = std::time::Instant::now();
        for _ in 0..n {
            f();
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(n);
        println!("{what}: {us:.1} us");
        us
    }

    #[test]
    #[ignore]
    fn signature_walks_of_a_follow_pass() {
        for others in [1_000, 10_000, 100_000] {
            let (t, [big, mid, small]) = world(others);
            println!("-- {others} other mappings");
            let sig = |(a, l): (u64, u64)| std::hint::black_box(t.signature(a, l));
            time("174 MiB view", 200, || { sig(big); });
            time("50 MiB view", 200, || { sig(mid); });
            time("24 MiB view", 200, || { sig(small); });
            time("a range in no pool (host memory)", 2_000, || { sig((0x7f00_0000_0000, 21_045_760)); });
            // The entries a look at 1,000 checked in a world run: 54 of the 174 MiB range, 12 of
            // the 50 MiB one, 59 of the 24 MiB one, 571 outside every pool.
            time("a look, one walk per entry (54 + 12 + 59 + 571 entries)", 20, || {
                for _ in 0..54 { sig(big); }
                for _ in 0..12 { sig(mid); }
                for _ in 0..59 { sig(small); }
                for _ in 0..571 { sig((0x7f00_0000_0000, 21_045_760)); }
            });
            time("the same look, each distinct range walked once", 20, || {
                let mut walked = std::collections::HashMap::new();
                let entries = [(big, 54), (mid, 12), (small, 59), ((0x7f00_0000_0000, 21_045_760), 571)];
                for (range, copies) in entries {
                    for _ in 0..copies {
                        std::hint::black_box(*walked.entry(range).or_insert_with(|| sig(range)));
                    }
                }
            });
        }
    }

    #[test]
    fn pool_ranges_and_any_mapped_handle_coalescing_and_gaps() {
        let t = PoolTable::default();
        let p1 = PoolInfo { id: 1, base: 0x1000_0000, len: 4 * PAGE, memory_entry: None };
        let p2 = PoolInfo { id: 2, base: 0x2000_0000, len: 4 * PAGE, memory_entry: None };
        t.pool_created(&p1);
        t.pool_created(&p2);
        // Two contiguous mappings in p1 at [0x10_0000, 0x12_0000), a 1-page gap, then p2.
        t.mapped(0x10_0000, PAGE, &p1, 0);
        t.mapped(0x10_0000 + PAGE, PAGE, &p1, PAGE);
        t.mapped(0x10_0000 + 3 * PAGE, PAGE, &p2, 2 * PAGE);

        assert_eq!(t.pool_ranges(0x10_0000, 0), vec![]);
        assert!(!t.any_mapped(0x10_0000, 0));
        assert_eq!(t.first_pool_in(0x10_0000, 0), None);
        assert!(!t.any_mapped((0x10_0000 + 2 * PAGE) as u64, PAGE as u64));
        assert_eq!(t.first_pool_in((0x10_0000 + 2 * PAGE) as u64, PAGE as u64), None);
        assert!(t.any_mapped((0x10_0000 + 2 * PAGE) as u64, (PAGE + 1) as u64));
        // Unmapped leading page followed by mapped tail in pool 2 resolves pool 2.
        assert_eq!(t.first_pool_in((0x10_0000 + 2 * PAGE) as u64, (PAGE + 1) as u64), Some(2));
        assert_eq!(t.first_pool_in(0x10_0000, PAGE as u64), Some(1));

        assert_eq!(
            t.pool_ranges((0x10_0000 + 0x1000) as u64, (4 * PAGE - 0x1000) as u64),
            vec![
                (1, 0x1000, (2 * PAGE - 0x1000) as u64),
                (2, (2 * PAGE) as u64, PAGE as u64),
            ]
        );
    }
}

/// [`PoolTable::read_plain`]: what it serves from the pool's own mapping, and what it leaves to the
/// kernel read (FoxHound's lesson: no kernel call on the hot path where our own table already
/// knows the answer).
#[cfg(test)]
mod plain_read_tests {
    use super::*;

    /// A table with one pool over `pool_bytes`, whose first `len` bytes the title sees at
    /// `title_bytes` (a different buffer, so a read shows which one it came from).
    fn table_over(pool_bytes: &[u8], title_bytes: &[u8], len: usize) -> (PoolTable, PoolInfo) {
        let t = PoolTable::default();
        let pool = PoolInfo { id: 7, base: pool_bytes.as_ptr() as usize, len: pool_bytes.len(), memory_entry: None };
        t.pool_created(&pool);
        t.mapped(title_bytes.as_ptr() as usize, len, &pool, 0);
        (t, pool)
    }

    #[test]
    fn a_mapped_range_reads_the_pool_s_own_bytes() {
        let pool_bytes: Vec<u8> = (0..8192u32).map(|i| (i * 7 + 3) as u8).collect();
        let title_bytes = vec![0xAAu8; 8192];
        let (t, _) = table_over(&pool_bytes, &title_bytes, 8192);
        let at = title_bytes.as_ptr() as usize;
        // Lengths with and without a tail after the 8-byte words, at an odd offset.
        for (off, len) in [(0usize, 256usize), (5, 100), (4093, 13), (1, 8191)] {
            let mut out = vec![0u8; len];
            assert!(t.read_plain(at + off, &mut out), "offset {off}, length {len}");
            assert_eq!(out, pool_bytes[off..off + len], "offset {off}, length {len}");
        }
    }

    #[test]
    fn what_one_pool_cannot_show_in_one_run_is_left_to_the_kernel_read() {
        let pool_bytes = vec![1u8; 0x4000];
        let title_bytes = vec![2u8; 0x4000];
        let (t, pool) = table_over(&pool_bytes, &title_bytes, 0x1000);
        let at = title_bytes.as_ptr() as usize;
        let mut out = [9u8; 64];
        // Past the mapped prefix.
        assert!(!t.read_plain(at + 0x1000, &mut out));
        // Over the end of the mapping.
        assert!(!t.read_plain(at + 0x1000 - 32, &mut out));
        assert_eq!(out, [9u8; 64], "a refused read leaves `out` alone");
        // The next mapping continues the pool: one run again.
        t.mapped(at + 0x1000, 0x1000, &pool, 0x1000);
        assert!(t.read_plain(at + 0x1000 - 32, &mut out));
        // A mapping that does not continue the pool's run: two runs, refused.
        t.mapped(at + 0x2000, 0x1000, &pool, 0x3000);
        assert!(!t.read_plain(at + 0x2000 - 32, &mut out));
        // Empty and over-long reads.
        assert!(!t.read_plain(at, &mut []));
        let mut long = vec![0u8; PLAIN_READ_MAX + 1];
        assert!(!t.read_plain(at, &mut long));
    }

    #[test]
    fn read_pool_reads_any_length_one_pool_shows_and_refuses_the_rest() {
        let pool_bytes: Vec<u8> = (0..0x30000u32).map(|i| (i * 13 + 1) as u8).collect();
        let title_bytes = vec![0u8; 0x30000];
        let (t, pool) = table_over(&pool_bytes, &title_bytes, 0x30000);
        let at = title_bytes.as_ptr() as usize;
        let mut long = vec![0u8; PLAIN_READ_MAX * 2 + 5];
        assert!(t.read_pool(at + 3, &mut long));
        assert_eq!(long, pool_bytes[3..3 + long.len()]);
        let mut out = [9u8; 64];
        assert!(!t.read_pool(at + 0x30000, &mut out), "past the mapping");
        // Pages of the pool out of order: read piece by piece.
        t.mapped(at, 0x1000, &pool, 0x2000);
        t.mapped(at + 0x1000, 0x1000, &pool, 0x0);
        let mut two = vec![0u8; 0x1100];
        assert!(t.read_pool(at + 0xf00, &mut two));
        assert_eq!(two[..0x100], pool_bytes[0x2f00..0x3000]);
        assert_eq!(two[0x100..], pool_bytes[..0x1000]);
        assert_eq!(two[0x1000..], pool_bytes[0xf00..0x1000]);
        // A gap: refused.
        t.unmapped(at + 0x1000, 0x10);
        assert!(!t.read_pool(at + 0xf00, &mut two));
        assert!(!t.read_pool(at, &mut []));
        t.pool_released(&pool);
        assert!(!t.read_pool(at, &mut out), "released");
        assert_eq!(out, [9u8; 64]);
    }

    #[test]
    fn a_released_pool_is_not_read() {
        let pool_bytes = vec![3u8; 0x1000];
        let title_bytes = vec![4u8; 0x1000];
        let (t, pool) = table_over(&pool_bytes, &title_bytes, 0x1000);
        let at = title_bytes.as_ptr() as usize;
        let mut out = [0u8; 16];
        assert!(t.read_plain(at, &mut out));
        t.unmapped(at, 0x1000);
        assert!(!t.read_plain(at, &mut out), "unmapped");
        t.mapped(at, 0x1000, &pool, 0);
        t.pool_released(&pool);
        assert!(!t.read_plain(at, &mut out), "released");
    }

    #[test]
    fn a_pool_without_its_own_mapping_is_not_read() {
        let title_bytes = vec![5u8; 0x1000];
        let t = PoolTable::default();
        let pool = PoolInfo { id: 9, base: 0, len: 0x1000, memory_entry: None };
        t.pool_created(&pool);
        t.mapped(title_bytes.as_ptr() as usize, 0x1000, &pool, 0);
        let mut out = [0u8; 16];
        assert!(!t.read_plain(title_bytes.as_ptr() as usize, &mut out));
    }

    /// Title threads map and unmap while the host reads: a read sees the bytes before or after
    /// a change, never a fault, and the table stays consistent.
    #[test]
    fn reads_race_mapping_changes_safely() {
        let pool_bytes = vec![6u8; 0x10000];
        let title_bytes = vec![0u8; 0x10000];
        let (t, pool) = table_over(&pool_bytes, &title_bytes, 0x10000);
        let at = title_bytes.as_ptr() as usize;
        std::thread::scope(|s| {
            s.spawn(|| {
                for i in 0..2000usize {
                    let page = (i % 16) * 0x1000;
                    t.unmapped(at + page, 0x1000);
                    t.mapped(at + page, 0x1000, &pool, page);
                }
            });
            let mut out = [0u8; 256];
            for i in 0..20_000usize {
                let off = (i * 4096 + 64) % (0x10000 - 256);
                if t.read_plain(at + off, &mut out) {
                    assert!(out.iter().all(|&b| b == 6));
                }
            }
        });
    }

    #[test]
    fn read_plain_samples_covers_contiguous_and_scattered_and_bails_atomically() {
        let mut pool_bytes = vec![0u8; 0x10000];
        for (i, b) in pool_bytes.iter_mut().enumerate() {
            *b = (i.wrapping_mul(17) ^ (i >> 8)) as u8;
        }
        let title_bytes = vec![0u8; 0x10000];
        let (t, pool) = table_over(&pool_bytes, &title_bytes, 0x10000);
        let at = title_bytes.as_ptr() as usize;
        let offsets = [0usize, 0x1000, 0x5200, 0xf000];
        let mut scratch = [0u8; 256];

        let mut seen = Vec::new();
        assert!(t.read_plain_samples(at, 0x10000, &offsets, 256, &mut scratch, |chunk| {
            seen.push(chunk.to_vec());
            if seen.len() == 2 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        }));
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], pool_bytes[0..256]);
        assert_eq!(seen[1], pool_bytes[0x1000..0x1100]);

        t.unmapped(at + 0x5000, 0x1000);
        let mut callback_calls = 0usize;
        assert!(!t.read_plain_samples(at, 0x10000, &offsets, 256, &mut scratch, |_| {
            callback_calls += 1;
            std::ops::ControlFlow::Continue(())
        }));
        assert_eq!(callback_calls, 0, "fallback must abort before invoking seen");

        t.mapped(at + 0x5000, 0x1000, &pool, 0xa000);
        let mut scattered = Vec::new();
        assert!(t.read_plain_samples(at, 0x10000, &offsets, 256, &mut scratch, |chunk| {
            scattered.push(chunk.to_vec());
            std::ops::ControlFlow::Continue(())
        }));
        assert_eq!(scattered.len(), 4);
        assert_eq!(scattered[2], pool_bytes[0xa200..0xa300]);

        // Out-of-bounds offset (> size) must abort cleanly without underflow or invoking `seen`.
        let mut oob_calls = 0usize;
        assert!(!t.read_plain_samples(at, 0x10000, &[0, 0x10001], 256, &mut scratch, |_| {
            oob_calls += 1;
            std::ops::ControlFlow::Continue(())
        }));
        assert_eq!(oob_calls, 0);
    }

    #[test]
    fn pool_tlb_resolves_pages_delta_invalidates_and_handles_edge_cases() {
        let mk_pool = |id: usize| PoolInfo {
            id,
            base: 0x1000_0000 * id,
            len: 0x100_0000,
            memory_entry: None,
        };
        let t = PoolTable::default();
        let p1 = mk_pool(1);
        let p2 = mk_pool(2);
        t.pool_created(&p1);
        t.pool_created(&p2);
        // 4 contiguous 64 KiB pages at 0x2000_0000 -> p1 offset 0x1_0000.
        t.mapped(0x2000_0000, 4 * 0x1_0000, &p1, 0x1_0000);
        // Partial sub-page mapping at 0x3000_2000 (8 KiB).
        t.mapped(0x3000_2000, 0x2000, &p1, 0x8_0000);

        let mut tlb = PoolTlb::new();
        // Single-page hit + cached repeat.
        let r0 = tlb.resolve_linear(&t, 0x2000_0100, 4096);
        assert_eq!(r0, Some((1, (p1.base + 0x1_0100) as *const u8)));
        assert_eq!(tlb.resolve_linear(&t, 0x2000_0100, 4096), r0);

        // Two-page straddle across contiguous 64 KiB pages.
        let r_cross = tlb.resolve_linear(&t, 0x2000_F800, 4096);
        assert_eq!(r_cross, Some((1, (p1.base + 0x1_F800) as *const u8)));

        // Unmapped negative cache -> becomes valid after new mapping.
        assert_eq!(tlb.resolve_linear(&t, 0x4000_0000, 256), None);
        t.mapped(0x4000_0000, 0x1_0000, &p2, 0x2_0000);
        assert_eq!(
            tlb.resolve_linear(&t, 0x4000_0040, 256),
            Some((2, (p2.base + 0x2_0040) as *const u8))
        );

        // Sub-page partial mapping falls back cleanly.
        assert_eq!(
            tlb.resolve_linear(&t, 0x3000_2100, 512),
            Some((1, (p1.base + 0x8_0100) as *const u8))
        );
        assert_eq!(tlb.resolve_linear(&t, 0x3000_0000, 512), None);

        // Remap middle page to non-contiguous pool offset -> breaks cross-page linear run.
        t.mapped(0x2001_0000, 0x1_0000, &p1, 0x5_0000);
        assert_eq!(
            tlb.resolve_linear(&t, 0x2001_0080, 256),
            Some((1, (p1.base + 0x5_0080) as *const u8))
        );
        assert_eq!(tlb.resolve_linear(&t, 0x2000_F800, 4096), None);
        // Untouched first page remains valid via delta invalidation.
        assert_eq!(
            tlb.resolve_linear(&t, 0x2000_0100, 4096),
            Some((1, (p1.base + 0x1_0100) as *const u8))
        );

        // Unmap and pool release invalidate properly.
        t.unmapped(0x2000_0000, 0x1_0000);
        assert_eq!(tlb.resolve_linear(&t, 0x2000_0100, 4096), None);
        t.pool_released(&p2);
        assert_eq!(tlb.resolve_linear(&t, 0x4000_0040, 256), None);

        // Swapping to a distinct PoolTable instance invalidates via `pt_id`.
        let t2 = PoolTable::default();
        assert_eq!(tlb.resolve_linear(&t2, 0x2001_0080, 256), None);

        // Compact 24-byte TLB entry keeps 4,096 entries within 96 KiB (L1D-resident).
        assert_eq!(std::mem::size_of::<TlbEntry>(), 24);

        // Re-creating an existing pool id with a new host base invalidates cached TLB entries.
        let p1_moved = PoolInfo {
            id: 1,
            base: 0x9000_0000,
            len: 0x100_0000,
            memory_entry: None,
        };
        assert_eq!(
            tlb.resolve_linear(&t, 0x2001_0080, 256),
            Some((1, (p1.base + 0x5_0080) as *const u8))
        );
        t.pool_created(&p1_moved);
        assert_eq!(
            tlb.resolve_linear(&t, 0x2001_0080, 256),
            Some((1, (p1_moved.base + 0x5_0080) as *const u8))
        );
    }

    #[test]
    fn read_mapped_plain_reads_scattered_multi_chunk_and_zeros_holes() {
        const PAGE: usize = 1 << 16;
        let mut backing = vec![0u8; 4 * PAGE];
        for (i, b) in backing.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 8)) & 0xff) as u8;
        }
        let t = PoolTable::default();
        let pool = PoolInfo {
            id: 1,
            base: backing.as_ptr() as usize,
            len: backing.len(),
            memory_entry: None,
        };
        t.pool_created(&pool);
        // Scattered across > PLAIN_READ_MAX with a 64 KiB prefix gap, a 64 KiB middle hole,
        // and a 64 KiB suffix gap.
        let va = 0x5000_0000usize;
        t.mapped(va + PAGE, PAGE, &pool, 2 * PAGE);
        t.mapped(va + 2 * PAGE, PAGE, &pool, 0);
        t.mapped(va + 4 * PAGE, PAGE, &pool, 3 * PAGE);

        // Unmapped range returns None and leaves `out` untouched.
        let mut untouched = vec![0xA5u8; 2 * PAGE];
        assert_eq!(t.read_mapped_plain(0x6000_0000, &mut untouched, |_, _| unreachable!()), None);
        assert!(untouched.iter().all(|&b| b == 0xA5));

        // Scattered full read (3 contiguous pages mapped, 0 gaps) returns Some(true) with 0 fallbacks.
        let mut linear = vec![0xCCu8; 2 * PAGE];
        let mut fallbacks = 0usize;
        assert_eq!(
            t.read_mapped_plain(va + PAGE, &mut linear, |_, _| {
                fallbacks += 1;
                true
            }),
            Some(true)
        );
        assert_eq!(fallbacks, 0);
        assert_eq!(&linear[..PAGE], &backing[2 * PAGE..3 * PAGE]);
        assert_eq!(&linear[PAGE..], &backing[..PAGE]);

        // Range with prefix, middle, and suffix holes returns Some(false) and zeros every hole.
        let mut partial = vec![0xEEu8; 6 * PAGE];
        assert_eq!(
            t.read_mapped_plain(va, &mut partial, |_, _| {
                fallbacks += 1;
                true
            }),
            Some(false)
        );
        assert_eq!(fallbacks, 0);
        assert!(partial[..PAGE].iter().all(|&b| b == 0));
        assert_eq!(&partial[PAGE..2 * PAGE], &backing[2 * PAGE..3 * PAGE]);
        assert_eq!(&partial[2 * PAGE..3 * PAGE], &backing[..PAGE]);
        assert!(partial[3 * PAGE..4 * PAGE].iter().all(|&b| b == 0));
        assert_eq!(&partial[4 * PAGE..5 * PAGE], &backing[3 * PAGE..4 * PAGE]);
        assert!(partial[5 * PAGE..].iter().all(|&b| b == 0));

        // Pool without host base (`base == 0`) routes to fallback_span.
        let no_base = PoolInfo { id: 2, base: 0, len: PAGE, memory_entry: None };
        t.pool_created(&no_base);
        t.mapped(0x7000_0000, PAGE, &no_base, 0);
        let mut fb_out = vec![0u8; PAGE];
        let mut seen = Vec::new();
        assert_eq!(
            t.read_mapped_plain(0x7000_0000, &mut fb_out, |at, dst| {
                seen.push((at, dst.len()));
                dst.fill(0x5A);
                true
            }),
            Some(true)
        );
        assert_eq!(seen, vec![(0x7000_0000, PAGE)]);
        assert!(fb_out.iter().all(|&b| b == 0x5A));
    }

    #[test]
    fn visit_mapped_plain_matches_read_hash_and_breaks_early() {
        const PAGE: usize = 1 << 16;
        let mut backing = vec![0u8; 3 * PAGE];
        backing[PAGE + 4096] = 0x7F;
        backing[2 * PAGE + 123] = 0x42;
        let t = PoolTable::default();
        let pool = PoolInfo {
            id: 1,
            base: backing.as_ptr() as usize,
            len: backing.len(),
            memory_entry: None,
        };
        t.pool_created(&pool);
        let va = 0x8000_0000usize;
        t.mapped(va, PAGE, &pool, 0);
        t.mapped(va + PAGE, PAGE, &pool, PAGE);
        // Hole at va + 2*PAGE, mapped at va + 3*PAGE.
        t.mapped(va + 3 * PAGE, PAGE, &pool, 2 * PAGE);

        let mut expected = vec![0u8; 4 * PAGE];
        assert_eq!(t.read_mapped_plain(va, &mut expected, |_, _| unreachable!()), Some(false));
        let expected_hash = crate::native::content_hash::hash(&expected);

        let mut scratch = vec![0u8; 16 << 10];
        let mut hasher = crate::native::content_hash::Hasher::new();
        assert_eq!(
            t.visit_mapped_plain(va, expected.len(), &mut scratch, |chunk| {
                hasher.update(chunk);
                std::ops::ControlFlow::Continue(())
            }),
            Some(false)
        );
        assert_eq!(hasher.finalize(), expected_hash);

        // Early break stops on the chunk containing `backing[PAGE + 4096]` (chunk 4 of 16).
        let mut chunks_seen = 0usize;
        let mut found = false;
        assert_eq!(
            t.visit_mapped_plain(va, expected.len(), &mut scratch, |chunk| {
                chunks_seen += 1;
                if chunk.iter().any(|&b| b != 0) {
                    found = true;
                    std::ops::ControlFlow::Break(())
                } else {
                    std::ops::ControlFlow::Continue(())
                }
            }),
            Some(true)
        );
        assert!(found);
        assert_eq!(chunks_seen, 5);

        // Pool with `base == 0` returns None without invoking callback.
        let no_base = PoolInfo { id: 2, base: 0, len: PAGE, memory_entry: None };
        t.pool_created(&no_base);
        t.mapped(0x9000_0000, PAGE, &no_base, 0);
        let mut called = false;
        assert_eq!(
            t.visit_mapped_plain(0x9000_0000, PAGE, &mut scratch, |_| {
                called = true;
                std::ops::ControlFlow::Continue(())
            }),
            None
        );
        assert!(!called);

        // Edge cases: empty scratch returns None, size == 0 returns Some(true), overflow returns None.
        assert_eq!(t.visit_mapped_plain(va, PAGE, &mut [], |_| unreachable!()), None);
        assert_eq!(t.visit_mapped_plain(va, 0, &mut [], |_| unreachable!()), Some(true));
        assert_eq!(t.visit_mapped_plain(usize::MAX - 4, 16, &mut scratch, |_| unreachable!()), None);
        let mut small = [0xAAu8; 16];
        assert_eq!(t.read_mapped_plain(usize::MAX - 4, &mut small, |_, _| unreachable!()), None);
        assert!(small.iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn read_and_visit_mapped_plain_handle_concurrent_remaps_and_large_unmapped_ranges() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        const PAGE: usize = 1 << 16;
        let backing = Arc::new(vec![0x5Au8; 4 * PAGE]);
        let table = Arc::new(PoolTable::default());
        let pool = PoolInfo {
            id: 1,
            base: backing.as_ptr() as usize,
            len: backing.len(),
            memory_entry: None,
        };
        table.pool_created(&pool);
        let va = 0xA000_0000usize;
        // Map only a tail page after a large unmapped prefix (> 4 chunks) to exercise jump-ahead.
        table.mapped(va + 5 * PAGE, PAGE, &pool, 2 * PAGE);
        let mut out = vec![0xEEu8; 6 * PAGE];
        assert_eq!(table.read_mapped_plain(va, &mut out, |_, _| unreachable!()), Some(false));
        assert!(out[..5 * PAGE].iter().all(|&b| b == 0));
        assert!(out[5 * PAGE..].iter().all(|&b| b == 0x5A));

        // Large completely unmapped range returns None without modifying `out`.
        let mut unmapped_out = vec![0x77u8; 8 * PAGE];
        assert_eq!(
            table.read_mapped_plain(0xB000_0000, &mut unmapped_out, |_, _| unreachable!()),
            None
        );
        assert!(unmapped_out.iter().all(|&b| b == 0x77));

        // Concurrent mapper/unmapper racing against plain reads and streaming visits.
        let done = Arc::new(AtomicBool::new(false));
        let writer_table = Arc::clone(&table);
        let writer_done = Arc::clone(&done);
        let writer_pool = pool.clone();
        let writer = std::thread::spawn(move || {
            for iter in 0..400usize {
                let off = (iter % 3) * PAGE;
                writer_table.mapped(va + PAGE, PAGE, &writer_pool, off);
                if iter % 2 == 0 {
                    writer_table.unmapped(va + PAGE, PAGE);
                }
            }
            writer_done.store(true, Ordering::Release);
        });
        let mut buf = vec![0u8; 3 * PAGE];
        let mut scratch = vec![0u8; PLAIN_READ_MAX];
        while !done.load(Ordering::Acquire) {
            let _ = table.read_mapped_plain(va + PAGE, &mut buf, |_, dst| {
                dst.fill(0);
                true
            });
            let _ = table.visit_mapped_plain(va + PAGE, 3 * PAGE, &mut scratch, |chunk| {
                assert!(chunk.iter().all(|&b| b == 0 || b == 0x5A));
                std::ops::ControlFlow::Continue(())
            });
        }
        writer.join().expect("writer thread");
    }
}

/// A cost measure, run by hand (`cargo test --release -p baremetal-gpu --lib
/// plain_read_cost -- --ignored --nocapture`): 256-byte reads spread over 64 MiB of a pool, through
/// [`PoolTable::read_plain`] (table walk + copy) and through the kernel read `safe_read` makes
/// without `BAREMETAL_PLAIN_READS`.
#[cfg(all(test, target_os = "macos"))]
mod plain_read_cost {
    use super::*;

    #[test]
    fn read_probe_samples_handles_partial_and_multi_pool_and_fails_closed_for_non_pool() {
        let mut p1_mem = vec![0u8; 0x2000];
        let mut p2_mem = vec![0u8; 0x2000];
        p1_mem[0x000..0x100].fill(0xA1);
        p1_mem[0xF80..0x1000].fill(0xB2);
        p2_mem[0x000..0x080].fill(0xC3);
        p2_mem[0x400..0x500].fill(0xD4);
        p2_mem[0xF80..0x1000].fill(0xE5);

        let t = PoolTable::default();
        let p1 = PoolInfo {
            id: 1,
            base: p1_mem.as_ptr() as usize,
            len: p1_mem.len(),
            memory_entry: None,
        };
        let p2 = PoolInfo {
            id: 2,
            base: p2_mem.as_ptr() as usize,
            len: p2_mem.len(),
            memory_entry: None,
        };
        t.pool_created(&p1);
        t.pool_created(&p2);
        // Virtual texture at 0x7000_0000..0x7000_4000:
        //   [0x0000..0x1000) unmapped top mip (sparse hole)
        //   [0x1000..0x2000) mapped to p1[0..0x1000)
        //   [0x2000..0x3000) mapped to p2[0..0x1000) (multi-pool boundary at 0x2000)
        //   [0x3000..0x4000) unmapped tail gap
        let va = 0x7000_0000usize;
        t.mapped(va + 0x1000, 0x1000, &p1, 0);
        t.mapped(va + 0x2000, 0x1000, &p2, 0);

        // Offsets: unmapped top mip, p1 start, cross-pool boundary (p1 end + p2 start), p2 body,
        // partial-end straddling mapped->unmapped, fully unmapped tail.
        let offsets = [0x0100, 0x1000, 0x1F80, 0x2400, 0x2F80, 0x3200];
        let mut scratch = [0u8; 256];
        let mut got: Vec<(Option<Vec<u8>>, usize)> = Vec::new();
        let handled = t.read_probe_samples(va, 0x4000, &offsets, 256, &mut scratch, |bytes, n| {
            got.push((bytes.map(|b| b.to_vec()), n));
            std::ops::ControlFlow::Continue(())
        });
        assert!(handled, "partially-mapped multi-pool GPU texture must be handled in userspace");
        assert_eq!(got.len(), 6);
        assert_eq!(got[0], (None, 256), "unmapped top mip returns None with 0 syscalls");
        assert_eq!(got[1], (Some(vec![0xA1; 256]), 256));
        let mut boundary = vec![0xB2; 128];
        boundary.extend(std::iter::repeat_n(0xC3, 128));
        assert_eq!(got[2], (Some(boundary), 256), "cross-pool boundary copies both pools");
        assert_eq!(got[3], (Some(vec![0xD4; 256]), 256));
        let mut partial_end = vec![0xE5; 128];
        partial_end.extend(std::iter::repeat_n(0x00, 128));
        assert_eq!(got[4], (Some(partial_end), 256), "mapped->unmapped straddle copies mapped prefix and zeroes gap");
        assert_eq!(got[5], (None, 256), "unmapped tail returns None with 0 syscalls");

        // Non-pool host address: MUST return false without invoking `seen` so caller falls back to safe_read.
        let non_pool = vec![0x5Au8; 0x2000];
        let mut called = false;
        let handled_non_pool = t.read_probe_samples(
            non_pool.as_ptr() as usize,
            non_pool.len(),
            &[0, 0x400],
            256,
            &mut scratch,
            |_, _| {
                called = true;
                std::ops::ControlFlow::Continue(())
            },
        );
        assert!(!handled_non_pool, "non-pool host memory must fail closed to safe_read");
        assert!(!called, "seen must not be invoked when failing closed");
        let _ = (p1_mem, p2_mem, non_pool);
    }

    #[test]
    #[ignore = "a timing, run by hand"]
    fn plain_read_cost() {
        const LEN: usize = 64 << 20;
        const PAGE: usize = 1 << 16;
        let pool_bytes = vec![1u8; LEN];
        let title_bytes = vec![0u8; LEN];
        let t = PoolTable::default();
        let pool = PoolInfo { id: 1, base: pool_bytes.as_ptr() as usize, len: LEN, memory_entry: None };
        t.pool_created(&pool);
        // One mapping a 64 KiB page, as the title maps them, in reverse pool order.
        for p in 0..LEN / PAGE {
            t.mapped(title_bytes.as_ptr() as usize + p * PAGE, PAGE, &pool, LEN - (p + 1) * PAGE);
        }
        let at = title_bytes.as_ptr() as usize;
        let n = 200_000usize;
        let mut out = [0u8; 256];
        let offset = |i: usize| (i * 4096 * 7) % LEN + 64;
        let started = std::time::Instant::now();
        for i in 0..n {
            assert!(t.read_plain(at + offset(i), &mut out));
        }
        let plain = started.elapsed();
        let started = std::time::Instant::now();
        for i in 0..n {
            assert!(super::super::kernel_read((at + offset(i)) as *const u8, &mut out));
        }
        let kernel = started.elapsed();
        println!(
            "256-byte reads: plain {:.3} us each, kernel {:.3} us each ({} mappings)",
            plain.as_secs_f64() * 1e6 / n as f64,
            kernel.as_secs_f64() * 1e6 / n as f64,
            LEN / PAGE,
        );
    }
}
