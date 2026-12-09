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

use super::addr::{ADDRESS_LIMIT, Mapping, PAGE, PageChange};
use baremetal_backend::guest_descriptor::PoolMapEntry;
use std::collections::BTreeMap;
use std::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
#[cfg(target_os = "macos")]
use std::sync::{Arc, Weak};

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
        hook(id);
    }
}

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

#[derive(Default)]
struct Inner {
    pools: BTreeMap<usize, PoolInfo>,
    #[cfg(target_os = "macos")]
    backing_leases: BTreeMap<usize, Weak<()>>,
    /// Title address of a mapping to what it shows; mappings never overlap.
    maps: BTreeMap<usize, Map>,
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

impl Inner {
    fn note_change(&mut self, start: usize, end: usize) {
        if self.changes.len() == CHANGES_KEPT
            && let Some((g, ..)) = self.changes.pop_front()
        {
            self.changes_floor = g;
        }
        self.changes.push_back((self.generation, start, end));
    }

    fn changes_since(&self, since: u64) -> Option<impl Iterator<Item = (usize, usize)> + '_> {
        if since < self.changes_floor {
            return None;
        }
        let first = self.changes.partition_point(|change| change.0 <= since);
        Some(self.changes.range(first..).map(|&(_, start, end)| (start, end)))
    }

    fn page_mapping(&self, at: usize, m: &Map) -> Option<Mapping> {
        let pool = self.pools.get(&m.pool)?;
        Some(Mapping {
            at: at as u64,
            len: m.len as u64,
            pool: pool.id,
            base: pool.base,
            pool_len: pool.len as u64,
            offset: m.offset as u64,
        })
    }

    /// Removes `[at, at + len)` from the mappings, keeping what is left of any it cuts.
    fn cut(&mut self, at: usize, len: usize) {
        self.generation += 1;
        let end = at + len;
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

/// The title page to pool table. Thread safe: the observer is called from title threads.
#[derive(Default)]
pub struct PoolTable {
    inner: RwLock<Inner>,
    /// [`PoolTable::signature`]s computed at generation `.0`, by range: kept outside `inner` so
    /// concurrent `read_plain` / `resolve` calls on worker threads never block on each other.
    /// A world frame asks for the same large views' signatures thousands of times between two
    /// changes of the table, and each walks every mapping the view spans (`mir_resolve` about
    /// 50 ms a frame).
    signatures: Mutex<(u64, baremetal_core::fast_hash::HashMap<(usize, usize), Option<u64>>)>,
    /// Sorted coalesced GPU pool map for descriptor translate; rebuilt when `generation` changes.
    gpu_map: Mutex<(u64, Vec<PoolMapEntry>)>,
    published_generation: std::sync::atomic::AtomicU64,
    #[cfg(target_os = "macos")]
    mapping_hull: [std::sync::atomic::AtomicUsize; 2],
}

impl PoolTable {
    fn read(&self) -> RwLockReadGuard<'_, Inner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, Inner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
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

    /// Identify the live physical allocation used to make a Metal pool wrapper.
    #[cfg(target_os = "macos")]
    pub(super) fn live_pool(&self, id: usize, base: usize, len: usize) -> Option<PoolInfo> {
        self.read()
            .pools
            .get(&id)
            .filter(|pool| pool.base == base && pool.len == len)
            .cloned()
    }

    /// Pin the pool's own mapping before creating any reference for sealed GPU work.
    #[cfg(target_os = "macos")]
    pub(super) fn pin_backing(&self, pool: &PoolInfo) -> Option<Arc<()>> {
        let mut g = self.write();
        if g.pools.get(&pool.id) != Some(pool) {
            return None;
        }
        let lease = g.backing_leases.entry(pool.id).or_default();
        if let Some(existing) = lease.upgrade() {
            return Some(existing);
        }
        let backing = Arc::new(());
        *lease = Arc::downgrade(&backing);
        Some(backing)
    }

    /// Call only for released IDs. The observer has removed them, so no new lease can start.
    #[cfg(target_os = "macos")]
    pub(super) fn released_backing_idle(&self, ids: &[usize]) -> bool {
        let mut g = self.write();
        if ids.iter().any(|id| {
            g.backing_leases
                .get(id)
                .is_some_and(|lease| lease.strong_count() != 0)
        }) {
            return false;
        }
        for id in ids {
            g.backing_leases.remove(id);
        }
        true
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
        let Ok(addr) = usize::try_from(addr) else {
            return false;
        };
        let Ok(len) = usize::try_from(len) else {
            return false;
        };
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        if len == 0 {
            return false;
        }
        let g = self.read();
        if g.maps
            .range(..addr)
            .next_back()
            .is_some_and(|(&a, m)| a + m.len > addr && g.pools.contains_key(&m.pool))
        {
            return true;
        }
        g.maps
            .range(addr..end)
            .any(|(_, m)| g.pools.contains_key(&m.pool))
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
            let mut sigs = self.signatures.lock().unwrap_or_else(|e| e.into_inner());
            if sigs.0 != generation {
                sigs.0 = generation;
                sigs.1.clear();
            }
            if let Some(&known) = sigs.1.get(&(addr, len)) {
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

    /// Sorted, non-overlapping title runs for GPU descriptor translate.
    /// `resolve_gpu(pool_id)` returns the Metal GPU VA of that pool buffer's base, or `None` to omit.
    /// Cached by [`Self::generation`]; rebuilt only when pools map/unmap.
    pub fn gpu_map_entries(&self, mut resolve_gpu: impl FnMut(usize) -> Option<u64>) -> Vec<PoolMapEntry> {
        let generation = self.generation();
        {
            let cache = self.gpu_map.lock().unwrap_or_else(|e| e.into_inner());
            if cache.0 == generation {
                return cache.1.clone();
            }
        }
        let built = {
            let g = self.read();
            let mut out: Vec<PoolMapEntry> = Vec::new();
            for (&at, m) in &g.maps {
                if m.len == 0 || !g.pools.contains_key(&m.pool) {
                    continue;
                }
                let Some(gpu_base) = resolve_gpu(m.pool) else {
                    continue;
                };
                let title_va = at as u64;
                let len = m.len as u64;
                let metal_gpu_va = gpu_base + m.offset as u64;
                if let Some(last) = out.last_mut() {
                    let last_end = last.title_va + last.len;
                    let last_gpu_end = last.metal_gpu_va + last.len;
                    if last_end == title_va && last_gpu_end == metal_gpu_va {
                        last.len += len;
                        continue;
                    }
                }
                out.push(PoolMapEntry {
                    title_va,
                    len,
                    metal_gpu_va,
                });
            }
            out
        };
        let mut cache = self.gpu_map.lock().unwrap_or_else(|e| e.into_inner());
        if cache.0 != generation {
            *cache = (generation, built.clone());
        }
        built
    }

    /// The title ranges whose mappings changed after generation `since` (merged, sorted), or
    /// `None` when the log no longer reaches back that far.
    pub fn changed_since(&self, since: u64) -> Option<Vec<(usize, usize)>> {
        let g = self.read();
        let ranges = g.changes_since(since)?.collect();
        drop(g);
        Some(merge_ranges(ranges))
    }

    /// Snapshot the changed GPU pages and only their overlapping mappings, under one lock.
    /// Align outwards: a change to part of a page can make the whole page unmappable.
    pub(super) fn page_changes_since(&self, since: u64) -> Option<(u64, Vec<PageChange>)> {
        let g = self.read();
        let ranges = g
            .changes_since(since)?
            .filter_map(|(start, end)| {
                let start = start & !(PAGE as usize - 1);
                let end = end.min(ADDRESS_LIMIT as usize).next_multiple_of(PAGE as usize);
                (start < end).then_some((start, end))
            })
            .collect();
        let changes = merge_ranges(ranges)
            .into_iter()
            .map(|(start, end)| {
                let before = g
                    .maps
                    .range(..start)
                    .next_back()
                    .filter(|&(&at, m)| at + m.len > start);
                let mappings = before
                    .into_iter()
                    .chain(g.maps.range(start..end))
                    .filter_map(|(&at, m)| g.page_mapping(at, m))
                    .collect();
                PageChange {
                    range: start as u64..end as u64,
                    mappings,
                }
            })
            .collect();
        Some((g.generation, changes))
    }

    pub(super) fn page_mappings(&self) -> (u64, Vec<Mapping>) {
        let g = self.read();
        let maps = g
            .maps
            .iter()
            .filter_map(|(&at, m)| g.page_mapping(at, m))
            .collect();
        (g.generation, maps)
    }

    fn generation_published(&self) -> u64 {
        self.published_generation.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The mapping containing title address `addr`, if any, without copying the table.
    pub(crate) fn mapping_at(&self, addr: u64) -> Option<Mapping> {
        let addr_usize = usize::try_from(addr).ok()?;
        let g = self.read();
        let (&at, m) = g.maps.range(..=addr_usize).next_back()?;
        if addr_usize - at >= m.len {
            return None;
        }
        g.page_mapping(at, m)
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

    /// Pools released since the last call; the host drops their buffers.
    pub fn take_released(&self) -> Vec<usize> {
        std::mem::take(&mut self.write().released)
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

    /// Copies `[addr, addr + out.len())` of title memory out of the pool's own mapping when one
    /// contiguous run covers it ([`Self::with_linear_mapping`]), or when up to eight adjacent
    /// mapped runs (possibly different pools) cover it without gaps. False on unmapped gaps,
    /// empty/`PLAIN_READ_MAX`-exceeding buffers, or pools with no own mapping. The caller then
    /// falls back to `safe_read`'s kernel call.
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
        if self.with_linear_mapping(addr as u64, out.len() as u64, |pool, src, _| {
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
        {
            return true;
        }
        // Fallback for reads spanning multiple non-contiguous pool mappings (up to 8 runs) while
        // still avoiding a kernel `mach_vm_read_overwrite` syscall.
        let Some(end) = addr.checked_add(out.len()) else {
            return false;
        };
        let g = self.read();
        let before = g
            .maps
            .range(..addr)
            .next_back()
            .filter(|&(&a, m)| a.saturating_add(m.len) > addr);
        let mut runs = [(std::ptr::null::<u8>(), 0usize, 0usize); 8];
        let mut count = 0usize;
        let mut cur = addr;
        for (&a, m) in before.into_iter().chain(g.maps.range(addr..end)) {
            if a > cur {
                return false;
            }
            let Some(pool) = g.pools.get(&m.pool) else {
                return false;
            };
            if pool.base == 0 || m.len == 0 {
                return false;
            }
            let start = cur.max(a);
            let stop = end.min(a.saturating_add(m.len));
            if start >= stop {
                continue;
            }
            let off = m.offset.checked_add(start - a);
            let len = stop - start;
            let Some(off) = off.filter(|&o| o.checked_add(len).is_some_and(|e| e <= pool.len)) else {
                return false;
            };
            if count == runs.len() {
                return false;
            }
            runs[count] = ((pool.base + off) as *const u8, start - addr, len);
            count += 1;
            cur = stop;
            if cur == end {
                break;
            }
        }
        if cur != end {
            return false;
        }
        for &(src, dst_off, len) in &runs[..count] {
            // SAFETY: each run is verified inside a live pool's read-write mapping while `g` is
            // held, and `dst_off..dst_off + len` lies within `out`.
            unsafe { copy_volatile(src, &mut out[dst_off..dst_off + len]) };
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

/// Copies `out.len()` bytes from `src` with volatile 8-byte (then 1-byte) loads.
///
/// # Safety
/// `src..src + out.len()` must be mapped and readable for the whole call.
unsafe fn copy_volatile(src: *const u8, out: &mut [u8]) {
    let (words, tail) = out.as_chunks_mut::<8>();
    for (i, dst) in words.iter_mut().enumerate() {
        // SAFETY: in range by the caller's contract; `[u8; 8]` has alignment 1.
        *dst = unsafe { src.add(i * 8).cast::<[u8; 8]>().read_volatile() };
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

fn merge_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

impl PoolObserver for PoolTable {
    fn pool_created(&self, pool: &PoolInfo) {
        let mut g = self.write();
        g.generation += 1;
        if g.pools.insert(pool.id, pool.clone()).is_some_and(|old| {
            old.base != pool.base || old.len != pool.len
        }) {
            let changed: Vec<_> = g
                .maps
                .iter()
                .filter(|(_, m)| m.pool == pool.id)
                .map(|(&at, m)| (at, at + m.len))
                .collect();
            for (start, end) in changed {
                g.note_change(start, end);
            }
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
        g.released.push(pool.id);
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
        // Inserting a zero-length map can replace the surviving suffix at this key.
        let changed_len = if len == 0 {
            g.maps.get(&at).map_or(0, |old| old.len)
        } else {
            len
        };
        g.note_change(at, at + changed_len);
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
        self.published_generation.store(g.generation, std::sync::atomic::Ordering::Release);
    }

    fn unmapped(&self, at: usize, len: usize) {
        let mut g = self.write();
        g.cut(at, len);
        g.note_change(at, at + len);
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
    fn gpu_map_entries_sorted_non_overlapping_and_updates_on_map_unmap() {
        let t = PoolTable::default();
        assert!(t.gpu_map_entries(|_| Some(0xB000_0000)).is_empty());

        let p = pool(1);
        let q = pool(2);
        t.pool_created(&p);
        t.pool_created(&q);
        let gpu = |id: usize| Some(0xB000_0000 + id as u64 * 0x1000_0000);

        for i in 0..3 {
            t.mapped(0x7000_0000 + i * 0x1_0000, 0x1_0000, &p, 0x4_0000 + i * 0x1_0000);
        }
        let mut resolves = 0u32;
        let entries = t.gpu_map_entries(|id| {
            resolves += 1;
            gpu(id)
        });
        assert!(resolves >= 1);
        let after_build = resolves;
        assert_eq!(
            entries,
            vec![PoolMapEntry {
                title_va: 0x7000_0000,
                len: 0x3_0000,
                metal_gpu_va: gpu(1).unwrap() + 0x4_0000,
            }]
        );
        let again = t.gpu_map_entries(|id| {
            resolves += 1;
            gpu(id)
        });
        assert_eq!(resolves, after_build);
        assert_eq!(again, entries);

        t.mapped(0x7004_0000, 0x1_0000, &q, 0);
        let after_gap = t.gpu_map_entries(gpu);
        assert_eq!(after_gap.len(), 2);
        assert!(after_gap[0].title_va < after_gap[1].title_va);
        assert_eq!(after_gap[0].title_va + after_gap[0].len, 0x7003_0000);
        assert_eq!(after_gap[1].title_va, 0x7004_0000);
        assert_eq!(after_gap[1].metal_gpu_va, gpu(2).unwrap());

        t.mapped(0x7003_0000, 0x1_0000, &p, 0x9_0000);
        let split = t.gpu_map_entries(gpu);
        assert!(split.windows(2).all(|w| w[0].title_va + w[0].len <= w[1].title_va));
        assert!(split.iter().any(|e| e.title_va == 0x7003_0000 && e.metal_gpu_va == gpu(1).unwrap() + 0x9_0000));

        t.unmapped(0x7000_0000, 0x5_0000);
        let cleared = t.gpu_map_entries(gpu);
        assert!(cleared.is_empty() || cleared.iter().all(|e| e.title_va >= 0x7005_0000));

        t.mapped(0x7100_0000, 0x1000, &p, 0);
        t.mapped(0x7200_0000, 0x1000, &q, 0);
        let only_q = t.gpu_map_entries(|id| (id == 2).then_some(0xC000_0000));
        assert_eq!(
            only_q,
            vec![PoolMapEntry {
                title_va: 0x7200_0000,
                len: 0x1000,
                metal_gpu_va: 0xC000_0000,
            }]
        );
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
        assert!(!t.any_mapped((0x10_0000 + 2 * PAGE) as u64, PAGE as u64));
        assert!(t.any_mapped((0x10_0000 + 2 * PAGE) as u64, (PAGE + 1) as u64));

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
        // A mapping that does not continue the pool's run: multi-chunk still serves it.
        t.mapped(at + 0x2000, 0x1000, &pool, 0x3000);
        assert!(t.read_plain(at + 0x2000 - 32, &mut out));
        // Empty and over-long reads.
        assert!(!t.read_plain(at, &mut []));
        let mut long = vec![0u8; PLAIN_READ_MAX + 1];
        assert!(!t.read_plain(at, &mut long));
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
    fn concurrent_plain_reads_and_signatures_stay_consistent() {
        let pool_bytes = vec![0x5Au8; 64 << 10];
        let t = std::sync::Arc::new(PoolTable::default());
        let pool = PoolInfo {
            id: 1,
            base: pool_bytes.as_ptr() as usize,
            len: pool_bytes.len(),
            memory_entry: None,
        };
        t.pool_created(&pool);
        t.mapped(0x10_0000, pool_bytes.len(), &pool, 0);
        let initial_sig = t.signature(0x10_0000, 4096);
        assert!(initial_sig.is_some());

        std::thread::scope(|s| {
            for _ in 0..4 {
                let t = std::sync::Arc::clone(&t);
                s.spawn(move || {
                    let mut buf = [0u8; 64];
                    for _ in 0..200 {
                        assert!(t.read_plain(0x10_0000, &mut buf));
                        assert_eq!(buf, [0x5Au8; 64]);
                        assert_eq!(t.signature(0x10_0000, 4096), initial_sig);
                    }
                });
            }
        });

        t.unmapped(0x10_0000, 4096);
        assert_eq!(t.signature(0x10_0000, 4096), None);
    }

    #[test]
    fn read_plain_spans_non_contiguous_pool_runs_and_rejects_gaps() {
        let pool_a = vec![0xAAu8; 4096];
        let pool_b = vec![0xBBu8; 4096];
        let t = PoolTable::default();
        let pa = PoolInfo {
            id: 1,
            base: pool_a.as_ptr() as usize,
            len: pool_a.len(),
            memory_entry: None,
        };
        let pb = PoolInfo {
            id: 2,
            base: pool_b.as_ptr() as usize,
            len: pool_b.len(),
            memory_entry: None,
        };
        t.pool_created(&pa);
        t.pool_created(&pb);
        t.mapped(0x20_0000, 4096, &pa, 0);
        t.mapped(0x20_1000, 4096, &pb, 0);

        let mut out = [0u8; 32];
        assert!(t.read_plain(0x20_0ff0, &mut out));
        assert_eq!(&out[..16], &[0xAAu8; 16]);
        assert_eq!(&out[16..], &[0xBBu8; 16]);

        // Unmapped gap leaves `out` untouched and returns false.
        let mut gap = [0xCCu8; 32];
        assert!(!t.read_plain(0x20_1ff0, &mut gap));
        assert_eq!(gap, [0xCCu8; 32]);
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
