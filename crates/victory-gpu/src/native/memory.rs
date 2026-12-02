//! Title memory for the native host: which physical-page pool a title address shows.
//!
//! On the native host a GPU buffer wraps a pool's own mapping (one `MTLBuffer` per pool, zero copy),
//! so title writes and GPU writes are the same bytes. There is no shadow copy, no write guard, no
//! copy-back: `shadow.rs`, `watch.rs` and the page bitmaps of `victory_shader::emit` are Windows
//! only and never reached from here. What is left is a table from title pages to
//! `(pool, offset)`, which the pool observer of `victory_hle::modules::xmem_physical` (branch
//! `native/host-mem`, merged by `native/xmem-rest`) keeps current. The types below have the
//! observer's shape, so the host implements `PoolObserver` for [`PoolTable`] with a one-line
//! forward per method; this crate does not depend on `victory-hle`.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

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
    /// After [`Self::unmapped`], wait until direct readers of `[at, at + len)` drop their pins
    /// so the physical unmap cannot fault a concurrent memcpy. Default: no-op.
    fn wait_mapped_readers(&self, _at: usize, _len: usize) {}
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
    /// Inner generation when this mapping was inserted (remap detection for zero-copy textures).
    mapped_at: u64,
}

/// Half-open title ranges the pool table changed since the last [`PoolTable::take_dirty`].
/// [`DirtyRanges::Full`] means walk every followed view (flooded log or a whole-table event).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DirtyRanges {
    Full,
    Ranges(Vec<(usize, usize)>),
}

impl DirtyRanges {
    /// Whether `[base, end)` (half-open title addresses) overlaps any dirty range.
    #[inline]
    pub fn overlaps(&self, base: usize, end: usize) -> bool {
        match self {
            Self::Full => true,
            Self::Ranges(r) => r.iter().any(|&(a, e)| base < e && a < end),
        }
    }

    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Ranges(r) if r.is_empty())
    }
}

/// Cap on coalesced dirty ranges before a follow must walk every view.
const DIRTY_CAP: usize = 256;

/// Generations kept for [`PoolTable::page_changes_since`] / incremental GPU page maps.
const CHANGES_KEPT: usize = 16_384;

#[derive(Default)]
struct Inner {
    pools: BTreeMap<usize, PoolInfo>,
    /// Title address of a mapping to what it shows; mappings never overlap.
    maps: BTreeMap<usize, Map>,
    /// Pools released since the last [`PoolTable::take_released`]: their GPU buffers must go.
    released: Vec<usize>,
    /// Counts every change to pools and mappings ([`PoolTable::generation`]).
    generation: u64,
    /// Coalesced title ranges changed since the last [`PoolTable::take_dirty`].
    dirty: Vec<(usize, usize)>,
    /// `dirty` overflowed [`DIRTY_CAP`]: next take reports [`DirtyRanges::Full`].
    dirty_full: bool,
    /// Title ranges mappings changed over, with the generation of each change, oldest first.
    changes: std::collections::VecDeque<(u64, usize, usize)>,
    /// Generation from which [`Self::changes`] is whole.
    changes_floor: u64,
    /// Half-open `[start, end)` ranges pinned by direct mapped readers (no process-wide lock
    /// across the copy: only this table mutex briefly at pin/drop).
    pins: Vec<(usize, usize)>,
}

impl Inner {
    /// Records that title `[at, at + len)` changed (map, unmap, or cut).
    fn note_dirty(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        if end <= at {
            return;
        }
        self.note_change(at, end);
        if self.dirty_full {
            return;
        }
        if let Some(last) = self.dirty.last_mut() {
            // Overlap or touch: coalesce (mappings are often adjacent pages).
            if at <= last.1 && end >= last.0 {
                last.0 = last.0.min(at);
                last.1 = last.1.max(end);
                return;
            }
        }
        if self.dirty.len() >= DIRTY_CAP {
            self.dirty.clear();
            self.dirty_full = true;
            return;
        }
        self.dirty.push((at, end));
    }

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

    fn page_mapping(&self, at: usize, m: &Map) -> Option<super::addr::Mapping> {
        let pool = self.pools.get(&m.pool)?;
        Some(super::addr::Mapping {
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
        self.note_dirty(at, len);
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

/// Immutable maps+pools+generation published as one Arc (VICTORY_POOL_SNAPSHOT).
#[derive(Clone)]
struct PoolSnap {
    generation: u64,
    maps: BTreeMap<usize, Map>,
    pools: BTreeMap<usize, PoolInfo>,
}

/// `VICTORY_POOL_SNAPSHOT=1|check`: readers clone a published `Arc` under a brief `RwLock` read
/// (s133: no Arc-from-raw race; no `arc-swap` in the workspace lockfile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolSnapshotMode {
    Off,
    On,
    Check,
}

fn pool_snapshot_mode() -> PoolSnapshotMode {
    static MODE: OnceLock<PoolSnapshotMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_POOL_SNAPSHOT").as_deref() {
        Ok("1") => PoolSnapshotMode::On,
        Ok("check") => PoolSnapshotMode::Check,
        _ => PoolSnapshotMode::Off,
    })
}

/// The title page to pool table. Thread safe: the observer is called from title threads.
pub struct PoolTable {
    inner: Mutex<Inner>,
    pin_cvar: Condvar,
    published_generation: std::sync::atomic::AtomicU64,
    /// Readers clone the `Arc` under a read lock held only for the clone (s133 UAF fix).
    published_snap: RwLock<Option<Arc<PoolSnap>>>,
}

impl Default for PoolTable {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            pin_cvar: Condvar::new(),
            published_generation: std::sync::atomic::AtomicU64::new(0),
            published_snap: RwLock::new(None),
        }
    }
}

impl PoolTable {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Publish maps+pools+generation as one Arc while still holding the table mutex.
    /// Snap is installed before `published_generation` so gen never leads the Arc (s133).
    fn publish_snap(&self, g: &Inner) {
        if !matches!(pool_snapshot_mode(), PoolSnapshotMode::Off) {
            self.store_snap_arc(g);
        }
        self.published_generation
            .store(g.generation, AtomicOrdering::Release);
    }

    fn store_snap_arc(&self, g: &Inner) {
        let snap = Arc::new(PoolSnap {
            generation: g.generation,
            maps: g.maps.clone(),
            pools: g.pools.clone(),
        });
        *self
            .published_snap
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(snap);
    }

    #[cfg(test)]
    fn publish_snap_for_test(&self, g: &Inner) {
        self.store_snap_arc(g);
        self.published_generation
            .store(g.generation, AtomicOrdering::Release);
    }

    fn load_snap(&self) -> Option<Arc<PoolSnap>> {
        self.published_snap
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn signature_from_snap(snap: &PoolSnap, addr: u64, len: u64) -> Option<u64> {
        use std::hash::{Hash, Hasher};
        let (addr, len) = (usize::try_from(addr).ok()?, usize::try_from(len.max(1)).ok()?);
        let end = addr.checked_add(len)?;
        let (&at, m) = snap.maps.range(..=addr).next_back()?;
        if addr >= at + m.len {
            return None;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (at, m.len, m.pool, m.offset).hash(&mut h);
        let mut title_end = at + m.len;
        while end > title_end {
            let next = snap.maps.get(&title_end).filter(|n| n.len > 0)?;
            (title_end, next.len, next.pool, next.offset).hash(&mut h);
            title_end += next.len;
        }
        Some(h.finish())
    }

    fn signature_locked(&self, addr: u64, len: u64) -> Option<u64> {
        use std::hash::{Hash, Hasher};
        let (addr, len) = (usize::try_from(addr).ok()?, usize::try_from(len.max(1)).ok()?);
        let end = addr.checked_add(len)?;
        let g = self.lock();
        let (&at, m) = g.maps.range(..=addr).next_back()?;
        if addr >= at + m.len {
            return None;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (at, m.len, m.pool, m.offset).hash(&mut h);
        let mut title_end = at + m.len;
        while end > title_end {
            let next = g.maps.get(&title_end).filter(|n| n.len > 0)?;
            (title_end, next.len, next.pool, next.offset).hash(&mut h);
            title_end += next.len;
        }
        Some(h.finish())
    }

    /// The pool `[addr, addr + len)` lies in, and the pool-mapping address of `addr`. The range may
    /// run over several mappings when each follows the one before it both in title memory and in
    /// the same pool (the pages of one allocation are reported one mapping at a time, and titles
    /// build buffer views across them). A range over a gap, over two pools, or over mappings that
    /// are not next to each other in the pool is refused: one pointer cannot show it.
    pub fn resolve(&self, addr: u64, len: u64) -> Option<(PoolInfo, *const u8)> {
        self.resolve_or_refusal(addr, len).ok()
    }

    /// Runs with the mapped pool held stable against observer changes. The mapping version
    /// changes when any byte in the range is remapped, even to the same physical pages.
    pub(super) fn with_linear_mapping<T>(
        &self,
        addr: u64,
        len: u64,
        use_mapping: impl FnOnce(&PoolInfo, *const u8, u64) -> T,
    ) -> Option<T> {
        let (addr, len) = (
            usize::try_from(addr).ok()?,
            usize::try_from(len.max(1)).ok()?,
        );
        let g = self.lock();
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
        Some(use_mapping(
            pool,
            (pool.base + m.offset + (addr - at)) as *const u8,
            mapped_at,
        ))
    }

    /// Why [`Self::resolve`] refuses `[addr, addr + len)`, when it does. `None` when resolve
    /// would succeed.
    pub fn resolve_refusal(&self, addr: u64, len: u64) -> Option<&'static str> {
        match self.resolve_or_refusal(addr, len) {
            Ok(_) => None,
            Err(reason) => Some(reason.unwrap_or("unmapped at start")),
        }
    }

    fn resolve_or_refusal(&self, addr: u64, len: u64) -> Result<(PoolInfo, *const u8), Option<&'static str>> {
        let (addr, len) = (
            usize::try_from(addr).ok().ok_or(None)?,
            usize::try_from(len.max(1)).ok().ok_or(None)?,
        );
        let g = self.lock();
        let (&at, m) = g.maps.range(..=addr).next_back().ok_or(None)?;
        if addr >= at + m.len {
            return Err(None);
        }
        let end = addr.checked_add(len).ok_or(None)?;
        let (mut title_end, mut pool_end) = (at + m.len, m.offset + m.len);
        while end > title_end {
            let Some(next) = g.maps.get(&title_end) else {
                return Err(Some("gap in title mappings"));
            };
            // An empty mapping continues nothing: without this the walk would not advance.
            if next.len == 0 {
                return Err(Some("empty mapping"));
            }
            if next.pool != m.pool {
                return Err(Some("two pools"));
            }
            if next.offset != pool_end {
                return Err(Some("pool mappings not adjacent"));
            }
            title_end += next.len;
            pool_end += next.len;
        }
        let pool = g.pools.get(&m.pool).ok_or(None)?;
        Ok((
            pool.clone(),
            (pool.base + m.offset + (addr - at)) as *const u8,
        ))
    }

    /// The mappings over `[start, end)`, cut to it, in title order: `(title address, length,
    /// pool id, the address of those bytes in the pool's own mapping)`. Mappings of pools the
    /// table does not know are left out, as are empty ones.
    pub fn covering(&self, start: usize, end: usize) -> Vec<(usize, usize, usize, usize)> {
        let g = self.lock();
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

    /// Resolves the contiguous mapped prefix of `[addr, addr + len)`: returns
    /// [`ResolvedPrefix::Linear`] when all mapped pages up to `addr + len` (or the first unmapped
    /// gap) follow linearly in one pool, or [`ResolvedPrefix::Scattered`] with the mapped prefix
    /// byte length when they cross non-adjacent pool offsets or multiple pools without a gap.
    pub fn resolve_prefix(&self, addr: u64, len: u64) -> Option<ResolvedPrefix> {
        let (addr, len) = (
            usize::try_from(addr).ok()?,
            usize::try_from(len.max(1)).ok()?,
        );
        let g = self.lock();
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
        match pool_snapshot_mode() {
            PoolSnapshotMode::Off => self.signature_locked(addr, len),
            PoolSnapshotMode::On => match self.load_snap() {
                Some(s) => Self::signature_from_snap(&s, addr, len),
                None => self.signature_locked(addr, len),
            },
            PoolSnapshotMode::Check => {
                // Snap first, then locked: a publish between samples fails closed (s133).
                let snap_arc = self.load_snap();
                self.check_snap_gen_aligned(snap_arc.as_deref());
                let snap = snap_arc
                    .as_ref()
                    .and_then(|s| Self::signature_from_snap(s, addr, len));
                let locked = self.signature_locked(addr, len);
                if locked != snap {
                    panic!(
                        "VICTORY_POOL_SNAPSHOT=check: signature mismatch locked={locked:?} snap={snap:?} addr={addr:#x} len={len}"
                    );
                }
                locked
            }
        }
    }

    /// Snapshot generation for cache exactness (s70/s72: re-validate before using a wrap).
    pub fn snap_generation(&self) -> Option<u64> {
        self.load_snap().map(|s| s.generation)
    }

    /// Fail closed if a published snap's generation disagrees with `published_generation`.
    fn check_snap_gen_aligned(&self, snap: Option<&PoolSnap>) {
        let Some(s) = snap else {
            return;
        };
        let published = self
            .published_generation
            .load(std::sync::atomic::Ordering::Acquire);
        if s.generation != published {
            panic!(
                "VICTORY_POOL_SNAPSHOT=check: snap generation {} != published {}",
                s.generation, published
            );
        }
    }

    /// A number that changes whenever a pool or a mapping does: what a table built from
    /// [`PoolTable::mappings`] is current for.
    pub fn generation(&self) -> u64 {
        // Prefer the published snap so gen never leads the Arc readers use (s133).
        if let Some(s) = self.load_snap() {
            return s.generation;
        }
        self.published_generation
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// The mapping containing title address `addr`, if any. The returned guard keeps a
    /// [`MappedPin`] until drop so physical unmap waits out the caller's use of `base` (s167/s170).
    pub(super) fn mapping_at(&self, addr: u64) -> Option<MappingAt<'_>> {
        let addr_usize = usize::try_from(addr).ok()?;
        let from_snap = |snap: &PoolSnap| -> Option<super::addr::Mapping> {
            let (&at, m) = snap.maps.range(..=addr_usize).next_back()?;
            if addr_usize - at >= m.len {
                return None;
            }
            let pool = snap.pools.get(&m.pool)?;
            Some(super::addr::Mapping {
                at: at as u64,
                len: m.len as u64,
                pool: pool.id,
                base: pool.base,
                pool_len: pool.len as u64,
                offset: m.offset as u64,
            })
        };
        let locked_at = || {
            let g = self.lock();
            match g.maps.range(..=addr_usize).next_back() {
                Some((&at, m)) if addr_usize - at < m.len => g.page_mapping(at, m),
                _ => None,
            }
        };
        let hold = |mapping: super::addr::Mapping| -> Option<MappingAt<'_>> {
            let pin = self.pin_mapped(mapping.at as usize, mapping.len as usize)?;
            Some(MappingAt {
                mapping,
                _pin: pin,
            })
        };
        match pool_snapshot_mode() {
            PoolSnapshotMode::Off => hold(locked_at()?),
            PoolSnapshotMode::On => {
                let mapping = match self.load_snap() {
                    Some(s) => from_snap(&s)?,
                    None => locked_at()?,
                };
                hold(mapping)
            }
            PoolSnapshotMode::Check => {
                let snap_arc = self.load_snap();
                self.check_snap_gen_aligned(snap_arc.as_deref());
                let snap = snap_arc.as_ref().and_then(|s| from_snap(s));
                let locked = locked_at();
                if locked != snap {
                    panic!("VICTORY_POOL_SNAPSHOT=check: mapping_at mismatch addr={addr:#x}");
                }
                hold(locked?)
            }
        }
    }

    /// Snapshot the changed GPU pages and only their overlapping mappings, under one lock.
    /// Align outwards: a change to part of a page can make the whole page unmappable.
    pub(super) fn page_changes_since(
        &self,
        since: u64,
    ) -> Option<(u64, Vec<super::addr::PageChange>)> {
        use super::addr::{ADDRESS_LIMIT, PAGE, PageChange};
        let g = self.lock();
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

    pub(super) fn page_mappings(&self) -> (u64, Vec<super::addr::Mapping>) {
        let g = self.lock();
        let maps = g
            .maps
            .iter()
            .filter_map(|(&at, m)| g.page_mapping(at, m))
            .collect();
        (g.generation, maps)
    }

    /// Every mapping, by title address: `(at, len, pool, offset in the pool)`.
    pub fn mappings(&self) -> (u64, Vec<(usize, usize, PoolInfo, usize)>) {
        let g = self.lock();
        let maps = g
            .maps
            .iter()
            .filter_map(|(&at, m)| Some((at, m.len, g.pools.get(&m.pool)?.clone(), m.offset)))
            .collect();
        (g.generation, maps)
    }

    /// Pools released since the last call; the host drops their buffers.
    pub fn take_released(&self) -> Vec<usize> {
        std::mem::take(&mut self.lock().released)
    }

    /// Current dirty ranges without clearing (for span refresh peeks).
    pub fn dirty(&self) -> DirtyRanges {
        let g = self.lock();
        if g.dirty_full {
            return DirtyRanges::Full;
        }
        DirtyRanges::Ranges(g.dirty.clone())
    }

    /// Test helper: force [`DirtyRanges::Full`] so probe scheduling tests still visit every key
    /// under `VICTORY_TEXTURE_DIRTY` (they assert cursor/round-robin, not the dirty skip).
    #[cfg(test)]
    pub fn test_dirty_full(&self) {
        let mut g = self.lock();
        g.dirty_full = true;
        g.dirty.clear();
    }

    /// Title ranges that changed since the last call (for change-only follow). Empty means no
    /// mapping changed; [`DirtyRanges::Full`] means walk every followed view.
    pub fn take_dirty(&self) -> DirtyRanges {
        let mut g = self.lock();
        if g.dirty_full {
            g.dirty_full = false;
            g.dirty.clear();
            return DirtyRanges::Full;
        }
        DirtyRanges::Ranges(std::mem::take(&mut g.dirty))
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
        let g = self.lock();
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
        let g = self.lock();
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

    /// Pin `[addr, addr + len)` for a direct read: bumps a per-range reader count under the
    /// table mutex, then releases it for the copy. [`PoolObserver::wait_mapped_readers`] blocks
    /// physical unmap of overlapping ranges until this guard drops. `None` if not fully mapped.
    pub fn pin_mapped(&self, addr: usize, len: usize) -> Option<MappedPin<'_>> {
        if len == 0 {
            return Some(MappedPin {
                table: self,
                start: addr,
                end: addr,
            });
        }
        let end = addr.checked_add(len)?;
        let mut g = self.lock();
        if !fully_mapped_locked(&g, addr, end) {
            return None;
        }
        g.pins.push((addr, end));
        drop(g);
        Some(MappedPin {
            table: self,
            start: addr,
            end,
        })
    }

    /// Block until no [`Self::pin_mapped`] guard overlaps `[addr, addr + len)`.
    pub fn wait_mapped_readers(&self, addr: usize, len: usize) {
        let Some(end) = addr.checked_add(len) else {
            return;
        };
        if len == 0 {
            return;
        }
        let mut g = self.lock();
        while g.pins.iter().any(|&(a, e)| a < end && addr < e) {
            g = self
                .pin_cvar
                .wait(g)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Whether every byte in `[addr, addr + len)` is mapped in a live pool.
    /// Uses the host's map table only (no `mach_vm_region` / `mach_vm_read_overwrite`).
    pub fn fully_mapped(&self, addr: u64, len: u64) -> bool {
        let Ok(addr) = usize::try_from(addr) else {
            return false;
        };
        let Ok(len) = usize::try_from(len) else {
            return false;
        };
        if len == 0 {
            return true;
        }
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        let g = self.lock();
        fully_mapped_locked(&g, addr, end)
    }

    /// Collects coalesced mapped `[start, stop)` spans overlapping `[addr, end)`.
    /// Returns `None` when nothing overlaps.
    fn mapped_spans(
        &self,
        addr: usize,
        end: usize,
    ) -> Option<([(usize, usize); 8], usize, Vec<(usize, usize)>)> {
        let mut inline = [(0usize, 0usize); 8];
        let mut inline_len = 0usize;
        let mut extra: Vec<(usize, usize)> = Vec::new();
        {
            let g = self.lock();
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
        Some((inline, inline_len, extra))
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
        let (inline, inline_len, extra) = self.mapped_spans(addr, end)?;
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

    /// Like [`Self::read_mapped_with`], but refuses any unmapped gap (no zero-fill).
    /// Returns `None` when the range is not fully covered by the host map table; callers fall
    /// back to a fault-safe path. `Some(true)` means every byte was mapped and `read_span` ok.
    pub fn read_mapped_whole_with(
        &self,
        addr: usize,
        out: &mut [u8],
        mut read_span: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<bool> {
        if out.is_empty() {
            return Some(true);
        }
        let end = addr.checked_add(out.len())?;
        let (inline, inline_len, extra) = self.mapped_spans(addr, end)?;
        let mut cur = addr;
        for &(start, stop) in inline[..inline_len].iter().chain(extra.iter()) {
            if start != cur {
                return None;
            }
            cur = stop;
        }
        if cur != end {
            return None;
        }
        let mut whole = true;
        for &(start, stop) in inline[..inline_len].iter().chain(extra.iter()) {
            if !read_span(start, &mut out[start - addr..stop - addr]) {
                whole = false;
            }
        }
        Some(whole)
    }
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
        let mut g = self.lock();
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
        self.publish_snap(&g);
    }

    fn pool_released(&self, pool: &PoolInfo) {
        let mut g = self.lock();
        g.generation += 1;
        let gone: Vec<(usize, usize)> = g
            .maps
            .iter()
            .filter(|(_, m)| m.pool == pool.id)
            .map(|(&at, m)| (at, m.len))
            .collect();
        g.pools.remove(&pool.id);
        g.maps.retain(|_, m| m.pool != pool.id);
        g.released.push(pool.id);
        if gone.len() > DIRTY_CAP {
            g.dirty.clear();
            g.dirty_full = true;
            for (at, len) in &gone {
                g.note_change(*at, *at + *len);
            }
        } else {
            for (at, len) in gone {
                g.note_dirty(at, len);
            }
        }
        self.publish_snap(&g);
    }

    fn mapped(&self, at: usize, len: usize, pool: &PoolInfo, offset: usize) {
        let mut g = self.lock();
        g.pools.entry(pool.id).or_insert_with(|| pool.clone());
        g.cut(at, len);
        let mapped_at = g.generation;
        let (mut at, mut len, mut offset, mut mapped_at) = (at, len, offset, mapped_at);
        // Same predicate as resolve / read coalescing: join a predecessor that
        // ends here in title address and continues in the same pool.
        if len > 0
            && let Some((&prev_at, prev)) = g.maps.range(..at).next_back()
            && prev_at + prev.len == at
            && prev.pool == pool.id
            && prev.len > 0
            && prev.offset + prev.len == offset
        {
            offset = prev.offset;
            len += prev.len;
            at = prev_at;
            mapped_at = mapped_at.max(prev.mapped_at);
            g.maps.remove(&prev_at);
        }
        g.maps.insert(
            at,
            Map {
                len,
                pool: pool.id,
                offset,
                mapped_at,
            },
        );
        if len > 0
            && let Some((&next_at, next)) = g.maps.range(at + 1..).next()
            && at + len == next_at
            && next.pool == pool.id
            && next.len > 0
            && offset + len == next.offset
        {
            let next_len = next.len;
            let next_mapped = next.mapped_at;
            g.maps.remove(&next_at);
            g.maps.insert(
                at,
                Map {
                    len: len + next_len,
                    pool: pool.id,
                    offset,
                    mapped_at: mapped_at.max(next_mapped),
                },
            );
        }
        self.publish_snap(&g);
    }

    fn unmapped(&self, at: usize, len: usize) {
        let mut g = self.lock();
        g.cut(at, len);
        self.publish_snap(&g);
    }

    fn wait_mapped_readers(&self, at: usize, len: usize) {
        PoolTable::wait_mapped_readers(self, at, len);
    }
}

/// [`PoolTable::mapping_at`] result: mapping plus a pin held for the caller's use of `base`.
pub(super) struct MappingAt<'a> {
    mapping: super::addr::Mapping,
    _pin: MappedPin<'a>,
}

impl std::ops::Deref for MappingAt<'_> {
    type Target = super::addr::Mapping;
    fn deref(&self) -> &Self::Target {
        &self.mapping
    }
}

/// Guard from [`PoolTable::pin_mapped`]: keeps the title VA alive until drop (unmap waits).
pub struct MappedPin<'a> {
    table: &'a PoolTable,
    start: usize,
    end: usize,
}

impl Drop for MappedPin<'_> {
    fn drop(&mut self) {
        if self.start == self.end {
            return;
        }
        let mut g = self.table.lock();
        if let Some(i) = g
            .pins
            .iter()
            .position(|&(a, e)| a == self.start && e == self.end)
        {
            g.pins.swap_remove(i);
        }
        drop(g);
        self.table.pin_cvar.notify_all();
    }
}

fn fully_mapped_locked(g: &Inner, addr: usize, end: usize) -> bool {
    let mut cur = addr;
    while cur < end {
        let Some((&a, m)) = g.maps.range(..=cur).next_back() else {
            return false;
        };
        if m.len == 0 || !g.pools.contains_key(&m.pool) || a > cur || a.saturating_add(m.len) <= cur {
            return false;
        }
        cur = a.saturating_add(m.len);
    }
    true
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

    #[test]
    fn take_dirty_coalesces_maps_and_reports_empty_after_pool_created_alone() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        assert!(t.take_dirty().is_empty(), "pool_created leaves no dirty ranges");
        t.mapped(0x7000_0000, 0x10_0000, &p, 0);
        t.mapped(0x7010_0000, 0x10_0000, &p, 0x10_0000);
        match t.take_dirty() {
            DirtyRanges::Ranges(r) => {
                assert_eq!(r, vec![(0x7000_0000, 0x7020_0000)], "adjacent maps coalesce");
            }
            DirtyRanges::Full => panic!("two maps must not flood"),
        }
        assert!(t.take_dirty().is_empty());
        t.mapped(0x8000_0000, 0x1000, &p, 0);
        t.unmapped(0x8000_0000, 0x1000);
        match t.take_dirty() {
            DirtyRanges::Ranges(r) => assert_eq!(r, vec![(0x8000_0000, 0x8000_1000)]),
            DirtyRanges::Full => panic!("unmap of one range must not flood"),
        }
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

    /// s70: snap generation and maps content are one Arc — no half-publish window.
    #[test]
    fn pool_snap_publish_is_atomic_with_generation() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x7000_0000, 65536, &p, 0);
        // Force a snap even when VICTORY_POOL_SNAPSHOT is off in the process.
        {
            let g = t.lock();
            t.publish_snap_for_test(&g);
        }
        let snap = t.load_snap().expect("snap after publish");
        assert_eq!(snap.generation, t.generation());
        assert_eq!(snap.generation, t.mappings().0);
        let from_snap = PoolTable::signature_from_snap(&snap, 0x7000_0100, 16);
        let locked = t.signature_locked(0x7000_0100, 16);
        assert_eq!(from_snap, locked);
        assert!(from_snap.is_some());
        t.unmapped(0x7000_0000, 65536);
        {
            let g = t.lock();
            t.publish_snap_for_test(&g);
        }
        let snap2 = t.load_snap().expect("snap after unmap");
        assert!(snap2.generation > snap.generation);
        assert!(PoolTable::signature_from_snap(&snap2, 0x7000_0100, 16).is_none());
        // Stale Arc still describes the pre-unmap world (lifetime of the snap, not of title pages).
        assert!(PoolTable::signature_from_snap(&snap, 0x7000_0100, 16).is_some());
    }

    /// s72 shape: after unmap, a gen-cached wrap must not trust generation alone — signature is None.
    #[test]
    fn unmap_invalidates_signature_before_generation_cache_can_reuse() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x7000_0000, 65536, &p, 0);
        {
            let g = t.lock();
            t.publish_snap_for_test(&g);
        }
        let sig = t.signature_locked(0x7000_0000, 256).unwrap();
        let before = t.generation();
        t.unmapped(0x7000_0000, 65536);
        {
            let g = t.lock();
            t.publish_snap_for_test(&g);
        }
        assert!(t.generation() > before);
        assert!(t.signature_locked(0x7000_0000, 256).is_none());
        // Re-validate path used by title_alias: gen moved and signature is None — fail closed.
        assert_ne!(t.signature_locked(0x7000_0000, 256), Some(sig));
    }

    /// s133: concurrent publish vs load_snap must not UAF (RwLock Arc clone, not AtomicPtr bump).
    #[test]
    fn pool_snap_concurrent_swap_and_load() {
        use std::sync::{Arc, Barrier};
        let t = Arc::new(PoolTable::default());
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x7000_0000, 65536, &p, 0);
        {
            let g = t.lock();
            t.publish_snap_for_test(&g);
        }
        let barrier = Arc::new(Barrier::new(3));
        let mut handles = Vec::new();
        for role in 0..2 {
            let t = Arc::clone(&t);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..5_000 {
                    if role == 0 {
                        let g = t.lock();
                        t.publish_snap_for_test(&g);
                        drop(g);
                        if i % 64 == 0 {
                            let _ = t.signature_locked(0x7000_0100, 16);
                        }
                    } else if let Some(s) = t.load_snap() {
                        let _ = PoolTable::signature_from_snap(&s, 0x7000_0100, 16);
                        let _ = s.generation;
                    }
                }
            }));
        }
        barrier.wait();
        for i in 0..5_000 {
            if let Some(s) = t.load_snap() {
                let _ = s.generation;
            }
            if i % 128 == 0 {
                let g = t.lock();
                t.publish_snap_for_test(&g);
            }
        }
        for h in handles {
            h.join().expect("snap race thread");
        }
        assert!(t.load_snap().is_some());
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
        assert_eq!(t.resolve_refusal(0x700F_FFF0, 0x20), Some("gap in title mappings"));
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
        // Adjacent same-pool pages coalesce into one table entry (runs, not pages).
        assert_eq!(t.mappings().1.len(), 1);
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
        assert_eq!(t.mappings().1.len(), 2);
        assert!(t.resolve(0x7002_fff0, 0x20).is_none());
        assert!(t.resolve(0x7003_0000, 0x10).is_some());
        // The next title page shows another pool at the offset that would follow.
        t.mapped(0x7003_0000, 0x1_0000, &q, 0x7_0000);
        assert!(t.resolve(0x7002_fff0, 0x20).is_none());
        // A length that wraps is refused, not followed.
        assert!(t.resolve(0x7000_0000, u64::MAX).is_none());
    }

    #[test]
    fn mapped_coalesces_adjacent_same_pool_runs_and_unmapped_splits_them() {
        let t = PoolTable::default();
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x7000_0000, 0x1_0000, &p, 0x4_0000);
        t.mapped(0x7002_0000, 0x1_0000, &p, 0x6_0000);
        assert_eq!(t.mappings().1.len(), 2, "a hole keeps two runs");
        // Filling the hole joins predecessor and successor into one run.
        t.mapped(0x7001_0000, 0x1_0000, &p, 0x5_0000);
        let maps = t.mappings().1;
        assert_eq!(maps.len(), 1);
        assert_eq!(
            (maps[0].0, maps[0].1, maps[0].3),
            (0x7000_0000, 0x3_0000, 0x4_0000)
        );
        // Unmap of the middle splits the coalesced run (split-on-unmap rule).
        t.unmapped(0x7001_0000, 0x1_0000);
        let maps = t.mappings().1;
        assert_eq!(maps.len(), 2);
        assert_eq!(
            (maps[0].0, maps[0].1, maps[0].3),
            (0x7000_0000, 0x1_0000, 0x4_0000)
        );
        assert_eq!(
            (maps[1].0, maps[1].1, maps[1].3),
            (0x7002_0000, 0x1_0000, 0x6_0000)
        );
        assert!(t.resolve(0x7000_fff0, 0x20).is_none());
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

    /// s167/s170: MappingAt's pin blocks wait_mapped_readers until the guard drops.
    #[test]
    fn mapping_at_pin_outlives_returned_mapping() {
        use std::sync::{Arc, Barrier};
        use std::time::{Duration, Instant};
        let t = Arc::new(PoolTable::default());
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x9000_0000, 0x1_0000, &p, 0);
        {
            let g = t.lock();
            t.publish_snap_for_test(&g);
        }
        let held = t.mapping_at(0x9000_0100).expect("mapped");
        let _ = held.base;
        let barrier = Arc::new(Barrier::new(2));
        let t2 = Arc::clone(&t);
        let b2 = Arc::clone(&barrier);
        let waiter = std::thread::spawn(move || {
            b2.wait();
            let start = Instant::now();
            t2.wait_mapped_readers(0x9000_0000, 0x1_0000);
            start.elapsed()
        });
        barrier.wait();
        std::thread::sleep(Duration::from_millis(50));
        drop(held);
        let waited = waiter.join().expect("waiter");
        assert!(
            waited >= Duration::from_millis(40),
            "unmap wait should have blocked on MappingAt pin: {waited:?}"
        );
    }

    #[test]
    fn read_mapped_whole_with_refuses_gaps_without_zero_fill() {
        let t = PoolTable::default();
        let (pa, pb) = (pool(1), pool(2));
        t.pool_created(&pa);
        t.pool_created(&pb);
        t.mapped(0x9000_0000, 0x1_0000, &pa, 0);
        t.mapped(0x9002_0000, 0x1_0000, &pb, 0);

        let mut out = vec![0xAAu8; 0x3_0000];
        assert_eq!(
            t.read_mapped_whole_with(0x9000_0000, &mut out, |_, _| panic!("gap must refuse")),
            None
        );
        assert!(out.iter().all(|&b| b == 0xAA), "no zero-fill on refuse");

        t.mapped(0x9001_0000, 0x1_0000, &pa, 0x1_0000);
        out.fill(0xAA);
        let mut spans = Vec::new();
        assert_eq!(
            t.read_mapped_whole_with(0x9000_0000, &mut out, |at, dst| {
                spans.push((at, dst.len()));
                dst.fill(0x5A);
                true
            }),
            Some(true)
        );
        assert_eq!(spans, vec![(0x9000_0000, 0x3_0000)]);
        assert!(out.iter().all(|&b| b == 0x5A));
    }

    /// Forced schedule: after unmapped cuts the table, wait_mapped_readers still drains an open pin.
    #[test]
    fn wait_mapped_readers_drains_pin_after_table_unmap() {
        use std::sync::{Arc, Barrier};
        use std::time::{Duration, Instant};

        let t = Arc::new(PoolTable::default());
        let p = pool(1);
        t.pool_created(&p);
        t.mapped(0x9000_0000, 0x1_0000, &p, 0);
        let pin = t.pin_mapped(0x9000_0000, 0x1_0000).expect("pin");
        t.unmapped(0x9000_0000, 0x1_0000);
        assert!(!t.fully_mapped(0x9000_0000, 0x1_0000), "table cut for new readers");

        let barrier = Arc::new(Barrier::new(2));
        let t2 = Arc::clone(&t);
        let b2 = Arc::clone(&barrier);
        let waiter = std::thread::spawn(move || {
            b2.wait();
            let start = Instant::now();
            t2.wait_mapped_readers(0x9000_0000, 0x1_0000);
            start.elapsed()
        });
        barrier.wait();
        std::thread::sleep(Duration::from_millis(50));
        drop(pin);
        let waited = waiter.join().unwrap();
        assert!(waited >= Duration::from_millis(40), "pin must block physical-unmap wait ({waited:?})");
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
}

/// A regression measure, run by hand (`cargo test --release -p victory-gpu --lib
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
}
