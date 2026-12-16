//! The pool-offset contract: title memory at addresses a shader computes, on the native host.
//!
//! A translated shader reads a pointer it computed (`global_load`, `s_load` from a loaded address,
//! stores, atomics, BVH nodes) by looking its 40-bit title address up in a page table, the root SRV
//! `t0` in `baremetal_shader::emit::MEMORY_SPACE` (translator notes, "Title memory"): per 64 KiB title
//! page a resource-heap index of a raw buffer view and the low dword of the title address that view
//! starts at, so that the byte offset in the view is `address low dword - start`. DXIL has no way to
//! dereference a 64-bit address, and the converter's raw buffers are views `{GPU address, size}`
//! read from the descriptor heap, so this is also what Metal can express; the translator stays as
//! it is, and the host fills the table differently:
//!
//! * D3D12: views of host *copies* of title memory, refreshed per submission and copied back.
//! * Here: views of the pools themselves. A mapping `(title address, length, pool, offset)` of the
//!   pool table gives each of its 64 KiB pages `(pair of views of the pool buffer, start)`. There
//!   is one SRV/UAV pair of descriptors (two identical entries) per `(pool, 2 GiB chunk)`, a
//!   [`CHUNK`] plus a page long, because a view's size is 32 bits. The pairs live at fixed
//!   resource-heap indices just past the title's own entries of the heap the shader runs with
//!   (a heap is [`RESERVED`] entries longer than the title made it, and has a table of its own,
//!   whose view indices say where). Pair 0 is the null view (size 0, bounds-checked by the
//!   converter): what a page no pool shows reads as, with its writes dropped.
//! * `Options::zero_copy_memory`: the shader marks no pages and binds no bitmap, so the table is
//!   all the host binds besides the heap.
//!
//! The table is rebuilt (into a new buffer: the GPU may still read the old one) when the pool table
//! changed since it was made. shortcut: whole, not incrementally; at 64 KiB a page and 8 bytes an
//! entry, 16 GiB of mappings is 2 MiB of words. A 64 KiB title page that is not wholly inside one
//! mapping of one pool (mappings of 16 KiB granularity, or a pool boundary) is a null page.

use std::rc::Rc;
use baremetal_backend::backend::ComputeBackend;

/// Bytes of a title page of the table (the console's allocation granularity).
pub const PAGE: u64 = 1 << 16;
/// How much of a pool one view pair covers before the next one starts: `size` is 32 bits.
pub const CHUNK: u64 = 1 << 31;
/// Pairs of views the host writes into every resource heap (pair 0 is the null view).
pub const PAIRS: usize = 256;
/// Entries the host adds to every resource heap, for the view pairs.
pub const RESERVED: usize = 2 * PAIRS;
/// Pairs of views used when sub-pool chunking (`BAREMETAL_POOL_CHUNKS`) is enabled.
pub const CHUNKED_PAIRS: usize = 2048;
/// Entries the host adds to every resource heap when sub-pool chunking is enabled.
pub const CHUNKED_RESERVED: usize = 2 * CHUNKED_PAIRS;

/// Reserved heap entries for `chunked` mode.
#[inline]
pub fn reserved_for(chunked: bool) -> usize {
    if chunked { CHUNKED_RESERVED } else { RESERVED }
}

/// Active reserved heap entries for the current `BAREMETAL_POOL_CHUNKS` setting.
pub fn active_reserved() -> usize {
    static ACTIVE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let chunked = matches!(
            baremetal_core::switches::POOL_CHUNKS.var().ok().as_deref(),
            Some("1" | "2" | "3")
        );
        reserved_for(chunked)
    })
}

/// Whether a resource heap of `count` entries has its pairs below the translator's clamp of heap
/// indices (and its own null view).
pub fn fits(count: usize) -> bool {
    count + active_reserved() < baremetal_shader::emit::NULL_BUFFER_VIEW as usize
}

/// Level 1 of the table: 4096 dwords (address bits 28-39), a level-2 block number.
const LEVEL_1: usize = 4096;
/// A level-2 block: 4096 entries of two dwords (address bits 16-27).
const BLOCK: usize = 4096 * 2;

/// What a view pair shows: `[chunk * CHUNK, ..)` of pool `pool` (whose mapping is at `base`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PairKey {
    pub pool: usize,
    pub base: usize,
    /// The pool's length.
    pub len: u64,
    pub chunk: u64,
}

/// A mapping of the pool table, as the table builder reads it.
#[derive(Clone, Copy, Debug)]
pub struct Mapping {
    pub at: u64,
    pub len: u64,
    pub pool: usize,
    pub base: usize,
    pub pool_len: u64,
    pub offset: u64,
}

/// The view pairs made so far: pair `n` (n >= 1) is `keys[n - 1]`, `None` once its pool was
/// released (the slot is free for the next pool). `epoch` changes whenever a slot that existed
/// changes (released or reused), so a heap whose pairs were written in another epoch writes them
/// all again; otherwise it only needs the ones after those it has.
#[derive(Debug)]
pub struct Pairs {
    pub keys: Vec<Option<PairKey>>,
    pub epoch: u64,
    /// Released slots (0-based) and the work mark at their release: not reused until that work
    /// finished. A job queued before the release reads the pair's heap entry when the GPU runs
    /// it; a reused slot would give it another pool's address there (#46).
    pub held: Vec<(usize, Option<u64>)>,
    limit: usize,
}

impl Default for Pairs {
    fn default() -> Self {
        Self::with_limit(PAIRS)
    }
}

#[cfg(test)]
thread_local! {
    /// Searches of the pair list ([`Pairs::pair`]) this thread made.
    static SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Pairs {
    /// Creates a pair table capped at `limit` total slots (including null pair 0).
    pub fn with_limit(limit: usize) -> Self {
        Self { keys: Vec::new(), epoch: 0, held: Vec::new(), limit }
    }

    pub(super) fn pair(&mut self, key: PairKey) -> Option<u32> {
        #[cfg(test)]
        SEARCHES.with(|n| n.set(n.get() + 1));
        let n = match self.keys.iter().rposition(|k| *k == Some(key)) {
            Some(n) => n,
            None => match (0..self.keys.len())
                .position(|n| self.keys[n].is_none() && self.held.iter().all(|h| h.0 != n))
            {
                Some(n) => {
                    self.keys[n] = Some(key);
                    self.epoch += 1;
                    n
                }
                None if self.keys.len() + 1 < self.limit => {
                    self.keys.push(Some(key));
                    self.keys.len() - 1
                }
                None => {
                    static FULL: std::sync::Once = std::sync::Once::new();
                    FULL.call_once(|| {
                        tracing::warn!(pairs = self.limit - 1, "every title memory view pair is taken: pages of further pools read as zero and drop their writes (first time)");
                    });
                    return None;
                }
            },
        };
        Some(n as u32 + 1)
    }

    /// Pool `pool` was released: its pairs are free for other pools.
    /// Returns the 1-based pair indices that were cleared.
    pub fn release(&mut self, pool: usize) -> Vec<u32> {
        let mut freed = Vec::new();
        for (idx, k) in self.keys.iter_mut().enumerate() {
            if k.is_some_and(|k| k.pool == pool) {
                *k = None;
                self.epoch += 1;
                freed.push(idx as u32 + 1);
            }
        }
        freed
    }

    /// Holds released pairs (1-based, as [`Self::release`] gives them) until work mark `mark`.
    pub fn hold(&mut self, freed: &[u32], mark: Option<u64>) {
        self.held.extend(freed.iter().map(|&n| (n as usize - 1, mark)));
    }

    /// Frees the held slots whose work is done.
    pub fn unhold(&mut self, done: impl Fn(u64) -> bool) {
        self.held.retain(|&(_, mark)| mark.is_some_and(|m| !done(m)));
    }

    /// The bytes of the pool a pair shows: from `chunk * CHUNK`, a chunk and a page long, as far
    /// as the pool goes.
    pub fn span(key: &PairKey) -> (u64, u32) {
        let from = key.chunk * CHUNK;
        (from, (key.len - from).min(CHUNK + PAGE) as u32)
    }

    /// The bytes of the pool a chunked pair shows: from `chunk * chunk_bytes`, `chunk_bytes + PAGE` long.
    pub fn span_with_chunk(key: &PairKey, chunk_bytes: u64) -> (u64, u32) {
        let from = key.chunk * chunk_bytes;
        (from, key.len.saturating_sub(from).min(chunk_bytes + PAGE) as u32)
    }
}

/// Heap index of the SRV of pair `n` in a heap whose pairs start at `first` (its title entries).
pub fn pair_index(first: u32, n: u32) -> u32 {
    first + 2 * n
}

/// Fills `dst` (length `2 * pairs`) with `pair` repeated (`[lo_u32, hi_u32]` in LE order).
#[inline]
fn splat_u64_pairs(dst: &mut [u32], pair: u64) {
    debug_assert_eq!(dst.len() % 2, 0);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{uint64x2_t, vdupq_n_u64, vreinterpretq_u8_u64, vst1q_u8};
        let bytes = dst.len() * 4;
        let ptr = dst.as_mut_ptr().cast::<u8>();
        // SAFETY: `ptr` is valid for `bytes` writable bytes; `vst1q_u8` requires only 1-byte alignment.
        unsafe {
            let v64: uint64x2_t = vdupq_n_u64(pair);
            let v = vreinterpretq_u8_u64(v64);
            let mut off = 0usize;
            while off + 64 <= bytes {
                vst1q_u8(ptr.add(off), v);
                vst1q_u8(ptr.add(off + 16), v);
                vst1q_u8(ptr.add(off + 32), v);
                vst1q_u8(ptr.add(off + 48), v);
                off += 64;
            }
            while off + 16 <= bytes {
                vst1q_u8(ptr.add(off), v);
                off += 16;
            }
            if off < bytes {
                let lo = pair as u32;
                let hi = (pair >> 32) as u32;
                dst[off / 4] = lo;
                dst[off / 4 + 1] = hi;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let lo = pair as u32;
        let hi = (pair >> 32) as u32;
        for pair_words in dst.chunks_exact_mut(2) {
            pair_words[0] = lo;
            pair_words[1] = hi;
        }
    }
}

/// The page table, in dwords: level 1, then the null block 0, then the blocks the mappings reach.
pub fn build(maps: &[Mapping], pairs: &mut Pairs, first: u32) -> Vec<u32> {
    let mut words = Vec::new();
    build_into(maps, pairs, first, &mut words);
    words
}

/// Rebuilds the page table into `words`, reusing its existing buffer capacity.
pub fn build_into(maps: &[Mapping], pairs: &mut Pairs, first: u32, words: &mut Vec<u32>) {
    const LIMIT_40BIT: u64 = 1u64 << 40;
    const L1_SPAN: u64 = 1u64 << 28;
    let null = pair_index(first, 0);
    let null_packed = u64::from(null);

    // Pre-count L1 blocks via a 512-byte stack bitmap so `words` reserves once.
    let mut l1_used = [0u64; 64];
    for m in maps {
        let Some(avail) = m.pool_len.checked_sub(m.offset.saturating_add(PAGE)) else {
            continue;
        };
        let from = m.at.next_multiple_of(PAGE);
        let limit_inc = m.at.saturating_add(avail);
        let max_end = (limit_inc & !(PAGE - 1)).saturating_add(PAGE);
        let end = (m.at + m.len) & !(PAGE - 1);
        let end = end.min(max_end).min(LIMIT_40BIT);
        if from >= end {
            continue;
        }
        let b0 = (from >> 28) as usize;
        let b1 = ((end - 1) >> 28) as usize;
        for b in b0..=b1 {
            l1_used[b >> 6] |= 1u64 << (b & 63);
        }
    }
    let l1_blocks: usize = l1_used.iter().map(|w| w.count_ones() as usize).sum();
    let reserve = LEVEL_1 + (1 + l1_blocks) * BLOCK;
    words.clear();
    if words.capacity() < reserve {
        words.reserve(reserve - words.capacity());
    }
    words.resize(LEVEL_1 + BLOCK, 0);
    splat_u64_pairs(&mut words[LEVEL_1..LEVEL_1 + BLOCK], null_packed);

    // The pages of a mapping share their pair a chunk (2 GiB) and an L1 block (256 MiB) at a time.
    let mut last: Option<(PairKey, Option<u32>)> = None;
    for m in maps {
        let Some(avail) = m.pool_len.checked_sub(m.offset.saturating_add(PAGE)) else {
            continue;
        };
        let from = m.at.next_multiple_of(PAGE);
        let limit_inc = m.at.saturating_add(avail);
        let max_end = (limit_inc & !(PAGE - 1)).saturating_add(PAGE);
        let end = ((m.at + m.len) & !(PAGE - 1)).min(max_end).min(LIMIT_40BIT);
        let mut page = from;
        while page < end {
            let pool_at = m.offset + (page - m.at);
            let chunk = pool_at / CHUNK;
            let key = PairKey {
                pool: m.pool,
                base: m.base,
                len: m.pool_len,
                chunk,
            };
            let pair = match last {
                Some((k, pair)) if k == key => pair,
                _ => {
                    let pair = pairs.pair(key);
                    last = Some((key, pair));
                    pair
                }
            };
            let next_chunk_pool = (chunk + 1).saturating_mul(CHUNK);
            let next_chunk_page = page.saturating_add(
                next_chunk_pool.saturating_sub(pool_at).next_multiple_of(PAGE),
            );
            let next_l1_page = ((page >> 28) + 1) * L1_SPAN;
            let span_end = end.min(next_chunk_page).min(next_l1_page);
            if let Some(pair) = pair {
                let l1 = (page >> 28) as usize;
                if words[l1] == 0 {
                    let off = words.len();
                    words[l1] = (off - LEVEL_1) as u32 / BLOCK as u32;
                    words.resize(off + BLOCK, 0);
                    splat_u64_pairs(&mut words[off..off + BLOCK], null_packed);
                }
                let in_view = pool_at - chunk * CHUNK;
                let start_word = (page as u32).wrapping_sub(in_view as u32);
                let packed = u64::from(pair_index(first, pair)) | (u64::from(start_word) << 32);
                let idx_start = (page >> 16) as usize & 0xFFF;
                let count = ((span_end - page) >> 16) as usize;
                let at = LEVEL_1 + words[l1] as usize * BLOCK + 2 * idx_start;
                splat_u64_pairs(&mut words[at..at + 2 * count], packed);
            }
            page = span_end;
        }
    }
}

/// Faster [`build`] that fills contiguous `(mapping, 2 GiB chunk, L1 block)` runs in a
/// single pre-reserved allocation without per-64-KiB-page hash-key setup or `PairKey` lookups.
pub fn build_fast(maps: &[Mapping], pairs: &mut Pairs, first: u32) -> Vec<u32> {
    let mut words = Vec::new();
    build_fast_into(maps, pairs, first, &mut words);
    words
}

/// [`build_fast`] writing into a caller-supplied scratch buffer so repeated rebuilds reuse
/// allocation capacity.
pub fn build_fast_into(maps: &[Mapping], pairs: &mut Pairs, first: u32, words: &mut Vec<u32>) {
    build_into(maps, pairs, first, words);
}

/// [`build_fast_into`] using `chunk_bytes`-sized chunks and skipping any `(pool, chunk)` not in
/// `touched` (leaving its pages null).
pub fn build_fast_chunked_into(
    maps: &[Mapping],
    pairs: &mut Pairs,
    first: u32,
    words: &mut Vec<u32>,
    chunk_bytes: u64,
    touched: &baremetal_core::fast_hash::HashSet<(usize, u64)>,
    touched_pools: &baremetal_core::fast_hash::HashSet<usize>,
) {
    let null = u64::from(pair_index(first, 0));
    let (is_pow2, shift) = (chunk_bytes.is_power_of_two(), chunk_bytes.trailing_zeros());
    words.clear();
    words.resize(LEVEL_1 + BLOCK, 0);
    if null != 0 { splat_u64_pairs(&mut words[LEVEL_1..], null); }
    let (mut last, mut last_touched): (Option<(PairKey, Option<u32>)>, Option<(usize, u64, bool)>) = (None, None);
    for m in maps {
        if !touched_pools.contains(&m.pool) { continue; }
        let (from, end) = (m.at.next_multiple_of(PAGE), (m.at + m.len) & !(PAGE - 1));
        let pool_avail = m.pool_len.saturating_sub(m.offset);
        if from >= end || (from >> 40) != 0 || pool_avail < PAGE { continue; }
        let max_pool_end = m.at.saturating_add(pool_avail - PAGE) & !(PAGE - 1);
        let run_end = end.min(1u64 << 40).min(max_pool_end.saturating_add(PAGE));
        let mut page = from;
        while page < run_end {
            let pool_at = m.offset + (page - m.at);
            let chunk = if is_pow2 { pool_at >> shift } else { pool_at / chunk_bytes };
            let next_pool_chunk = if is_pow2 { (chunk + 1) << shift } else { (chunk + 1) * chunk_bytes };
            let chunk_end = page.saturating_add((next_pool_chunk - pool_at).div_ceil(PAGE).saturating_mul(PAGE)).min(run_end);
            let include = match last_touched {
                Some((p, c, inc)) if p == m.pool && c == chunk => inc,
                _ => {
                    let inc = touched.contains(&(m.pool, chunk));
                    last_touched = Some((m.pool, chunk, inc));
                    inc
                }
            };
            if !include { page = chunk_end; continue; }
            let key = PairKey { pool: m.pool, base: m.base, len: m.pool_len, chunk };
            let pair = match last {
                Some((k, pair)) if k == key => pair,
                _ => { let pair = pairs.pair(key); last = Some((key, pair)); pair }
            };
            let Some(pair) = pair else { page = chunk_end; continue; };
            let pair_word = pair_index(first, pair);
            let chunk_off = if is_pow2 { chunk << shift } else { chunk * chunk_bytes };
            let base_word = (m.at as u32).wrapping_add(chunk_off as u32).wrapping_sub(m.offset as u32);
            while page < chunk_end {
                let l1 = (page >> 28) as usize;
                let off = if words[l1] == 0 {
                    let off = words.len();
                    words[l1] = ((off - LEVEL_1) / BLOCK) as u32;
                    words.resize(off + BLOCK, 0);
                    if null != 0 { splat_u64_pairs(&mut words[off..off + BLOCK], null); }
                    off
                } else {
                    LEVEL_1 + words[l1] as usize * BLOCK
                };
                let l1_end = ((l1 as u64 + 1) << 28).min(chunk_end);
                let (l2_lo, l2_hi) = (((page >> 16) & 0xfff) as usize, (((l1_end - PAGE) >> 16) & 0xfff) as usize);
                splat_u64_pairs(&mut words[off + l2_lo * 2..off + (l2_hi + 1) * 2], (u64::from(base_word) << 32) | u64::from(pair_word));
                page = l1_end;
            }
        }
    }
}

/// Dword ranges in [`PageTableCache::words`] modified by [`PageTableCache::patch_from`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirtyL2Runs {
    /// Pool-table generation this cache now reflects.
    pub generation: u64,
    /// True when the entire table was rebuilt (initial build, `first` / `pairs.epoch` change,
    /// or `PoolTable` change log wrapped past `since_gen`).
    pub full_rebuild: bool,
    /// True when at least one L1 directory entry (`0..LEVEL_1`) changed or a new L2 block was
    /// appended (`words.len()` grew).
    pub l1_dirty: bool,
    /// Sorted, disjoint, coalesced dword ranges (`start..end` in `u32` elements) modified in
    /// [`PageTableCache::words`].
    pub dword_runs: Vec<std::ops::Range<usize>>,
    /// Sorted L1 block indices (`0..4096`) whose 32 KiB L2 blocks were updated.
    pub dirty_l1_blocks: Vec<u16>,
}

impl DirtyL2Runs {
    pub fn is_empty(&self) -> bool {
        self.dword_runs.is_empty()
    }
}

/// Incremental 32 KiB L2 page-table cache (W1-05).
///
/// Exploits the 2-level directory (`LEVEL_1` + 32 KiB `BLOCK`s) to patch only the dirty 32 KiB
/// L2 blocks in place when pool mappings change, recycling freed L2 block slots when an L1
/// region becomes empty instead of rebuilding the entire multi-MB page table.
#[derive(Default, Debug)]
pub struct PageTableCache {
    words: Vec<u32>,
    free_blocks: Vec<u32>,
    first: u32,
    pairs_epoch: u64,
    last_gen: u64,
    initialized: bool,
}

impl PageTableCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn generation(&self) -> u64 {
        self.last_gen
    }

    /// Updates the cached page table from `memory` for changes after `since_gen`, patching only
    /// dirty 32 KiB L2 blocks in place whenever possible.
    pub fn patch_from(
        &mut self,
        memory: &super::memory::PoolTable,
        pairs: &mut Pairs,
        first: u32,
        since_gen: u64,
    ) -> DirtyL2Runs {
        if !self.initialized || self.first != first || self.pairs_epoch != pairs.epoch {
            return self.rebuild_full(memory, pairs, first);
        }
        let effective_since = since_gen.min(self.last_gen);
        let (generation, diff) = memory.l2_diff_since(effective_since);
        let Some(dirty_blocks) = diff else {
            return self.rebuild_full(memory, pairs, first);
        };
        if dirty_blocks.is_empty() {
            self.last_gen = generation;
            return DirtyL2Runs {
                generation,
                full_rebuild: false,
                l1_dirty: false,
                dword_runs: Vec::new(),
                dirty_l1_blocks: Vec::new(),
            };
        }

        let mut l1_dirty = false;
        let mut dword_runs: Vec<std::ops::Range<usize>> = Vec::with_capacity(dirty_blocks.len() * 2);
        let mut dirty_l1_blocks: Vec<u16> = Vec::with_capacity(dirty_blocks.len());
        let mut last_pair: Option<(PairKey, Option<u32>)> = None;

        for (l1, maps) in dirty_blocks {
            let (block_changed, l1_changed, block_run) =
                self.patch_l2_block(l1 as usize, &maps, pairs, first, &mut last_pair);
            if l1_changed {
                l1_dirty = true;
                dword_runs.push(l1 as usize..l1 as usize + 1);
            }
            if let Some(run) = block_run {
                dword_runs.push(run);
            }
            if block_changed || l1_changed {
                dirty_l1_blocks.push(l1);
            }
        }

        Self::coalesce_runs(&mut dword_runs);
        self.last_gen = generation;
        // Updating `pairs_epoch` here is sound: if a new mapping reused a previously-freed `None`
        // slot in `pairs.keys`, the old pool's release already bumped `pairs.epoch` before this
        // call (triggering `rebuild_full` above) and unmapped its pages.
        self.pairs_epoch = pairs.epoch;
        DirtyL2Runs {
            generation,
            full_rebuild: false,
            l1_dirty,
            dword_runs,
            dirty_l1_blocks,
        }
    }

    fn rebuild_full(
        &mut self,
        memory: &super::memory::PoolTable,
        pairs: &mut Pairs,
        first: u32,
    ) -> DirtyL2Runs {
        let (generation, maps) = memory.mappings_addr();
        build_into(&maps, pairs, first, &mut self.words);
        self.free_blocks.clear();
        self.first = first;
        self.pairs_epoch = pairs.epoch;
        self.last_gen = generation;
        self.initialized = true;
        let dirty_l1_blocks: Vec<u16> = self.words[..LEVEL_1]
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| (b != 0).then_some(i as u16))
            .collect();
        DirtyL2Runs {
            generation,
            full_rebuild: true,
            l1_dirty: true,
            dword_runs: std::iter::once(0..self.words.len()).collect(),
            dirty_l1_blocks,
        }
    }

    /// Patches a single 32 KiB L2 block (`l1` in `0..LEVEL_1`) in place from the mappings that
    /// overlap `[l1 << 28, (l1 + 1) << 28)`.
    /// Returns `(block_modified, l1_entry_modified, optional_block_dword_range)`.
    fn patch_l2_block(
        &mut self,
        l1: usize,
        maps: &[Mapping],
        pairs: &mut Pairs,
        first: u32,
        last_pair: &mut Option<(PairKey, Option<u32>)>,
    ) -> (bool, bool, Option<std::ops::Range<usize>>) {
        const LIMIT_40BIT: u64 = 1u64 << 40;
        const L1_SPAN: u64 = 1u64 << 28;
        let block_start = (l1 as u64) << 28;
        let block_end = (block_start + L1_SPAN).min(LIMIT_40BIT);
        let null = pair_index(first, 0);
        let null_packed = u64::from(null);

        let mut block_slot = self.words[l1];
        let mut l1_changed = false;
        let mut block_initialized = false;
        let mut wrote_any = false;

        if block_slot != 0 {
            let off = LEVEL_1 + block_slot as usize * BLOCK;
            splat_u64_pairs(&mut self.words[off..off + BLOCK], null_packed);
            block_initialized = true;
        }

        for m in maps {
            let Some(avail) = m.pool_len.checked_sub(m.offset.saturating_add(PAGE)) else {
                continue;
            };
            let from = m.at.next_multiple_of(PAGE).max(block_start);
            let limit_inc = m.at.saturating_add(avail);
            let max_end = (limit_inc & !(PAGE - 1)).saturating_add(PAGE);
            let end = ((m.at + m.len) & !(PAGE - 1))
                .min(max_end)
                .min(block_end);
            let mut page = from;
            while page < end {
                let pool_at = m.offset + (page - m.at);
                let chunk = pool_at / CHUNK;
                let key = PairKey {
                    pool: m.pool,
                    base: m.base,
                    len: m.pool_len,
                    chunk,
                };
                let pair = match *last_pair {
                    Some((k, pair)) if k == key => pair,
                    _ => {
                        let pair = pairs.pair(key);
                        *last_pair = Some((key, pair));
                        pair
                    }
                };
                let next_chunk_pool = (chunk + 1).saturating_mul(CHUNK);
                let next_chunk_page = page.saturating_add(
                    next_chunk_pool
                        .saturating_sub(pool_at)
                        .next_multiple_of(PAGE),
                );
                let span_end = end.min(next_chunk_page);
                if let Some(pair) = pair {
                    if block_slot == 0 {
                        block_slot = match self.free_blocks.pop() {
                            Some(slot) => slot,
                            None => {
                                let off = self.words.len();
                                let slot = (off - LEVEL_1) as u32 / BLOCK as u32;
                                self.words.resize(off + BLOCK, 0);
                                slot
                            }
                        };
                        self.words[l1] = block_slot;
                        l1_changed = true;
                    }
                    let off = LEVEL_1 + block_slot as usize * BLOCK;
                    if !block_initialized {
                        splat_u64_pairs(&mut self.words[off..off + BLOCK], null_packed);
                        block_initialized = true;
                    }
                    let in_view = pool_at - chunk * CHUNK;
                    let start_word = (page as u32).wrapping_sub(in_view as u32);
                    let packed =
                        u64::from(pair_index(first, pair)) | (u64::from(start_word) << 32);
                    let idx_start = (page >> 16) as usize & 0xFFF;
                    let count = ((span_end - page) >> 16) as usize;
                    let at = off + 2 * idx_start;
                    splat_u64_pairs(&mut self.words[at..at + 2 * count], packed);
                    wrote_any = true;
                }
                page = span_end;
            }
        }

        if !wrote_any {
            if block_slot != 0 {
                // Recycle the now-empty L2 block slot and point L1 back to null block 0.
                self.words[l1] = 0;
                self.free_blocks.push(block_slot);
                return (false, true, None);
            }
            return (false, false, None);
        }

        let off = LEVEL_1 + block_slot as usize * BLOCK;
        (true, l1_changed, Some(off..off + BLOCK))
    }

    fn coalesce_runs(runs: &mut Vec<std::ops::Range<usize>>) {
        if runs.len() <= 1 {
            return;
        }
        runs.sort_unstable_by_key(|r| (r.start, r.end));
        let mut write = 0usize;
        for read in 0..runs.len() {
            let r = runs[read].clone();
            if write > 0 && r.start <= runs[write - 1].end {
                runs[write - 1].end = runs[write - 1].end.max(r.end);
            } else {
                runs[write] = r;
                write += 1;
            }
        }
        runs.truncate(write);
    }
}

/// A root SRV or UAV address as the translator's root views want it (`emit`, "Root SRVs and root
/// UAVs"): the heap index of the view pair's SRV (the UAV is the next entry) and the byte offset of
/// the address in the view. The first containing mapping wins. An unmapped address gets the null
/// view at offset 0.
pub fn root_view(maps: &[Mapping], pairs: &mut Pairs, first: u32, address: u64) -> (u32, u32) {
    let mapping = maps.iter().find(|m| address >= m.at && address - m.at < m.len);
    mapped_root_view(mapping, pairs, first, address)
}

/// Root view in a pool-table snapshot: starts are strictly increasing and no range extends
/// past the next start, so only the last mapping starting at or before the address can contain it.
#[cfg(test)]
fn sorted_root_view(maps: &[Mapping], pairs: &mut Pairs, first: u32, address: u64) -> (u32, u32) {
    let end = maps.partition_point(|m| m.at <= address);
    let mapping = maps[..end].last().filter(|m| address - m.at < m.len);
    mapped_root_view(mapping, pairs, first, address)
}

pub(super) fn mapped_root_view(mapping: Option<&Mapping>, pairs: &mut Pairs, first: u32, address: u64) -> (u32, u32) {
    mapped_root_view_chunked(mapping, pairs, first, address, CHUNK)
}

pub(super) fn mapped_root_view_chunked(
    mapping: Option<&Mapping>,
    pairs: &mut Pairs,
    first: u32,
    address: u64,
    chunk_bytes: u64,
) -> (u32, u32) {
    let null = (pair_index(first, 0), 0);
    let Some(m) = mapping else { return null };
    let pool_at = m.offset + (address - m.at);
    let key = PairKey { pool: m.pool, base: m.base, len: m.pool_len, chunk: pool_at / chunk_bytes };
    match pairs.pair(key) {
        Some(pair) => (pair_index(first, pair), (pool_at - key.chunk * chunk_bytes) as u32),
        None => null,
    }
}

/// `BAREMETAL_TRACE_ROOT_SPAN`: how far from `address` the title's range stays linear in the pool the
/// mapping holding it shows (the next mappings start where the last ended, in the same pool, at the
/// pool offset that follows), up to `limit` bytes; the mapping holding `address`, and the one the
/// title has at the end of the run (`None`: nothing mapped there). `None` if nothing holds `address`.
/// `sorted`: indices of `maps` by address.
pub fn linear_run(
    maps: &[Mapping],
    sorted: &[usize],
    address: u64,
    limit: u64,
) -> Option<(u64, Mapping, Option<Mapping>)> {
    let m = *maps.iter().find(|m| address >= m.at && address - m.at < m.len)?;
    let (mut end, mut pool_end) = (m.at + m.len, m.offset + m.len);
    loop {
        let from = sorted.partition_point(|&i| maps[i].at < end);
        let mut at_end = sorted[from..].iter().map(|&i| maps[i]).take_while(|n| n.at == end);
        let first = at_end.clone().next();
        match at_end.find(|n| n.pool == m.pool && n.offset == pool_end) {
            Some(n) if end - address < limit => (end, pool_end) = (end + n.len, pool_end + n.len),
            _ => return Some((end - address, m, first)),
        }
    }
}

/// What the translated shader does with `words` for the address `va` (the lookup of
/// `emit::lower::memory_entry`): the heap index of the view and the offset in it, or `None` for the
/// null view.
pub fn lookup(words: &[u32], va: u64) -> Option<(u32, u32)> {
    let block = if va >> 40 == 0 {
        words[(va >> 28) as usize] as usize
    } else {
        0
    };
    let at = LEVEL_1 + block * BLOCK + 2 * ((va >> 16) as usize & 0xFFF);
    let (view, start) = (words[at], words[at + 1]);
    (view != words[LEVEL_1]).then(|| (view, (va as u32).wrapping_sub(start)))
}

/// A zeroed GPU buffer of the host's own: the table, the null view. The backend owns its memory,
/// so work submitted with it keeps it after the host replaced it (a table is replaced whenever a
/// mapping changed, and the GPU may run work submitted with the old one much later: a queue held
/// behind a wait).
pub struct Pages<B: ComputeBackend> {
    pub buf: Rc<B::Buffer>,
    ptr: *mut u8,
    len: usize,
}

impl<B: ComputeBackend> Pages<B> {
    pub fn new(backend: &B, bytes: usize) -> Result<Pages<B>, String> {
        let len = bytes.max(1).next_multiple_of(1 << 14);
        let (buf, ptr) = backend.host_buffer(len)?;
        Ok(Pages {
            buf: Rc::new(buf),
            ptr,
            len,
        })
    }

    pub fn ptr(&self) -> *mut u8 { self.ptr }

    pub fn byte_len(&self) -> usize { self.len }

    /// Whether the table starts with exactly `words` (a rebuild that would write them again).
    pub fn holds(&self, words: &[u32]) -> bool {
        if words.len() * 4 > self.len {
            return false;
        }
        // SAFETY: inside the buffer `buf` keeps, which is dword aligned; only the host writes it.
        let current = unsafe { std::slice::from_raw_parts(self.ptr.cast::<u32>(), words.len()) };
        current == words
    }

    /// Writes `words` from dword `at` on. The GPU may be reading the buffer: a reader sees each
    /// dword old or new (one aligned store a dword, coalesced into aligned 64/128-bit stores on
    /// little-endian targets), not the words all old or all new.
    #[inline]
    pub fn write_at(&self, at: usize, words: &[u32]) {
        assert!((at + words.len()) * 4 <= self.len);
        // SAFETY: `(at + words.len()) * 4 <= self.len` inside the dword-aligned buffer `self.buf`.
        unsafe { write_words_volatile(self.ptr.cast::<u32>().add(at), words) };
    }

    /// Writes `words` from the start.
    pub fn write(&self, words: &[u32]) {
        assert!(words.len() * 4 <= self.len);
        // SAFETY: inside the buffer `buf` keeps; the GPU does not read a table before it is bound.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), self.ptr.cast(), words.len()) };
    }

    /// Writes `words` at dword offset `at` into an idle/staged buffer (non-volatile memcpy).
    pub fn write_slice_at(&self, at: usize, words: &[u32]) {
        assert!((at + words.len()) * 4 <= self.len);
        // SAFETY: `at..at + words.len()` is in bounds of `self.buf` and dword-aligned.
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), self.ptr.cast::<u32>().add(at), words.len());
        }
    }
}

/// Coalesced volatile dword writes into coherent shared GPU buffers.
///
/// # Safety
/// `dst..dst.add(words.len())` must be live, writable, and 4-byte aligned.
#[inline]
unsafe fn write_words_volatile(dst: *mut u32, words: &[u32]) {
    #[cfg(target_endian = "little")]
    {
        let align = dst as usize;
        if words.len() == 8 && align & 15 == 0 {
            let mut lanes = [0u128; 2];
            for (k, slot) in lanes.iter_mut().enumerate() {
                let b = k * 4;
                *slot = u128::from(words[b])
                    | (u128::from(words[b + 1]) << 32)
                    | (u128::from(words[b + 2]) << 64)
                    | (u128::from(words[b + 3]) << 96);
            }
            let p = dst.cast::<u128>();
            // SAFETY: `dst` is 16-byte aligned and covers 32 bytes (`8 * 4`).
            unsafe {
                p.write_volatile(lanes[0]);
                p.add(1).write_volatile(lanes[1]);
            }
            return;
        }
        if words.len() == 8 && align & 7 == 0 {
            let p = dst.cast::<u64>();
            for k in 0..4 {
                let q = u64::from(words[k * 2]) | (u64::from(words[k * 2 + 1]) << 32);
                // SAFETY: `dst` is 8-byte aligned and covers 32 bytes.
                unsafe { p.add(k).write_volatile(q) };
            }
            return;
        }
        if words.len() == 2 && align & 7 == 0 {
            let q = u64::from(words[0]) | (u64::from(words[1]) << 32);
            // SAFETY: `dst` is 8-byte aligned and covers 8 bytes.
            unsafe { dst.cast::<u64>().write_volatile(q) };
            return;
        }
    }
    for (i, &w) in words.iter().enumerate() {
        // SAFETY: caller guarantees `dst..dst.add(words.len())` is live and 4-byte aligned.
        unsafe { dst.add(i).write_volatile(w) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_root_view_is_a_pair_and_an_offset_in_it() {
        let maps = [
            map(0x10_0000_0000, 3 * CHUNK, 7, 3 * CHUNK, 0),
            map(0x20_0000_0000, PAGE, 8, PAGE, 0),
        ];
        let mut pairs = Pairs::default();
        let first = 1000;
        // The second chunk of pool 7, 0x123 bytes in.
        let a = 0x10_0000_0000 + CHUNK + 0x123;
        assert_eq!(root_view(&maps, &mut pairs, first, a), (pair_index(first, 1), 0x123));
        // The same pool and chunk is the same pair; another pool is the next.
        assert_eq!(root_view(&maps, &mut pairs, first, a + 8), (pair_index(first, 1), 0x12b));
        assert_eq!(root_view(&maps, &mut pairs, first, 0x20_0000_0010).0, pair_index(first, 2));
        // Nothing mapped: the null view.
        assert_eq!(root_view(&maps, &mut pairs, first, 0x30_0000_0000), (pair_index(first, 0), 0));
    }

    #[test]
    fn sorted_root_views_match_linear_lookup_at_mapping_and_chunk_boundaries() {
        let start = (1 << 32) + 100;
        let maps = [
            map(start, 0, 1, 16, 0),
            map(start + 2, 8, 2, CHUNK + 4, CHUNK - 4),
            map(start + 10, 3, 3, 32, 17),
            map(start + 14, 0, 4, 16, 0),
            map(start + 17, 2, 2, CHUNK + 4, 1),
        ];
        // Try every prefix so each mapping is also tested as the final entry, and the table can be empty.
        for len in 0..=maps.len() {
            let maps = &maps[..len];
            let (mut sorted, mut linear) = (Pairs::default(), Pairs::default());
            for address in (start - 1..=start + 20).chain([0, u64::MAX]) {
                assert_eq!(
                    sorted_root_view(maps, &mut sorted, FIRST, address),
                    root_view(maps, &mut linear, FIRST, address),
                    "len {len}, address {address:#x}"
                );
                assert_eq!(sorted.keys, linear.keys);
            }
        }
    }

    #[test]
    fn root_view_uses_the_first_match_in_an_unsorted_slice() {
        let maps = [map(12, 4, 1, 32, 23), map(10, 10, 2, 16, 0)];
        let mut pairs = Pairs::default();
        assert_eq!(root_view(&maps, &mut pairs, FIRST, 13), (pair_index(FIRST, 1), 24));
        assert_eq!(pairs.keys[0].unwrap().pool, 1);
    }

    #[test]
    fn a_linear_run_follows_mappings_that_continue_the_pool() {
        // 64 KiB of pool 10 at its offset 0x10000, the next 64 KiB continuing it, then a 64 KiB
        // that is pool 10 elsewhere (an alias), then pool 11.
        let maps = [
            map(0x8_0000_0000, PAGE, 10, 1 << 30, 0x1_0000),
            map(0x8_0002_0000, PAGE, 10, 1 << 30, 0x9_0000),
            map(0x8_0001_0000, PAGE, 10, 1 << 30, 0x2_0000),
            map(0x8_0003_0000, PAGE, 11, PAGE, 0),
        ];
        let mut sorted: Vec<usize> = (0..maps.len()).collect();
        sorted.sort_by_key(|&i| maps[i].at);
        let (run, m, next) = linear_run(&maps, &sorted, 0x8_0000_0100, 1 << 20).unwrap();
        assert_eq!((run, m.offset), (2 * PAGE - 0x100, 0x1_0000));
        assert_eq!(next.map(|n| n.offset), Some(0x9_0000));
        // Stops once the limit is reached; nothing mapped is None.
        assert_eq!(linear_run(&maps, &sorted, 0x8_0000_0100, 0x100).unwrap().0, PAGE - 0x100);
        let (run, _, next) = linear_run(&maps, &sorted, 0x8_0003_0000, 1 << 20).unwrap();
        assert_eq!((run, next.is_none()), (PAGE, true));
        assert!(linear_run(&maps, &sorted, 0x9_0000_0000, 1 << 20).is_none());
    }

    /// Where a heap of a thousand title entries has its pairs.
    const FIRST: u32 = 1000;

    fn map(at: u64, len: u64, pool: usize, pool_len: u64, offset: u64) -> Mapping {
        Mapping {
            at,
            len,
            pool,
            base: 0x1_0000_0000 * pool,
            pool_len,
            offset,
        }
    }

    /// What the lookup says an address of the title is: the pair's view and where in the pool.
    fn resolve(words: &[u32], pairs: &Pairs, va: u64) -> Option<(usize, u64)> {
        let (view, offset) = lookup(words, va)?;
        let key = pairs.keys[((view - FIRST) / 2 - 1) as usize].unwrap();
        Some((key.pool, key.chunk * CHUNK + u64::from(offset)))
    }

    /// A rebuild searches the pair list once a run of pages sharing a pair, not once a page, and
    /// resolves the same: across a chunk boundary, and back to an earlier chunk.
    #[test]
    fn the_table_searches_the_pairs_once_a_chunk_run() {
        let mut pairs = Pairs::default();
        let maps = [
            // 64 pages of chunk 0, then 2 pages either side of the 2 GiB boundary, then chunk 0 again.
            map(0x10_0000_0000, 64 * PAGE, 1, 0x1_0000_0000, 0),
            map(0x20_0000_0000, 2 * PAGE, 1, 0x1_0000_0000, CHUNK - PAGE),
            map(0x30_0000_0000, PAGE, 1, 0x1_0000_0000, 0x10_0000),
        ];
        let before = SEARCHES.with(|n| n.get());
        let words = build(&maps, &mut pairs, FIRST);
        assert_eq!(SEARCHES.with(|n| n.get()) - before, 3, "a search a run of one pair (67 pages)");
        assert_eq!(resolve(&words, &pairs, 0x10_0000_0000 + 63 * PAGE + 8), Some((1, 63 * PAGE + 8)));
        assert_eq!(resolve(&words, &pairs, 0x20_0000_0000 + 4), Some((1, CHUNK - PAGE + 4)));
        assert_eq!(resolve(&words, &pairs, 0x20_0000_0000 + PAGE + 4), Some((1, CHUNK + 4)));
        assert_eq!(resolve(&words, &pairs, 0x30_0000_0000), Some((1, 0x10_0000)));
    }

    #[test]
    fn a_page_resolves_to_its_pool_offset() {
        let mut pairs = Pairs::default();
        // A pool of 4 MiB shown at two addresses: one above 4 GiB, one below, at an offset.
        let maps = [
            map(0x12_3450_0000, 0x40_0000, 1, 0x40_0000, 0),
            map(0x7000_0000, 0x10_0000, 1, 0x40_0000, 0x2_0000),
            map(0x20_0000_0000, 0x2_0000, 2, 0x2_0000, 0),
        ];
        let words = build(&maps, &mut pairs, FIRST);
        assert_eq!(resolve(&words, &pairs, 0x12_3450_0000), Some((1, 0)));
        assert_eq!(resolve(&words, &pairs, 0x12_3450_1234), Some((1, 0x1234)));
        assert_eq!(resolve(&words, &pairs, 0x12_347F_FFFC), Some((1, 0x2F_FFFC)));
        assert_eq!(resolve(&words, &pairs, 0x7000_0010), Some((1, 0x2_0010)));
        assert_eq!(resolve(&words, &pairs, 0x7000_0000 + 0xF_FFFC), Some((1, 0x2_0000 + 0xF_FFFC)));
        assert_eq!(resolve(&words, &pairs, 0x20_0001_0000), Some((2, 0x1_0000)));
        // Nothing past the mappings, nor in another 256 MiB region, nor above 40 bits.
        for va in [0x12_3490_0000, 0x7010_0000, 0x6FFF_0000, 0x55_0000_0040, 1 << 41, 0] {
            assert_eq!(resolve(&words, &pairs, va), None, "{va:#x}");
        }
        // Two views of the pool: one pair.
        assert_eq!(pairs.keys.len(), 2);
    }

    #[test]
    fn a_pool_bigger_than_a_chunk_has_a_pair_per_chunk_and_offsets_stay_in_the_view() {
        let mut pairs = Pairs::default();
        let len = 3 * CHUNK + 0x3_0000;
        let at = 0x40_0000_0000u64;
        let words = build(&[map(at, len, 5, len, 0)], &mut pairs, FIRST);
        for off in [0, CHUNK - 4, CHUNK, CHUNK + 4, 2 * CHUNK + 0x1234, 3 * CHUNK + 0x2_FFFC] {
            let r = resolve(&words, &pairs, at + off).unwrap();
            assert_eq!(r, (5, off), "{off:#x}");
            // The offset is inside the view of that pair (a chunk and a page long, to the pool's end).
            let (view, o) = lookup(&words, at + off).unwrap();
            let key = pairs.keys[((view - FIRST) / 2 - 1) as usize].unwrap();
            let (_, size) = Pairs::span(&key);
            assert!(u64::from(o) + 4 <= u64::from(size), "{off:#x}");
        }
        assert_eq!(pairs.keys.len(), 4);
    }

    #[test]
    fn mappings_off_the_64k_grid_leave_null_pages() {
        let mut pairs = Pairs::default();
        // From 16 KiB past a 64 KiB boundary, to a 16 KiB-aligned pool offset: the first partial
        // page is null, the four whole ones after it are not, and the last partial one is null.
        let words = build(&[map(0x1000_4000, 0x4_C000, 1, 0x10_0000, 0x4000)], &mut pairs, FIRST);
        assert_eq!(resolve(&words, &pairs, 0x1000_4000), None);
        for va in [0x1001_0000u64, 0x1004_FFFC] {
            assert_eq!(resolve(&words, &pairs, va), Some((1, 0x4000 + va - 0x1000_4000)));
        }
        assert_eq!(resolve(&words, &pairs, 0x1005_0000), None);
        assert_eq!(resolve(&words, &pairs, 0x1010_0000), None);
        // A mapping whose last page runs past the pool is null there.
        let mut pairs = Pairs::default();
        let words = build(&[map(0x2000_0000, 0x2_0000, 1, 0x1_8000, 0)], &mut pairs, FIRST);
        assert_eq!(resolve(&words, &pairs, 0x2000_0000), Some((1, 0)));
        assert_eq!(resolve(&words, &pairs, 0x2001_0000), None);
    }

    #[test]
    fn views_are_stable_and_bounded() {
        let mut pairs = Pairs::default();
        let a = map(0x1000_0000, 0x1_0000, 1, 0x1_0000, 0);
        build(&[a], &mut pairs, FIRST);
        let first = pairs.keys.clone();
        // The same pool at another address, and one more pool: earlier pairs keep their numbers.
        build(&[a, map(0x2000_0000, 0x1_0000, 2, 0x1_0000, 0)], &mut pairs, FIRST);
        assert_eq!(pairs.keys[..1], first[..]);
        assert_eq!(pairs.keys.len(), 2);
        // Past the heap's reserved entries pages are null, not another pair's.
        let many: Vec<Mapping> = (0..PAIRS as u64 * 2)
            .map(|i| map(0x10_0000_0000 + i * PAGE, PAGE, 100 + i as usize, PAGE, 0))
            .collect();
        let words = build(&many, &mut pairs, FIRST);
        assert_eq!(pairs.keys.len(), PAIRS - 1);
        assert_eq!(resolve(&words, &pairs, 0x10_0000_0000 + 2 * PAGE).unwrap().0, 102);
        assert_eq!(resolve(&words, &pairs, 0x10_0000_0000 + (PAIRS as u64 * 2 - 1) * PAGE), None);
        // The pairs and the translator's own null views fit below the clamp.
        assert!(fits(1_000_000) && !fits(baremetal_shader::emit::NULL_BUFFER_VIEW as usize));
    }

    #[test]
    fn a_released_pools_pairs_go_to_the_next_pools() {
        let mut pairs = Pairs::default();
        // Every pair taken.
        let many: Vec<Mapping> = (0..PAIRS as u64)
            .map(|i| map(0x10_0000_0000 + i * PAGE, PAGE, 100 + i as usize, PAGE, 0))
            .collect();
        build(&many, &mut pairs, FIRST);
        assert_eq!(pairs.keys.len(), PAIRS - 1);
        let fresh = map(0x20_0000_0000, PAGE, 999, PAGE, 0);
        assert_eq!(resolve(&build(&[fresh], &mut pairs, FIRST), &pairs, 0x20_0000_0000), None);
        // Pool 105 goes: its pair (6) is the new pool's, and heaps must write their pairs again.
        let epoch = pairs.epoch;
        pairs.release(105);
        assert_ne!(pairs.epoch, epoch);
        let words = build(&[fresh], &mut pairs, FIRST);
        assert_eq!(resolve(&words, &pairs, 0x20_0000_0010), Some((999, 0x10)));
        assert_eq!(lookup(&words, 0x20_0000_0000).unwrap().0, pair_index(FIRST, 6));
        assert_eq!(pairs.keys.len(), PAIRS - 1);
    }

    #[test]
    fn build_fast_matches_legacy_across_chunks_and_edges() {
        let maps = vec![
            // Unaligned start/end + truncated by pool_len
            map(0x1000_4000, 0x4_C000, 1, 0x3_0000, 0x4000),
            // Crossing a 2 GiB chunk boundary and an L1 boundary (256 MiB)
            map(0x2000_0000, 0x1800_0000, 2, 0x1_0000_0000, 0x7F00_0000),
            // Crossing 40-bit limit
            map(0xFF_F000_0000, 0x2000_0000, 3, 0x4000_0000, 0),
        ];
        let mut p_legacy = Pairs::default();
        let mut p_fast = Pairs::default();
        let legacy = build(&maps, &mut p_legacy, FIRST);
        let fast = build_fast(&maps, &mut p_fast, FIRST);
        assert_eq!(fast, legacy);
        assert_eq!(p_fast.keys, p_legacy.keys);
    }

    #[test]
    fn build_into_matches_scalar_reference_across_edges() {
        fn build_scalar(maps: &[Mapping], pairs: &mut Pairs, first: u32) -> Vec<u32> {
            let null = pair_index(first, 0);
            let mut words = vec![0u32; LEVEL_1];
            for _ in 0..BLOCK / 2 {
                words.extend([null, 0]);
            }
            for m in maps {
                let from = m.at.next_multiple_of(PAGE);
                let end = (m.at + m.len) & !(PAGE - 1);
                for page in (from..end).step_by(PAGE as usize) {
                    if page >> 40 != 0 {
                        break;
                    }
                    let pool_at = m.offset + (page - m.at);
                    if pool_at + PAGE > m.pool_len {
                        continue;
                    }
                    let key = PairKey {
                        pool: m.pool,
                        base: m.base,
                        len: m.pool_len,
                        chunk: pool_at / CHUNK,
                    };
                    let Some(pair) = pairs.pair(key) else { continue };
                    let l1 = (page >> 28) as usize;
                    if words[l1] == 0 {
                        words[l1] = (words.len() - LEVEL_1) as u32 / BLOCK as u32;
                        words.extend((0..BLOCK / 2).flat_map(|_| [null, 0]));
                    }
                    let at = LEVEL_1 + words[l1] as usize * BLOCK + 2 * ((page >> 16) as usize & 0xFFF);
                    let in_view = pool_at - key.chunk * CHUNK;
                    words[at] = pair_index(first, pair);
                    words[at + 1] = (page as u32).wrapping_sub(in_view as u32);
                }
            }
            words
        }

        let maps = vec![
            map(0x0FFE_4000, 0x0040_8000, 1, 0x100_0000, 0x4000),
            map(0x4000_0000, CHUNK + 0x200_0000, 2, 3 * CHUNK, CHUNK - 0x40_0000),
            map(0x2_0000_0000, 0x8_0000, 3, 0x4_8000, 0x1_0000),
            map(0x2_0002_0000, 0x3_0000, 4, 0x20_0000, 0x1_0000),
            map((1u64 << 40) - 0x4_0000, 0x10_0000, 5, 0x100_0000, 0),
        ];
        let mut p_fast = Pairs::default();
        let mut p_ref = Pairs::default();
        let mut fast = vec![0xDEAD_BEEF; 16];
        build_into(&maps, &mut p_fast, FIRST, &mut fast);
        let expected = build_scalar(&maps, &mut p_ref, FIRST);
        assert_eq!(p_fast.keys, p_ref.keys);
        assert_eq!(fast, expected);
    }

    #[test]
    fn incremental_patch_from_matches_full_build_over_1000_random_mutations() {
        use super::super::memory::{PoolInfo, PoolObserver, PoolTable};

        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn usize(&mut self, bound: usize) -> usize {
                (self.next() as usize) % bound
            }
        }

        let mut rng = Rng(0x5EED_C0DE_1234_5678);
        let memory = PoolTable::default();
        let make_pool = |id: usize| PoolInfo {
            id,
            base: 0x1000_0000 * id,
            // Pool 3 crosses a 2 GiB chunk boundary to exercise multi-chunk pair keys.
            len: if id == 3 { (CHUNK + 0x200_0000) as usize } else { 0x400_0000 },
            memory_entry: None,
        };
        let mut pools: Vec<PoolInfo> = (1..=4).map(make_pool).collect();
        for p in &pools {
            memory.pool_created(p);
        }

        // Candidate L1 windows (0..8) with 16 KiB granularity inside each window (plus boundary
        // pages right around 256 MiB L1 edges).
        const KIB16: usize = 0x4000;
        let mut cache = PageTableCache::new();
        let mut pairs = Pairs::default();
        let mut touched_pages: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();

        // Prime initial cache.
        let init = cache.patch_from(&memory, &mut pairs, FIRST, 0);
        assert!(init.full_rebuild);
        let mut gpu_shadow = cache.words().to_vec();
        let mut prev_gen = init.generation;

        // Helper: brute-force check whether any two live mappings overlap in physical pool bytes.
        let oracle_has_aliases = |maps: &[(usize, usize, PoolInfo, usize)]| -> bool {
            let mut by_pool: std::collections::HashMap<usize, Vec<(usize, usize)>> =
                std::collections::HashMap::new();
            for &(_, len, ref p, off) in maps {
                if len > 0 {
                    by_pool.entry(p.id).or_default().push((off, off + len));
                }
            }
            for intervals in by_pool.values_mut() {
                intervals.sort_unstable();
                for w in intervals.windows(2) {
                    if w[1].0 < w[0].1 {
                        return true;
                    }
                }
            }
            false
        };

        let mut incremental_patches = 0usize;
        let mut alias_steps = 0usize;

        for step in 0..1000usize {
            let op = rng.usize(100);
            if op < 55 {
                // Map a 16 KiB-aligned or 64 KiB-aligned span, occasionally crossing an L1 edge.
                let l1 = rng.usize(8);
                let align_64k = rng.usize(4) != 0;
                let page_slot = if rng.usize(6) == 0 {
                    // Near the end of the 256 MiB L1 block so multi-page maps cross into l1 + 1.
                    4093 + rng.usize(3)
                } else {
                    rng.usize(32)
                };
                let sub = if align_64k { 0 } else { rng.usize(4) * KIB16 };
                let at = (l1 << 28) + page_slot * (PAGE as usize) + sub;
                let len = if align_64k {
                    (1 + rng.usize(8)) * (PAGE as usize)
                } else {
                    (1 + rng.usize(12)) * KIB16
                };
                let p = &pools[rng.usize(pools.len())];
                let max_off = p.len.saturating_sub(len + KIB16);
                let off = if p.id == 3 && rng.usize(2) == 0 {
                    // Exercise chunk-boundary offsets in the >2 GiB pool.
                    (CHUNK as usize).saturating_sub(2 * PAGE as usize) + rng.usize(8) * (PAGE as usize)
                } else {
                    (rng.usize((max_off / KIB16).max(1))) * KIB16
                };
                memory.mapped(at, len, p, off);
                let p0 = (at as u64) & !(PAGE - 1);
                let p1 = ((at + len).saturating_sub(1) as u64) & !(PAGE - 1);
                for pg in (p0..=p1).step_by(PAGE as usize) {
                    touched_pages.insert(pg);
                }
            } else if op < 75 {
                // Explicit VA alias: map two distinct L1 blocks to the same physical slice.
                let l1_a = rng.usize(4);
                let l1_b = 4 + rng.usize(4);
                let slot_a = rng.usize(16);
                let slot_b = rng.usize(16);
                let len = (1 + rng.usize(4)) * (PAGE as usize);
                let p = &pools[rng.usize(2)];
                let off = rng.usize(16) * (PAGE as usize);
                let at_a = (l1_a << 28) + slot_a * (PAGE as usize);
                let at_b = (l1_b << 28) + slot_b * (PAGE as usize);
                memory.mapped(at_a, len, p, off);
                memory.mapped(at_b, len, p, off);
                for base in [at_a, at_b] {
                    for pg in (base as u64..(base + len) as u64).step_by(PAGE as usize) {
                        touched_pages.insert(pg);
                    }
                }
            } else if op < 97 {
                // Unmap a random slice (sometimes wiping an entire touched L1 region to test block reuse).
                let l1 = rng.usize(8);
                let (at, len) = if rng.usize(8) == 0 {
                    (l1 << 28, 1usize << 28)
                } else {
                    let sub = rng.usize(4) * KIB16;
                    let slot = if rng.usize(5) == 0 { 4093 + rng.usize(3) } else { rng.usize(32) };
                    ((l1 << 28) + slot * (PAGE as usize) + sub, (1 + rng.usize(8)) * KIB16)
                };
                memory.unmapped(at, len);
            } else {
                // Release a pool, release its pairs, and recreate a fresh pool ID.
                let idx = rng.usize(pools.len());
                let old = pools[idx].clone();
                memory.pool_released(&old);
                pairs.release(old.id);
                let next_id = 10 + step;
                let fresh = PoolInfo {
                    id: next_id,
                    base: 0x1000_0000 + next_id * 0x100_0000,
                    len: 0x400_0000,
                    memory_entry: None,
                };
                memory.pool_created(&fresh);
                pools[idx] = fresh;
            }

            let dirty = cache.patch_from(&memory, &mut pairs, FIRST, prev_gen);
            prev_gen = dirty.generation;

            // Assert dword_runs are strictly sorted and non-overlapping/coalesced.
            for w in dirty.dword_runs.windows(2) {
                assert!(w[0].start < w[0].end && w[0].end < w[1].start, "step {step}: bad runs {:?}", dirty.dword_runs);
            }

            // Apply ONLY dirty.dword_runs to gpu_shadow (proves no modified dword was missed).
            if dirty.full_rebuild {
                gpu_shadow = cache.words().to_vec();
            } else {
                incremental_patches += 1;
                if gpu_shadow.len() < cache.words().len() {
                    gpu_shadow.resize(cache.words().len(), 0);
                }
                for run in &dirty.dword_runs {
                    gpu_shadow[run.clone()].copy_from_slice(&cache.words()[run.clone()]);
                }
            }

            // Ground-truth full build using the exact same Pairs mapping.
            let (_, all_maps) = memory.mappings_addr();
            let mut ref_pairs = Pairs {
                keys: pairs.keys.clone(),
                epoch: pairs.epoch,
                held: pairs.held.clone(),
                limit: pairs.limit,
            };
            let full = build(&all_maps, &mut ref_pairs, FIRST);
            assert_eq!(ref_pairs.keys, pairs.keys, "step {step}: incremental patch must populate identical pairs");

            // Check every touched page, L1 boundary pages, and >40-bit addresses.
            for &pg in &touched_pages {
                let va = pg + 0x1234;
                let expected = lookup(&full, va);
                assert_eq!(lookup(cache.words(), va), expected, "step {step}: cache mismatch at {va:#x}");
                assert_eq!(lookup(&gpu_shadow, va), expected, "step {step}: gpu_shadow mismatch at {va:#x}");
            }
            for extra_va in [0u64, 0x0FFF_0000, 0x1000_0000, (1u64 << 40) + 0x1000] {
                let expected = lookup(&full, extra_va);
                assert_eq!(lookup(cache.words(), extra_va), expected, "step {step}: extra {extra_va:#x}");
                assert_eq!(lookup(&gpu_shadow, extra_va), expected, "step {step}: shadow extra {extra_va:#x}");
            }

            // Verify PoolTable::has_va_aliases() against brute-force oracle every step.
            let (_, raw_maps) = memory.mappings();
            let expected_alias = oracle_has_aliases(&raw_maps);
            if expected_alias {
                alias_steps += 1;
            }
            assert_eq!(
                memory.has_va_aliases(),
                expected_alias,
                "step {step}: has_va_aliases mismatch"
            );
        }

        assert!(incremental_patches > 900, "expected >900 incremental patches, got {incremental_patches}");
        assert!(alias_steps > 50, "expected >50 steps with active VA aliases, got {alias_steps}");
    }

    #[test]
    fn build_fast_chunked_skips_untouched_chunks_and_pools() {
        let cb = 4 << 20;
        let maps = vec![
            map(0x1000_0000, 2 * cb, 1, 2 * cb, 0),
            map(0x2000_0000, cb, 2, cb, 0),
        ];
        let mut pairs = Pairs::default();
        let mut words = Vec::new();
        let mut touched = baremetal_core::fast_hash::HashSet::default();
        let mut touched_pools = baremetal_core::fast_hash::HashSet::default();
        touched.insert((1, 1));
        touched_pools.insert(1);
        build_fast_chunked_into(&maps, &mut pairs, FIRST, &mut words, cb, &touched, &touched_pools);
        assert_eq!(pairs.keys.len(), 1);
        assert_eq!(lookup(&words, 0x1000_0000), None);
        assert_eq!(lookup(&words, 0x1000_0000 + cb + 0x20), Some((pair_index(FIRST, 1), 0x20)));
        assert_eq!(lookup(&words, 0x2000_0000), None);
    }

    #[test]
    fn mapped_root_view_chunked_uses_chunk_offset() {
        let cb = 4 << 20;
        let m = map(0x1000_0000, 2 * cb, 3, 2 * cb, 0);
        let mut pairs = Pairs::default();
        let (idx, off) = mapped_root_view_chunked(Some(&m), &mut pairs, FIRST, 0x1000_0000 + cb + 0x80, cb);
        assert_eq!(idx, pair_index(FIRST, 1));
        assert_eq!(off, 0x80);
    }

    #[test]
    fn pairs_limit_defaults_to_255_and_expands_for_chunking() {
        let mut def = Pairs::default();
        let mut chunked = Pairs::with_limit(CHUNKED_PAIRS);
        for i in 0..PAIRS {
            let key = PairKey { pool: i + 1, base: (i + 1) * 0x1000, len: PAGE, chunk: 0 };
            let d = def.pair(key);
            let c = chunked.pair(key);
            if i + 1 < PAIRS {
                assert!(d.is_some());
            } else {
                assert!(d.is_none());
            }
            assert!(c.is_some());
        }
        assert_eq!(def.keys.len(), PAIRS - 1);
        assert_eq!(chunked.keys.len(), PAIRS);
    }

    #[test]
    fn pages_holds_matching_prefix_and_rejects_mismatch_or_oversize() {
        let backend = crate::native::host::mirror_tests::Recording::default();
        let pages = Pages::new(&backend, 64).unwrap();
        let words = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
        pages.write(&words);
        assert!(pages.holds(&words));
        assert!(pages.holds(&words[..2]));
        assert!(!pages.holds(&[0x1111_1111, 0x2222_2222, 0x3333_3333, 0xDEAD_BEEF]));
        assert!(!pages.holds(&[0u32; 1 << 14]));
    }

    #[test]
    fn write_at_coalesced_matches_scalar_for_2_8_and_unaligned_words() {
        let mut backing = vec![0u128; 16]; // 256 bytes, 16-byte aligned
        let base = backing.as_mut_ptr().cast::<u32>();
        let w8 = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00, 1, 2, 3, 4];
        let w2 = [0xDEAD_BEEF, 0xCAFE_BABE];
        // SAFETY: `backing` is 64 live dwords (16-byte aligned).
        unsafe {
            // 16-byte aligned 8-dword write (at = 0)
            write_words_volatile(base, &w8);
            // 8-byte (not 16-byte) aligned 8-dword write (at = 10 -> byte 40)
            write_words_volatile(base.add(10), &w8);
            // 4-byte (not 8-byte) aligned 8-dword write (at = 21 -> byte 84)
            write_words_volatile(base.add(21), &w8);
            // 8-byte aligned 2-dword write (at = 32 -> byte 128)
            write_words_volatile(base.add(32), &w2);
            // 4-byte aligned 2-dword write (at = 35 -> byte 140)
            write_words_volatile(base.add(35), &w2);
        }
        // SAFETY: `backing` is 256 bytes = 64 dwords.
        let got = unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u32>(), 64) };
        assert_eq!(&got[0..8], &w8);
        assert_eq!(&got[10..18], &w8);
        assert_eq!(&got[21..29], &w8);
        assert_eq!(&got[32..34], &w2);
        assert_eq!(&got[35..37], &w2);
    }
}
