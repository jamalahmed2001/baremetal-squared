//! CPU image of the GPU page table, with copy-on-write blocks for changed pages.

use super::*;
use std::collections::BTreeMap;

/// `BAREMETAL_PAGE_MAP_INCREMENTAL=1` (default off; Track A6).
#[inline]
pub(in crate::native) fn page_map_incremental() -> bool {
    #[cfg(test)]
    {
        baremetal_core::switches::PAGE_MAP_INCREMENTAL.on()
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| baremetal_core::switches::PAGE_MAP_INCREMENTAL.on())
    }
}

const BLOCK_SHIFT: u32 = 28;
pub(in crate::native) const ADDRESS_LIMIT: u64 = 1 << 40;

/// One page-aligned dirty range and the current mappings that overlap it, in address order.
pub(in crate::native) struct PageChange {
    pub range: Range<u64>,
    pub mappings: Vec<Mapping>,
}

#[derive(Clone)]
struct Block {
    words: Vec<u32>,
    mapped: usize,
}

impl Block {
    fn new(null: u32) -> Self {
        Self {
            words: (0..BLOCK / 2).flat_map(|_| [null, 0]).collect(),
            mapped: 0,
        }
    }
}

#[derive(Clone, Default)]
pub(in crate::native) struct PageImage {
    blocks: BTreeMap<usize, Rc<Block>>,
    pub pair_epoch: u64,
}

impl PageImage {
    pub fn build(maps: &[Mapping], pairs: &mut Pairs, first: u32) -> Self {
        let mut image = Self::default();
        image.encode(0..ADDRESS_LIMIT, maps, pairs, first);
        image
    }

    pub fn update(&mut self, changes: &[PageChange], pairs: &mut Pairs, first: u32) {
        debug_assert_eq!(self.pair_epoch, pairs.epoch);
        let null = pair_index(first, 0);
        for change in changes {
            let Range { start, end } = change.range;
            if start >= end {
                continue;
            }
            let first_block = (start >> BLOCK_SHIFT) as usize;
            let last_block = ((end - 1) >> BLOCK_SHIFT) as usize;
            for (&index, block) in self.blocks.range_mut(first_block..=last_block) {
                let block = Rc::make_mut(block);
                let base = (index as u64) << BLOCK_SHIFT;
                let from = start.saturating_sub(base) / PAGE * 2;
                let to = ((end - base) / PAGE * 2).min(BLOCK as u64);
                for entry in block.words[from as usize..to as usize].chunks_exact_mut(2) {
                    block.mapped -= usize::from(entry[0] != null);
                    entry.copy_from_slice(&[null, 0]);
                }
            }
            self.encode(start..end, &change.mappings, pairs, first);
        }
        self.blocks.retain(|_, block| block.mapped != 0);
    }

    fn encode(&mut self, range: Range<u64>, maps: &[Mapping], pairs: &mut Pairs, first: u32) {
        let null = pair_index(first, 0);
        let mut last = None;
        for mapping in maps {
            encode_pages(mapping, range.clone(), pairs, first, &mut last, |page, entry| {
                let block = self
                    .blocks
                    .entry((page >> BLOCK_SHIFT) as usize)
                    .or_insert_with(|| Rc::new(Block::new(null)));
                let block = Rc::make_mut(block);
                let at = ((page >> 16) as usize & 0xFFF) * 2;
                debug_assert_eq!(block.words[at], null, "pool table mappings do not overlap");
                block.words[at..at + 2].copy_from_slice(&entry);
                block.mapped += 1;
            });
        }
        self.pair_epoch = pairs.epoch;
    }

    #[cfg(test)]
    pub fn shares_block_at(&self, previous: &Self, address: u64) -> bool {
        let index = (address >> BLOCK_SHIFT) as usize;
        self.blocks
            .get(&index)
            .zip(previous.blocks.get(&index))
            .is_some_and(|(current, old)| Rc::ptr_eq(current, old))
    }

    pub fn to_words(&self, first: u32) -> Vec<u32> {
        let null = pair_index(first, 0);
        let mut words = vec![0u32; LEVEL_1];
        words.extend((0..BLOCK / 2).flat_map(|_| [null, 0]));
        for (&level, block) in &self.blocks {
            let index = (words.len() - LEVEL_1) / BLOCK;
            words[level] = index as u32;
            words.extend_from_slice(&block.words);
        }
        words
    }

    pub fn upload<B: ComputeBackend>(&self, backend: &B, first: u32) -> Result<Pages<B>, String> {
        let pages = Pages::new(backend, (LEVEL_1 + (1 + self.blocks.len()) * BLOCK) * 4)?;
        let mut level_one = [0u32; LEVEL_1];
        for (n, (&level, block)) in self.blocks.iter().enumerate() {
            let index = n + 1;
            level_one[level] = index as u32;
            pages.write_unpublished(LEVEL_1 + index * BLOCK, &block.words);
        }
        pages.write(&level_one);
        pages.write_unpublished(LEVEL_1, &Block::new(pair_index(first, 0)).words);
        Ok(pages)
    }
}

pub(in crate::native) struct CachedPageTable<B: ComputeBackend> {
    pub generation: u64,
    pub pages: Rc<Pages<B>>,
    pub gpu: std::cell::Cell<Option<u64>>,
    pub image: Option<PageImage>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST: u32 = 1000;
    const REGION: u64 = 1 << 28;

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

    #[test]
    fn page_map_incremental_defaults_off() {
        assert!(!page_map_incremental());
    }

    fn resolve(words: &[u32], pairs: &Pairs, va: u64) -> Option<(usize, u64)> {
        let (view, offset) = lookup(words, va)?;
        let key = pairs.keys[((view - FIRST) / 2 - 1) as usize].unwrap();
        Some((key.pool, key.chunk * CHUNK + u64::from(offset)))
    }

    #[test]
    fn page_image_matches_full_addr_build() {
        // Address-ordered like PoolTable snapshots so L1 block numbers match `build`.
        let maps = [
            map(REGION, PAGE, 3, PAGE, 0),
            map(REGION * 4, 4 * PAGE, 1, CHUNK + 4 * PAGE, CHUNK - PAGE),
            map(REGION * 8, PAGE, 1, CHUNK + 4 * PAGE, 0),
        ];
        let mut legacy = Pairs::default();
        let mut image_pairs = Pairs::default();
        let legacy_words = build(&maps, &mut legacy, FIRST);
        let image = PageImage::build(&maps, &mut image_pairs, FIRST);
        let image_words = image.to_words(FIRST);
        assert_eq!(image_words, legacy_words);
        assert_eq!(image_pairs.keys, legacy.keys);
        assert_eq!(image_pairs.epoch, legacy.epoch);
        for va in [REGION, REGION * 4 + PAGE, REGION * 8] {
            assert_eq!(
                resolve(&image_words, &image_pairs, va),
                resolve(&legacy_words, &legacy, va),
                "{va:#x}"
            );
        }
    }

    #[test]
    fn incremental_page_map_update_matches_full_rebuild() {
        let a = map(REGION * 4, 4 * PAGE, 1, CHUNK + 4 * PAGE, CHUNK - PAGE);
        let later = map(REGION * 8, PAGE, 1, CHUNK + 4 * PAGE, 0);
        let b = map(REGION * 4 + PAGE / 4, PAGE, 2, PAGE, 0);
        let c = map(REGION, PAGE, 3, PAGE, 0);
        let mut pairs = Pairs::default();
        let mut image = PageImage::build(&[a, later], &mut pairs, FIRST);
        let previous = image.clone();
        image.update(
            &[PageChange {
                range: (REGION * 4) & !(PAGE - 1)..(REGION * 4 + PAGE).next_multiple_of(PAGE),
                mappings: vec![a, b],
            }],
            &mut pairs,
            FIRST,
        );
        image.update(
            &[PageChange {
                range: REGION..REGION + PAGE,
                mappings: vec![c],
            }],
            &mut pairs,
            FIRST,
        );
        let mut rebuilt = Pairs::default();
        let full = PageImage::build(&[c, a, b, later], &mut rebuilt, FIRST);
        let image_words = image.to_words(FIRST);
        let full_words = full.to_words(FIRST);
        for va in [REGION, REGION * 4, REGION * 4 + PAGE, REGION * 8] {
            assert_eq!(
                resolve(&image_words, &pairs, va),
                resolve(&full_words, &rebuilt, va),
                "{va:#x}"
            );
        }
        assert!(
            image.shares_block_at(&previous, REGION * 8),
            "untouched L1 blocks stay shared"
        );
        assert!(
            !image.shares_block_at(&previous, REGION * 4),
            "dirty L1 blocks are copied"
        );
    }

    #[test]
    fn adjacent_mappings_reuse_page_pairs_across_encode() {
        let maps = [
            map(0x10_0000_0000, PAGE, 1, PAGE * 4, 0),
            map(0x10_0001_0000, PAGE, 1, PAGE * 4, PAGE),
            map(0x10_0002_0000, PAGE, 1, PAGE * 4, 2 * PAGE),
        ];
        let before = SEARCHES.with(|n| n.get());
        let mut pairs = Pairs::default();
        let _ = build(&maps, &mut pairs, FIRST);
        assert_eq!(
            SEARCHES.with(|n| n.get()) - before,
            1,
            "adjacent mappings of one chunk share one pair search"
        );
        assert_eq!(pairs.keys.len(), 1);
    }
}
