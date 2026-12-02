//! CPU image of the GPU page table, with copy-on-write blocks for changed pages.

use super::*;
use std::collections::BTreeMap;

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
        for mapping in maps {
            encode_pages(mapping, range.clone(), pairs, first, |page, entry| {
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

    /// Flatten into the same ordered layout as a full build. The GPU can still read the old table,
    /// so upload even the unchanged blocks into new backing. Only changed pages were re-encoded.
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
    pub image: Option<PageImage>,
}
