//! Opt-in GPU remirror of inline-CBV / null / foreign title slots (`BAREMETAL_GPU_DESC_TRANSLATE`).

use super::*;
use baremetal_backend::guest_descriptor::GpuDescSlots;
use baremetal_backend::resources::HeapKind;
use crate::native::command_verify::PrepMode;
use std::cell::Ref;

/// Minimum GPU-candidate count before staging a compute translate (tiny tables stay on CPU).
/// Coalesced encode folds many tables into one dispatch, so 4-slot tables are essentially free.
pub(super) const GPU_DESC_TRANSLATE_MIN_SLOTS: usize = 4;

pub(super) fn mode() -> PrepMode {
    PrepMode::read(&baremetal_core::switches::GPU_DESC_TRANSLATE)
}

pub(super) fn is_gpu_candidate(record: [u8; 12], kind: &Quick) -> bool {
    match kind {
        Quick::Buffer {
            constant: true,
            addr,
            ..
        } if *addr != 0 => crate::descriptor::decode_inline_cbv_record(record).is_some(),
        Quick::Null { .. } => true,
        Quick::Nothing {
            kind: Nothing::Empty | Nothing::Foreign,
            ..
        } => true,
        _ => false,
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Borrow the cached pool map for this memory generation (no per-remirror `Vec` clone).
    pub(super) fn gpu_pool_map(&self) -> Ref<'_, [mirror_cache::PoolMapEntry]> {
        let generation = self.memory.generation();
        {
            let cache = self.gpu_pool_map_cache.borrow();
            if cache.0 == generation {
                return Ref::map(cache, |c| c.1.as_slice());
            }
        }
        let (_maps_gen, maps) = self.memory.mappings();
        let mut gpu_by_pool =
            baremetal_core::fast_hash::FxHashMap::<usize, Option<u64>>::default();
        for (_, _, pool, _) in &maps {
            gpu_by_pool.entry(pool.id).or_insert_with(|| {
                let buf = self.pool_buffer(pool.id, pool.base, pool.len).ok()?;
                Some(self.backend.gpu_address(&buf, pool.base as *const u8))
            });
        }
        let built = self
            .memory
            .gpu_map_entries(|id| gpu_by_pool.get(&id).copied().flatten());
        *self.gpu_pool_map_cache.borrow_mut() = (generation, built);
        Ref::map(self.gpu_pool_map_cache.borrow(), |c| c.1.as_slice())
    }

    /// Byte offset of `heap.start` inside the pool MTLBuffer (`resolve` ptr − `pool.base`).
    fn gpu_raw_byte_offset(&self, heap: &NativeHeap<B>) -> Option<(Rc<B::Buffer>, u64)> {
        let step = Self::step(heap.kind) as usize;
        let bytes = heap.count.saturating_mul(step);
        let (pool, ptr) = self.memory.resolve(heap.start, bytes as u64)?;
        let offset = (ptr as usize).checked_sub(pool.base)? as u64;
        let raw = self.pool_buffer(pool.id, pool.base, pool.len).ok()?;
        Some((raw, offset))
    }

    /// Stage GPU translate for `quick` candidates (On mode). True when GPU owns all candidates (≥4).
    pub(super) fn gpu_desc_stage_on(
        &self,
        heap: &NativeHeap<B>,
        quick: &[(usize, [u8; 12], Quick)],
    ) -> bool {
        if self.gpu_desc_translate != PrepMode::On
            || heap.kind != HeapKind::Resource
            || quick.is_empty()
        {
            return false;
        }
        let pool_map = self.gpu_pool_map();
        if pool_map.is_empty() {
            return false;
        }
        let mut indices = self.gpu_desc_indices_scratch.borrow_mut();
        indices.clear();
        indices.extend(quick.iter().filter_map(|&(index, record, ref kind)| {
            is_gpu_candidate(record, kind).then_some(index as u32)
        }));
        if indices.len() < GPU_DESC_TRANSLATE_MIN_SLOTS {
            return false;
        }
        let Some((raw, raw_byte_offset)) = self.gpu_raw_byte_offset(heap) else {
            return false;
        };
        // No host mask allocation on the production path; Metal keeps a GPU-side ring buffer.
        self.backend.gpu_translate_descriptors(
            &heap.heap,
            &raw,
            raw_byte_offset,
            GpuDescSlots::Indices(&indices),
            &pool_map,
            &mut [],
            false,
            None,
        )
    }

    /// After CPU remirror, GPU-translate candidates and assert IR words match.
    pub(super) fn gpu_desc_verify_after(
        &self,
        heap: &NativeHeap<B>,
        quick: &[(usize, [u8; 12], Quick)],
    ) {
        if self.gpu_desc_translate != PrepMode::Verify
            || heap.kind != HeapKind::Resource
            || quick.is_empty()
        {
            return;
        }
        let pool_map = self.gpu_pool_map();
        let mut indices = self.gpu_desc_indices_scratch.borrow_mut();
        indices.clear();
        let mut cpu_words = Vec::new();
        for &(index, record, ref kind) in quick {
            if !is_gpu_candidate(record, kind) {
                continue;
            }
            let Some(words) = self.backend.argument_words(&heap.heap, index) else {
                continue;
            };
            indices.push(index as u32);
            cpu_words.push(words);
        }
        if indices.is_empty() {
            return;
        }
        let Some((raw, raw_byte_offset)) = self.gpu_raw_byte_offset(heap) else {
            return;
        };
        let mut mask = vec![1u8; indices.len()];
        if !self.backend.gpu_translate_descriptors(
            &heap.heap,
            &raw,
            raw_byte_offset,
            GpuDescSlots::Indices(&indices),
            &pool_map,
            &mut mask,
            true,
            Some(&cpu_words),
        ) {
            return;
        }
        let fb = self.backend.take_gpu_desc_feedback();
        assert_eq!(
            fb.differs, 0,
            "BAREMETAL_GPU_DESC_TRANSLATE=verify: {} IR mismatches (matched={})",
            fb.differs, fb.matched
        );
    }
}
