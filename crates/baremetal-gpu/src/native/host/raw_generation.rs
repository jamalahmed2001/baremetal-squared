//! Publish independent Tier 2 slot storage for prepared packets.
use super::*;
use baremetal_metal::{gfx::SealedHeap, metal::Metal};
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};

const MAX_SLOTS: usize = 16_384;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Check,
    On,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::RAW_HEAP_GENERATIONS
            .var()
            .as_deref()
        {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
            _ => Mode::Off,
        }
    })
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Comparison {
    words: u64,
    allocations: u64,
}

impl Comparison {
    fn record(&self, slots: usize) {
        static SLOTS: AtomicU64 = AtomicU64::new(0);
        static WORDS: AtomicU64 = AtomicU64::new(0);
        static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

        let word_differences = WORDS.fetch_add(self.words, Relaxed) + self.words;
        let allocation_differences =
            ALLOCATIONS.fetch_add(self.allocations, Relaxed) + self.allocations;
        let before = SLOTS.fetch_add(slots as u64, Relaxed);
        let compared = before + slots as u64;
        if before == 0 || before / 1024 != compared / 1024 || !self.matches() {
            tracing::info!(
                compared,
                word_differences,
                allocation_differences,
                "raw heap generation check"
            );
        }
    }

    fn matches(&self) -> bool {
        self.words == 0 && self.allocations == 0
    }
}

impl NativeHost<Metal> {
    /// Capture a new generation after ordered mirroring under TITLE. Supply every slot the
    /// prepared pass can reach, in increasing order. Incomplete or unbounded coverage uses the
    /// ordered path. Use the resulting generation's GPU addresses in the packet's root words.
    /// Check mode compares and discards the generation, leaving the ordered execution in use.
    pub fn publish_raw_heap_generation(
        &self,
        heap: &Rc<NativeHeap<Metal>>,
        slots: &[usize],
    ) -> Option<SealedHeap> {
        let mode = mode();
        if mode == Mode::Off {
            return None;
        }
        let (generation, comparison) = self.build_raw_heap_generation(heap, slots)?;
        if mode == Mode::Check || !comparison.matches() {
            comparison.record(slots.len());
        }
        (mode == Mode::On && comparison.matches()).then_some(generation)
    }

    pub(in crate::native) fn checks_raw_heap_generations() -> bool {
        mode() == Mode::Check
    }

    /// Shadow an eligible API write after the ordinary mirror has handled it.
    pub(in crate::native) fn check_raw_heap_generation(&self, handle: u64, record: [u8; 12]) {
        if let Some((heap, index, _)) = self.raw_candidate(handle, record) {
            let _ = self.publish_raw_heap_generation(&heap, &[index]);
        }
    }

    fn build_raw_heap_generation(
        &self,
        heap: &Rc<NativeHeap<Metal>>,
        slots: &[usize],
    ) -> Option<(SealedHeap, Comparison)> {
        let last = *slots.last()?;
        if last >= heap.count
            || last >= MAX_SLOTS
            || !slots.windows(2).all(|pair| pair[0] < pair[1])
            || !self.backend.supports_raw_heap_generations()
        {
            return None;
        }

        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        // Keep the leases outside the entries so they outlive any temporary buffer wrappers.
        let mut backing = std::collections::BTreeMap::new();
        let mut records = Vec::with_capacity(slots.len());
        let mut entries = Vec::with_capacity(slots.len());
        for &index in slots {
            let handle = heap
                .start
                .checked_add(index as u64 * Self::step(heap.kind))?;
            let record = record_at(handle);
            let (current, current_slot, Quick::Buffer { addr, size, .. }) =
                self.raw_candidate(handle, record)?
            else {
                return None;
            };
            if !Rc::ptr_eq(heap, &current) || index != current_slot {
                return None;
            }
            let (pool, address) = self.memory.resolve(addr, u64::from(size))?;
            if let std::collections::btree_map::Entry::Vacant(entry) = backing.entry(pool.id) {
                entry.insert(self.memory.pin_backing(&pool)?);
            }
            entries.push(BufferEntry {
                index,
                buffer: self.pool_buffer(pool.id, pool.base, pool.len).ok()?,
                address,
                size,
            });
            records.push((handle, record));
        }

        let writable = self
            .backend
            .writable_raw_generation(last + 1, &entries)
            .ok()?;
        let mut generation = self.backend.seal_heap(writable.into_heap()).ok()?;
        // The ordered heap supplies the reference words and the underlying Metal allocation.
        // Keep the private generation only when every slot has both.
        let mut comparison = Comparison::default();
        for &index in slots {
            comparison.words += u64::from(
                generation.descriptor_words(index) != Some(heap.heap.argument_words(index)),
            );
            let actual = generation
                .slot_allocation(index)
                .map(|(allocation, _)| allocation);
            let ordered = heap.heap.argument_allocation(index);
            comparison.allocations += u64::from(actual.is_none() || actual != ordered);
        }
        if !records
            .iter()
            .all(|&(handle, record)| self.slot_matches(handle, record))
            || self.resources_epoch.get() != epoch
            || self.memory.generation() != memory
        {
            return None;
        }

        // Drop temporary wrappers while the local leases still cover their mappings.
        drop(entries);
        generation.retain_backing(backing).ok()?;
        Some((generation, comparison))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::memory::{LET_GO, PoolInfo, PoolObserver};
    use baremetal_metal::mem::Alias;

    #[test]
    fn raw_heap_generation_matches_ordered_and_delays_pool_release() {
        let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else {
            return;
        };
        let original = Alias::new(65536).unwrap();
        let replacement = Alias::new(65536).unwrap();
        let host = NativeHost::new(metal);
        let memory = host.memory();
        let map = |id, backing: &Alias| {
            let pool = PoolInfo {
                id,
                base: backing.primary as usize,
                len: backing.len,
                memory_entry: None,
            };
            memory.pool_created(&pool);
            memory.mapped(backing.alias as usize, backing.len, &pool, 0);
            pool
        };
        let old_pool = map(1_406_001, &original);
        let _ = map(1_406_002, &replacement);

        let mut slots = [0u64; 8];
        let handle = slots.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, handle, 2).unwrap();
        heap.records.set(super::super::super::list::Records::Owned);
        let write = |slot, buffer: &Alias| {
            crate::descriptor::record(
                slot,
                crate::descriptor::View::Constant(buffer.alias as u64, 256),
            );
            assert!(host.mirror(slot).unwrap());
        };
        write(handle, &original);
        assert!(host.build_raw_heap_generation(&heap, &[0, 1]).is_none());
        assert!(host.build_raw_heap_generation(&heap, &[0, 0]).is_none());
        assert!(host.build_raw_heap_generation(&heap, &[2]).is_none());
        let (old, comparison) = host.build_raw_heap_generation(&heap, &[0]).unwrap();
        assert_eq!(comparison, Comparison::default());
        let old_words = old.descriptor_words(0);
        let old_allocation = old.slot_allocation(0);

        let mut published = host.publish_raw_heap_generation(&heap, &[0]);
        assert_eq!(published.is_some(), mode() == Mode::On);
        if let Some(ref published) = published {
            assert_eq!(published.descriptor_words(0), old_words);
            assert_eq!(published.slot_allocation(0), old_allocation);
        }

        // Write a new source record while the ordered heap still names the old pool.
        crate::descriptor::record(
            handle,
            crate::descriptor::View::Constant(replacement.alias as u64, 256),
        );
        let (_, mismatch) = host.build_raw_heap_generation(&heap, &[0]).unwrap();
        assert_eq!(
            mismatch,
            Comparison {
                words: 1,
                allocations: 1
            }
        );
        if mode() == Mode::On {
            assert!(host.publish_raw_heap_generation(&heap, &[0]).is_none());
        }

        assert!(host.mirror(handle).unwrap());
        let (new, comparison) = host.build_raw_heap_generation(&heap, &[0]).unwrap();
        assert_eq!(comparison, Comparison::default());
        assert_ne!(old.entry_gpu_address(0), new.entry_gpu_address(0));
        assert_ne!(old_words, new.descriptor_words(0));
        assert_ne!(old_allocation, new.slot_allocation(0));
        assert_eq!(old.descriptor_words(0), old_words);
        assert_eq!(old.slot_allocation(0), old_allocation);

        // The ordered CPU retirement path alone cannot release the old physical mapping.
        host.drop_heap(handle);
        assert!(host.build_raw_heap_generation(&heap, &[0]).is_none());
        memory.pool_released(&old_pool);
        assert!(memory.pin_backing(&old_pool).is_none());
        host.forget_released();
        let released = || LET_GO.with(|ids| ids.borrow().contains(&old_pool.id));
        assert!(!released());
        drop(published.take());
        drop(old);
        host.let_go_of_pools();
        assert!(released());
        println!(
            "raw heap generation: 2 slots matched, 0 word differences, 0 allocation differences"
        );
    }
}
