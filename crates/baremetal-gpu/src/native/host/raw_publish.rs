//! Publish raw buffer views to an idle Metal heap generation. The ordered scan still
//! checks live records, including writes that bypass the descriptor API.
use super::*;
use baremetal_metal::metal::Metal;

impl NativeHost<Metal> {
    pub(super) fn raw_candidate(
        &self,
        handle: u64,
        record: [u8; 12],
    ) -> Option<(Rc<NativeHeap<Metal>>, usize, Quick)> {
        let (heap, index) = self.heap_at(handle)?;
        if !self.quick_mirrors(&heap)
            || heap.records.get() != super::super::list::Records::Owned
            || heap.start + index as u64 * Self::step(heap.kind) != handle
            || !self.slot_matches(handle, record)
        {
            return None;
        }

        let views = crate::descriptor::view_records();
        let view = views.get(record).ok()?;
        if !matches!(
            view.as_ref(),
            crate::descriptor::View::Constant(..) | crate::descriptor::View::Placed(..)
        ) {
            return None;
        }
        let quick = Self::classify(Ok(view.as_ref()), &self.resources.borrow(), false);
        matches!(quick, Quick::Buffer { size: 1.., .. }).then_some((heap, index, quick))
    }

    /// Under TITLE, with no unreported GPU reader and no older deferred API writes.
    pub(in crate::native) fn publish_raw_descriptor(&self, handle: u64, record: [u8; 12]) -> bool {
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        let Some((heap, index, quick)) = self.raw_candidate(handle, record) else {
            return false;
        };
        self.clean_tables.invalidate(heap.start, index, index + 1);
        let published = self.mirror_current(&heap, index, record, memory, epoch)
            || matches!(
                self.mirror_quick(&heap, index, record, quick, memory, epoch),
                Some(Ok(true))
            );
        published && self.memory.generation() == memory && self.slot_matches(handle, record)
    }

    /// Independently resolve the raw address and compare it to the ordered mirror's slot.
    /// A remap or a superseding write leaves this observation ineligible.
    pub(in crate::native) fn compare_raw_descriptor(
        &self,
        handle: u64,
        record: [u8; 12],
    ) -> Option<bool> {
        let memory = self.memory.generation();
        let epoch = self.resources_epoch.get();
        let (heap, index, Quick::Buffer { addr, size, .. }) = self.raw_candidate(handle, record)?
        else {
            return None;
        };
        let (buffer, address, _) = self.resolve_pool_followed(addr, u64::from(size)).ok()??;
        let matches = self
            .backend
            .raw_heap_binding_matches(&heap.heap, index, &buffer, address, size);
        (self.memory.generation() == memory
            && self.resources_epoch.get() == epoch
            && self.slot_matches(handle, record))
        .then_some(matches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_metal::mem::Alias;

    #[test]
    fn api_publication_matches_ordered_words_and_remirrors_a_plain_store() {
        let Some(metal) = baremetal_metal::msc::test_resource(Metal::new()) else {
            return;
        };
        let host = NativeHost::new(metal);
        let backing = Alias::new(65536).unwrap();
        let pool = PoolInfo {
            id: 1,
            base: backing.primary as usize,
            len: backing.len,
            memory_entry: None,
        };
        host.memory().pool_created(&pool);
        host.memory()
            .mapped(backing.alias as usize, backing.len, &pool, 0);

        let mut slots = [0u64; 8];
        let handle = slots.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, handle, 2).unwrap();
        heap.records.set(crate::native::list::Records::Owned);
        let addr = backing.alias as u64;
        crate::descriptor::record(handle, crate::descriptor::View::Constant(addr, 256));
        crate::descriptor::record(
            handle + 32,
            crate::descriptor::View::Constant(addr + 256, 256),
        );
        assert!(host.mirror(handle + 32).unwrap());
        let before = host.backend.argument_words(&heap.heap, 1).unwrap();
        let record = record_at(handle);

        assert!(host.publish_raw_descriptor(handle, record));
        assert_eq!(host.compare_raw_descriptor(handle, record), Some(true));
        let published = host.backend.argument_words(&heap.heap, 0).unwrap();
        assert_ne!(published, before);

        // A plain guest store is invisible to the API publisher. The ordinary reader must
        // still notice it and replace the published bytes and ownership.
        let other_record = record_at(handle + 32);
        // SAFETY: both array slots are live and start at a properly aligned address.
        unsafe {
            slots
                .as_mut_ptr()
                .cast::<[u8; 12]>()
                .write_unaligned(other_record)
        };
        assert!(!host.publish_raw_descriptor(handle, record));
        host.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
        assert_eq!(host.backend.argument_words(&heap.heap, 0), Some(before));

        host.drop_heap(handle);
        assert!(!host.publish_raw_descriptor(handle, other_record));
        drop(heap);
        drop(host);
        drop(backing);
    }
}
