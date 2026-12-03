//! A descriptor generation owned by the packet and each command buffer that uses it (#745).

use super::{Heap, RESIDENCY, RawRes, Res, TextureObject};
use crate::metal::Metal;
use crate::resources::HeapKind;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLResidencySet, MTLResource,
    MTLSamplerState,
};
use std::collections::HashSet;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

type SamplerObject = Retained<ProtocolObject<dyn MTLSamplerState>>;
type Set = Retained<ProtocolObject<dyn MTLResidencySet>>;
type DescriptorWords = [u64; 3];

/// Published descriptor bytes and the Metal objects they name. Clone this lease when handing a
/// ready packet to another thread. Each committed command buffer takes its own lease.
/// Queue dependencies still order writes to the resources named by the descriptors.
#[derive(Clone)]
pub struct SealedHeap(Arc<Generation>);

struct Slot {
    index: usize,
    allocation: RawRes,
    read_only: bool,
}

struct Generation {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    gpu_address: u64,
    kind: HeapKind,
    count: usize,
    slots: Box<[Slot]>,
    read_only_resources: Box<[RawRes]>,
    writable_resources: Box<[RawRes]>,
    set: Option<Set>,
    requested: bool,
    _allocations: Box<[Res]>,
    _views: Box<[TextureObject]>,
    _samplers: Box<[SamplerObject]>,
    _backing: Option<Box<dyn Send + Sync>>,
}

// SAFETY: The generation contains no Rust state shared with its writable heap. Metal handles
// are retained here and their descriptor metadata is immutable. Only the last lease can tear
// down the residency set. The residency gate serializes that teardown with terminal cleanup.
unsafe impl Send for Generation {}
unsafe impl Sync for Generation {}

impl Drop for Generation {
    fn drop(&mut self) {
        let Some(set) = &self.set else { return };
        super::retire_residency_set(set, self.requested);
    }
}

/// A fresh, never-published descriptor heap generation populated for a ready packet.
pub struct WritableHeapGeneration(Heap);

impl WritableHeapGeneration {
    pub fn heap(&self) -> &Heap {
        &self.0
    }

    pub fn into_heap(self) -> Heap {
        self.0
    }
}

impl Metal {
    /// Allocate fresh storage for a raw descriptor generation before sealing it.
    pub fn writable_raw_generation(
        &self,
        count: usize,
        entries: &[crate::resources::BufferEntry<std::rc::Rc<crate::metal::Buffer>>],
    ) -> Result<WritableHeapGeneration, String> {
        use crate::resources::ResourceBackend;
        if count == 0
            || count.checked_mul(super::ENTRY).is_none()
            || entries.last().is_some_and(|entry| entry.index >= count)
            || !entries.windows(2).all(|pair| pair[0].index < pair[1].index)
        {
            return Err("invalid writable descriptor generation slots".into());
        }
        let heap = self.create_heap_as(HeapKind::Resource, count, true)?;
        self.write_buffer_batch(&heap, entries);
        Ok(WritableHeapGeneration(heap))
    }

    /// Consume a writable generation before its first GPU use. An already published heap or a
    /// heap whose residency could not be finalized is returned to the ordered path.
    pub fn seal_heap(&self, mut heap: Heap) -> Result<SealedHeap, Box<Heap>> {
        if heap.published.get() || RESIDENCY.changes().is_none() {
            return Err(Box::new(heap));
        }
        if heap.dirty.get() {
            heap.commit_set(self);
        } else if heap.views_dirty.get() {
            heap.flush_retired_views(self);
        }
        if heap.set.is_some() && (heap.dirty.get() || heap.views_dirty.get()) {
            return Err(Box::new(heap));
        }

        let mut allocations = Vec::with_capacity(heap.named_allocations());
        heap.each_allocation(|_, allocation| allocations.push(allocation.clone()));
        let (read_only_resources, writable_resources) = if heap.set.is_none() {
            heap.with_slices(|ro, rw| (Box::from(ro), Box::from(rw)))
        } else {
            (Box::default(), Box::default())
        };
        let mut views = Vec::new();
        let mut seen_views = HashSet::new();
        let read_only = heap.read_only.get_mut();
        let mut slot = |index, allocation: &Res, view: Option<&TextureObject>| {
            if let Some(view) = view
                && seen_views.insert(Retained::as_ptr(view))
            {
                views.push(view.clone());
            }
            Slot {
                index,
                allocation: NonNull::from(&**allocation),
                read_only: read_only.contains(&index),
            }
        };
        let slots = if let Some(dense) = &mut heap.dense {
            dense
                .get_mut()
                .iter()
                .map(|(index, _, allocation, view)| slot(index, allocation, view))
                .collect()
        } else {
            let mut slots: Vec<_> = heap
                .refs
                .get_mut()
                .iter()
                .map(|(&index, entry)| slot(index, &entry.0, entry.1.as_ref()))
                .collect();
            slots.sort_unstable_by_key(|slot| slot.index);
            slots
        };
        let samplers = if heap.kind == HeapKind::Sampler {
            self.samplers
                .borrow()
                .iter()
                .map(|(_, s)| s.clone())
                .collect()
        } else {
            Box::default()
        };
        let buffer = heap.buf.take().expect("live heap");
        Ok(SealedHeap(Arc::new(Generation {
            gpu_address: buffer.gpuAddress(),
            buffer,
            kind: heap.kind,
            count: heap.count,
            slots: slots.into_boxed_slice(),
            read_only_resources,
            writable_resources,
            set: heap.set.take(),
            requested: heap.requested,
            _allocations: allocations.into_boxed_slice(),
            _views: views.into_boxed_slice(),
            _samplers: samplers,
            _backing: None,
        })))
    }
}

impl SealedHeap {
    /// Attach external memory ownership before sharing this generation with any reader.
    pub fn retain_backing(
        &mut self,
        backing: impl Send + Sync + 'static,
    ) -> Result<(), &'static str> {
        let generation = Arc::get_mut(&mut self.0).ok_or("descriptor generation is shared")?;
        if generation._backing.is_some() {
            return Err("descriptor backing is already attached");
        }
        generation._backing = Some(Box::new(backing));
        Ok(())
    }

    pub fn kind(&self) -> HeapKind {
        self.0.kind
    }

    /// The address used by the ordered recorder remains valid for this generation.
    pub fn entry_gpu_address(&self, index: usize) -> Option<u64> {
        (index < self.0.count)
            .then(|| self.0.gpu_address + (index * size_of::<DescriptorWords>()) as u64)
    }

    pub fn descriptor_words(&self, index: usize) -> Option<DescriptorWords> {
        if index >= self.0.count {
            return None;
        }
        let base = self.0.buffer.contents().as_ptr().cast::<DescriptorWords>();
        // SAFETY: Metal allocated aligned storage for count entries. No writer owns this buffer
        // after publication, and readers keep it alive through the lease.
        Some(unsafe { base.add(index).read() })
    }

    pub(super) fn retains_sampler(&self, id: u64) -> bool {
        self.0
            ._samplers
            .iter()
            .any(|sampler| super::resource_id(sampler.gpuResourceID()) == id)
    }

    /// Identity and read-only access of the allocation a pass can reach through this slot.
    pub fn slot_allocation(&self, index: usize) -> Option<(usize, bool)> {
        self.entry_resource(index)
            .map(|(allocation, read_only)| (allocation.as_ptr() as usize, read_only))
    }

    pub(super) fn entry_resource(&self, index: usize) -> Option<(RawRes, bool)> {
        let slot = self
            .0
            .slots
            .binary_search_by_key(&index, |slot| slot.index)
            .ok()?;
        let slot = &self.0.slots[slot];
        Some((slot.allocation, slot.read_only))
    }

    pub(super) fn buffer(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        &self.0.buffer
    }

    pub(super) fn buffer_slots(&self) -> usize {
        self.0.count
    }

    pub(super) fn named_resources(&self) -> (usize, usize) {
        (self.0.slots.len(), self.0._allocations.len())
    }

    pub(super) fn has_residency_set(&self) -> bool {
        self.0.set.is_some()
    }

    pub(super) fn resource_slices(&self) -> (&[RawRes], &[RawRes]) {
        (&self.0.read_only_resources, &self.0.writable_resources)
    }

    /// Pin this heap to one uncommitted command buffer. Repeat for each piece and queue that
    /// reads it. A failed GPU command buffer releases its lease on the real Metal callback.
    /// An abandoned uncommitted buffer releases its lease when Metal drops its handlers.
    pub fn keep_for_command_buffer(
        &self,
        command: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<(), &'static str> {
        if !matches!(
            command.status(),
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued
        ) {
            return Err("descriptor generation needs an uncommitted command buffer");
        }
        if !std::ptr::eq(&*command.device(), &*self.0.buffer.device()) {
            return Err("descriptor generation belongs to another Metal device");
        }
        let Some(_active) = RESIDENCY.changes() else {
            return Err("Metal residency has shut down");
        };
        if let Some(set) = &self.0.set {
            command.useResidencySet(set);
        }
        let keep = Mutex::new(Some(self.clone()));
        let completed =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let lease = keep
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take();
                drop(lease);
            });
        // SAFETY: Metal retains this block. Its captured lease can be released on any thread.
        unsafe { command.addCompletedHandler(&*completed as *const _ as *mut _) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::resources::{Format, ResourceBackend, TextureDesc};
    use objc2::rc::{Weak, autoreleasepool};
    use objc2_metal::{MTLCommandQueue, MTLDevice, MTLSharedEvent};

    #[test]
    fn seal_keeps_gpu_address_words_and_resource_identity() {
        let metal = Metal::new().unwrap();
        for dense in [false, true] {
            let heap = metal.create_heap_as(HeapKind::Resource, 3, dense).unwrap();
            let texture = metal
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                .unwrap();
            metal.write_texture(&heap, 1, &texture, 0.0);
            let expected_words = heap.argument_words(1);
            let expected_address = metal.heap_address(&heap, 1);
            let expected_allocation = Retained::as_ptr(&texture.tex) as usize;
            let generation = metal.seal_heap(heap).ok().unwrap();
            assert_eq!(generation.kind(), HeapKind::Resource);
            std::thread::spawn(move || {
                assert_eq!(generation.entry_gpu_address(1), Some(expected_address));
                assert_eq!(generation.descriptor_words(1), Some(expected_words));
                assert_eq!(
                    generation.slot_allocation(1).map(|(address, _)| address),
                    Some(expected_allocation)
                );
                assert_eq!(generation.slot_allocation(0), None);
                assert_eq!(generation.entry_gpu_address(3), None);
                assert_eq!(generation.descriptor_words(3), None);
            })
            .join()
            .unwrap();
        }
    }

    #[test]
    fn live_heap_already_used_by_the_ordered_encoder_cannot_be_sealed() {
        let metal = Metal::new().unwrap();
        let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
        metal.use_heap_cb(&heap, &mut Vec::new(), |_| {});
        assert!(metal.seal_heap(heap).is_err());
    }

    #[test]
    fn sealing_preserves_the_view_and_accounts_for_its_parent_once() {
        let (buffer_ref, view_ref) = autoreleasepool(|_| {
            let metal = Metal::new().unwrap();
            let heap = metal.create_heap(HeapKind::Resource, 2).unwrap();
            let (buffer, ptr) = metal.host_buffer(65536).unwrap();
            assert!(metal.write_typed_buffer(
                &heap,
                0,
                &buffer,
                ptr,
                1024,
                Format::Rgba32Uint,
                true
            ));
            metal.write_buffer(&heap, 1, &buffer, ptr, 1024);
            let buffer_ref = Weak::from_retained(&buffer.buf);
            let view_ref = Weak::from_retained(&heap.entry(0).unwrap().1.unwrap());
            let generation = metal.seal_heap(heap).ok().unwrap();
            drop(buffer);
            assert_eq!(generation.slot_allocation(0), generation.slot_allocation(1));
            assert_eq!(generation.0._allocations.len(), 1);
            assert!(buffer_ref.load().is_some() && view_ref.load().is_some());
            drop(generation);
            (buffer_ref, view_ref)
        });
        assert!(buffer_ref.load().is_none() && view_ref.load().is_none());
    }

    #[test]
    fn each_queue_pins_the_generation_until_its_metal_completion() {
        let (heap_ref, texture_ref) = autoreleasepool(|_| {
            let metal = Metal::new().unwrap().with_heap_sets();
            let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
            let texture = metal
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                .unwrap();
            metal.write_texture(&heap, 0, &texture, 0.0);
            let texture_ref = Weak::from_retained(&texture.tex);
            let heap_ref = Weak::from_retained(heap.buf());
            let generation = metal.seal_heap(heap).ok().unwrap();
            drop(texture);

            let event = metal.dev.newSharedEvent().unwrap();
            let first_queue = metal.create_queue().unwrap();
            let second_queue = metal.create_queue().unwrap();
            let first = first_queue.0.commandBuffer().unwrap();
            let second = second_queue.0.commandBuffer().unwrap();
            first.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
            second.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 2);
            generation.keep_for_command_buffer(&first).unwrap();
            generation.keep_for_command_buffer(&second).unwrap();
            drop(generation);
            first.commit();
            second.commit();

            event.setSignaledValue(1);
            first.waitUntilCompleted();
            let pinned_by_second = heap_ref.load().is_some() && texture_ref.load().is_some();
            event.setSignaledValue(2);
            second.waitUntilCompleted();
            assert_eq!(first.status(), MTLCommandBufferStatus::Completed);
            assert_eq!(second.status(), MTLCommandBufferStatus::Completed);
            assert!(pinned_by_second);
            drop(first);
            drop(second);
            (heap_ref, texture_ref)
        });
        assert!(heap_ref.load().is_none() && texture_ref.load().is_none());
    }

    #[test]
    fn raw_heap_generation_survives_two_real_gpu_readers() {
        use objc2_metal::{MTLBlitCommandEncoder, MTLCommandEncoder};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        autoreleasepool(|_| {
            use baremetal_backend::resources::BufferEntry;
            use std::rc::Rc;

            let (initial, initial_base) = metal.host_buffer(4096).unwrap();
            let (replacement, replacement_base) = metal.host_buffer(4096).unwrap();
            let initial_ref = Weak::from_retained(&initial.buf);
            let make = |buffer, address| {
                let writable = metal
                    .writable_raw_generation(1, &[BufferEntry {
                        index: 0,
                        buffer: Rc::new(buffer),
                        address,
                        size: 256,
                    }])
                    .unwrap();
                metal.seal_heap(writable.into_heap()).ok().unwrap()
            };
            let mut old = make(initial, initial_base);
            let backing = Arc::new(());
            let backing_ref = Arc::downgrade(&backing);
            old.retain_backing(backing).unwrap();
            let old_words = old.descriptor_words(0).unwrap();
            let old_id = old.slot_allocation(0);
            let (readback, bytes) = metal.host_buffer(4096).unwrap();
            let event = metal.dev.newSharedEvent().unwrap();
            let first_queue = metal.create_queue().unwrap();
            let second_queue = metal.create_queue().unwrap();
            let first = first_queue.0.commandBuffer().unwrap();
            let second = second_queue.0.commandBuffer().unwrap();
            for (command, value, offset) in [(&first, 1, 0), (&second, 2, 24)] {
                old.keep_for_command_buffer(command).unwrap();
                command.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), value);
                let blit = command.blitCommandEncoder().unwrap();
                // SAFETY: one descriptor fits the old heap and both copies fit readback.
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        old.buffer(), 0, &readback.buf, offset, size_of::<DescriptorWords>(),
                    );
                }
                blit.endEncoding();
                command.commit();
            }

            let new = make(replacement, replacement_base);
            let independent = old.entry_gpu_address(0) != new.entry_gpu_address(0)
                && Some(old_words) != new.descriptor_words(0)
                && old_id != new.slot_allocation(0);
            drop(old);
            event.setSignaledValue(1);
            first.waitUntilCompleted();
            let still_retained =
                backing_ref.upgrade().is_some() && initial_ref.load().is_some();
            event.setSignaledValue(2);
            second.waitUntilCompleted();
            assert_eq!(first.status(), MTLCommandBufferStatus::Completed);
            assert_eq!(second.status(), MTLCommandBufferStatus::Completed);
            assert!(independent && still_retained);
            assert!(backing_ref.upgrade().is_none());
            // SAFETY: both commands completed successfully. The host buffer is aligned.
            let words = unsafe { bytes.cast::<[DescriptorWords; 2]>().read() };
            assert_eq!(words, [old_words; 2]);
            println!("raw heap generation: both Metal queues read the original words");
        });
    }

    #[test]
    fn abandoning_an_uncommitted_buffer_releases_its_lease() {
        let heap_ref = autoreleasepool(|_| {
            let metal = Metal::new().unwrap();
            let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
            let heap_ref = Weak::from_retained(heap.buf());
            let generation = metal.seal_heap(heap).ok().unwrap();
            let queue = metal.create_queue().unwrap();
            let abandoned = queue.0.commandBuffer().unwrap();
            generation.keep_for_command_buffer(&abandoned).unwrap();
            drop(generation);
            assert!(heap_ref.load().is_some());
            drop(abandoned);
            heap_ref
        });
        assert!(heap_ref.load().is_none());
    }
}
