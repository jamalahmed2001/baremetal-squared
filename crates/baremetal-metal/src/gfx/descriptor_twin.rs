//! A flat plan for raw descriptors. Workers touch only their own output stripe.

use super::{
    Buffer, BufferEntry, Heap, HeapKind, Metal, Metric, ProtocolObject, Rc, Res, frame_time,
};
use crate::backend::ComputeBackend;
use baremetal_backend::resources::ResourceBackend;
use objc2::Message;
use std::{collections::HashMap, sync::OnceLock};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::DESCRIPTOR_STRIPED_TWIN
            .var()
            .as_deref()
        {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
            _ => Mode::Off,
        }
    })
}

struct Slot {
    lease: usize,
    offset: u64,
    size: u32,
}

pub(super) struct Twin {
    slots: Vec<Slot>,
    bases: Vec<u64>,
    // One retained allocation per Metal resource. Workers use only the numeric bases.
    allocations: Vec<Res>,
}

impl Twin {
    pub(super) fn new(metal: &Metal, entries: &[BufferEntry<Rc<Buffer>>]) -> Option<Self> {
        let mut resources = HashMap::new();
        let mut twin = Self {
            slots: Vec::with_capacity(entries.len()),
            bases: Vec::new(),
            allocations: Vec::new(),
        };
        for entry in entries {
            let id = metal.buffer_allocation_identity(&entry.buffer);
            let lease = *resources.entry(id).or_insert_with(|| {
                let lease = twin.bases.len();
                twin.bases
                    .push(metal.gpu_address(&entry.buffer, entry.buffer.base));
                twin.allocations
                    .push(ProtocolObject::from_ref(&*entry.buffer.buf).retain());
                lease
            });
            let offset = (entry.address as usize).checked_sub(entry.buffer.base as usize)? as u64;
            twin.bases[lease].checked_add(offset)?;
            twin.slots.push(Slot {
                lease,
                offset,
                size: entry.size,
            });
        }
        Some(twin)
    }

    pub(super) fn encoder(&self) -> impl Fn(usize) -> [u64; 3] + Sync + '_ {
        let (slots, bases) = (&self.slots, &self.bases);
        move |index| {
            let slot = &slots[index];
            [bases[slot.lease] + slot.offset, 0, u64::from(slot.size)]
        }
    }

    fn compare(&self, metal: &Metal, heap: &Heap, entries: &[BufferEntry<Rc<Buffer>>]) -> u64 {
        let encode = self.encoder();
        let mut differences = 0;
        for (index, entry) in entries.iter().enumerate() {
            let expected = encode(index);
            let allocation = metal.buffer_allocation_identity(&entry.buffer);
            differences += u64::from(
                heap.argument_words(entry.index) != expected
                    || heap.argument_allocation(entry.index) != Some(allocation),
            );
        }
        differences
    }
}

impl Metal {
    pub fn raw_descriptor_twin_check(&self) -> bool {
        mode() == Mode::Check
    }

    pub fn compare_raw_descriptor_twin(&self, heap: &Heap, entries: &[BufferEntry<Rc<Buffer>>]) {
        let Some(twin) = Twin::new(self, entries) else {
            return;
        };
        let differences = twin.compare(self, heap, entries);
        frame_time::count(Metric::EncodePacketChecked, entries.len() as u64);
        frame_time::count(Metric::EncodePacketDiff, differences);
        if differences != 0 {
            tracing::warn!(
                differences,
                "striped descriptor twin differs from ordered publication"
            );
        }
    }
}

/// Private writable storage for one ready segment. Resolve table addresses before sealing it.
/// This type does not carry guest memory leases. The packet retains any external backing separately.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn striped_words_and_allocations_match_and_the_generation_keeps_its_address() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let count = 4101;
        let scalar = metal
            .create_heap_as(HeapKind::Resource, count, true)
            .unwrap();
        let (first, first_base) = metal.host_buffer(4096).unwrap();
        let (second, second_base) = metal.host_buffer(4096).unwrap();
        let first = Rc::new(first);
        let second = Rc::new(second);
        let entries: Vec<_> = (0..count)
            .map(|index| {
                let (buffer, base) = if index % 2 == 0 {
                    (&first, first_base)
                } else {
                    (&second, second_base)
                };
                BufferEntry {
                    index,
                    buffer: Rc::clone(buffer),
                    address: base.wrapping_add(16 * (index % 8)),
                    size: 32,
                }
            })
            .collect();
        for entry in &entries {
            metal.write_buffer(
                &scalar,
                entry.index,
                &entry.buffer,
                entry.address,
                entry.size,
            );
        }
        let twin = Twin::new(&metal, &entries).unwrap();
        assert_eq!(twin.allocations.len(), 2);
        let differences = twin.compare(&metal, &scalar, &entries);
        assert_eq!(differences, 0);
        metal.clear_entry(&scalar, 2);
        assert_eq!(twin.compare(&metal, &scalar, &entries), 1);
        let writable = metal.writable_raw_generation(count, &entries).unwrap();
        let address = metal.heap_address(writable.heap(), 2);
        let sealed = metal.seal_heap(writable.into_heap()).ok().unwrap();
        assert_eq!(sealed.entry_gpu_address(2), Some(address));
        drop(twin);
        drop(entries);
        drop((first, second, scalar));
        assert_eq!(sealed.descriptor_words(2).unwrap()[2], 32);
        assert!(sealed.slot_allocation(2).is_some());
        eprintln!("striped descriptor twin compared={count} differences={differences}");
    }
}
