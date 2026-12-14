//! Single-pass descriptor heap raw-buffer batch writes using coherent shared-memory
//! stores and ARM64 NEON 48-byte (2-slot) diffing.
use super::*;

impl Heap {
    /// Only a complete match is reusable. This includes the view, byte count
    /// and any element offset applied to the aligned texture buffer.
    #[inline]
    pub fn contains_descriptor(&self, index: usize, live: &Descriptor) -> bool {
        self.effective_argument_words(index) == Some(live.words)
    }

    #[inline]
    pub fn argument_words(&self, index: usize) -> [u64; 3] {
        assert!(index < self.count);
        // SAFETY: the checked slot is live inside coherent `StorageModeShared` memory and the
        // caller excludes concurrent GPU writes during host reads.
        unsafe { self.contents_ptr().add(index).read() }
    }

    #[inline]
    pub(super) fn effective_argument_words(&self, index: usize) -> Option<[u64; 3]> {
        if self.guest.has_active()
            && let Some(resolved) = self.guest.lookup_or_resolve(self.buf(), index)
        {
            return resolved.map(|(gpu, size)| [gpu, 0, u64::from(size)]);
        }
        Some(self.argument_words(index))
    }
}

impl Metal {
    /// Check the actual view retained for the slot. The same byte range can
    /// legitimately be rebound as a different format or with different access.
    pub fn heap_matches_typed_view(
        &self, heap: &Heap, index: usize, buf: &Buffer, ptr: *const u8,
        size: u32, (format, writable): (Format, bool),
    ) -> bool {
        let Some([gpu, id, metadata]) = heap.effective_argument_words(index) else { return false };
        if id == 0 || gpu == 0 || metadata as u32 != size || gpu != self.gpu_address(buf, ptr) {
            return false;
        }
        let (block, bytes) = format.block();
        if block != 1 || format.is_depth() || size == 0 || bytes == 0 { return false; }
        let Some(owner) = heap.capture_descriptor(index).keep else { return false };
        let Some(view) = &owner.1 else { return false };
        let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*buf.buf);
        let skip = (metadata >> 32) as usize;
        skip <= 255 && std::ptr::addr_eq(&*owner.0, resource)
            && resource_id(view.gpuResourceID()) == id
            && view.pixelFormat() == pixel_format(format)
            && view.usage().contains(MTLTextureUsage::ShaderWrite) == writable
            && view.bufferOffset().checked_add(skip * bytes)
                == (ptr as usize).checked_sub(buf.base as usize)
            && view.width() >= skip + (size as usize / bytes)
    }

    pub(super) fn bind_dense_buffer(
        &self,
        heap: &Heap,
        index: usize,
        allocation: &ProtocolObject<dyn MTLResource>,
        id: usize,
        alive: &crate::metal::Alive,
        mut dense: std::cell::RefMut<'_, crate::dense::Dense<DenseAlloc, TextureObject>>,
    ) {
        // The dense table retains a pool once and counts each slot that names it.
        let mut made = false;
        let was_ro = dense.is_read_only(index);
        let change = dense.set_entry(
            index,
            Some(id),
            || {
                made = true;
                DenseAlloc {
                    res: allocation.retain(),
                    alive: alive.clone(),
                    is_texture: false,
                }
            },
            None,
            false,
        );
        let metrics = heap.capture_dense_metrics(&dense);
        drop(dense);
        if heap.trace_mirrors && !made {
            frame_time::count(Metric::BufferRetained, 1);
        }
        heap.finish_dense_change(self, change, was_ro, metrics);
    }

    pub(super) fn write_raw_batch(&self, heap: &Heap, entries: &[BufferEntry<Rc<Buffer>>]) {
        if entries.is_empty() {
            return;
        }
        if !heap.fast_buffers || heap.dense.is_none() {
            for e in entries {
                self.write_buffer(heap, e.index, &e.buffer, e.address, e.size);
            }
            return;
        }

        assert_eq!(heap.kind, HeapKind::Resource);
        assert!(entries.last().is_some_and(|e| e.index < heap.count));
        let trace = heap.trace_mirrors;
        let guest_active = heap.guest.has_active();
        let dense_cell = heap.dense.as_ref().expect("dense heap");
        let base = heap.contents_ptr();
        let mut written = 0u64;
        let mut same_count = 0u64;
        let mut null_count = 0u64;
        let mut retained_count = 0u64;

        let mut dense = Some(dense_cell.borrow_mut());
        let mut i = 0;
        while i < entries.len() {
            let e = &entries[i];
            assert!(e.index < heap.count);
            if guest_active {
                heap.guest.clear_active(e.index);
            }
            let allocation = ProtocolObject::from_ref(&*e.buffer.buf);
            let id = (allocation as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
            let state = dense.as_mut().expect("dense borrowed");
            let same0 = state.is_raw(e.index, id);

            #[cfg(target_arch = "aarch64")]
            if same0 && i + 1 < entries.len() {
                let e1 = &entries[i + 1];
                if e1.index == e.index + 1 {
                    let alloc1 = ProtocolObject::from_ref(&*e1.buffer.buf);
                    let id1 = (alloc1 as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
                    if state.is_raw(e1.index, id1) {
                        if guest_active {
                            heap.guest.clear_active(e1.index);
                        }
                        let w0 = [self.gpu_address(&e.buffer, e.address), 0, u64::from(e.size)];
                        let w1 = [self.gpu_address(&e1.buffer, e1.address), 0, u64::from(e1.size)];
                        let pair: [u64; 6] = [w0[0], 0, w0[2], w1[0], 0, w1[2]];
                        // SAFETY: `e.index + 1 < heap.count`, so 48 bytes at `base.add(e.index)`
                        // are in bounds of the coherent shared heap buffer.
                        let changed = unsafe { compare_write_pair_neon(base.add(e.index).cast::<u64>(), &pair) };
                        same_count += 2;
                        if changed {
                            written += 2;
                            null_count += u64::from(w0[2] == 0) + u64::from(w1[2] == 0);
                        }
                        i += 2;
                        continue;
                    }
                }
            }

            let words = [self.gpu_address(&e.buffer, e.address), 0, u64::from(e.size)];
            // SAFETY: `e.index < heap.count` and `base` points into coherent shared heap storage.
            let slot = unsafe { base.add(e.index) };
            if same0 {
                same_count += 1;
                // SAFETY: slot is aligned and initialized within the heap buffer.
                if unsafe { slot.read() } != words {
                    // SAFETY: slot is within bounds and exclusive to this submission pass.
                    unsafe { slot.write(words) };
                    written += 1;
                    null_count += u64::from(words[2] == 0);
                }
            } else {
                // SAFETY: slot is within bounds and exclusive to this submission pass.
                unsafe { slot.write(words) };
                written += 1;
                null_count += u64::from(words[2] == 0);
                let mut made = false;
                let was_ro = state.is_read_only(e.index);
                let change = state.set_entry(
                    e.index,
                    Some(id),
                    || {
                        made = true;
                        DenseAlloc {
                            res: allocation.retain(),
                            alive: e.buffer.alive.clone(),
                            is_texture: false,
                        }
                    },
                    None,
                    false,
                );
                let metrics = heap.capture_dense_metrics(state);
                if trace && !made {
                    retained_count += 1;
                }
                if heap.needs_dense_flush(metrics) {
                    drop(dense.take());
                    heap.finish_dense_change(self, change, was_ro, metrics);
                    dense = Some(dense_cell.borrow_mut());
                } else {
                    heap.mark_dense_dirty(change, was_ro, metrics);
                }
            }
            i += 1;
        }
        drop(dense);
        self.count(|c| c.entry_writes += written);
        if trace {
            let total = entries.len() as u64;
            if total > written {
                frame_time::count(Metric::EntrySame, total - written);
            }
            frame_time::count(Metric::BufferFast, same_count);
            if retained_count > 0 {
                frame_time::count(Metric::BufferRetained, retained_count);
            }
            frame_time::count(Metric::MirrorNull, null_count);
            frame_time::count(Metric::MirrorBuffer, written.saturating_sub(null_count));
        }
    }
}

/// Compares 48 bytes (2 adjacent descriptor entries) against `dst` using NEON; writes only if changed.
///
/// # Safety
/// `dst` must point to 6 readable/writable `u64`s (8-byte aligned) inside coherent shared memory.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn compare_write_pair_neon(dst: *mut u64, pair: &[u64; 6]) -> bool {
    use std::arch::aarch64::{
        veorq_u64, vld1q_u64, vmaxvq_u32, vorrq_u32, vreinterpretq_u32_u64, vst1q_u64,
    };
    // SAFETY: caller guarantees `dst` covers 6 `u64`s.
    unsafe {
        let p = pair.as_ptr();
        let n0 = vld1q_u64(p);
        let n1 = vld1q_u64(p.add(2));
        let n2 = vld1q_u64(p.add(4));
        let o0 = vld1q_u64(dst);
        let o1 = vld1q_u64(dst.add(2));
        let o2 = vld1q_u64(dst.add(4));
        let d0 = vreinterpretq_u32_u64(veorq_u64(n0, o0));
        let d1 = vreinterpretq_u32_u64(veorq_u64(n1, o1));
        let d2 = vreinterpretq_u32_u64(veorq_u64(n2, o2));
        let diff = vorrq_u32(vorrq_u32(d0, d1), d2);
        if vmaxvq_u32(diff) == 0 {
            return false;
        }
        vst1q_u64(dst, n0);
        vst1q_u64(dst.add(2), n1);
        vst1q_u64(dst.add(4), n2);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_raw_buffer_entries_match_single_writes_and_keep_their_allocations() {
        let metal = Metal::new().unwrap().with_heap_sets();
        let count = 4096;
        let batch = metal
            .create_heap_as(HeapKind::Resource, count, true)
            .unwrap();
        let scalar = metal
            .create_heap_as(HeapKind::Resource, count, true)
            .unwrap();
        let (first, first_at) = metal.host_buffer(4096).unwrap();
        let (second, second_at) = metal.host_buffer(4096).unwrap();
        let (first, second) = (Rc::new(first), Rc::new(second));

        for offset in [0, 16] {
            let entries: Vec<_> = (0..count)
                .map(|index| {
                    let (buffer, address) = if index % 2 == 0 {
                        (&first, first_at)
                    } else {
                        (&second, second_at)
                    };
                    BufferEntry {
                        index,
                        buffer: buffer.clone(),
                        address: address.wrapping_add(offset),
                        size: if index % 3 == 0 { 0 } else { 32 },
                    }
                })
                .collect();
            metal.write_buffer_batch(&batch, &entries);
            for e in entries {
                metal.write_buffer(&scalar, e.index, &e.buffer, e.address, e.size);
                assert_eq!(
                    batch.argument_words(e.index),
                    scalar.argument_words(e.index)
                );
            }
            assert_eq!(batch.allocation_counts(), scalar.allocation_counts());
            batch.commit_set(&metal);
            scalar.commit_set(&metal);
            assert_eq!(batch.committed(), scalar.committed());
        }
    }
}
