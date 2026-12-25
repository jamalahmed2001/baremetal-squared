//! Scoped descriptor-heap batch writer that borrows `heap.dense` once across consecutive
//! `quick_run_prefix` writes and flushes residency dirty state, entry-write counts, and
//! frame-time metrics once on drop (or rare overflow flush).
use super::*;

/// Scoped descriptor-heap writer that holds a single mutable borrow of `heap.dense` across
/// consecutive descriptor/buffer writes and defers `capture_dense_metrics`, `finish_dense_change`,
/// `entry_writes`, and `frame_time::count` updates to drop (or rare overflow flush).
pub struct HeapWriteBatch<'a> {
    metal: &'a Metal,
    heap: &'a Heap,
    dense: Option<std::cell::RefMut<'a, crate::dense::Dense<DenseAlloc, TextureObject>>>,
    base: *mut [u64; 3],
    guest_active: bool,
    trace_mirrors: bool,
    agg: crate::dense::Change,
    any_ro: bool,
    any_dense_change: bool,
    entry_writes: u64,
    buffer_fast: u64,
    buffer_retained: u64,
    mirror_buffer: u64,
    mirror_null: u64,
    mirror_typed: u64,
    mirror_image: u64,
    mirror_sampler: u64,
}

/// Resolves `DenseAlloc::is_texture` from `Descriptor::kind` and `HeapRef` without Objective-C
/// `respondsToSelector:` msgSend for buffers, typed buffers, nulls, and standalone textures.
/// Only `Metric::MirrorImage` with an attached view (`r.1.is_some()`) can be either a child
/// texture view (`r.0` is the root parent `MTLTexture`) or a buffer-backed texture (`r.0` is
/// the backing `MTLBuffer`).
#[inline]
fn descriptor_is_texture(kind: Metric, r: &HeapRef) -> bool {
    match kind {
        Metric::MirrorBuffer
        | Metric::MirrorTyped
        | Metric::MirrorNull
        | Metric::MirrorSampler => false,
        Metric::MirrorImage if r.1.is_none() => true,
        _ => objc2_foundation::NSObjectProtocol::respondsToSelector(
            &*r.0,
            objc2::sel!(textureType),
        ),
    }
}

impl HeapWriteBatch<'_> {
    #[inline]
    fn record_kind(&mut self, kind: Metric) {
        match kind {
            Metric::MirrorBuffer => self.mirror_buffer += 1,
            Metric::MirrorNull => self.mirror_null += 1,
            Metric::MirrorTyped => self.mirror_typed += 1,
            Metric::MirrorImage => self.mirror_image += 1,
            Metric::MirrorSampler => self.mirror_sampler += 1,
            other => frame_time::count(other, 1),
        }
    }

    #[inline]
    fn merge_change(&mut self, change: crate::dense::Change) {
        self.agg.added |= change.added;
        self.agg.retired |= change.retired;
        self.agg.needs_add |= change.needs_add;
        self.agg.was_committed |= change.was_committed;
        self.agg.retired_dead |= change.retired_dead;
    }

    #[cold]
    #[inline(never)]
    fn flush_overflow(&mut self, metrics: DenseMetrics) {
        let agg = std::mem::take(&mut self.agg);
        let any_ro = std::mem::take(&mut self.any_ro);
        self.any_dense_change = false;
        drop(self.dense.take());
        self.heap.finish_dense_change(self.metal, agg, any_ro, metrics);
        self.dense = self.heap.dense.as_ref().map(|d| d.borrow_mut());
    }

    #[inline]
    pub fn write_descriptor(&mut self, index: usize, entry: &Descriptor) {
        if self.dense.is_none() {
            self.metal.write_descriptor(self.heap, index, entry);
            return;
        }
        assert!(index < self.heap.count, "descriptor index {index} out of {}", self.heap.count);
        if self.guest_active {
            self.heap.guest.clear_active(index);
        }
        // SAFETY: index is inside the coherent shared heap buffer.
        let slot_ptr = unsafe { self.base.add(index) };
        let keep = entry.keep.as_ref();
        let new_id = keep.map(|r| (&*r.0 as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize);
        let read_only = keep.is_some() && !entry.can_write;
        let new_view = keep.and_then(|r| r.1.as_ref());
        let (change, ro_changed, needs_change, metrics) = {
            let dense = self.dense.as_mut().expect("dense checked");
            // `HeapWriteBatch` callers already verified the guest record changed (or is being
            // promoted): blind-write avoids a 24-byte coherent GPU-shared read per slot.
            let (change, ro_changed, view_changed, _) = dense.write_entry_blind(
                index,
                new_id,
                new_view.map(crate::dense::ViewKey::view_key),
                || {
                    // SAFETY: live slot inside coherent shared heap, exclusive to this submit turn.
                    unsafe { slot_ptr.write(entry.words); }
                },
                || {
                    let r = keep.expect("key present");
                    let is_texture = descriptor_is_texture(entry.kind, r);
                    DenseAlloc { res: r.0.clone(), alive: r.2.clone(), is_texture }
                },
                || new_view.expect("view key present").clone(),
                read_only,
            );
            let needs_change = view_changed
                || change.added
                || change.retired
                || change.needs_add
                || change.was_committed
                || change.retired_dead;
            let overflow = needs_change
                && self.heap.set.is_some()
                && (dense.retired_views() > RETIRED_OBJECTS
                    || dense.retired() > RETIRED_OBJECTS)
                && self.heap.needs_dense_flush(self.heap.capture_dense_metrics(dense));
            let metrics = overflow.then(|| self.heap.capture_dense_metrics(dense));
            (change, ro_changed, needs_change, metrics)
        };
        self.entry_writes += 1;
        if self.trace_mirrors {
            self.record_kind(entry.kind);
        }
        self.any_ro |= ro_changed;
        if needs_change {
            self.merge_change(change);
            self.any_dense_change = true;
            if let Some(metrics) = metrics {
                self.flush_overflow(metrics);
            }
        }
    }

    #[inline]
    pub fn write_buffer_words(&mut self, index: usize, buffer: &Buffer, words: [u64; 3], size: u32) {
        if self.dense.is_none() {
            self.metal.write_buffer_words(self.heap, index, buffer, words, size);
            return;
        }
        debug_assert_eq!(self.heap.kind, HeapKind::Resource);
        assert!(index < self.heap.count, "descriptor index {index} out of {}", self.heap.count);
        if self.guest_active {
            self.heap.guest.clear_active(index);
        }
        let allocation: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*buffer.buf);
        let id = (allocation as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize;
        // SAFETY: the slot is in bounds of coherent shared memory; the title excludes writes during use.
        let p = unsafe { self.base.add(index) };
        let mut made = false;
        let (change, ro_changed, needs_change, same_raw, metrics) = {
            let dense = self.dense.as_mut().expect("dense checked");
            let (change, ro_changed, view_changed, same_slot) = dense.write_entry_blind(
                index,
                Some(id),
                None,
                || {
                    // SAFETY: slot is in bounds and owned by this submit turn.
                    unsafe { p.write(words); }
                },
                || {
                    made = true;
                    DenseAlloc {
                        res: allocation.retain(),
                        alive: buffer.alive.clone(),
                        is_texture: false,
                    }
                },
                || unreachable!("raw buffer has no view"),
                false,
            );
            let needs_change = view_changed
                || change.added
                || change.retired
                || change.needs_add
                || change.was_committed
                || change.retired_dead;
            let overflow = needs_change
                && self.heap.set.is_some()
                && (dense.retired_views() > RETIRED_OBJECTS
                    || dense.retired() > RETIRED_OBJECTS)
                && self.heap.needs_dense_flush(self.heap.capture_dense_metrics(dense));
            let metrics = overflow.then(|| self.heap.capture_dense_metrics(dense));
            (change, ro_changed, needs_change, same_slot && !ro_changed, metrics)
        };
        self.entry_writes += 1;
        if self.trace_mirrors {
            if size == 0 {
                self.mirror_null += 1;
            } else {
                self.mirror_buffer += 1;
            }
            if same_raw {
                self.buffer_fast += 1;
            } else if !made {
                self.buffer_retained += 1;
            }
        }
        self.any_ro |= ro_changed;
        if needs_change {
            self.merge_change(change);
            self.any_dense_change = true;
            if let Some(metrics) = metrics {
                self.flush_overflow(metrics);
            }
        }
    }

    #[inline]
    pub fn write_buffer(&mut self, index: usize, buffer: &Buffer, ptr: *const u8, size: u32) {
        let words = [self.metal.gpu_address(buffer, ptr), 0, u64::from(size)];
        self.write_buffer_words(index, buffer, words, size);
    }
}

impl Drop for HeapWriteBatch<'_> {
    fn drop(&mut self) {
        if self.entry_writes != 0 {
            let n = self.entry_writes;
            self.metal.count(|c| c.entry_writes += n);
        }
        if self.trace_mirrors {
            if self.buffer_fast != 0 { frame_time::count(Metric::BufferFast, self.buffer_fast); }
            if self.buffer_retained != 0 { frame_time::count(Metric::BufferRetained, self.buffer_retained); }
            if self.mirror_buffer != 0 { frame_time::count(Metric::MirrorBuffer, self.mirror_buffer); }
            if self.mirror_null != 0 { frame_time::count(Metric::MirrorNull, self.mirror_null); }
            if self.mirror_typed != 0 { frame_time::count(Metric::MirrorTyped, self.mirror_typed); }
            if self.mirror_image != 0 { frame_time::count(Metric::MirrorImage, self.mirror_image); }
            if self.mirror_sampler != 0 { frame_time::count(Metric::MirrorSampler, self.mirror_sampler); }
        }
        if let Some(dense) = self.dense.take() {
            if self.any_dense_change {
                let metrics = self.heap.capture_dense_metrics(&dense);
                drop(dense);
                self.heap.finish_dense_change(self.metal, self.agg, self.any_ro, metrics);
            } else {
                drop(dense);
                if self.any_ro {
                    self.heap.slices_dirty.set(true);
                }
            }
        }
    }
}

impl Metal {
    /// Opens a batched heap writer that borrows `heap.dense` once across consecutive
    /// `write_descriptor` / `write_buffer_words` calls and flushes residency dirty state,
    /// entry-write counts, and frame-time metrics once on drop.
    #[inline]
    pub fn begin_heap_writes<'a>(&'a self, heap: &'a Heap) -> HeapWriteBatch<'a> {
        let dense = heap.dense.as_ref().filter(|_| heap.fast_buffers).map(|d| d.borrow_mut());
        HeapWriteBatch {
            metal: self,
            heap,
            dense,
            base: heap.contents_ptr(),
            guest_active: heap.guest.has_active(),
            trace_mirrors: heap.trace_mirrors,
            agg: crate::dense::Change::default(),
            any_ro: false,
            any_dense_change: false,
            entry_writes: 0,
            buffer_fast: 0,
            buffer_retained: 0,
            mirror_buffer: 0,
            mirror_null: 0,
            mirror_typed: 0,
            mirror_image: 0,
            mirror_sampler: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_write_batch_matches_single_writes_and_flushes_residency() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 8).unwrap();
        let Some(set) = &heap.set else { return };

        let mut raw1 = vec![0u8; 4096];
        let mut raw2 = vec![0u8; 4096];
        let b1 = m.wrap_title_memory(raw1.as_mut_ptr(), raw1.len()).unwrap();
        let b2 = m.wrap_title_memory(raw2.as_mut_ptr(), raw2.len()).unwrap();
        let t1 = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 32, 32)).unwrap();

        // Capture a texture descriptor from slot 7, then replay via HeapWriteBatch.
        m.write_texture(&heap, 7, &t1, 0.0);
        let desc_t1 = heap.capture_descriptor(7);

        let w1 = [m.gpu_address(&b1, raw1.as_ptr()), 0, 256];
        let w2 = [m.gpu_address(&b2, raw2.as_ptr()), 0, 128];
        {
            let mut batch = m.begin_heap_writes(&heap);
            batch.write_buffer_words(0, &b1, w1, 256);
            batch.write_buffer_words(1, &b2, w2, 128);
            batch.write_descriptor(2, &desc_t1);
            // Same-slot rewrite with identical words hits the fast-same path cleanly.
            batch.write_buffer_words(0, &b1, w1, 256);
            batch.write_descriptor(2, &desc_t1);
        }

        assert_eq!(heap.argument_words(0), w1);
        assert_eq!(heap.argument_words(1), w2);
        assert_eq!(heap.argument_words(2), desc_t1.words);

        let mut attached = Vec::new();
        m.use_heap_cb(&heap, &mut attached, |_| {});
        assert!(set.containsAllocation(ProtocolObject::from_ref(&*b1.buf)));
        assert!(set.containsAllocation(ProtocolObject::from_ref(&*b2.buf)));
        assert!(set.containsAllocation(ProtocolObject::from_ref(&*t1.tex)));
    }

    #[test]
    fn descriptor_is_texture_matches_selector_across_buffers_typed_standalone_and_views() {
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 8).unwrap();
        let (buf, ptr) = m.host_buffer(65536).unwrap();
        let tex = m
            .create_texture(&TextureDesc {
                dim: TexDim::D2Array,
                depth_or_layers: 2,
                mips: 2,
                ..TextureDesc::d2(Format::Rgba8Unorm, 32, 32)
            })
            .unwrap();
        let child = m
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (1, 1),
                    slices: (1, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let align = m.linear_alignment(Format::Rgba8Unorm).max(256);
        let buf_tex = m
            .create_texture_over_memory(
                &buf,
                ptr,
                &TextureDesc::d2(Format::Rgba8Unorm, 32, 32),
                align,
            )
            .unwrap();

        m.write_buffer(&heap, 0, &buf, ptr, 1024);
        m.write_typed_buffer(&heap, 1, &buf, ptr, 1024, Format::Rgba32Uint, true);
        m.write_texture(&heap, 2, &tex, 0.0);
        m.write_texture(&heap, 3, &child, 0.0);
        m.write_texture(&heap, 4, &buf_tex, 0.0);

        for (slot, expected) in [(0, false), (1, false), (2, true), (3, true), (4, false)] {
            let desc = heap.capture_descriptor(slot);
            let keep = desc.keep.as_ref().expect("slot keeps allocation");
            let selector = objc2_foundation::NSObjectProtocol::respondsToSelector(
                &*keep.0,
                objc2::sel!(textureType),
            );
            assert_eq!(descriptor_is_texture(desc.kind, keep), expected, "slot {slot}");
            assert_eq!(descriptor_is_texture(desc.kind, keep), selector, "selector parity slot {slot}");
        }

        // Replay all 5 descriptors into a fresh heap via HeapWriteBatch and verify dense is_texture.
        let dst = m.create_heap(HeapKind::Resource, 8).unwrap();
        let descs: Vec<Descriptor> = (0..5).map(|i| heap.capture_descriptor(i)).collect();
        {
            let mut batch = m.begin_heap_writes(&dst);
            for (i, d) in descs.iter().enumerate() {
                batch.write_descriptor(i, d);
            }
            // Overwrite slot 2 (texture) with raw buffer words, then switch slot 0 -> slot 2 words.
            let w = [m.gpu_address(&buf, ptr), 0, 512];
            batch.write_buffer_words(2, &buf, w, 512);
            batch.write_descriptor(2, &descs[2]);
        }
        let dense = dst.dense.as_ref().expect("dense").borrow();
        for (slot, expected) in [(0, false), (1, false), (2, true), (3, true), (4, false)] {
            assert_eq!(dst.argument_words(slot), descs[slot].words);
            let (_, alloc, _) = dense.get(slot).expect("dense slot populated");
            assert_eq!(alloc.is_texture, expected, "replayed dense is_texture slot {slot}");
        }
    }
}
