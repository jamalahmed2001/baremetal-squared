//! Content-addressed mirrors. Only successful decoding publishes an entry; replay retains the
//! backend allocation and reproduces the host's auxiliary tables and lifetime tracking too.
use super::*;
use baremetal_backend::resources::Pass;

pub(super) use super::super::command_verify::PrepMode;
pub use baremetal_backend::guest_descriptor::{
    GuestCompactJob, GuestFeedback, GuestJob, GpuDescFeedback, GpuDescSlots, PoolMapEntry,
};

/// Native descriptor snapshots, kept here so the platform-neutral backend API need not change.
/// A snapshot owns everything needed to replay the entry after its original slot is overwritten.
pub trait DescriptorBackend: GraphicsBackend {
    type Descriptor: Clone;
    /// Collects completed feedback before the host stages this submission's slots.
    fn take_guest_feedback(&self, _heap: &Self::Heap) -> GuestFeedback {
        GuestFeedback::default()
    }

    /// Queues translation for the next submission and returns any immediate CPU fallbacks.
    fn translate_guest(&self, _heap: &Self::Heap, job: &GuestJob<'_, Self::Buffer>) -> Vec<u32> {
        job.entries.iter().map(|entry| entry.index).collect()
    }

    /// Queues compact translation for validated GPU-owned slots. Returns `None` when the backend
    /// only supports the full [`GuestJob`] path.
    fn translate_guest_compact(
        &self,
        _heap: &Self::Heap,
        _job: &GuestCompactJob<'_, Self::Buffer>,
    ) -> Option<Vec<u32>> {
        None
    }

    /// Releases backend ownership of overwritten slots without clearing argument words.
    fn release_entries(&self, heap: &Self::Heap, indices: &[usize]) {
        for &index in indices {
            self.clear_entry(heap, index);
        }
    }

    /// Opt-in GPU remirror of inline-CBV / null / foreign title slots (`BAREMETAL_GPU_DESC_TRANSLATE`).
    /// `raw_byte_offset` is heap.start's byte offset inside `raw_records`. Default: unsupported.
    fn gpu_translate_descriptors(
        &self,
        _heap: &Self::Heap,
        _raw_records: &Self::Buffer,
        _raw_byte_offset: u64,
        _slots: GpuDescSlots<'_>,
        _pool_map: &[PoolMapEntry],
        _fallback_mask: &mut [u8],
        _verify: bool,
        _cpu_words: Option<&[[u64; 3]]>,
    ) -> bool {
        false
    }

    fn take_gpu_desc_feedback(&self) -> GpuDescFeedback {
        GpuDescFeedback::default()
    }

    /// Raw argument words, where the backend exposes the descriptor layout used by batch check.
    fn argument_words(&self, _heap: &Self::Heap, _index: usize) -> Option<[u64; 3]> {
        None
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor;
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor);
    fn descriptor_with_words(&self, entry: &Self::Descriptor, words: [u64; 3]) -> Self::Descriptor;
    /// Words a captured / shadow descriptor would write (for inplace =check).
    fn descriptor_words(&self, entry: &Self::Descriptor) -> [u64; 3];
    /// Keep compute DXIL for a later `BAREMETAL_FRAME_CAPTURE` window (default: no-op).
    fn note_frame_capture_compute(&self, _pso: &Self::Pipeline, _name: &str, _dxil: &[u8]) {}
    /// Dump resource blobs + meta for offline replay while the capture window is open.
    fn record_frame_capture(&self, passes: &[Pass<'_, Self>], waits: usize, signals: usize) {
        crate::native::frame_capture::record_submission(passes, waits, signals);
    }
}

#[cfg(target_os = "macos")]
impl DescriptorBackend for baremetal_metal::metal::Metal {
    type Descriptor = baremetal_metal::gfx::Descriptor;
    fn argument_words(&self, heap: &Self::Heap, index: usize) -> Option<[u64; 3]> {
        Some(heap.argument_words(index))
    }
    fn take_guest_feedback(&self, heap: &Self::Heap) -> GuestFeedback {
        baremetal_metal::metal::Metal::take_guest_feedback(self, heap)
    }
    fn translate_guest(&self, heap: &Self::Heap, job: &GuestJob<'_, Self::Buffer>) -> Vec<u32> {
        baremetal_metal::metal::Metal::translate_guest(self, heap, job)
    }
    fn translate_guest_compact(
        &self,
        heap: &Self::Heap,
        job: &GuestCompactJob<'_, Self::Buffer>,
    ) -> Option<Vec<u32>> {
        Some(baremetal_metal::metal::Metal::translate_guest_compact(self, heap, job))
    }
    fn release_entries(&self, heap: &Self::Heap, indices: &[usize]) {
        baremetal_metal::metal::Metal::release_entries(self, heap, indices);
    }
    fn gpu_translate_descriptors(
        &self,
        heap: &Self::Heap,
        raw_records: &Self::Buffer,
        raw_byte_offset: u64,
        slots: GpuDescSlots<'_>,
        pool_map: &[PoolMapEntry],
        fallback_mask: &mut [u8],
        verify: bool,
        cpu_words: Option<&[[u64; 3]]>,
    ) -> bool {
        // Distinct inherent name: trait method and `Metal::gpu_translate_descriptors` share a name.
        self.gpu_translate_descriptors_inner(
            heap,
            raw_records,
            raw_byte_offset,
            slots,
            pool_map,
            fallback_mask,
            verify,
            cpu_words,
        )
    }
    fn take_gpu_desc_feedback(&self) -> GpuDescFeedback {
        baremetal_metal::metal::Metal::take_gpu_desc_feedback(self)
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor {
        heap.capture_descriptor(index)
    }
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor) {
        self.write_descriptor(heap, index, entry);
    }
    fn descriptor_with_words(&self, entry: &Self::Descriptor, words: [u64; 3]) -> Self::Descriptor {
        entry.with_words(words)
    }
    fn descriptor_words(&self, entry: &Self::Descriptor) -> [u64; 3] {
        entry.words()
    }
    fn note_frame_capture_compute(&self, pso: &Self::Pipeline, name: &str, dxil: &[u8]) {
        baremetal_metal::frame_replay::note_compute_dxil(pso, name, dxil);
    }
    fn record_frame_capture(&self, passes: &[Pass<'_, Self>], waits: usize, signals: usize) {
        crate::native::frame_capture::record_submission_metal(self, passes, waits, signals);
    }
}

pub(super) const CACHE_LIMIT: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(super) enum Miss { Cold, Evicted, Stale, Uncacheable, Disabled }

#[cfg(target_os = "macos")]
impl Miss {
    pub(super) fn metric(self) -> Metric {
        match self {
            Miss::Cold => Metric::MissCold, Miss::Evicted => Metric::MissEvicted,
            Miss::Stale => Metric::MissStale, Miss::Uncacheable => Metric::MissUncacheable,
            Miss::Disabled => Metric::MissDisabled,
        }
    }
}

/// Count on every exit, including failed resolution; a successful direct buffer can select
/// bypass after resolution reveals that it needed neither a span nor an alias validation.
pub(super) struct MissCounter {
    pub reason: Cell<Miss>,
    #[cfg(target_os = "macos")]
    kind: Option<Metric>,
}
impl Drop for MissCounter {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(kind) = self.kind {
            frame_time::count(self.reason.get().metric(), 1);
            frame_time::count(kind, 1);
        }
    }
}

pub(super) struct CachedMirror<E> {
    pub(super) stamp: Rc<MirrorStamp>,
    pub(super) kind: HeapKind,
    pub(super) entry: E,
    pub(super) typed: Option<(E, bool)>,
    pub(super) pending: (bool, bool),
    pub(super) span: Option<SpanRef>,
    pub(super) title: Option<super::super::list::TitleView>,
    pub(super) image: Option<usize>,
    pub(super) twin_uav: Option<usize>,
    pub(super) twin_srv: Option<usize>,
    pub(super) depth_srv: Option<usize>,
    pub(super) stride: u32,
    /// The image metadata word (`descriptors::image_word`).
    pub(super) image_word: u32,
    pub(super) address: [u32; 8],
}

impl<E> CachedMirror<E> {
    pub(super) fn current_memory(&self, memory: u64) -> bool {
        self.stamp.fixed_null() || self.stamp.memory_free() || self.stamp.memory.get() == memory
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// A successful quick write clears this state and publishes its stamp last. General mirrors
    /// remove or replace the stamp before installing any of it. Promotion needs a pending bit,
    /// which a quick buffer never sets. The stamp stays valid for cleanup across record changes.
    #[inline]
    pub(super) fn skip_quick_buffer_cleanup(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        if self.quick_buffer_cleanup == PrepMode::Off
            || !heap.mirrored.borrow().get(&index).is_some_and(|s| s.quick_buffer())
        {
            return false;
        }
        if self.quick_buffer_cleanup == PrepMode::On {
            return true;
        }
        #[cfg(target_os = "macos")]
        {
            frame_time::count(Metric::QuickBufferCleanupCompared, 1);
            if !Self::quick_buffer_metadata_empty(heap, index) {
                frame_time::count(Metric::QuickBufferCleanupMismatch, 1);
            }
        }
        false
    }

    #[cfg(any(target_os = "macos", test))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn quick_buffer_metadata_empty(heap: &NativeHeap<B>, index: usize) -> bool {
        !heap.spanned.borrow().contains_key(&index)
            && !heap.unmapped.borrow().contains_key(&index)
            && !heap.shows_own_at(index)
            && !heap.twin_uavs.borrow().contains_key(&index)
            && !heap.twin_srvs.borrow().contains_key(&index)
            && !heap.depth_srvs.borrow().contains_key(&index)
            && !heap.typed_pending.borrow().has_slot_metadata(index)
            && heap.shown(index).is_none()
    }

    #[inline]
    pub(super) fn pool_mapping_signature(&self, mapping: &Mapping, generation: u64) -> Option<u64> {
        if !self.follow_pool_views {
            return None;
        }
        if self.pool_map_signature == PrepMode::On {
            return Some(PoolTable::single_mapping_signature(mapping));
        }
        let old = self.memory.signature(mapping.at, mapping.len);
        if self.pool_map_signature == PrepMode::Verify && generation == self.memory.generation() {
            #[cfg(target_os = "macos")]
            {
                frame_time::count(Metric::PoolMapSignatureCompared, 1);
                if old != Some(PoolTable::single_mapping_signature(mapping)) {
                    frame_time::count(Metric::PoolMapSignatureMismatch, 1);
                }
            }
        }
        old
    }

    /// Eviction/release must let cached allocations go too, even if the record is never read
    /// again. Multi-resource stamps use the global epoch and cannot outlive any release.
    pub(super) fn forget_cached_resource(&self, key: usize) {
        self.mirror_cache.borrow_mut().retain(|record, c| {
            let keep = c.stamp.fixed_null() || c.stamp.resources().is_some_and(|(r, _)| r != key);
            self.note_cache_removal(*record, keep);
            keep
        });
    }

    pub(super) fn forget_stale_spans(&self) {
        let spans = self.spans.borrow();
        self.mirror_cache.borrow_mut().retain(|record, c| {
            let keep = !c.span.is_some_and(|(key, version)| {
                spans.get(&key).is_none_or(|s| s.version != version)
            });
            self.note_cache_removal(*record, keep);
            keep
        });
    }

    pub(super) fn cached_mirror(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        promote_typed: bool,
    ) -> Result<(), Miss> {
        if !self.cache_mirrors { return Err(Miss::Disabled); }
        let mut cache = self.mirror_cache.borrow_mut();
        let Some(c) = cache.get_mut(&record) else {
            return Err(self.mirror_misses.borrow().get(&record).copied().unwrap_or(Miss::Cold));
        };
        if c.kind != heap.kind || !self.stamp_current(&c.stamp, memory, epoch)
            || c.span.is_some_and(|(key, version)| self.spans.borrow().get(&key).is_none_or(|s| s.version != version))
        {
            self.note_cache_removal(record, false);
            cache.remove(&record);
            return Err(Miss::Stale);
        }
        self.observe_cache_record(record);
        let direct_typed = if promote_typed && let Some((entry, typed)) = &c.typed {
            self.backend.write_descriptor(&heap.heap, index, entry);
            self.typed_views.set(self.typed_views.get() + u64::from(*typed));
            true
        } else {
            self.backend.write_descriptor(&heap.heap, index, &c.entry);
            false
        };
        heap.note_non_null_written(index);
        if let Some(pages) = &*heap.addresses.borrow() {
            pages.write_at(8 * index, &c.address);
        }
        if let Some(pages) = &*heap.strides.borrow() {
            Self::write_stride_words(pages, index, c.stride, c.image_word);
        }
        if let Some(span) = c.span { heap.spanned.borrow_mut().insert(index, span); }
        if let Some(title) = c.title {
            heap.title_views.borrow_mut().insert(index, title);
        } else {
            let mut title = heap.title_views.borrow_mut();
            if !title.is_empty() { title.remove(&index); }
        }
        if let Some(key) = c.twin_uav { heap.twin_uavs.borrow_mut().insert(index, key); }
        if let Some(key) = c.twin_srv { heap.twin_srvs.borrow_mut().insert(index, key); }
        if let Some(key) = c.depth_srv { heap.depth_srvs.borrow_mut().insert(index, key); }
        heap.shows(index, c.image);
        {
            let mut tp = heap.typed_pending.borrow_mut();
            if !direct_typed && (c.pending.0 || c.pending.1) {
                tp.set(index, c.pending.0, c.pending.1);
            } else if tp.has_slot_metadata(index) {
                tp.set(index, false, false);
            }
        }
        heap.mark_mirrored(index, (*c.stamp).clone());
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::MirrorCached, 1); }
        Ok(())
    }

    pub(super) fn cache_mirror(&self, heap: &NativeHeap<B>, index: usize, stamp: &Rc<MirrorStamp>, view: &crate::descriptor::View) {
        if !self.cache_mirrors { return; }
        self.observe_cache_record(stamp.record);
        let pending = heap.typed_pending.borrow();
        let c = CachedMirror {
            stamp: stamp.clone(),
            kind: heap.kind,
            entry: self.backend.capture_descriptor(&heap.heap, index),
            typed: None,
            pending: (pending.contains(index), pending.is_explicit(index)),
            span: heap.spanned.borrow().get(&index).copied(),
            title: heap.title_views.borrow().get(&index).copied(),
            image: heap.shown(index),
            twin_uav: heap.twin_uavs.borrow().get(&index).copied(),
            twin_srv: heap.twin_srvs.borrow().get(&index).copied(),
            depth_srv: heap.depth_srvs.borrow().get(&index).copied(),
            stride: self.stride_word(Some(view)),
            image_word: self.image_word(view),
            address: self.address_words(Some(view)),
        };
        let mut cache = self.mirror_cache.borrow_mut();
        // A fixed bound on retained allocations as well as CPU metadata. Resetting on overflow
        // avoids a second hash lookup / LRU mutation on every hit.
        if cache.len() >= self.mirror_cache_limit {
            #[cfg(target_os = "macos")]
            if self.trace_mirrors {
                frame_time::count(Metric::CacheEvictions, cache.len() as u64);
                self.mirror_misses.borrow_mut().extend(cache.keys().map(|r| (*r, Miss::Evicted)));
            }
            cache.clear();
        }
        self.mirror_misses.borrow_mut().remove(&stamp.record);
        cache.insert(stamp.record, c);
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::maximum(Metric::CacheEntriesMax, cache.len() as u64); }
    }

    pub(super) fn observe_cache_record(&self, record: [u8; 12]) {
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            let frame = crate::frame::current();
            let mut working = self.cache_working.borrow_mut();
            if working.0 != frame { working.0 = frame; working.1.clear(); }
            if working.1.insert(record) { frame_time::count(Metric::CacheWorking, 1); }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = record;
    }

    pub(super) fn note_cache_removal(&self, record: [u8; 12], keep: bool) {
        #[cfg(target_os = "macos")]
        if !keep && self.trace_mirrors { self.mirror_misses.borrow_mut().insert(record, Miss::Stale); }
        #[cfg(not(target_os = "macos"))]
        let _ = (record, keep);
    }

    pub(super) fn miss_counter(&self, reason: Miss, decoded: Option<&Decoded>, view: Option<&crate::descriptor::View>, nothing: Nothing) -> MissCounter {
        #[cfg(target_os = "macos")]
        let kind = self.trace_mirrors.then(|| match decoded {
            Some(Decoded::Buffer { addr: 0, .. }) => Metric::MissNull,
            Some(Decoded::Buffer { .. }) if matches!(view, Some(crate::descriptor::View::Constant(..))) => Metric::MissConstant,
            Some(Decoded::Buffer { .. }) if view.is_some_and(|v| typed_buffer(v, &self.resources.borrow()).is_some()) => Metric::MissTyped,
            Some(Decoded::Buffer { .. }) => Metric::MissBuffer,
            Some(Decoded::Image { .. }) => Metric::MissImage,
            Some(Decoded::Sampler { .. }) => Metric::MissSampler,
            None => nothing.metric(),
        });
        #[cfg(not(target_os = "macos"))]
        let _ = (view, nothing);
        MissCounter {
            reason: Cell::new(if reason == Miss::Cold && decoded.is_none() { Miss::Uncacheable } else { reason }),
            #[cfg(target_os = "macos")]
            kind,
        }
    }

    #[allow(dead_code)] // single-shot wrapper; materialize hoists via cached_typed_with
    pub(super) fn cached_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> bool {
        if !self.cache_mirrors { return false; }
        // Shared borrow: stamp_current only mutates Cell fields inside the Rc stamp.
        let cache = self.mirror_cache.borrow();
        self.cached_typed_with(&cache, heap, index, record, memory, epoch)
    }

    /// [`Self::cached_typed`] with the mirror cache already borrowed across a table's typed slots.
    pub(super) fn cached_typed_with(
        &self,
        cache: &baremetal_core::fast_hash::FxHashMap<[u8; 12], CachedMirror<B::Descriptor>>,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
    ) -> bool {
        let Some(c) = cache.get(&record) else { return false };
        if !self.stamp_current(&c.stamp, memory, epoch) { return false; }
        let Some((entry, typed)) = &c.typed else { return false };
        self.backend.write_descriptor(&heap.heap, index, entry);
        self.typed_views.set(self.typed_views.get() + u64::from(*typed));
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::MirrorCached, 1); }
        true
    }

    pub(super) fn cache_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], typed: bool) {
        if self.cache_mirrors && let Some(c) = self.mirror_cache.borrow_mut().get_mut(&record) {
            c.typed = Some((self.backend.capture_descriptor(&heap.heap, index), typed));
        }
    }
}
