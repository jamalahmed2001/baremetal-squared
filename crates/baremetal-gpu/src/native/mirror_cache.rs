//! Content-addressed mirrors. Only successful decoding publishes an entry; replay retains the
//! backend allocation and reproduces the host's auxiliary tables and lifetime tracking too.
use super::*;
use baremetal_backend::resources::Pass;

/// Native descriptor snapshots, kept here so the platform-neutral backend API need not change.
/// A snapshot owns everything needed to replay the entry after its original slot is overwritten.
pub trait DescriptorBackend: GraphicsBackend {
    type Descriptor;
    /// Raw argument words, where the backend exposes the descriptor layout used by batch check.
    fn argument_words(&self, _heap: &Self::Heap, _index: usize) -> Option<[u64; 3]> {
        None
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor;
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor);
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
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor {
        heap.capture_descriptor(index)
    }
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor) {
        self.write_descriptor(heap, index, entry);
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
    stamp: Rc<MirrorStamp>,
    kind: HeapKind,
    entry: E,
    typed: Option<(E, bool)>,
    pending: (bool, bool),
    span: Option<SpanRef>,
    title: Option<super::super::list::TitleView>,
    image: Option<usize>,
    twin_uav: Option<usize>,
    twin_srv: Option<usize>,
    depth_srv: Option<usize>,
    stride: u32,
    /// The image metadata word (`descriptors::image_word`).
    image_word: u32,
    address: [u32; 8],
    /// Kept across a pool-table change ([`Self::restamp`]) with a followed range: the signature
    /// of the mappings under it is taken again before the next replay, since a mapping cut
    /// beside the view changes it though the view's own pages did not move.
    resign: bool,
}

/// `BAREMETAL_MIRROR_CACHE_KEEP` (#537, an experiment): whether a change of the pool table keeps
/// the snapshots it cannot have touched ([`NativeHost::drop_moved_snapshots`]).
pub(super) fn keep_untouched() -> bool {
    let on = baremetal_core::switches::MIRROR_CACHE_KEEP.on();
    if on {
        tracing::info!("the mirror cache keeps the snapshots a pool-table change cannot have touched (BAREMETAL_MIRROR_CACHE_KEEP)");
    }
    on
}

impl<E> CachedMirror<E> {
    pub(super) fn current_memory(&self, memory: u64) -> bool {
        self.stamp.fixed_null || self.stamp.memory == memory
    }

    /// Whether no change of the pool table over `changed` (title ranges, merged and sorted, as
    /// [`super::super::memory::PoolTable::changed_since`] gives them) can have changed what the
    /// record decodes to (#537). Only two kinds are judged, the rest count as touched:
    /// - a buffer view over title memory in one pool run or a wrap (its followed range is kept
    ///   with the snapshot): untouched when no changed range reaches the view's range, rounded
    ///   out to the title's 64 KiB pages as [`NativeHost::refresh_spans`] rounds;
    /// - a view of one registered texture: its decode reads the texture the host registered
    ///   under the view's resource and never the pool table, and the stamp's resource version
    ///   says when that registration changes.
    ///
    /// A view through a span, a null view left for a gap, and a view that names no single
    /// resource are not judged.
    fn untouched(&self, changed: &[(usize, usize)]) -> bool {
        if self.span.is_some() {
            return false;
        }
        match (self.title, self.image) {
            (Some((addr, len, Some(_))), _) => {
                const PAGE: u64 = 1 << 16;
                let start = (addr & !(PAGE - 1)) as usize;
                let end = (addr.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1)) as usize;
                let i = changed.partition_point(|&(_, changed_end)| changed_end <= start);
                changed.get(i).is_none_or(|&(changed_start, _)| changed_start >= end)
            }
            (None, Some(_)) => self.stamp.resources.is_some(),
            _ => false,
        }
    }

    /// The snapshot holds for pool-table generation `memory` too ([`Self::untouched`]).
    fn restamp(&mut self, memory: u64) {
        Rc::make_mut(&mut self.stamp).memory = memory;
        self.resign = self.title.is_some();
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// The pool table moved from generation `since` to `generation`: drops the snapshots made
    /// under an earlier generation, since a snapshot holds what its record decoded to under the
    /// pool table of its own. The steady world changes the table about twice a frame with no
    /// pool released, and dropping them all had the frame's working set (about 3,000 views)
    /// decoded again each time (#537). With `BAREMETAL_MIRROR_CACHE_KEEP` the ones the change
    /// cannot have touched stay, stamped with this generation ([`CachedMirror::untouched`]); the
    /// ranges that changed come from the pool table's log. All go as before when the log does
    /// not reach back to `since`, or while a released pool is still to be forgotten
    /// ([`Self::forget_released`] then drops what names its buffers).
    pub(super) fn drop_moved_snapshots(&self, since: u64, generation: u64) {
        let changed = (self.cache_keep && since < generation && !self.memory.released_pending())
            .then(|| self.memory.changed_since(since))
            .flatten();
        self.mirror_cache.borrow_mut().retain(|record, c| {
            let mut keep = c.current_memory(generation);
            // One whose resource was registered again since can never replay: it goes too, so
            // that it does not hold the old texture or buffer until its record comes round again.
            if !keep
                && let Some(changed) = &changed
                && c.untouched(changed)
                && c.stamp.resources.is_none_or(|(key, version)| self.resource_version(key) == version)
            {
                c.restamp(generation);
                keep = true;
            }
            self.note_cache_removal(*record, keep);
            keep
        });
    }

    /// Eviction/release must let cached allocations go too, even if the record is never read
    /// again. Multi-resource stamps use the global epoch and cannot outlive any release.
    pub(super) fn forget_cached_resource(&self, key: usize) {
        self.mirror_cache.borrow_mut().retain(|record, c| {
            let keep = c.stamp.fixed_null || c.stamp.resources.is_some_and(|(r, _)| r != key);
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

    pub(super) fn cached_mirror(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> Result<(), Miss> {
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
        if c.resign {
            // What a decode would note of the view now; no mapping under it: decode after all.
            if let Some((addr, len, _)) = c.title {
                let Some(signature) = self.alias_signature(addr, len) else {
                    self.note_cache_removal(record, false);
                    cache.remove(&record);
                    return Err(Miss::Stale);
                };
                c.title = Some((addr, len, Some(signature)));
            }
            c.resign = false;
        }
        self.observe_cache_record(record);
        self.backend.write_descriptor(&heap.heap, index, &c.entry);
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
        heap.typed_pending.borrow_mut().set(index, c.pending.0, c.pending.1);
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
            resign: false,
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

    fn observe_cache_record(&self, record: [u8; 12]) {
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

    pub(super) fn cached_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> bool {
        if !self.cache_mirrors { return false; }
        let mut cache = self.mirror_cache.borrow_mut();
        let Some(c) = cache.get_mut(&record) else { return false };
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
