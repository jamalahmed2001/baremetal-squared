//! Ordered table mirrors with heap state borrowed across consecutive quick entries.
use super::mirror_cache::PrepMode;
use super::*;

type Classified = (usize, [u8; 12], Quick);
pub(super) type Views = Vec<(usize, crate::descriptor::View)>;
type TableWords = ([u32; 8], u32);

pub(super) struct Switch {
    mode: PrepMode,
    differences: Cell<u64>,
}

impl Switch {
    pub(super) fn new(mode: PrepMode) -> Self {
        Self {
            mode,
            differences: Cell::new(0),
        }
    }

    pub(super) fn mode(&self, descriptor_trace: bool, silent: bool) -> PrepMode {
        // These traces inspect the old slot through the ordered mirror callback.
        // `silent` is hoisted by the remirror caller so DESC_SITES=off pays no OnceLock per table.
        if self.mode != PrepMode::Off && (descriptor_trace || silent) {
            PrepMode::Off
        } else {
            self.mode
        }
    }

    #[cfg(test)]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn differences(&self) -> u64 {
        self.differences.get()
    }
}

struct Buffer<Buf> {
    buf: Rc<Buf>,
    ptr: *const u8,
    sig: Option<u64>,
    words: Option<[u64; 3]>,
    pool_way: Option<usize>,
}

/// `(skip_views_typed_images, skip_title_remove)`: fresh or quick_buffer; title can linger on quick_buffer.
#[inline]
fn skip_slot_cleanup<T>(
    mirrored: &crate::native::entries::Entries<MirrorStamp>,
    pending: &crate::native::entries::Entries<T>,
    index: usize,
) -> (bool, bool) {
    match mirrored.get(&index) {
        Some(s) => (s.quick_buffer(), false),
        None => {
            let fresh = pending.is_empty() || !pending.contains_key(&index);
            (fresh, fresh)
        }
    }
}

/// Drop aux view metadata for `index` when present. Empty maps and absent slots skip the remove.
#[inline]
fn clear_aux_views(
    spanned: &mut crate::native::entries::Entries<SpanRef>,
    unmapped: &mut crate::native::entries::Entries<(u64, u64)>,
    own: &mut crate::native::list::OwnShown,
    uavs: &mut crate::native::entries::Entries<usize>,
    srvs: &mut crate::native::entries::Entries<usize>,
    depth: &mut crate::native::entries::Entries<usize>,
    index: usize,
) {
    if !spanned.is_empty() && spanned.contains_fast(index) {
        spanned.remove(&index);
    }
    if !unmapped.is_empty() && unmapped.contains_fast(index) {
        unmapped.remove(&index);
    }
    if !own.of.is_empty() && own.of.contains_fast(index) {
        own.of.remove(&index);
    }
    if !uavs.is_empty() && uavs.contains_fast(index) {
        uavs.remove(&index);
    }
    if !srvs.is_empty() && srvs.contains_fast(index) {
        srvs.remove(&index);
    }
    if !depth.is_empty() && depth.contains_fast(index) {
        depth.remove(&index);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn run_quick(
        &self,
        heap: &NativeHeap<B>,
        mut entries: &[Classified],
        views: &Views,
        deps: (u64, u64),
        mode: PrepMode,
        promote_typed: bool,
        gpu_handled: bool,
        mut ordered: impl FnMut(Classified),
    ) -> Option<usize> {
        // OnceLock switches are read once for the whole quick run, not per entry.
        let can_inline_cached = self.cache_mirrors
            && !self.keep_placed_srv
            && !super::super::inplace_entries::on()
            && !super::super::inplace_entries::checking();
        while let Some(&(_, first_record, kind)) = entries.first() {
            // Check mirror_cache before taking all 16 RefCell borrows in quick_run_prefix:
            // on ~12k/frame General misses (typed/cold/stale), avoiding an n=0 prefix entry saves ~2.2 ms/f.
            let enter = mode == PrepMode::On
                && (!matches!(kind, Quick::General)
                    || (can_inline_cached && self.mirror_cache.borrow().contains_key(&first_record)));
            if enter {
                let n = self.quick_run_prefix(
                    heap,
                    entries,
                    views,
                    deps,
                    promote_typed,
                    can_inline_cached,
                    gpu_handled,
                );
                if n != 0 && self.resources_epoch.get() != deps.1 {
                    return Some(entries[n - 1].0 + 1);
                }
                entries = &entries[n..];
            }
            let Some(&entry) = entries.first() else { break };
            let expected = (mode == PrepMode::Verify)
                .then(|| self.predict_quick(heap, entry, views, deps))
                .flatten();
            ordered(entry);
            if let Some((generation, expected)) = expected
                && generation == self.memory.generation()
            {
                self.compare_quick(heap, entry.0, expected);
            }
            if self.resources_epoch.get() != deps.1 {
                return Some(entry.0 + 1);
            }
            entries = &entries[1..];
        }
        None
    }

    fn quick_run_prefix(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        views: &Views,
        (memory, epoch): (u64, u64),
        promote_typed: bool,
        can_inline_cached: bool,
        gpu_handled: bool,
    ) -> usize {
        let (mut mirrored, mut pending) =
            (heap.mirrored.borrow_mut(), heap.pending_mirror.borrow_mut());
        let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
        let mut title = heap.title_views.borrow_mut();
        let (mut typed, mut images) = (heap.typed_pending.borrow_mut(), heap.images.borrow_mut());
        let (mut spanned, mut unmapped) = (heap.spanned.borrow_mut(), heap.unmapped.borrow_mut());
        let mut own = heap.own_buffers.borrow_mut();
        let (mut uavs, mut srvs, mut depth) = (
            heap.twin_uavs.borrow_mut(),
            heap.twin_srvs.borrow_mut(),
            heap.depth_srvs.borrow_mut(),
        );
        // One RefCell borrow for the whole prefix (~40k slots/frame otherwise).
        let mut null_slots = heap.null_slots.borrow_mut();
        let mut has_views = !(spanned.is_empty()
            && unmapped.is_empty()
            && own.of.is_empty()
            && uavs.is_empty()
            && srvs.is_empty()
            && depth.is_empty());
        let tables = |index, kind| {
            if addresses.is_some() || strides.is_some() {
                let (address, stride) = self.quick_table_words(index, kind, views);
                if let Some(pages) = &*addresses {
                    pages.write_at(8 * index, &address);
                }
                if let Some(pages) = &*strides {
                    Self::write_stride_words(pages, index, stride, 0);
                }
            }
        };
        let mut pool = self.last_pool.borrow_mut();
        let cache = (self.entry_mode.get() == EntryMode::On).then(|| self.entry_cache.borrow());
        // Hoisted: Null / ImageNull fall back to ordered when inplace publish is on.
        let inplace_wanted = super::super::inplace_entries::wanted();
        let snapshots = self.cache_mirrors.then(|| self.mirror_cache.borrow());
        let mut spans = None;
        let mut processed = 0;
        for &(index, record, kind) in entries {
            match kind {
                Quick::Buffer {
                    addr,
                    size,
                    key,
                    constant,
                    ..
                } => {
                    let Some(buffer) =
                        self.quick_buffer(record, addr, size, &pool, cache.as_deref())
                    else {
                        // Let the ordered path drain releases or resolve a new pool or span
                        // once these borrows have been dropped.
                        break;
                    };
                    if let Some(way) = buffer.pool_way
                        && way != 0
                    {
                        pool.hits.swap(0, way);
                    }
                    self.count_quick_resolution(buffer.pool_way.is_none());
                    let (skip_cleanup, _) = skip_slot_cleanup(&mirrored, &pending, index);
                    if !skip_cleanup && has_views {
                        clear_aux_views(
                            &mut spanned, &mut unmapped, &mut own, &mut uavs, &mut srvs, &mut depth,
                            index,
                        );
                    }
                    tables(index, kind);
                    if let Some(sig) = buffer.sig {
                        title.insert(index, (addr, u64::from(size), Some(sig)));
                    } else if !title.is_empty() && title.contains_fast(index) {
                        title.remove(&index);
                    }
                    // GPU translate writes IR entries for staged inline-CBV candidates.
                    let skip_backend = gpu_handled
                        && gpu_desc_translate::is_gpu_candidate(record, &kind);
                    if !skip_backend {
                        if let Some(words) = buffer.words {
                            self.backend.write_buffer_words(
                                &heap.heap,
                                index,
                                &buffer.buf,
                                words,
                                size,
                            );
                        } else {
                            self.backend
                                .write_buffer(&heap.heap, index, &buffer.buf, buffer.ptr, size);
                        }
                    }
                    null_slots.clear(index);
                    if !skip_cleanup {
                        if typed.has_slot_metadata(index) {
                            typed.set(index, false, false);
                        }
                        if images.of.contains_fast(index) {
                            images.of.remove(&index);
                        }
                    }
                    if !pending.is_empty() && pending.contains_fast(index) {
                        pending.remove(&index);
                    }
                    let mut stamp = self.quick_stamp(record, memory, epoch, key);
                    stamp.set_range((size > 0).then_some((addr, u64::from(size))));
                    mirrored.insert(index, stamp);
                    self.count_quick(record, None, constant);
                }
                Quick::Nothing { kind: reason, .. }
                    if !crate::descriptor::is_view_record(record)
                        || !snapshots.as_ref().is_some_and(|c| c.contains_key(&record)) =>
                {
                    let zero_nothing = matches!(reason, Nothing::Empty | Nothing::Foreign);
                    let prev = mirrored.get(&index);
                    if zero_nothing
                        && null_slots.is_set(index)
                        && prev.is_some_and(|s| same_record(&s.record, &record) && s.fixed_null())
                    {
                        // Unchanged Empty/Foreign over cleared Metal: stamp hit.
                    } else {
                        let previous = if mirrored.contains_fast(index) {
                            mirrored.remove(&index)
                        } else {
                            None
                        };
                        let had_pending = pending.remove(&index).is_some();
                        let skip_views = previous.as_ref().is_some_and(|s| s.quick_buffer())
                            || (previous.is_none() && !had_pending);
                        if has_views && !skip_views {
                            clear_aux_views(
                                &mut spanned, &mut unmapped, &mut own, &mut uavs, &mut srvs,
                                &mut depth, index,
                            );
                        }
                        // Always rewrite side tables when the slot changes (match mirror_quick).
                        tables(index, kind);
                        let skip_backend = gpu_handled
                            && gpu_desc_translate::is_gpu_candidate(record, &kind);
                        if zero_nothing {
                            if !null_slots.is_set(index) {
                                if !skip_backend {
                                    self.backend.clear_entry(&heap.heap, index);
                                }
                                null_slots.set(index);
                                self.count_quick(record, Some(reason), false);
                            }
                            let mut stamp = self.quick_stamp(record, memory, epoch, None);
                            stamp.set_fixed_null(true);
                            mirrored.insert(index, stamp);
                        } else {
                            pending.insert(index, (record, memory, epoch));
                            self.count_quick(record, Some(reason), false);
                        }
                    }
                }
                Quick::Null { fixed, key, words: _ } => {
                    // publish_inplace re-borrows mirrored/typed; keep exact equivalence via ordered.
                    if inplace_wanted {
                        break;
                    }
                    // One stamp lookup: already-null refresh, or cleanup decision.
                    let prev = mirrored.get(&index);
                    let pending_hit = !pending.is_empty() && pending.contains_fast(index);
                    let already_buffer_null =
                        !pending_hit && prev.is_some_and(|s| s.null_kind() == 1);
                    if already_buffer_null {
                        let mut stamp = self.quick_stamp(record, memory, epoch, key);
                        stamp.set_fixed_null(fixed);
                        stamp.set_null_kind(1);
                        if pending_hit {
                            pending.remove(&index);
                        }
                        mirrored.insert(index, stamp);
                    } else {
                        let Ok(null) = self.null_view() else {
                            break;
                        };
                        let (skip_cleanup, skip_title) = if self.quick_buffer_cleanup == PrepMode::On
                        {
                            match prev {
                                Some(s) if s.quick_buffer() => (true, false),
                                None if !pending_hit => (true, true),
                                _ => (false, false),
                            }
                        } else if prev.is_none() && !pending_hit {
                            // Fresh ring: aux maps empty even when the prep switch is off.
                            (true, true)
                        } else {
                            (false, false)
                        };
                        if !skip_cleanup && has_views {
                            clear_aux_views(
                                &mut spanned, &mut unmapped, &mut own, &mut uavs, &mut srvs,
                                &mut depth, index,
                            );
                        }
                        tables(index, kind);
                        if !skip_title && !title.is_empty() && title.contains_fast(index) {
                            title.remove(&index);
                        }
                        let skip_backend = gpu_handled
                            && gpu_desc_translate::is_gpu_candidate(record, &kind);
                        if !skip_backend {
                            let null_gpu = null.gpu_address(&self.backend);
                            self.backend.write_buffer_words(
                                &heap.heap,
                                index,
                                &null.buf,
                                [null_gpu, 0, 0],
                                0,
                            );
                        }
                        null_slots.clear(index);
                        if !skip_cleanup {
                            if typed.has_slot_metadata(index) {
                                typed.set(index, false, false);
                            }
                            if images.of.contains_fast(index) {
                                images.of.remove(&index);
                            }
                        }
                        let mut stamp = self.quick_stamp(record, memory, epoch, key);
                        stamp.set_fixed_null(fixed);
                        stamp.set_null_kind(1);
                        if pending_hit {
                            pending.remove(&index);
                        }
                        mirrored.insert(index, stamp);
                    }
                }
                Quick::ImageNull { key } => {
                    if inplace_wanted {
                        break;
                    }
                    let prev = mirrored.get(&index);
                    let pending_hit = !pending.is_empty() && pending.contains_fast(index);
                    let already_image_null =
                        !pending_hit && prev.is_some_and(|s| s.null_kind() == 2);
                    if already_image_null {
                        let mut stamp = self.quick_stamp(record, memory, epoch, key);
                        stamp.set_fixed_null(true);
                        stamp.set_null_kind(2);
                        stamp.set_memory_free(true);
                        if pending_hit {
                            pending.remove(&index);
                        }
                        mirrored.insert(index, stamp);
                    } else {
                        let (skip_cleanup, skip_title) = if self.quick_buffer_cleanup == PrepMode::On
                        {
                            match prev {
                                Some(s) if s.quick_buffer() => (true, false),
                                None if !pending_hit => (true, true),
                                _ => (false, false),
                            }
                        } else if prev.is_none() && !pending_hit {
                            (true, true)
                        } else {
                            (false, false)
                        };
                        if !skip_cleanup && has_views {
                            clear_aux_views(
                                &mut spanned, &mut unmapped, &mut own, &mut uavs, &mut srvs,
                                &mut depth, index,
                            );
                        }
                        // ImageNull has no precomputed words: same as mirror_quick_with tables(None).
                        if addresses.is_some() || strides.is_some() {
                            let (address, stride) = {
                                let locked = crate::descriptor::view_records();
                                let view = locked.get(record).ok();
                                (
                                    self.address_words(view.as_deref()),
                                    self.stride_word(view.as_deref()),
                                )
                            };
                            if let Some(pages) = &*addresses {
                                pages.write_at(8 * index, &address);
                            }
                            if let Some(pages) = &*strides {
                                Self::write_stride_words(pages, index, stride, 0);
                            }
                        }
                        if !skip_title && !title.is_empty() && title.contains_fast(index) {
                            title.remove(&index);
                        }
                        if !null_slots.is_set(index) {
                            self.backend.clear_entry(&heap.heap, index);
                            null_slots.set(index);
                        }
                        if !skip_cleanup {
                            if typed.has_slot_metadata(index) {
                                typed.set(index, false, false);
                            }
                            if images.of.contains_fast(index) {
                                images.of.remove(&index);
                            }
                        }
                        let mut stamp = self.quick_stamp(record, memory, epoch, key);
                        stamp.set_fixed_null(true);
                        stamp.set_null_kind(2);
                        stamp.set_memory_free(true);
                        if pending_hit {
                            pending.remove(&index);
                        }
                        mirrored.insert(index, stamp);
                    }
                }
                Quick::General if can_inline_cached => {
                    let Some(c) = snapshots.as_ref().and_then(|s| s.get(&record)) else {
                        break;
                    };
                    if c.kind != heap.kind || !self.stamp_current(&c.stamp, memory, epoch) {
                        break;
                    }
                    if let Some((key, version)) = c.span {
                        let spans_ref = spans.get_or_insert_with(|| self.spans.borrow());
                        if spans_ref.get(&key).is_none_or(|s| s.version != version) {
                            break;
                        }
                    }
                    self.observe_cache_record(record);
                    let (skip_cleanup, skip_title) = skip_slot_cleanup(&mirrored, &pending, index);
                    if !skip_cleanup && has_views {
                        clear_aux_views(
                            &mut spanned, &mut unmapped, &mut own, &mut uavs, &mut srvs, &mut depth,
                            index,
                        );
                    }
                    let direct_typed = if promote_typed && let Some((entry, is_typed)) = &c.typed {
                        self.backend.write_descriptor(&heap.heap, index, entry);
                        self.typed_views.set(self.typed_views.get() + u64::from(*is_typed));
                        true
                    } else {
                        self.backend.write_descriptor(&heap.heap, index, &c.entry);
                        false
                    };
                    null_slots.clear(index);
                    if let Some(pages) = &*addresses {
                        pages.write_at(8 * index, &c.address);
                    }
                    if let Some(pages) = &*strides {
                        Self::write_stride_words(pages, index, c.stride, c.image_word);
                    }
                    if let Some(span) = c.span {
                        spanned.insert(index, span);
                        has_views = true;
                    }
                    if let Some(t) = c.title {
                        title.insert(index, t);
                    } else if !skip_title && !title.is_empty() && title.contains_fast(index) {
                        title.remove(&index);
                    }
                    if let Some(key) = c.twin_uav {
                        uavs.insert(index, key);
                        has_views = true;
                    }
                    if let Some(key) = c.twin_srv {
                        srvs.insert(index, key);
                        has_views = true;
                    }
                    if let Some(key) = c.depth_srv {
                        depth.insert(index, key);
                        has_views = true;
                    }
                    if let Some(image) = c.image {
                        images.set(index, Some(image));
                    } else if !skip_cleanup && images.of.contains_fast(index) {
                        images.set(index, None);
                    }
                    if !direct_typed && (c.pending.0 || c.pending.1) {
                        typed.set(index, c.pending.0, c.pending.1);
                    } else if !skip_cleanup && typed.has_slot_metadata(index) {
                        typed.set(index, false, false);
                    }
                    if !pending.is_empty() && pending.contains_fast(index) {
                        pending.remove(&index);
                    }
                    mirrored.insert(index, (*c.stamp).clone());
                    #[cfg(target_os = "macos")]
                    if self.trace_mirrors {
                        frame_time::count(Metric::MirrorCached, 1);
                    }
                }
                _ => break,
            }
            #[cfg(target_os = "macos")]
            if self.trace_mirrors {
                frame_time::count(Metric::Mirrors, 1);
            }
            processed += 1;
            if self.resources_epoch.get() != epoch {
                break;
            }
        }
        processed
    }

    #[inline]
    fn quick_buffer(
        &self,
        record: [u8; 12],
        addr: u64,
        size: u32,
        pool: &PoolHits<B::Buffer>,
        cache: Option<&EntryCache<B::Buffer>>,
    ) -> Option<Buffer<B::Buffer>> {
        if self.entry_mode.get() == EntryMode::Verify
            || self.quick_buffer_cleanup == PrepMode::Verify
        {
            return None;
        }
        let generation = self.memory.generation();
        if generation != self.release_generation.get() {
            return None;
        }
        if cache.is_some_and(|c| c.generation != generation || c.map.len() >= ENTRY_CACHE_LIMIT) {
            return None;
        }

        // When counting cache hits and pool searches, keep their original lookup order.
        #[cfg(target_os = "macos")]
        let mapping_first = cache.is_none() || !self.trace_mirrors;
        #[cfg(not(target_os = "macos"))]
        let mapping_first = true;
        if mapping_first && pool.generation == generation {
            let end = addr.checked_add(u64::from(size.max(1)))?;
            for (way, hit) in pool.hits.iter().enumerate() {
                let Some((mapping, buf, sig)) = hit else {
                    continue;
                };
                if !(mapping.at <= addr && end <= mapping.at.saturating_add(mapping.len)) {
                    continue;
                }
                // A buffer at an unaligned mapping edge can fit while its followed pages cross
                // the edge. Let the ordered resolver compute that signature.
                let sig = if !self.follow_pool_views || size == 0 {
                    None
                } else {
                    let (base, end) = Self::alias_range(addr, u64::from(size))?;
                    if base < mapping.at || end > mapping.at.saturating_add(mapping.len) {
                        return None;
                    }
                    *sig
                };
                let ptr = (mapping.base as u64 + mapping.offset + addr - mapping.at) as *const u8;
                let words = cache.and_then(|_| self.backend.buffer_words(buf, ptr, size));
                return Some(Buffer {
                    buf: buf.clone(),
                    ptr,
                    sig,
                    words,
                    pool_way: Some(way),
                });
            }
        }

        let ticket = u64::from_ne_bytes(record[4..].try_into().expect("8 bytes"));
        let hit = cache?
            .map
            .get(&ticket)
            .filter(|h| h.addr == addr && h.size == size)?;
        Some(Buffer {
            buf: hit.buf.upgrade()?,
            ptr: hit.ptr,
            sig: hit.sig,
            words: Some(hit.words),
            pool_way: None,
        })
    }

    fn count_quick_resolution(&self, ticket_hit: bool) {
        if ticket_hit {
            self.entry_hits.set(self.entry_hits.get() + 1);
        }
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            frame_time::count(
                if ticket_hit {
                    Metric::EntryCacheHits
                } else {
                    Metric::PoolLast
                },
                1,
            );
        }
    }

    #[inline]
    fn quick_table_words(&self, index: usize, kind: Quick, views: &Views) -> TableWords {
        match kind {
            Quick::Buffer {
                words: Some(words), ..
            }
            | Quick::Nothing {
                words: Some(words), ..
            }
            | Quick::Null {
                words: Some(words), ..
            } => words,
            _ => {
                // Only undecoded views need the saved description. Read object metadata after
                // releasing the view-record lock, as in mirror_quick_with.
                let view = views
                    .binary_search_by_key(&index, |(i, _)| *i)
                    .ok()
                    .map(|i| &views[i].1);
                (self.address_words(view), self.stride_word(view))
            }
        }
    }

    pub(super) fn quick_stamp(
        &self,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        key: Option<usize>,
    ) -> MirrorStamp {
        MirrorStamp::new(
            record,
            memory,
            epoch,
            key.map(|key| (key, self.resource_version(key))),
            true,
        )
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Slot {
    backend: Option<[u64; 3]>,
    address: Option<[u32; 8]>,
    stride: Option<[u32; 2]>,
    stamp: Option<MirrorStamp>,
}

impl<B: DescriptorBackend> NativeHost<B> {
    fn predict_quick(
        &self,
        heap: &NativeHeap<B>,
        (index, record, kind): Classified,
        views: &Views,
        (memory, epoch): (u64, u64),
    ) -> Option<(u64, Slot)> {
        let generation = self.memory.generation();
        let (backend, stamp) = match kind {
            Quick::Buffer {
                addr, size, key, ..
            } => {
                let cache =
                    (self.entry_mode.get() == EntryMode::On).then(|| self.entry_cache.borrow());
                let b = self.quick_buffer(
                    record,
                    addr,
                    size,
                    &self.last_pool.borrow(),
                    cache.as_deref(),
                )?;
                let words = b
                    .words
                    .or_else(|| self.backend.buffer_words(&b.buf, b.ptr, size));
                let mut stamp = self.quick_stamp(record, memory, epoch, key);
                stamp.set_range((size > 0).then_some((addr, u64::from(size))));
                (words, Some(stamp))
            }
            Quick::Nothing { kind: reason, .. }
                if !self.cache_mirrors || !self.mirror_cache.borrow().contains_key(&record) =>
            {
                let words = if matches!(reason, Nothing::Empty | Nothing::Foreign) {
                    Some([0, 0, 0])
                } else {
                    self.backend.argument_words(&heap.heap, index)
                };
                let stamp = matches!(reason, Nothing::Empty | Nothing::Foreign).then(|| {
                    let mut s = self.quick_stamp(record, memory, epoch, None);
                    s.set_fixed_null(true);
                    s
                });
                (words, stamp)
            }
            _ => return None,
        };
        let address = heap.addresses.borrow().is_some();
        let stride =
            heap.strides.borrow().is_some() && index < baremetal_shader::emit::HEAP_VIEWS as usize;
        let words = (address || stride).then(|| self.quick_table_words(index, kind, views));
        Some((
            generation,
            Slot {
                backend,
                address: words.filter(|_| address).map(|w| w.0),
                stride: words.filter(|_| stride).map(|w| [w.1, 0]),
                stamp,
            },
        ))
    }

    fn compare_quick(&self, heap: &NativeHeap<B>, index: usize, expected: Slot) {
        let views = baremetal_shader::emit::HEAP_VIEWS as usize;
        let read = |pages: &Pages<B>, at: usize| {
            // SAFETY: the table allocates these slots, and the CPU stores them as aligned dwords.
            unsafe { pages.ptr().cast::<u32>().add(at).read_volatile() }
        };
        let actual = Slot {
            backend: expected
                .backend
                .and_then(|_| self.backend.argument_words(&heap.heap, index)),
            address: heap
                .addresses
                .borrow()
                .as_ref()
                .map(|p| std::array::from_fn(|i| read(p, 8 * index + i))),
            stride: heap
                .strides
                .borrow()
                .as_ref()
                .filter(|_| index < views)
                .map(|p| [read(p, index), read(p, views + index)]),
            stamp: heap.mirrored.borrow().get(&index).cloned(),
        };
        if expected != actual {
            let differences = self.quick_run.differences.get() + 1;
            self.quick_run.differences.set(differences);
            if differences <= 64 {
                tracing::warn!(
                    differences,
                    heap = heap.start,
                    index,
                    ?expected,
                    ?actual,
                    "BAREMETAL_QUICK_RUN: descriptor mirror differs"
                );
            }
        }
    }
}
