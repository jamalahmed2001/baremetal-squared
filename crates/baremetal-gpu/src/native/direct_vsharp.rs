//! Direct coherent CPU translation of single-pool guest buffer V# descriptors.
//!
//! When the backend keeps all pool buffers resident via residency sets and exposes its coherent
//! resource-heap slot storage (`DescriptorBackend::direct_pool_slots_ptr`), valid single-pool
//! guest buffer V# slots can be written directly into the shared heap buffer during table scan
//! and direct-handle drain without going through `GuestHeap` (`last`, `va_index`, `dirty_list`,
//! compact snapshot sort, `refuse_guest_slots`, Metal staging, or `encode_guest`).

use super::*;
use baremetal_backend::guest_descriptor::{NULL_VSHARP, VIEW_TAG, slot_check, vsharp_range};
#[cfg(target_os = "macos")]
use baremetal_backend::guest_descriptor::valid_slot;

#[derive(Clone, Copy, Default)]
struct MruEntry { va_start: u64, va_end: u64, gpu_delta: u64, generation: u64, valid: bool }

/// 8-entry pool MRU mapping single-pool, single-2 GiB-chunk VA ranges to GPU address deltas.
#[derive(Default)]
pub(super) struct DirectPoolMru {
    entries: [MruEntry; 8],
    next: usize,
}

impl DirectPoolMru {
    #[inline]
    fn lookup_entry(&self, addr: u64, end: u64, generation: u64) -> Option<MruEntry> {
        for e in &self.entries {
            if e.valid && e.generation == generation && addr >= e.va_start && end <= e.va_end {
                return Some(*e);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, va_start: u64, va_end: u64, gpu_delta: u64, generation: u64) -> MruEntry {
        let entry = MruEntry { va_start, va_end, gpu_delta, generation, valid: true };
        for e in &mut self.entries {
            if e.valid && e.generation == generation && e.va_start == va_start && e.va_end == va_end {
                e.gpu_delta = gpu_delta;
                return entry;
            }
        }
        let slot = self.next;
        self.next = (slot + 1) & 7;
        self.entries[slot] = entry;
        entry
    }
}

#[inline]
fn record_of(head: [u8; 16]) -> [u8; 12] {
    head[..12].try_into().expect("12 bytes")
}

/// Single-hash classification of a direct-guest candidate slot: returns `None` when the slot is a
/// no-op (incomplete `direct_record` or unchanged `direct_pool` stamp), or `Some(check_ok)` when
/// the slot needs main-thread handling (`check_ok == true` means `slot_check` matched).
#[inline]
pub(super) fn direct_guest_tile_classify(
    head: [u8; 16],
    tail: [u8; 16],
    prev_stamp: Option<&MirrorStamp>,
    mem_dep_floor: u64,
    memory: u64,
) -> Option<bool> {
    let record = record_of(head);
    let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
    if check != slot_check(&head[4..12], &tail) {
        return (!guest_descriptors::direct_record(&record)).then_some(false);
    }
    let unchanged = prev_stamp.is_some_and(|s| {
        s.direct_pool_eq(tail)
            && s.record == record
            && (s.fixed_null() || (s.memory >= mem_dep_floor && s.memory <= memory))
    });
    (!unchanged).then_some(true)
}

/// `claim_parts` early-`None` (incomplete direct_record or unchanged direct_pool stamp); pure reads.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(super) fn direct_guest_tile_noop(
    head: [u8; 16],
    tail: [u8; 16],
    prev_stamp: Option<&MirrorStamp>,
    mem_dep_floor: u64,
    memory: u64,
) -> bool {
    direct_guest_tile_classify(head, tail, prev_stamp, mem_dep_floor, memory).is_none()
}

/// Recycled scratch buffers for [`DirectVsharpBatch`] (eliminates per-batch `Vec` allocs and
/// per-slot `RefCell` borrows on `title_views` / `cleared_zero`).
#[derive(Default)]
pub(super) struct DirectVsharpScratch {
    stamps: Vec<(usize, MirrorStamp)>,
    release: Vec<usize>,
    cleanup: Vec<usize>,
    pending_clear: Vec<usize>,
    title_ops: Vec<(usize, Option<(u64, u64)>)>,
    cz_ops: Vec<(usize, bool)>,
}

impl DirectVsharpScratch {
    #[inline]
    fn clear(&mut self) {
        self.stamps.clear();
        self.release.clear();
        self.cleanup.clear();
        self.pending_clear.clear();
        self.title_ops.clear();
        self.cz_ops.clear();
    }
}

/// Deferred host metadata updates accumulated while `heap.mirrored` is immutably borrowed during
/// a tiled table scan (`classify_changes_tiled_guest`).
pub(super) struct DirectVsharpBatch<'a, B: DescriptorBackend> {
    slots_ptr: *mut [u64; 3],
    slot_count: usize,
    pairs_ready: bool,
    last_mru: MruEntry,
    addresses: std::cell::Ref<'a, Option<Rc<addr::Pages<B>>>>,
    strides: std::cell::Ref<'a, Option<Rc<addr::Pages<B>>>>,
    scratch: DirectVsharpScratch,
}

impl<'a, B: DescriptorBackend> DirectVsharpBatch<'a, B> {
    #[inline]
    pub(super) fn new(
        host: &NativeHost<B>,
        heap: &'a NativeHeap<B>,
        slots_ptr: *mut [u64; 3],
        slot_count: usize,
    ) -> Self {
        let mut scratch = host.direct_vsharp_scratch.take();
        scratch.clear();
        Self {
            slots_ptr,
            slot_count,
            pairs_ready: false,
            last_mru: MruEntry::default(),
            addresses: heap.addresses.borrow(),
            strides: heap.strides.borrow(),
            scratch,
        }
    }

    /// Handles a candidate guest slot directly when possible; returns `None` if handled.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn claim_tile_slot(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        head: [u8; 16],
        tail_ptr: *const u8,
        prev_stamp: Option<&MirrorStamp>,
        has_pending_at_index: bool,
        tile_has_guest: bool,
        guest_state: &mut GuestHeap,
        dependencies: table_clean::Dependencies,
    ) -> Option<(GuestClaim, Option<[u8; 16]>)> {
        // SAFETY: caller verified `index < heap.count`, readability, and tile Acquire fence.
        let tail = unsafe { read_volatile_16(tail_ptr) };
        self.claim_parts(
            host, heap, index, head, tail, prev_stamp, has_pending_at_index, tile_has_guest,
            guest_state, dependencies.memory, dependencies.resources,
        )
        .map(|c| (c, Some(tail)))
    }

    /// Handles an already-loaded 32-byte guest slot (e.g. from `mirror_expected_batch`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn claim_loaded_slot(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        slot: [u8; 32],
        guest_state: &mut GuestHeap,
        memory: u64,
        resources: u64,
    ) -> Option<GuestClaim> {
        let head: [u8; 16] = slot[..16].try_into().expect("16 bytes");
        let tail: [u8; 16] = slot[16..].try_into().expect("16 bytes");
        let mirrored = heap.mirrored.borrow();
        let prev = mirrored.get(&index);
        let has_pending = heap.pending_mirror.borrow().contains_key(&index);
        self.claim_parts(
            host, heap, index, head, tail, prev, has_pending, true, guest_state, memory, resources,
        )
    }

    /// Handles a candidate guest slot whose `tail` and `check_ok` were already verified by
    /// `FilterCtx` workers via [`direct_guest_tile_classify`] (zero repeat volatile read or hash).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn claim_known_tail(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        head: [u8; 16],
        tail: [u8; 16],
        check_ok: bool,
        prev_stamp: Option<&MirrorStamp>,
        has_pending_at_index: bool,
        tile_has_guest: bool,
        guest_state: &mut GuestHeap,
        dependencies: table_clean::Dependencies,
    ) -> Option<(GuestClaim, Option<[u8; 16]>)> {
        self.claim_classified(
            host,
            heap,
            index,
            head,
            tail,
            check_ok,
            prev_stamp,
            has_pending_at_index,
            tile_has_guest,
            guest_state,
            dependencies.memory,
            dependencies.resources,
        )
        .map(|c| (c, Some(tail)))
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn claim_parts(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        head: [u8; 16],
        tail: [u8; 16],
        prev_stamp: Option<&MirrorStamp>,
        has_pending_at_index: bool,
        tile_has_guest: bool,
        guest_state: &mut GuestHeap,
        memory: u64,
        resources: u64,
    ) -> Option<GuestClaim> {
        let check_ok = direct_guest_tile_classify(
            head,
            tail,
            prev_stamp,
            host.mem_dep_floor.get(),
            memory,
        )?;
        self.claim_classified(
            host,
            heap,
            index,
            head,
            tail,
            check_ok,
            prev_stamp,
            has_pending_at_index,
            tile_has_guest,
            guest_state,
            memory,
            resources,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn claim_classified(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        head: [u8; 16],
        tail: [u8; 16],
        check_ok: bool,
        prev_stamp: Option<&MirrorStamp>,
        has_pending_at_index: bool,
        tile_has_guest: bool,
        guest_state: &mut GuestHeap,
        memory: u64,
        resources: u64,
    ) -> Option<GuestClaim> {
        let record = record_of(head);
        if !check_ok {
            // `direct_record` incompletes already returned `None` from `direct_guest_tile_classify`.
            if tile_has_guest && guest_state.deactivate(index) {
                host.backend.clear_guest_active(&heap.heap, index);
            }
            return Some(GuestClaim::Cpu);
        }
        if index < self.slot_count
            && let Some((stamp, title_op, cz_op)) = host.try_write_direct_vsharp_deferred(
                heap, self.slots_ptr, &mut self.pairs_ready, &mut self.last_mru, index, record,
                tail, self.addresses.as_deref(), self.strides.as_deref(), memory, resources,
            )
        {
            if tile_has_guest {
                if guest_state.deactivate(index) {
                    host.backend.clear_guest_active(&heap.heap, index);
                }
                guest_state.claim_non_guest(index, VIEW_TAG, PrepMode::On);
            }
            if let Some(prev) = prev_stamp && !prev.is_direct_pool() {
                self.scratch.release.push(index);
                if !prev.quick_buffer() { self.scratch.cleanup.push(index); }
            }
            if has_pending_at_index { self.scratch.pending_clear.push(index); }
            self.scratch.stamps.push((index, stamp));
            self.scratch.title_ops.push((index, title_op));
            if let Some(cz) = cz_op {
                self.scratch.cz_ops.push((index, cz));
            }
            return None;
        }
        Some(guest_state.claim_verified_slot_parts(index, head, tail, host.guest_mode))
    }

    pub(super) fn finish(mut self, host: &NativeHost<B>, heap: &NativeHeap<B>) {
        drop((self.addresses, self.strides));
        if !self.scratch.stamps.is_empty() {
            let mut mirrored = heap.mirrored.borrow_mut();
            for (index, stamp) in self.scratch.stamps.drain(..) {
                mirrored.insert(index, stamp);
            }
        }
        if !self.scratch.pending_clear.is_empty() {
            let mut pending = heap.pending_mirror.borrow_mut();
            for index in self.scratch.pending_clear.drain(..) {
                pending.remove(&index);
            }
        }
        if !self.scratch.title_ops.is_empty() {
            let mut title_views = heap.title_views.borrow_mut();
            for (index, op) in self.scratch.title_ops.drain(..) {
                match op {
                    Some((addr, size)) => {
                        title_views.insert(index, (addr, size, None));
                    }
                    None => {
                        title_views.remove(&index);
                    }
                }
            }
        }
        if !self.scratch.cz_ops.is_empty() {
            let mut bits = heap.cleared_zero.borrow_mut();
            for (index, set) in self.scratch.cz_ops.drain(..) {
                let word = index >> 6;
                if set {
                    if word >= bits.len() {
                        bits.resize(word + 1, 0);
                    }
                    bits[word] |= 1u64 << (index & 63);
                } else if let Some(w) = bits.get_mut(word) {
                    *w &= !(1u64 << (index & 63));
                }
            }
        }
        host.finish_direct_overwrites(heap, &self.scratch.release, &self.scratch.cleanup);
        self.scratch.clear();
        host.direct_vsharp_scratch.set(self.scratch);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    #[inline]
    pub(super) fn direct_pool_slots(&self, heap: &NativeHeap<B>) -> Option<(*mut [u64; 3], usize)> {
        if self.guest_mode != PrepMode::On || !self.guest_heap(heap) { return None; }
        let (ptr, count) = self.backend.direct_pool_slots_ptr(&heap.heap)?;
        Some((ptr, count.min(heap.count)))
    }

    #[inline]
    pub(super) fn ensure_pairs_written(&self, heap: &NativeHeap<B>) -> bool {
        let (epoch, want) = { let c = self.contract.borrow(); (c.pairs.epoch, c.pairs.keys.len() + 1) };
        heap.pairs.get() == (epoch, want) || self.write_pairs(heap).is_ok()
    }

    #[inline]
    fn direct_pool_stamp(record: [u8; 12], tail: [u8; 16], memory: u64, epoch: u64, fixed_null: bool) -> MirrorStamp {
        MirrorStamp::new_direct_pool(record, tail, memory, epoch, fixed_null)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn try_write_direct_vsharp_deferred(
        &self,
        heap: &NativeHeap<B>,
        slots_ptr: *mut [u64; 3],
        pairs_ready: &mut bool,
        last_mru: &mut MruEntry,
        index: usize,
        record: [u8; 12],
        tail: [u8; 16],
        addresses: Option<&addr::Pages<B>>,
        strides: Option<&addr::Pages<B>>,
        memory: u64,
        epoch: u64,
    ) -> Option<(MirrorStamp, Option<(u64, u64)>, Option<bool>)> {
        let v = [
            u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]),
            u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]),
            u32::from_le_bytes([tail[8], tail[9], tail[10], tail[11]]),
            u32::from_le_bytes([tail[12], tail[13], tail[14], tail[15]]),
        ];
        // Keep structured views that can be promoted on the GuestHeap path.
        #[cfg(target_os = "macos")]
        if guest_descriptors::is_typed_candidate_v(&tail) {
            return None;
        }
        if v == NULL_VSHARP {
            // SAFETY: caller bounded `index < slot_count <= heap.count` in coherent heap storage.
            unsafe { slots_ptr.add(index).write([0, 0, 0]) };
            if let Some(pages) = addresses { pages.write_at(8 * index, &[0; 8]); }
            if let Some(pages) = strides { Self::write_stride_words(pages, index, 0, 0); }
            let set_cz = (!heap.slot_has_views(index)).then_some(true);
            return Some((Self::direct_pool_stamp(record, tail, memory, epoch, true), None, set_cz));
        }
        let (addr, size, stride) = vsharp_range(v);
        if addr == 0 || size == 0 || size > u64::from(u32::MAX) { return None; }
        let end = addr.checked_add(size)?;
        if end > (1u64 << 40) || ((end - 1) >> 16) - (addr >> 16) >= 2048 { return None; }
        if !*pairs_ready {
            if !self.ensure_pairs_written(heap) { return None; }
            *pairs_ready = true;
        }
        let gpu_addr = if last_mru.valid
            && last_mru.generation == memory
            && addr >= last_mru.va_start
            && end <= last_mru.va_end
        {
            addr.wrapping_add(last_mru.gpu_delta)
        } else if let Some(entry) = self.direct_pool_mru.borrow().lookup_entry(addr, end, memory) {
            *last_mru = entry;
            addr.wrapping_add(entry.gpu_delta)
        } else {
            let (gpu, entry) = self.resolve_direct_pool_gpu(heap, addr, size, end, memory)?;
            *last_mru = entry;
            gpu
        };
        // SAFETY: caller bounded `index < slot_count <= heap.count` in coherent heap storage.
        unsafe { slots_ptr.add(index).write([gpu_addr, 0, size]) };
        if let Some(pages) = addresses { pages.write_at(8 * index, &[v[0], v[1], v[2], v[3], 0, 0, 0, 0]); }
        if let Some(pages) = strides { Self::write_stride_words(pages, index, stride, 0); }
        Some((
            Self::direct_pool_stamp(record, tail, memory, epoch, false),
            Some((addr, size)),
            Some(false),
        ))
    }

    fn resolve_direct_pool_gpu(
        &self,
        heap: &NativeHeap<B>,
        addr: u64,
        size: u64,
        end: u64,
        memory: u64,
    ) -> Option<(u64, MruEntry)> {
        let m = self.memory.mapping_at(addr)?;
        if end > m.at.saturating_add(m.len) { return None; }
        let pool_at = m.offset.checked_add(addr - m.at)?;
        let pool_end = pool_at.checked_add(size)?;
        if pool_end > m.pool_len { return None; }
        let chunk_bytes = if self.pool_chunks.enabled() { self.pool_chunks.chunk_bytes() } else { addr::CHUNK };
        let chunk = pool_at / chunk_bytes;
        if (pool_end - 1) / chunk_bytes != chunk { return None; }
        let chunk_start = chunk * chunk_bytes;
        let lo_pool = m.offset.max(chunk_start);
        let hi_pool = m.offset.saturating_add(m.len).min(chunk_start.saturating_add(chunk_bytes)).min(m.pool_len);
        if lo_pool >= hi_pool { return None; }
        let va_start = m.at + (lo_pool - m.offset);
        let va_end = m.at + (hi_pool - m.offset);
        let key = addr::PairKey { pool: m.pool, base: m.base, len: m.pool_len, chunk };
        // Use the allocation held resident by the pair, including with chunked pools (#1066).
        let (buf, _, _) = self.pair_buffer(&key).ok()?;
        self.pool_chunks.note_mapping_addr(&m, addr);
        let registered = self.contract.borrow_mut().pairs.pair(key).is_some();
        if !registered || !self.ensure_pairs_written(heap) {
            return None;
        }
        let gpu_lo = self.backend.gpu_address(&buf, (m.base + lo_pool as usize) as *const u8);
        if gpu_lo == 0 { return None; }
        let gpu_delta = gpu_lo.wrapping_sub(va_start);
        let entry = self
            .direct_pool_mru
            .borrow_mut()
            .insert(va_start, va_end, gpu_delta, memory);
        Some((addr.wrapping_add(gpu_delta), entry))
    }

    pub(super) fn finish_direct_overwrites(&self, heap: &NativeHeap<B>, release: &[usize], cleanup: &[usize]) {
        self.cleanup_overwritten_views(heap, cleanup);
        if !release.is_empty() { self.backend.release_entries(&heap.heap, release); }
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn claim_direct_guest_handles_coherent(
        &self,
        heap: &NativeHeap<B>,
        indices: &[usize],
        readable: bool,
        slots_ptr: *mut [u64; 3],
        slot_count: usize,
        candidates: &mut Vec<(usize, [u8; 16])>,
        stale: &mut Vec<usize>,
    ) {
        let (memory, epoch) = (self.memory.generation(), self.resources_epoch.get());
        let view_tag = VIEW_TAG.to_le_bytes();
        let mut pairs_ready = false;
        let (mut release, mut cleanup) = (Vec::new(), Vec::new());
        if readable {
            candidates.clear();
            for &index in indices {
                // SAFETY: `readable` covers `0..heap.count` and `index < heap.count`.
                let head = unsafe { read_volatile_16((heap.start + index as u64 * 32) as *const u8) };
                if head[..4] != view_tag || head[12..16] == [0; 4] { continue; }
                candidates.push((index, head));
            }
            if candidates.is_empty() { return; }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }
        {
            let (mut guest, mut mirrored, mut pending, mut title_views, mut cleared_zero) = (
                heap.guest.borrow_mut(),
                heap.mirrored.borrow_mut(),
                heap.pending_mirror.borrow_mut(),
                heap.title_views.borrow_mut(),
                heap.cleared_zero.borrow_mut(),
            );
            let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
            guest.sync_promoted_memory(memory);
            let has_pending = !pending.is_empty();
            let mut last_mru = MruEntry::default();
            let mut apply = |index: usize, head: [u8; 16], tail: [u8; 16]| {
                let record = record_of(head);
                if mirrored.get(&index).is_some_and(|s| {
                    s.direct_pool_eq(tail) && s.record == record && self.stamp_current(s, memory, epoch)
                }) { return; }
                if index < slot_count
                    && let Some((stamp, title_op, cz_op)) = self.try_write_direct_vsharp_deferred(
                        heap, slots_ptr, &mut pairs_ready, &mut last_mru, index, record, tail,
                        addresses.as_deref(), strides.as_deref(), memory, epoch,
                    )
                {
                    match title_op {
                        Some((addr, size)) => {
                            title_views.insert(index, (addr, size, None));
                        }
                        None => {
                            title_views.remove(&index);
                        }
                    }
                    if let Some(set) = cz_op {
                        let word = index >> 6;
                        if set {
                            if word >= cleared_zero.len() {
                                cleared_zero.resize(word + 1, 0);
                            }
                            cleared_zero[word] |= 1u64 << (index & 63);
                        } else if let Some(w) = cleared_zero.get_mut(word) {
                            *w &= !(1u64 << (index & 63));
                        }
                    }
                    if guest.deactivate(index) { self.backend.clear_guest_active(&heap.heap, index); }
                    guest.claim_non_guest(index, VIEW_TAG, PrepMode::On);
                    if let Some(prev) = mirrored.insert(index, stamp) && !prev.is_direct_pool() {
                        release.push(index);
                        if !prev.quick_buffer() { cleanup.push(index); }
                    }
                    if has_pending { pending.remove(&index); }
                    return;
                }
                if guest.claim_verified_slot_parts(index, head, tail, PrepMode::On) == GuestClaim::Guest {
                    if mirrored.contains_key(&index) {
                        guest.mark_dirty(index);
                        stale.push(index);
                    } else if has_pending && pending.get(&index).is_some() {
                        stale.push(index);
                    }
                }
            };
            if readable {
                for &(index, head) in candidates.iter() {
                    // SAFETY: `readable` covers the 32-byte slot and batch Acquire fence ran.
                    let tail = unsafe { read_volatile_16((heap.start + index as u64 * 32 + 16) as *const u8) };
                    let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
                    if check == slot_check(&head[4..12], &tail) { apply(index, head, tail); }
                }
            } else {
                for &index in indices {
                    let Some(slot) = self.read_guest_slot(heap, index, false) else { continue; };
                    if valid_slot(&slot) {
                        apply(index, slot[..16].try_into().unwrap(), slot[16..].try_into().unwrap());
                    }
                }
            }
        }
        self.finish_direct_overwrites(heap, &release, &cleanup);
        self.forget_guest_stamps(heap, stale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::mirror_tests::{RecordedBuffer, Recording};
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_backend::backend::{ComputeBackend, RootLayout, Submission};
    use baremetal_backend::guest_descriptor::{
        CONSTANT_DWORD3, GuestCompactJob, VIEW_TAG, buffer_dword3, checked_words,
    };
    use baremetal_backend::resources::{Format, ResourceBackend, SamplerDesc, TextureDesc, ViewDesc};

    struct DirectHeap {
        slots: Box<[[u64; 3]]>,
        entries: RefCell<HashMap<usize, (usize, u32)>>,
        released: RefCell<Vec<usize>>,
        cleared_guest_active: RefCell<Vec<usize>>,
    }

    impl DirectHeap {
        fn new(count: usize) -> Self {
            Self {
                slots: vec![[0u64; 3]; count].into_boxed_slice(),
                entries: RefCell::new(HashMap::new()),
                released: RefCell::new(Vec::new()),
                cleared_guest_active: RefCell::new(Vec::new()),
            }
        }
    }

    #[derive(Default)]
    struct DirectRecording {
        inner: Recording,
        compact_calls: Cell<usize>,
        guest_calls: Cell<usize>,
    }

    impl ComputeBackend for DirectRecording {
        type Queue = ();
        type Fence = std::cell::Cell<u64>;
        type Buffer = RecordedBuffer;
        type Pipeline = ();
        type Heap = DirectHeap;
        fn create_queue(&self) -> Result<(), String> { self.inner.create_queue() }
        fn create_fence(&self, v: u64) -> Result<Self::Fence, String> { self.inner.create_fence(v) }
        fn wrap_title_memory(&self, p: *mut u8, n: usize) -> Result<RecordedBuffer, String> {
            self.inner.wrap_title_memory(p, n)
        }
        fn wrap_title_memory_tracked(
            &self,
            p: *mut u8,
            n: usize,
            released: Arc<AtomicBool>,
        ) -> Result<RecordedBuffer, String> {
            self.inner.wrap_title_memory_tracked(p, n, released)
        }
        fn wrap_title_span(
            &self,
            n: usize,
            pieces: &[(usize, *mut u8, usize)],
        ) -> Result<(RecordedBuffer, *mut u8), String> {
            self.inner.wrap_title_span(n, pieces)
        }
        fn host_buffer(&self, n: usize) -> Result<(RecordedBuffer, *mut u8), String> {
            self.inner.host_buffer(n)
        }
        fn gpu_address(&self, b: &RecordedBuffer, p: *const u8) -> u64 {
            self.inner.gpu_address(b, p)
        }
        fn create_compute_pipeline(&self, _: &[u8]) -> Result<(), String> { unreachable!() }
        fn create_compute_pipeline_with(&self, _: &[u8], _: &RootLayout) -> Result<(), String> {
            unreachable!()
        }
        fn submit(&self, _: &(), _: &Submission<'_, Self>) -> Result<(), String> { Ok(()) }
        fn signal(&self, f: &Self::Fence, v: u64) { self.inner.signal(f, v) }
        fn completed(&self, f: &Self::Fence) -> u64 { self.inner.completed(f) }
        fn wait(&self, f: &Self::Fence, v: u64, timeout: u64) -> bool {
            self.inner.wait(f, v, timeout)
        }
    }

    impl ResourceBackend for DirectRecording {
        type Texture = usize;
        type Sampler = SamplerDesc;
        fn create_heap(&self, _: HeapKind, count: usize) -> Result<Self::Heap, String> {
            Ok(DirectHeap::new(count))
        }
        fn heap_address(&self, h: &Self::Heap, i: usize) -> u64 {
            h.slots.as_ptr() as u64 + i as u64 * 24
        }
        fn write_buffer(&self, h: &Self::Heap, i: usize, b: &RecordedBuffer, p: *const u8, n: u32) {
            let gpu = self.gpu_address(b, p);
            h.entries.borrow_mut().insert(i, (gpu as usize, n));
            if i < h.slots.len() {
                // SAFETY: test owns heap exclusively during single-threaded unit tests.
                unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write([gpu, 0, u64::from(n)]) };
            }
        }
        fn buffer_words(&self, b: &RecordedBuffer, p: *const u8, n: u32) -> Option<[u64; 3]> {
            Some([self.gpu_address(b, p), 0, u64::from(n)])
        }
        fn write_buffer_words(&self, h: &Self::Heap, i: usize, _: &RecordedBuffer, w: [u64; 3], n: u32) {
            h.entries.borrow_mut().insert(i, (w[0] as usize, n));
            if i < h.slots.len() {
                // SAFETY: test owns heap exclusively during single-threaded unit tests.
                unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write(w) };
            }
        }
        fn write_typed_buffer(
            &self,
            h: &Self::Heap,
            i: usize,
            b: &RecordedBuffer,
            p: *const u8,
            n: u32,
            _: Format,
            _: bool,
        ) -> bool {
            self.write_buffer(h, i, b, p, n);
            true
        }
        fn write_texture(&self, h: &Self::Heap, i: usize, t: &usize, _: f32) {
            h.entries.borrow_mut().insert(i, (*t, 1));
            if i < h.slots.len() {
                // SAFETY: test owns heap exclusively during single-threaded unit tests.
                unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write([0, *t as u64, 1]) };
            }
        }
        fn write_sampler(&self, h: &Self::Heap, i: usize, _: &SamplerDesc, _: f32) {
            h.entries.borrow_mut().insert(i, (0, 0));
        }
        fn clear_entry(&self, h: &Self::Heap, i: usize) {
            h.entries.borrow_mut().remove(&i);
            if i < h.slots.len() {
                // SAFETY: test owns heap exclusively during single-threaded unit tests.
                unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write([0, 0, 0]) };
            }
        }
        fn create_texture(&self, desc: &TextureDesc) -> Result<usize, String> {
            self.inner.create_texture(desc)
        }
        fn create_texture_view(&self, t: &usize, view: &ViewDesc) -> Result<usize, String> {
            self.inner.create_texture_view(t, view)
        }
        fn create_texture_over_memory(
            &self,
            b: &RecordedBuffer,
            p: *const u8,
            d: &TextureDesc,
            r: usize,
        ) -> Result<usize, String> {
            self.inner.create_texture_over_memory(b, p, d, r)
        }
        fn linear_alignment(&self, f: Format) -> usize { self.inner.linear_alignment(f) }
        fn upload_texture(&self, t: &usize, mip: usize, slice: usize, texels: &[u8], r: usize, s: usize) {
            self.inner.upload_texture(t, mip, slice, texels, r, s)
        }
        fn read_texture(&self, t: &usize, m: usize, s: usize, out: &mut [u8], r: usize, sl: usize) {
            self.inner.read_texture(t, m, s, out, r, sl)
        }
        fn create_sampler(&self, desc: &SamplerDesc) -> Result<SamplerDesc, String> {
            self.inner.create_sampler(desc)
        }
    }

    impl GraphicsBackend for DirectRecording {
        type RenderPipeline = ();
        fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> {
            unreachable!()
        }
        fn submit_passes(&self, _: &(), _: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
            Ok(())
        }
    }

    impl DescriptorBackend for DirectRecording {
        type Descriptor = [u64; 3];
        type HeapWriter<'a> = crate::native::host::DirectHeapWriter<'a, Self>;
        fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
            crate::native::host::DirectHeapWriter::new(self, heap)
        }
        fn translate_guest(&self, _: &Self::Heap, job: &GuestJob<'_, Self::Buffer>) -> Vec<u32> {
            if !job.entries.is_empty() {
                self.guest_calls.set(self.guest_calls.get() + 1);
            }
            job.entries.iter().map(|e| e.index).collect()
        }
        fn translate_guest_compact(
            &self,
            _: &Self::Heap,
            job: &GuestCompactJob<'_, Self::Buffer>,
        ) -> Option<Vec<u32>> {
            if !job.entries.is_empty() {
                self.compact_calls.set(self.compact_calls.get() + 1);
            }
            Some(job.entries.iter().map(|e| e.index).collect())
        }
        fn release_entries(&self, heap: &Self::Heap, indices: &[usize]) {
            let mut entries = heap.entries.borrow_mut();
            let mut released = heap.released.borrow_mut();
            for &i in indices {
                entries.remove(&i);
                released.push(i);
            }
        }
        fn direct_pool_slots_ptr(&self, heap: &Self::Heap) -> Option<(*mut [u64; 3], usize)> {
            Some((heap.slots.as_ptr() as *mut [u64; 3], heap.slots.len()))
        }
        fn clear_guest_active(&self, heap: &Self::Heap, index: usize) {
            heap.cleared_guest_active.borrow_mut().push(index);
        }
        fn argument_words(&self, heap: &Self::Heap, index: usize) -> Option<[u64; 3]> {
            heap.slots.get(index).copied()
        }
        fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> [u64; 3] {
            heap.slots[index]
        }
        fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &[u64; 3]) {
            // SAFETY: test owns heap exclusively during single-threaded unit tests.
            unsafe { (heap.slots.as_ptr() as *mut [u64; 3]).add(index).write(*entry) };
        }
    }

    fn write_guest_slot(dst: &mut [u32; 8], id: u32, generation: u32, v: [u32; 4]) {
        let [check, ..] = checked_words([id, generation], v);
        *dst = [VIEW_TAG, id, generation, check, v[0], v[1], v[2], v[3]];
    }

    fn cbv_vsharp(addr: u64, size: u32) -> [u32; 4] {
        [
            addr as u32,
            ((addr >> 32) as u32) & 0xffff,
            size / 16,
            CONSTANT_DWORD3,
        ]
    }

    fn struct_vsharp(addr: u64, count: u32, stride: u32) -> [u32; 4] {
        [
            addr as u32,
            (((addr >> 32) as u32) & 0xffff) | ((stride & 0x3fff) << 16),
            count,
            buffer_dword3(false),
        ]
    }

    fn setup_direct_host(
        records: &mut [[u32; 8]; 16],
    ) -> (NativeHost<DirectRecording>, Rc<NativeHeap<DirectRecording>>) {
        let mut host = NativeHost::new(DirectRecording::default());
        host.guest_mode = PrepMode::On;
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 0x2_0000,
            memory_entry: None,
        };
        host.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        let start = records.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, start, records.len()).unwrap();
        let addr_pages = Rc::new(addr::Pages::new(&host.backend, records.len() * 32).unwrap());
        let stride_pages = Rc::new(
            addr::Pages::new(&host.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8)
                .unwrap(),
        );
        *heap.addresses.borrow_mut() = Some(addr_pages);
        *heap.strides.borrow_mut() = Some(stride_pages);
        (host, heap)
    }

    #[test]
    fn direct_vsharp_writes_coherent_slot_addresses_and_strides_with_zero_guest_heap() {
        for mode in [PrepMode::Off, PrepMode::On, PrepMode::Verify] {
            check_direct_vsharp_writes(mode);
        }
    }

    fn check_direct_vsharp_writes(mode: PrepMode) {
        let mut records = [[0u32; 8]; 16];
        let (mut host, heap) = setup_direct_host(&mut records);
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(mode);

        let v_cbv = cbv_vsharp(0x7000_0400, 256);
        let v_srv = struct_vsharp(0x7000_1000, 10, 32);
        write_guest_slot(&mut records[0], u32::MAX, 11, v_cbv);
        write_guest_slot(&mut records[1], u32::MAX, 22, v_srv);
        write_guest_slot(&mut records[2], u32::MAX, 33, NULL_VSHARP);

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 4)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        host.translate_guests();

        assert_eq!(host.backend.compact_calls.get(), 0, "no compact GPU guest job needed");
        assert_eq!(host.backend.guest_calls.get(), 0, "no full GPU guest job needed");
        assert!(!heap.guest.borrow().has_active_or_fallback(), "GuestHeap untouched");
        assert_eq!(heap.heap.slots[0], [0x3000_0400, 0, 256]);
        assert_eq!(heap.heap.slots[1], [0x3000_1000, 0, 320]);
        assert_eq!(heap.heap.slots[2], [0, 0, 0]);

        // Verify addresses and strides tables match translate_guest's exact words.
        let addr_pages = heap.addresses.borrow();
        let addr_ptr = addr_pages.as_ref().unwrap().ptr().cast::<u32>();
        let got_addr0: [u32; 8] = unsafe { std::slice::from_raw_parts(addr_ptr, 8).try_into().unwrap() };
        let got_addr1: [u32; 8] = unsafe { std::slice::from_raw_parts(addr_ptr.add(8), 8).try_into().unwrap() };
        let got_addr2: [u32; 8] = unsafe { std::slice::from_raw_parts(addr_ptr.add(16), 8).try_into().unwrap() };
        assert_eq!(got_addr0, [v_cbv[0], v_cbv[1], v_cbv[2], v_cbv[3], 0, 0, 0, 0]);
        assert_eq!(got_addr1, [v_srv[0], v_srv[1], v_srv[2], v_srv[3], 0, 0, 0, 0]);
        assert_eq!(got_addr2, [0; 8]);

        let stride_pages = heap.strides.borrow();
        let stride_ptr = stride_pages.as_ref().unwrap().ptr().cast::<u32>();
        assert_eq!(unsafe { *stride_ptr.add(0) }, 4, "CBV stride is 4");
        assert_eq!(unsafe { *stride_ptr.add(1) }, 32, "structured SRV stride is element size");
        assert_eq!(unsafe { *stride_ptr.add(2) }, 0, "null V# stride is 0");

        // Re-scanning unchanged slots hits direct_pool stamps with zero rewrites.
        unsafe { (heap.heap.slots.as_ptr() as *mut [u64; 3]).add(0).write([0x9999, 0, 1]) };
        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(
            heap.heap.slots[0],
            [0x9999, 0, 1],
            "unchanged direct_pool stamp skips rewrite"
        );
    }

    #[test]
    fn direct_vsharp_remap_invalidates_stamp_and_rewrites_new_pool_gpu_address() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);

        write_guest_slot(&mut records[0], u32::MAX, 41, cbv_vsharp(0x7000_0200, 128));
        write_guest_slot(&mut records[1], u32::MAX, 42, NULL_VSHARP);

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 2)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(heap.heap.slots[0], [0x3000_0200, 0, 128]);
        assert_eq!(heap.heap.slots[1], [0, 0, 0]);

        // Remap the same VA range to a new pool.
        let pool2 = PoolInfo {
            id: 2,
            base: 0x5000_0000,
            len: 0x2_0000,
            memory_entry: None,
        };
        host.memory.mapped(0x7000_0000, pool2.len, &pool2, 0);
        // Sentinel on null slot proves fixed_null stays current across pool remap.
        unsafe { (heap.heap.slots.as_ptr() as *mut [u64; 3]).add(1).write([0x7777, 0, 0]) };

        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(heap.heap.slots[0], [0x5000_0200, 0, 128]);
        assert_eq!(heap.heap.slots[1], [0x7777, 0, 0], "fixed_null survives remap");
    }

    #[test]
    fn gd_direct_late_tables_include_the_inline_words() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        heap.addresses.borrow_mut().take();
        heap.strides.borrow_mut().take();
        let v = struct_vsharp(0x7000_0400, 8, 32);
        write_guest_slot(&mut records[3], u32::MAX, 1, v);
        let handle = heap.start + 3 * 32;
        assert!(host.mirror_expected_batch(&[(heap.clone(), 3, handle, true, record_at(handle))]).is_empty());
        let addresses = host.view_addresses(&heap).unwrap();
        let strides = host.view_strides(&heap).unwrap();
        assert_eq!(unsafe { *addresses.ptr().cast::<[u32; 4]>().add(6) }, v);
        assert_eq!(unsafe { *strides.ptr().cast::<u32>().add(3) }, 32);
        assert_eq!(heap.heap.slots[3], [0x3000_0400, 0, 256]);
    }

    #[test]
    fn gd_direct_bindless_slot_is_retranslated_after_pool_remap() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        let v = cbv_vsharp(0x7000_0400, 256);
        write_guest_slot(&mut records[3], u32::MAX, 1, v);
        let handle = heap.start + 3 * 32;
        assert!(host.mirror_expected_batch(&[(heap.clone(), 3, handle, true, record_at(handle))]).is_empty());
        host.follow_title_pages();
        assert_eq!(heap.heap.slots[3], [0x3000_0400, 0, 256]);

        host.memory.unmapped(0x7000_0000, 0x2_0000);
        host.follow_title_pages();
        host.translate_guests();
        assert_eq!(heap.heap.slots[3][2], 0);
        let addresses = host.view_addresses(&heap).unwrap();
        let strides = host.view_strides(&heap).unwrap();
        assert_eq!(unsafe { *addresses.ptr().cast::<[u32; 4]>().add(6) }, v);
        assert_eq!(unsafe { *strides.ptr().cast::<u32>().add(3) }, 4);

        let pool = PoolInfo { id: 2, base: 0x5000_0000, len: 0x2_0000, memory_entry: None };
        host.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        host.follow_title_pages();
        host.translate_guests();
        assert_eq!(heap.heap.slots[3], [0x5000_0400, 0, 256]);
    }

    #[test]
    fn gd_direct_coherent_slot_uses_the_resident_chunk_pair() {
        let mut records = [[0u32; 8]; 16];
        let (mut host, heap) = setup_direct_host(&mut records);
        host.pool_chunks.set_chunk_bytes_for_test(addr::PAGE);
        let handle = heap.start;
        write_guest_slot(&mut records[0], u32::MAX, 1, cbv_vsharp(0x7001_0100, 256));
        assert!(host.mirror_expected_batch(&[(heap.clone(), 0, handle, true, record_at(handle))]).is_empty());
        assert_eq!(heap.heap.slots[0], [0x3001_0100, 0, 256]);
        assert!(host.contract.borrow().pairs.keys.iter().flatten().any(|key| key.chunk == 1));
        assert!(host.buffers.borrow().is_empty(), "the coherent slot uses the pair's chunk allocation");
    }

    #[test]
    fn gd_direct_coherent_stamp_requires_matching_vsharp() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        let pool = PoolInfo { id: 2, base: 0x5000_0000, len: 0x2_0000, memory_entry: None };
        host.memory.mapped(0x7e7b_0000, 0x1_0000, &pool, 0);
        host.memory.mapped(0x8132_0000, 0x1_0000, &pool, 0x1_0000);
        let handle = heap.start;
        let first = [0x7e7b_0180, 16 << 16, 0x1ba, CONSTANT_DWORD3];
        let second = [0x8132_8dc0, 16 << 16, 0x2cb, CONSTANT_DWORD3];
        let generation = crate::descriptor::direct_guest_gen(first);
        assert_eq!(crate::descriptor::direct_guest_gen(second), generation);
        write_guest_slot(&mut records[0], u32::MAX, generation, first);
        let record = record_at(handle);
        assert!(host.mirror_expected_batch(&[(heap.clone(), 0, handle, true, record)]).is_empty());
        assert_eq!(heap.heap.slots[0], [0x5000_0180, 0, 0x1ba0]);

        write_guest_slot(&mut records[0], u32::MAX, generation, second);
        assert_eq!(record_at(handle), record);
        assert!(host.mirror_expected_batch(&[(heap.clone(), 0, handle, true, record)]).is_empty());
        assert_eq!(heap.heap.slots[0], [0x5001_8dc0, 0, 0x2cb0]);
    }

    #[test]
    fn gd_direct_incomplete_publication_keeps_the_active_guest_slot() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding { table_entries: vec![(0, 1)], ..Binding::default() };
        write_guest_slot(&mut records[0], u32::MAX, 1, cbv_vsharp(0x9000_0000, 256));
        host.remirror_tables(&roots, Some(&binding));
        assert!(heap.guest.borrow().has_active_or_fallback());

        let check = records[0][3];
        for invalid in [0, check ^ 2] {
            records[0][3] = invalid;
            host.remirror_tables(&roots, Some(&binding));
            assert!(heap.guest.borrow().has_active_or_fallback());
            assert!(heap.heap.cleared_guest_active.borrow().is_empty());
        }
    }

    #[test]
    fn gd_direct_coherent_typed_uav_can_still_be_promoted() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        write_guest_slot(&mut records[0], u32::MAX - 1, 1, struct_vsharp(0x7000_0400, 8, 16));
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            typed_buffers: true,
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        host.materialize_typed_buffers(&roots, Some(&binding), None);
        assert_eq!(host.typed_views.get(), 1);
        host.translate_guests();
        assert_eq!(heap.heap.slots[0], [0x3000_0400, 0, 128]);
    }

    #[test]
    fn direct_vsharp_overwriting_texture_slot_releases_old_dense_entry() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);

        // Seed slot 3 with a non-direct texture stamp & backend entry.
        host.backend.write_texture(&heap.heap, 3, &0xdead_beef, 0.0);
        heap.mark_mirrored(
            3,
            MirrorStamp::new(
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                host.memory.generation(),
                host.resources_epoch.get(),
                false,
                true,
                false,
                None,
            ),
        );
        assert!(heap.heap.entries.borrow().contains_key(&3));

        // Overwrite slot 3 with a direct-guest CBV.
        write_guest_slot(&mut records[3], u32::MAX, 55, cbv_vsharp(0x7000_0800, 64));
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 4)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));

        assert_eq!(heap.heap.slots[3], [0x3000_0800, 0, 64]);
        assert_eq!(*heap.heap.released.borrow(), vec![3], "old texture ref released");
        assert!(!heap.heap.entries.borrow().contains_key(&3));

        // Overwriting slot 3 again with another direct-guest CBV needs zero release_entries.
        heap.heap.released.borrow_mut().clear();
        write_guest_slot(&mut records[3], u32::MAX, 56, cbv_vsharp(0x7000_0900, 128));
        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(heap.heap.slots[3], [0x3000_0900, 0, 128]);
        assert!(heap.heap.released.borrow().is_empty());
    }

    #[test]
    fn direct_vsharp_falls_back_cleanly_for_unmapped_and_multipool_ranges() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);

        // Map a second pool immediately adjacent to pool 1.
        let pool2 = PoolInfo {
            id: 2,
            base: 0x4000_0000,
            len: 0x1_0000,
            memory_entry: None,
        };
        host.memory.mapped(0x7002_0000, pool2.len, &pool2, 0);

        // Slot 0: multi-pool span crossing 0x7002_0000.
        write_guest_slot(&mut records[0], u32::MAX, 61, cbv_vsharp(0x7001_ff80, 256));
        // Slot 1: unmapped VA.
        write_guest_slot(&mut records[1], u32::MAX, 62, cbv_vsharp(0x9000_0000, 256));
        // Slot 2: valid single-pool CBV in pool 2.
        write_guest_slot(&mut records[2], u32::MAX, 63, cbv_vsharp(0x7002_0100, 64));

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 3)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));

        // Slot 2 was written immediately via the direct coherent path; slots 0 and 1 fell back
        // to GuestHeap for standard span / fallback handling.
        assert_eq!(heap.heap.slots[2], [0x4000_0100, 0, 64]);
        assert!(heap.mirrored.borrow().get(&2).is_some_and(|s| s.is_direct_pool()));
        assert!(heap.mirrored.borrow().get(&0).is_none());
        assert!(heap.mirrored.borrow().get(&1).is_none());
        assert!(heap.guest.borrow().has_active_or_fallback(), "fallback slots claimed by GuestHeap");

        host.translate_guests();
        // Multi-pool slot 0 gets stitched by mirror_direct_guest_fallback on macOS; unmapped slot 1 stays 0.
        assert_eq!(heap.heap.slots[1], [0, 0, 0]);
    }

    #[test]
    fn direct_vsharp_overwriting_active_guest_heap_slot_clears_backend_guest_active() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);

        // Start with an unmapped slot so GuestHeap claims slot 0.
        write_guest_slot(&mut records[0], u32::MAX, 71, cbv_vsharp(0x9000_0000, 256));
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        assert!(heap.guest.borrow().has_active_or_fallback());

        // Now overwrite slot 0 with a valid single-pool CBV -> must deactivate GuestHeap and
        // notify the backend via clear_guest_active.
        write_guest_slot(&mut records[0], u32::MAX, 72, cbv_vsharp(0x7000_0300, 128));
        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(heap.heap.slots[0], [0x3000_0300, 0, 128]);
        assert!(!heap.guest.borrow().has_active_or_fallback());
        assert_eq!(*heap.heap.cleared_guest_active.borrow(), vec![0]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_vsharp_claim_direct_guest_handles_writes_coherently_with_zero_guest_jobs() {
        use crate::descriptor::View;

        let _gd = crate::descriptor::force_gd_direct(true);
        crate::descriptor::drain_direct_guest_handles(|_| {});
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        crate::descriptor::note_shader_visible_view_heap(heap.start, (records.len() * 32) as u64);

        // Push the same handle twice and a second distinct handle via lock-free direct-guest path.
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 4 * 32,
            &View::Constant(0x7000_0500, 256),
            &host.memory,
        ));
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 4 * 32,
            &View::Constant(0x7000_0500, 256),
            &host.memory,
        ));
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 5 * 32,
            &View::Constant(0x7000_1200, 512),
            &host.memory,
        ));

        // Drain without scanning a bound table.
        host.claim_queued_guest_views();
        host.translate_guests();

        assert_eq!(host.backend.compact_calls.get(), 0);
        assert_eq!(host.backend.guest_calls.get(), 0);
        assert!(!heap.guest.borrow().has_active_or_fallback());
        assert_eq!(heap.heap.slots[4], [0x3000_0500, 0, 256]);
        assert_eq!(heap.heap.slots[5], [0x3000_1200, 0, 512]);
        assert!(heap.mirrored.borrow().get(&4).is_some_and(|s| s.is_direct_pool()));
        assert!(heap.mirrored.borrow().get(&5).is_some_and(|s| s.is_direct_pool()));
        crate::descriptor::drain_direct_guest_handles(|_| {});
    }

    #[test]
    fn direct_vsharp_mirror_expected_batch_writes_coherently_with_zero_guest_jobs() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        write_guest_slot(&mut records[3], 1, 1, cbv_vsharp(0x7000_0800, 1024));
        let want: [u8; 12] = unsafe { *(records[3].as_ptr() as *const [u8; 12]) };
        let handle = heap.start + 3 * 32;
        let failed = host.mirror_expected_batch(&[(heap.clone(), 3, handle, true, want)]);
        assert!(failed.is_empty());
        assert_eq!(host.backend.compact_calls.get(), 0);
        assert_eq!(host.backend.guest_calls.get(), 0);
        assert!(!heap.guest.borrow().has_active_or_fallback());
        assert_eq!(heap.heap.slots[3], [0x3000_0800, 0, 1024]);
        assert!(heap.mirrored.borrow().get(&3).is_some_and(|s| s.is_direct_pool()));
    }

    /// Parallel workers skip unchanged direct_pool stamps; slots/stamps match serial classify.
    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_direct_guest_tile_noop_matches_serial_classify_spans_guest() {
        use mirror_cache::PrepMode;

        const N: usize = 512;
        let mutated = [3usize, 64, 200, 400, 511];
        let mut records = vec![[0u32; 8]; N];
        let mut host = NativeHost::new(DirectRecording::default());
        host.guest_mode = PrepMode::On;
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(PrepMode::On);
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 0x2_0000,
            memory_entry: None,
        };
        host.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        let start = records.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, start, N).unwrap();
        *heap.addresses.borrow_mut() =
            Some(Rc::new(addr::Pages::new(&host.backend, N * 32).unwrap()));
        *heap.strides.borrow_mut() = Some(Rc::new(
            addr::Pages::new(&host.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8)
                .unwrap(),
        ));

        let seed_slot = |i: usize| {
            if i % 17 == 0 {
                NULL_VSHARP
            } else {
                cbv_vsharp(0x7000_0000 + ((i as u64) % 0x100) * 256, 256)
            }
        };
        let mutate_slot = |i: usize| cbv_vsharp(0x7000_1000 + (i as u64) * 16, 128);
        for i in 0..N {
            write_guest_slot(&mut records[i], u32::MAX, (i as u32).wrapping_add(1), seed_slot(i));
        }

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, N)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        assert!(
            (0..N).all(|i| heap.mirrored.borrow().get(&i).is_some_and(|s| s.is_direct_pool())),
            "seed remirror must stamp every slot direct_pool"
        );

        for &i in &mutated {
            write_guest_slot(
                &mut records[i],
                u32::MAX,
                (i as u32).wrapping_add(99),
                mutate_slot(i),
            );
        }

        let deps = table_clean::Dependencies {
            memory: host.memory.generation(),
            resources: host.resources_epoch.get(),
            spans: host.spans_made.get(),
        };
        let snap = || -> (Vec<[u64; 3]>, Vec<(usize, [u8; 12], [u64; 2], u8)>) {
            let slots = heap.heap.slots[..N].to_vec();
            let stamps = (0..N)
                .filter_map(|i| {
                    heap.mirrored
                        .borrow()
                        .get(&i)
                        .map(|s| (i, s.record, s.payload, s.flags_u8()))
                })
                .collect();
            (slots, stamps)
        };

        let mut quick_ser = Vec::new();
        let mut hits_ser = Vec::new();
        host.classify_changes_tiled_guest(
            &heap, 0, N, deps, &mut quick_ser, &mut hits_ser, None, PrepMode::On,
        );
        let (slots_ser, stamps_ser) = snap();
        assert!(
            quick_ser.is_empty() && hits_ser.is_empty(),
            "direct coherent path leaves quick empty"
        );
        for &i in &mutated {
            assert_ne!(
                slots_ser[i][2], 256,
                "serial must rewrite mutated slot {i}"
            );
        }

        // Re-seed stamps, re-apply mutations, classify via parallel spans path.
        for i in 0..N {
            write_guest_slot(&mut records[i], u32::MAX, (i as u32).wrapping_add(1), seed_slot(i));
        }
        host.remirror_tables(&roots, Some(&binding));
        for &i in &mutated {
            write_guest_slot(
                &mut records[i],
                u32::MAX,
                (i as u32).wrapping_add(99),
                mutate_slot(i),
            );
        }

        let mut quick_par = Vec::new();
        let mut hits_par = Vec::new();
        host.classify_spans_guest(
            &heap, &[0..N], deps, &mut quick_par, &mut hits_par, None, PrepMode::On,
        );
        let (slots_par, stamps_par) = snap();

        assert!(quick_par.is_empty() && hits_par.is_empty());
        assert_eq!(slots_par, slots_ser, "coherent slot words must match serial");
        assert_eq!(stamps_par, stamps_ser, "mirror stamps must match serial");
        // Helper alone: unchanged stamped seed must noop; mutated must not.
        let head_tail = |i: usize| -> ([u8; 16], [u8; 16]) {
            let p = (start + i as u64 * 32) as *const u8;
            // SAFETY: test owns `records` for the full heap.
            unsafe { (read_volatile_16(p), read_volatile_16(p.add(16))) }
        };
        // After parallel classify, mutated stamps match new tails → noop; prove pre-classify helper
        // on a fresh seed stamp vs mutated bytes via a dedicated slot.
        let probe = 7usize;
        write_guest_slot(
            &mut records[probe],
            u32::MAX,
            (probe as u32).wrapping_add(1),
            seed_slot(probe),
        );
        host.remirror_tables(&roots, Some(&binding));
        let stamp = heap.mirrored.borrow().get(&probe).cloned();
        let (h0, t0) = head_tail(probe);
        assert!(direct_guest_tile_noop(
            h0,
            t0,
            stamp.as_ref(),
            host.mem_dep_floor.get(),
            host.memory.generation(),
        ));
        write_guest_slot(
            &mut records[probe],
            u32::MAX,
            (probe as u32).wrapping_add(99),
            mutate_slot(probe),
        );
        let (h1, t1) = head_tail(probe);
        assert!(!direct_guest_tile_noop(
            h1,
            t1,
            stamp.as_ref(),
            host.mem_dep_floor.get(),
            host.memory.generation(),
        ));
        let _ = records;
    }

    #[test]
    fn direct_vsharp_batch_skips_unchanged_and_mirrors_mutated_or_mem_gen_bump() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        let binding = Binding {
            table_entries: vec![(0, 4)],
            ..Binding::default()
        };
        let roots = [Some(Root::Table(heap.clone(), 0))];

        // Slot 0: live single-pool CBV. Slot 1: NULL_VSHARP.
        write_guest_slot(&mut records[0], u32::MAX, 1, cbv_vsharp(0x7000_0400, 256));
        write_guest_slot(&mut records[1], u32::MAX, 2, NULL_VSHARP);
        host.remirror_tables(&roots, Some(&binding));

        assert_eq!(heap.heap.slots[0], [0x3000_0400, 0, 256]);
        assert_eq!(heap.heap.slots[1], [0, 0, 0]);
        assert_eq!(heap.title_views.borrow().get(&0), Some(&(0x7000_0400, 256, None)));
        assert!(heap.title_views.borrow().get(&1).is_none());
        assert!(!heap.is_cleared_zero(0));
        assert!(heap.is_cleared_zero(1));

        // Poison slot 0 in the backend behind the host's back; an unchanged classify pass must skip
        // redundant writes completely (leaving the sentinel untouched).
        // SAFETY: test owns the single-threaded coherent heap backing.
        let slot0_ptr = heap.heap.slots.as_ptr() as *mut [u64; 3];
        unsafe { slot0_ptr.write([0xDEAD, 0, 0xBEEF]) };
        let deps = host.batch_dependencies();
        let (mut quick, mut hits) = (Vec::new(), Vec::new());
        host.classify_changes_tiled_guest(&heap, 0, 4, deps, &mut quick, &mut hits, None, PrepMode::On);
        assert!(quick.is_empty());
        assert_eq!(heap.heap.slots[0], [0xDEAD, 0, 0xBEEF], "unchanged slot must skip redundant write");

        // Mutating slot 0's V# payload must re-mirror immediately and update title_views.
        write_guest_slot(&mut records[0], u32::MAX, 3, cbv_vsharp(0x7000_0800, 512));
        host.classify_changes_tiled_guest(&heap, 0, 4, deps, &mut quick, &mut hits, None, PrepMode::On);
        assert!(quick.is_empty());
        assert_eq!(heap.heap.slots[0], [0x3000_0800, 0, 512]);
        assert_eq!(heap.title_views.borrow().get(&0), Some(&(0x7000_0800, 512, None)));

        // Bumping mem_dep_floor above the stamp's memory gen must force re-mirror even when bytes
        // are unchanged.
        unsafe { slot0_ptr.write([0xCAFE, 0, 0xBABE]) };
        let next_gen = host.memory.generation() + 1;
        host.mem_dep_floor.set(next_gen);
        let bumped_deps = table_clean::Dependencies { memory: next_gen, ..deps };
        host.classify_changes_tiled_guest(&heap, 0, 4, bumped_deps, &mut quick, &mut hits, None, PrepMode::On);
        assert!(quick.is_empty());
        assert_eq!(
            heap.heap.slots[0],
            [0x3000_0800, 0, 512],
            "mem_dep_floor / mem_gen bump must force re-mirror of unchanged direct slot"
        );

        // Overwriting slot 0 with a foreign record clears title_views, sets cleared_zero, caches
        // foreign miss, and skips repeat scans.
        records[0] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0, 0, 0, 0, 0];
        host.remirror_tables(&roots, Some(&binding));
        assert!(heap.title_views.borrow().get(&0).is_none());
        assert!(heap.is_cleared_zero(0));
        let rec0: [u8; 12] = [
            0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55, 0xCC, 0xBB, 0xAA, 0x99,
        ];
        assert!(host.foreign_miss_hit(&rec0));
        quick.clear();
        hits.clear();
        host.classify_changes_tiled_guest(&heap, 0, 4, bumped_deps, &mut quick, &mut hits, None, PrepMode::On);
        assert!(quick.is_empty(), "repeated foreign slot must skip after cleared_zero + foreign_miss");
        let _ = records;
    }
}
