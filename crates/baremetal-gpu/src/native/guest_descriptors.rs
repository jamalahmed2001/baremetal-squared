//! Submission preparation for guest resource descriptors (#46).

use super::*;
#[cfg(target_os = "macos")]
use baremetal_backend::guest_descriptor::GuestDifferenceKind;
pub(in crate::native) use baremetal_backend::guest_descriptor::Slot;
use baremetal_backend::guest_descriptor::{
    GuestCompactEntry, GuestCompactJob, GuestEntry, check_word, is_view_tag, is_view_tag_bytes,
    view_range,
};

#[cfg(all(test, target_os = "macos"))]
pub(super) fn take_guest_slots() -> u64 {
    GUEST_SLOTS.with(Cell::take)
}

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    static GUEST_SLOTS: Cell<u64> = const { Cell::new(0) };
}

#[derive(Default)]
struct Bits(Vec<u64>);

impl Bits {
    #[inline]
    fn contains(&self, index: usize) -> bool {
        self.0
            .get(index / 64)
            .is_some_and(|&word| (word & (1 << (index % 64))) != 0)
    }

    #[inline]
    fn set(&mut self, index: usize) -> bool {
        let word = index / 64;
        if word >= self.0.len() {
            self.0.resize(word + 1, 0);
        }
        let bit = 1 << (index % 64);
        let added = self.0[word] & bit == 0;
        self.0[word] |= bit;
        added
    }

    #[inline]
    fn take(&mut self, index: usize) -> bool {
        let bit = 1 << (index % 64);
        self.0.get_mut(index / 64).is_some_and(|word| {
            let had = *word & bit != 0;
            *word &= !bit;
            had
        })
    }

    fn indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().enumerate().flat_map(|(i, &word)| {
            let mut bits = word;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                Some(i as u32 * 64 + bit)
            })
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GuestClaim {
    /// Newly activated as guest, or guest slot bytes changed (may need stamp/pending cleanup).
    Guest,
    /// Already active with identical slot bytes — skip stamp/pending HashMap work.
    GuestKept,
    Cpu,
    ClearAndCpu,
}

impl GuestClaim {
    #[inline]
    pub(super) fn is_guest(self) -> bool {
        matches!(self, Self::Guest | Self::GuestKept)
    }
}

#[derive(Default)]
pub(in crate::native) struct GuestHeap {
    guest_dirty: Bits,
    dirty_list: Vec<u32>,
    last: Vec<Slot>,
    entries: Vec<GuestEntry>,
    compact_entries: Vec<GuestCompactEntry>,
    guest_fallback: HashMap<usize, Slot>,
    fallback_bits: Bits,
    fallback_count: usize,
    active: Bits,
    active_count: usize,
    generation: Option<u64>,
}

impl GuestHeap {
    #[inline]
    pub(super) fn mark_dirty(&mut self, index: usize) {
        if self.guest_dirty.set(index) {
            self.dirty_list.push(index as u32);
        }
    }

    #[inline(always)]
    pub(super) fn is_active(&self, index: usize) -> bool {
        self.active_count != 0 && self.active.contains(index)
    }

    #[inline]
    pub(super) fn active_count(&self) -> usize {
        self.active_count
    }

    #[cfg(test)]
    pub(super) fn active_indices_for_test(&self) -> Vec<u32> {
        self.active.indices().collect()
    }

    /// True when [`Self::claim_non_guest`] may mutate state or return [`GuestClaim::ClearAndCpu`].
    #[inline(always)]
    pub(super) fn needs_non_guest_claim(&self, index: usize) -> bool {
        self.is_active(index)
            || (self.fallback_count != 0 && self.fallback_bits.contains(index))
    }

    /// Read-only peek for parallel remirror: same predicate as [`GuestClaim::GuestKept`].
    #[inline(always)]
    pub(super) fn is_guest_kept(&self, index: usize, slot: &Slot, mode: PrepMode) -> bool {
        mode == PrepMode::On
            && self.active.contains(index)
            && index < self.last.len()
            && same_slot(&self.last[index], slot)
    }

    /// Read-only: fallback hit that claim_slot returns Cpu for without mutating.
    #[inline(always)]
    pub(super) fn fallback_cpu_unchanged(&self, index: usize, slot: &Slot) -> bool {
        self.fallback_count != 0
            && self.fallback_bits.contains(index)
            && self.guest_fallback.get(&index).is_some_and(|prev| prev == slot)
    }

    fn deactivate(&mut self, index: usize) -> bool {
        if self.active_count == 0 || !self.active.take(index) {
            return false;
        }
        self.active_count -= 1;
        self.guest_dirty.take(index);
        self.last[index] = [0; 32];
        true
    }

    #[inline]
    pub(super) fn claim_non_guest(&mut self, index: usize, tag: u32, mode: PrepMode) -> GuestClaim {
        if self.fallback_count != 0 && self.fallback_bits.take(index) {
            self.fallback_count -= 1;
            self.guest_fallback.remove(&index);
        }
        if self.deactivate(index) && !is_view_tag(tag) && mode == PrepMode::On {
            return GuestClaim::ClearAndCpu;
        }
        GuestClaim::Cpu
    }

    fn mappings_changed(&mut self, changed: Option<&[(usize, usize)]>) {
        let Some(changed) = changed else {
            for index in self.active.indices() {
                if self.guest_dirty.set(index as usize) {
                    self.dirty_list.push(index);
                }
            }
            return;
        };
        if changed.is_empty() || self.active_count == 0 {
            return;
        }
        let min_start = changed[0].0 as u64;
        let max_end = changed.iter().map(|&(_, e)| e as u64).max().unwrap_or(0);
        for index in self.active.indices() {
            let idx = index as usize;
            let (start, len) = view_range(&self.last[idx]);
            let end = start.saturating_add(len);
            if end <= min_start || start >= max_end {
                continue;
            }
            let i = changed.partition_point(|&(_, e)| e <= start as usize);
            if changed
                .get(i)
                .is_some_and(|&(s, _)| (s as u64) < end)
                && self.guest_dirty.set(idx)
            {
                self.dirty_list.push(index);
            }
        }
    }

    #[inline]
    pub(super) fn claim_slot(&mut self, index: usize, slot: &Slot, mode: PrepMode) -> GuestClaim {
        let tag = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
        let check = u32::from_le_bytes([slot[12], slot[13], slot[14], slot[15]]);
        if !is_view_tag(tag) || check == 0 {
            return self.claim_non_guest(index, tag, mode);
        }
        if self.fallback_count != 0 && self.fallback_bits.contains(index) {
            if self.guest_fallback.get(&index).is_some_and(|prev| prev == slot) {
                return GuestClaim::Cpu;
            }
            self.fallback_count -= 1;
            self.guest_fallback.remove(&index);
            self.fallback_bits.take(index);
        }
        // Unchanged active guest: compare two u128 words against `last` — no Option, no Slot copy.
        if self.active.contains(index)
            && index < self.last.len()
            && same_slot(&self.last[index], slot)
        {
            return if mode == PrepMode::On {
                GuestClaim::GuestKept
            } else {
                GuestClaim::Cpu
            };
        }
        if check == check_word(&slot[16..]) {
            if index >= self.last.len() {
                self.last.resize(index + 1, [0; 32]);
            }
            self.last[index] = *slot;
            if self.guest_dirty.set(index) {
                self.dirty_list.push(index as u32);
            }
            if self.active.set(index) {
                self.active_count += 1;
            }
            return if mode == PrepMode::On {
                GuestClaim::Guest
            } else {
                GuestClaim::Cpu
            };
        }
        self.deactivate(index);
        GuestClaim::Cpu
    }
}

/// Whether two guest slots are identical: two integer compares, not a byte loop.
#[inline(always)]
fn same_slot(a: &Slot, b: &Slot) -> bool {
    let words = |s: &Slot| {
        (
            u128::from_ne_bytes(s[..16].try_into().expect("16 bytes")),
            u128::from_ne_bytes(s[16..].try_into().expect("16 bytes")),
        )
    };
    words(a) == words(b)
}

impl<B: DescriptorBackend> NativeHost<B> {
    #[inline]
    pub(super) fn guest_heap(&self, heap: &NativeHeap<B>) -> bool {
        self.guest_mode != PrepMode::Off
            && heap.kind == HeapKind::Resource
            && heap.start != 0
            && addr::fits(heap.count)
            && !matches!(heap.records.get(), super::super::list::Records::Released)
    }

    #[inline]
    pub(super) fn guest_slot(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        readable: bool,
    ) -> Option<Slot> {
        if index >= heap.count || !self.guest_heap(heap) {
            return None;
        }
        self.read_guest_slot(heap, index, readable)
    }

    #[inline]
    fn read_guest_slot(&self, heap: &NativeHeap<B>, index: usize, readable: bool) -> Option<Slot> {
        let ptr = (heap.start + index as u64 * 32) as *const Slot;
        if readable {
            // SAFETY: the caller checked readability of the live heap containing this index.
            Some(unsafe { ptr.read_volatile() })
        } else {
            let mut slot = [0; 32];
            super::super::safe_read(ptr.cast(), &mut slot).then_some(slot)
        }
    }

    #[inline]
    pub(super) fn scan_record(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        loads: bool,
        span: Option<&[u8]>,
        guest_heap: bool,
    ) -> ([u8; 12], bool, Option<Slot>) {
        if !loads && let Some(bytes) = span {
            return (
                bytes[..12].try_into().expect("12 bytes"),
                true,
                (guest_heap && is_view_tag_bytes(&bytes[..4]) && bytes[12..16] != [0; 4])
                    .then(|| bytes.try_into().expect("32 bytes")),
            );
        }
        if guest_heap && index < heap.count {
            let ptr = (heap.start + index as u64 * 32) as *const u8;
            if loads {
                // Read header + check word (16 bytes) first; read V# (bytes 16..32) only for guest slots.
                // SAFETY: caller verified the live heap's readability and `index < heap.count`.
                let head = unsafe { ptr.cast::<[u8; 16]>().read_volatile() };
                let record: [u8; 12] = head[..12].try_into().expect("12 bytes");
                let slot = (is_view_tag_bytes(&head[..4]) && head[12..16] != [0; 4]).then(|| {
                    // SAFETY: `index < heap.count` guarantees bytes 16..32 are within the same live slot.
                    let tail = unsafe { ptr.cast::<[u8; 16]>().add(1).read_volatile() };
                    let mut slot = std::mem::MaybeUninit::<Slot>::uninit();
                    // SAFETY: both halves written before assume_init.
                    unsafe {
                        std::ptr::copy_nonoverlapping(head.as_ptr(), slot.as_mut_ptr().cast(), 16);
                        std::ptr::copy_nonoverlapping(
                            tail.as_ptr(),
                            slot.as_mut_ptr().cast::<u8>().add(16),
                            16,
                        );
                        slot.assume_init()
                    }
                });
                return (record, true, slot);
            } else if let Some(slot) = self.read_guest_slot(heap, index, false) {
                let is_guest = is_view_tag_bytes(&slot[..4]) && slot[12..16] != [0; 4];
                return (
                    slot[..12].try_into().expect("12 bytes"),
                    true,
                    is_guest.then_some(slot),
                );
            }
        }
        let handle = heap.start + index as u64 * Self::step(heap.kind);
        let (record, read) = if loads {
            // SAFETY: the caller's readable range covers the heap, including this index.
            (unsafe { record_loaded(handle) }, true)
        } else {
            #[cfg(target_os = "macos")]
            let _read = Timer::counted(Metric::SafeRead, Metric::SafeReads);
            record_read(handle)
        };
        (record, read, None)
    }

    /// Handles both guest-slot claims and non-guest deactivations (`slot == None`).
    pub(super) fn guest_claim_or_clear(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        slot: Option<Slot>,
    ) -> bool {
        if !self.guest_heap(heap) || index >= heap.count {
            return false;
        }
        let claim = {
            let mut guest = heap.guest.borrow_mut();
            let claim = match slot {
                Some(ref slot) => guest.claim_slot(index, slot, self.guest_mode),
                None => {
                    let tag = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                    guest.claim_non_guest(index, tag, self.guest_mode)
                }
            };
            // Fresh guest claims only: kept slots already cleared stamps on first claim.
            if claim == GuestClaim::Guest && heap.mirrored.borrow().contains_key(&index) {
                guest.mark_dirty(index);
            }
            claim
        };
        if claim == GuestClaim::ClearAndCpu {
            self.clear_guest_entry(heap, index);
        }
        claim.is_guest()
    }

    pub(super) fn clear_guest_entry(&self, heap: &NativeHeap<B>, index: usize) {
        self.clear_slot_to_null(heap, index);
        if let Some(pages) = &*heap.addresses.borrow() {
            pages.write_at(8 * index, &[0; 8]);
        }
        if let Some(pages) = &*heap.strides.borrow() {
            Self::write_stride_words(pages, index, 0, 0);
        }
    }

    pub(super) fn forget_guest_stamps(&self, heap: &NativeHeap<B>, indices: &[usize]) {
        if indices.is_empty() {
            return;
        }
        let mut released = Vec::new();
        let mut need_cleanup = Vec::new();
        {
            let mut mirrored = heap.mirrored.borrow_mut();
            let mut pending = heap.pending_mirror.borrow_mut();
            for &index in indices {
                let prev = mirrored.remove(&index);
                let had_pending = pending.remove(&index).is_some();
                if let Some(stamp) = prev {
                    released.push(index);
                    if !stamp.quick_buffer() {
                        need_cleanup.push(index);
                    }
                } else if !had_pending {
                    continue;
                }
            }
        }
        if !released.is_empty() {
            let mut title = heap.title_views.borrow_mut();
            if !title.is_empty() {
                for &index in &released {
                    title.remove(&index);
                }
            }
        }
        if !need_cleanup.is_empty() {
            let mut typed = heap.typed_pending.borrow_mut();
            let mut images = heap.images.borrow_mut();
            let mut spanned = heap.spanned.borrow_mut();
            let mut unmapped = heap.unmapped.borrow_mut();
            let mut own = heap.own_buffers.borrow_mut();
            let mut uavs = heap.twin_uavs.borrow_mut();
            let mut srvs = heap.twin_srvs.borrow_mut();
            let mut depth = heap.depth_srvs.borrow_mut();
            let has_views = !(spanned.is_empty()
                && unmapped.is_empty()
                && own.of.is_empty()
                && uavs.is_empty()
                && srvs.is_empty()
                && depth.is_empty());
            for &index in &need_cleanup {
                if has_views {
                    if !spanned.is_empty() {
                        spanned.remove(&index);
                    }
                    if !unmapped.is_empty() {
                        unmapped.remove(&index);
                    }
                    if !own.of.is_empty() {
                        own.of.remove(&index);
                    }
                    if !uavs.is_empty() {
                        uavs.remove(&index);
                    }
                    if !srvs.is_empty() {
                        srvs.remove(&index);
                    }
                    if !depth.is_empty() {
                        depth.remove(&index);
                    }
                }
                if typed.has_slot_metadata(index) {
                    typed.set(index, false, false);
                }
                images.of.remove(&index);
            }
        }
        if !released.is_empty() {
            self.backend.release_entries(&heap.heap, &released);
        }
    }

    pub(super) fn forget_guest_stamp(&self, heap: &NativeHeap<B>, index: usize) {
        if !heap.mirrored.borrow().contains_key(&index)
            && !heap.pending_mirror.borrow().contains_key(&index)
        {
            return;
        }
        self.forget_guest_stamps(heap, &[index]);
    }

    pub(super) fn translate_guests(&self) {
        if self.guest_mode == PrepMode::Off {
            return;
        }
        let generation = self.memory.generation();
        for heap in self.heaps.borrow().clone() {
            if self.guest_heap(&heap) {
                self.translate_guest_heap(&heap, generation);
            }
        }
    }

    fn translate_guest_heap(&self, heap: &NativeHeap<B>, generation: u64) {
        if heap.guest.borrow().last.is_empty() {
            return;
        }
        let readable = std::cell::OnceCell::new();
        let readable = || *readable.get_or_init(|| self.records_readable(heap));
        let feedback = self.backend.take_guest_feedback(&heap.heap);
        #[cfg(target_os = "macos")]
        self.report_guest_differences(heap, &feedback);
        if !feedback.rejected.is_empty() {
            self.mirror_guest_fallback(heap, feedback.rejected, readable());
        }
        if !feedback.rejected_compact.is_empty() {
            self.mirror_guest_fallback_compact(heap, feedback.rejected_compact, readable());
        }

        let mut guest = heap.guest.borrow_mut();
        if let Some(seen) = guest.generation.replace(generation)
            && seen != generation
        {
            guest.mappings_changed(self.memory.changed_since(seen).as_deref());
        }
        let mut dirty_list = std::mem::take(&mut guest.dirty_list);
        if self.guest_mode == PrepMode::On {
            let mut compact = std::mem::take(&mut guest.compact_entries);
            compact.clear();
            let mut max_index = 0u32;
            for index in dirty_list.drain(..) {
                let idx = index as usize;
                if guest.guest_dirty.take(idx) {
                    max_index = max_index.max(index);
                    let slot = &guest.last[idx];
                    let w = |i: usize| {
                        u32::from_le_bytes(slot[16 + i * 4..20 + i * 4].try_into().unwrap())
                    };
                    compact.push(GuestCompactEntry {
                        index,
                        v: [w(0), w(1), w(2), w(3)],
                    });
                }
            }
            guest.dirty_list = dirty_list;
            #[cfg(target_os = "macos")]
            let slots = compact.len() as u64;
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::GuestSlots, slots);
            #[cfg(all(test, target_os = "macos"))]
            GUEST_SLOTS.with(|total| total.set(total.get() + slots));
            let table = if compact.is_empty() {
                None
            } else {
                self.memory_table(heap)
                    .and_then(|table| self.write_pairs(heap).map(|()| table))
                    .ok()
            };
            let pairs_first = addr::pair_index(heap.count as u32, 0);
            let compact_fallback = if compact.is_empty() {
                self.backend.translate_guest_compact(
                    &heap.heap,
                    &GuestCompactJob {
                        entries: &[],
                        max_index: 0,
                        table: None,
                        pairs_first,
                        addresses: None,
                        strides: None,
                    },
                )
            } else if let Some(ref table) = table {
                let addresses = heap.addresses.borrow();
                let strides = heap.strides.borrow();
                self.backend.translate_guest_compact(
                    &heap.heap,
                    &GuestCompactJob {
                        entries: &compact,
                        max_index,
                        table: Some(table.buf.as_ref()),
                        pairs_first,
                        addresses: addresses.as_ref().map(|p| p.buf.as_ref()),
                        strides: strides.as_ref().map(|p| p.buf.as_ref()),
                    },
                )
            } else {
                Some(compact.iter().map(|entry| entry.index).collect())
            };
            if let Some(fallback) = compact_fallback {
                if !fallback.is_empty() && table.is_none() {
                    #[cfg(target_os = "macos")]
                    frame_time::count(Metric::GuestFallback, fallback.len() as u64);
                }
                let fallback_slots: Vec<(u32, Slot)> = fallback
                    .into_iter()
                    .filter_map(|index| Some((index, *guest.last.get(index as usize)?)))
                    .collect();
                drop(guest);
                if !fallback_slots.is_empty() {
                    self.mirror_guest_fallback(heap, fallback_slots, readable());
                }
                heap.guest.borrow_mut().compact_entries = compact;
                return;
            }
            // Mock backends (e.g. Recording in unit tests) don't implement translate_guest_compact:
            // reuse the full GuestEntry path.
            let mut entries = std::mem::take(&mut guest.entries);
            entries.clear();
            entries.extend(compact.iter().map(|c| GuestEntry {
                index: c.index,
                slot: guest.last[c.index as usize],
            }));
            entries.sort_unstable_by_key(|e| e.index);
            guest.compact_entries = compact;
            drop(guest);
            let fallback = if entries.is_empty() {
                self.backend.translate_guest(
                    &heap.heap,
                    &GuestJob {
                        entries: &[],
                        table: None,
                        pairs_first,
                        addresses: None,
                        strides: None,
                        verify: false,
                    },
                )
            } else if let Some(table) = table {
                let addresses = heap.addresses.borrow();
                let strides = heap.strides.borrow();
                self.backend.translate_guest(
                    &heap.heap,
                    &GuestJob {
                        entries: &entries,
                        table: Some(table.buf.as_ref()),
                        pairs_first,
                        addresses: addresses.as_ref().map(|p| p.buf.as_ref()),
                        strides: strides.as_ref().map(|p| p.buf.as_ref()),
                        verify: false,
                    },
                )
            } else {
                #[cfg(target_os = "macos")]
                frame_time::count(Metric::GuestFallback, entries.len() as u64);
                entries.iter().map(|entry| entry.index).collect()
            };
            if !fallback.is_empty() {
                self.mirror_guest_fallback(
                    heap,
                    fallback.into_iter().filter_map(|index| {
                        let at = entries
                            .binary_search_by_key(&index, |entry| entry.index)
                            .ok()?;
                        Some((index, entries[at].slot))
                    }),
                    readable(),
                );
            }
            heap.guest.borrow_mut().entries = entries;
            return;
        }

        let mut entries = std::mem::take(&mut guest.entries);
        entries.clear();
        if !dirty_list.is_empty() {
            dirty_list.sort_unstable();
            for index in dirty_list.drain(..) {
                let idx = index as usize;
                if guest.guest_dirty.take(idx) {
                    entries.push(GuestEntry {
                        index,
                        slot: guest.last[idx],
                    });
                }
            }
        }
        guest.dirty_list = dirty_list;
        #[cfg(target_os = "macos")]
        let slots = entries.len() as u64;
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::GuestSlots, slots);
        #[cfg(all(test, target_os = "macos"))]
        GUEST_SLOTS.with(|total| total.set(total.get() + slots));
        let table = if entries.is_empty() {
            None
        } else {
            self.memory_table(heap)
                .and_then(|table| self.write_pairs(heap).map(|()| table))
                .ok()
        };
        let fallback = if entries.is_empty() {
            self.backend.translate_guest(
                &heap.heap,
                &GuestJob {
                    entries: &[],
                    table: None,
                    pairs_first: addr::pair_index(heap.count as u32, 0),
                    addresses: None,
                    strides: None,
                    verify: self.guest_mode == PrepMode::Verify,
                },
            )
        } else if let Some(table) = table {
            let addresses = heap.addresses.borrow();
            let strides = heap.strides.borrow();
            self.backend.translate_guest(
                &heap.heap,
                &GuestJob {
                    entries: &entries,
                    table: Some(table.buf.as_ref()),
                    pairs_first: addr::pair_index(heap.count as u32, 0),
                    addresses: addresses.as_ref().map(|p| p.buf.as_ref()),
                    strides: strides.as_ref().map(|p| p.buf.as_ref()),
                    verify: self.guest_mode == PrepMode::Verify,
                },
            )
        } else {
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::GuestFallback, entries.len() as u64);
            entries.iter().map(|entry| entry.index).collect()
        };
        drop(guest);
        if !fallback.is_empty() {
            self.mirror_guest_fallback(
                heap,
                fallback.into_iter().filter_map(|index| {
                    let at = entries
                        .binary_search_by_key(&index, |entry| entry.index)
                        .ok()?;
                    Some((index, entries[at].slot))
                }),
                readable(),
            );
        }
        heap.guest.borrow_mut().entries = entries;
    }

    #[cfg(target_os = "macos")]
    fn report_guest_differences(&self, heap: &NativeHeap<B>, feedback: &GuestFeedback) {
        if feedback.cpu_pending.is_empty() && feedback.differences.is_empty() {
            return;
        }
        let views = crate::descriptor::view_records();
        let resources = self.resources.borrow();
        let pending = heap.pending_mirror.borrow();
        let mirrored = heap.mirrored.borrow();
        let metrics = [
            (Metric::GuestPendingDead, "dead-view"),
            (Metric::GuestPendingUnregistered, "unregistered"),
            (Metric::GuestPendingDeferred, "pending-mirror"),
            (Metric::GuestPendingNever, "never-mirrored"),
        ];
        let reason = |entry: &GuestEntry| {
            let record = entry.slot[..12].try_into().expect("record");
            let nothing = match views.get(record) {
                Err(err) => Nothing::of(err),
                Ok(view) => Nothing::undecoded(&view, &resources),
            };
            let index = entry.index as usize;
            match nothing {
                Nothing::DeadView => 0,
                Nothing::Unregistered => 1,
                // A mirror can finish between the GPU comparison and this feedback read.
                _ if pending.get(&index).is_some_and(|p| p.0 == record)
                    || mirrored.get(&index).is_some_and(|s| s.record == record) =>
                {
                    2
                }
                _ => 3,
            }
        };
        let mut counts = [0; 4];
        for entry in &feedback.cpu_pending {
            counts[reason(entry)] += 1;
        }
        for ((metric, _), count) in metrics.into_iter().zip(counts) {
            frame_time::count(metric, count);
        }
        static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        for diff in &feedback.differences {
            if LOGGED.load(std::sync::atomic::Ordering::Relaxed) >= 64
                || LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 64
            {
                break;
            }
            let reason = match diff.kind {
                GuestDifferenceKind::GpuDiffers => "gpu-differs",
                GuestDifferenceKind::SizeDiffers => "size-differs",
                GuestDifferenceKind::CpuPending => metrics[reason(&diff.entry)].1,
            };
            tracing::warn!(
                slot = diff.entry.index, reason, gpu = ?diff.gpu, cpu = ?diff.cpu,
                "Metal guest descriptor mismatch (#46)"
            );
        }
    }

    fn mirror_guest_fallback(
        &self,
        heap: &NativeHeap<B>,
        rejected: impl IntoIterator<Item = (u32, Slot)>,
        readable: bool,
    ) {
        for (index, slot) in rejected {
            let index = index as usize;
            if self.guest_slot(heap, index, readable) != Some(slot) {
                continue;
            }
            let mut guest = heap.guest.borrow_mut();
            if guest.fallback_bits.set(index) {
                guest.fallback_count += 1;
            }
            if guest.guest_fallback.insert(index, slot) == Some(slot) {
                continue;
            }
            guest.deactivate(index);
            drop(guest);
            self.clean_tables.invalidate(heap.start, index, index + 1);
            let record = slot[..12].try_into().expect("record");
            let (memory, epoch) = (self.memory.generation(), self.resources_epoch.get());
            if !self.mirror_current(heap, index, record, memory, epoch) {
                let _ = self.mirror_record(heap, index, record, memory, epoch);
            }
        }
    }

    fn mirror_guest_fallback_compact(
        &self,
        heap: &NativeHeap<B>,
        rejected: impl IntoIterator<Item = (u32, [u32; 4])>,
        readable: bool,
    ) {
        for (index, v) in rejected {
            let index = index as usize;
            let Some(slot) = self.guest_slot(heap, index, readable) else {
                continue;
            };
            let v_bytes = [
                v[0].to_le_bytes(),
                v[1].to_le_bytes(),
                v[2].to_le_bytes(),
                v[3].to_le_bytes(),
            ];
            let expected: [u8; 16] = std::array::from_fn(|i| v_bytes[i / 4][i % 4]);
            if slot[16..32] != expected {
                continue;
            }
            let mut guest = heap.guest.borrow_mut();
            if guest.fallback_bits.set(index) {
                guest.fallback_count += 1;
            }
            if guest.guest_fallback.insert(index, slot) == Some(slot) {
                continue;
            }
            guest.deactivate(index);
            drop(guest);
            self.clean_tables.invalidate(heap.start, index, index + 1);
            let record = slot[..12].try_into().expect("record");
            let (memory, epoch) = (self.memory.generation(), self.resources_epoch.get());
            if !self.mirror_current(heap, index, record, memory, epoch) {
                let _ = self.mirror_record(heap, index, record, memory, epoch);
            }
        }
    }
}
