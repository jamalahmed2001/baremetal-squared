//! Submission preparation for guest resource descriptors (#46).

use super::*;
#[cfg(target_os = "macos")]
use baremetal_backend::guest_descriptor::GuestDifferenceKind;
pub(in crate::native) use baremetal_backend::guest_descriptor::Slot;
use baremetal_backend::guest_descriptor::{
    CONSTANT_DWORD3, GuestCompactEntry, GuestCompactJob, GuestEntry, VIEW_TAG, slot_check,
    valid_slot, view_range,
};

#[inline]
pub(super) fn direct_record(record: &[u8; 12]) -> bool {
    #[cfg(target_os = "macos")]
    { crate::descriptor::is_direct_guest_record(record) }
    #[cfg(not(target_os = "macos"))]
    { let _ = record; false }
}

/// A reader can see the direct header while its publisher is replacing the payload.
#[cfg(target_os = "macos")]
pub(super) fn unpublished_direct(record: [u8; 12], slot: Option<&Slot>) -> bool {
    direct_record(&record) && slot.is_none_or(|s| s[..12] != record || !valid_slot(s))
}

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

    #[inline]
    fn clear(&mut self) {
        self.0.fill(0);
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

    #[inline]
    fn any_in_range(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        let first = start >> 6;
        if first >= self.0.len() {
            return false;
        }
        let raw_last = (end - 1) >> 6;
        let last = raw_last.min(self.0.len() - 1);
        for w in first..=last {
            let mut bits = self.0[w];
            if w == first {
                bits &= !0u64 << (start & 63);
            }
            if w == raw_last && (end & 63) != 0 {
                bits &= (1u64 << (end & 63)) - 1;
            }
            if bits != 0 {
                return true;
            }
        }
        false
    }

    #[inline]
    fn has_any_in_range(&self, start: usize, end: usize) -> bool {
        self.any_in_range(start, end)
    }

    #[cfg(target_os = "macos")]
    fn for_each_in_range(&self, start: usize, end: usize, mut f: impl FnMut(usize)) {
        if start >= end || start / 64 >= self.0.len() { return; }
        let (first, raw_last) = (start / 64, (end - 1) / 64);
        for w in first..=raw_last.min(self.0.len() - 1) {
            let mut bits = self.0[w];
            if w == first { bits &= !0u64 << (start & 63); }
            if w == raw_last && (end & 63) != 0 { bits &= (1u64 << (end & 63)) - 1; }
            while bits != 0 {
                f(w * 64 + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    fn has_any_in_mask(&self, start: usize, end: usize, mut mask: u64) -> bool {
        if mask == 0 {
            return false;
        }
        let end = end.min(self.0.len() * 64);
        if start >= end {
            return false;
        }
        let span = end - start;
        if span < 64 {
            mask &= (1u64 << span) - 1;
            if mask == 0 {
                return false;
            }
        }
        let w = start >> 6;
        let shift = start & 63;
        if (self.0[w] & (mask << shift)) != 0 {
            return true;
        }
        if shift != 0 {
            let hi_mask = mask >> (64 - shift);
            if hi_mask != 0 && w + 1 < self.0.len() && (self.0[w + 1] & hi_mask) != 0 {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod bits_range_tests {
    use super::Bits;

    #[test]
    fn range_queries_do_not_mask_clamped_final_word() {
        let mut b = Bits::default();
        b.set(100); // allocates 2 words (bits 0..128)
        assert!(b.any_in_range(64, 129));
        assert!(b.any_in_range(100, 200));
        assert!(!b.any_in_range(101, 200));
        #[cfg(target_os = "macos")]
        {
            let mut seen = Vec::new();
            b.for_each_in_range(64, 129, |i| seen.push(i));
            assert_eq!(seen, vec![100]);
        }
    }
}

#[cfg(target_os = "macos")]
#[inline]
pub(super) fn is_typed_candidate_v(tail: &[u8; 16]) -> bool {
    let v3 = u32::from_le_bytes([tail[12], tail[13], tail[14], tail[15]]);
    let v1 = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
    v3 != CONSTANT_DWORD3 && ((v3 >> 28) & 3) != 3 && matches!((v1 >> 16) & 0x3fff, 4 | 8 | 16)
}

#[cfg(target_os = "macos")]
pub(super) struct DirectTypedCache<D> {
    floor: u64,
    hot: CacheMap<([u32; 4], bool), (D, bool, u64, u64)>,
    cold: CacheMap<([u32; 4], bool), (D, bool, u64, u64)>,
}

#[cfg(target_os = "macos")]
impl<D> Default for DirectTypedCache<D> {
    fn default() -> Self {
        Self {
            floor: 0,
            hot: CacheMap::default(),
            cold: CacheMap::default(),
        }
    }
}

#[cfg(target_os = "macos")]
impl<D> DirectTypedCache<D> {
    const LIMIT: usize = 4096;

    pub(super) fn clear(&mut self) {
        self.hot.clear();
        self.cold.clear();
    }

    pub(super) fn evict_overlapping(&mut self, touched: impl Fn(&(u64, u64)) -> bool) {
        if !self.hot.is_empty() {
            self.hot
                .retain(|_, (_, _, addr, len)| *len != 0 && !touched(&(*addr, *len)));
        }
        if !self.cold.is_empty() {
            self.cold
                .retain(|_, (_, _, addr, len)| *len != 0 && !touched(&(*addr, *len)));
        }
    }

    #[inline]
    fn rotate_if_full(&mut self) {
        if self.hot.len() >= Self::LIMIT {
            self.cold.clear();
            std::mem::swap(&mut self.hot, &mut self.cold);
        }
    }

    fn get(&mut self, key: ([u32; 4], bool), floor: u64) -> Option<(&D, bool)> {
        if self.floor < floor {
            self.hot.clear();
            self.cold.clear();
            self.floor = floor;
        }
        if self.hot.len() < Self::LIMIT {
            return match self.hot.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    let (d, t, _, _) = e.into_mut();
                    Some((&*d, *t))
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    if self.cold.is_empty() {
                        return None;
                    }
                    let val = self.cold.remove(&key)?;
                    let (d, t, _, _) = e.insert(val);
                    Some((&*d, *t))
                }
            };
        }
        if !self.hot.contains_key(&key) {
            if self.cold.is_empty() {
                return None;
            }
            let val = self.cold.remove(&key)?;
            self.rotate_if_full();
            self.hot.insert(key, val);
        }
        self.hot.get(&key).map(|(d, t, _, _)| (d, *t))
    }

    fn insert(&mut self, key: ([u32; 4], bool), floor: u64, addr: u64, len: u64, value: (D, bool)) {
        if self.floor < floor {
            self.hot.clear();
            self.cold.clear();
            self.floor = floor;
        }
        if !self.cold.is_empty() {
            self.cold.remove(&key);
        }
        if !self.hot.contains_key(&key) {
            self.rotate_if_full();
        }
        self.hot.insert(key, (value.0, value.1, addr, len));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GuestClaim {
    Guest,
    /// Slot is a direct-guest `stride in {4, 8, 16}` structured buffer already promoted to a
    /// `texture_buffer` by `materialize_typed_buffers` for the current memory generation.
    TypedPromoted,
    Cpu,
    ClearAndCpu,
}

#[derive(Default)]
pub(in crate::native) struct GuestHeap {
    guest_dirty: Bits,
    dirty_list: Vec<u32>,
    last: Vec<Slot>,
    spatial_handles: Vec<super::super::interval_index::SpatialHandle>,
    va_index: super::super::interval_index::IntervalIndex,
    entries: Vec<GuestEntry>,
    compact_entries: Vec<GuestCompactEntry>,
    guest_fallback: HashMap<usize, Slot>,
    fallback_bits: Bits,
    fallback_count: usize,
    promoted_slots: HashMap<usize, Slot>,
    promoted_bits: Bits,
    promoted_count: usize,
    promoted_memory: u64,
    #[cfg(target_os = "macos")]
    typed_candidates: Bits,
    #[cfg(target_os = "macos")]
    typed_candidates_count: usize,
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

    #[inline]
    fn set_spatial_range(&mut self, index: usize, slot: &Slot) {
        let (start, len) = view_range(slot);
        let end = start.saturating_add(len);
        if index >= self.spatial_handles.len() {
            if len == 0 {
                return;
            }
            self.spatial_handles
                .resize(index + 1, super::super::interval_index::SpatialHandle::default());
        } else {
            let old = std::mem::take(&mut self.spatial_handles[index]);
            self.va_index.remove(old);
            if len == 0 {
                return;
            }
        }
        self.spatial_handles[index] = self.va_index.insert(start, end, index as u32);
    }

    pub(super) fn deactivate(&mut self, index: usize) -> bool {
        if self.active_count == 0 || !self.active.take(index) {
            return false;
        }
        self.active_count -= 1;
        #[cfg(target_os = "macos")]
        if self.typed_candidates_count != 0 && self.typed_candidates.take(index) {
            self.typed_candidates_count -= 1;
        }
        self.guest_dirty.take(index);
        self.last[index] = [0; 32];
        if index < self.spatial_handles.len() {
            let old = std::mem::take(&mut self.spatial_handles[index]);
            self.va_index.remove(old);
        }
        true
    }

    #[cfg(target_os = "macos")]
    #[inline]
    fn update_typed_candidate(&mut self, index: usize, tail: &[u8; 16], mode: PrepMode) {
        if mode == PrepMode::On && is_typed_candidate_v(tail) {
            if self.typed_candidates.set(index) {
                self.typed_candidates_count += 1;
            }
        } else if self.typed_candidates_count != 0 && self.typed_candidates.take(index) {
            self.typed_candidates_count -= 1;
        }
    }

    #[inline]
    pub(super) fn has_promoted(&self) -> bool {
        self.promoted_count != 0
    }

    #[inline]
    pub(super) fn clear_promoted(&mut self) {
        if self.promoted_count != 0 {
            self.promoted_slots.clear();
            self.promoted_bits.clear();
            self.promoted_count = 0;
        }
    }

    pub(super) fn evict_promoted_overlapping(&mut self, touched: impl Fn(&(u64, u64)) -> bool) {
        if self.promoted_count == 0 {
            return;
        }
        self.promoted_slots.retain(|&index, slot| {
            let (addr, len) = view_range(slot);
            if len == 0 || touched(&(addr, len)) {
                self.promoted_bits.take(index);
                self.promoted_count -= 1;
                false
            } else {
                true
            }
        });
    }

    #[inline]
    pub(super) fn sync_promoted_memory(&mut self, floor: u64) {
        if self.promoted_count != 0 && self.promoted_memory < floor {
            self.promoted_slots.clear();
            self.promoted_bits.clear();
            self.promoted_count = 0;
            self.promoted_memory = floor;
        }
    }

    #[cfg(target_os = "macos")]
    fn mark_typed_promoted(&mut self, index: usize, slot: Slot, memory: u64, floor: u64) {
        self.sync_promoted_memory(floor);
        self.promoted_memory = memory;
        self.deactivate(index);
        if self.fallback_count != 0 && self.fallback_bits.take(index) {
            self.fallback_count -= 1;
            self.guest_fallback.remove(&index);
        }
        if self.promoted_bits.set(index) {
            self.promoted_count += 1;
        }
        self.promoted_slots.insert(index, slot);
    }

    #[inline]
    pub(super) fn clear_fallback(&mut self, index: usize) {
        if self.fallback_count != 0 && self.fallback_bits.take(index) {
            self.fallback_count -= 1;
            self.guest_fallback.remove(&index);
        }
    }

    #[inline]
    pub(super) fn has_any_in_range(&self, start: usize, end: usize) -> bool {
        (self.active_count != 0 && self.active.any_in_range(start, end))
            || (self.fallback_count != 0 && self.fallback_bits.any_in_range(start, end))
            || (self.promoted_count != 0 && self.promoted_bits.any_in_range(start, end))
    }

    #[inline]
    pub(super) fn has_any_at(&self, index: usize) -> bool {
        (self.active_count != 0 && self.active.contains(index))
            || (self.fallback_count != 0 && self.fallback_bits.contains(index))
            || (self.promoted_count != 0 && self.promoted_bits.contains(index))
    }

    #[inline]
    pub(super) fn claim_non_guest(&mut self, index: usize, tag: u32, mode: PrepMode) -> GuestClaim {
        self.clear_fallback(index);
        if self.promoted_count != 0 && self.promoted_bits.take(index) {
            self.promoted_count -= 1;
            self.promoted_slots.remove(&index);
        }
        if self.deactivate(index) && tag != VIEW_TAG && mode == PrepMode::On {
            return GuestClaim::ClearAndCpu;
        }
        GuestClaim::Cpu
    }

    fn mappings_changed(&mut self, changed: Option<&[(usize, usize)]>) {
        let Some(changed) = changed else {
            self.clear_promoted();
            for index in self.active.indices() {
                if self.guest_dirty.set(index as usize) {
                    self.dirty_list.push(index);
                }
            }
            return;
        };
        if changed.is_empty() {
            return;
        }
        if self.promoted_count != 0 {
            self.evict_promoted_overlapping(|&(addr, len)| {
                const PAGE: u64 = 1 << 16;
                let a = (addr & !(PAGE - 1)) as usize;
                let b = addr.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1);
                let i = changed.partition_point(|&(_, end)| end <= a);
                changed.get(i).is_some_and(|&(start, _)| start < b as usize)
            });
        }
        if self.active_count == 0 {
            return;
        }
        let guest_dirty = &mut self.guest_dirty;
        let dirty_list = &mut self.dirty_list;
        self.va_index.for_each_overlapping(changed, |index| {
            if guest_dirty.set(index as usize) {
                dirty_list.push(index);
            }
        });
    }

    #[inline]
    pub(super) fn claim_slot(&mut self, index: usize, slot: Slot, mode: PrepMode) -> GuestClaim {
        let head: [u8; 16] = slot[..16].try_into().expect("16 bytes");
        let tail: [u8; 16] = slot[16..].try_into().expect("16 bytes");
        self.claim_slot_parts(index, head, tail, mode)
    }

    /// Split-half version of [`Self::claim_slot`] used by the 512-slot tiled hoisted-fence scan:
    /// checks unchanged active slots directly against `last[index]` without assembling a 32-byte
    /// stack copy unless the slot actually changed.
    #[inline]
    pub(super) fn claim_slot_parts(
        &mut self,
        index: usize,
        head: [u8; 16],
        tail: [u8; 16],
        mode: PrepMode,
    ) -> GuestClaim {
        let tag = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
        let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
        if tag != VIEW_TAG || check == 0 {
            return self.claim_non_guest(index, tag, mode);
        }
        if self.promoted_count != 0 && self.promoted_bits.contains(index) {
            if mode == PrepMode::On
                && self
                    .promoted_slots
                    .get(&index)
                    .is_some_and(|prev| prev[..16] == head && prev[16..] == tail)
            {
                return GuestClaim::TypedPromoted;
            }
            self.promoted_count -= 1;
            self.promoted_slots.remove(&index);
            self.promoted_bits.take(index);
        }
        if self.fallback_count != 0 && self.fallback_bits.contains(index) {
            if self
                .guest_fallback
                .get(&index)
                .is_some_and(|prev| prev[..16] == head && prev[16..] == tail)
            {
                return GuestClaim::Cpu;
            }
            self.fallback_count -= 1;
            self.guest_fallback.remove(&index);
            self.fallback_bits.take(index);
        }
        if self.active.contains(index)
            && self
                .last
                .get(index)
                .is_some_and(|prev| prev[..16] == head && prev[16..] == tail)
        {
            return if mode == PrepMode::On {
                GuestClaim::Guest
            } else {
                GuestClaim::Cpu
            };
        }
        if check == slot_check(&head[4..12], &tail) {
            let was_active = self.active.contains(index);
            let old_range = was_active.then(|| view_range(&self.last[index]));
            if index >= self.last.len() {
                self.last.resize(index + 1, [0; 32]);
            }
            let dst = &mut self.last[index];
            dst[..16].copy_from_slice(&head);
            dst[16..].copy_from_slice(&tail);
            let new_slot = *dst;
            if !was_active || old_range != Some(view_range(&new_slot)) {
                self.set_spatial_range(index, &new_slot);
            }
            if self.guest_dirty.set(index) {
                self.dirty_list.push(index as u32);
            }
            if !was_active && self.active.set(index) {
                self.active_count += 1;
            }
            #[cfg(target_os = "macos")]
            self.update_typed_candidate(index, &tail, mode);
            return if mode == PrepMode::On {
                GuestClaim::Guest
            } else {
                GuestClaim::Cpu
            };
        }
        self.deactivate(index);
        GuestClaim::Cpu
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn has_typed_candidates(&self) -> bool {
        self.typed_candidates_count != 0
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn has_typed_candidates_in_range(&self, start: usize, end: usize) -> bool {
        self.typed_candidates_count != 0 && self.typed_candidates.has_any_in_range(start, end)
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn has_typed_candidates_in_mask(&self, start: usize, end: usize, mask: u64) -> bool {
        self.typed_candidates_count != 0 && self.typed_candidates.has_any_in_mask(start, end, mask)
    }

    #[inline]
    pub(super) fn has_active_or_fallback(&self) -> bool {
        self.active_count != 0 || self.fallback_count != 0 || self.promoted_count != 0
    }

    /// Fast path of [`Self::claim_slot_parts`] when the caller already verified `tag == VIEW_TAG`,
    /// `check != 0`, and `check == slot_check(&head[4..12], &tail)` (or unchanged active slot).
    #[inline]
    pub(super) fn claim_verified_slot_parts(
        &mut self,
        index: usize,
        head: [u8; 16],
        tail: [u8; 16],
        mode: PrepMode,
    ) -> GuestClaim {
        if self.promoted_count != 0 && self.promoted_bits.contains(index) {
            if mode == PrepMode::On
                && self
                    .promoted_slots
                    .get(&index)
                    .is_some_and(|prev| prev[..16] == head && prev[16..] == tail)
            {
                return GuestClaim::TypedPromoted;
            }
            self.promoted_count -= 1;
            self.promoted_slots.remove(&index);
            self.promoted_bits.take(index);
        }
        if self.fallback_count != 0 && self.fallback_bits.contains(index) {
            if self
                .guest_fallback
                .get(&index)
                .is_some_and(|prev| prev[..16] == head && prev[16..] == tail)
            {
                return GuestClaim::Cpu;
            }
            self.fallback_count -= 1;
            self.guest_fallback.remove(&index);
            self.fallback_bits.take(index);
        }
        if self.active.contains(index)
            && self
                .last
                .get(index)
                .is_some_and(|prev| prev[..16] == head && prev[16..] == tail)
        {
            return if mode == PrepMode::On {
                GuestClaim::Guest
            } else {
                GuestClaim::Cpu
            };
        }
        let was_active = self.active.contains(index);
        let old_range = was_active.then(|| view_range(&self.last[index]));
        if index >= self.last.len() {
            self.last.resize(index + 1, [0; 32]);
        }
        let dst = &mut self.last[index];
        dst[..16].copy_from_slice(&head);
        dst[16..].copy_from_slice(&tail);
        let new_slot = *dst;
        if !was_active || old_range != Some(view_range(&new_slot)) {
            self.set_spatial_range(index, &new_slot);
        }
        if self.guest_dirty.set(index) {
            self.dirty_list.push(index as u32);
        }
        if !was_active && self.active.set(index) {
            self.active_count += 1;
        }
        #[cfg(target_os = "macos")]
        self.update_typed_candidate(index, &tail, mode);
        if mode == PrepMode::On {
            GuestClaim::Guest
        } else {
            GuestClaim::Cpu
        }
    }

    /// Copies all active, validated dirty slots out of `self.last` into a sorted, deduplicated
    /// immutable staging `Vec<GuestCompactEntry>` (reusing `self.compact_entries` capacity).
    /// Never references live ring-heap memory; returns `(entries, max_index)`.
    pub(super) fn take_compact_snapshot(&mut self) -> (Vec<GuestCompactEntry>, u32) {
        let mut dirty_list = std::mem::take(&mut self.dirty_list);
        let mut compact = std::mem::take(&mut self.compact_entries);
        compact.clear();
        for index in dirty_list.drain(..) {
            let idx = index as usize;
            if !self.guest_dirty.take(idx) || !self.active.contains(idx) {
                continue;
            }
            let Some(slot) = self.last.get(idx) else {
                continue;
            };
            // `self.last[idx]` is only written after `check == slot_check(&head[4..12], &tail)` succeeded and
            // `self.active` is cleared on `deactivate`, so re-hashing here is unnecessary.
            let w = |i: usize| {
                u32::from_le_bytes(slot[16 + i * 4..20 + i * 4].try_into().unwrap())
            };
            compact.push(GuestCompactEntry {
                index,
                v: [w(0), w(1), w(2), w(3)],
            });
        }
        self.dirty_list = dirty_list;
        compact.sort_unstable_by_key(|e| e.index);
        let max_index = compact.last().map_or(0, |e| e.index);
        (compact, max_index)
    }

    /// Copies all active, validated dirty slots out of `self.last` into a sorted, deduplicated
    /// immutable staging `Vec<GuestEntry>` (reusing `self.entries` capacity).
    pub(super) fn take_entry_snapshot(&mut self) -> Vec<GuestEntry> {
        let mut dirty_list = std::mem::take(&mut self.dirty_list);
        let mut entries = std::mem::take(&mut self.entries);
        entries.clear();
        if !dirty_list.is_empty() {
            dirty_list.sort_unstable();
            for index in dirty_list.drain(..) {
                let idx = index as usize;
                if !self.guest_dirty.take(idx) || !self.active.contains(idx) {
                    continue;
                }
                let Some(&slot) = self.last.get(idx) else {
                    continue;
                };
                if !valid_slot(&slot) {
                    continue;
                }
                entries.push(GuestEntry { index, slot });
            }
        }
        self.dirty_list = dirty_list;
        entries
    }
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
    pub(super) fn read_guest_slot(&self, heap: &NativeHeap<B>, index: usize, readable: bool) -> Option<Slot> {
        let ptr = (heap.start + index as u64 * 32) as *const u8;
        if readable {
            // Pair Acquire fence between header+check (bytes 0..16) and V# payload (bytes 16..32)
            // with the Release fence in `descriptor::try_record_direct_guest_in` on ARM64.
            // SAFETY: the caller checked readability of the live heap containing this index.
            let head = unsafe { super::read_volatile_16(ptr) };
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            // SAFETY: bytes 16..32 lie in the same live 32-byte slot.
            let tail = unsafe { super::read_volatile_16(ptr.add(16)) };
            let mut slot = [0u8; 32];
            slot[..16].copy_from_slice(&head);
            slot[16..].copy_from_slice(&tail);
            Some(slot)
        } else {
            let mut slot = [0; 32];
            super::super::safe_read(ptr, &mut slot).then_some(slot)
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
            let view_tag = VIEW_TAG.to_le_bytes();
            return (
                bytes[..12].try_into().expect("12 bytes"),
                true,
                (guest_heap && bytes[..4] == view_tag && bytes[12..16] != [0; 4])
                    .then(|| bytes.try_into().expect("32 bytes")),
            );
        }
        if guest_heap && index < heap.count {
            let ptr = (heap.start + index as u64 * 32) as *const u8;
            if loads {
                // Read header + check word (16 bytes) first; read V# (bytes 16..32) only for guest slots.
                // SAFETY: caller verified the live heap's readability and `index < heap.count`.
                let head = unsafe { super::read_volatile_16(ptr) };
                let record: [u8; 12] = head[..12].try_into().expect("12 bytes");
                let slot = (head[..4] == VIEW_TAG.to_le_bytes() && head[12..16] != [0; 4]).then(|| {
                    // Pair Acquire fence with Release fence in `descriptor::try_record_direct_guest_in`.
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    // SAFETY: `index < heap.count` guarantees bytes 16..32 are within the same live slot.
                    let tail = unsafe { super::read_volatile_16(ptr.add(16)) };
                    let mut slot = [0u8; 32];
                    slot[..16].copy_from_slice(&head);
                    slot[16..].copy_from_slice(&tail);
                    slot
                });
                return (record, true, slot);
            } else if let Some(slot) = self.read_guest_slot(heap, index, false) {
                let is_guest = slot[..4] == VIEW_TAG.to_le_bytes() && slot[12..16] != [0; 4];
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
            guest.sync_promoted_memory(self.mem_dep_effective_floor(self.memory.generation()));
            let claim = match slot {
                Some(slot) => guest.claim_slot(index, slot, self.guest_mode),
                None => {
                    let tag = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                    guest.claim_non_guest(index, tag, self.guest_mode)
                }
            };
            if claim == GuestClaim::Guest && heap.mirrored.borrow().contains_key(&index) {
                guest.mark_dirty(index);
            }
            claim
        };
        if claim == GuestClaim::ClearAndCpu {
            self.clear_guest_entry(heap, index);
        }
        matches!(claim, GuestClaim::Guest | GuestClaim::TypedPromoted)
    }

    pub(super) fn clear_guest_entry(&self, heap: &NativeHeap<B>, index: usize) {
        self.backend.clear_entry(&heap.heap, index);
        if heap.take_side_table_nonzero(index) {
            if let Some(pages) = &*heap.addresses.borrow() {
                pages.write_at(8 * index, &[0; 8]);
            }
            if let Some(pages) = &*heap.strides.borrow() {
                Self::write_stride_words(pages, index, 0, 0);
            }
        }
        heap.set_cleared_zero(index);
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
        self.cleanup_overwritten_views(heap, &need_cleanup);
        if !need_cleanup.is_empty() {
            self.bump_image_mirrored_ver();
        }
        if !released.is_empty() {
            self.backend.release_entries(&heap.heap, &released);
        }
    }

    pub(super) fn cleanup_overwritten_views(&self, heap: &NativeHeap<B>, indices: &[usize]) {
        if indices.is_empty() {
            return;
        }
        let mut typed = heap.typed_pending.borrow_mut();
        let mut images = heap.images.borrow_mut();
        let mut spanned = heap.spanned.borrow_mut();
        let mut unmapped = heap.unmapped.borrow_mut();
        let mut own = heap.own_buffers.borrow_mut();
        let mut uavs = heap.twin_uavs.borrow_mut();
        let mut srvs = heap.twin_srvs.borrow_mut();
        let mut depth = heap.depth_srvs.borrow_mut();
        let mut slot_views = heap.slot_has_views.borrow_mut();
        let has_views = !(spanned.is_empty()
            && unmapped.is_empty()
            && own.of.is_empty()
            && uavs.is_empty()
            && srvs.is_empty()
            && depth.is_empty());
        for &index in indices {
            let slot_had_view = has_views
                && slot_views.get_mut(index >> 6).is_some_and(|w| {
                    let mask = 1u64 << (index & 63);
                    if (*w & mask) != 0 {
                        *w &= !mask;
                        true
                    } else {
                        false
                    }
                });
            if slot_had_view {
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

    pub(super) fn forget_guest_stamp(&self, heap: &NativeHeap<B>, index: usize) {
        if !heap.mirrored.borrow().contains_key(&index)
            && !heap.pending_mirror.borrow().contains_key(&index)
        {
            return;
        }
        self.forget_guest_stamps(heap, &[index]);
    }

    #[cfg(target_os = "macos")]
    pub(super) fn claim_queued_guest_views(&self) {
        if self.guest_mode == PrepMode::On && crate::descriptor::gd_direct() {
            self.claim_direct_guest_handles(&self.heaps.borrow());
        }
    }

    pub(super) fn translate_guests(&self) {
        if self.guest_mode == PrepMode::Off {
            return;
        }
        let heaps = self.heaps.borrow().clone();
        let generation = self.memory.generation();
        for heap in heaps {
            if self.guest_heap(&heap) {
                self.translate_guest_heap(&heap, generation);
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn claim_direct_guest_handles(&self, heaps: &[Rc<NativeHeap<B>>]) {
        // Batched, hoisted-fence drain of lock-free direct-guest handles:
        // 1. Resolve handles to `(heap_idx, index)` with a 1-entry MRU heap check.
        // 2. Pass 1 reads 16-byte headers across the heap's batch, then issues ONE Acquire fence.
        // 3. Pass 2 verifies payload tails under ONE borrow of `guest`/`mirrored`/`pending` and
        //    calls `forget_guest_stamps` ONCE per heap instead of once per handle.
        let mut per_heap: Vec<Vec<usize>> = Vec::new();
        let mut last_heap: Option<(usize, u64, u64)> = None;
        crate::descriptor::drain_direct_guest_handles(|handle| {
            if let Some((hi, start, end)) = last_heap
                && handle >= start
                && handle < end
            {
                let offset = handle - start;
                if offset & 31 == 0 {
                    per_heap[hi].push((offset >> 5) as usize);
                }
                return;
            }
            for (hi, heap) in heaps.iter().enumerate() {
                if !self.guest_heap(heap) {
                    continue;
                }
                let Some(offset) = handle.checked_sub(heap.start) else {
                    continue;
                };
                if offset & 31 != 0 {
                    continue;
                }
                let index = (offset >> 5) as usize;
                if index >= heap.count {
                    continue;
                }
                if per_heap.is_empty() {
                    per_heap.resize_with(heaps.len(), Vec::new);
                }
                let end = heap.start.saturating_add((heap.count as u64) * 32);
                last_heap = Some((hi, heap.start, end));
                per_heap[hi].push(index);
                return;
            }
        });
        if per_heap.is_empty() {
            return;
        }
        let view_tag = VIEW_TAG.to_le_bytes();
        let mut stale = std::mem::take(&mut *self.guest_stale.borrow_mut());
        let mut candidates: Vec<(usize, [u8; 16])> = Vec::new();
        for (hi, indices) in per_heap.into_iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let heap = &heaps[hi];
            for &index in &indices {
                self.clean_tables.invalidate(heap.start, index, index + 1);
                heap.invalidate_page_watch_slot(index);
            }
            let readable = self.records_readable(heap);
            stale.clear();
            if let Some((slots_ptr, slot_count)) = self.direct_pool_slots(heap) {
                self.claim_direct_guest_handles_coherent(
                    heap,
                    &indices,
                    readable,
                    slots_ptr,
                    slot_count,
                    &mut candidates,
                    &mut stale,
                );
                continue;
            }
            if readable {
                candidates.clear();
                {
                    for index in indices {
                        let ptr = (heap.start + index as u64 * 32) as *const u8;
                        // SAFETY: `readable` covers `0..heap.count` and `index < heap.count`.
                        let head = unsafe { super::read_volatile_16(ptr) };
                        if head[..4] == view_tag && head[12..16] != [0; 4] {
                            candidates.push((index, head));
                        }
                    }
                }
                if candidates.is_empty() {
                    continue;
                }
                // ONE Acquire fence for the entire heap batch!
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                let memory = self.memory.generation();
                let floor = self.mem_dep_effective_floor(memory);
                {
                    let mut guest = heap.guest.borrow_mut();
                    guest.sync_promoted_memory(floor);
                    let mirrored = heap.mirrored.borrow();
                    let pending = heap.pending_mirror.borrow();
                    let mut stamps = mirrored.cursor();
                    let has_pending = !pending.is_empty();
                    for &(index, head) in &candidates {
                        let tail_ptr = (heap.start + index as u64 * 32 + 16) as *const u8;
                        // SAFETY: `readable` covers the 32-byte slot and batch Acquire fence ran.
                        let tail = unsafe { super::read_volatile_16(tail_ptr) };
                        let unchanged = guest.active.contains(index)
                            && guest
                                .last
                                .get(index)
                                .is_some_and(|prev| prev[..16] == head && prev[16..] == tail);
                        if !unchanged {
                            let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
                            if check != slot_check(&head[4..12], &tail) {
                                continue;
                            }
                        }
                        if guest.claim_verified_slot_parts(index, head, tail, PrepMode::On)
                            == GuestClaim::Guest
                        {
                            if stamps.get(index).is_some() {
                                guest.mark_dirty(index);
                                stale.push(index);
                            } else if has_pending && pending.get(&index).is_some() {
                                stale.push(index);
                            }
                        }
                    }
                }
            } else {
                let memory = self.memory.generation();
                let floor = self.mem_dep_effective_floor(memory);
                let mut guest = heap.guest.borrow_mut();
                guest.sync_promoted_memory(floor);
                let mirrored = heap.mirrored.borrow();
                let pending = heap.pending_mirror.borrow();
                let mut stamps = mirrored.cursor();
                let has_pending = !pending.is_empty();
                for index in indices {
                    let Some(slot) = self.read_guest_slot(heap, index, false) else {
                        continue;
                    };
                    if !valid_slot(&slot) {
                        continue;
                    }
                    let head: [u8; 16] = slot[..16].try_into().expect("16 bytes");
                    let tail: [u8; 16] = slot[16..].try_into().expect("16 bytes");
                    if guest.claim_verified_slot_parts(index, head, tail, PrepMode::On)
                        == GuestClaim::Guest
                    {
                        if stamps.get(index).is_some() {
                            guest.mark_dirty(index);
                            stale.push(index);
                        } else if has_pending && pending.get(&index).is_some() {
                            stale.push(index);
                        }
                    }
                }
            }
            self.forget_guest_stamps(heap, &stale);
        }
        stale.clear();
        *self.guest_stale.borrow_mut() = stale;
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
        if self.guest_mode == PrepMode::On {
            // Snapshot bound/dirty slots into an immutable per-submission staging slice before
            // submitting to the backend so the GPU never reads live ring-heap memory.
            let (mut compact, max_index) = guest.take_compact_snapshot();
            #[cfg(target_os = "macos")]
            let slots = compact.len() as u64;
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::GuestSlots, slots);
            #[cfg(all(test, target_os = "macos"))]
            GUEST_SLOTS.with(|total| total.set(total.get() + slots));
            if self.pool_chunks.enabled() && !compact.is_empty() {
                self.note_guest_ranges(compact.iter().map(|e| {
                    let (va, len, _) = baremetal_backend::guest_descriptor::vsharp_range(e.v);
                    (va, len)
                }));
            }
            let table = if compact.is_empty() {
                None
            } else {
                self.memory_table(heap)
                    .and_then(|table| self.write_pairs(heap).map(|()| table))
                    .ok()
            };
            let pairs_first = addr::pair_index(heap.count as u32, 0);
            let refused = match &table {
                Some(table) => self.refuse_guest_slots(heap, table, &mut compact, &guest.last),
                None => Vec::new(),
            };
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
                if !fallback_slots.is_empty() || !refused.is_empty() {
                    self.mirror_guest_fallback(heap, refused.into_iter().chain(fallback_slots), readable());
                }
                heap.guest.borrow_mut().compact_entries = compact;
                return;
            }
            // Mock backends (e.g. Recording in unit tests) don't implement translate_guest_compact:
            // reuse the full GuestEntry path (`compact` is already sorted by `index`).
            let mut entries = std::mem::take(&mut guest.entries);
            entries.clear();
            entries.extend(compact.iter().map(|c| GuestEntry {
                index: c.index,
                slot: guest.last[c.index as usize],
            }));
            guest.compact_entries = compact;
            drop(guest);
            if !refused.is_empty() {
                self.mirror_guest_fallback(heap, refused, readable());
            }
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

        let entries = guest.take_entry_snapshot();
        #[cfg(target_os = "macos")]
        let slots = entries.len() as u64;
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::GuestSlots, slots);
        #[cfg(all(test, target_os = "macos"))]
        GUEST_SLOTS.with(|total| total.set(total.get() + slots));
        if self.pool_chunks.enabled() && !entries.is_empty() {
            self.note_guest_ranges(
                entries.iter().map(|e| baremetal_backend::guest_descriptor::view_range(&e.slot)),
            );
        }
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

    /// Takes out of `compact` every slot the translation kernel would refuse, by its own rule
    /// over the table and pair entries this job stages with, and returns them for the CPU to
    /// mirror before this submission's draws. A refused slot in the job would be an empty entry
    /// for the draws, repaired one execute late, and never for a slot rewritten every frame.
    fn refuse_guest_slots(
        &self,
        heap: &NativeHeap<B>,
        table: &addr::Pages<B>,
        compact: &mut Vec<GuestCompactEntry>,
        last: &[Slot],
    ) -> Vec<(u32, Slot)> {
        // SAFETY: the host wrote all of the table's words; the GPU only reads them.
        let words = unsafe {
            std::slice::from_raw_parts(table.ptr().cast::<u32>().cast_const(), table.byte_len() / 4)
        };
        let first = addr::pair_index(heap.count as u32, 0);
        let mut check = super::guest_check::GuestCheck::new(
            words,
            first,
            first + addr::reserved_for(self.pool_chunks.enabled()) as u32,
        );
        // A backend without entry words (none translates on the GPU) keeps the kernel's verdict.
        let base = |pair: u32| {
            self.backend
                .argument_words(&heap.heap, pair as usize)
                .map_or((1, u64::MAX), |[gpu, _, size]| (gpu, u64::from(size as u32)))
        };
        let mut refused = Vec::new();
        compact.retain(|entry| {
            let Err(reason) = check.check(entry.v, base) else {
                return true;
            };
            #[cfg(target_os = "macos")]
            baremetal_metal::guest_reject::note(entry.index, entry.v, Some(reason), false);
            #[cfg(not(target_os = "macos"))]
            let _ = reason;
            refused.push((entry.index, last[entry.index as usize]));
            false
        });
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::GuestFallback, refused.len() as u64);
        refused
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
                Ok(view) => Nothing::undecoded(view, &resources),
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
            heap.invalidate_page_watch_slot(index);
            self.mirror_guest_fallback_slot(heap, index, slot);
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
            if !valid_slot(&slot) || slot[16..32] != expected {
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
            heap.invalidate_page_watch_slot(index);
            self.mirror_guest_fallback_slot(heap, index, slot);
        }
    }

    fn mirror_guest_fallback_slot(&self, heap: &NativeHeap<B>, index: usize, slot: Slot) {
        let record: [u8; 12] = slot[..12].try_into().expect("record");
        let (memory, epoch) = (self.memory.generation(), self.resources_epoch.get());
        #[cfg(target_os = "macos")]
        if crate::descriptor::is_direct_guest_record(&record) {
            self.mirror_direct_guest_fallback(heap, index, record, slot, memory, epoch);
            return;
        }
        if !self.mirror_current(heap, index, record, memory, epoch) {
            let _ = self.mirror_record(heap, index, record, memory, epoch);
        }
    }

    /// Mirrors a lock-free direct guest buffer slot (`DIRECT_GUEST_INDEX`) directly from its
    /// embedded 16-byte V# words without consulting `VIEWS` if a pool remap or backend fallback
    /// ever returns it to CPU.
    #[cfg(target_os = "macos")]
    fn mirror_direct_guest_fallback(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        slot: Slot,
        memory: u64,
        epoch: u64,
    ) {
        let v: [u32; 4] = std::array::from_fn(|i| {
            u32::from_le_bytes(slot[16 + i * 4..20 + i * 4].try_into().unwrap())
        });
        let (addr, size) = view_range(&slot);
        let size_u32 = size.min(u64::from(u32::MAX)) as u32;
        let cbv = v[3] == CONSTANT_DWORD3;
        let raw = ((v[3] >> 28) & 3) == 3;
        let stride = if cbv || raw { 4 } else { (v[1] >> 16) & 0x3fff };
        let quick = Quick::Buffer {
            addr,
            size: size_u32,
            key: None,
            constant: cbv,
            words: Some(([v[0], v[1], v[2], v[3], 0, 0, 0, 0], stride)),
        };
        if self.mirror_quick(heap, index, record, quick, memory, epoch).is_some() {
            return;
        }
        // Replacing or clearing a slot directly must release any prior image/aux metadata and
        // bump `image_mirrored_ver` so `EnsureFastSlot::Texture` never trusts a overwritten slot.
        self.forget_entry(heap, index);
        if let Ok(view) = self.resolve_view(addr, u64::from(size_u32)) {
            self.backend.write_buffer(&heap.heap, index, &view.buf, view.ptr, size_u32);
            heap.clear_cleared_zero(index);
            heap.mark_mirrored(index, self.quick_stamp(record, memory, epoch, None));
        } else if addr != 0 && size != 0 {
            // A bindless slot may only be rediscovered when the missing VA is mapped (#1066).
            heap.title_views.borrow_mut().insert(index, (addr, size, None));
            self.backend.clear_entry(&heap.heap, index);
            if !heap.slot_has_views(index) {
                heap.set_cleared_zero(index);
            }
        } else {
            self.clear_guest_entry(heap, index);
            return;
        }
        let addr_nz = v != [0; 4];
        let stride_nz = stride != 0;
        if addr_nz || stride_nz {
            if let Some(pages) = &*heap.addresses.borrow() {
                pages.write_at(8 * index, &[v[0], v[1], v[2], v[3], 0, 0, 0, 0]);
            }
            if let Some(pages) = &*heap.strides.borrow() {
                Self::write_stride_words(pages, index, stride, 0);
            }
            heap.set_side_table_nonzero(index);
        } else if heap.take_side_table_nonzero(index) {
            if let Some(pages) = &*heap.addresses.borrow() {
                pages.write_at(8 * index, &[0; 8]);
            }
            if let Some(pages) = &*heap.strides.borrow() {
                Self::write_stride_words(pages, index, 0, 0);
            }
        }
    }

    /// Promotes direct-guest `stride in {4, 8, 16}` structured buffer views in `heap[start..end]`
    /// to `texture_buffer` entries on demand when a bound shader uses DXIL `TypedBuffer` ops.
    ///
    /// Explicit (`stride == 0`) typed buffers stay on `VIEWS` / `typed_pending` so bindless
    /// `heap_typed_buffers` and format-aware UAV clears remain unchanged.
    #[cfg(target_os = "macos")]
    pub(super) fn promote_direct_guest_typed_range(
        &self,
        heap: &NativeHeap<B>,
        range: std::ops::Range<usize>,
        mask: Option<u64>,
        memory: u64,
        epoch: u64,
    ) {
        if self.guest_mode != PrepMode::On || !self.guest_heap(heap) {
            return;
        }
        let start = range.start;
        let end = range.end.min(heap.count);
        if start >= end {
            return;
        }
        let floor = self.mem_dep_effective_floor(memory);
        let mut to_promote: Vec<(usize, Slot)> = Vec::new();
        {
            let mut guest = heap.guest.borrow_mut();
            guest.sync_promoted_memory(floor);
            if guest.typed_candidates_count == 0 {
                return;
            }
            guest.typed_candidates.for_each_in_range(start, end, |index| {
                if mask.is_some_and(|m| m.checked_shr((index - start) as u32).unwrap_or(0) & 1 == 0) {
                    return;
                }
                if let Some(&slot) = guest.last.get(index) {
                    to_promote.push((index, slot));
                }
            });
        }
        self.promote_direct_guest_typed_list(heap, to_promote, memory, floor, epoch);
    }

    /// Promotes an explicit sorted list of direct-guest `stride in {4, 8, 16}` candidate slots
    /// once per heap during `batch_tables_guest`.
    #[cfg(target_os = "macos")]
    pub(super) fn promote_direct_guest_typed_slots(
        &self,
        heap: &NativeHeap<B>,
        slots: &[usize],
        memory: u64,
        epoch: u64,
    ) {
        if slots.is_empty() || self.guest_mode != PrepMode::On || !self.guest_heap(heap) {
            return;
        }
        let floor = self.mem_dep_effective_floor(memory);
        let mut to_promote: Vec<(usize, Slot)> = Vec::new();
        {
            let mut guest = heap.guest.borrow_mut();
            guest.sync_promoted_memory(floor);
            if guest.typed_candidates_count == 0 {
                return;
            }
            for &index in slots {
                if index < heap.count
                    && guest.typed_candidates.contains(index)
                    && let Some(&slot) = guest.last.get(index)
                {
                    to_promote.push((index, slot));
                }
            }
        }
        self.promote_direct_guest_typed_list(heap, to_promote, memory, floor, epoch);
    }

    #[cfg(target_os = "macos")]
    fn promote_direct_guest_typed_list(
        &self,
        heap: &NativeHeap<B>,
        to_promote: Vec<(usize, Slot)>,
        memory: u64,
        floor: u64,
        epoch: u64,
    ) {
        if to_promote.is_empty() {
            return;
        }
        // Batch-scoped heap borrows (dropped only around cold miss paths that may re-borrow).
        let mut cleared_zero = heap.cleared_zero.borrow_mut();
        let mut own_buffers = Some(heap.own_buffers.borrow_mut());
        let addresses = heap.addresses.borrow();
        let strides = heap.strides.borrow();
        let mut images = heap.images.borrow_mut();
        let mut mirrored = heap.mirrored.borrow_mut();
        let mut pending_mirror = heap.pending_mirror.borrow_mut();
        let mut guest = Some(heap.guest.borrow_mut());
        let mut direct_cache = self.cache_mirrors.then(|| self.direct_typed_cache.borrow_mut());
        let mut writer: Option<B::HeapWriter<'_>> = None;
        let mut typed_added = 0u64;
        for (index, slot) in to_promote {
            let slot_rec: [u8; 12] = slot[..12].try_into().expect("record");
            let v: [u32; 4] = std::array::from_fn(|i| {
                u32::from_le_bytes(slot[16 + i * 4..20 + i * 4].try_into().unwrap())
            });
            let stride = (v[1] >> 16) & 0x3fff;
            let format = match stride {
                4 => Format::R32Float,
                8 => Format::Rg32Float,
                16 => Format::Rgba32Float,
                _ => continue,
            };
            let (addr, size) = view_range(&slot);
            if addr == 0 || size == 0 || size > u64::from(u32::MAX) {
                continue;
            }
            let writable = if crate::descriptor::is_direct_guest_record(&slot_rec) {
                crate::descriptor::is_direct_guest_uav_record(&slot_rec)
            } else {
                crate::descriptor::view_records().get(slot_rec).is_ok_and(|view| {
                    matches!(
                        view,
                        crate::descriptor::View::Unordered(..)
                            | crate::descriptor::View::Placed(true, ..)
                    )
                })
            };
            let cache_key = (v, writable);
            let mut hit = false;
            if self.cache_mirrors {
                let cache = direct_cache
                    .get_or_insert_with(|| self.direct_typed_cache.borrow_mut());
                if let Some((entry, typed)) = cache.get(cache_key, floor) {
                    writer
                        .get_or_insert_with(|| self.backend.begin_heap_writes(&heap.heap))
                        .write_descriptor(index, entry);
                    if let Some(word) = cleared_zero.get_mut(index >> 6) {
                        *word &= !(1u64 << (index & 63));
                    }
                    let own = own_buffers.get_or_insert_with(|| heap.own_buffers.borrow_mut());
                    if !own.of.is_empty() {
                        own.of.remove(&index);
                    }
                    typed_added += u64::from(typed);
                    hit = true;
                }
            }
            if !hit {
                // Flush open dense/cache/guest borrows before `resolve_view` (which may run
                // `forget_released` -> `purge_memory_cache`), `write_typed_buffer`, or
                // `capture_descriptor` borrow them directly.
                writer = None;
                direct_cache = None;
                guest = None;
                let size_u32 = size as u32;
                let resolved = self
                    .resolve_view(addr, size)
                    .ok()
                    .map(|v| (v.buf, v.ptr, v.own))
                    .or_else(|| self.title_alias(addr, size).map(|(b, p, _)| (b, p, None)));
                let Some((buf, ptr, own_key)) = resolved else {
                    continue;
                };
                let typed = self.backend.write_typed_buffer(
                    &heap.heap,
                    index,
                    &buf,
                    ptr,
                    size_u32,
                    format,
                    writable,
                );
                if let Some(word) = cleared_zero.get_mut(index >> 6) {
                    *word &= !(1u64 << (index & 63));
                }
                match own_key {
                    Some(r) => {
                        own_buffers = None;
                        heap.shows_own(index, Some(r));
                    }
                    None => {
                        let own = own_buffers.get_or_insert_with(|| heap.own_buffers.borrow_mut());
                        if !own.of.is_empty() {
                            own.of.remove(&index);
                        }
                    }
                }
                typed_added += u64::from(typed);
                if self.cache_mirrors && own_key.is_none() {
                    let entry = self.backend.capture_descriptor(&heap.heap, index);
                    direct_cache
                        .get_or_insert_with(|| self.direct_typed_cache.borrow_mut())
                        .insert(cache_key, floor, addr, size, (entry, typed));
                }
            }
            if addresses.is_some() || strides.is_some() {
                if let Some(pages) = &*addresses {
                    pages.write_at(8 * index, &[v[0], v[1], v[2], v[3], 0, 0, 0, 0]);
                }
                if let Some(pages) = &*strides {
                    Self::write_stride_words(pages, index, stride, 0);
                }
                heap.set_side_table_nonzero(index);
            }
            let had_image = images.of.contains_key(&index)
                || mirrored
                    .get(&index)
                    .is_some_and(|s| s.resources().is_some() || !s.quick_buffer());
            if had_image {
                images.of.remove(&index);
                self.bump_image_mirrored_ver();
            }
            if !pending_mirror.is_empty() {
                pending_mirror.remove(&index);
            }
            mirrored.insert(index, self.quick_stamp(slot_rec, memory, epoch, None));
            guest
                .get_or_insert_with(|| heap.guest.borrow_mut())
                .mark_typed_promoted(index, slot, memory, floor);
        }
        drop(writer);
        if typed_added != 0 {
            self.typed_views.set(self.typed_views.get() + typed_added);
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use super::super::mirror_tests::{RecordedBuffer, RecordedEntry, Recording};
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_backend::backend::{ComputeBackend, RootLayout, Submission};
    use baremetal_backend::resources::{Format, ResourceBackend, SamplerDesc, TextureDesc, ViewDesc};

    /// Wraps [`Recording`] and implements `translate_guest_compact` so unit tests can assert on
    /// exact immutable `GuestCompactEntry` slices staged for submission.
    #[derive(Default)]
    struct CompactRecording {
        inner: Recording,
        compact_calls: RefCell<Vec<(Vec<GuestCompactEntry>, u32, u32)>>,
        compact_feedback: RefCell<Option<Vec<(u32, [u32; 4])>>>,
        typed_writes: RefCell<Vec<(usize, Format, bool)>>,
        descriptor_writes: RefCell<Vec<usize>>,
        heap_write_batches: Cell<usize>,
        capture_calls: Cell<usize>,
        reject_compact: Cell<bool>,
    }

    impl ComputeBackend for CompactRecording {
        type Queue = ();
        type Fence = std::cell::Cell<u64>;
        type Buffer = RecordedBuffer;
        type Pipeline = ();
        type Heap = RefCell<HashMap<usize, (usize, u32)>>;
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

    impl ResourceBackend for CompactRecording {
        type Texture = usize;
        type Sampler = SamplerDesc;
        fn create_heap(&self, k: HeapKind, n: usize) -> Result<Self::Heap, String> {
            self.inner.create_heap(k, n)
        }
        fn heap_address(&self, h: &Self::Heap, i: usize) -> u64 {
            self.inner.heap_address(h, i)
        }
        fn write_buffer(&self, h: &Self::Heap, i: usize, b: &RecordedBuffer, p: *const u8, n: u32) {
            self.inner.write_buffer(h, i, b, p, n)
        }
        fn buffer_words(&self, b: &RecordedBuffer, p: *const u8, n: u32) -> Option<[u64; 3]> {
            self.inner.buffer_words(b, p, n)
        }
        fn write_buffer_words(&self, h: &Self::Heap, i: usize, b: &RecordedBuffer, w: [u64; 3], n: u32) {
            self.inner.write_buffer_words(h, i, b, w, n)
        }
        fn write_typed_buffer(
            &self,
            h: &Self::Heap,
            i: usize,
            b: &RecordedBuffer,
            p: *const u8,
            n: u32,
            f: Format,
            writable: bool,
        ) -> bool {
            self.typed_writes.borrow_mut().push((i, f, writable));
            self.inner.write_typed_buffer(h, i, b, p, n, f, writable)
        }
        fn write_texture(&self, h: &Self::Heap, i: usize, t: &usize, lod: f32) {
            self.inner.write_texture(h, i, t, lod)
        }
        fn write_sampler(&self, h: &Self::Heap, i: usize, s: &SamplerDesc, bias: f32) {
            self.inner.write_sampler(h, i, s, bias)
        }
        fn clear_entry(&self, h: &Self::Heap, i: usize) {
            self.inner.clear_entry(h, i)
        }
        fn flush_heap(&self, h: &Self::Heap) {
            self.inner.flush_heap(h)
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

    impl GraphicsBackend for CompactRecording {
        type RenderPipeline = ();
        fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> {
            unreachable!()
        }
        fn submit_passes(&self, _: &(), _: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
            Ok(())
        }
    }

    impl DescriptorBackend for CompactRecording {
        type Descriptor = RecordedEntry;
        type HeapWriter<'a> = crate::native::host::DirectHeapWriter<'a, Self>;
        fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
            self.heap_write_batches.set(self.heap_write_batches.get() + 1);
            crate::native::host::DirectHeapWriter::new(self, heap)
        }
        fn take_guest_feedback(&self, _: &Self::Heap) -> GuestFeedback {
            GuestFeedback {
                rejected_compact: self.compact_feedback.borrow_mut().take().unwrap_or_default(),
                ..GuestFeedback::default()
            }
        }
        fn translate_guest_compact(
            &self,
            _: &Self::Heap,
            job: &GuestCompactJob<'_, RecordedBuffer>,
        ) -> Option<Vec<u32>> {
            self.compact_calls.borrow_mut().push((
                job.entries.to_vec(),
                job.max_index,
                job.pairs_first,
            ));
            Some(if self.reject_compact.get() {
                job.entries.iter().map(|e| e.index).collect()
            } else {
                Vec::new()
            })
        }
        fn argument_words(&self, h: &Self::Heap, i: usize) -> Option<[u64; 3]> {
            self.inner.argument_words(h, i)
        }
        fn capture_descriptor(&self, h: &Self::Heap, i: usize) -> Self::Descriptor {
            self.capture_calls.set(self.capture_calls.get() + 1);
            self.inner.capture_descriptor(h, i)
        }
        fn write_descriptor(&self, h: &Self::Heap, i: usize, e: &Self::Descriptor) {
            self.descriptor_writes.borrow_mut().push(i);
            self.inner.write_descriptor(h, i, e)
        }
    }

    fn compact_test_host(records: &mut [[u32; 8]]) -> (NativeHost<CompactRecording>, Rc<NativeHeap<CompactRecording>>) {
        let mut host = NativeHost::new(CompactRecording::default());
        host.guest_mode = PrepMode::On;
        host.memory.mapped(
            0x7000_0000,
            65536,
            &PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 65536,
                memory_entry: None,
            },
            0,
        );
        let heap = host
            .heap(HeapKind::Resource, records.as_mut_ptr() as u64, records.len())
            .unwrap();
        (host, heap)
    }

    #[test]
    fn gd_direct_ring_refreshes_a_slot_already_claimed_by_deferred_mirroring() {
        use crate::descriptor::{self, View};
        let _on = descriptor::force_gd_direct(true);
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = compact_test_host(&mut records);
        descriptor::note_shader_visible_view_heap(heap.start, (records.len() * 32) as u64);
        let handle = heap.start + 4 * 32;

        descriptor::record_with_guest(handle, View::Constant(0x7000_0100, 256), true);
        assert!(host.mirror(handle).unwrap());
        assert!(heap.guest.borrow().guest_dirty.contains(4));
        assert!(descriptor::try_record_direct_guest_in(handle, &View::Constant(0x7000_0200, 256), &host.memory));
        host.claim_queued_guest_views();
        assert!(descriptor::try_record_direct_guest_in(handle, &View::Constant(0x7000_0300, 256), &host.memory));
        host.translate_guests();
        assert_eq!(host.backend.compact_calls.borrow()[0].0[0].v[0], 0x7000_0200);
        host.claim_queued_guest_views();
        host.translate_guests();
        assert_eq!(host.backend.compact_calls.borrow()[1].0[0].v[0], 0x7000_0300);
    }

    #[test]
    fn compact_snapshot_copies_immutable_dirty_slots_isolated_from_live_ring_overwrites() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = compact_test_host(&mut records);

        // Write three single-pool CBVs out-of-order (11, 3, 7) via the lock-free direct guest path.
        for &(slot_idx, offset) in &[(11usize, 0x300u64), (3, 0x100), (7, 0x200)] {
            let handle = heap.start + slot_idx as u64 * 32;
            assert!(crate::descriptor::try_record_direct_guest_in(
                handle,
                &crate::descriptor::View::Constant(0x7000_0000 + offset, 256),
                &host.memory,
            ));
        }
        let expected_v: Vec<[u32; 4]> = [3, 7, 11]
            .into_iter()
            .map(|i| [records[i][4], records[i][5], records[i][6], records[i][7]])
            .collect();

        // Bind table and claim slots (snapshots into GuestHeap::last).
        let roots = [Some(Root::Table(heap.clone(), 0))];
        host.remirror_tables(&roots, None);

        // Overwrite the live ring heap memory BEFORE translate_guests() runs (simulating CPU
        // ring-heap reuse while previous submission's compact job is being staged).
        for i in [3, 7, 11] {
            records[i] = [0xDEAD_BEEF; 8];
        }

        host.translate_guests();
        let calls = host.backend.compact_calls.borrow();
        assert_eq!(calls.len(), 1);
        let (ref entries, max_index, pairs_first) = calls[0];
        assert_eq!(pairs_first, 16);
        assert_eq!(max_index, 11);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0], GuestCompactEntry { index: 3, v: expected_v[0] });
        assert_eq!(entries[1], GuestCompactEntry { index: 7, v: expected_v[1] });
        assert_eq!(entries[2], GuestCompactEntry { index: 11, v: expected_v[2] });
    }

    #[test]
    fn direct_guest_slot_compact_fallback_mirrors_from_v_words_and_ignores_corrupted_live_slot() {
        let mut records = [[0u32; 8]; 8];
        let (host, heap) = compact_test_host(&mut records);

        let handle = heap.start + 2 * 32;
        assert!(crate::descriptor::try_record_direct_guest_in(
            handle,
            &crate::descriptor::View::Constant(0x7000_0400, 128),
            &host.memory,
        ));
        let v = [records[2][4], records[2][5], records[2][6], records[2][7]];
        let roots = [Some(Root::Table(heap.clone(), 0))];
        host.remirror_tables(&roots, None);
        host.translate_guests();
        assert!(!heap.mirrored.borrow().contains_key(&2));

        // Corrupt bytes 0..16 of slot 2 (half-overwritten live ring slot with old V# still in 16..32):
        // compact feedback must ignore it because `valid_slot` fails.
        let saved_head = [records[2][0], records[2][1], records[2][2], records[2][3]];
        records[2][3] ^= 0x10; // corrupt check word
        *host.backend.compact_feedback.borrow_mut() = Some(vec![(2, v)]);
        host.translate_guests();
        assert!(!heap.mirrored.borrow().contains_key(&2), "corrupted live slot must not trigger fallback");

        // Restore valid header and deliver compact rejection: direct guest slot must mirror
        // cleanly from its V# words without needing any entry in VIEWS.
        records[2][..4].copy_from_slice(&saved_head);
        *host.backend.compact_feedback.borrow_mut() = Some(vec![(2, v)]);
        host.translate_guests();
        assert!(heap.mirrored.borrow().contains_key(&2));
        assert_eq!(heap.heap.borrow()[&2], (0x3000_0400, 128));
    }

    #[test]
    fn materialize_typed_buffers_promotes_direct_guest_structured_4_8_16_on_demand() {
        use crate::descriptor::View;

        let mut records = [[0u32; 8]; 16];
        let (host, heap) = compact_test_host(&mut records);

        let mut res_buf = [0u32; 14];
        res_buf[0] = 1; // BUFFER
        let placed_srv = |addr: u64, count: u32, stride: u32| {
            let mut d = [0u32; 16];
            (d[0], d[1], d[6], d[7]) = (0, 1, count, stride);
            (d[10], d[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(false, res_buf, d)
        };
        let placed_uav = |addr: u64, count: u32, stride: u32| {
            let mut d = [0u32; 16];
            (d[0], d[1], d[4], d[5]) = (0, 1, count, stride);
            (d[10], d[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(true, res_buf, d)
        };

        // Slot 0: stride 4 SRV, slot 1: stride 8 placed UAV, slot 2: stride 16 SRV,
        // slot 3: stride 32 SRV (not typed-eligible), slot 4: CBV, slot 5: raw placed UAV.
        let mut raw_uav_desc = [0u32; 16];
        (raw_uav_desc[0], raw_uav_desc[1], raw_uav_desc[4], raw_uav_desc[8]) = (39, 1, 16, 1);
        (raw_uav_desc[10], raw_uav_desc[11]) = (0x7000_0A00, 0);
        let views = [
            placed_srv(0x7000_0000, 16, 4),
            placed_uav(0x7000_0200, 16, 8),
            placed_srv(0x7000_0400, 8, 16),
            placed_srv(0x7000_0600, 8, 32),
            View::Constant(0x7000_0800, 256),
            View::Placed(true, res_buf, raw_uav_desc),
        ];
        for (i, v) in views.iter().enumerate() {
            assert!(crate::descriptor::try_record_direct_guest_in(
                heap.start + i as u64 * 32,
                v,
                &host.memory,
            ));
        }

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding_raw = Binding {
            table_entries: vec![(0, 6)],
            typed_buffers: false,
            ..Binding::default()
        };
        let binding_typed = Binding {
            table_entries: vec![(0, 6)],
            typed_buffers: true,
            ..Binding::default()
        };

        let locks_before = crate::descriptor::VIEW_LOCKS.with(Cell::get);
        // 1. With typed_buffers == false: zero typed promotions; all 6 slots translate on GPU.
        host.remirror_tables(&roots, Some(&binding_raw));
        host.materialize_typed_buffers(&roots, Some(&binding_raw), None);
        assert_eq!(host.typed_views(), 0);
        assert!(host.backend.typed_writes.borrow().is_empty());
        host.translate_guests();
        let first_gpu: Vec<u32> = host
            .backend
            .compact_calls
            .borrow()
            .last()
            .unwrap()
            .0
            .iter()
            .map(|e| e.index)
            .collect();
        assert_eq!(first_gpu, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(crate::descriptor::VIEW_LOCKS.with(Cell::get), locks_before);

        // 2. With typed_buffers == true: slots 0, 1, 2 promote on demand with exact formats & writability;
        //    slots 3, 4, 5 are left alone; zero VIEW_LOCKS taken; GPU does not clobber promoted slots.
        host.backend.compact_calls.borrow_mut().clear();
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(host.typed_views(), 3);
        assert_eq!(
            *host.backend.typed_writes.borrow(),
            vec![
                (0, Format::R32Float, false),
                (1, Format::Rg32Float, true),
                (2, Format::Rgba32Float, false),
            ]
        );

        host.translate_guests();
        let after_promote_gpu: Vec<u32> = host
            .backend
            .compact_calls
            .borrow()
            .iter()
            .flat_map(|(entries, _, _)| entries.iter().map(|e| e.index))
            .collect();
        assert!(
            after_promote_gpu.is_empty(),
            "promoted slots must not be overwritten by translate_guest_compact"
        );

        // 3. Re-running remirror_tables + materialize_typed_buffers on unchanged slots does 0 writes.
        let writes_before = host.backend.typed_writes.borrow().len();
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(host.backend.typed_writes.borrow().len(), writes_before);
        assert_eq!(crate::descriptor::VIEW_LOCKS.with(Cell::get), locks_before);

        // 4. Overwriting promoted slot 1 with a new direct-guest buffer evicts promotion and
        //    routes the new descriptor back through GPU translation cleanly.
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 32,
            &placed_uav(0x7000_0C00, 16, 32),
            &host.memory,
        ));
        host.backend.compact_calls.borrow_mut().clear();
        host.remirror_tables(&roots, Some(&binding_raw));
        host.translate_guests();
        let overwritten_gpu: Vec<u32> = host
            .backend
            .compact_calls
            .borrow()
            .iter()
            .flat_map(|(entries, _, _)| entries.iter().map(|e| e.index))
            .collect();
        assert_eq!(overwritten_gpu, vec![1]);

        // 5. A pool remap invalidates remaining promoted slots so next typed use re-promotes them.
        let pool2 = PoolInfo {
            id: 2,
            base: 0x4000_0000,
            len: 65536,
            memory_entry: None,
        };
        host.memory.mapped(0x7000_0000, pool2.len, &pool2, 0);
        let writes_before = host.backend.typed_writes.borrow().len();
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(
            host.backend.typed_writes.borrow().len(),
            writes_before + 2,
            "slots 0 and 2 must re-promote against the remapped pool"
        );
        assert_eq!(heap.heap.borrow()[&0], (0x4000_0000, 64));
        assert_eq!(heap.heap.borrow()[&2], (0x4000_0400, 128));
        assert_eq!(crate::descriptor::VIEW_LOCKS.with(Cell::get), locks_before);
        crate::descriptor::drain_direct_guest_handles(|_| {});
    }

    #[test]
    fn gd_direct_typed_promotion_respects_the_shader_slot_mask() {
        use crate::descriptor::{self, View};
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = compact_test_host(&mut records);
        let mut res = [0; 14];
        res[0] = 1;
        let mut desc = [0; 16];
        (desc[1], desc[6], desc[7], desc[10]) = (1, 8, 16, 0x7000_0400);
        for index in 0..2 {
            let handle = heap.start + index * 32;
            assert!(descriptor::try_record_direct_guest_in(handle, &View::Placed(false, res, desc), &host.memory));
        }
        let mut masks = [0; 16];
        masks[0] = 1 << 1;
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 2)],
            typed_buffers: true,
            typed_buf_masks: Some(masks),
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        host.materialize_typed_buffers(&roots, Some(&binding), None);
        assert_eq!(host.typed_views.get(), 1);
        assert!(!heap.guest.borrow().promoted_bits.contains(0));
        assert!(heap.guest.borrow().promoted_bits.contains(1));
        descriptor::drain_direct_guest_handles(|_| {});
    }

    #[test]
    fn bits_for_each_in_range_respects_word_boundaries() {
        let mut bits = Bits::default();
        for i in [0usize, 1, 63, 64, 65, 127, 128, 190] {
            bits.set(i);
        }
        let collect = |s: usize, e: usize| {
            let mut out = Vec::new();
            bits.for_each_in_range(s, e, |i| out.push(i));
            out
        };
        assert_eq!(collect(0, 0), Vec::<usize>::new());
        assert_eq!(collect(0, 1), vec![0]);
        assert_eq!(collect(0, 64), vec![0, 1, 63]);
        assert_eq!(collect(63, 64), vec![63]);
        assert_eq!(collect(63, 65), vec![63, 64]);
        assert_eq!(collect(64, 128), vec![64, 65, 127]);
        assert_eq!(collect(127, 300), vec![127, 128, 190]);
        assert_eq!(collect(256, 512), Vec::<usize>::new());
    }

    #[test]
    fn typed_candidates_bitmap_and_cache_replay_ring_copies() {
        use crate::descriptor::View;

        let mut records = [[0u32; 8]; 16];
        let (host, heap) = compact_test_host(&mut records);

        let mut res_buf = [0u32; 14];
        res_buf[0] = 1; // BUFFER
        let placed_srv = |addr: u64, count: u32, stride: u32| {
            let mut d = [0u32; 16];
            (d[0], d[1], d[6], d[7]) = (0, 1, count, stride);
            (d[10], d[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(false, res_buf, d)
        };

        // Slot 0: CBV only -> typed_candidates stays 0.
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start,
            &View::Constant(0x7000_0000, 256),
            &host.memory,
        ));
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding_typed = Binding {
            table_entries: vec![(0, 12)],
            typed_buffers: true,
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding_typed));
        assert_eq!(heap.guest.borrow().typed_candidates_count, 0);

        // Slot 2: stride 4 SRV -> sets candidate bit 2, then overwriting with CBV clears it.
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 2 * 32,
            &placed_srv(0x7000_0400, 16, 4),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        assert_eq!(heap.guest.borrow().typed_candidates_count, 1);
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 2 * 32,
            &View::Constant(0x7000_0800, 256),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        assert_eq!(heap.guest.borrow().typed_candidates_count, 0);

        // Slot 4: stride 8 SRV -> cold promotion calls write_typed_buffer once, clears candidate.
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 4 * 32,
            &placed_srv(0x7000_1000, 16, 8),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        assert_eq!(heap.guest.borrow().typed_candidates_count, 1);
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(heap.guest.borrow().typed_candidates_count, 0);
        assert_eq!(host.backend.typed_writes.borrow().len(), 1);
        assert!(host.backend.descriptor_writes.borrow().is_empty());

        // Slot 9: fresh dynamic-ring copy of the EXACT SAME stride 8 SRV -> hits direct_typed_cache
        // via write_descriptor with ZERO additional write_typed_buffer calls.
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 9 * 32,
            &placed_srv(0x7000_1000, 16, 8),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        assert_eq!(heap.guest.borrow().typed_candidates_count, 1);
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(heap.guest.borrow().typed_candidates_count, 0);
        assert_eq!(host.backend.typed_writes.borrow().len(), 1);
        assert_eq!(*host.backend.descriptor_writes.borrow(), vec![9]);
        assert_eq!(heap.heap.borrow()[&9], (0x3000_1000, 128));

        // Pool remap invalidates direct_typed_cache so a new copy re-resolves against pool2.
        let pool2 = PoolInfo {
            id: 2,
            base: 0x5000_0000,
            len: 65536,
            memory_entry: None,
        };
        host.memory.mapped(0x7000_0000, pool2.len, &pool2, 0);
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 10 * 32,
            &placed_srv(0x7000_1000, 16, 8),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(heap.heap.borrow()[&10], (0x5000_1000, 128));
        assert!(
            host.backend.typed_writes.borrow().len() >= 2,
            "remap must miss stale direct_typed_cache entry"
        );
        crate::descriptor::drain_direct_guest_handles(|_| {});
    }

    #[test]
    fn direct_typed_cache_and_promoted_slots_survive_no_remap_and_unrelated_selective_remap() {
        use crate::descriptor::View;
        let mut host = NativeHost::new(CompactRecording::default());
        host.guest_mode = PrepMode::On;
        host.cache_mirrors = true;
        host.follow_pool_views = true;
        let pool1 = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 65536,
            memory_entry: None,
        };
        let pool2 = PoolInfo {
            id: 2,
            base: 0x5000_0000,
            len: 65536,
            memory_entry: None,
        };
        let pool3 = PoolInfo {
            id: 3,
            base: 0x6000_0000,
            len: 65536,
            memory_entry: None,
        };
        host.memory.mapped(0x7000_0000, pool1.len, &pool1, 0);
        host.memory.mapped(0x7100_0000, pool2.len, &pool2, 0);
        host.refresh_spans();

        let mut slots = [0u32; 8 * 16];
        let heap = host
            .heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 16)
            .unwrap();
        let binding_typed = Binding {
            table_entries: vec![(0, 16)],
            typed_buffers: true,
            ..Binding::default()
        };
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let placed_srv = |va: u64, elems: u32, stride: u32| {
            let mut res = [0u32; 14];
            res[0] = 1;
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[6], desc[7]) = (0, 1, elems, stride);
            (desc[10], desc[11]) = (va as u32, (va >> 32) as u32);
            View::Placed(false, res, desc)
        };

        // Promote slot 0 (VA 0x7000_1000) and slot 1 (VA 0x7100_1000).
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start,
            &placed_srv(0x7000_1000, 16, 8),
            &host.memory,
        ));
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 32,
            &placed_srv(0x7100_1000, 16, 8),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(host.backend.typed_writes.borrow().len(), 2);
        assert_eq!(heap.guest.borrow().promoted_count, 2);

        // `no_remap` pool_created bump: both promoted_slots and DirectTypedCache must survive!
        host.memory.pool_created(&pool3);
        host.refresh_spans();
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 2 * 32,
            &placed_srv(0x7000_1000, 16, 8),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(
            host.backend.typed_writes.borrow().len(),
            2,
            "no_remap must preserve DirectTypedCache"
        );
        assert_eq!(heap.guest.borrow().promoted_count, 3, "no_remap must preserve promoted_slots");

        // Selective remap of 0x7100_0000: evicts ONLY slot 1 / 0x7100_1000, keeps 0x7000_1000!
        host.memory.mapped(0x7100_0000, pool3.len, &pool3, 0);
        host.refresh_spans();
        assert_eq!(
            heap.guest.borrow().promoted_count,
            2,
            "selective remap must evict only overlapping promoted slot 1"
        );
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 3 * 32,
            &placed_srv(0x7000_1000, 16, 8),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        // Evicted slot 1 re-promotes against pool3 (1 write: 2 -> 3); untouched slot 3 hits DirectTypedCache!
        assert_eq!(heap.heap.borrow()[&1], (0x6000_1000, 128));
        assert_eq!(heap.heap.borrow()[&3], (0x3000_1000, 128));
        assert_eq!(
            host.backend.typed_writes.borrow().len(),
            3,
            "only overlapping slot 1 re-promotes; unrelated 0x7000_1000 hits DirectTypedCache"
        );
        assert!(
            host.backend.descriptor_writes.borrow().contains(&3),
            "slot 3 must replay from surviving DirectTypedCache entry"
        );

        // Non-selective remap (`!own_same`): fails closed and wipes both promoted_slots and DirectTypedCache.
        host.register_own_buffer(0x9999, 0x8000_0000, 65536);
        host.refresh_spans();
        assert_eq!(
            heap.guest.borrow().promoted_count,
            0,
            "non-selective refresh must clear promoted_slots"
        );
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 4 * 32,
            &placed_srv(0x7000_1000, 16, 8),
            &host.memory,
        ));
        let writes_before = host.backend.typed_writes.borrow().len();
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert!(
            host.backend.typed_writes.borrow().len() > writes_before,
            "non-selective refresh must clear DirectTypedCache"
        );
        crate::descriptor::drain_direct_guest_handles(|_| {});
    }

    #[test]
    fn promote_direct_guest_typed_list_batches_cache_hits_and_flushes_before_miss() {
        use crate::descriptor::View;

        let mut records = [[0u32; 8]; 16];
        let (host, heap) = compact_test_host(&mut records);

        let mut res_buf = [0u32; 14];
        res_buf[0] = 1; // BUFFER
        let placed_srv = |addr: u64, count: u32, stride: u32| {
            let mut d = [0u32; 16];
            (d[0], d[1], d[6], d[7]) = (0, 1, count, stride);
            (d[10], d[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(false, res_buf, d)
        };
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding_typed = Binding {
            table_entries: vec![(0, 16)],
            typed_buffers: true,
            ..Binding::default()
        };

        // Seed DirectTypedCache with addr 0x7000_1000 via slot 0.
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start,
            &placed_srv(0x7000_1000, 16, 8),
            &host.memory,
        ));
        host.remirror_tables(&roots, Some(&binding_typed));
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(host.backend.typed_writes.borrow().len(), 1);
        host.backend.descriptor_writes.borrow_mut().clear();
        host.backend.heap_write_batches.set(0);

        // Stage 3 consecutive cache hits (slots 1, 2, 3), a miss (slot 4), and 2 more hits (slots 5, 6).
        for (idx, addr) in [
            (1usize, 0x7000_1000u64),
            (2, 0x7000_1000),
            (3, 0x7000_1000),
            (4, 0x7000_2000),
            (5, 0x7000_1000),
            (6, 0x7000_2000),
        ] {
            assert!(crate::descriptor::try_record_direct_guest_in(
                heap.start + (idx as u64) * 32,
                &placed_srv(addr, 16, 8),
                &host.memory,
            ));
        }
        host.remirror_tables(&roots, Some(&binding_typed));
        host.backend.heap_write_batches.set(0);
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);

        assert_eq!(
            *host.backend.descriptor_writes.borrow(),
            vec![1, 2, 3, 5, 6],
            "all 5 cached hits must replay via HeapWriteBatch::write_descriptor"
        );
        assert_eq!(
            host.backend.typed_writes.borrow().len(),
            2,
            "only slot 4 should miss and call write_typed_buffer"
        );
        assert_eq!(
            host.backend.heap_write_batches.get(),
            2,
            "slots 1..=3 share batch 1, slot 4 miss flushes it, slots 5..=6 share batch 2"
        );
        crate::descriptor::drain_direct_guest_handles(|_| {});
    }

    #[test]
    fn direct_typed_cache_2gen_rotation_preserves_hot_and_evicts_both_generations() {
        let mut cache: DirectTypedCache<u32> = DirectTypedCache::default();
        let key = |i: u32| ([i, 0, 0, 0], false);
        let cap = DirectTypedCache::<u32>::LIMIT as u32;

        // Fill `hot` to cap (4096 entries).
        for i in 0..cap {
            cache.insert(key(i), 1, 0x1000_0000 + u64::from(i) * 64, 64, (i, true));
        }
        assert_eq!(cache.hot.len(), cap as usize);
        assert!(cache.cold.is_empty());

        // One more insert rotates `hot` -> `cold` instead of cliff-clearing.
        cache.insert(key(cap), 1, 0x2000_0000, 64, (cap, true));
        assert_eq!(cache.hot.len(), 1);
        assert_eq!(cache.cold.len(), cap as usize);

        // Accessing key(0) in `cold` promotes it back into `hot`.
        assert_eq!(cache.get(key(0), 1), Some((&0, true)));
        assert!(cache.hot.contains_key(&key(0)));
        assert!(!cache.cold.contains_key(&key(0)));

        // Fill `hot` again and rotate a second time: promoted key(0) survives in `cold`,
        // while untouched key(1) from generation 0 is evicted.
        for i in (cap + 1)..(2 * cap) {
            cache.insert(key(i), 1, 0x3000_0000 + u64::from(i) * 64, 64, (i, true));
        }
        assert_eq!(cache.get(key(0), 1), Some((&0, true)), "promoted entry survives rotation");
        assert_eq!(cache.get(key(1), 1), None, "untouched cold entry is evicted on rotation");

        // Evict overlapping spans from BOTH `hot` and `cold` while keeping non-overlapping entries.
        cache.insert(key(90_000), 1, 0x5000_0000, 0x1000, (90_000, true)); // in hot
        let cold_key = key(cap + 1); // currently in cold (addr 0x3000_0000 + (cap+1)*64)
        let cold_addr = 0x3000_0000 + u64::from(cap + 1) * 64;
        assert!(cache.cold.contains_key(&cold_key));
        assert!(cache.hot.contains_key(&key(90_000)));
        cache.evict_overlapping(|&(addr, _)| addr == 0x5000_0000 || addr == cold_addr);
        assert_eq!(cache.get(key(90_000), 1), None, "overlapping hot entry must evict");
        assert_eq!(cache.get(cold_key, 1), None, "overlapping cold entry must evict");
        assert_eq!(cache.get(key(0), 1), Some((&0, true)), "unrelated hot entry must survive");
        assert_eq!(cache.get(key(cap + 2), 1), Some((&(cap + 2), true)), "unrelated cold entry must survive");

        // Floor bump and clear() must wipe BOTH `hot` and `cold`.
        assert_eq!(cache.get(key(0), 2), None, "floor bump clears both generations");
        assert!(cache.hot.is_empty() && cache.cold.is_empty());
        cache.insert(key(10), 2, 0x1000, 64, (10, true));
        cache.clear();
        assert!(cache.hot.is_empty() && cache.cold.is_empty());
    }

    #[test]
    fn typed_content_cache_2gen_rotation_preserves_hot_and_evicts_both_generations() {
        let mut cache: crate::native::host::TypedContentCache<u32> =
            crate::native::host::TypedContentCache::default();
        let key = |i: u32| (0x1000_0000 + u64::from(i) * 64, 64u32, Format::R32Float, false);
        let cap = crate::native::host::TypedContentCache::<u32>::LIMIT as u32;

        // Fill `hot` to cap (4096 entries).
        for i in 0..cap {
            cache.insert(key(i), 1, 0, 0, (Rc::new(i), true));
        }
        // Trigger rotation (`hot` -> `cold`).
        cache.insert(key(cap), 1, 0, 0, (Rc::new(cap), true));

        // Promote key(0) from `cold` -> `hot`.
        assert_eq!(cache.get(key(0), 1, 0, 0).map(|(d, t)| (**d, t)), Some((0, true)));

        // Fill `hot` again and trigger a second rotation.
        for i in (cap + 1)..(2 * cap) {
            cache.insert(key(i), 1, 0, 0, (Rc::new(i), true));
        }
        assert_eq!(
            cache.get(key(0), 1, 0, 0).map(|(d, t)| (**d, t)),
            Some((0, true)),
            "promoted entry survives cap rotation"
        );
        assert!(
            cache.get(key(1), 1, 0, 0).is_none(),
            "untouched cold entry is evicted after second rotation"
        );

        // `evict_overlapping` must evict matching ranges from BOTH `hot` and `cold`.
        let hot_key = (0x6000_0000u64, 0x1000u32, Format::R32Float, false);
        cache.insert(hot_key, 1, 0, 0, (Rc::new(777), true));
        let cold_key = key(cap + 1);
        cache.evict_overlapping(|&(addr, _)| addr == hot_key.0 || addr == cold_key.0);
        assert!(cache.get(hot_key, 1, 0, 0).is_none(), "overlapping hot entry must evict");
        assert!(cache.get(cold_key, 1, 0, 0).is_none(), "overlapping cold entry must evict");
        assert_eq!(
            cache.get(key(0), 1, 0, 0).map(|(d, t)| (**d, t)),
            Some((0, true)),
            "non-overlapping hot entry survives"
        );
        assert_eq!(
            cache.get(key(cap + 2), 1, 0, 0).map(|(d, t)| (**d, t)),
            Some((cap + 2, true)),
            "non-overlapping cold entry survives"
        );

        // Generation / spans_replaced / own_made bump clears BOTH generations.
        assert!(cache.get(key(0), 1, 1, 0).is_none(), "spans_replaced bump clears both generations");
        cache.insert(key(5), 1, 1, 0, (Rc::new(5), true));
        assert!(cache.get(key(5), 1, 1, 1).is_none(), "own_made bump clears both generations");
        cache.insert(key(6), 1, 1, 1, (Rc::new(6), true));
        cache.clear();
        assert!(cache.get(key(6), 1, 1, 1).is_none(), "clear empties both generations");
    }

    #[test]
    fn materialize_typed_drained_captures_descriptor_once_per_miss_and_zero_on_content_hit() {
        use crate::descriptor::View;

        let mut records = [[0u32; 8]; 8];
        let (host, heap) = compact_test_host(&mut records);

        // Placed typed buffer SRV (R32G32B32A32_FLOAT = 2, dimension Buffer = 1, 8 elements)
        // recorded via standard VIEWS tickets (NOT direct guest) so it runs `materialize_typed_drained`.
        let mut res = [0u32; 14];
        res[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_1000, 0);
        let view = View::Placed(false, res, desc);
        crate::descriptor::record(heap.start, view.clone());
        crate::descriptor::record(heap.start + 32, view);

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding_raw = Binding {
            table_entries: vec![(0, 2)],
            typed_buffers: false,
            ..Binding::default()
        };
        let binding_typed = Binding {
            table_entries: vec![(0, 2)],
            typed_buffers: true,
            ..Binding::default()
        };

        // Initial raw mirror populates `mirror_cache` (raw descriptor) and marks slots pending typed.
        host.remirror_tables(&roots, Some(&binding_raw));
        host.backend.capture_calls.set(0);
        host.backend.typed_writes.borrow_mut().clear();

        // Materialize slot 0 (miss: writes typed buffer, populates BOTH mirror_cache.typed and
        // typed_content_cache with a SINGLE capture_descriptor call) and slot 1 (fresh VIEWS ticket
        // with same (addr, size, format, writable): hits typed_content_cache and back-populates
        // mirror_cache.typed with ZERO additional capture_descriptor calls!).
        host.materialize_typed_buffers(&roots, Some(&binding_typed), None);
        assert_eq!(
            host.backend.typed_writes.borrow().len(),
            1,
            "slot 0 misses and writes typed buffer; slot 1 replays from TypedContentCache"
        );
        assert_eq!(
            host.backend.capture_calls.get(),
            1,
            "materialize_typed_drained must capture_descriptor ONCE per miss and ZERO times on TypedContentCache hit"
        );
        // Both records in mirror_cache now have `c.typed` populated.
        let rec0: [u8; 12] = unsafe { std::ptr::read_unaligned(heap.start as *const [u8; 12]) };
        let rec1: [u8; 12] = unsafe { std::ptr::read_unaligned((heap.start + 32) as *const [u8; 12]) };
        let cache = host.mirror_cache.borrow();
        assert!(cache.get(&rec0).and_then(|c| c.typed.get()).is_some());
        assert!(cache.get(&rec1).and_then(|c| c.typed.get()).is_some());
    }
}
