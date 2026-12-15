//! 3-tier power-of-2 hierarchical spatial interval index (1 MiB / 8 MiB / 64 MiB + overflow)
//! backed by a Fibonacci-hashed open-addressed bucket map with Knuth Algorithm R backward-shift
//! deletion (zero tombstones, zero per-bucket heap allocations, O(1) insert/update/remove, and
//! O(changes) overlap queries).

const NONE_IDX: u32 = 0x7FFF_FFFF;
const TIER_SHIFTS: [u32; 3] = [20, 23, 26]; // 1 MiB, 8 MiB, 64 MiB
const TIER_MAX_SPAN: [u64; 3] = [1 << 20, 1 << 23, 1 << 26];
const TIER_OVERFLOW: u8 = 3;
const TIER_EMPTY: u8 = u8::MAX;
const FIB_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
fn fib_index(key: u64, shift: u32) -> usize {
    (key.wrapping_mul(FIB_MULT) >> shift) as usize
}

/// Compact open-addressed `u64 -> u32` map using Fibonacci hashing and Knuth Algorithm R
/// backward-shift deletion (`NONE_IDX` sentinel, zero tombstones).
struct BucketHeadMap {
    slots: Vec<(u64, u32)>,
    len: usize,
    shift: u32,
}

impl BucketHeadMap {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            shift: 0,
        }
    }

    fn clear(&mut self) {
        if !self.slots.is_empty() {
            self.slots.fill((0, NONE_IDX));
        }
        self.len = 0;
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    fn alloc_table(&mut self, cap: usize) {
        debug_assert!(cap.is_power_of_two() && cap >= 16);
        self.slots = vec![(0, NONE_IDX); cap];
        self.shift = 64 - cap.trailing_zeros();
        self.len = 0;
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() {
            64
        } else {
            self.slots.len() * 2
        };
        let old = std::mem::replace(&mut self.slots, vec![(0, NONE_IDX); new_cap]);
        self.shift = 64 - new_cap.trailing_zeros();
        let mask = new_cap - 1;
        for (k, v) in old {
            if v != NONE_IDX {
                let mut i = fib_index(k, self.shift);
                while self.slots[i].1 != NONE_IDX {
                    i = (i + 1) & mask;
                }
                self.slots[i] = (k, v);
            }
        }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut i = fib_index(key, self.shift);
        loop {
            // SAFETY: `i <= mask < self.slots.len()` because `self.len > 0` implies non-empty power-of-2 table.
            let (k, v) = unsafe { *self.slots.get_unchecked(i) };
            if v == NONE_IDX {
                return None;
            }
            if k == key {
                return Some(v);
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: u64, head: u32) -> u32 {
        debug_assert!(head != NONE_IDX);
        if self.slots.is_empty() {
            self.alloc_table(64);
        } else if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut i = fib_index(key, self.shift);
        loop {
            // SAFETY: `i <= mask < self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(i) };
            if slot.1 == NONE_IDX {
                *slot = (key, head);
                self.len += 1;
                return NONE_IDX;
            }
            if slot.0 == key {
                let prev = slot.1;
                slot.1 = head;
                return prev;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    fn update_existing(&mut self, key: u64, head: u32) {
        debug_assert!(head != NONE_IDX && self.len > 0);
        let mask = self.slots.len() - 1;
        let mut i = fib_index(key, self.shift);
        loop {
            // SAFETY: `i <= mask < self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(i) };
            debug_assert!(slot.1 != NONE_IDX, "update_existing called for absent key");
            if slot.0 == key {
                slot.1 = head;
                return;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    fn remove(&mut self, key: u64) {
        if self.len == 0 {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut i = fib_index(key, self.shift);
        loop {
            // SAFETY: `i <= mask < self.slots.len()`.
            let (k, v) = unsafe { *self.slots.get_unchecked(i) };
            if v == NONE_IDX {
                return;
            }
            if k == key {
                break;
            }
            i = (i + 1) & mask;
        }

        let mut hole = i;
        let mut curr = (hole + 1) & mask;
        loop {
            // SAFETY: `curr <= mask < self.slots.len()`.
            let (ck, cv) = unsafe { *self.slots.get_unchecked(curr) };
            if cv == NONE_IDX {
                break;
            }
            let home = fib_index(ck, self.shift);
            if (hole.wrapping_sub(home) & mask) < (curr.wrapping_sub(home) & mask) {
                // SAFETY: `hole <= mask < self.slots.len()`.
                unsafe {
                    *self.slots.get_unchecked_mut(hole) = (ck, cv);
                }
                hole = curr;
            }
            curr = (curr + 1) & mask;
        }
        // SAFETY: `hole <= mask < self.slots.len()`.
        unsafe {
            *self.slots.get_unchecked_mut(hole) = (0, NONE_IDX);
        }
        self.len -= 1;
    }
}

/// Compact open-addressed `u64 -> V` map using Fibonacci hashing and Knuth Algorithm R
/// backward-shift deletion (zero tombstones, supports every `u64` key including `0` and `u64::MAX`).
pub(super) struct FlatU64Map<V: Copy> {
    slots: Vec<(u64, V, bool)>,
    len: usize,
    shift: u32,
}

impl<V: Copy + Default> Default for FlatU64Map<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Copy + Default> FlatU64Map<V> {
    pub(super) fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            shift: 0,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        if self.len != 0 {
            self.slots.fill((0, V::default(), false));
            self.len = 0;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() {
            64
        } else {
            self.slots.len() * 2
        };
        let old = std::mem::replace(&mut self.slots, vec![(0, V::default(), false); new_cap]);
        self.shift = 64 - new_cap.trailing_zeros();
        let mask = new_cap - 1;
        for (k, v, occ) in old {
            if occ {
                let mut i = fib_index(k, self.shift);
                while self.slots[i].2 {
                    i = (i + 1) & mask;
                }
                self.slots[i] = (k, v, true);
            }
        }
    }

    #[inline]
    pub(super) fn get(&self, key: u64) -> Option<V> {
        if self.len == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut i = fib_index(key, self.shift);
        loop {
            // SAFETY: `i <= mask < self.slots.len()` when `self.len > 0`.
            let (k, v, occ) = unsafe { *self.slots.get_unchecked(i) };
            if !occ {
                return None;
            }
            if k == key {
                return Some(v);
            }
            i = (i + 1) & mask;
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        if self.len == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut i = fib_index(key, self.shift);
        loop {
            // SAFETY: `i <= mask < self.slots.len()` when `self.len > 0`.
            let (k, occ) = unsafe {
                let s = self.slots.get_unchecked(i);
                (s.0, s.2)
            };
            if !occ {
                return None;
            }
            if k == key {
                // SAFETY: `i <= mask < self.slots.len()`.
                return Some(unsafe { &mut self.slots.get_unchecked_mut(i).1 });
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, key: u64, val: V) -> Option<V> {
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut i = fib_index(key, self.shift);
        loop {
            // SAFETY: `i <= mask < self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(i) };
            if !slot.2 {
                *slot = (key, val, true);
                self.len += 1;
                return None;
            }
            if slot.0 == key {
                let old = slot.1;
                slot.1 = val;
                return Some(old);
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(super) fn remove(&mut self, key: u64) -> Option<V> {
        if self.len == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut i = fib_index(key, self.shift);
        let old_val;
        loop {
            // SAFETY: `i <= mask < self.slots.len()`.
            let (k, v, occ) = unsafe { *self.slots.get_unchecked(i) };
            if !occ {
                return None;
            }
            if k == key {
                old_val = v;
                break;
            }
            i = (i + 1) & mask;
        }

        let mut hole = i;
        let mut curr = (hole + 1) & mask;
        loop {
            // SAFETY: `curr <= mask < self.slots.len()`.
            let entry = unsafe { *self.slots.get_unchecked(curr) };
            if !entry.2 {
                break;
            }
            let home = fib_index(entry.0, self.shift);
            if (hole.wrapping_sub(home) & mask) < (curr.wrapping_sub(home) & mask) {
                // SAFETY: `hole <= mask < self.slots.len()`.
                unsafe {
                    *self.slots.get_unchecked_mut(hole) = entry;
                }
                hole = curr;
            }
            curr = (curr + 1) & mask;
        }
        // SAFETY: `hole <= mask < self.slots.len()`.
        unsafe {
            *self.slots.get_unchecked_mut(hole) = (0, V::default(), false);
        }
        self.len -= 1;
        Some(old_val)
    }
}

#[derive(Clone, Copy)]
struct PoolNode<T: Copy> {
    start: u64,
    end: u64,
    val: T,
    prev: u32,
    next: u32,
}

/// Opaque O(1) removal handle stored per indexed slot.
#[derive(Clone, Copy)]
pub(super) struct SpatialHandle {
    node0: u32,
    node1: u32,
    tier: u8,
}

impl Default for SpatialHandle {
    #[inline]
    fn default() -> Self {
        Self {
            node0: NONE_IDX,
            node1: NONE_IDX,
            tier: TIER_EMPTY,
        }
    }
}

struct BucketTier<T: Copy> {
    shift: u32,
    buckets: BucketHeadMap,
    nodes: Vec<PoolNode<T>>,
    free_head: u32,
    live_nodes: usize,
}

impl<T: Copy> BucketTier<T> {
    fn new(shift: u32) -> Self {
        Self {
            shift,
            buckets: BucketHeadMap::new(),
            nodes: Vec::new(),
            free_head: NONE_IDX,
            live_nodes: 0,
        }
    }

    fn clear(&mut self) {
        self.buckets.clear();
        self.nodes.clear();
        self.free_head = NONE_IDX;
        self.live_nodes = 0;
    }

    #[inline]
    fn alloc_node(&mut self, node: PoolNode<T>) -> u32 {
        if self.free_head != NONE_IDX {
            let idx = self.free_head;
            self.free_head = self.nodes[idx as usize].next;
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            assert!(idx < NONE_IDX, "BucketTier node pool capacity exceeded");
            self.nodes.push(node);
            idx
        }
    }

    #[inline]
    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize].next = self.free_head;
        self.free_head = idx;
    }

    #[inline]
    fn link_bucket(&mut self, bucket: u64, start: u64, end: u64, val: T) -> u32 {
        let node_idx = self.alloc_node(PoolNode {
            start,
            end,
            val,
            prev: NONE_IDX,
            next: NONE_IDX,
        });
        let old_head = self.buckets.insert(bucket, node_idx);
        if old_head != NONE_IDX {
            self.nodes[node_idx as usize].next = old_head;
            self.nodes[old_head as usize].prev = node_idx;
        }
        self.live_nodes += 1;
        node_idx
    }

    #[inline]
    fn unlink_bucket(&mut self, bucket: u64, node_idx: u32) {
        let node = self.nodes[node_idx as usize];
        let prev = node.prev;
        let next = node.next;
        if prev == NONE_IDX {
            if next == NONE_IDX {
                self.buckets.remove(bucket);
            } else {
                self.nodes[next as usize].prev = NONE_IDX;
                self.buckets.update_existing(bucket, next);
            }
        } else {
            self.nodes[prev as usize].next = next;
            if next != NONE_IDX {
                self.nodes[next as usize].prev = prev;
            }
        }
        self.free_node(node_idx);
        self.live_nodes -= 1;
    }
}

/// 3-tier hierarchical interval index mapping half-open byte ranges `[start, end)` to `T` ids.
pub(super) struct IntervalIndex<T: Copy = u32> {
    tiers: [BucketTier<T>; 3],
    overflow_nodes: Vec<PoolNode<T>>,
    overflow_head: u32,
    overflow_free: u32,
}

impl<T: Copy> Default for IntervalIndex<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> IntervalIndex<T> {
    pub(super) fn new() -> Self {
        Self {
            tiers: [
                BucketTier::new(TIER_SHIFTS[0]),
                BucketTier::new(TIER_SHIFTS[1]),
                BucketTier::new(TIER_SHIFTS[2]),
            ],
            overflow_nodes: Vec::new(),
            overflow_head: NONE_IDX,
            overflow_free: NONE_IDX,
        }
    }

    pub(super) fn clear(&mut self) {
        for tier in &mut self.tiers {
            tier.clear();
        }
        self.overflow_nodes.clear();
        self.overflow_head = NONE_IDX;
        self.overflow_free = NONE_IDX;
    }

    #[inline]
    pub(super) fn insert(&mut self, start: u64, end: u64, val: T) -> SpatialHandle {
        if start >= end {
            return SpatialHandle::default();
        }
        let span = end - start;
        let tier_idx = if span <= TIER_MAX_SPAN[0] {
            0
        } else if span <= TIER_MAX_SPAN[1] {
            1
        } else if span <= TIER_MAX_SPAN[2] {
            2
        } else {
            let node = PoolNode {
                start,
                end,
                val,
                prev: NONE_IDX,
                next: self.overflow_head,
            };
            let idx = if self.overflow_free != NONE_IDX {
                let i = self.overflow_free;
                self.overflow_free = self.overflow_nodes[i as usize].next;
                self.overflow_nodes[i as usize] = node;
                i
            } else {
                let i = self.overflow_nodes.len() as u32;
                assert!(i < NONE_IDX, "IntervalIndex overflow pool exceeded");
                self.overflow_nodes.push(node);
                i
            };
            if self.overflow_head != NONE_IDX {
                self.overflow_nodes[self.overflow_head as usize].prev = idx;
            }
            self.overflow_head = idx;
            return SpatialHandle {
                node0: idx,
                node1: NONE_IDX,
                tier: TIER_OVERFLOW,
            };
        };

        let tier = &mut self.tiers[tier_idx];
        let shift = tier.shift;
        let b0 = start >> shift;
        let b1 = (end - 1) >> shift;
        debug_assert!(b1 == b0 || b1 == b0 + 1);
        let node0 = tier.link_bucket(b0, start, end, val);
        let node1 = if b1 != b0 {
            tier.link_bucket(b1, start, end, val)
        } else {
            NONE_IDX
        };
        SpatialHandle {
            node0,
            node1,
            tier: tier_idx as u8,
        }
    }

    #[inline]
    pub(super) fn remove(&mut self, handle: SpatialHandle) {
        if handle.tier == TIER_EMPTY {
            return;
        }
        if handle.tier == TIER_OVERFLOW {
            let idx = handle.node0;
            let node = self.overflow_nodes[idx as usize];
            let prev = node.prev;
            let next = node.next;
            if prev == NONE_IDX {
                self.overflow_head = next;
            } else {
                self.overflow_nodes[prev as usize].next = next;
            }
            if next != NONE_IDX {
                self.overflow_nodes[next as usize].prev = prev;
            }
            self.overflow_nodes[idx as usize].next = self.overflow_free;
            self.overflow_free = idx;
            return;
        }
        let tier = &mut self.tiers[handle.tier as usize];
        let b0 = tier.nodes[handle.node0 as usize].start >> tier.shift;
        tier.unlink_bucket(b0, handle.node0);
        if handle.node1 != NONE_IDX {
            tier.unlink_bucket(b0 + 1, handle.node1);
        }
    }

    /// Invokes `f(val)` for every indexed interval overlapping at least one sorted, disjoint
    /// half-open range in `changed` (`(start, end)` with `start < end`). A straddling interval
    /// may be reported twice; callers deduplicating via a bitset absorb duplicates in O(1).
    pub(super) fn for_each_overlapping(&self, changed: &[(usize, usize)], mut f: impl FnMut(T)) {
        if changed.is_empty() {
            return;
        }
        for tier in &self.tiers {
            if tier.live_nodes == 0 {
                continue;
            }
            let shift = tier.shift;
            let mut total_buckets = 0u64;
            for &(s, e) in changed {
                if s < e {
                    let b0 = (s as u64) >> shift;
                    let b1 = ((e - 1) as u64) >> shift;
                    total_buckets = total_buckets.saturating_add(b1 - b0 + 1);
                }
            }
            if total_buckets == 0 {
                continue;
            }
            if total_buckets <= tier.buckets.len() as u64 {
                let mut idx = 0usize;
                while idx < changed.len() {
                    if changed[idx].0 >= changed[idx].1 {
                        idx += 1;
                        continue;
                    }
                    let mut b = (changed[idx].0 as u64) >> shift;
                    loop {
                        let mut end_idx = idx;
                        while end_idx < changed.len()
                            && (changed[end_idx].0 >= changed[end_idx].1
                                || ((changed[end_idx].0 as u64) >> shift) <= b)
                        {
                            end_idx += 1;
                        }
                        if let Some(mut node_idx) = tier.buckets.get(b) {
                            let slice = &changed[idx..end_idx];
                            if slice.len() == 1 {
                                let (cs, ce) = (slice[0].0 as u64, slice[0].1 as u64);
                                while node_idx != NONE_IDX {
                                    // SAFETY: live chain indices stay within `tier.nodes`.
                                    let node = unsafe { tier.nodes.get_unchecked(node_idx as usize) };
                                    if node.start < ce && cs < node.end {
                                        f(node.val);
                                    }
                                    node_idx = node.next;
                                }
                            } else {
                                while node_idx != NONE_IDX {
                                    // SAFETY: live chain indices stay within `tier.nodes`.
                                    let node = unsafe { tier.nodes.get_unchecked(node_idx as usize) };
                                    for &(cs, ce) in slice {
                                        if cs < ce && node.start < ce as u64 && (cs as u64) < node.end {
                                            f(node.val);
                                            break;
                                        }
                                    }
                                    node_idx = node.next;
                                }
                            }
                        }
                        while idx < end_idx
                            && (changed[idx].0 >= changed[idx].1
                                || (((changed[idx].1 - 1) as u64) >> shift) <= b)
                        {
                            idx += 1;
                        }
                        if idx < end_idx {
                            b += 1;
                        } else {
                            break;
                        }
                    }
                }
            } else {
                for &(_, head) in &tier.buckets.slots {
                    let mut node_idx = head;
                    while node_idx != NONE_IDX {
                        // SAFETY: live chain indices stay within `tier.nodes`.
                        let node = unsafe { tier.nodes.get_unchecked(node_idx as usize) };
                        let i = changed.partition_point(|&(_, e)| (e as u64) <= node.start);
                        if changed.get(i).is_some_and(|&(s, e)| s < e && (s as u64) < node.end) {
                            f(node.val);
                        }
                        node_idx = node.next;
                    }
                }
            }
        }
        let mut ov = self.overflow_head;
        while ov != NONE_IDX {
            // SAFETY: live overflow chain indices stay within `self.overflow_nodes`.
            let node = unsafe { self.overflow_nodes.get_unchecked(ov as usize) };
            let i = changed.partition_point(|&(_, e)| (e as u64) <= node.start);
            if changed.get(i).is_some_and(|&(s, e)| s < e && (s as u64) < node.end) {
                f(node.val);
            }
            ov = node.next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn hierarchical_index_matches_linear_across_tiers_straddles_overflow_and_deletes() {
        let mut idx = IntervalIndex::<u32>::new();
        let mut live: Vec<(u64, u64, SpatialHandle)> = Vec::new();
        // Mix of small (<1 MiB), straddling 1 MiB, medium (4 MiB), large (32 MiB), and overflow (>64 MiB).
        let specs: &[(u64, u64)] = &[
            (0x0010_0000, 0x0010_4000),
            (0x001F_F000, 0x0020_3000), // straddles 1 MiB
            (0x0070_0000, 0x00B0_0000), // 4 MiB, straddles 8 MiB
            (0x0300_0000, 0x0500_0000), // 32 MiB, straddles 64 MiB
            (0x1000_0000, 0x1600_0000), // 96 MiB overflow
            (0x2000_0000, 0x2000_0000), // empty (ignored)
        ];
        for (i, &(s, e)) in specs.iter().enumerate() {
            let h = idx.insert(s, e, i as u32);
            live.push((s, e, h));
        }

        let check = |idx: &IntervalIndex, live: &[(u64, u64, SpatialHandle)], changes: &[(usize, usize)]| {
            let mut got = BTreeSet::new();
            idx.for_each_overlapping(changes, |v| {
                got.insert(v);
            });
            let mut want = BTreeSet::new();
            for (i, &(s, e, _)) in live.iter().enumerate() {
                if s < e && changes.iter().any(|&(cs, ce)| cs < ce && s < ce as u64 && (cs as u64) < e) {
                    want.insert(i as u32);
                }
            }
            assert_eq!(got, want, "mismatch for changes={changes:?}");
        };

        check(&idx, &live, &[(0x0010_1000, 0x0010_2000)]);
        check(&idx, &live, &[(0x0020_0000, 0x0020_1000)]);
        check(&idx, &live, &[(0x0080_0000, 0x0081_0000), (0x1200_0000, 0x1200_1000)]);
        // Huge query hitting the fallback branch (`total_buckets > buckets.len()`).
        check(&idx, &live, &[(0x0000_0000, 0x3000_0000)]);

        // Delete straddling and overflow entries, verify Knuth backward-shift keeps remaining queries exact.
        idx.remove(live[1].2);
        live[1] = (0, 0, SpatialHandle::default());
        idx.remove(live[4].2);
        live[4] = (0, 0, SpatialHandle::default());
        check(&idx, &live, &[(0x0000_0000, 0x3000_0000)]);
        check(&idx, &live, &[(0x0010_0000, 0x0021_0000)]);
    }

    #[test]
    fn flat_u64_map_backward_shift_churn_preserves_all_entries() {
        let mut map = FlatU64Map::<u32>::new();
        let mut reference = std::collections::HashMap::<u64, u32>::new();
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        for step in 0..20_000u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let key = match step % 16 {
                0 => 0,
                1 => u64::MAX,
                _ => seed % 512,
            };
            if step % 3 == 0 {
                assert_eq!(map.remove(key), reference.remove(&key));
            } else {
                assert_eq!(map.insert(key, step), reference.insert(key, step));
                if let Some(v) = map.get_mut(key) {
                    *v = step.wrapping_add(1);
                }
                *reference.get_mut(&key).unwrap() = step.wrapping_add(1);
            }
            assert_eq!(map.len(), reference.len());
            assert_eq!(map.get(key), reference.get(&key).copied());
        }
        for (&k, &v) in &reference {
            assert_eq!(map.get(k), Some(v));
        }
    }
}
