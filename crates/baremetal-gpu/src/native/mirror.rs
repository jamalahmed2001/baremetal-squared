//! Remirror hot-path helpers for foreign / empty descriptor slots.

use super::super::entries::Entries;
use super::{record_tag, same_record};

#[inline]
fn is_direct_guest(record: &[u8; 12]) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::descriptor::is_direct_guest_record(record)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = record;
        false
    }
}

/// Skip remirror when pending already holds a non-view for this slot (no stamp / aux / direct guest).
#[inline]
pub(super) fn skip_pending_non_view(
    record: &[u8; 12],
    has_stamp: bool,
    pending: &Entries<([u8; 12], u64, u64)>,
    index: usize,
    slot_has_views: bool,
) -> bool {
    if has_stamp || slot_has_views || is_direct_guest(record) {
        return false;
    }
    if record_tag(record) == baremetal_backend::guest_descriptor::VIEW_TAG {
        return false;
    }
    pending.get(&index).is_some_and(|(prev, _, _)| {
        same_record(prev, record)
            || record_tag(prev) != baremetal_backend::guest_descriptor::VIEW_TAG
    })
}

/// Cleared-zero fast-path for non-view foreign/empty (no stamp, no aux, not direct guest).
#[inline]
pub(super) fn cleared_zero_non_view_skip(
    record: &[u8; 12],
    has_stamp: bool,
    direct_guest: bool,
    cleared_guest: bool,
    is_cleared_zero: bool,
    slot_has_views: bool,
) -> bool {
    if has_stamp || direct_guest || cleared_guest || slot_has_views || !is_cleared_zero {
        return false;
    }
    record_tag(record) != baremetal_backend::guest_descriptor::VIEW_TAG
}

/// Open-addressed negative cache of foreign/empty 12-byte keys (no HashMap; VIEW_TAG never stored).
#[derive(Clone, Debug)]
pub(super) struct ForeignMissCache {
    freed_views: u64,
    slots: Box<[(u64, u32)]>,
}

const FOREIGN_MISS_SLOTS: usize = 2048;
const FOREIGN_MISS_EMPTY: u32 = u32::MAX;

impl Default for ForeignMissCache {
    fn default() -> Self {
        Self {
            freed_views: 0,
            slots: vec![(0, FOREIGN_MISS_EMPTY); FOREIGN_MISS_SLOTS].into_boxed_slice(),
        }
    }
}

impl ForeignMissCache {
    #[inline]
    fn pack(record: &[u8; 12]) -> (u64, u32) {
        let lo = u64::from_ne_bytes([
            record[0], record[1], record[2], record[3], record[4], record[5], record[6], record[7],
        ]);
        let hi = u32::from_ne_bytes([record[8], record[9], record[10], record[11]]);
        (lo, hi)
    }

    #[inline]
    fn slot_index(lo: u64, hi: u32) -> usize {
        let mut h = lo.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (hi as u64).wrapping_mul(0xc2b2_ae3d);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        (h as usize) & (FOREIGN_MISS_SLOTS - 1)
    }

    #[inline]
    pub(super) fn sync_freed_views(&mut self, freed_views: u64) {
        if self.freed_views != freed_views {
            for s in self.slots.iter_mut() {
                *s = (0, FOREIGN_MISS_EMPTY);
            }
            self.freed_views = freed_views;
        }
    }

    #[inline]
    pub(super) fn contains(&self, record: &[u8; 12]) -> bool {
        if record_tag(record) == baremetal_backend::guest_descriptor::VIEW_TAG {
            return false;
        }
        let (lo, hi) = Self::pack(record);
        let mut i = Self::slot_index(lo, hi);
        for _ in 0..8 {
            let (slo, shi) = self.slots[i];
            if shi == FOREIGN_MISS_EMPTY {
                return false;
            }
            if slo == lo && shi == hi {
                return true;
            }
            i = (i + 1) & (FOREIGN_MISS_SLOTS - 1);
        }
        false
    }

    #[inline]
    pub(super) fn insert(&mut self, record: &[u8; 12]) {
        if record_tag(record) == baremetal_backend::guest_descriptor::VIEW_TAG {
            return;
        }
        let (lo, hi) = Self::pack(record);
        let mut i = Self::slot_index(lo, hi);
        for _ in 0..8 {
            let (slo, shi) = self.slots[i];
            if shi == FOREIGN_MISS_EMPTY || (slo == lo && shi == hi) {
                self.slots[i] = (lo, hi);
                return;
            }
            i = (i + 1) & (FOREIGN_MISS_SLOTS - 1);
        }
        self.slots[Self::slot_index(lo, hi)] = (lo, hi);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_miss_cache_roundtrip_and_view_tag_ignored() {
        let mut c = ForeignMissCache::default();
        let foreign = [0xAAu8; 12];
        let empty = [0u8; 12];
        let mut view = [0u8; 12];
        view[..4].copy_from_slice(&baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes());
        assert!(!c.contains(&foreign));
        c.insert(&foreign);
        c.insert(&empty);
        c.insert(&view);
        assert!(c.contains(&foreign));
        assert!(c.contains(&empty));
        assert!(!c.contains(&view), "VIEW_TAG must never stick as a negative miss");
        c.sync_freed_views(1);
        assert!(!c.contains(&foreign), "freed_views bump must clear");
    }

    #[test]
    fn skip_pending_reuses_any_prior_non_view_when_no_aux() {
        let mut pending = Entries::new(4, true);
        let foreign_a = {
            let mut r = [0u8; 12];
            r[..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            r
        };
        let foreign_b = {
            let mut r = [0u8; 12];
            r[..4].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
            r
        };
        pending.insert(1, (foreign_a, 1, 1));
        assert!(skip_pending_non_view(&foreign_a, false, &pending, 1, false));
        assert!(
            skip_pending_non_view(&foreign_b, false, &pending, 1, false),
            "different foreign bytes must still skip when prior pending was non-view"
        );
        assert!(
            !skip_pending_non_view(&foreign_b, false, &pending, 1, true),
            "aux views must force a remirror"
        );
        assert!(!skip_pending_non_view(&foreign_b, true, &pending, 1, false));
    }

    #[test]
    fn cleared_zero_non_view_skip_gates() {
        let foreign = {
            let mut r = [0u8; 12];
            r[0] = 0xFF;
            r
        };
        assert!(cleared_zero_non_view_skip(&foreign, false, false, false, true, false));
        assert!(!cleared_zero_non_view_skip(&foreign, true, false, false, true, false));
        assert!(!cleared_zero_non_view_skip(&foreign, false, false, false, false, false));
        assert!(!cleared_zero_non_view_skip(&foreign, false, false, false, true, true));
        let mut view = [0u8; 12];
        view[..4].copy_from_slice(&baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes());
        assert!(!cleared_zero_non_view_skip(&view, false, false, false, true, false));
    }
}
