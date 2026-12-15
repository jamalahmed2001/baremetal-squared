//! The kernel's acceptance rule, applied by the host before a slot is staged (#46).
//!
//! The translation kernel writes an empty entry for a V# it refuses, and the draws of that
//! submission run with a null buffer; the CPU repair comes one execute later and never lands for
//! a slot the title rewrites every frame. So a slot goes to the GPU only when this check, the
//! kernel's own rule ([`check_vsharp`]) over the same table and pair entries, accepts it.

use baremetal_backend::guest_descriptor::{GuestReject, check_vsharp, table_page};
use std::collections::HashMap;

/// Pages known to share one table entry: `lo..=hi` map to `entry`.
#[derive(Clone, Copy)]
struct Run {
    lo: u64,
    hi: u64,
    entry: (u32, u32),
}

/// One submission's check: the table words it stages with, and the pair entries as written.
pub(super) struct GuestCheck<'a> {
    table: &'a [u32],
    first_pair: u32,
    pair_end: u32,
    run: Option<Run>,
    bases: HashMap<u32, (u64, u64)>,
    /// Table lookups made (ring views in one run cost one per new page, not one per view).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) lookups: usize,
}

impl<'a> GuestCheck<'a> {
    pub(super) fn new(table: &'a [u32], first_pair: u32, pair_end: u32) -> Self {
        Self {
            table,
            first_pair,
            pair_end,
            run: None,
            bases: HashMap::new(),
            lookups: 0,
        }
    }

    /// The kernel's verdict on `v`. `base(pair)` reads a pair's heap entry (GPU address, size).
    pub(super) fn check(
        &mut self,
        v: [u32; 4],
        mut base: impl FnMut(u32) -> (u64, u64),
    ) -> Result<(u64, u64), GuestReject> {
        let Self {
            table,
            first_pair,
            pair_end,
            run,
            bases,
            lookups,
        } = self;
        let page = |addr: u64| {
            let p = addr >> 16;
            if let Some(r) = run.as_mut().filter(|r| (r.lo..=r.hi).contains(&p)) {
                return r.entry;
            }
            *lookups += 1;
            let entry = table_page(table, *first_pair, addr);
            match run {
                Some(r) if r.entry == entry && p == r.hi + 1 => r.hi = p,
                Some(r) if r.entry == entry && p + 1 == r.lo => r.lo = p,
                _ => *run = Some(Run { lo: p, hi: p, entry }),
            }
            entry
        };
        check_vsharp(v, *first_pair, *pair_end, page, |pair| {
            *bases.entry(pair).or_insert_with(|| base(pair))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::guest_descriptor::{buffer_dword3, buffer_words};

    const FIRST: u32 = 64;

    /// Pages 0-15 show pair FIRST + 2 (1 MiB less a 4 KiB page), page 16 pair FIRST + 4 (null).
    fn table() -> Vec<u32> {
        let mut words = vec![0u32; 4096 + 8192];
        for entry in words[4096..].chunks_exact_mut(2) {
            entry[0] = FIRST;
        }
        for page in 0..16 {
            words[4096 + 2 * page] = FIRST + 2;
        }
        words[4096 + 32] = FIRST + 4;
        words[4096 + 33] = 16 << 16;
        words
    }

    fn base(pair: u32) -> (u64, u64) {
        if pair == FIRST + 2 { (0x1000_0000, (1 << 20) - 4096) } else { (0, 0) }
    }

    #[test]
    fn neighbouring_ring_views_cost_one_lookup_per_page() {
        let words = table();
        let mut check = GuestCheck::new(&words, FIRST, FIRST + 512);
        for i in 0..1000u64 {
            let v = buffer_words(1024 + i * 1024, 0, 1024, buffer_dword3(true));
            assert_eq!(check.check(v, base), Ok((0x1000_0000 + 1024 + i * 1024, 1024)));
        }
        assert_eq!(check.lookups, 16);
    }

    #[test]
    fn the_check_names_the_kernel_reasons() {
        let words = table();
        let mut check = GuestCheck::new(&words, FIRST, FIRST + 512);
        let raw = |addr: u64, size: u32| buffer_words(addr, 0, size, buffer_dword3(true));
        assert_eq!(check.check(raw(0, 4), base), Err(GuestReject::Range));
        assert_eq!(check.check(raw(17 << 16, 4), base), Err(GuestReject::NoPair));
        assert_eq!(check.check(raw((16 << 16) - 4, 8), base), Err(GuestReject::Mixed));
        assert_eq!(check.check(raw(16 << 16, 8), base), Err(GuestReject::NullPair));
        assert_eq!(check.check(raw(0xf_f000, 0x1000), base), Err(GuestReject::PastEnd));
    }
}
