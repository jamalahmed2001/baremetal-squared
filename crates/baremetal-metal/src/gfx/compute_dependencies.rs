//! Elide a title barrier only when two waves can run together (#681).

use super::compute_barriers::{DependencyMode, dependency_mode, track_compute_hazards};
use crate::backend::{BarrierBefore, ComputeBackend, Dispatch};
use crate::frame_time::{self, Metric};
use crate::metal::Metal;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;
use std::cell::{OnceCell, RefCell};
use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::{Rc, Weak};

enum TrackedRange {
    Linear {
        end: u64,
        backing: u64,
    },
    /// Sorted non-overlapping `(span_off, piece_len, backing_ptr)` pieces of a `wrap_title_span`
    /// buffer (`backing_ptr` is the exact same canonical physical-page host pointer space as `Linear`).
    Stitched {
        end: u64,
        pieces: Box<[(u64, u64, u64)]>,
    },
}

type Pools = RefCell<BTreeMap<u64, TrackedRange>>;

fn validate_stitched_pieces(
    total_len: u64,
    pieces: &[(usize, *mut u8, usize)],
) -> Option<Box<[(u64, u64, u64)]>> {
    if total_len == 0 || pieces.is_empty() {
        return None;
    }
    let mut sorted = Vec::with_capacity(pieces.len());
    for &(off, ptr, n) in pieces {
        if n == 0 || ptr.is_null() {
            return None;
        }
        let off_u64 = off as u64;
        let n_u64 = n as u64;
        let backing = ptr as u64;
        if off_u64.checked_add(n_u64)? > total_len {
            return None;
        }
        backing.checked_add(n_u64)?;
        sorted.push((off_u64, n_u64, backing));
    }
    sorted.sort_unstable_by_key(|&(off, _, _)| off);
    let mut prev_end = 0u64;
    for &(off, n, _) in &sorted {
        if off < prev_end {
            return None;
        }
        prev_end = off + n;
    }
    Some(sorted.into_boxed_slice())
}

fn resolve_single_stitched_piece(
    pieces: &[(u64, u64, u64)],
    req_lo: u64,
    req_hi: u64,
) -> Option<Range<u64>> {
    if req_lo >= req_hi {
        return None;
    }
    let idx = pieces.partition_point(|&(p_off, p_len, _)| p_off.saturating_add(p_len) <= req_lo);
    let &(p_off, p_len, p_backing) = pieces.get(idx)?;
    let p_end = p_off.checked_add(p_len)?;
    if req_lo < p_off || req_hi > p_end {
        return None;
    }
    let start = p_backing.checked_add(req_lo - p_off)?;
    let end = start.checked_add(req_hi - req_lo)?;
    Some(start..end)
}

/// Emits every piece overlapping `[req_lo, req_hi)` only when 100% of `[req_lo, req_hi)` is
/// covered by mapped pieces. Fails closed (`false`, zero emissions) on any unmapped hole or overflow.
fn emit_stitched_pieces(
    pieces: &[(u64, u64, u64)],
    req_lo: u64,
    req_hi: u64,
    mut f: impl FnMut(Range<u64>),
) -> bool {
    if req_lo >= req_hi {
        return false;
    }
    let first = pieces.partition_point(|&(p_off, p_len, _)| p_off.saturating_add(p_len) <= req_lo);
    let mut cursor = req_lo;
    let mut last = first;
    while cursor < req_hi {
        let Some(&(p_off, p_len, p_backing)) = pieces.get(last) else {
            return false;
        };
        let Some(p_end) = p_off.checked_add(p_len) else {
            return false;
        };
        if p_len == 0 || p_off > cursor || p_end <= cursor || p_backing.checked_add(p_len).is_none() {
            return false;
        }
        cursor = p_end.min(req_hi);
        last += 1;
    }
    for &(p_off, p_len, p_backing) in &pieces[first..last] {
        let ov_lo = req_lo.max(p_off);
        let ov_hi = req_hi.min(p_off + p_len);
        let start = p_backing + (ov_lo - p_off);
        let end = p_backing + (ov_hi - p_off);
        f(start..end);
    }
    true
}

#[derive(Default)]
pub(crate) struct PoolRanges(OnceCell<Rc<Pools>>);

pub(crate) struct PoolRange {
    pools: Weak<Pools>,
    gpu: u64,
}

impl Drop for PoolRange {
    fn drop(&mut self) {
        if let Some(pools) = self.pools.upgrade() {
            pools.borrow_mut().remove(&self.gpu);
        }
    }
}

impl PoolRanges {
    fn tracking_enabled() -> bool {
        dependency_mode() != DependencyMode::Off
            || track_compute_hazards()
            || super::compute_hazards::compute_wave_dag_enabled()
    }

    // Registers linear physical-page pool mappings into canonical host backing-pointer space.
    // Un-decomposed title VA aliases (`wrap_title_alias`) and host scratch buffers stay unknown.
    pub(crate) fn track(
        &self,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        base: *const u8,
        len: usize,
    ) -> Option<PoolRange> {
        if !Self::tracking_enabled() {
            return None;
        }
        let gpu = buffer.gpuAddress();
        if gpu == 0 {
            return None;
        }
        let end = gpu.checked_add(len as u64)?;
        let pools = self.0.get_or_init(Rc::default);
        pools.borrow_mut().insert(
            gpu,
            TrackedRange::Linear {
                end,
                backing: base as u64,
            },
        );
        Some(PoolRange {
            pools: Rc::downgrade(pools),
            gpu,
        })
    }

    /// Registers a stitched `wrap_title_span` buffer by its canonical `(span_off, backing_ptr, len)`
    /// physical-page pieces. Fails closed (`None`) if any piece is empty, null, out of bounds, or overlapping.
    pub(crate) fn track_stitched(
        &self,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        len: usize,
        pieces: &[(usize, *mut u8, usize)],
    ) -> Option<PoolRange> {
        if !Self::tracking_enabled() {
            return None;
        }
        let gpu = buffer.gpuAddress();
        let total_len = len as u64;
        if gpu == 0 {
            return None;
        }
        let end = gpu.checked_add(total_len)?;
        let pieces = validate_stitched_pieces(total_len, pieces)?;
        let pools = self.0.get_or_init(Rc::default);
        pools
            .borrow_mut()
            .insert(gpu, TrackedRange::Stitched { end, pieces });
        Some(PoolRange {
            pools: Rc::downgrade(pools),
            gpu,
        })
    }

    pub(super) fn resolve(&self, gpu: u64, len: u64) -> Option<Range<u64>> {
        if len == 0 {
            return None;
        }
        let pools = self.0.get()?.borrow();
        let (&base, tracked) = pools.range(..=gpu).next_back()?;
        let req_end = gpu.checked_add(len)?;
        match tracked {
            TrackedRange::Linear { end, backing } => {
                if req_end > *end {
                    return None;
                }
                let start = backing.checked_add(gpu - base)?;
                Some(start..start.checked_add(len)?)
            }
            TrackedRange::Stitched { end, pieces } => {
                if req_end > *end {
                    return None;
                }
                let req_lo = gpu - base;
                resolve_single_stitched_piece(pieces, req_lo, req_lo + len)
            }
        }
    }

    #[cfg(test)]
    pub(super) fn resolve_clamped(&self, gpu: u64, max_len: u64) -> Option<Range<u64>> {
        if max_len == 0 {
            return None;
        }
        let pools = self.0.get()?.borrow();
        let (&base, tracked) = pools.range(..=gpu).next_back()?;
        match tracked {
            TrackedRange::Linear { end, backing } => {
                if gpu >= *end {
                    return None;
                }
                let len = max_len.min(*end - gpu);
                let start = backing.checked_add(gpu - base)?;
                Some(start..start.checked_add(len)?)
            }
            TrackedRange::Stitched { end, pieces } => {
                if gpu >= *end {
                    return None;
                }
                let req_lo = gpu - base;
                let req_hi = req_lo.saturating_add(max_len).min(*end - base);
                resolve_single_stitched_piece(pieces, req_lo, req_hi)
            }
        }
    }

    /// Resolves exact `[gpu, gpu + len)` without clamping into canonical backing spans.
    pub(super) fn for_each_resolved(
        &self,
        gpu: u64,
        len: u64,
        mut f: impl FnMut(Range<u64>),
    ) -> bool {
        if len == 0 {
            return false;
        }
        let Some(pools) = self.0.get() else {
            return false;
        };
        let pools = pools.borrow();
        let Some((&base, tracked)) = pools.range(..=gpu).next_back() else {
            return false;
        };
        let Some(req_end) = gpu.checked_add(len) else {
            return false;
        };
        match tracked {
            TrackedRange::Linear { end, backing } => {
                if req_end > *end {
                    return false;
                }
                let Some(start) = backing.checked_add(gpu - base) else {
                    return false;
                };
                let Some(span_end) = start.checked_add(len) else {
                    return false;
                };
                f(start..span_end);
                true
            }
            TrackedRange::Stitched { end, pieces } => {
                if req_end > *end {
                    return false;
                }
                let req_lo = gpu - base;
                emit_stitched_pieces(pieces, req_lo, req_lo + len, f)
            }
        }
    }

    /// Resolves `[gpu, (gpu + len).min(end))` into canonical backing spans.
    /// Returns `None` on untracked buffers or unmapped stitched holes, `Some(false)` when exact
    /// (`gpu + len <= end`), and `Some(true)` when clamped to `end`.
    pub(super) fn for_each_resolved_with_clamp(
        &self,
        gpu: u64,
        len: u64,
        mut f: impl FnMut(Range<u64>),
    ) -> Option<bool> {
        if len == 0 {
            return None;
        }
        let pools = self.0.get()?.borrow();
        let (&base, tracked) = pools.range(..=gpu).next_back()?;
        match tracked {
            TrackedRange::Linear { end, backing } => {
                if gpu >= *end {
                    return None;
                }
                let clamped = gpu.checked_add(len).is_none_or(|req_end| req_end > *end);
                let eff_len = len.min(*end - gpu);
                let start = backing.checked_add(gpu - base)?;
                let span_end = start.checked_add(eff_len)?;
                f(start..span_end);
                Some(clamped)
            }
            TrackedRange::Stitched { end, pieces } => {
                if gpu >= *end {
                    return None;
                }
                let clamped = gpu.checked_add(len).is_none_or(|req_end| req_end > *end);
                let req_lo = gpu - base;
                let req_hi = req_lo.saturating_add(len).min(*end - base);
                emit_stitched_pieces(pieces, req_lo, req_hi, f).then_some(clamped)
            }
        }
    }

    pub(super) fn for_each_resolved_clamped(
        &self,
        gpu: u64,
        len: u64,
        f: impl FnMut(Range<u64>),
    ) -> bool {
        self.for_each_resolved_with_clamp(gpu, len, f).is_some()
    }
}

#[derive(Default)]
struct Wave {
    reads: Vec<Range<u64>>,
    writes: Vec<Range<u64>>,
    unknown: bool,
}

impl Wave {
    fn add_dispatch(&mut self, metal: &Metal, d: &Dispatch<'_, Metal>) -> Option<()> {
        let access = d.heap_access;
        if access.all_writes
            || access.all_stages != 0
            || !access.ranges_complete
            || !access.buffer_only
            || access.untracked_resources
        {
            return None;
        }
        for &(gpu, max_len) in access.root_cbv_reads {
            if !metal
                .compute_pool_ranges
                .for_each_resolved_clamped(gpu, max_len, |span| self.reads.push(span))
            {
                return None;
            }
        }
        for range in access.ranges {
            let heap = d.heaps.resource?;
            if range.start > range.end || range.end > heap.count || !d.pipeline.2 {
                return None;
            }
            let out = if range.writes {
                &mut self.writes
            } else {
                &mut self.reads
            };
            for index in range.start..range.end {
                let [gpu, texture, size] = heap.effective_argument_words(index)?;
                if texture != 0 || size > u64::from(u32::MAX) {
                    return None;
                }
                if size != 0
                    && !metal
                        .compute_pool_ranges
                        .for_each_resolved(gpu, size, |span| out.push(span))
                {
                    return None;
                }
            }
        }
        // Batched gates read the full wave's records and count words at its start.
        for (buffer, at, len) in d
            .indirect
            .map(|(b, at)| (b, at, 12))
            .into_iter()
            .chain(d.count.map(|(b, at, _)| (b, at, 4)))
        {
            let gpu = metal.gpu_address(buffer, at);
            if !metal
                .compute_pool_ranges
                .for_each_resolved(gpu, len, |span| self.reads.push(span))
            {
                return None;
            }
        }
        Some(())
    }

    /// A write can conflict in either direction. Read-only spans can overlap.
    fn join(&mut self, next: &mut Self, before: BarrierBefore) -> bool {
        let overlap = |a: &[Range<u64>], b: &[Range<u64>]| {
            a.iter()
                .any(|x| b.iter().any(|y| x.start < y.end && y.start < x.end))
        };
        if before.is_title()
            && !self.unknown
            && !next.unknown
            && !overlap(&self.writes, &next.reads)
            && !overlap(&self.writes, &next.writes)
            && !overlap(&next.writes, &self.reads)
        {
            self.reads.append(&mut next.reads);
            self.writes.append(&mut next.writes);
            true
        } else {
            std::mem::swap(self, next);
            next.reads.clear();
            next.writes.clear();
            next.unknown = false;
            false
        }
    }
}

pub(super) fn plan(metal: &Metal, active: &mut [(&Dispatch<'_, Metal>, BarrierBefore)]) {
    let skippable = plan_waves(dependency_mode(), active, |wave, dispatch| {
        wave.add_dispatch(metal, dispatch).is_some()
    });
    if skippable != 0 {
        frame_time::count(Metric::ComputeBarriersSkippable, skippable);
    }
}

fn plan_waves<T: Copy>(
    mode: DependencyMode,
    active: &mut [(T, BarrierBefore)],
    mut add_dispatch: impl FnMut(&mut Wave, T) -> bool,
) -> u64 {
    if mode == DependencyMode::Off
        || !active
            .iter()
            .any(|&(_, before)| before.is_title())
    {
        return 0;
    }
    let mut prior = Wave::default();
    let mut next = Wave::default();
    let mut start = 0;
    let mut skippable = 0;
    while start < active.len() {
        let mut end = start + 1;
        while end < active.len() && !active[end].1.is_set() {
            end += 1;
        }
        // A later dispatch with no barrier of its own still relies on this boundary.
        for &(dispatch, _) in &active[start..end] {
            if !add_dispatch(&mut next, dispatch) {
                next.unknown = true;
                break;
            }
        }
        if prior.join(&mut next, active[start].1) {
            skippable += 1;
            if mode == DependencyMode::Elide {
                active[start].1 = BarrierBefore::None;
            }
        }
        start = end;
    }
    skippable
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)] // one-range read and write sets read clearest as literals
mod tests {
    use super::*;

    fn wave(reads: &[Range<u64>], writes: &[Range<u64>]) -> Wave {
        Wave {
            reads: reads.to_vec(),
            writes: writes.to_vec(),
            unknown: false,
        }
    }

    #[test]
    fn compute_dependencies_require_disjoint_reads_and_writes_across_the_boundary() {
        let mut prior = wave(&[10..20], &[]);
        assert!(prior.join(&mut wave(&[10..20], &[]), BarrierBefore::Title));
        assert!(prior.join(&mut wave(&[], &[20..30]), BarrierBefore::Title));
        assert!(!prior.join(&mut wave(&[], &[15..21]), BarrierBefore::Title));
        assert!(!prior.join(&mut wave(&[18..19], &[]), BarrierBefore::Title));
        assert!(!prior.join(&mut wave(&[], &[18..19]), BarrierBefore::Title));
    }

    #[test]
    fn compute_dependencies_keep_unknown_and_required_boundaries() {
        let unknown = || Wave {
            unknown: true,
            ..Default::default()
        };
        let mut prior = wave(&[10..20], &[]);
        assert!(!prior.join(&mut unknown(), BarrierBefore::Title));
        assert!(!prior.join(&mut wave(&[], &[10..20]), BarrierBefore::Title));
        assert!(!prior.join(&mut wave(&[], &[]), BarrierBefore::Required));
        assert!(prior.join(&mut wave(&[], &[10..20]), BarrierBefore::Title));
    }

    #[test]
    fn compute_dependencies_check_the_entire_next_wave_and_accumulate_skipped_waves() {
        use BarrierBefore::{None, Title};
        let baseline = [(0, None), (1, Title), (2, Title), (3, None), (4, Title)];
        let accesses = [
            (10, 20, true),
            (20, 30, false),
            (30, 40, false),
            (15, 16, false),
            (16, 20, true),
        ];
        let mut active = baseline;
        let add = |wave: &mut Wave, dispatch: usize| {
            let (start, end, writes) = accesses[dispatch];
            if writes {
                wave.writes.push(start..end);
            } else {
                wave.reads.push(start..end);
            }
            true
        };
        assert_eq!(
            plan_waves(DependencyMode::Off, &mut active, |_, _| panic!()),
            0
        );
        assert_eq!(plan_waves(DependencyMode::Verify, &mut active, add), 2);
        assert_eq!(active, baseline);
        assert_eq!(plan_waves(DependencyMode::Elide, &mut active, add), 2);
        assert_eq!(
            active.map(|(_, before)| before),
            [None, None, Title, None, None]
        );
    }

    #[test]
    fn compute_dependencies_resolve_only_complete_canonical_pool_ranges() {
        let pools = PoolRanges(OnceCell::from(Rc::new(RefCell::new(BTreeMap::from([
            (100, TrackedRange::Linear { end: 200, backing: 1000 }),
            (400, TrackedRange::Linear { end: 500, backing: 1000 }),
        ])))));
        assert_eq!(pools.resolve(110, 10), Some(1010..1020));
        assert_eq!(pools.resolve(410, 10), Some(1010..1020));
        assert_eq!(pools.resolve(190, 11), None);
        assert_eq!(pools.resolve(210, 10), None);
        assert_eq!(pools.resolve(100, 0), None);
    }

    #[test]
    fn compute_dependencies_resolve_clamped_bounds_linear_pool_and_rejects_untracked() {
        let pools = PoolRanges(OnceCell::from(Rc::new(RefCell::new(BTreeMap::from([
            (100, TrackedRange::Linear { end: 200, backing: 1000 }),
            (400, TrackedRange::Linear { end: 500, backing: 2000 }),
        ])))));
        assert_eq!(pools.resolve_clamped(110, 10), Some(1010..1020));
        assert_eq!(pools.resolve_clamped(190, 11), Some(1090..1100));
        assert_eq!(pools.resolve_clamped(190, u64::from(u32::MAX)), Some(1090..1100));
        assert_eq!(pools.resolve_clamped(190, u64::MAX), Some(1090..1100));
        assert_eq!(pools.resolve_clamped(450, 200), Some(2050..2100));
        // Untracked / outside tracked pools stays fail-closed (`None`).
        assert_eq!(pools.resolve_clamped(50, 10), None);
        assert_eq!(pools.resolve_clamped(200, 10), None);
        assert_eq!(pools.resolve_clamped(210, 10), None);
        assert_eq!(pools.resolve_clamped(500, 10), None);
        assert_eq!(pools.resolve_clamped(100, 0), None);
    }

    #[test]
    fn compute_dependencies_resolve_stitched_multi_piece_and_fail_closed_on_holes() {
        // Stitched span 1000..1192: piece 0 covers [0..64) -> 0xA000.., piece 1 covers [64..128) -> 0xB000..,
        // piece 2 covers [128..192) -> 0xC000.. (fully covered).
        // Stitched span 2000..2192: piece 0 covers [0..64) -> 0xD000.., hole at [64..128), piece 1 covers [128..192) -> 0xE000..
        let pools = PoolRanges(OnceCell::from(Rc::new(RefCell::new(BTreeMap::from([
            (
                1000,
                TrackedRange::Stitched {
                    end: 1192,
                    pieces: Box::from([
                        (0, 64, 0xA000),
                        (64, 64, 0xB000),
                        (128, 64, 0xC000),
                    ]),
                },
            ),
            (
                2000,
                TrackedRange::Stitched {
                    end: 2192,
                    pieces: Box::from([(0, 64, 0xD000), (128, 64, 0xE000)]),
                },
            ),
        ])))));

        // Single-piece access resolves directly via `resolve`.
        assert_eq!(pools.resolve(1016, 32), Some(0xA010..0xA030));
        assert_eq!(pools.resolve(1064, 64), Some(0xB000..0xB040));
        // Multi-piece access returns `None` from `resolve`, but emits every overlapping piece via `for_each_resolved*`.
        assert_eq!(pools.resolve(1032, 128), None);
        let mut spans = Vec::new();
        assert!(pools.for_each_resolved(1032, 128, |r| spans.push(r)));
        assert_eq!(spans, vec![0xA020..0xA040, 0xB000..0xB040, 0xC000..0xC020]);

        // Clamped oversized access reports `Some(true)` and emits all remaining covered pieces.
        spans.clear();
        assert_eq!(
            pools.for_each_resolved_with_clamp(1032, u64::from(u32::MAX), |r| spans.push(r)),
            Some(true)
        );
        assert_eq!(spans, vec![0xA020..0xA040, 0xB000..0xB040, 0xC000..0xC040]);

        // Exact multi-piece access reports `Some(false)` (not clamped).
        spans.clear();
        assert_eq!(
            pools.for_each_resolved_with_clamp(1000, 192, |r| spans.push(r)),
            Some(false)
        );
        assert_eq!(spans, vec![0xA000..0xA040, 0xB000..0xB040, 0xC000..0xC040]);

        // Strict `for_each_resolved` rejects past-end without emitting.
        spans.clear();
        assert!(!pools.for_each_resolved(1160, 64, |r| spans.push(r)));
        assert!(spans.is_empty());

        // Stitched span with an unmapped hole: access strictly inside a mapped piece succeeds...
        assert_eq!(pools.resolve(2000, 64), Some(0xD000..0xD040));
        assert_eq!(pools.resolve(2128, 64), Some(0xE000..0xE040));
        // ...while any access touching the hole fails closed with zero emissions!
        spans.clear();
        assert!(!pools.for_each_resolved_clamped(2000, 192, |r| spans.push(r)));
        assert!(spans.is_empty());
        assert!(!pools.for_each_resolved_clamped(2032, 64, |r| spans.push(r)));
        assert!(spans.is_empty());
        assert!(!pools.for_each_resolved_clamped(2064, 32, |r| spans.push(r)));
        assert!(spans.is_empty());
        assert!(!pools.for_each_resolved_clamped(2000, u64::from(u32::MAX), |r| spans.push(r)));
        assert!(spans.is_empty());
    }

    #[test]
    fn compute_dependencies_validate_stitched_pieces_sorts_and_rejects_invalid() {
        let p_a = 0x1_0000usize as *mut u8;
        let p_b = 0x2_0000usize as *mut u8;
        // Unsorted valid pieces are sorted by span offset.
        let sorted = validate_stitched_pieces(128, &[(64, p_b, 64), (0, p_a, 64)]).unwrap();
        assert_eq!(&*sorted, &[(0, 64, 0x1_0000), (64, 64, 0x2_0000)]);
        // Empty pieces, zero total_len, zero piece len, null ptr, past-end, overlapping all fail closed.
        assert!(validate_stitched_pieces(128, &[]).is_none());
        assert!(validate_stitched_pieces(0, &[(0, p_a, 64)]).is_none());
        assert!(validate_stitched_pieces(128, &[(0, p_a, 0)]).is_none());
        assert!(validate_stitched_pieces(128, &[(0, std::ptr::null_mut(), 64)]).is_none());
        assert!(validate_stitched_pieces(128, &[(96, p_a, 64)]).is_none());
        assert!(validate_stitched_pieces(128, &[(0, p_a, 64), (32, p_b, 64)]).is_none());
    }
}
