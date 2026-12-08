//! Elide a title barrier only when two waves can run together (#681).

use super::SealedHeaps;
use super::compute_barriers::{DependencyMode, dependency_mode, track_compute_hazards};
use crate::backend::{BarrierBefore, ComputeBackend, Dispatch};
use crate::frame_time::{self, Metric};
use crate::metal::Metal;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{LazyLock, RwLock};

/// Shared across the main `Metal` instance and the background encode worker's `Metal::new()`
/// so `BAREMETAL_COMPUTE_DEP_BARRIERS=1` resolves pool ranges when `METAL_ENCODE_WORKER=1`.
static GLOBAL_POOLS: LazyLock<RwLock<BTreeMap<u64, (u64, u64)>>> =
    LazyLock::new(|| RwLock::new(BTreeMap::new()));

#[derive(Default)]
pub(crate) struct PoolRanges;

pub(crate) struct PoolRange {
    gpu: u64,
}

impl Drop for PoolRange {
    fn drop(&mut self) {
        if let Ok(mut pools) = GLOBAL_POOLS.write() {
            pools.remove(&self.gpu);
        }
    }
}

impl PoolRanges {
    // Only original, linear physical-page pool mappings are registered. Stitched and transient
    // aliases can name the same pages at unrelated GPU addresses, so those stay unknown.
    pub(crate) fn track(
        &self,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        base: *const u8,
        len: usize,
    ) -> Option<PoolRange> {
        if dependency_mode() == DependencyMode::Off && !track_compute_hazards() {
            return None;
        }
        let gpu = buffer.gpuAddress();
        if gpu == 0 {
            return None;
        }
        let end = gpu.checked_add(len as u64)?;
        GLOBAL_POOLS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(gpu, (end, base as u64));
        Some(PoolRange { gpu })
    }

    pub(super) fn resolve(&self, gpu: u64, len: u64) -> Option<Range<u64>> {
        if len == 0 {
            return None;
        }
        let pools = GLOBAL_POOLS.read().unwrap_or_else(|e| e.into_inner());
        let (&base, &(end, backing)) = pools.range(..=gpu).next_back()?;
        if gpu.checked_add(len)? > end {
            return None;
        }
        let start = backing.checked_add(gpu - base)?;
        Some(start..start.checked_add(len)?)
    }
}

#[derive(Default)]
struct Wave {
    reads: Vec<Range<u64>>,
    writes: Vec<Range<u64>>,
    unknown: bool,
}

impl Wave {
    fn add_dispatch<const SEALED: bool>(
        &mut self,
        metal: &Metal,
        d: &Dispatch<'_, Metal>,
        dispatches: &[Dispatch<'_, Metal>],
        sealed: &[SealedHeaps],
    ) -> Option<()> {
        let access = d.heap_access;
        // Root buffers carry residency, with no read/write classification or view lengths.
        if access.all_writes
            || access.all_stages != 0
            || !access.ranges_complete
            || !access.buffer_only
            || !d.resources.is_empty()
        {
            return None;
        }
        for range in access.ranges {
            if !d.pipeline.2 || range.start > range.end {
                return None;
            }
            let out = if range.writes {
                &mut self.writes
            } else {
                &mut self.reads
            };
            if SEALED {
                let cmd_idx = dispatches.iter().position(|x| std::ptr::eq(x, d))?;
                let heap = sealed.get(cmd_idx)?.resource()?;
                if heap.guest_active() || range.end > heap.count() {
                    return None;
                }
                for index in range.start..range.end {
                    let [gpu, texture, size] = heap.descriptor_words(index)?;
                    if texture != 0 || size > u64::from(u32::MAX) {
                        return None;
                    }
                    if size != 0 {
                        out.push(metal.compute_pool_ranges.resolve(gpu, size)?);
                    }
                }
            } else {
                let heap = d.heaps.resource?;
                if range.end > heap.count {
                    return None;
                }
                for index in range.start..range.end {
                    let [gpu, texture, size] = heap.effective_argument_words(index)?;
                    if texture != 0 || size > u64::from(u32::MAX) {
                        return None;
                    }
                    if size != 0 {
                        out.push(metal.compute_pool_ranges.resolve(gpu, size)?);
                    }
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
            self.reads
                .push(metal.compute_pool_ranges.resolve(gpu, len)?);
        }
        Some(())
    }

    /// A write can conflict in either direction. Read-only spans can overlap.
    fn join(&mut self, next: &mut Self, before: BarrierBefore) -> bool {
        let overlap = |a: &[Range<u64>], b: &[Range<u64>]| {
            a.iter()
                .any(|x| b.iter().any(|y| x.start < y.end && y.start < x.end))
        };
        if before == BarrierBefore::Title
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

pub(super) fn plan<const SEALED: bool>(
    metal: &Metal,
    active: &mut [(&Dispatch<'_, Metal>, BarrierBefore)],
    dispatches: &[Dispatch<'_, Metal>],
    sealed: &[SealedHeaps],
) {
    let skippable = plan_waves(dependency_mode(), active, |wave, dispatch| {
        wave.add_dispatch::<SEALED>(metal, dispatch, dispatches, sealed).is_some()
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
            .any(|&(_, before)| before == BarrierBefore::Title)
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
        let saved = {
            let mut g = GLOBAL_POOLS.write().unwrap_or_else(|e| e.into_inner());
            let prev = std::mem::take(&mut *g);
            g.insert(100, (200, 1000));
            g.insert(400, (500, 1000));
            prev
        };
        let pools = PoolRanges;
        assert_eq!(pools.resolve(110, 10), Some(1010..1020));
        assert_eq!(pools.resolve(410, 10), Some(1010..1020));
        assert_eq!(pools.resolve(190, 11), None);
        assert_eq!(pools.resolve(210, 10), None);
        assert_eq!(pools.resolve(100, 0), None);
        *GLOBAL_POOLS.write().unwrap_or_else(|e| e.into_inner()) = saved;
    }
}
