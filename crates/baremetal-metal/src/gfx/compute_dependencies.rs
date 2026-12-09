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

/// Raw `[gpu,0,size]`, typed `[gpu,tex,len|(skip<<32)]`, or pure texture `[0,tex,_]`.
fn push_descriptor_range(
    out: &mut Vec<Range<u64>>,
    resolve: impl Fn(u64, u64) -> Option<Range<u64>>,
    gpu: u64,
    texture: u64,
    size: u64,
    writes: bool,
) -> Option<()> {
    if texture == 0 && size > u64::from(u32::MAX) {
        return None;
    }
    let byte_len = size & 0xffff_ffff;
    if gpu == 0 {
        return if texture != 0 && writes { None } else { Some(()) };
    }
    if byte_len != 0 {
        out.push(resolve(gpu, byte_len)?);
    }
    Some(())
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
        // Title root / lock / flat-memory buffers are not ranged; texture UAV waves stay unknown.
        if access.all_writes
            || access.all_stages != 0
            || !access.ranges_complete
            || access.has_root_buffers
            || access.writes_textures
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
                    push_descriptor_range(
                        out,
                        |g, len| metal.compute_pool_ranges.resolve(g, len),
                        gpu,
                        texture,
                        size,
                        range.writes,
                    )?;
                }
            } else {
                let heap = d.heaps.resource?;
                if range.end > heap.count {
                    return None;
                }
                for index in range.start..range.end {
                    let [gpu, texture, size] = heap.effective_argument_words(index)?;
                    push_descriptor_range(
                        out,
                        |g, len| metal.compute_pool_ranges.resolve(g, len),
                        gpu,
                        texture,
                        size,
                        range.writes,
                    )?;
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

    #[test]
    fn push_descriptor_range_skips_readonly_textures_and_resolves_typed_buffers() {
        let saved = {
            let mut g = GLOBAL_POOLS.write().unwrap_or_else(|e| e.into_inner());
            let prev = std::mem::take(&mut *g);
            g.insert(0x1000, (0x2000, 0x10_000));
            prev
        };
        let resolve = |gpu, len| PoolRanges.resolve(gpu, len);
        let mut out = Vec::new();
        assert!(push_descriptor_range(&mut out, resolve, 0, 0xabc, 0, false).is_some());
        assert!(out.is_empty());
        assert!(push_descriptor_range(&mut out, resolve, 0, 0xabc, 0, true).is_none());
        assert!(push_descriptor_range(&mut out, resolve, 0x1100, 0, 64, true).is_some());
        assert_eq!(out, vec![0x10_100..0x10_140]);
        out.clear();
        let meta = 64u64 | (3u64 << 32);
        assert!(push_descriptor_range(&mut out, resolve, 0x1100, 0xdead, meta, false).is_some());
        assert_eq!(out, vec![0x10_100..0x10_140]);
        out.clear();
        assert!(push_descriptor_range(&mut out, resolve, 0x1100, 0xdead, meta, true).is_some());
        assert_eq!(out, vec![0x10_100..0x10_140]);
        *GLOBAL_POOLS.write().unwrap_or_else(|e| e.into_inner()) = saved;
    }

    #[test]
    fn texture_reading_disjoint_buffer_waves_elide_title_barrier() {
        use BarrierBefore::{None, Title};
        // Both waves write disjoint buffers and also "read textures" (buffer_only=false path):
        // represented here as known pool ranges with writes_textures=false.
        let mut active = [(0, None), (1, Title)];
        let ranges = [(100u64, 164u64, true), (200u64, 264u64, true)];
        let add = |wave: &mut Wave, dispatch: usize| {
            let (start, end, writes) = ranges[dispatch];
            if writes {
                wave.writes.push(start..end);
            } else {
                wave.reads.push(start..end);
            }
            true // add_dispatch succeeded despite !buffer_only
        };
        assert_eq!(plan_waves(DependencyMode::Elide, &mut active, add), 1);
        assert_eq!(active.map(|(_, b)| b), [None, None]);
    }

    #[test]
    fn writes_textures_wave_keeps_title_barrier() {
        use BarrierBefore::{None, Title};
        let mut active = [(0, None), (1, Title)];
        // First wave known; second fails add_dispatch (writes_textures) → unknown → keep Title.
        let add = |wave: &mut Wave, dispatch: usize| {
            if dispatch == 0 {
                wave.writes.push(100..164);
                true
            } else {
                false // simulates access.writes_textures bail
            }
        };
        assert_eq!(plan_waves(DependencyMode::Elide, &mut active, add), 0);
        assert_eq!(active.map(|(_, b)| b), [None, Title]);
    }

    #[test]
    fn typed_buffer_raw_war_waw_keep_title_barrier() {
        use BarrierBefore::{None, Title};
        for (ps, pe, ns, ne, next_reads) in [
            (100u64, 164u64, 100u64, 164u64, false), // WAW
            (100, 164, 132, 196, true),              // RAW
        ] {
            let mut active = [(0, None), (1, Title)];
            let add = move |wave: &mut Wave, dispatch: usize| {
                if dispatch == 0 {
                    wave.writes.push(ps..pe);
                } else if next_reads {
                    wave.reads.push(ns..ne);
                } else {
                    wave.writes.push(ns..ne);
                }
                true
            };
            assert_eq!(plan_waves(DependencyMode::Elide, &mut active, add), 0);
            assert_eq!(active.map(|(_, b)| b), [None, Title]);
        }
        // WAR: prior reads, next writes overlapping.
        let mut active = [(0, None), (1, Title)];
        let add = |wave: &mut Wave, dispatch: usize| {
            if dispatch == 0 {
                wave.reads.push(100..164);
            } else {
                wave.writes.push(132..196);
            }
            true
        };
        assert_eq!(plan_waves(DependencyMode::Elide, &mut active, add), 0);
        assert_eq!(active.map(|(_, b)| b), [None, Title]);
    }

    #[test]
    fn root_buffers_block_elision_host_metadata_does_not() {
        use BarrierBefore::{None, Title};
        // has_root_buffers=false (metadata-only residency): elide when ranges disjoint.
        let mut active = [(0, None), (1, Title)];
        let add_meta = |wave: &mut Wave, dispatch: usize| {
            wave.writes.push(if dispatch == 0 { 100..164 } else { 200..264 });
            true
        };
        assert_eq!(plan_waves(DependencyMode::Elide, &mut active, add_meta), 1);
        assert_eq!(active.map(|(_, b)| b), [None, None]);

        // has_root_buffers=true → add_dispatch returns false → keep Title.
        let mut active = [(0, None), (1, Title)];
        let add_root = |wave: &mut Wave, dispatch: usize| {
            if dispatch == 1 {
                return false;
            }
            wave.writes.push(100..164);
            true
        };
        assert_eq!(plan_waves(DependencyMode::Elide, &mut active, add_root), 0);
        assert_eq!(active.map(|(_, b)| b), [None, Title]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn add_dispatch_elides_texture_reads_and_tracks_typed_buffer_hazards() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str("kernel void no_work() {}"),
                Option::None,
            )
            .unwrap();
        let function = library
            .newFunctionWithName(&NSString::from_str("no_work"))
            .unwrap();
        let pipeline = crate::metal::Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap(),
            Option::None,
            true,
        );
        let pool_a = metal.host_buffer(65536).unwrap();
        let pool_b = metal.host_buffer(65536).unwrap();
        let gpu_a = metal.gpu_address(&pool_a.0, pool_a.1);
        let gpu_b = metal.gpu_address(&pool_b.0, pool_b.1);
        let saved = {
            let mut g = GLOBAL_POOLS.write().unwrap_or_else(|e| e.into_inner());
            let prev = std::mem::take(&mut *g);
            g.insert(gpu_a, (gpu_a + 65536, pool_a.1 as u64));
            g.insert(gpu_b, (gpu_b + 65536, pool_b.1 as u64));
            prev
        };

        // Slot 0: typed buffer write over pool_a. Slot 1: pure RO texture. Slot 2: typed read pool_b.
        metal.write_typed_buffer(
            &heap,
            0,
            &pool_a.0,
            pool_a.1,
            64,
            baremetal_backend::resources::Format::R32Uint,
            true,
        );
        // SAFETY: contents slot is in bounds for the test heap.
        unsafe {
            heap.contents.add(1).write_volatile([0u64, 0x1111, 0]);
        }
        metal.write_typed_buffer(
            &heap,
            2,
            &pool_b.0,
            pool_b.1,
            64,
            baremetal_backend::resources::Format::R32Uint,
            false,
        );
        let ranges_a = [
            HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 1,
                end: 2,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let ranges_b = [
            HeapRange {
                start: 2,
                end: 3,
                writes: true,
                fragment: false,
                pool_pairs: false,
            },
            HeapRange {
                start: 1,
                end: 2,
                writes: false,
                fragment: false,
                pool_pairs: false,
            },
        ];
        let access = |ranges: &'static [HeapRange], writes_textures, has_root_buffers| HeapAccess {
            all_stages: 0,
            all_writes: false,
            ranges,
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: false,
            writes_textures,
            has_root_buffers,
        };
        // Leak range slices for the Dispatch lifetime in this test.
        let ranges_a: &'static [HeapRange] = Box::leak(Box::new(ranges_a));
        let ranges_b: &'static [HeapRange] = Box::leak(Box::new(ranges_b));
        let dispatch = |ranges: &'static [HeapRange], writes_textures, has_root_buffers| Dispatch {
            pipeline: &pipeline,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: Option::None,
            },
            heap_access: access(ranges, writes_textures, has_root_buffers),
            root_heap_views: Option::None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: BarrierBefore::None,
        };

        let mut wave = Wave::default();
        assert!(wave
            .add_dispatch::<false>(&metal, &dispatch(ranges_a, false, false), &[], &[])
            .is_some());
        assert!(!wave.writes.is_empty());
        assert!(wave.reads.is_empty(), "RO texture must not push a pool range");

        let mut next = Wave::default();
        assert!(next
            .add_dispatch::<false>(&metal, &dispatch(ranges_b, false, false), &[], &[])
            .is_some());
        assert!(wave.join(&mut next, BarrierBefore::Title));

        let mut bad = Wave::default();
        assert!(bad
            .add_dispatch::<false>(&metal, &dispatch(ranges_a, true, false), &[], &[])
            .is_none());

        let mut root = Wave::default();
        assert!(root
            .add_dispatch::<false>(&metal, &dispatch(ranges_a, false, true), &[], &[])
            .is_none());

        // Overlapping typed buffer RAW keeps the barrier.
        let overlap = unsafe { pool_a.1.add(32) };
        metal.write_typed_buffer(
            &heap,
            2,
            &pool_a.0,
            overlap,
            64,
            baremetal_backend::resources::Format::R32Uint,
            false,
        );
        let ranges_overlap_read: &'static [HeapRange] = Box::leak(Box::new([HeapRange {
            start: 2,
            end: 3,
            writes: false,
            fragment: false,
            pool_pairs: false,
        }]));
        let ranges_write_only: &'static [HeapRange] = Box::leak(Box::new([ranges_a[0]]));
        let mut prior = Wave::default();
        assert!(prior
            .add_dispatch::<false>(&metal, &dispatch(ranges_write_only, false, false), &[], &[])
            .is_some());
        let mut conflict = Wave::default();
        assert!(conflict
            .add_dispatch::<false>(&metal, &dispatch(ranges_overlap_read, false, false), &[], &[])
            .is_some());
        assert!(!prior.join(&mut conflict, BarrierBefore::Title));

        *GLOBAL_POOLS.write().unwrap_or_else(|e| e.into_inner()) = saved;
    }
}
