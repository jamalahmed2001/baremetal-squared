//! Synthetic compute boundaries from the buffer-hazard tracker (#681).

use super::compute_barriers::{ComputeBarriers, DependencyMode, exact_hazard_mode};
use crate::backend::{BarrierBefore, ComputeBackend, Dispatch};
use crate::frame_time::{self, Metric};
use crate::metal::Metal;
use baremetal_core::fast_hash::FxHashMap as HashMap;
use objc2::rc::Retained;
use std::sync::OnceLock;

const RAW: u16 = 1 << 0;
const WAW: u16 = 1 << 1;
const WAR: u16 = 1 << 2;
const IDENTICAL: u16 = 1 << 3;
const PARTIAL: u16 = 1 << 4;
const WHOLE_BUFFER: u16 = 1 << 5;
const HEAP_UNKNOWN: u16 = 1 << 6;
const ALL_WRITES: u16 = 1 << 7;
const RAW_BINDLESS: u16 = 1 << 8;
const SAME_PIPELINE: u16 = 1 << 9;
const COVERED_SYNTHETIC: u16 = 1 << 10;
const COVERED_TITLE: u16 = 1 << 11;
const EXACT: u16 = 1 << 12;
const CONSERVATIVE: u16 = 1 << 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Access {
    start: u64,
    end: u64,
    writes: bool,
    pool_pairs: bool,
    /// The dispatch's pipeline (its state object's address). `0` when unknown.
    pipeline: usize,
    /// Page-table title memory (`memory` / `memory_writes` → `has_root_buffers`); untracked by ranges.
    title_memory: bool,
}

/// `BAREMETAL_COMPUTE_SAME_PIPELINE_WAVES=1`: same-PSO buffer overlaps share a wave (#745); never title memory.
fn same_pipeline_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_COMPUTE_SAME_PIPELINE_WAVES").as_deref() == Ok("1"))
}

/// `BAREMETAL_BVH_PARALLEL_WAVES=1`: same-PSO title-memory BVH mesh builds share a wave (default off).
fn bvh_parallel_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_BVH_PARALLEL_WAVES").as_deref() == Ok("1"))
}

impl Access {
    /// Buffer overlaps conflict unless same-pipeline waves (#745); title-memory WAW unless BVH parallel.
    fn conflicts(self, next: Self, same_pipeline_waves: bool, bvh_parallel_waves: bool) -> bool {
        if self.title_memory && next.title_memory {
            // Same known PSO only; cross-pipeline (builder→RTGI / stage A→B) stays conflicted.
            if bvh_parallel_waves && self.pipeline != 0 && self.pipeline == next.pipeline {
                return false;
            }
            return self.writes || next.writes;
        }
        if same_pipeline_waves
            && !self.title_memory
            && !next.title_memory
            && self.pipeline != 0
            && self.pipeline == next.pipeline
        {
            return false;
        }
        (self.writes || next.writes) && self.start < next.end && next.start < self.end
    }

    fn classify(self, next: Self) -> u16 {
        if !self.conflicts(next, false, false) {
            return 0;
        }
        let hazard = match (self.writes, next.writes) {
            (true, true) => WAW,
            (true, false) => RAW,
            _ => WAR,
        };
        let shape = if self.start == next.start && self.end == next.end {
            IDENTICAL
        } else {
            PARTIAL
        };
        let broad = if self.pool_pairs || next.pool_pairs || self.title_memory || next.title_memory
        {
            WHOLE_BUFFER | CONSERVATIVE
        } else {
            0
        };
        hazard | shape | broad
    }
}

fn conflicts(
    prior: &[Access],
    next: &[Access],
    same_pipeline_waves: bool,
    bvh_parallel_waves: bool,
) -> bool {
    next.iter().any(|n| {
        prior
            .iter()
            .any(|p| p.conflicts(*n, same_pipeline_waves, bvh_parallel_waves))
    })
}

/// Wave is pure for BVH parallel join: every prior title-memory access shares `next`'s pipeline.
fn bvh_wave_same_pipeline(wave: &[Access], next: &[Access]) -> bool {
    next.iter().filter(|n| n.title_memory).all(|n| {
        n.pipeline != 0
            && wave
                .iter()
                .filter(|p| p.title_memory)
                .all(|p| p.pipeline == n.pipeline)
    })
}

fn title_memory_access(pipeline: usize, writes: bool) -> Access {
    Access {
        start: 0,
        end: 0,
        writes,
        pool_pairs: false,
        pipeline,
        title_memory: true,
    }
}

fn legacy_accesses(d: &Dispatch<'_, Metal>, out: &mut Vec<Access>) -> bool {
    let pipeline = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
    // Fail closed as write: page-table stores are unranged; same-PSO BVH stages still need RAW/WAW.
    if d.heap_access.has_root_buffers {
        out.push(title_memory_access(pipeline, true));
    }
    let Some(heap) = d.heaps.resource else { return true };
    if heap.guest.has_active() {
        return heap.guest.for_each_effective_range(
            heap.buf(),
            heap.count,
            d.heap_access.ranges,
            |start, end, writes, pool_pairs| {
                out.push(Access {
                    start,
                    end,
                    writes,
                    pool_pairs,
                    pipeline,
                    title_memory: false,
                });
            },
        );
    }
    let entries = heap.contents_ptr();
    for range in d.heap_access.ranges {
        for index in range.start..range.end.min(heap.count) {
            // SAFETY: the slot is in the live heap and the title excludes writes during submission.
            let [start, _, metadata] = unsafe { entries.add(index).read_volatile() };
            let size = u64::from(metadata as u32);
            if start != 0 && size != 0 {
                out.push(Access {
                    start,
                    end: start.saturating_add(size),
                    writes: range.writes,
                    pool_pairs: range.pool_pairs,
                    pipeline,
                    title_memory: false,
                });
            }
        }
    }
    true
}

#[derive(Default)]
struct Wave {
    spans: Vec<Access>,
    unknown: u16,
    /// Any buffer or texture write in this wave (descriptor flags and resolved spans).
    written_any: bool,
    /// Any heap slot named a texture (UAV or SRV), including typed buffer+texture views.
    touches_textures: bool,
}

/// Raw `[gpu,0,size]`, typed `[gpu,tex,len|(skip<<32)]`, or pure texture `[0,tex,_]`.
fn push_descriptor_span(
    spans: &mut Vec<Access>,
    touches_textures: &mut bool,
    resolve: impl Fn(u64, u64) -> Option<std::ops::Range<u64>>,
    gpu: u64,
    texture: u64,
    size: u64,
    writes: bool,
) -> Option<()> {
    if texture == 0 && size > u64::from(u32::MAX) {
        return None;
    }
    let byte_len = size & 0xffff_ffff;
    if texture != 0 {
        *touches_textures = true;
        // Texture UAV / typed write may alias a placed texture — fail closed (HEAP_UNKNOWN).
        if writes {
            return None;
        }
        if gpu == 0 {
            // Pure RO texture SRV: residency only (Rule 1); still blocks joins with writers.
            return Some(());
        }
    } else if gpu == 0 {
        return Some(());
    }
    if byte_len != 0 {
        let span = resolve(gpu, byte_len)?;
        spans.push(Access {
            start: span.start,
            end: span.end,
            writes,
            pool_pairs: false,
            pipeline: 0,
            title_memory: false,
        });
    }
    Some(())
}

impl Wave {
    fn add(&mut self, metal: &Metal, d: &Dispatch<'_, Metal>) {
        let access = d.heap_access;
        // Title roots / page table: fail closed as write so Rule 1 cannot drop BVH/RTGI RAW/WAW.
        if access.has_root_buffers {
            self.unknown |= WHOLE_BUFFER;
            self.written_any = true;
            let pipeline = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
            self.spans.push(title_memory_access(pipeline, true));
        }
        if access.all_writes {
            self.unknown |= ALL_WRITES;
            self.written_any = true;
        }
        if access.all_stages != 0 {
            self.unknown |= RAW_BINDLESS;
            // Bindless stages may write; fail closed for zero-write elision.
            self.written_any = true;
        }
        if access.ranges.iter().any(|r| r.writes)
            || d.root_heap_views
                .as_deref()
                .is_some_and(|roots| roots.iter().any(|(_, writes)| *writes))
        {
            self.written_any = true;
        }
        // Texture UAV waves stay unknown; RO texture SRVs still mark touches_textures.
        if access.writes_textures {
            self.unknown |= HEAP_UNKNOWN;
            self.written_any = true;
            self.touches_textures = true;
        } else if self.add_bound_views(metal, d).is_none() {
            self.unknown |= HEAP_UNKNOWN;
        }
        self.written_any |= self.spans.iter().any(|span| span.writes);
    }

    fn add_bound_views(&mut self, metal: &Metal, d: &Dispatch<'_, Metal>) -> Option<()> {
        let access = d.heap_access;
        if !access.ranges_complete
            || access.writes_textures
            || !d.pipeline.2
            || access.ranges.iter().any(|r| r.start > r.end)
        {
            return None;
        }
        // Pool-pair spans are whole-heap aliases; a write through them can hit texture memory.
        if access.ranges.iter().any(|r| r.pool_pairs && r.writes) {
            self.touches_textures = true;
            return None;
        }
        let roots = d.root_heap_views.as_deref()?;
        let slots = access
            .ranges
            .iter()
            .filter(|r| !r.pool_pairs)
            .flat_map(|r| (r.start..r.end).map(|index| (index, r.writes)));
        let resolve = |gpu, len| metal.compute_pool_ranges.resolve(gpu, len);
        for (index, writes) in slots.chain(roots.iter().copied()) {
            let heap = d.heaps.resource.filter(|h| index < h.count)?;
            let [gpu, texture, size] = heap.effective_argument_words(index)?;
            push_descriptor_span(
                &mut self.spans,
                &mut self.touches_textures,
                resolve,
                gpu,
                texture,
                size,
                writes,
            )?;
        }
        // Joining waves can move the next wave's gate reads before earlier dispatches.
        for (buffer, at, len) in d
            .indirect
            .map(|(b, at)| (b, at, 12))
            .into_iter()
            .chain(d.count.map(|(b, at, _)| (b, at, 4)))
        {
            push_descriptor_span(
                &mut self.spans,
                &mut self.touches_textures,
                resolve,
                metal.gpu_address(buffer, at),
                0,
                len,
                false,
            )?;
        }
        Some(())
    }

    fn can_join(&self, next: &Self) -> bool {
        // Buffer UAV ↔ texture SRV/UAV can alias via placed resources; fail closed whenever
        // either wave writes and either wave touches a texture.
        if (self.written_any || next.written_any)
            && (self.touches_textures || next.touches_textures)
        {
            return false;
        }
        // Rule 1: pure RAR only when no title-memory WHOLE_BUFFER (page-table stores are invisible).
        if (self.unknown | next.unknown) & WHOLE_BUFFER == 0
            && !self.written_any
            && !next.written_any
        {
            return true;
        }
        // Rule 2 / 4: known disjoint buffers only; unknown/bindless/texture/title stay closed.
        self.unknown == 0
            && next.unknown == 0
            && !conflicts(&self.spans, &next.spans, false, false)
    }
}

pub(super) fn plan<'d, 'r>(
    metal: &Metal,
    dispatches: &'d [Dispatch<'r, Metal>],
    buffer_barriers: bool,
    enabled: bool,
) -> Vec<(&'d Dispatch<'r, Metal>, BarrierBefore)> {
    let mode = exact_hazard_mode();
    let trace = enabled && buffer_barriers && frame_time::enabled();
    let mut active: Vec<(&Dispatch<'_, Metal>, BarrierBefore)> =
        Vec::with_capacity(dispatches.len());
    let mut carry = BarrierBefore::None;
    let mut wave: Vec<Access> = Vec::new();
    let mut next: Vec<Access> = Vec::new();
    let mut candidates = Vec::new();
    let mut previous_unknown = false;
    for d in dispatches {
        carry = carry.max(d.barrier_before);
        if d.indirect.is_none() && d.groups.contains(&0) {
            continue;
        }
        let recorded = std::mem::take(&mut carry);
        let mut unknown = false;
        let mut barrier = recorded.is_set() || previous_unknown;
        let mut synthetic = false;
        if buffer_barriers {
            next.clear();
            let resolved = legacy_accesses(d, &mut next);
            unknown = !resolved;
            if unknown {
                barrier = true;
            }
            static SAME_PIPE_FREE: OnceLock<bool> = OnceLock::new();
            let same_pipe_free = *SAME_PIPE_FREE.get_or_init(|| {
                baremetal_core::switches::COMPUTE_HAZARD_SAME_PIPE_FREE.on()
            });
            let waves = same_pipeline_waves();
            let bvh_waves = bvh_parallel_waves();
            // Bisection aid for #329: skip hazard barriers between back-to-back dispatches of one
            // pipeline — never when either side touches title memory (BVH builder / RTGI).
            let title_mem = d.heap_access.has_root_buffers
                || wave.iter().any(|a| a.title_memory)
                || next.iter().any(|a| a.title_memory);
            let same_pipe = same_pipe_free
                && !title_mem
                && active
                    .last()
                    .is_some_and(|(p, _)| std::ptr::eq(&*p.pipeline.0, &*d.pipeline.0));
            // BVH parallel: same-PSO title-memory mesh builds share a wave when title issued none.
            // Title/Required (`recorded.is_set()`) already set `barrier`; never dropped here.
            let allow_bvh_parallel = bvh_waves
                && recorded == BarrierBefore::None
                && title_mem
                && bvh_wave_same_pipeline(&wave, &next);
            if !barrier && !same_pipe && conflicts(&wave, &next, waves, allow_bvh_parallel) {
                barrier = true;
                synthetic = true;
                if trace || mode != DependencyMode::Off {
                    let mut flags = 0;
                    if trace {
                        for a in &wave {
                            for b in &next {
                                flags |= a.classify(*b);
                            }
                        }
                        if active
                            .last()
                            .is_some_and(|(p, _)| std::ptr::eq(&*p.pipeline.0, &*d.pipeline.0))
                        {
                            flags |= SAME_PIPELINE;
                        }
                    }
                    candidates.push((active.len(), flags));
                }
            }
            if barrier {
                wave.clear();
            }
            wave.extend_from_slice(&next);
        }
        // Exact hazards may also drop proven-independent Title barriers (not Required).
        if !synthetic
            && recorded == BarrierBefore::Title
            && mode != DependencyMode::Off
            && !active.is_empty()
        {
            candidates.push((active.len(), 0));
        }
        previous_unknown = unknown;
        let before = ComputeBarriers::boundary(recorded, barrier && !active.is_empty(), enabled);
        active.push((d, before));
    }
    let dropped = plan_waves(mode, &mut active, &candidates, trace, |wave, d| {
        wave.add(metal, d)
    });
    if dropped != 0 {
        frame_time::count(Metric::ComputeHazardBarriersDropped, dropped);
    }
    active
}

#[derive(Default)]
struct History {
    covered: HashMap<Access, u16>,
    cover_kinds: u16,
    prior: Wave,
}

impl History {
    fn classify(&self, next: &[Access], unknown: u16, legacy: u16) -> u16 {
        let mut flags = legacy | unknown | self.prior.unknown;
        if conflicts(&self.prior.spans, next, false, false) {
            flags |= EXACT;
        }
        if flags & (EXACT | WHOLE_BUFFER | HEAP_UNKNOWN | ALL_WRITES | RAW_BINDLESS) != EXACT {
            flags |= CONSERVATIVE;
        }
        for (span, cover) in &self.covered {
            if flags & self.cover_kinds == self.cover_kinds {
                break;
            }
            if flags & cover != *cover && next.iter().any(|n| span.conflicts(*n, false, false)) {
                flags |= cover;
            }
        }
        flags
    }

    fn advance(&mut self, next: &Wave, before: BarrierBefore, synthetic: bool) {
        let cover = match before {
            BarrierBefore::Title => COVERED_TITLE,
            _ if synthetic => COVERED_SYNTHETIC,
            _ => 0,
        };
        if cover != 0 {
            self.cover_kinds |= cover;
            for span in self.prior.spans.drain(..) {
                *self.covered.entry(span).or_default() |= cover;
            }
        }
        self.prior.spans.clone_from(&next.spans);
        self.prior.unknown = next.unknown;
    }
}

fn plan_waves<T: Copy>(
    mode: DependencyMode,
    active: &mut [(T, BarrierBefore)],
    candidates: &[(usize, u16)],
    trace: bool,
    mut add: impl FnMut(&mut Wave, T),
) -> u64 {
    if candidates.is_empty() {
        return 0;
    }
    let mut prior = Wave::default();
    let mut next = Wave::default();
    let mut history = History::default();
    let mut candidates = candidates.iter().peekable();
    let mut start = 0;
    let mut dropped = 0;
    while start < active.len() {
        let mut end = start + 1;
        while end < active.len() && !active[end].1.is_set() {
            end += 1;
        }
        let candidate = candidates.next_if(|&&(at, _)| at == start);
        add(&mut next, active[start].0);
        if trace && let Some(&(_, legacy)) = candidate {
            record(history.classify(&next.spans, next.unknown, legacy));
        }
        for &(d, _) in &active[start + 1..end] {
            add(&mut next, d);
        }
        if trace {
            history.advance(&next, active[start].1, candidate.is_some());
        }
        // Never elide Required (list) boundaries; Title and synthetic Required from hazards may drop.
        let elidable = candidate.is_some()
            && matches!(active[start].1, BarrierBefore::Title | BarrierBefore::Required);
        if mode != DependencyMode::Off && elidable && prior.can_join(&next) {
            dropped += 1;
            if mode == DependencyMode::Elide {
                active[start].1 = BarrierBefore::None;
            }
            prior.spans.append(&mut next.spans);
            prior.unknown |= next.unknown;
            prior.written_any |= next.written_any;
            prior.touches_textures |= next.touches_textures;
        } else {
            std::mem::swap(&mut prior, &mut next);
        }
        next.spans.clear();
        next.unknown = 0;
        next.written_any = false;
        next.touches_textures = false;
        start = end;
    }
    dropped
}

fn record(flags: u16) {
    for (flag, metric) in [
        (RAW, Metric::ComputeHazardRaw),
        (WAW, Metric::ComputeHazardWaw),
        (WAR, Metric::ComputeHazardWar),
        (IDENTICAL, Metric::ComputeHazardIdentical),
        (PARTIAL, Metric::ComputeHazardPartial),
        (WHOLE_BUFFER, Metric::ComputeHazardWholeBuffer),
        (HEAP_UNKNOWN, Metric::ComputeHazardHeapUnknown),
        (ALL_WRITES, Metric::ComputeHazardAllWrites),
        (RAW_BINDLESS, Metric::ComputeHazardRawBindless),
        (SAME_PIPELINE, Metric::ComputeHazardSamePipeline),
        (COVERED_SYNTHETIC, Metric::ComputeHazardCoveredSynthetic),
        (COVERED_TITLE, Metric::ComputeHazardCoveredTitle),
        (EXACT, Metric::ComputeHazardExact),
        (CONSERVATIVE, Metric::ComputeHazardConservative),
    ] {
        if flags & flag != 0 {
            frame_time::count(metric, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BarrierBefore::{None, Required, Title};

    fn span(start: u64, end: u64, writes: bool) -> Access {
        Access {
            start,
            end,
            writes,
            pool_pairs: false,
            pipeline: 0,
            title_memory: false,
        }
    }

    fn span_pipe(start: u64, end: u64, writes: bool, pipeline: usize) -> Access {
        Access {
            pipeline,
            ..span(start, end, writes)
        }
    }

    fn title_mem(writes: bool, pipeline: usize) -> Access {
        title_memory_access(pipeline, writes)
    }

    /// Mirror of the legacy buffer-overlap wave join used by `plan` when buffer barriers are on.
    fn order_compute_buffers(
        wave: &mut Vec<Access>,
        next: &[Access],
        barrier_before: bool,
        same_pipeline_waves: bool,
        bvh_parallel_waves: bool,
    ) -> bool {
        let allow_bvh = bvh_parallel_waves
            && !barrier_before
            && bvh_wave_same_pipeline(wave, next);
        let barrier =
            barrier_before || conflicts(wave, next, same_pipeline_waves, allow_bvh);
        if barrier {
            wave.clear();
        }
        wave.extend_from_slice(next);
        barrier
    }

    #[test]
    fn compute_buffer_barriers_order_overlapping_reads_and_writes() {
        let clear = span_pipe(0x1000, 0x1400, true, 1);
        let atomic_alias = span_pipe(0x1100, 0x1400, true, 1);
        let adjacent = span_pipe(0x1400, 0x1800, true, 1);
        let read = Access {
            writes: false,
            ..clear
        };
        let mut wave = Vec::new();
        assert!(!order_compute_buffers(&mut wave, &[clear], false, false, false));
        assert!(!order_compute_buffers(&mut wave, &[adjacent], false, false, false));
        assert!(order_compute_buffers(&mut wave, &[atomic_alias], false, false, false));
        assert!(order_compute_buffers(&mut wave, &[read], false, false, false));
        assert!(!order_compute_buffers(&mut wave, &[read], false, false, false));
        assert!(order_compute_buffers(&mut wave, &[], true, false, false));
        assert!(!order_compute_buffers(&mut wave, &[clear], false, false, false));
    }

    // SAME_PIPELINE_WAVES: one pipeline's overlaps share a wave; another pipeline still barriers (#329).
    #[test]
    fn one_pipelines_overlapping_dispatches_share_a_wave_but_another_pipeline_is_ordered() {
        let slice = span_pipe(0x1000, 0x9000, true, 1);
        let clear = span_pipe(0x1000, 0x1400, true, 2);
        let adds = span_pipe(0x1000, 0x1400, true, 3);
        let read = Access {
            writes: false,
            pipeline: 4,
            ..slice
        };
        let mut wave = Vec::new();
        assert!(!order_compute_buffers(&mut wave, &[slice], false, true, false));
        assert!(!order_compute_buffers(&mut wave, &[slice], false, true, false));
        assert!(!order_compute_buffers(&mut wave, &[slice], false, true, false));
        assert!(order_compute_buffers(&mut wave, &[read], false, true, false));
        assert!(!order_compute_buffers(&mut wave, &[read], false, true, false));
        assert!(order_compute_buffers(&mut wave, &[clear], false, true, false));
        assert!(order_compute_buffers(&mut wave, &[adds], false, true, false));
        // Off, the same dispatches of one pipeline are ordered as before.
        let mut wave = Vec::new();
        assert!(!order_compute_buffers(&mut wave, &[slice], false, false, false));
        assert!(order_compute_buffers(&mut wave, &[slice], false, false, false));
    }

    fn check(
        mode: DependencyMode,
        boundaries: &[BarrierBefore],
        synthetic: &[usize],
        accesses: &[(Access, u16)],
    ) -> (u64, Vec<BarrierBefore>) {
        check_tex(mode, boundaries, synthetic, accesses, &[])
    }

    fn check_tex(
        mode: DependencyMode,
        boundaries: &[BarrierBefore],
        synthetic: &[usize],
        accesses: &[(Access, u16)],
        touches_textures: &[usize],
    ) -> (u64, Vec<BarrierBefore>) {
        let mut active: Vec<_> = boundaries.iter().copied().enumerate().collect();
        let synthetic: Vec<_> = synthetic.iter().map(|&index| (index, 0)).collect();
        let dropped = plan_waves(mode, &mut active, &synthetic, false, |wave, index| {
            let (access, unknown) = accesses[index];
            wave.spans.push(access);
            wave.unknown |= unknown;
            // Mirror Wave::add: bindless / all-writes / texture-unknown imply a write; bare
            // HEAP_UNKNOWN alone can be untracked reads and must not block Rule 1.
            // WHOLE_BUFFER (title roots / page table) fails closed as a write — mirrors Wave::add.
            wave.written_any |= access.writes
                || access.title_memory
                || unknown & (ALL_WRITES | RAW_BINDLESS | WHOLE_BUFFER) != 0
                || (unknown & HEAP_UNKNOWN != 0 && access.writes);
            wave.touches_textures |= touches_textures.contains(&index)
                || (unknown & HEAP_UNKNOWN != 0 && access.writes);
        });
        (
            dropped,
            active.into_iter().map(|(_, before)| before).collect(),
        )
    }

    #[test]
    fn guest_heap_dispatch_without_guest_slots_joins_wave() {
        use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
        use baremetal_backend::resources::{HeapKind, ResourceBackend};
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
        heap.guest.pairs.set(Some((8, 16)));
        let library = metal.dev.newLibraryWithSource_options_error(
            &NSString::from_str("kernel void no_work() {}"), Option::None,
        ).unwrap();
        let function = library.newFunctionWithName(&NSString::from_str("no_work")).unwrap();
        let pipeline = crate::metal::Pipeline(
            metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap(),
            Option::None,
            true,
            false,
            Option::<u32>::None,
        );
        let pipeline2 = crate::metal::Pipeline(
            metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap(),
            Option::None,
            true,
            false,
            Option::<u32>::None,
        );
        let ranges = [HeapRange { start: 0, end: 1, writes: false, fragment: false, pool_pairs: false }];
        let dispatch = || Dispatch {
            pipeline: &pipeline,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps { resource: Some(&heap), sampler: Option::None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
                ranges: &ranges,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                has_root_buffers: false,
            },
            root_heap_views: Some(Vec::new()),
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: Option::None,
            count: Option::None,
            barrier_before: None,
        };
        let mut dispatches = [dispatch(), dispatch()];
        dispatches[1].pipeline = &pipeline2;
        let mut wave = Wave::default();
        wave.add(&metal, &dispatches[0]);
        assert!(wave.can_join(&wave));
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, None);
        // A resolved guest slot with disjoint ranges still joins without a barrier.
        let pool_a = metal.host_buffer(65536).unwrap();
        let pool_b = metal.host_buffer(65536).unwrap();
        let ranges_0 = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let ranges_1 = [HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false }];
        heap.guest.set_resolved(0, metal.gpu_address(&pool_a.0, pool_a.1), 64);
        heap.guest.set_resolved(1, metal.gpu_address(&pool_b.0, pool_b.1), 64);
        dispatches[0].heap_access.ranges = &ranges_0;
        dispatches[1].heap_access.ranges = &ranges_1;
        dispatches[1].heap_access.guest_descriptors = true;
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, None);

        // An overlapping resolved guest slot triggers an exact hazard barrier.
        heap.guest.set_resolved(1, metal.gpu_address(&pool_a.0, pool_a.1) + 32, 64);
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, Required);

        // An unresolved guest slot falls back to a conservative barrier, and CPU write clears it.
        heap.guest.set_resolved(1, metal.gpu_address(&pool_b.0, pool_b.1), 64);
        heap.guest.set_resolved(0, crate::gfx::guest::UNKNOWN_SLOT.0, crate::gfx::guest::UNKNOWN_SLOT.1);
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, Required);
        metal.write_buffer(&heap, 0, &pool_a.0, pool_a.1, 64);
        assert_eq!(plan(&metal, &dispatches, true, true)[1].1, None);
    }

    #[test]
    fn compute_hazards_keep_329_style_raw_overlap_and_other_write_conflicts() {
        let write = span(100, 160, true);
        let read = span(120, 160, false);
        let baseline = [None, Required];
        for pair in [[write, read], [read, write], [write, write]] {
            assert_eq!(
                check(
                    DependencyMode::Elide,
                    &baseline,
                    &[1],
                    &pair.map(|a| (a, 0))
                ),
                (0, baseline.to_vec())
            );
        }
        assert_eq!(write.classify(read), RAW | PARTIAL);
        assert_eq!(read.classify(write), WAR | PARTIAL);
        assert_eq!(write.classify(write), WAW | IDENTICAL);
        assert_eq!(read.classify(read), 0);
    }

    #[test]
    fn compute_hazards_off_verify_and_elide_use_the_same_baseline() {
        let baseline = [None, Required, Required, Title, Required];
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), 0),
            (span(132, 136, false), 0),
            (span(110, 114, false), 0),
            (span(110, 114, false), 0),
        ];
        assert_eq!(
            check(DependencyMode::Off, &baseline, &[1, 2, 4], &ranges),
            (0, baseline.to_vec())
        );
        assert_eq!(
            check(DependencyMode::Verify, &baseline, &[1, 2, 4], &ranges),
            (2, baseline.to_vec())
        );
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2, 4], &ranges),
            (2, vec![None, None, Required, Title, None])
        );
    }

    #[test]
    fn compute_hazards_check_later_dispatches_and_previously_joined_waves() {
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), 0),
            (span(140, 160, true), 0),
            // An indirect record read by the next wave's batched gate.
            (span(100, 112, false), 0),
        ];
        assert_eq!(
            check(
                DependencyMode::Elide,
                &[None, Required, Required, None],
                &[1, 2],
                &ranges
            ),
            (1, vec![None, None, Required, None])
        );
    }

    #[test]
    fn compute_hazards_keep_unknown_and_required_boundaries() {
        let baseline = [None, Required, Required, Required];
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), RAW_BINDLESS),
            (span(140, 160, true), 0),
            (span(160, 180, true), 0),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2], &ranges),
            (0, baseline.to_vec())
        );
    }

    #[test]
    fn compute_hazards_distinguish_pending_and_covered_accesses() {
        let wave = |a| Wave {
            spans: vec![a],
            unknown: 0,
            written_any: a.writes,
            touches_textures: false,
        };
        let mut history = History::default();
        let write = span(100, 120, true);
        let read = span(110, 120, false);
        history.advance(&wave(write), None, false);
        assert_eq!(history.classify(&[read], 0, RAW), RAW | EXACT);
        history.advance(&wave(span(120, 140, true)), Title, false);
        assert_eq!(
            history.classify(&[read], 0, RAW),
            RAW | COVERED_TITLE | CONSERVATIVE
        );
        history.advance(&wave(write), Required, true);
        assert_eq!(
            history.classify(&[span(120, 140, false)], 0, RAW),
            RAW | COVERED_SYNTHETIC | CONSERVATIVE
        );
    }

    #[test]
    fn exact_hazards_elide_disjoint_title_and_synthetic_barriers() {
        let baseline = [None, Title, Required];
        let ranges = [
            (span(100, 164, true), 0),
            (span(200, 264, true), 0),
            (span(300, 364, false), 0),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2], &ranges),
            (2, vec![None, None, None])
        );
        assert_eq!(
            check(DependencyMode::Verify, &baseline, &[1, 2], &ranges),
            (2, baseline.to_vec())
        );
    }

    #[test]
    fn exact_hazards_keep_raw_waw_and_war_on_overlapping_spans() {
        let baseline = [None, Title];
        for pair in [
            [span(100, 164, true), span(132, 196, false)], // RAW
            [span(100, 164, true), span(100, 164, true)],  // WAW
            [span(100, 164, false), span(132, 196, true)], // WAR
        ] {
            assert_eq!(
                check(
                    DependencyMode::Elide,
                    &baseline,
                    &[1],
                    &pair.map(|a| (a, 0))
                ),
                (0, baseline.to_vec())
            );
        }
    }

    #[test]
    fn exact_hazards_read_only_waves_join_without_a_barrier() {
        let baseline = [None, Title];
        let ranges = [
            (span(100, 164, false), 0),
            (span(100, 200, false), 0),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1], &ranges),
            (1, vec![None, None])
        );
    }

    #[test]
    fn push_descriptor_span_skips_readonly_textures_and_resolves_typed_buffers() {
        let resolve = |gpu: u64, len: u64| Some(gpu..gpu + len);
        let mut spans = Vec::new();
        let mut tex = false;
        assert!(push_descriptor_span(&mut spans, &mut tex, resolve, 0, 0xabc, 0, false).is_some());
        assert!(spans.is_empty());
        assert!(tex);
        tex = false;
        assert!(push_descriptor_span(&mut spans, &mut tex, resolve, 0, 0xabc, 0, true).is_none());
        assert!(tex);
        tex = false;
        assert!(push_descriptor_span(&mut spans, &mut tex, resolve, 0x1100, 0, 64, true).is_some());
        assert_eq!(spans, vec![span(0x1100, 0x1140, true)]);
        assert!(!tex);
        spans.clear();
        let meta = 64u64 | (3u64 << 32);
        assert!(
            push_descriptor_span(&mut spans, &mut tex, resolve, 0x1100, 0xdead, meta, false)
                .is_some()
        );
        assert_eq!(spans, vec![span(0x1100, 0x1140, false)]);
        assert!(tex);
        // Typed buffer+texture UAV write: fail closed (placed-resource alias).
        tex = false;
        assert!(
            push_descriptor_span(&mut spans, &mut tex, resolve, 0x1100, 0xdead, meta, true)
                .is_none()
        );
        assert!(tex);
        assert!(
            push_descriptor_span(
                &mut spans,
                &mut tex,
                resolve,
                0x1100,
                0,
                u64::from(u32::MAX) + 1,
                false
            )
            .is_none()
        );
    }

    #[test]
    fn exact_hazards_keep_barrier_when_buffer_write_aliases_texture_read() {
        let writer = Wave {
            spans: vec![span(100, 164, true)],
            unknown: 0,
            written_any: true,
            touches_textures: false,
        };
        let tex_read = Wave {
            spans: vec![span(200, 264, false)],
            unknown: 0,
            written_any: false,
            touches_textures: true,
        };
        assert!(!writer.can_join(&tex_read));
        let tex_write = Wave {
            spans: vec![span(100, 164, true)],
            unknown: 0,
            written_any: true,
            touches_textures: true,
        };
        let buf_read = Wave {
            spans: vec![span(200, 264, false)],
            unknown: 0,
            written_any: false,
            touches_textures: false,
        };
        assert!(!tex_write.can_join(&buf_read));
        let ro_a = Wave {
            spans: vec![span(100, 164, false)],
            unknown: 0,
            written_any: false,
            touches_textures: true,
        };
        let ro_b = Wave {
            spans: vec![span(100, 200, false)],
            unknown: 0,
            written_any: false,
            touches_textures: true,
        };
        assert!(ro_a.can_join(&ro_b), "pure RO texture waves still join");

        // Writer: buffer UAV only. Reader: texture SRV (different heap slot / view alias).
        let baseline = [None, Title];
        assert_eq!(
            check_tex(
                DependencyMode::Elide,
                &baseline,
                &[1],
                &[
                    (span(100, 164, true), 0),
                    (span(200, 264, false), 0),
                ],
                &[1], // next wave touches textures
            ),
            (0, baseline.to_vec())
        );
        // Symmetric: texture-touching writer then buffer reader.
        assert_eq!(
            check_tex(
                DependencyMode::Elide,
                &baseline,
                &[1],
                &[
                    (span(100, 164, true), 0),
                    (span(200, 264, false), 0),
                ],
                &[0],
            ),
            (0, baseline.to_vec())
        );
        // Pure RO texture waves still join (Rule 1).
        assert_eq!(
            check_tex(
                DependencyMode::Elide,
                &baseline,
                &[1],
                &[
                    (span(100, 164, false), 0),
                    (span(100, 200, false), 0),
                ],
                &[0, 1],
            ),
            (1, vec![None, None])
        );
    }

    #[test]
    fn exact_hazards_rule1_skips_readonly_waves_even_when_ranges_are_untracked() {
        // HEAP_UNKNOWN alone can still be untracked reads; WHOLE_BUFFER (title roots) cannot.
        let baseline = [None, Title, Title];
        let ranges = [
            (span(100, 164, false), HEAP_UNKNOWN),
            (span(100, 200, false), HEAP_UNKNOWN),
            (span(50, 80, false), HEAP_UNKNOWN),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2], &ranges),
            (2, vec![None, None, None])
        );
    }

    #[test]
    fn exact_hazards_never_elide_title_memory_bvh_or_rtgi_waves() {
        // BVH builder memory_writes → RTGI memory (RAW), same-pipeline WAW, and WAR.
        let baseline = [None, Title];
        for pair in [
            [title_mem(true, 1), title_mem(false, 2)],  // RAW builder → RTGI read
            [title_mem(true, 1), title_mem(true, 1)],   // WAW same PSO (builder stages)
            [title_mem(false, 1), title_mem(true, 2)],  // WAR
        ] {
            assert_eq!(
                check(
                    DependencyMode::Elide,
                    &baseline,
                    &[1],
                    &pair.map(|a| (a, WHOLE_BUFFER))
                ),
                (0, baseline.to_vec()),
                "{pair:?}"
            );
        }
        // Same-pipeline waves must still order title-memory RAW/WAW (BVH parallel off).
        let mut wave = Vec::new();
        assert!(!order_compute_buffers(
            &mut wave,
            &[title_mem(true, 7)],
            false,
            true,
            false
        ));
        assert!(order_compute_buffers(
            &mut wave,
            &[title_mem(true, 7)],
            false,
            true,
            false
        ));
        assert!(order_compute_buffers(
            &mut wave,
            &[title_mem(false, 7)],
            false,
            true,
            false
        ));
    }

    #[test]
    fn bvh_parallel_waves_default_off_keeps_title_memory_waw() {
        // Default (bvh_parallel=false): same-PSO title-memory writes still barrier.
        let mut wave = Vec::new();
        assert!(!order_compute_buffers(
            &mut wave,
            &[title_mem(true, 1)],
            false,
            false,
            false
        ));
        assert!(order_compute_buffers(
            &mut wave,
            &[title_mem(true, 1)],
            false,
            false,
            false
        ));
        assert!(title_mem(true, 1).conflicts(title_mem(true, 1), false, false));
        assert!(!title_mem(true, 1).conflicts(title_mem(true, 1), false, true));
    }

    #[test]
    fn bvh_parallel_waves_same_pipeline_title_memory_shares_one_wave() {
        // 10 back-to-back same-PSO title-memory writes with no title barrier → 0 synthetic.
        let mut wave = Vec::new();
        let mut synthetic = 0u32;
        for _ in 0..10 {
            if order_compute_buffers(&mut wave, &[title_mem(true, 42)], false, false, true) {
                synthetic += 1;
            }
        }
        assert_eq!(synthetic, 0);
        assert_eq!(wave.len(), 10);
        assert!(wave.iter().all(|a| a.pipeline == 42 && a.title_memory));
    }

    #[test]
    fn bvh_parallel_waves_different_pipeline_still_barriers() {
        // Same-PSO parallel wave, then a different PSO (BVH stage 2 / RTGI) → barrier.
        let mut wave = Vec::new();
        for _ in 0..5 {
            assert!(!order_compute_buffers(
                &mut wave,
                &[title_mem(true, 1)],
                false,
                false,
                true
            ));
        }
        assert!(order_compute_buffers(
            &mut wave,
            &[title_mem(true, 2)],
            false,
            false,
            true
        ));
        // After flush, the new pipeline can start its own parallel wave.
        assert!(!order_compute_buffers(
            &mut wave,
            &[title_mem(true, 2)],
            false,
            false,
            true
        ));
    }

    #[test]
    fn bvh_parallel_waves_never_drops_title_barrier() {
        // Title-issued barrier between same-PSO title-memory dispatches must stay.
        let mut wave = Vec::new();
        assert!(!order_compute_buffers(
            &mut wave,
            &[title_mem(true, 1)],
            false,
            false,
            true
        ));
        assert!(order_compute_buffers(
            &mut wave,
            &[title_mem(true, 1)],
            true, // BarrierBefore::Title / Required
            false,
            true
        ));
        assert_eq!(wave.len(), 1);
    }

    #[test]
    fn exact_hazards_keep_whole_buffer_title_root_barriers() {
        let baseline = [None, Title];
        assert_eq!(
            check(
                DependencyMode::Elide,
                &baseline,
                &[1],
                &[
                    (span(100, 164, false), WHOLE_BUFFER),
                    (span(100, 200, false), WHOLE_BUFFER),
                ]
            ),
            (0, baseline.to_vec())
        );
    }

    #[test]
    fn exact_hazards_rule1_keeps_barrier_when_next_wave_writes_after_untracked_reads() {
        // Untracked prior reads + later write: potential WAR → fail closed.
        let baseline = [None, Title];
        let ranges = [
            (span(100, 164, false), HEAP_UNKNOWN),
            (span(100, 164, true), 0),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1], &ranges),
            (0, baseline.to_vec())
        );
    }

    #[test]
    fn exact_hazards_rule2_skips_proven_disjoint_buffer_only_waves() {
        let baseline = [None, Title, Required];
        let ranges = [
            (span(100, 164, true), 0),
            (span(200, 264, true), 0),
            (span(300, 364, false), 0),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2], &ranges),
            (2, vec![None, None, None])
        );
    }

    #[test]
    fn exact_hazards_rule4_keeps_full_barrier_for_texture_bindless_and_all_writes() {
        let baseline = [None, Title];
        for unknown in [HEAP_UNKNOWN, ALL_WRITES, RAW_BINDLESS] {
            let write = span(100, 164, true);
            assert_eq!(
                check(
                    DependencyMode::Elide,
                    &baseline,
                    &[1],
                    &[(write, unknown), (span(200, 264, true), 0)]
                ),
                (0, baseline.to_vec()),
                "unknown={unknown:#x}"
            );
        }
    }

    #[test]
    fn exact_hazards_keep_overlapping_buffer_conflict_for_narrow_scope_path() {
        // Conflict stays (not elided); compute_barriers narrows buffer-only scope separately.
        let baseline = [None, Title];
        assert_eq!(
            check(
                DependencyMode::Elide,
                &baseline,
                &[1],
                &[
                    (span(100, 164, true), 0),
                    (span(132, 196, false), 0),
                ]
            ),
            (0, baseline.to_vec())
        );
    }
}
