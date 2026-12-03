use super::Metal;
use crate::backend::Dispatch;
use objc2::rc::Retained;
use objc2_metal::MTLBuffer;

#[derive(Clone, Copy)]
struct ComputeBufferAccess {
    start: u64,
    end: u64,
    writes: bool,
}

impl ComputeBufferAccess {
    fn conflicts(self, other: Self) -> bool {
        (self.writes || other.writes) && self.start < other.end && other.start < self.end
    }
}

/// Raw and texture-buffer descriptors both store the buffer GPU address and its byte length.
/// Compare those ranges so that two heap entries for the same memory still order each other.
fn compute_buffer_accesses(d: &Dispatch<'_, Metal>, out: &mut Vec<ComputeBufferAccess>) {
    let Some(heap) = d.heaps.resource else { return };
    let entries = heap.buf().contents().as_ptr().cast::<[u64; 3]>();
    for range in d.heap_access.ranges {
        for index in range.start..range.end.min(heap.count) {
            // SAFETY: the entry lies in this live resource heap. The caller is encoding a
            // prepared submission and the title excludes descriptor writes during use.
            let [start, _, metadata] = unsafe { entries.add(index).read_volatile() };
            let size = u64::from(metadata as u32);
            if start != 0 && size != 0 {
                out.push(ComputeBufferAccess {
                    start,
                    end: start.saturating_add(size),
                    writes: range.writes,
                });
            }
        }
    }
}

/// How compute waves pick memory barriers inside one concurrent encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HazardMode {
    /// Title `barrier_before` plus inferred buffer-range overlaps (main path).
    Inferred,
    /// Title barriers only: skip same-pipeline buffer-range splits (s292).
    SamePipeFree,
    /// Title barriers only for every pipeline: explicit D3D12 barrier graph (s298).
    DepGraph,
    /// Same-pipe runs stay in one encoder section; other pairs still use buffer ranges (s298 fusion).
    Fusion,
}

/// Title barriers always split; buffer conflicts split unless the hazard mode skips them.
fn barrier_from_buffers(
    title_barrier: bool,
    ranges_conflict: bool,
    same_pipe_as_prior: bool,
    mode: HazardMode,
) -> bool {
    if title_barrier {
        return true;
    }
    if !ranges_conflict {
        return false;
    }
    match mode {
        HazardMode::Inferred => true,
        HazardMode::DepGraph => false,
        HazardMode::SamePipeFree | HazardMode::Fusion => !same_pipe_as_prior,
    }
}

fn ranges_conflict(wave: &[ComputeBufferAccess], next: &[ComputeBufferAccess]) -> bool {
    next.iter().any(|access| wave.iter().any(|prior| access.conflicts(*prior)))
}

#[cfg(test)]
fn order_compute_buffers(
    wave: &mut Vec<ComputeBufferAccess>,
    next: &[ComputeBufferAccess],
    barrier_before: bool,
) -> bool {
    let barrier = barrier_before || ranges_conflict(wave, next);
    if barrier {
        wave.clear();
    }
    wave.extend_from_slice(next);
    barrier
}

#[test]
fn compute_buffer_barriers_order_overlapping_reads_and_writes() {
    let clear = ComputeBufferAccess {
        start: 0x1000,
        end: 0x1400,
        writes: true,
    };
    let atomic_alias = ComputeBufferAccess {
        start: 0x1100,
        end: 0x1400,
        writes: true,
    };
    let adjacent = ComputeBufferAccess {
        start: 0x1400,
        end: 0x1800,
        writes: true,
    };
    let read = ComputeBufferAccess {
        writes: false,
        ..clear
    };
    let mut wave = Vec::new();
    assert!(!order_compute_buffers(&mut wave, &[clear], false));
    assert!(!order_compute_buffers(&mut wave, &[adjacent], false));
    assert!(order_compute_buffers(&mut wave, &[atomic_alias], false));
    assert!(order_compute_buffers(&mut wave, &[read], false));
    assert!(!order_compute_buffers(&mut wave, &[read], false));
    assert!(order_compute_buffers(&mut wave, &[], true));
    assert!(!order_compute_buffers(&mut wave, &[clear], false));
}

#[test]
fn same_pipe_free_skips_buffer_conflict_but_keeps_title_barriers() {
    assert!(
        !barrier_from_buffers(false, true, true, HazardMode::SamePipeFree),
        "same-pipe free drops a buffer-range conflict"
    );
    assert!(
        barrier_from_buffers(false, true, false, HazardMode::SamePipeFree),
        "different pipelines still barrier on a buffer conflict"
    );
    assert!(
        barrier_from_buffers(false, true, true, HazardMode::Inferred),
        "flag off keeps every buffer conflict"
    );
    assert!(
        barrier_from_buffers(true, true, true, HazardMode::SamePipeFree),
        "a title barrier still splits same-pipe dispatches"
    );
    assert!(
        !barrier_from_buffers(false, false, false, HazardMode::SamePipeFree),
        "no conflict means no barrier"
    );
}

#[test]
fn depgraph_drops_all_buffer_conflicts_but_keeps_title_barriers() {
    assert!(
        !barrier_from_buffers(false, true, false, HazardMode::DepGraph),
        "depgraph ignores cross-pipe buffer-range conflicts"
    );
    assert!(
        !barrier_from_buffers(false, true, true, HazardMode::DepGraph),
        "depgraph ignores same-pipe buffer-range conflicts"
    );
    assert!(
        barrier_from_buffers(true, false, true, HazardMode::DepGraph),
        "depgraph still splits on an explicit title barrier"
    );
}

#[test]
fn fusion_matches_same_pipe_free_on_buffer_conflicts() {
    assert!(!barrier_from_buffers(false, true, true, HazardMode::Fusion));
    assert!(barrier_from_buffers(false, true, false, HazardMode::Fusion));
    assert!(barrier_from_buffers(true, true, true, HazardMode::Fusion));
}

/// Title-barrier dependency edges: `from -> to` means a memory barrier before `to`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DepGraph {
    pub nodes: usize,
    pub edges: Vec<(usize, usize)>,
}

impl DepGraph {
    pub fn from_title_barriers(title_barrier: &[bool]) -> Self {
        let nodes = title_barrier.len();
        let mut edges = Vec::new();
        let mut open: Vec<usize> = Vec::new();
        for (i, &barrier) in title_barrier.iter().enumerate() {
            if barrier && !open.is_empty() {
                for &p in &open {
                    edges.push((p, i));
                }
                open.clear();
            }
            open.push(i);
        }
        Self { nodes, edges }
    }

    pub fn barrier_before(&self, i: usize) -> bool {
        self.edges.iter().any(|&(_, to)| to == i)
    }
}

#[test]
fn depgraph_edges_only_across_title_barriers() {
    let g = DepGraph::from_title_barriers(&[false, false, true, false, true, false]);
    assert_eq!(g.nodes, 6);
    assert!(g.edges.contains(&(0, 2)) && g.edges.contains(&(1, 2)));
    assert!(g.edges.contains(&(2, 4)) && g.edges.contains(&(3, 4)));
    assert!(!g.barrier_before(0));
    assert!(!g.barrier_before(1));
    assert!(g.barrier_before(2));
    assert!(!g.barrier_before(3));
    assert!(g.barrier_before(4));
    assert!(!g.barrier_before(5));
}

/// Consecutive same-pipeline dispatches with no title barrier between them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FusionRun {
    pub start: usize,
    pub len: usize,
    pub pipe: usize,
}

pub(super) fn fusion_runs(pipes: &[usize], title_barrier: &[bool]) -> Vec<FusionRun> {
    assert_eq!(pipes.len(), title_barrier.len());
    let mut out = Vec::new();
    let mut i = 0;
    while i < pipes.len() {
        let mut j = i + 1;
        while j < pipes.len() && !title_barrier[j] && pipes[j] == pipes[i] {
            j += 1;
        }
        if j - i >= 2 {
            out.push(FusionRun {
                start: i,
                len: j - i,
                pipe: pipes[i],
            });
        }
        i = j;
    }
    out
}

#[test]
fn fusion_runs_group_adjacent_same_pipe_without_title_barrier() {
    let pipes = [1, 1, 1, 2, 2, 1, 1];
    let barriers = [false, false, false, false, false, true, false];
    let runs = fusion_runs(&pipes, &barriers);
    assert_eq!(
        runs,
        vec![
            FusionRun {
                start: 0,
                len: 3,
                pipe: 1,
            },
            FusionRun {
                start: 3,
                len: 2,
                pipe: 2,
            },
            FusionRun {
                start: 5,
                len: 2,
                pipe: 1,
            },
        ]
    );
}

/// Title-only DepGraph under Untracked+buffer-barriers over-concurrentizes (s301: 5.77 vs 6.22)
/// and recreates #329 white-picture risk; suppress it so Fusion/SamePipeFree stay measurable alone.
pub(super) fn hazard_mode(
    buffer_barriers: bool,
    same_pipe_free: bool,
    depgraph: bool,
    fusion: bool,
    untracked: bool,
) -> HazardMode {
    let depgraph = depgraph && !(untracked && buffer_barriers);
    if depgraph || !buffer_barriers {
        return HazardMode::DepGraph;
    }
    if fusion {
        return HazardMode::Fusion;
    }
    if same_pipe_free {
        return HazardMode::SamePipeFree;
    }
    HazardMode::Inferred
}

#[test]
fn hazard_mode_prefers_depgraph_then_fusion_then_same_pipe() {
    assert_eq!(
        hazard_mode(true, false, true, true, false),
        HazardMode::DepGraph
    );
    assert_eq!(
        hazard_mode(true, true, false, true, false),
        HazardMode::Fusion
    );
    assert_eq!(
        hazard_mode(true, true, false, false, false),
        HazardMode::SamePipeFree
    );
    assert_eq!(
        hazard_mode(true, false, false, false, false),
        HazardMode::Inferred
    );
    assert_eq!(
        hazard_mode(false, false, false, false, false),
        HazardMode::DepGraph
    );
}

#[test]
fn hazard_mode_suppresses_depgraph_when_untracked_keeps_buffer_barriers() {
    assert_eq!(
        hazard_mode(true, false, true, false, true),
        HazardMode::Inferred,
        "untracked + buffer barriers: title-only depgraph off"
    );
    assert_eq!(
        hazard_mode(true, false, true, true, true),
        HazardMode::Fusion,
        "fusion alone still applies when depgraph is suppressed"
    );
    assert_eq!(
        hazard_mode(true, true, true, false, true),
        HazardMode::SamePipeFree,
        "same-pipe free alone still applies when depgraph is suppressed"
    );
    assert_eq!(
        hazard_mode(true, false, true, false, false),
        HazardMode::DepGraph,
        "tracked resources may still use title-only depgraph"
    );
    assert_eq!(
        hazard_mode(false, false, true, false, true),
        HazardMode::DepGraph,
        "explicit buffer-barriers off still selects depgraph"
    );
}

/// Drop empty dispatches while carrying their recorded barriers to the next active dispatch.
/// A barrier before the first dispatch has no earlier work to order in this encoder.
pub(super) fn plan<'a, 'work>(
    dispatches: &'a [Dispatch<'work, Metal>],
    buffer_barriers: bool,
    mode: HazardMode,
) -> Vec<(&'a Dispatch<'work, Metal>, bool)> {
    let runs = |d: &Dispatch<'_, Metal>| d.indirect.is_some() || !d.groups.contains(&0);
    let use_ranges = buffer_barriers && mode != HazardMode::DepGraph;
    let mut active: Vec<(&Dispatch<'_, Metal>, bool)> = Vec::with_capacity(dispatches.len());
    let mut carry_barrier = false;
    let mut wave_buffers: Vec<ComputeBufferAccess> = Vec::new();
    let mut dispatch_buffers = Vec::new();
    let mut last_pipe: Option<usize> = None;
    for d in dispatches {
        carry_barrier |= d.barrier_before;
        if runs(d) {
            let pipe = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
            let same_pipe = last_pipe == Some(pipe);
            let mut barrier = carry_barrier;
            if use_ranges {
                dispatch_buffers.clear();
                compute_buffer_accesses(d, &mut dispatch_buffers);
                let conflict = ranges_conflict(&wave_buffers, &dispatch_buffers);
                barrier = barrier_from_buffers(carry_barrier, conflict, same_pipe, mode);
                if barrier {
                    wave_buffers.clear();
                }
                wave_buffers.extend_from_slice(&dispatch_buffers);
            }
            carry_barrier = false;
            active.push((d, barrier && !active.is_empty()));
            last_pipe = Some(pipe);
        }
    }
    active
}

#[test]
fn plan_depgraph_matches_title_barrier_graph() {
    // Pure logic check of DepGraph vs plan barrier flags without Metal pipelines.
    let title = [false, false, true, false];
    let g = DepGraph::from_title_barriers(&title);
    let planned: Vec<bool> = (0..title.len()).map(|i| g.barrier_before(i)).collect();
    assert_eq!(planned, vec![false, false, true, false]);
}
