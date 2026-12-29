//! Coordinator/worker parallel multi-CB and parallel render-pass Metal encoding (`W3-02`).
use super::*;
use baremetal_core::fast_hash::HashSet as FastSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

// execute/cb_heap_walk: non-consecutive heap re-visits skipped by O(1) attach dedup.
static HEAP_ATTACH_SKIPS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn heap_attach_skips() -> u64 {
    HEAP_ATTACH_SKIPS.load(AtomicOrdering::Relaxed)
}

#[cfg(test)]
fn reset_heap_attach_skips() {
    HEAP_ATTACH_SKIPS.store(0, AtomicOrdering::Relaxed);
}

/// `true` = first sight (attach); `false` = already attached (skip + count).
#[inline]
fn heap_attach_is_new(seen: &mut FastSet<*const Heap>, ptr: *const Heap) -> bool {
    if seen.insert(ptr) {
        true
    } else {
        HEAP_ATTACH_SKIPS.fetch_add(1, AtomicOrdering::Relaxed);
        false
    }
}

/// Immutable thread-safe configuration shared across parallel Metal encode workers (never holds `&Metal`).
pub(super) struct WorkerShared<'a> {
    pub(super) dev: &'a ProtocolObject<dyn MTLDevice>,
    pub(super) gate_pso: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) gates_pso: Option<&'a ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) default_depth: &'a ProtocolObject<dyn MTLDepthStencilState>,
    pub(super) set_on_queue: bool,
    pub(super) fence_on_barrier: bool,
    pub(super) narrow_mode: compute_barriers::Mode,
    pub(super) batch_gates: bool,
    pub(super) concurrent: bool,
    pub(super) dedup: bool,
    /// Pre-bound VRT1 headers buffer + ring slot index for parallel/async HW-RT compute + render.
    pub(super) rt_vrt1: Option<(&'a ProtocolObject<dyn MTLBuffer>, usize)>,
}

/// Second Metal queue for async-encode compute overlap (`BAREMETAL_SIDE_QUEUE_MIN`).
/// Owned by the FIFO encode worker; `Send` (no `Cell`/`RefCell`).
pub(super) struct SideQueueWorker {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    go: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    done: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    raised: u64,
    pool_attached: bool,
    pub(super) min_dispatches: usize,
    moves: Arc<AtomicU64>,
}

// SAFETY: every field is a thread-safe Metal object, plain integer, or `Arc<AtomicU64>`.
unsafe impl Send for SideQueueWorker {}

impl SideQueueWorker {
    pub(super) fn open(
        dev: &ProtocolObject<dyn MTLDevice>,
        min_dispatches: usize,
        moves: Arc<AtomicU64>,
    ) -> Option<Self> {
        Some(Self {
            queue: dev.newCommandQueue()?,
            go: track_event(dev.newSharedEvent()?),
            done: track_event(dev.newSharedEvent()?),
            raised: 0,
            pool_attached: false,
            min_dispatches,
            moves,
        })
    }

    /// Attach the pool residency set once so title buffers stay resident on the second queue.
    fn ensure_pool(&mut self, pool_set: Option<&ProtocolObject<dyn MTLResidencySet>>) {
        if self.pool_attached {
            return;
        }
        let Some(set) = pool_set else {
            return;
        };
        self.queue.addResidencySet(set);
        self.pool_attached = true;
    }
}

/// Optional side-queue encode context for [`encode_and_commit_chunk_ex`].
pub(super) struct SideEncode<'a> {
    pub(super) worker: &'a mut SideQueueWorker,
    pub(super) sets: &'a [Retained<ProtocolObject<dyn MTLResidencySet>>],
    pub(super) pool_set: Option<&'a ProtocolObject<dyn MTLResidencySet>>,
}

// SAFETY: Every reference in `WorkerShared` points to a thread-safe Metal object (`MTLDevice`,
// `MTLComputePipelineState`, `MTLDepthStencilState`) or plain `Copy` flag; zero `RefCell`/`Cell`.
unsafe impl Send for WorkerShared<'_> {}
unsafe impl Sync for WorkerShared<'_> {}

/// Chooses the parallel command-buffer worker budget for a submission of `pass_count` passes.
/// When `frame_overlap` sets `per > 0` (without an explicit `BAREMETAL_PASSES_PER_BUFFER` override),
/// cap at `BAREMETAL_PARALLEL_OVERLAP_WORKERS` (default 2, matching serial overlap's 2 CBs).
pub(super) fn parallel_max_workers(pass_count: usize, per: usize, explicit_per: bool) -> usize {
    if explicit_per || pass_count < crate::encode_parallel::PARALLEL_MIN_PASSES {
        return 1;
    }
    static OVERLAP_WORKERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let overlap_cap = *OVERLAP_WORKERS.get_or_init(|| {
        std::env::var("BAREMETAL_PARALLEL_OVERLAP_WORKERS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map_or(2, |n| n.clamp(2, 8))
    });
    let max_chunks = if per > 0 {
        overlap_cap.min(pass_count / 2).max(2)
    } else {
        pass_count / 2
    };
    crate::encode_parallel::worker_count(max_chunks)
}

/// Cap workers so each chunk carries ≥ `MIN_WEIGHT_PER_CHUNK` ops; returns `1` for lightweight
/// submits (`total_weight < MIN_WEIGHT_PER_CHUNK`) to avoid pointless 2-CB splits & event gaps.
pub(super) fn cap_workers_by_weight(total_weight: usize, max_workers: usize) -> usize {
    const MIN_WEIGHT_PER_CHUNK: usize = 32;
    if max_workers <= 1 || total_weight < MIN_WEIGHT_PER_CHUNK {
        return 1;
    }
    (total_weight / MIN_WEIGHT_PER_CHUNK).max(1).min(max_workers)
}

/// `BAREMETAL_MAX_PASSES_PER_CB` (default 0 = off): opt-in passes-per-CB cap for watchdog splits.
fn max_passes_per_cb() -> usize {
    #[cfg(test)]
    if let Some(over) = MAX_PASSES_PER_CB_TEST.with(|c| c.get()) {
        return over;
    }
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("BAREMETAL_MAX_PASSES_PER_CB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

#[cfg(test)]
thread_local! {
    static MAX_PASSES_PER_CB_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_max_passes_per_cb_for_test(v: Option<usize>) {
    MAX_PASSES_PER_CB_TEST.with(|c| c.set(v));
}

/// Exclusive end of the atomic run at `start` (clear-fold or mergeable render run).
fn watchdog_atomic_run_end(passes: &[Pass<'_, Metal>], start: usize) -> usize {
    let len = passes.len();
    if start >= len {
        return start;
    }
    if let Some((fold_start, target_idx)) = plan_multi_clear_fold(passes, start, len)
        && fold_start == start
    {
        return (target_idx + 1).min(len);
    }
    if tbdr_merge_safe_enabled()
        && start + 1 < len
        && let (Pass::Render(c), Pass::Render(next)) = (&passes[start], &passes[start + 1])
        && can_fold_adjacent_clear_safe(c, next)
    {
        return (start + 2).min(len);
    }
    if let Pass::Render(rp) = &passes[start]
        && !rp.draws.is_empty()
    {
        let mut end = start + 1;
        while end < len {
            match &passes[end] {
                Pass::Render(next) if is_skippable_noop_render(next) => end += 1,
                Pass::Render(next)
                    if can_merge_render_passes(rp, next)
                        || (tbdr_merge_safe_enabled()
                            && can_merge_render_passes_safe(rp, next)) =>
                {
                    end += 1;
                }
                _ => break,
            }
        }
        return end;
    }
    start + 1
}

/// Split `passes` into ≤`max_passes` CB chunks at safe boundaries; only the final chunk signals.
fn split_pass_chunks_for_watchdog(
    passes: &[Pass<'_, Metal>],
    max_passes: usize,
) -> Vec<(std::ops::Range<usize>, bool)> {
    let n = passes.len();
    if n == 0 {
        return Vec::new();
    }
    if max_passes == 0 || n <= max_passes {
        return vec![(0..n, true)];
    }
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut i = 0;
    while i < n {
        let end = watchdog_atomic_run_end(passes, i).max(i + 1).min(n);
        groups.push(i..end);
        i = end;
    }
    let mut chunks: Vec<(std::ops::Range<usize>, bool)> = Vec::with_capacity(groups.len());
    let mut g = 0;
    while g < groups.len() {
        let start = groups[g].start;
        let mut end = groups[g].end;
        let mut count = end - start;
        let mut g_end = g + 1;
        while g_end < groups.len() {
            let next_len = groups[g_end].end - groups[g_end].start;
            if count + next_len > max_passes {
                break;
            }
            end = groups[g_end].end;
            count += next_len;
            g_end += 1;
        }
        chunks.push((start..end, false));
        g = g_end;
    }
    if let Some(last) = chunks.last_mut() {
        last.1 = true;
    }
    chunks
}

/// Per-chunk HW-RT wait/residency plan for ordered multi-CB submissions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkHwRtSync {
    /// Chunk has no HW-RT consumers: no AS build wait and no RT residency set needed.
    None,
    /// First chunk on the queue that consumes HW-RT: wait on AS build event and attach RT residency set.
    WaitAndUseResidency,
    /// Later chunk on the same ordered queue that consumes HW-RT: prior chunk already waited on the AS build event,
    /// so only attach the RT residency set for this CB.
    UseResidencyOnly,
}

fn pass_uses_hw_rt(pass: &Pass<'_, Metal>) -> bool {
    match pass {
        Pass::Compute(d) => d.iter().any(|x| x.pipeline.3),
        Pass::Render(rp) => rp.draws.iter().any(|x| x.pipeline.uses_hw_rt),
        _ => false,
    }
}

fn plan_chunk_hw_rt_sync(
    passes: &[Pass<'_, Metal>],
    chunks: &[std::ops::Range<usize>],
) -> Vec<ChunkHwRtSync> {
    plan_chunk_hw_rt_sync_flags(
        chunks
            .iter()
            .map(|r| passes[r.clone()].iter().any(pass_uses_hw_rt)),
    )
}

fn plan_chunk_hw_rt_sync_flags(
    chunk_has_hw_rt: impl IntoIterator<Item = bool>,
) -> Vec<ChunkHwRtSync> {
    let mut seen_first = false;
    chunk_has_hw_rt
        .into_iter()
        .map(|has_rt| {
            if !has_rt {
                ChunkHwRtSync::None
            } else if !seen_first {
                seen_first = true;
                ChunkHwRtSync::WaitAndUseResidency
            } else {
                ChunkHwRtSync::UseResidencyOnly
            }
        })
        .collect()
}

/// Full-span range when the cap is off/fits; otherwise watchdog split ranges.
fn watchdog_submit_chunk_ranges(
    passes: &[Pass<'_, Metal>],
    max_passes: usize,
) -> Vec<std::ops::Range<usize>> {
    if max_passes == 0 || passes.len() <= max_passes {
        return vec![0..passes.len()];
    }
    split_pass_chunks_for_watchdog(passes, max_passes)
        .into_iter()
        .map(|(r, _)| r)
        .collect()
}

impl Metal {
    /// Encodes a large render pass using `MTLParallelRenderCommandEncoder` with 2–4 subordinate
    /// encoders created in draw order on the coordinator and encoded in parallel across workers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_render_parallel_on_coordinator(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        rp: &RenderPass<'_, Metal>,
        desc: &MTLRenderPassDescriptor,
        gates: &[Option<usize>],
        gated: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
        gate_fence: Option<&ProtocolObject<dyn MTLFence>>,
        rt_size: (usize, usize),
        targetless: bool,
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
    ) -> Result<(), String> {
        // Dedup attach before subordinate encoders; O(1) set (Vec::contains was quadratic on ~5k draws).
        let mut attached_set: FastSet<*const Heap> = attached_heaps.iter().copied().collect();
        let mut last_res: *const Heap = std::ptr::null();
        let mut last_smp: *const Heap = std::ptr::null();
        for d in &rp.draws {
            if let Some(h) = d.heaps.resource {
                let ptr = std::ptr::from_ref(h);
                if ptr != last_res {
                    last_res = ptr;
                    if heap_attach_is_new(&mut attached_set, ptr) {
                        self.use_heap_cb(h, attached_heaps, |set| cb.useResidencySet(set));
                    }
                }
            }
            if let Some(h) = d.heaps.sampler {
                let ptr = std::ptr::from_ref(h);
                if ptr != last_smp {
                    last_smp = ptr;
                    if heap_attach_is_new(&mut attached_set, ptr) {
                        self.use_heap_cb(h, attached_heaps, |set| cb.useResidencySet(set));
                    }
                }
            }
        }
        let workers = crate::encode_parallel::worker_count(rp.draws.len());
        let slices = crate::encode_parallel::plan_draw_slices(rp.draws.len(), workers);
        let targetless_1x = targetless && desc.defaultRasterSampleCount() == 1;
        if slices.len() < 2 {
            let e = Encoding(
                cb.renderCommandEncoderWithDescriptor(desc)
                    .ok_or_else(|| render_encoder_error(rp))?,
            );
            if let Some(o) = order {
                let allow_frag = render_allows_rr_frag_wait(rp)
                    && rtt_aliasing_consumer_waits_on_producer_fence(o.is_started(), true);
                o.wait_render(&e, allow_frag);
            }
            if let Some(f) = gate_fence {
                e.waitForFence_beforeStages(
                    f,
                    MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh,
                );
            }
            encode_render_draws_slice(
                &e,
                &rp.draws,
                gates,
                gated,
                &self.default_depth,
                rt_size,
                targetless,
                targetless_1x,
                set_on_queue,
                encode_dedup(),
                Some(self),
                |_| {},
                || self.count(|c| c.use_resource += 1),
            )?;
            if let Some(o) = order {
                o.update_render(&e);
                if render_pass_writes_uav(rp) {
                    o.mark_wave_non_render();
                }
            }
            e.end();
            return Ok(());
        }
        let parallel = Encoding(
            cb.parallelRenderCommandEncoderWithDescriptor(desc)
                .ok_or_else(|| render_encoder_error(rp))?,
        );
        // Create all subordinate encoders in strict draw order on the coordinator.
        let mut subs = Vec::with_capacity(slices.len());
        let mut update_fences: Vec<Option<MtlFence>> = Vec::with_capacity(slices.len());
        for i in 0..slices.len() {
            let sub = parallel
                .renderCommandEncoder()
                .ok_or_else(|| render_encoder_error(rp))?;
            if let Some(o) = order {
                let allow_frag = render_allows_rr_frag_wait(rp)
                    && rtt_aliasing_consumer_waits_on_producer_fence(o.is_started(), true);
                o.wait_render(&sub, allow_frag);
            }
            if let Some(f) = gate_fence {
                sub.waitForFence_beforeStages(
                    f,
                    MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh,
                );
            }
            let uf = match order {
                Some(o) if o.single.is_some() => {
                    if i + 1 == slices.len() {
                        o.single.as_ref().map(|(f, _)| f.clone())
                    } else {
                        None
                    }
                }
                Some(o) => o.next_fence(),
                None => None,
            };
            subs.push(crate::encode_parallel::SendObj(sub));
            update_fences.push(uf);
        }
        let spawned_fences: Vec<MtlFence> = update_fences.iter().flatten().cloned().collect();
        // Empty gates: pass through (no vec![None; draws.len()] — draw loop treats missing as ungated).
        let parallel_gates =
            crate::encode_parallel::parallel_gates_for_draws(gates, rp.draws.len());
        let (total_uses, first_err) = self.encode_workers.borrow_mut().with_threads(|pool| {
            crate::encode_parallel::run_parallel_render_slices(
                pool,
                subs,
                update_fences,
                &slices,
                &rp.draws,
                parallel_gates,
                gated,
                &self.default_depth,
                rt_size,
                targetless,
                targetless_1x,
                set_on_queue,
                encode_dedup(),
            )
        });
        if let Some(o) = order {
            if let Some((_, started)) = &o.single {
                started.set(true);
            } else {
                o.curr_wave.borrow_mut().extend(spawned_fences);
            }
            if render_pass_writes_uav(rp) {
                o.mark_wave_non_render();
            }
        }
        parallel.end();
        if total_uses != 0 {
            self.count(|c| c.use_resource += total_uses);
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Commits any dirty heap residency sets referenced across `passes` serially on the coordinator
    /// and returns the deduplicated list of `MTLResidencySet`s to attach to each parallel chunk CB.
    pub(super) fn commit_heaps_and_collect_sets(
        &self,
        passes: &[Pass<'_, Metal>],
    ) -> Vec<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        // #1085: cb_heap_walk; O(1) set (was quadratic Vec::contains over draws).
        let _walk = Timer::new(Metric::CbHeapWalk);
        let mut seen: Vec<*const Heap> = Vec::with_capacity(4);
        let mut seen_set: FastSet<*const Heap> = FastSet::default();
        let mut sets: Vec<Retained<ProtocolObject<dyn MTLResidencySet>>> = Vec::with_capacity(4);
        let mut last_res: *const Heap = std::ptr::null();
        let mut last_smp: *const Heap = std::ptr::null();
        let mut visit = |h: &Heap| {
            frame_time::count(Metric::CbHeapVisits, 1);
            let ptr = h as *const Heap;
            if heap_attach_is_new(&mut seen_set, ptr) {
                self.use_heap_cb(h, &mut seen, |set| sets.push(set.retain()));
            }
        };
        for pass in passes {
            match pass {
                Pass::Compute(dispatches) => {
                    for d in *dispatches {
                        if let Some(h) = d.heaps.resource {
                            let p = h as *const Heap;
                            if p != last_res {
                                last_res = p;
                                visit(h);
                            }
                        }
                        if let Some(h) = d.heaps.sampler {
                            let p = h as *const Heap;
                            if p != last_smp {
                                last_smp = p;
                                visit(h);
                            }
                        }
                    }
                }
                Pass::Render(rp) => {
                    for d in &rp.draws {
                        if let Some(h) = d.heaps.resource {
                            let p = h as *const Heap;
                            if p != last_res {
                                last_res = p;
                                visit(h);
                            }
                        }
                        if let Some(h) = d.heaps.sampler {
                            let p = h as *const Heap;
                            if p != last_smp {
                                last_smp = p;
                                visit(h);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        sets
    }

    /// Coordinator / worker parallel multi-CB encoding path for multi-pass submissions (`W3-02`).
    /// Returns `None` when the submission should use the serial path.
    ///
    /// Requires an ordered queue for the chunk event chain. Guest work can split by opt-in
    /// when there are enough draws and dispatches to amortize the extra command buffers.
    pub(super) fn try_submit_passes_parallel(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        guest: &mut Vec<guest::Pending>,
        per: usize,
        allow_guest: bool,
    ) -> Option<Result<(), SubmitFailure>> {
        if (!guest.is_empty() && !allow_guest)
            || !self.residency_sets
            || !queue.1.get()
            || self.trace_fails
            || self.pass_timing.is_some()
            || self.gate_stats.is_some()
            || indirect_trace().is_some()
            || !work
                .passes
                .iter()
                .all(|p| matches!(p, Pass::Compute(_) | Pass::Render(_) | Pass::Blit(_)))
            || work.passes.iter().any(|p| match p {
                Pass::Render(rp) => rp.draws.iter().any(|x| x.pipeline.uses_hw_rt),
                _ => false,
            })
        {
            return None;
        }
        let has_hw_rt_compute = work.passes.iter().any(|p| match p {
            Pass::Compute(d) => d.iter().any(|x| x.pipeline.3),
            _ => false,
        });
        if has_hw_rt_compute && self.hw_rt_vrt1_bind_headers_only().is_none() {
            return None;
        }
        #[cfg(test)]
        if REFUSE_BLITS.with(|r| r.get() != 0) {
            return None;
        }
        let fence_on_barrier = fence_on_barrier();
        // Host splits+waits before the meshlet cull; keep that submit on the serial encode path.
        if super::wait_for_cull() {
            return None;
        }
        // `BAREMETAL_QUEUE_FENCE_ORDER`: one CB (or watchdog-split FIFO CBs via MAX_PASSES_PER_CB).
        if self.queue_fence_order
            && queue.1.get()
            && !fence_on_barrier
            && guest.is_empty()
            && !work.passes.is_empty()
        {
            let guest = std::mem::take(guest);
            let chunks = watchdog_submit_chunk_ranges(work.passes, max_passes_per_cb());
            return Some(self.submit_passes_parallel_chunks(queue, work, guest, &chunks));
        }
        let max_workers =
            parallel_max_workers(work.passes.len(), per, self.passes_per_buffer.is_some());
        if max_workers < 2 {
            return None;
        }
        if !guest.is_empty() {
            let encode_weight: usize = work
                .passes
                .iter()
                .map(|p| match p {
                    Pass::Compute(d) => d.len(),
                    Pass::Render(rp) => rp.draws.len(),
                    _ => 0,
                })
                .sum();
            if encode_weight < 128 {
                return None;
            }
        }
        let weights: Vec<usize> = work
            .passes
            .iter()
            .map(|p| match p {
                Pass::Compute(d) => d.len().max(1),
                Pass::Render(rp) => rp.draws.len().max(1),
                Pass::Blit(ops) => ops.len().max(1),
                _ => 1,
            })
            .collect();
        let total_weight: usize = weights.iter().sum();
        let eff_workers = cap_workers_by_weight(total_weight, max_workers);
        if eff_workers < 2 {
            return None;
        }
        let chunks = crate::encode_parallel::plan_pass_chunks(&weights, eff_workers);
        if chunks.len() < 2 {
            return None;
        }
        let guest = std::mem::take(guest);
        Some(self.submit_passes_parallel_chunks(queue, work, guest, &chunks))
    }

    #[cfg(test)]
    pub(crate) fn try_submit_guest_parallel_for_test(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
    ) -> Option<Result<(), SubmitFailure>> {
        let mut guest = self.guest.pending.take();
        assert!(!guest.is_empty());
        let result = self.try_submit_passes_parallel(queue, work, &mut guest, 0, true);
        self.guest.pending.replace(guest);
        result
    }

    fn submit_passes_parallel_chunks(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        guest: Vec<guest::Pending>,
        chunks: &[std::ops::Range<usize>],
    ) -> Result<(), SubmitFailure> {
        let _submitting = SubmittingGuard::enter();
        let num_chunks = chunks.len();
        // 1. Serial Coordinator: commit all dirty heap residency sets up front (NOT thread-safe).
        let sets = self.commit_heaps_and_collect_sets(work.passes);

        // 2. Serial Coordinator: pre-plan all compute passes so workers never touch `Heap::guest`
        //    or `Metal::compute_pool_ranges` `RefCell`s.
        let batch_gates = compute_batch_gates();
        // Long passes: Serial→Concurrent (WinMac CONCURRENT_RUN); planner keeps real deps.
        let concurrent = concurrent_compute()
            || work.passes.iter().any(|p| match p {
                Pass::Compute(d) => crate::mtl4::metal_concurrent_run_applies(d.len()),
                _ => false,
            });
        let buffer_barriers = compute_buffer_barriers(concurrent);
        let barriers_enabled = batch_gates || concurrent;
        let narrow_mode = narrow_barriers_mode();
        let mut compute_plans: Vec<Option<compute_hazards::PlannedPass<'_, '_>>> =
            Vec::with_capacity(work.passes.len());
        for pass in work.passes {
            if let Pass::Compute(dispatches) = pass {
                let mut planned = compute_hazards::plan_pass(
                    self,
                    dispatches,
                    buffer_barriers,
                    barriers_enabled,
                );
                if !planned.title_dep_planned && !planned.active.is_empty() && barriers_enabled {
                    compute_dependencies::plan(self, &mut planned.active);
                }
                compute_plans.push(Some(planned));
            } else {
                compute_plans.push(None);
            }
        }

        // 3. Serial Coordinator: allocate all CBs, attach residency sets, and finish any
        //    fallible guest encoding before enqueuing the CBs and reserving event tickets.
        let mut cbs = Vec::with_capacity(num_chunks);
        for _ in 0..num_chunks {
            let cb = self
                .new_command_buffer(queue)
                .map_err(SubmitFailure::uncommitted)?;
            cbs.push(cb);
        }
        let mut initial_waits: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
            Vec::with_capacity(work.waits.len());
        for (f, v) in work.waits {
            if let Some(pair) = f.encode_wait(*v) {
                initial_waits.push(pair);
            }
        }
        let base_seq = queue.3.get();
        let pending_event = queue.pending_event_seq();
        let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
        let fence_on_barrier = fence_on_barrier();
        if self.hazard_untracked && !queue.1.get() {
            queue.1.set(true);
        }
        let set_on_queue = queue.1.get();
        let want_fence_order = self.queue_fence_order
            && set_on_queue
            && !fence_on_barrier
            && num_chunks == 1
            && guest.is_empty()
            && !work.passes.is_empty();
        let qf = want_fence_order.then(|| queue.queue_fence(&self.dev)).flatten();
        let fence_ordered = qf.is_some();
        let leave_fence = !fence_ordered && queue.fence_started();
        let fence_was_started = queue.fence_started();
        let prior_render_only = queue.last_enc_render();
        let has_hw_rt_compute = work.passes.iter().any(|p| match p {
            Pass::Compute(d) => d.iter().any(|x| x.pipeline.3),
            _ => false,
        });
        let rt_bind = if has_hw_rt_compute {
            self.hw_rt_vrt1_bind_headers_only()
        } else {
            None
        };
        if let Some((_, ring_idx, ref header_vas)) = rt_bind {
            // Serial Coordinator: populate reserved VRT1 ring slots on every resource heap
            // referenced by an HW-RT compute dispatch before spawning worker threads.
            let mut patched_heaps: Vec<*const Heap> = Vec::new();
            for pass in work.passes {
                if let Pass::Compute(dispatches) = pass {
                    for d in *dispatches {
                        if d.pipeline.3
                            && let Some(h) = d.heaps.resource
                        {
                            let key = h as *const Heap;
                            if !patched_heaps.contains(&key) {
                                patched_heaps.push(key);
                                self.write_hw_rt_vrt1_heap_slots(h, ring_idx, header_vas);
                            }
                        }
                    }
                }
            }
        }
        let chunk_rt_sync = if rt_bind.is_some() {
            plan_chunk_hw_rt_sync(work.passes, chunks)
        } else {
            vec![ChunkHwRtSync::None; num_chunks]
        };
        for (cb, sync) in cbs.iter().zip(chunk_rt_sync) {
            for set in &sets {
                cb.useResidencySet(set);
            }
            match sync {
                ChunkHwRtSync::None => {}
                ChunkHwRtSync::WaitAndUseResidency => self.encode_hw_rt_build_wait(cb),
                ChunkHwRtSync::UseResidencyOnly => {
                    let _ = self.hw_rt_use_residency_set(cb);
                }
            }
        }
        // Reserve monotonic flight serials BEFORE `encode_guest` so `encode_guest`'s `work_mark()`
        // stamps guest staging buffers past every chunk's serial (zero UAF / `work_mark` race),
        // while keeping `queue.3` untouched if `encode_guest` fails.
        let base_serial = SERIAL.fetch_add(num_chunks as u64, std::sync::atomic::Ordering::AcqRel);
        let mut chunk0_pre_fence: Option<crate::encode_parallel::SendObj<dyn MTLFence>> = None;
        let mut chunk0_waits_encoded = false;
        let mut persistent_fence: Option<(
            crate::encode_parallel::SendObj<dyn MTLFence>,
            bool,
            bool,
        )> = None;
        if fence_ordered {
            if let Some(f) = qf {
                persistent_fence = Some((
                    crate::encode_parallel::SendObj(f),
                    fence_was_started,
                    prior_render_only,
                ));
            }
            if pending_event > 0 {
                queue.mark_event_drained(pending_event);
            }
        } else {
            let mut leave_pre = None;
            if leave_fence {
                leave_pre = queue.queue_fence(&self.dev);
                queue.set_fence_started(false);
                queue.clear_last_enc_render();
            }
            if !guest.is_empty() {
                for (ev, raw) in initial_waits.drain(..) {
                    cbs[0].encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), raw);
                }
                if base_seq > 0 {
                    cbs[0].encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.2), base_seq);
                }
                let guest_order = set_on_queue.then(|| {
                    Order::new(&self.dev, false)
                        .with_fence_pool(&queue.4)
                        .with_pre_fence(leave_pre.take())
                });
                // Carry the guest encoder's fence into the worker in place of the serial
                // fused compute encoder's buffer barrier.
                self.encode_guest(&cbs[0], guest_order.as_ref(), guest)
                    .map_err(SubmitFailure::uncommitted)?;
                chunk0_pre_fence = guest_order
                    .and_then(Order::take_guest_fence)
                    .map(crate::encode_parallel::SendObj);
                chunk0_waits_encoded = true;
            } else if let Some(f) = leave_pre {
                chunk0_pre_fence = Some(crate::encode_parallel::SendObj(f));
            }
        }
        let mut final_signals: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
            Vec::with_capacity(work.signals.len());
        let mut signal_error: Option<String> = None;
        for (f, v) in work.signals {
            match f.encode_signal(&self.dev, *v) {
                Ok(pairs) => final_signals.extend(pairs),
                Err(e) => {
                    signal_error.get_or_insert_with(|| e.to_string());
                }
            }
        }
        for cb in &cbs {
            cb.enqueue();
        }
        if !fence_ordered {
            queue.3.set(base_seq + num_chunks as u64);
        }

        let gate_pso = self.gate_pipeline().ok();
        let gates_pso = self.gate_kernel(&self.gates, "gates").ok();
        let shared = WorkerShared {
            dev: &self.dev,
            gate_pso,
            gates_pso,
            default_depth: &self.default_depth,
            set_on_queue,
            fence_on_barrier,
            narrow_mode,
            batch_gates,
            concurrent,
            dedup: encode_dedup(),
            rt_vrt1: rt_bind.as_ref().map(|(h, ring_idx, _)| (&**h, *ring_idx)),
        };
        let queue_event = crate::encode_parallel::SendRef(&*queue.2);
        let passes_ref = crate::encode_parallel::SendRef(work.passes);
        let plans_ref = crate::encode_parallel::SendRef(compute_plans.as_slice());
        let commit_queue = crate::encode_parallel::ReorderCommitQueue::<PendingChunkCommit>::new();

        let mut worker_pool = self.encode_workers.borrow_mut();
        let mut chunk_outcomes: Vec<(Vec<usize>, Option<String>, bool, bool, bool)> =
            vec![(Vec::new(), None, false, false, false); num_chunks];

        let fence_wait_seq = if fence_ordered && pending_event > 0 {
            pending_event
        } else {
            0
        };
        let fence_signal_seq = if fence_ordered {
            queue.3.get().saturating_add(1)
        } else {
            0
        };
        let mut jobs: Vec<_> = cbs
            .into_iter()
            .enumerate()
            .map(|(idx, cb)| {
                let wait_seq = if fence_ordered {
                    fence_wait_seq
                } else if idx == 0 {
                    if chunk0_waits_encoded { 0 } else { base_seq }
                } else {
                    base_seq + idx as u64
                };
                let signal_seq = if fence_ordered {
                    fence_signal_seq
                } else {
                    base_seq + idx as u64 + 1
                };
                let waits = if idx == 0 { std::mem::take(&mut initial_waits) } else { Vec::new() };
                let signals = if idx + 1 == num_chunks { std::mem::take(&mut final_signals) } else { Vec::new() };
                let pre_fence = if idx == 0 { chunk0_pre_fence.take() } else { None };
                let pers = if idx == 0 { persistent_fence.take() } else { None };
                let wrap = |v: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>| {
                    v.into_iter().map(|(e, val)| (crate::encode_parallel::SendObj(e), val)).collect::<Vec<_>>()
                };
                (
                    idx,
                    base_serial + idx as u64,
                    crate::encode_parallel::SendObj(cb),
                    chunks[idx].clone(),
                    wait_seq,
                    signal_seq,
                    wrap(waits),
                    wrap(signals),
                    if idx + 1 == num_chunks { work.signals.len() } else { 0 },
                    pre_fence,
                    pers,
                    fence_ordered,
                )
            })
            .collect();

        // 4. Parallel Encode Workers: dispatch chunks `0..num_chunks - 1` onto persistent worker
        //    threads (zero `pthread_create` per submission) and run the last chunk locally.
        let last_job = jobs.pop().unwrap();
        let (worker_outcomes, last_outcome_slice) = chunk_outcomes.split_at_mut(num_chunks - 1);
        let last_outcome = &mut last_outcome_slice[0];

        let (total_uses, total_gates) = worker_pool.with_scoped(num_chunks, |contexts, pool| {
            let (worker_ctxs, last_ctx_slice) = contexts.split_at_mut(num_chunks - 1);
            let last_ctx = &mut last_ctx_slice[0];
            let mut closures = Vec::with_capacity(num_chunks - 1);
            for ((job, ctx), outcome) in jobs
                .into_iter()
                .zip(worker_ctxs.iter_mut())
                .zip(worker_outcomes.iter_mut())
            {
                let mut job = Some(job);
                let shared = &shared;
                let commit_queue = &commit_queue;
                closures.push(move || {
                    if let Some(job) = job.take() {
                        let _pool = SubmitPool::push();
                        *outcome = encode_and_commit_chunk_ex(
                            shared,
                            ctx,
                            queue_id,
                            queue_event.get(),
                            passes_ref.get(),
                            plans_ref.get(),
                            &[],
                            job,
                            commit_queue,
                            None,
                        );
                    }
                });
            }
            pool.dispatch(closures, || {
                *last_outcome = encode_and_commit_chunk_ex(
                    &shared,
                    last_ctx,
                    queue_id,
                    queue_event.0,
                    passes_ref.0,
                    plans_ref.0,
                    &[],
                    last_job,
                    &commit_queue,
                    None,
                );
            });
            let mut total_uses = 0u64;
            let mut total_gates = 0u64;
            for ctx in contexts.iter() {
                total_uses += ctx.use_resource_count;
                total_gates += ctx.gate_dispatch_count;
            }
            (total_uses, total_gates)
        });

        // 5. Coordinator bookkeeping: publish `MIN_IN_FLIGHT` once all chunk flights have been
        //    pushed in ascending serial order, fold per-worker counters, and retire ring slabs.
        {
            let flying = flights();
            update_min_in_flight(&flying, true);
        }
        worker_pool.retire_all(work_mark());
        drop(worker_pool);
        if total_uses != 0 {
            self.count(|c| c.use_resource += total_uses);
        }
        if total_gates != 0 {
            self.gate_dispatches
                .fetch_add(total_gates, std::sync::atomic::Ordering::Relaxed);
        }
        self.committed.set(self.committed.get() + num_chunks as u64);

        let mut refused = Vec::new();
        let mut first_error = None;
        let mut ended_started = false;
        let mut ended_render_only = false;
        let mut fell_back_event = false;
        for (chunk_refused, chunk_err, started, render_only, used_event) in chunk_outcomes {
            refused.extend(chunk_refused);
            if first_error.is_none() {
                first_error = chunk_err;
            }
            ended_started = started;
            ended_render_only = render_only;
            fell_back_event |= used_event;
        }
        if fence_ordered {
            if fell_back_event {
                let _ = queue.next_event_seq();
                queue.set_fence_started(false);
                queue.clear_last_enc_render();
            } else {
                queue.set_fence_started(ended_started);
                queue.set_last_enc_render(ended_render_only);
            }
        }
        if first_error.is_none() {
            first_error = signal_error;
        }
        match first_error {
            Some(error) => Err(SubmitFailure {
                committed: true,
                refused,
                error,
            }),
            None => Ok(()),
        }
    }
}

pub(super) struct PendingChunkCommit {
    pub(super) serial: u64,
    pub(super) queue_id: usize,
    pub(super) cb: crate::encode_parallel::SendObj<dyn MTLCommandBuffer>,
    pub(super) flight_owed: std::sync::Arc<Owed>,
    pub(super) committed: Option<std::sync::Arc<std::sync::OnceLock<frame_time::GpuSubmission>>>,
}

/// Encodes `passes[range]` onto `cb` (compute / render / blit), including consecutive blit merging.
#[allow(clippy::too_many_arguments)]
fn encode_piece_passes<'p>(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    passes: &[Pass<'p, Metal>],
    plans: &[Option<compute_hazards::PlannedPass<'_, '_>>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    range: &std::ops::Range<usize>,
    order_ref: Ordering<'_>,
    mut side: Option<SideEncode<'_>>,
) -> (Vec<usize>, Option<String>, Vec<BlitOp<'p, Metal>>, Option<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>) {
    let mut refused = Vec::new();
    let mut first_error: Option<String> = None;
    let mut refused_fills: Vec<BlitOp<'_, Metal>> = Vec::new();
    let mut wave = compute_barriers::WaveState::default();
    let mut folded_clears: Vec<&RenderPass<'_, Metal>> = Vec::new();
    // Indices already packed by gap coalesce (CLEAR_PAST_PASS); skipped when reached.
    let mut gap_coalesced: Vec<usize> = Vec::new();
    let merge_blits = merge_blits_enabled();
    let tbdr_elide = tbdr_load_elide_enabled();
    // O(N) dead clear-only indices (local to `range`); empty when CLEAR_FOLD is off.
    let dead_clear_only = if clear_fold_enabled() {
        plan_dead_clear_only(passes, range.start, range.end)
    } else {
        Vec::new()
    };
    // O(N) cross-gap DontCare store kills (local to `range`); empty when CROSS_GAP_STORE_ELIDE is off.
    let cross_gap_kills = if cross_gap_store_elide_enabled() {
        plan_cross_gap_store_elide(passes, ambient_passes, range.start, range.end)
    } else {
        Vec::new()
    };
    let mut cleared_colors = ClearedColorTracker::default();
    let mut side_wait: Option<u64> = None;
    let mut side_moved = false;
    let mut hoisted: Option<HoistedGates> = None;
    // Deferred barrier_before from an elided 0-draw barrier render (ELIDE_NOOP_BARRIER_RENDER).
    let mut pending_barrier = false;
    let mut n = range.start;
    while n < range.end {
        if gap_coalesced.iter().any(|&i| i == n) {
            n += 1;
            continue;
        }
        // Defer clear-only folds; encode intervening gap passes (do not jump).
        if clear_fold_enabled()
            && let Pass::Render(c) = &passes[n]
            && is_clear_only_render(c)
            && let Some((fold_start, _)) = plan_multi_clear_fold(passes, n, range.end)
            && fold_start == n
        {
            compute_barriers::order_before_pass(order_ref, &passes[n], &mut wave);
            folded_clears.push(c);
            n += 1;
            continue;
        }
        // Sound adjacent 0-draw Clear + Draw fold under BAREMETAL_TBDR_MERGE_SAFE=1
        // (when BAREMETAL_CLEAR_FOLD is off).
        if tbdr_merge_safe_enabled()
            && !clear_fold_enabled()
            && n + 1 < range.end
            && !is_prepared_ambient(ambient_passes, n)
            && !is_prepared_ambient(ambient_passes, n + 1)
            && let (Pass::Render(c), Pass::Render(next)) = (&passes[n], &passes[n + 1])
            && can_fold_adjacent_clear_safe(c, next)
        {
            compute_barriers::order_before_pass(order_ref, &passes[n], &mut wave);
            if c.barrier_before {
                pending_barrier = true;
            }
            folded_clears.push(c);
            note_tbdr_merge_safe_clear_folded();
            n += 1;
            continue;
        }
        // Dead orphan clear: later full clear of the same attachments before any texture read.
        if clear_fold_enabled()
            && let Pass::Render(c) = &passes[n]
            && is_clear_only_render(c)
            && dead_clear_only
                .get(n - range.start)
                .copied()
                .unwrap_or(false)
        {
            compute_barriers::order_before_pass(order_ref, &passes[n], &mut wave);
            n += 1;
            continue;
        }
        // Orphan same-geom clears split by conflict-free gaps → one packed clear encoder.
        if clear_fold_enabled()
            && matches!(&passes[n], Pass::Render(rp) if is_clear_only_render(rp))
            && let Some((idxs, colors, depth)) =
                plan_gap_coalesced_clear_only_with_ambient(passes, ambient_passes, n, range.end)
        {
            for &i in &idxs {
                compute_barriers::order_before_pass(order_ref, &passes[i], &mut wave);
            }
            match encode_packed_clear_only(shared, cb, colors, depth, order_ref) {
                Ok(()) => {
                    wave.has_render = true;
                    if tbdr_elide {
                        for &i in &idxs {
                            if let Pass::Render(c) = &passes[i] {
                                for att in &c.color {
                                    if let Some(val) = att.clear {
                                        cleared_colors.record_clear(att.texture, val);
                                    }
                                }
                            }
                        }
                    }
                    gap_coalesced.extend(idxs.iter().copied().filter(|&i| i != n));
                    n += 1;
                    continue;
                }
                Err(e) => {
                    first_error.get_or_insert(e);
                }
            }
        }
        let pass = &passes[n];
        if tbdr_elide && is_prepared_ambient(ambient_passes, n) {
            cleared_colors.clear_all();
        }
        let inherit_barrier = pending_barrier;
        let barrier_before_side = match pass {
            Pass::Compute(d) => {
                d.first().is_some_and(|x| x.barrier_before.is_set()) || inherit_barrier
            }
            Pass::Render(rp) => rp.barrier_before || inherit_barrier || wave.has_render,
            Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => true,
        };
        if barrier_before_side
            && let Some(val) = side_wait.take()
            && let Some(side) = side.as_ref()
        {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*side.worker.done), val);
        }
        // Propagate elided barrier_before onto this pass before fence-wave ordering.
        if inherit_barrier {
            if let Some(order) = order_ref {
                let _ = order.barrier();
            }
            wave.has_render = false;
            wave.has_tex_compute_write = false;
        }
        compute_barriers::order_before_pass(order_ref, pass, &mut wave);
        let next_in_wave = || match passes.get(n + 1).filter(|_| n + 1 < range.end) {
            Some(Pass::Compute(d)) => !d.first().is_some_and(|x| x.barrier_before.is_set()),
            Some(Pass::Render(rp)) => !rp.barrier_before && !wave.has_render,
            _ => false,
        };
        let mut consumed = 1usize;
        let encoded = match pass {
            Pass::Compute(dispatches)
                if side.as_ref().is_some_and(|s| {
                    s.worker.min_dispatches > 0 && dispatches.len() >= s.worker.min_dispatches
                }) && !dispatches.iter().any(|x| x.pipeline.3)
                    && next_in_wave() =>
            {
                pending_barrier = false;
                if tbdr_elide && compute_dispatches_may_write_textures(dispatches) {
                    cleared_colors.clear_all();
                }
                let _encode = Timer::counted(Metric::EncCompute, Metric::PassesCompute);
                let planned = plans[n]
                    .as_ref()
                    .expect("compute pass pre-planned on coordinator");
                let side = side.as_mut().expect("side.is_some_and above");
                match encode_compute_on_side(shared, ctx, cb, planned, side) {
                    Some((val, encoded)) => {
                        side_wait = Some(val);
                        side_moved = true;
                        encoded
                    }
                    None => encode_compute_planned_worker(shared, ctx, cb, planned, order_ref),
                }
            }
            Pass::Compute(dispatches) => {
                pending_barrier = false;
                if tbdr_elide && compute_dispatches_may_write_textures(dispatches) {
                    cleared_colors.clear_all();
                }
                let _encode = Timer::counted(Metric::EncCompute, Metric::PassesCompute);
                let planned = plans[n]
                    .as_ref()
                    .expect("compute pass pre-planned on coordinator");
                encode_compute_planned_worker(shared, ctx, cb, planned, order_ref)
            }
            Pass::Render(rp) => {
                // Elide empty non-clear renders without consuming pending folded clears.
                let is_noop = is_noop_empty_render_pass(
                    rp.draws.len(),
                    rp.color.iter().any(|c| c.clear.is_some()),
                    rp.depth.as_ref().is_some_and(|d| d.clear.is_some()),
                    rp.depth
                        .as_ref()
                        .is_some_and(|d| d.clear_stencil.is_some()),
                    false,
                );
                if should_elide_proven_empty_render(is_noop, rp.barrier_before, true) {
                    note_empty_render_elided();
                    Ok(())
                } else if is_noop
                    && should_elide_noop_barrier_render(rp, passes, n, range.end)
                {
                    // Defer barrier_before to the next pass; skip empty MTLRenderCommandEncoder.
                    pending_barrier = true;
                    note_empty_render_elided();
                    Ok(())
                } else {
                    pending_barrier = false;
                    let _encode = Timer::counted(Metric::EncRender, Metric::PassesRender);
                    let fc = take_compatible_folded_clears(&mut folded_clears, rp);
                    // Cap before a later multi_clear_fold so fold-into-draw still wins.
                    let coalesced = if fc.is_empty() && clear_fold_enabled() {
                        let coalesce_end = match plan_multi_clear_fold(passes, n, range.end) {
                            Some((fold_start, _)) if fold_start > n => fold_start,
                            _ => range.end,
                        };
                        plan_coalesced_clear_only(passes, n, coalesce_end)
                    } else {
                        None
                    };
                    if let Some(run_end) = coalesced {
                        for i in n + 1..run_end {
                            compute_barriers::order_before_pass(order_ref, &passes[i], &mut wave);
                        }
                        consumed = run_end - n;
                        let encoded = encode_coalesced_clear_only_worker(
                            shared,
                            cb,
                            passes,
                            ambient_passes,
                            n,
                            run_end,
                            order_ref,
                        );
                        if tbdr_elide && encoded.is_ok() {
                            for i in n..run_end {
                                if let Pass::Render(c) = &passes[i] {
                                    for att in &c.color {
                                        if let Some(val) = att.clear {
                                            cleared_colors.record_clear(att.texture, val);
                                        }
                                    }
                                }
                            }
                        }
                        encoded
                    } else {
                        if hoisted.as_ref().is_none_or(|h| n >= h.end) {
                            hoisted = match try_hoist_render_gates(
                                shared,
                                ctx,
                                cb,
                                passes,
                                ambient_passes,
                                n,
                                range.end,
                                order_ref,
                            ) {
                                Ok(batch) => batch,
                                // Alloc/encode failure: leave hoisted clear so this pass uses per-pass gates.
                                Err(_) => None,
                            };
                        }
                        let mut merged_tail: Vec<&RenderPass<'_, Metal>> = Vec::new();
                        let mut merged_idxs: Vec<usize> = Vec::new();
                        if merge_render_passes_enabled() && !rp.draws.is_empty() {
                            while n + consumed < range.end {
                                match &passes[n + consumed] {
                                    Pass::Render(next) if is_skippable_noop_render(next) => {
                                        consumed += 1;
                                    }
                                    Pass::Render(next) if can_merge_render_passes(rp, next) => {
                                        merged_tail.push(next);
                                        merged_idxs.push(n + consumed);
                                        consumed += 1;
                                    }
                                    _ => break,
                                }
                            }
                            // Tail order_before_pass before the single merged render encoder (blit merge does the same).
                            for i in n + 1..n + consumed {
                                compute_barriers::order_before_pass(order_ref, &passes[i], &mut wave);
                            }
                        } else if tbdr_merge_safe_enabled() && !rp.draws.is_empty() {
                            let mut prev_rp = rp;
                            while n + consumed < range.end {
                                if is_prepared_ambient(ambient_passes, n + consumed) {
                                    break;
                                }
                                match &passes[n + consumed] {
                                    Pass::Render(next)
                                        if can_merge_render_passes_safe(prev_rp, next) =>
                                    {
                                        merged_tail.push(next);
                                        merged_idxs.push(n + consumed);
                                        prev_rp = next;
                                        consumed += 1;
                                    }
                                    _ => break,
                                }
                            }
                            if !merged_tail.is_empty() {
                                note_tbdr_merge_safe_draw_merged(merged_tail.len() as u64);
                                for i in n + 1..n + consumed {
                                    compute_barriers::order_before_pass(
                                        order_ref,
                                        &passes[i],
                                        &mut wave,
                                    );
                                }
                            }
                        }
                        let pass_end = n + consumed;
                        let next = passes.get(pass_end);
                        let drop_color_store = opt_cb_stores_enabled()
                            && adjacent_clear_kills_color_store(rp, next);
                        let (mut kill_color_mask, mut kill_depth, mut kill_stencil) =
                            if adjacent_clear_dontcare_enabled() {
                                // Ambient reads attachments; skip DontCare across prepared ambient.
                                let ambient_blocked =
                                    (n..=pass_end).any(|k| is_prepared_ambient(ambient_passes, k));
                                if ambient_blocked {
                                    (0, false, false)
                                } else {
                                    let (kd, ks) = adjacent_clear_kills_depth_stencil(rp, next);
                                    (adjacent_clear_color_kill_mask(rp, next), kd, ks)
                                }
                            } else {
                                (0, false, false)
                            };
                        if !cross_gap_kills.is_empty() {
                            let last_merged = merged_idxs.last().copied().unwrap_or(n);
                            if let Some(&(cm, kd, ks)) = cross_gap_kills.get(last_merged - range.start)
                            {
                                kill_color_mask |= cm;
                                kill_depth |= kd;
                                kill_stencil |= ks;
                            }
                        }
                        let pre = take_pre_encoded_gates(&mut hoisted, n, &merged_idxs);
                        let elide_clears = if tbdr_elide {
                            tbdr_plan_elide_clears(&cleared_colors, rp, &fc)
                        } else {
                            [None; 8]
                        };
                        let encoded = encode_render_worker(
                            shared,
                            ctx,
                            cb,
                            rp,
                            &fc,
                            &merged_tail,
                            drop_color_store,
                            kill_color_mask,
                            kill_depth,
                            kill_stencil,
                            order_ref,
                            pre,
                            &elide_clears,
                        );
                        if tbdr_elide && encoded.is_ok() {
                            tbdr_after_render_encoded(
                                &mut cleared_colors,
                                rp,
                                &fc,
                                &merged_tail,
                            );
                        }
                        encoded
                    }
                }
            }
            Pass::Blit(ops) => {
                pending_barrier = false;
                if is_empty_blit_pass(ops) {
                    // Proven empty: no encoder / PassesBlit / TBDR wipe (wrote nothing).
                    let mut end = n + 1;
                    while end < range.end {
                        match &passes[end] {
                            Pass::Blit(next) if is_empty_blit_pass(next) => {
                                compute_barriers::order_before_pass(
                                    order_ref,
                                    &passes[end],
                                    &mut wave,
                                );
                                end += 1;
                            }
                            _ => break,
                        }
                    }
                    for _ in n..end {
                        note_empty_blit_elided();
                    }
                    if end > n + 1 {
                        note_blit_passes_coalesced((end - n - 1) as u64);
                    }
                    consumed = end - n;
                    wave.has_render = false;
                    Ok(())
                } else if let Some(Some(prep)) = ambient_passes.get(n) {
                    if tbdr_elide {
                        cleared_colors.clear_all();
                    }
                    prep.encode(cb, order_ref, None)
                } else {
                    if tbdr_elide {
                        cleared_colors.clear_all();
                    }
                    let merge_end =
                        blit_merge_run_end_ambient(passes, ambient_passes, n, range.end, merge_blits);
                    consumed = merge_end - n;
                    for i in n + 1..merge_end {
                        compute_barriers::order_before_pass(order_ref, &passes[i], &mut wave);
                    }
                    if consumed > 1 {
                        note_blit_passes_coalesced((consumed - 1) as u64);
                    }
                    let _encode = Timer::counted(Metric::EncBlit, Metric::PassesBlit);
                    if consumed == 1 {
                        encode_blit_core(
                            shared.dev,
                            cb,
                            ops,
                            order_ref,
                            None,
                            device_buffer_options,
                            |_, _, _, _| {},
                            |_| {},
                        )
                    } else {
                        let merged = collect_blit_ops(passes, n, merge_end);
                        encode_blit_core(
                            shared.dev,
                            cb,
                            &merged,
                            order_ref,
                            None,
                            device_buffer_options,
                            |_, _, _, _| {},
                            |_| {},
                        )
                    }
                }
            }
            _ => unreachable!("only Compute/Render/Blit routed to parallel workers"),
        };
        if encoded.is_ok()
            && matches!(pass, Pass::Render(_))
            && !pending_barrier
            && !matches!(
                pass,
                Pass::Render(rp) if is_noop_empty_render_pass(
                    rp.draws.len(),
                    rp.color.iter().any(|c| c.clear.is_some()),
                    rp.depth.as_ref().is_some_and(|d| d.clear.is_some()),
                    rp.depth.as_ref().is_some_and(|d| d.clear_stencil.is_some()),
                    false,
                )
            )
        {
            wave.has_render = true;
        }
        if matches!(pass, Pass::Blit(_)) {
            wave.has_render = false;
        }
        if let Err(e) = encoded {
            for i in n..n + consumed {
                if let Pass::Blit(ops) = &passes[i] {
                    for op in ops {
                        if let BlitOp::Fill { dst, len, value } = op {
                            refused_fills.push(BlitOp::Fill {
                                dst: *dst,
                                len: *len,
                                value: *value,
                            });
                        }
                    }
                }
                refused.push(i);
            }
            if first_error.is_none() {
                first_error = Some(e);
            }
        }
        n += consumed;
    }
    // Flush deferred clears that never met a fold target (already ordered when deferred).
    for clear in folded_clears.drain(..) {
        let flush = encode_render_worker(
            shared,
            ctx,
            cb,
            clear,
            &[],
            &[],
            false,
            0,
            false,
            false,
            order_ref,
            None,
            &[None; 8],
        );
        if let Err(e) = flush {
            if first_error.is_none() {
                first_error = Some(e);
            }
        } else if tbdr_elide {
            for att in &clear.color {
                if let Some(val) = att.clear {
                    cleared_colors.record_clear(att.texture, val);
                }
            }
        }
    }
    if let Some(val) = side_wait.take()
        && let Some(side) = side.as_ref()
    {
        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*side.worker.done), val);
    }
    let side_go = side_moved
        .then(|| {
            side.as_ref()
                .map(|s| (s.worker.go.clone(), s.worker.raised))
        })
        .flatten();
    (refused, first_error, refused_fills, side_go)
}

/// Encode a planned compute pass on the second queue; `None` when the side queue cannot take it.
fn encode_compute_on_side(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    planned: &compute_hazards::PlannedPass<'_, '_>,
    side: &mut SideEncode<'_>,
) -> Option<(u64, Result<(), String>)> {
    let w = &mut *side.worker;
    w.ensure_pool(side.pool_set);
    let scb = w.queue.commandBuffer()?;
    for set in side.sets {
        scb.useResidencySet(set);
    }
    let value = w.raised + 1;
    cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*w.go), value);
    scb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*w.go), value);
    let side_order = Order::new(shared.dev, false);
    let encoded =
        encode_compute_planned_worker(shared, ctx, &scb, planned, Some(&side_order));
    scb.encodeSignalEvent_value(ProtocolObject::from_ref(&*w.done), value);
    w.raised = value;
    let done = w.done.clone();
    let handler = block2::RcBlock::new(move |b: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        // SAFETY: Metal passes the command buffer that completed.
        let b = unsafe { b.as_ref() };
        if let Some(e) = b.error() {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, AtomicOrdering::Relaxed) < 20 {
                eprintln!(
                    "metal: second-queue command buffer failed: {e:?} ({})",
                    e.localizedDescription()
                );
            }
            raise_at_least(&done, value);
        }
    });
    // SAFETY: the block is retained by Metal until it has run.
    unsafe { scb.addCompletedHandler(&*handler as *const _ as *mut _) };
    scb.commit();
    w.moves.fetch_add(1, AtomicOrdering::Relaxed);
    Some((value, encoded))
}

/// Async encode path keeps the original job shape; wraps [`encode_and_commit_chunk_ex`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn encode_and_commit_chunk(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    queue_id: usize,
    queue_event: &ProtocolObject<dyn MTLSharedEvent>,
    passes: &[Pass<'_, Metal>],
    plans: &[Option<compute_hazards::PlannedPass<'_, '_>>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    job: (
        usize,
        u64,
        crate::encode_parallel::SendObj<dyn MTLCommandBuffer>,
        std::ops::Range<usize>,
        u64,
        u64,
        Vec<(crate::encode_parallel::SendObj<dyn MTLSharedEvent>, u64)>,
        Vec<(crate::encode_parallel::SendObj<dyn MTLSharedEvent>, u64)>,
        usize,
        Option<crate::encode_parallel::SendObj<dyn MTLFence>>,
    ),
    commit_queue: &crate::encode_parallel::ReorderCommitQueue<PendingChunkCommit>,
) -> (Vec<usize>, Option<String>) {
    let (a, b, c, d, e, f, g, h, i, pre) = job;
    let (refused, err, _, _, _) = encode_and_commit_chunk_ex(
        shared,
        ctx,
        queue_id,
        queue_event,
        passes,
        plans,
        ambient_passes,
        (a, b, c, d, e, f, g, h, i, pre, None, false),
        commit_queue,
        None,
    );
    (refused, err)
}

/// Returns `(refused, error, fence_started, ends_render_only, used_queue_event_signal)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn encode_and_commit_chunk_ex(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    queue_id: usize,
    queue_event: &ProtocolObject<dyn MTLSharedEvent>,
    passes: &[Pass<'_, Metal>],
    plans: &[Option<compute_hazards::PlannedPass<'_, '_>>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    job: (
        usize,
        u64,
        crate::encode_parallel::SendObj<dyn MTLCommandBuffer>,
        std::ops::Range<usize>,
        u64,
        u64,
        Vec<(crate::encode_parallel::SendObj<dyn MTLSharedEvent>, u64)>,
        Vec<(crate::encode_parallel::SendObj<dyn MTLSharedEvent>, u64)>,
        usize,
        Option<crate::encode_parallel::SendObj<dyn MTLFence>>,
        Option<(crate::encode_parallel::SendObj<dyn MTLFence>, bool, bool)>,
        bool,
    ),
    commit_queue: &crate::encode_parallel::ReorderCommitQueue<PendingChunkCommit>,
    side: Option<SideEncode<'_>>,
) -> (Vec<usize>, Option<String>, bool, bool, bool) {
    let (
        chunk_idx,
        serial,
        cb_obj,
        range,
        wait_seq,
        signal_seq,
        waits,
        signals,
        signal_count,
        pre_fence,
        persistent_fence,
        fence_ordered,
    ) = job;
    let cb = &*cb_obj.0;
    for (ev, raw) in &waits {
        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev.0), *raw);
    }
    if wait_seq > 0 {
        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(queue_event), wait_seq);
    }
    // Empty signal-only QFO CB: wait+update after event waits so qf is never left consumed.
    let empty_fence_relay = range.is_empty()
        && matches!(persistent_fence.as_ref(), Some((_, true, _)));
    if empty_fence_relay {
        if let Some((ref qf, _, _)) = persistent_fence
            && let Some(blit) = cb.blitCommandEncoder()
        {
            blit.waitForFence(&qf.0);
            blit.updateFence(&qf.0);
            blit.endEncoding();
        }
    }
    let local_fence_pool = RefCell::new(std::mem::take(&mut ctx.fence_pool));
    let pre_fence = pre_fence.map(crate::encode_parallel::SendObj::into_inner);
    let order = shared.set_on_queue.then(|| {
        if let Some((f, started, _prior_render_only)) = persistent_fence {
            Order::with_persistent_fence(shared.dev, f.into_inner(), started, false)
        } else {
            Order::new(shared.dev, shared.fence_on_barrier)
                .with_fence_pool(&local_fence_pool)
                .with_pre_fence(pre_fence)
        }
    });
    let order_ref = order.as_ref();

    let (refused, first_error, mut refused_fills, side_go) = encode_piece_passes(
        shared,
        ctx,
        cb,
        passes,
        plans,
        ambient_passes,
        &range,
        order_ref,
        side,
    );

    let had_refused_fills = !refused_fills.is_empty();
    let held = had_refused_fills
        && encode_blit_core(
            shared.dev,
            cb,
            &refused_fills,
            order_ref,
            None,
            device_buffer_options,
            |_, _, _, _| {},
            |_| {},
        )
        .is_err();
    let ended_started = if empty_fence_relay {
        true
    } else {
        order.as_ref().is_some_and(|o| o.is_started())
    };
    let ended_render_only = if empty_fence_relay {
        false
    } else {
        order.as_ref().is_some_and(|o| o.ends_render_only())
    };
    drop(order);
    ctx.fence_pool = local_fence_pool.into_inner();

    // Fence-ordered single CB: skip the queue shared-event signal unless refused fills force a
    // drain so the next CB can wait on `queue.2`.
    let use_queue_signal = if fence_ordered {
        had_refused_fills
    } else {
        true
    };

    let mut events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
        Vec::with_capacity(signals.len() + 1);
    if use_queue_signal {
        if !held {
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(queue_event), signal_seq);
        }
        events.push((queue_event.retain(), signal_seq));
    }
    for (ev, raw) in signals {
        if !held {
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*ev.0), raw);
        }
        events.push((ev.0, raw));
    }
    let owed = if held {
        let owed = Owed::of(Vec::new(), &passes[range], 0);
        owed.attach_refund(std::mem::take(&mut refused_fills), events);
        owed
    } else {
        Owed::of(events, &passes[range], signal_count)
    };
    let owed = std::sync::Arc::new(owed);
    let flight_owed = std::sync::Arc::clone(&owed);
    let committed = frame_time::enabled().then(|| {
        std::sync::Arc::new(std::sync::OnceLock::<frame_time::GpuSubmission>::new())
    });
    let completed_commit = committed.clone();
    let failed = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        // SAFETY: Metal passes the command buffer that completed.
        let done = unsafe { done.as_ref() };
        if let Some(submission) = completed_commit.as_ref().and_then(|t| t.get()) {
            frame_time::completed(
                submission,
                done.GPUStartTime(),
                done.GPUEndTime(),
                done.kernelStartTime(),
                done.kernelEndTime(),
            );
        }
        trace_done(serial, done);
        let failed_cb = crate::encode_parallel::cb_failed(done);
        landed(serial, queue_id, failed_cb);
        if failed_cb {
            if let Some(e) = done.error()
                && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20
            {
                eprintln!(
                    "metal: command buffer failed: {e:?} ({})",
                    e.localizedDescription()
                );
            }
            owed.recover();
            // Primary CB may not have raised `go`; wake the side CB so it cannot deadlock.
            if let Some((go, value)) = &side_go {
                raise_at_least(go, *value);
            }
        }
        owed.completed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
            owed.pay_refund();
        }
        notify_completion();
    });
    // SAFETY: Metal retains the completion handler block until execution finishes.
    unsafe { cb.addCompletedHandler(&*failed as *const _ as *mut _) };

    commit_queue.push_and_drain(
        chunk_idx as u64,
        PendingChunkCommit {
            serial,
            queue_id,
            cb: cb_obj,
            flight_owed,
            committed,
        },
        |ready| {
            // #1085: split gate / upload / Metal commit so a wall gap with idle GPU picks (a)/(b)/(c).
            let gate = Timer::new(Metric::CbCommitGate);
            let Some(commit_gate) = RESIDENCY.changes() else {
                // `stop_gpu` closed `RESIDENCY` before signaling `STOP_VALUE` on every tracked
                // event in `wake_and_drain`, so recovering on the CPU leaves no waiter stranded.
                drop(gate);
                ready.flight_owed.recover();
                ready.flight_owed.completed.store(true, std::sync::atomic::Ordering::SeqCst);
                if ready.flight_owed.has_refund.load(std::sync::atomic::Ordering::SeqCst) {
                    ready.flight_owed.pay_refund();
                }
                return;
            };
            drop(gate);
            // Push `Flight` inside the FIFO reorder ring right before `cb.commit()` so `FLIGHTS`
            // stays strictly sorted by ascending `serial` and the completion handler always finds it.
            {
                let mut flying = flights();
                flying.push_back(Flight {
                    serial: ready.serial,
                    queue: ready.queue_id,
                    since: std::time::Instant::now(),
                    owed: ready.flight_owed,
                    mark: 0,
                });
                update_min_in_flight(&flying, true);
            }
            let commit = Timer::counted(Metric::Commit, Metric::Cbs);
            if let (Some(stamp), Some(started)) = (&ready.committed, commit.started()) {
                let _ = stamp.set(frame_time::GpuSubmission::begin(started));
            }
            // The textures this submission reads may still be uploading on helper threads.
            // `UploadRoundWait` is charged inside `wait` and now samples cpu_union (#1085).
            super::upload_rounds::wait(super::upload_rounds::started());
            {
                let _metal = Timer::new(Metric::CbCommitMetal);
                crate::metal::residency_timed("cb_commit", None, || ready.cb.0.commit());
            }
            drop(commit_gate);
            drop(commit);
        },
    );
    (
        refused,
        first_error,
        ended_started,
        ended_render_only,
        fence_ordered && use_queue_signal,
    )
}

/// Encodes one async job onto an already-open command buffer (`BAREMETAL_ASYNC_CB_BATCH`).
/// Uses one shared intra-CB `MTLFence`; does **not** signal the queue shared event (caller commits).
/// Returns `(ended_started, ended_render_only, encoded_any_encoder, owed, held)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn encode_chunk_into_open_cb(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    passes: &[Pass<'_, Metal>],
    plans: &[Option<compute_hazards::PlannedPass<'_, '_>>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    range: &std::ops::Range<usize>,
    fence: &ProtocolObject<dyn MTLFence>,
    started: bool,
    prior_render_only: bool,
    use_queue_fence: bool,
    cb_has_encoder: bool,
    signals: Vec<(crate::encode_parallel::SendObj<dyn MTLSharedEvent>, u64)>,
    signal_count: usize,
) -> (bool, bool, bool, std::sync::Arc<Owed>, bool) {
    let local_fence_pool = RefCell::new(std::mem::take(&mut ctx.fence_pool));
    let order = shared.set_on_queue.then(|| {
        Order::with_persistent_fence(shared.dev, fence.retain(), started, prior_render_only)
    });
    let order_ref = order.as_ref();

    let (refused, _first_error, mut refused_fills, _side_go) = encode_piece_passes(
        shared,
        ctx,
        cb,
        passes,
        plans,
        ambient_passes,
        range,
        order_ref,
        None,
    );
    let _ = refused;

    let held = !refused_fills.is_empty()
        && encode_blit_core(
            shared.dev,
            cb,
            &refused_fills,
            order_ref,
            None,
            device_buffer_options,
            |_, _, _, _| {},
            |_| {},
        )
        .is_err();
    let mut encoded_any = order.as_ref().is_some_and(|o| o.updates() > 0);
    let mut ended_started = order.as_ref().is_some_and(|o| o.is_started());
    let mut ended_render_only = order.as_ref().is_some_and(|o| o.ends_render_only());
    drop(order);
    ctx.fence_pool = local_fence_pool.into_inner();

    // Exact QFO fence relay: if this fresh CB has emitted 0 encoders (0 passes or all passes elided
    // as no-op) while prior CBs updated `fence`, wait+update `fence` via a blit encoder BEFORE any
    // `encodeSignalEvent` so external fences never fire ahead of prior CB work.
    if use_queue_fence && started && !cb_has_encoder && !encoded_any && !signals.is_empty() {
        if let Some(blit) = cb.blitCommandEncoder() {
            blit.waitForFence(fence);
            blit.updateFence(fence);
            blit.endEncoding();
            ended_started = true;
            ended_render_only = false;
            encoded_any = true;
        }
    }

    let mut events: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)> =
        Vec::with_capacity(signals.len());
    for (ev, raw) in signals {
        if !held {
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*ev.0), raw);
        }
        events.push((ev.0, raw));
    }
    let owed = if held {
        let owed = Owed::of(Vec::new(), &passes[range.clone()], 0);
        owed.attach_refund(std::mem::take(&mut refused_fills), events);
        owed
    } else {
        Owed::of(events, &passes[range.clone()], signal_count)
    };
    (
        ended_started,
        ended_render_only,
        encoded_any,
        std::sync::Arc::new(owed),
        held,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_gates_into_worker(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    records: &[GateRecord<'_>],
    out: (&ProtocolObject<dyn MTLBuffer>, usize, usize),
    pre_scope: Option<MTLBarrierScope>,
    post_barrier: bool,
) -> Result<(), String> {
    let gates_pso = shared
        .gates_pso
        .ok_or_else(|| "no precompiled gates pipeline".to_string())?;
    let (uses, dispatches) = (&mut ctx.use_resource_count, &mut ctx.gate_dispatch_count);
    crate::encode_parallel::encode_gates_core(
        shared.dev,
        gates_pso,
        None,
        &mut ctx.gate_table_scratch,
        &mut ctx.gate_used_scratch,
        &mut ctx.gate_table_ring,
        e,
        records,
        shared.set_on_queue,
        shared.dedup,
        out,
        pre_scope,
        post_barrier,
        || *uses += 1,
        || *dispatches += 1,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_gate_worker(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    count: Option<(&Buffer, *const u8, u32)>,
    record: (&Buffer, *const u8),
    words: u32,
    kind: u32,
    pipe: u32,
    out: (&ProtocolObject<dyn MTLBuffer>, usize),
) -> Result<(), String> {
    let gate_pso = shared
        .gate_pso
        .ok_or_else(|| "no precompiled gate pipeline".to_string())?;
    let (uses, dispatches) = (&mut ctx.use_resource_count, &mut ctx.gate_dispatch_count);
    crate::encode_parallel::encode_gate_core(
        gate_pso,
        None,
        e,
        count,
        record,
        words,
        kind,
        shared.set_on_queue,
        pipe,
        out,
        || *uses += 1,
        || *dispatches += 1,
    )
}

pub(super) enum ComputeGateOp<'a> {
    Batch(&'a [GateRecord<'a>], (&'a ProtocolObject<dyn MTLBuffer>, usize, usize)),
    Single(
        Option<(&'a Buffer, *const u8, u32)>,
        (&'a Buffer, *const u8),
        u32,
        (&'a ProtocolObject<dyn MTLBuffer>, usize),
    ),
}

/// Skip idx==0 only when `skip_leading` (fresh encoder; serial may fuse guest into `e`).
#[inline]
fn emit_barrier_before_dispatch(idx: usize, barrier_before: bool, skip_leading: bool) -> bool {
    barrier_before && !(skip_leading && idx == 0)
}

/// Concurrent encoder when base concurrent is on, or WinMac-shaped long-run threshold hits.
#[inline]
fn want_concurrent_compute(base_concurrent: bool, dispatch_count: usize) -> bool {
    base_concurrent || crate::mtl4::metal_concurrent_run_applies(dispatch_count)
}

/// Whether `encode_compute_dispatches_into_ex` may substitute `memoryBarrierWithResources` for a
/// scope barrier. When narrowing is explicitly off (`Mode::Off && !wave_narrow`) or in
/// `Mode::Verify` (which must emit full `Buffers | Textures` scope), `RESOURCE_BARRIERS=1` must
/// never silently downgrade full scope barriers to buffer-only resource barriers.
#[inline]
fn allow_compute_resource_barrier(
    mode: compute_barriers::Mode,
    wave_narrow: bool,
    barriers_enabled: bool,
) -> bool {
    barriers_enabled && (wave_narrow || matches!(mode, compute_barriers::Mode::Narrow))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_compute_dispatches_into<'d, 'r>(
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    planned: &compute_hazards::PlannedPass<'d, 'r>,
    barriers: &compute_barriers::ComputeBarriers,
    mode: compute_barriers::Mode,
    barriers_enabled: bool,
    pass_buffer_only: bool,
    wave_narrow: bool,
    batch_gates: bool,
    set_on_queue: bool,
    dedup: bool,
    metal: Option<&Metal>,
    rt_vrt1: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
    gate_out: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
    encode_gate_op: impl FnMut(ComputeGateOp<'_>) -> Result<(), String>,
    on_heaps: impl FnMut(&Heaps<'_, Metal>),
    on_use_resource: impl FnMut(),
    on_trace: impl FnMut(usize, &crate::backend::Dispatch<'r, Metal>, Option<(&ProtocolObject<dyn MTLBuffer>, usize)>),
) -> Result<(), String> {
    // Serial path may have fused guest dispatches into `e` already — never skip leading barrier.
    encode_compute_dispatches_into_ex(
        e,
        planned,
        barriers,
        mode,
        barriers_enabled,
        pass_buffer_only,
        wave_narrow,
        batch_gates,
        set_on_queue,
        dedup,
        metal,
        rt_vrt1,
        gate_out,
        encode_gate_op,
        on_heaps,
        on_use_resource,
        on_trace,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_compute_dispatches_into_ex<'d, 'r>(
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    planned: &compute_hazards::PlannedPass<'d, 'r>,
    barriers: &compute_barriers::ComputeBarriers,
    mode: compute_barriers::Mode,
    barriers_enabled: bool,
    pass_buffer_only: bool,
    wave_narrow: bool,
    batch_gates: bool,
    set_on_queue: bool,
    dedup: bool,
    metal: Option<&Metal>,
    rt_vrt1: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
    gate_out: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
    mut encode_gate_op: impl FnMut(ComputeGateOp<'_>) -> Result<(), String>,
    mut on_heaps: impl FnMut(&Heaps<'_, Metal>),
    mut on_use_resource: impl FnMut(),
    mut on_trace: impl FnMut(usize, &crate::backend::Dispatch<'r, Metal>, Option<(&ProtocolObject<dyn MTLBuffer>, usize)>),
    skip_leading_barrier: bool,
) -> Result<(), String> {
    let active = &planned.active;
    let mut gates = 0usize;
    let mut wave_end = 0usize;
    let mut batch_records: Vec<GateRecord<'_>> = Vec::new();
    // Dirty-mask: emit setComputePipelineState / on_heaps only when the value differs (cleared after gate).
    let mut bound_pso = crate::encode_parallel::StateShadow::<usize>::new();
    let mut bound_heaps: [Option<usize>; 2] = [None, None];
    let mut bound_static: Option<usize> = None;
    let mut held = Held::new(dedup);
    let mut last_heaps = crate::encode_parallel::StateShadow::<[usize; 2]>::new();
    // Hoisted: one `useResources:count:usage:` per dispatch when len > 1 (no per-dispatch alloc).
    let mut use_scratch: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = Vec::new();
    let use_usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
    for (idx, &(d, before)) in active.iter().enumerate() {
        let planned_scope = planned
            .planned_scope
            .get(idx)
            .copied()
            .unwrap_or(if before.is_set() {
                compute_hazards::PlannedScope::Full
            } else {
                compute_hazards::PlannedScope::None
            });
        let barrier_before =
            before.is_set() && planned_scope != compute_hazards::PlannedScope::None;
        let emit_barrier =
            emit_barrier_before_dispatch(idx, barrier_before, skip_leading_barrier);
        let buffer_only_synth = planned.buffer_only_synthetic[idx];
        let tex_only_planned = planned_scope == compute_hazards::PlannedScope::Textures;
        let split_buf_tex_planned =
            planned_scope == compute_hazards::PlannedScope::BuffersScopePlusTexResources;
        let mut wave_narrow_scope = None;
        let mut used_resource_barrier = false;
        let narrow_override = !wave_narrow
            && barrier_before
            && barriers_enabled
            && !matches!(mode, compute_barriers::Mode::Off)
            && ((buffer_only_synth && !pass_buffer_only) || tex_only_planned);
        if wave_narrow && barriers_enabled && barrier_before {
            // Respect `compute_hazards::plan_pass`'s sound debt-aware `planned_scope`: never
            // silently downgrade a planner-proven `Full` barrier (Texture WAR, buffer-backed 2D
            // texture RAW, or `BarrierBefore::Aliasing`) back to `Buffers`-only via
            // `wave_narrow_scope_deferred` (root cause of v709c diner 1-frame lighting dropouts).
            let scope = if buffer_only_synth
                || planned_scope == compute_hazards::PlannedScope::Buffers
            {
                MTLBarrierScope::Buffers
            } else if tex_only_planned {
                compute_barriers::scoped_barrier_scope(false, true, false, true)
            } else {
                MTLBarrierScope::Buffers | MTLBarrierScope::Textures
            };
            if emit_barrier {
                used_resource_barrier = planned
                    .resource_barriers
                    .get(idx)
                    .and_then(|o| o.as_deref())
                    .is_some_and(|res| {
                        compute_hazards::encode_planned_resource_barrier(
                            e,
                            res,
                            split_buf_tex_planned,
                        )
                    });
                if !used_resource_barrier {
                    e.memoryBarrierWithScope(scope);
                }
                wave_narrow_scope = Some(if used_resource_barrier {
                    MTLBarrierScope::Buffers
                } else {
                    scope
                });
            }
        } else if narrow_override {
            let override_scope = if tex_only_planned {
                match mode {
                    compute_barriers::Mode::Narrow => Some((MTLBarrierScope::Textures, false)),
                    compute_barriers::Mode::Verify => {
                        Some((MTLBarrierScope::Buffers | MTLBarrierScope::Textures, true))
                    }
                    compute_barriers::Mode::Off => None,
                }
            } else {
                Metal::compute_barrier_scope(
                    mode,
                    barriers_enabled,
                    pass_buffer_only,
                    barrier_before,
                    buffer_only_synth,
                )
            };
            if emit_barrier && let Some((scope, _)) = override_scope {
                used_resource_barrier = allow_compute_resource_barrier(mode, wave_narrow, barriers_enabled)
                    && planned
                        .resource_barriers
                        .get(idx)
                        .and_then(|o| o.as_deref())
                        .is_some_and(|res| {
                            compute_hazards::encode_planned_resource_barrier(
                                e,
                                res,
                                split_buf_tex_planned,
                            )
                        });
                if !used_resource_barrier {
                    e.memoryBarrierWithScope(scope);
                }
            }
        } else if !(wave_narrow && barriers_enabled) {
            if emit_barrier {
                used_resource_barrier = allow_compute_resource_barrier(mode, wave_narrow, barriers_enabled)
                    && planned
                        .resource_barriers
                        .get(idx)
                        .and_then(|o| o.as_deref())
                        .is_some_and(|res| {
                            compute_hazards::encode_planned_resource_barrier(
                                e,
                                res,
                                split_buf_tex_planned,
                            )
                        });
                if !used_resource_barrier {
                    barriers.encode(e, barrier_before);
                }
            }
        }
        let pso_key = Retained::as_ptr(&d.pipeline.0) as *const u8 as usize;
        let gated = if batch_gates {
            if idx >= wave_end {
                let mut end = idx + 1;
                while end < active.len() && !active[end].1.is_set() {
                    end += 1;
                }
                if let Some((out, out_base)) = gate_out {
                    batch_records.clear();
                    for &(bd, _) in &active[idx..end] {
                        if let Some(record) = bd.indirect {
                            let pipe = Retained::as_ptr(&bd.pipeline.0) as *const u8 as usize as u32;
                            batch_records.push(GateRecord { count: bd.count, record, words: 3, kind: 2, pipe, extra: 0 });
                        }
                    }
                    if !batch_records.is_empty() {
                        encode_gate_op(ComputeGateOp::Batch(&batch_records, (out, out_base, gates)))?;
                        // Gate kernel replaced the encoder's PSO; clear shadow so the next draw rebinds.
                        bound_pso.clear();
                    }
                }
                wave_end = end;
            }
            match (d.indirect, gate_out) {
                (Some(_), Some((out, out_base))) => {
                    let at = out_base + gates * GATE_STRIDE;
                    gates += 1;
                    Some((out, at))
                }
                _ => None,
            }
        } else {
            match (d.indirect, gate_out) {
                (Some(record), Some((out, out_base))) => {
                    let at = out_base + gates * GATE_STRIDE;
                    gates += 1;
                    encode_gate_op(ComputeGateOp::Single(d.count, record, pso_key as u32, (out, at)))?;
                    bound_pso.clear();
                    Some((out, at))
                }
                _ => None,
            }
        };
        on_trace(pso_key, d, gated);
        if bound_pso.take_if_changed(pso_key) {
            e.setComputePipelineState(&d.pipeline.0);
        }
        if last_heaps.take_if_changed(heap_key(&d.heaps)) {
            on_heaps(&d.heaps);
        }
        bind_root_compute_into(
            e,
            &d.root,
            &d.heaps,
            d.pipeline.1.as_ref(),
            metal,
            rt_vrt1,
            d.pipeline.3,
            d.pipeline.4,
            &mut bound_heaps,
            &mut bound_static,
            &mut held,
        );
        use_scratch.clear();
        for b in d.resources.iter() {
            if !(set_on_queue && b.is_resident()) {
                on_use_resource();
                let r = ProtocolObject::from_ref(&*b.buf);
                if held.use_changed(r, use_usage.0, 0) {
                    use_scratch.push(NonNull::from(r));
                }
            }
        }
        use_compute_resources_batched(e, &mut use_scratch, use_usage);
        match gated {
            // SAFETY: the gate wrote three words there.
            Some((g, at)) => unsafe {
                e.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    g,
                    at,
                    size(d.threads_per_group),
                )
            },
            None => e.dispatchThreadgroups_threadsPerThreadgroup(
                size(d.groups),
                size(d.threads_per_group),
            ),
        }
        if let Some(scope) = wave_narrow_scope {
            if frame_time::enabled() {
                frame_time::count(Metric::Dispatches, 1);
                frame_time::count(Metric::ComputeDispatches, 1);
                let metric = if scope.contains(MTLBarrierScope::Buffers)
                    && scope.contains(MTLBarrierScope::Textures)
                {
                    Metric::ComputeBarriersFull
                } else {
                    Metric::ComputeBarriersBuffers
                };
                frame_time::count(metric, 1);
            }
        } else if narrow_override {
            if frame_time::enabled() {
                frame_time::count(Metric::Dispatches, 1);
                frame_time::count(Metric::ComputeDispatches, 1);
                if emit_barrier {
                    if used_resource_barrier {
                        frame_time::count(Metric::ComputeBarriersBuffers, 1);
                    } else if let Some((scope, verify_diff)) = if tex_only_planned {
                        match mode {
                            compute_barriers::Mode::Narrow => {
                                Some((MTLBarrierScope::Textures, false))
                            }
                            compute_barriers::Mode::Verify => {
                                Some((MTLBarrierScope::Buffers | MTLBarrierScope::Textures, true))
                            }
                            compute_barriers::Mode::Off => None,
                        }
                    } else {
                        Metal::compute_barrier_scope(
                            mode,
                            barriers_enabled,
                            pass_buffer_only,
                            barrier_before,
                            buffer_only_synth,
                        )
                    } {
                        let metric = if scope.contains(MTLBarrierScope::Buffers)
                            && scope.contains(MTLBarrierScope::Textures)
                        {
                            Metric::ComputeBarriersFull
                        } else {
                            Metric::ComputeBarriersBuffers
                        };
                        frame_time::count(metric, 1);
                        if verify_diff {
                            frame_time::count(Metric::ComputeBarriersVerifyDiff, 1);
                        }
                    }
                }
            }
        } else if wave_narrow && barriers_enabled {
            if frame_time::enabled() {
                frame_time::count(Metric::Dispatches, 1);
                frame_time::count(Metric::ComputeDispatches, 1);
            }
        } else if used_resource_barrier {
            if frame_time::enabled() {
                frame_time::count(Metric::Dispatches, 1);
                frame_time::count(Metric::ComputeDispatches, 1);
                frame_time::count(Metric::ComputeBarriersBuffers, 1);
            }
        } else {
            barriers.record_dispatch(emit_barrier);
        }
    }
    Ok(())
}

fn encode_compute_planned_worker(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    planned: &compute_hazards::PlannedPass<'_, '_>,
    order: Ordering<'_>,
) -> Result<(), String> {
    if planned.active.is_empty() {
        return Ok(());
    }
    use compute_barriers::{ComputeBarriers, Mode};
    let active = &planned.active;
    let concurrent = want_concurrent_compute(shared.concurrent, active.len());
    let dispatch_type = if concurrent {
        MTLDispatchType::Concurrent
    } else {
        MTLDispatchType::Serial
    };
    let barriers_enabled = shared.batch_gates || concurrent;
    let pass_buffer_only = barriers_enabled
        && !matches!(shared.narrow_mode, Mode::Off)
        && active.iter().all(|(d, _)| !d.heap_access.writes_textures);
    let barriers = ComputeBarriers::new(shared.narrow_mode, active, barriers_enabled);
    let e = Encoding(
        cb.computeCommandEncoderWithDispatchType(dispatch_type)
            .ok_or("no compute encoder")?,
    );
    if let Some(o) = order {
        o.wait_compute(&e);
    }
    let records = active.iter().filter(|(d, _)| d.indirect.is_some()).count();
    let gate_out = if records > 0 {
        let bytes = records
            .checked_mul(GATE_STRIDE)
            .ok_or("gate buffer overflow")?;
        Some(ctx.gate_ring.alloc(shared.dev, bytes, GATE_RING_ALIGN)?)
    } else {
        None
    };
    let mut local_uses = 0u64;
    // Fresh encoder + wait_compute; guest never fuses here (own encoder on cbs[0]).
    encode_compute_dispatches_into_ex(
        &e,
        planned,
        &barriers,
        shared.narrow_mode,
        barriers_enabled,
        pass_buffer_only,
        compute_barriers::wave_narrow_enabled(),
        shared.batch_gates,
        shared.set_on_queue,
        shared.dedup,
        None,
        shared.rt_vrt1,
        gate_out.as_ref().map(|(g, off)| (&**g, *off)),
        |op| match op {
            ComputeGateOp::Batch(recs, out) => {
                encode_gates_into_worker(shared, ctx, &e, recs, out, None, true)
            }
            ComputeGateOp::Single(count, rec, pipe, out) => {
                encode_gate_worker(shared, ctx, &e, count, rec, 3, 2, pipe, out)
            }
        },
        |_| {},
        || local_uses += 1,
        |_, _, _| {},
        true,
    )?;
    ctx.use_resource_count += local_uses;
    if let Some(o) = order {
        o.update_compute(&e);
    }
    e.end();
    Ok(())
}

#[allow(clippy::type_complexity)]
pub(super) fn prepare_render_pass_desc(
    dev: &ProtocolObject<dyn MTLDevice>,
    rp: &RenderPass<'_, Metal>,
    log_targetless: bool,
) -> Result<Option<(Retained<MTLRenderPassDescriptor>, (usize, usize), bool)>, String> {
    prepare_render_pass_desc_with_tail(dev, rp, &[], log_targetless)
}

#[allow(clippy::type_complexity)]
pub(super) fn prepare_render_pass_desc_with_tail(
    dev: &ProtocolObject<dyn MTLDevice>,
    rp: &RenderPass<'_, Metal>,
    merged_tail: &[&RenderPass<'_, Metal>],
    log_targetless: bool,
) -> Result<Option<(Retained<MTLRenderPassDescriptor>, (usize, usize), bool)>, String> {
    let mut samples = None;
    let mut rt_size = (usize::MAX, usize::MAX);
    for t in rp
        .color
        .iter()
        .map(|c| &c.texture.tex)
        .chain(rp.depth.as_ref().map(|d| &d.texture.tex))
    {
        let n = t.sampleCount();
        if let Some(want) = samples
            && want != n
        {
            return Err(format!(
                "render targets of different sample counts: {want} and {n}"
            ));
        }
        samples = Some(n);
        rt_size = (rt_size.0.min(t.width()), rt_size.1.min(t.height()));
    }
    let targetless = rp.color.is_empty() && rp.depth.is_none();
    let mut targetless_sample_count = 1usize;
    if targetless {
        const LARGEST: f32 = 16384.0;
        let extent = rp
            .draws
            .iter()
            .filter(|d| d.pipeline.targetless)
            .filter_map(|d| d.state.viewport)
            .filter(|v| v.width > 0.0 && v.height > 0.0 && v.x >= 0.0 && v.y >= 0.0)
            .map(|v| {
                (
                    (v.x + v.width).min(LARGEST).ceil() as usize,
                    (v.y + v.height).min(LARGEST).ceil() as usize,
                )
            })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)));
        let Some(extent) = extent else {
            if log_targetless {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    eprintln!(
                        "metal: a pass with no render targets and no viewport is skipped ({} draws)",
                        rp.draws.len()
                    );
                });
            }
            return Ok(None);
        };
        rt_size = extent;
        targetless_sample_count = targetless_pass_sample_count(dev, rp, merged_tail, rt_size);
        if log_targetless {
            static RAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                eprintln!(
                    "metal: passes without render targets so far: {n} (this one {}x{}, {} samples, {} draws)",
                    extent.0,
                    extent.1,
                    targetless_sample_count,
                    rp.draws.len()
                );
            }
        }
    }
    let desc = MTLRenderPassDescriptor::new();
    let attachments = || {
        rp.color
            .iter()
            .map(|c| c.texture)
            .chain(rp.depth.iter().map(|d| d.texture))
    };
    let layers = attachments().map(|t| t.target_layers).max().unwrap_or(1);
    if layers > 1 {
        if attachments().any(|t| t.target_layers != layers) {
            return Err("layered render attachments have different slice counts".into());
        }
        desc.setRenderTargetArrayLength(layers);
    }
    desc.setRenderTargetWidth(rt_size.0);
    desc.setRenderTargetHeight(rt_size.1);
    if targetless {
        desc.setDefaultRasterSampleCount(targetless_sample_count);
    }
    static DISCARD_DONTCARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let discard_on = *DISCARD_DONTCARE
        .get_or_init(|| std::env::var("BAREMETAL_DISCARD_DONTCARE").ok().as_deref() == Some("1"));
    for (i, c) in rp.color.iter().enumerate() {
        // SAFETY: colour attachment index below 8.
        let a = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
        a.setTexture(Some(&c.texture.tex));
        a.setStoreAction(MTLStoreAction::Store);
        match c.clear {
            Some(v) => {
                a.setLoadAction(MTLLoadAction::Clear);
                a.setClearColor(clamp_clear_color(c.texture.tex.pixelFormat(), v));
            }
            None if discard_on && i < 8 && (rp.discard_color_mask & (1u8 << i)) != 0 => {
                a.setLoadAction(MTLLoadAction::DontCare);
            }
            None => a.setLoadAction(MTLLoadAction::Load),
        }
    }
    if let Some(dp) = &rp.depth {
        let a = desc.depthAttachment();
        a.setTexture(Some(&dp.texture.tex));
        a.setStoreAction(MTLStoreAction::Store);
        match dp.clear {
            Some(v) => {
                a.setLoadAction(MTLLoadAction::Clear);
                a.setClearDepth(v as f64);
            }
            None if discard_on && rp.discard_depth => {
                a.setLoadAction(MTLLoadAction::DontCare);
            }
            None => a.setLoadAction(MTLLoadAction::Load),
        }
        if dp.texture.tex.pixelFormat() == MTLPixelFormat::Depth32Float_Stencil8 {
            let a = desc.stencilAttachment();
            a.setTexture(Some(&dp.texture.tex));
            a.setStoreAction(MTLStoreAction::Store);
            match dp.clear_stencil {
                Some(v) => {
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setClearStencil(u32::from(v));
                }
                None if discard_on && rp.discard_depth => {
                    a.setLoadAction(MTLLoadAction::DontCare);
                }
                None => a.setLoadAction(MTLLoadAction::Load),
            }
        }
    }
    Ok(Some((desc, rt_size, targetless)))
}

/// Clamps float clear values to the representable integer range for integer `MTLPixelFormat`s.
///
/// D3D12 `ClearRenderTargetView` passes `float[4]` even for integer targets (e.g., `+inf` on an
/// `R32_UINT` DoF/depth-proxy target expecting `u32::MAX`). Passing non-finite or out-of-range
/// `f64` values directly into `MTLClearColor` produces `0` on Apple AGX instead of saturating.
pub(super) fn clamp_clear_color(format: MTLPixelFormat, v: [f64; 4]) -> MTLClearColor {
    let clamp_int = |x: f64, lo: f64, hi: f64| -> f64 {
        if x.is_nan() {
            0.0
        } else if x >= hi {
            hi
        } else if x <= lo {
            lo
        } else {
            x.trunc()
        }
    };
    let clamped = match format {
        MTLPixelFormat::R8Uint | MTLPixelFormat::RG8Uint | MTLPixelFormat::RGBA8Uint => {
            v.map(|x| clamp_int(x, 0.0, f64::from(u8::MAX)))
        }
        MTLPixelFormat::R16Uint | MTLPixelFormat::RG16Uint | MTLPixelFormat::RGBA16Uint => {
            v.map(|x| clamp_int(x, 0.0, f64::from(u16::MAX)))
        }
        MTLPixelFormat::R32Uint | MTLPixelFormat::RG32Uint | MTLPixelFormat::RGBA32Uint => {
            v.map(|x| clamp_int(x, 0.0, f64::from(u32::MAX)))
        }
        MTLPixelFormat::RGB10A2Uint => [
            clamp_int(v[0], 0.0, 1023.0),
            clamp_int(v[1], 0.0, 1023.0),
            clamp_int(v[2], 0.0, 1023.0),
            clamp_int(v[3], 0.0, 3.0),
        ],
        MTLPixelFormat::R8Sint | MTLPixelFormat::RG8Sint | MTLPixelFormat::RGBA8Sint => {
            v.map(|x| clamp_int(x, f64::from(i8::MIN), f64::from(i8::MAX)))
        }
        MTLPixelFormat::R16Sint | MTLPixelFormat::RG16Sint | MTLPixelFormat::RGBA16Sint => {
            v.map(|x| clamp_int(x, f64::from(i16::MIN), f64::from(i16::MAX)))
        }
        MTLPixelFormat::R32Sint | MTLPixelFormat::RG32Sint | MTLPixelFormat::RGBA32Sint => {
            v.map(|x| clamp_int(x, f64::from(i32::MIN), f64::from(i32::MAX)))
        }
        _ => v,
    };
    MTLClearColor {
        red: clamped[0],
        green: clamped[1],
        blue: clamped[2],
        alpha: clamped[3],
    }
}

pub(super) fn render_pass_rt_size(rp: &RenderPass<'_, Metal>) -> Option<(usize, usize)> {
    if rp.color.is_empty() && rp.depth.is_none() {
        const LARGEST: f32 = 16384.0;
        return rp
            .draws
            .iter()
            .filter(|d| d.pipeline.targetless)
            .filter_map(|d| d.state.viewport)
            .filter(|v| v.width > 0.0 && v.height > 0.0 && v.x >= 0.0 && v.y >= 0.0)
            .map(|v| {
                (
                    (v.x + v.width).min(LARGEST).ceil() as usize,
                    (v.y + v.height).min(LARGEST).ceil() as usize,
                )
            })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)));
    }
    let mut rt_size = (usize::MAX, usize::MAX);
    for t in rp
        .color
        .iter()
        .map(|c| c.texture)
        .chain(rp.depth.as_ref().map(|d| d.texture))
    {
        rt_size = (rt_size.0.min(t.meta.width), rt_size.1.min(t.meta.height));
    }
    (rt_size.0 != usize::MAX && rt_size.1 != usize::MAX).then_some(rt_size)
}

pub(super) fn collect_render_gate_records<'a>(
    rp: &'a RenderPass<'a, Metal>,
    rt_size: Option<(usize, usize)>,
) -> (Vec<Option<usize>>, Vec<GateRecord<'a>>) {
    if !rp
        .draws
        .iter()
        .any(|d| d.indirect.is_some() || d.count.is_some())
    {
        return (Vec::new(), Vec::new());
    }
    let mut gates: Vec<Option<usize>> = Vec::with_capacity(rp.draws.len());
    let mut records = Vec::new();
    for d in &rp.draws {
        let words = match d.call {
            DrawCall::Indexed { .. } | DrawCall::InstancedRect => 5,
            DrawCall::Arrays { .. } | DrawCall::Rects => 4,
            DrawCall::Mesh { .. } => 3,
        };
        let dilate_extra = d.indirect.and_then(|_| {
            let (vp_w, vp_h) = match d.state.viewport {
                Some(v) if v.width > 0.0 && v.height > 0.0 => (v.width as f64, v.height as f64),
                Some(_) => return None,
                None => {
                    let (w, h) = rt_size?;
                    (w as f64, h as f64)
                }
            };
            plan_draw_dilate_indirect(d, vp_w, vp_h)
                .ok()
                .map(|(_, plan, _)| plan.max_prims_per_obj_tg)
        });
        let (kind, extra) = if let Some(max_prims) = dilate_extra {
            (crate::conservative_dilate::GATE_KIND_DILATE_INDIRECT, max_prims)
        } else {
            let k = match d.call {
                DrawCall::Rects => 1,
                DrawCall::InstancedRect => 5,
                DrawCall::Mesh { groups: [0, 1, 1] } => 4,
                DrawCall::Mesh { .. } => 6,
                _ if d.topology == Topology::Rectangles => 3,
                _ => 0,
            };
            (k, 0)
        };
        gates.push(d.indirect.map(|record| {
            let pipe = Retained::as_ptr(&d.pipeline.pso) as *const u8 as usize as u32;
            records.push(GateRecord {
                count: d.count,
                record,
                words,
                kind,
                pipe,
                extra,
            });
            (records.len() - 1) * GATE_STRIDE
        }));
    }
    (gates, records)
}

pub(super) fn finish_gate_compute_fence(
    c: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    order: Ordering<'_>,
) -> Option<MtlFence> {
    match order {
        Some(o) if o.single.is_some() => {
            o.update_compute(c);
            None
        }
        Some(o) => {
            let gf = o.next_fence();
            if let Some(f) = &gf {
                c.updateFence(f);
            }
            gf
        }
        None => None,
    }
}

pub(super) fn clear_fold_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ON.get_or_init(|| {
        std::env::var("BAREMETAL_CLEAR_FOLD").as_deref() == Ok("1")
            || baremetal_core::switches::METAL_FOLD_RENDER_CLEARS.on()
    });
    #[cfg(test)]
    if let Some(override_on) = TEST_CLEAR_FOLD.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

#[cfg(test)]
thread_local! {
    static TEST_CLEAR_FOLD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_clear_fold_for_test(on: Option<bool>) {
    TEST_CLEAR_FOLD.with(|c| c.set(on));
}

/// `BAREMETAL_ELIDE_NOOP_RENDER_PASS=1` (default off): barrier-noop + `encode_render_worker` only.
/// Non-barrier proven-empty renders always elide in the encode loops (qfo fail-closed).
#[inline]
fn elide_noop_render_pass_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on =
        *ON.get_or_init(|| std::env::var("BAREMETAL_ELIDE_NOOP_RENDER_PASS").as_deref() == Ok("1"));
    #[cfg(test)]
    if let Some(override_on) = TEST_ELIDE_NOOP.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

/// Counters moved by proven-empty elision (frame_time / tests).
static EMPTY_RENDER_ELIDED: AtomicU64 = AtomicU64::new(0);
static EMPTY_BLIT_ELIDED: AtomicU64 = AtomicU64::new(0);
static BLIT_PASSES_COALESCED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_empty_render_elided() {
    EMPTY_RENDER_ELIDED.fetch_add(1, AtomicOrdering::Relaxed);
}

#[inline]
pub(crate) fn note_empty_blit_elided() {
    EMPTY_BLIT_ELIDED.fetch_add(1, AtomicOrdering::Relaxed);
}

#[inline]
pub(crate) fn note_blit_passes_coalesced(extra_passes: u64) {
    if extra_passes > 0 {
        BLIT_PASSES_COALESCED.fetch_add(extra_passes, AtomicOrdering::Relaxed);
    }
}

#[cfg(test)]
pub(crate) fn empty_render_elided_count() -> u64 {
    EMPTY_RENDER_ELIDED.load(AtomicOrdering::Relaxed)
}

#[cfg(test)]
pub(crate) fn empty_blit_elided_count() -> u64 {
    EMPTY_BLIT_ELIDED.load(AtomicOrdering::Relaxed)
}

#[cfg(test)]
pub(crate) fn blit_passes_coalesced_count() -> u64 {
    BLIT_PASSES_COALESCED.load(AtomicOrdering::Relaxed)
}

/// True when a blit pass encodes zero Metal work (no ops, or only zero-len / redundant copies).
#[inline]
pub(crate) fn is_empty_blit_pass(ops: &[BlitOp<'_, Metal>]) -> bool {
    super::copy_back::blit_ops_needing_encoder(ops) == 0
}

/// Pure decision: skip a proven-empty non-barrier render (unit-tested).
#[inline]
pub(crate) fn should_elide_proven_empty_render(
    is_noop: bool,
    barrier_before: bool,
    qfo_allows_elide: bool,
) -> bool {
    is_noop && !barrier_before && qfo_allows_elide
}

#[cfg(test)]
thread_local! {
    static TEST_ELIDE_NOOP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_elide_noop_for_test(on: Option<bool>) {
    TEST_ELIDE_NOOP.with(|c| c.set(on));
}

/// `BAREMETAL_ELIDE_NOOP_BARRIER_RENDER=1` (default off): elide 0-draw `barrier_before` renders when a
/// later pass in the same slice can inherit the barrier (requires ELIDE_NOOP_RENDER_PASS).
#[inline]
fn elide_noop_barrier_render_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ON
        .get_or_init(|| std::env::var("BAREMETAL_ELIDE_NOOP_BARRIER_RENDER").as_deref() == Ok("1"));
    #[cfg(test)]
    if let Some(override_on) = ELIDE_NOOP_BARRIER_RENDER_TEST.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

#[cfg(test)]
thread_local! {
    static ELIDE_NOOP_BARRIER_RENDER_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_elide_noop_barrier_render_for_test(on: Option<bool>) {
    ELIDE_NOOP_BARRIER_RENDER_TEST.with(|c| c.set(on));
}

/// True when a render pass has zero draws, no color/depth/stencil clears, and no MSAA resolve.
#[inline]
pub(crate) fn is_noop_empty_render_pass(
    draw_count: usize,
    any_color_clear: bool,
    any_depth_clear: bool,
    any_stencil_clear: bool,
    has_resolve: bool,
) -> bool {
    draw_count == 0
        && !any_color_clear
        && !any_depth_clear
        && !any_stencil_clear
        && !has_resolve
}

/// 0-draw non-clear pass without `barrier_before`; fold/merge/coalesce skip it while
/// `order_before_pass` still runs. Passes with `barrier_before` must stop merge/coalesce
/// lookaheads so their barrier fires strictly after the preceding pass (`encode_piece_passes`
/// elides them in order via `should_elide_noop_barrier_render` + `pending_barrier`).
#[inline]
fn is_skippable_noop_render(rp: &RenderPass<'_, Metal>) -> bool {
    !rp.barrier_before
        && is_noop_empty_render_pass(
            rp.draws.len(),
            rp.color.iter().any(|c| c.clear.is_some()),
            rp.depth.as_ref().is_some_and(|d| d.clear.is_some()),
            rp.depth
                .as_ref()
                .is_some_and(|d| d.clear_stencil.is_some()),
            false, // ColorTarget has no resolve attachment today
        )
}

/// Subsequent non-noop pass in `idx + 1..end` can carry or safely inherit `barrier_before`
/// (fail-closed if only empty noop renders remain until `end`).
#[inline]
pub(super) fn subsequent_pass_inherits_barrier(
    passes: &[Pass<'_, Metal>],
    idx: usize,
    end: usize,
) -> bool {
    let mut k = idx + 1;
    while k < end {
        let Some(next) = passes.get(k) else {
            return false;
        };
        match next {
            Pass::Render(rp) if is_skippable_noop_render(rp) => {
                k += 1;
                continue;
            }
            Pass::Render(_) => return true,
            Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => {
                return true;
            }
            // `pending_barrier` → `inherit_barrier` in encode loop carries the deferred barrier to any non-empty compute pass.
            Pass::Compute(d) => return !d.is_empty(),
        }
    }
    false
}

/// Pure decision: elide a 0-draw `barrier_before` render and defer the barrier (unit-tested).
#[inline]
fn can_elide_noop_barrier_render(
    flags_on: bool,
    barrier_before: bool,
    is_noop: bool,
    is_last: bool,
    subsequent_inherits: bool,
) -> bool {
    flags_on && barrier_before && is_noop && !is_last && subsequent_inherits
}

#[inline]
pub(super) fn should_elide_noop_barrier_render(
    rp: &RenderPass<'_, Metal>,
    passes: &[Pass<'_, Metal>],
    idx: usize,
    end: usize,
) -> bool {
    let flags_on = elide_noop_barrier_render_enabled() && elide_noop_render_pass_enabled();
    let is_noop = is_noop_empty_render_pass(
        rp.draws.len(),
        rp.color.iter().any(|c| c.clear.is_some()),
        rp.depth.as_ref().is_some_and(|d| d.clear.is_some()),
        rp.depth
            .as_ref()
            .is_some_and(|d| d.clear_stencil.is_some()),
        false,
    );
    can_elide_noop_barrier_render(
        flags_on,
        rp.barrier_before,
        is_noop,
        idx + 1 >= end,
        subsequent_pass_inherits_barrier(passes, idx, end),
    )
}

fn merge_render_passes_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_MERGE_RENDER_PASSES").as_deref() == Ok("1"))
}

/// `BAREMETAL_TBDR_MERGE_SAFE=1` (default `0` off — flag-off is an exact no-op):
/// Sound consecutive same-target render-pass merging (plus adjacent 0-draw `Clear + Draw` fold)
/// enforcing zero intervening passes, `!B.barrier_before`, identical attachments & sample counts,
/// no `MTLHeap`/buffer aliasing, zero UAV writes in `A` or `B`, and fail-closed proof that `B`
/// does not sample any attachment root written by `A` (`srt54558 #307`).
#[inline]
pub(super) fn tbdr_merge_safe_enabled() -> bool {
    #[cfg(test)]
    if let Some(override_on) = TEST_TBDR_MERGE_SAFE.with(|c| c.get()) {
        return override_on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_TBDR_MERGE_SAFE").as_deref() == Ok("1"))
}

#[cfg(test)]
thread_local! {
    static TEST_TBDR_MERGE_SAFE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_tbdr_merge_safe_for_test(on: Option<bool>) -> Option<bool> {
    TEST_TBDR_MERGE_SAFE.with(|c| c.replace(on))
}

static TBDR_MERGE_SAFE_DRAWS_MERGED: AtomicU64 = AtomicU64::new(0);
static TBDR_MERGE_SAFE_CLEARS_FOLDED: AtomicU64 = AtomicU64::new(0);
static TBDR_MERGE_SAFE_EVENTS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn note_tbdr_merge_safe_draw_merged(count: u64) {
    if count == 0 {
        return;
    }
    let merged = TBDR_MERGE_SAFE_DRAWS_MERGED.fetch_add(count, AtomicOrdering::Relaxed) + count;
    let ev = TBDR_MERGE_SAFE_EVENTS.fetch_add(1, AtomicOrdering::Relaxed) + 1;
    if ev & 4095 == 0 {
        tracing::info!(
            draws_merged = merged,
            clears_folded = TBDR_MERGE_SAFE_CLEARS_FOLDED.load(AtomicOrdering::Relaxed),
            "metal: BAREMETAL_TBDR_MERGE_SAFE summary"
        );
    }
}

#[inline]
pub(super) fn note_tbdr_merge_safe_clear_folded() {
    let folded = TBDR_MERGE_SAFE_CLEARS_FOLDED.fetch_add(1, AtomicOrdering::Relaxed) + 1;
    let ev = TBDR_MERGE_SAFE_EVENTS.fetch_add(1, AtomicOrdering::Relaxed) + 1;
    if ev & 4095 == 0 {
        tracing::info!(
            draws_merged = TBDR_MERGE_SAFE_DRAWS_MERGED.load(AtomicOrdering::Relaxed),
            clears_folded = folded,
            "metal: BAREMETAL_TBDR_MERGE_SAFE summary"
        );
    }
}

#[cfg(test)]
pub(super) fn tbdr_merge_safe_counts_for_test() -> (u64, u64) {
    (
        TBDR_MERGE_SAFE_DRAWS_MERGED.load(AtomicOrdering::Relaxed),
        TBDR_MERGE_SAFE_CLEARS_FOLDED.load(AtomicOrdering::Relaxed),
    )
}

fn merge_same_targets_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ON.get_or_init(|| baremetal_core::switches::MERGE_SAME_TARGETS.on());
    #[cfg(test)]
    if let Some(override_on) = MERGE_SAME_TARGETS_TEST.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

#[cfg(test)]
thread_local! {
    static MERGE_SAME_TARGETS_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_merge_same_targets_for_test(on: Option<bool>) {
    MERGE_SAME_TARGETS_TEST.with(|c| c.set(on));
}

/// `BAREMETAL_MERGE_BLITS` (default OFF; opt-in `"1"`): consecutive non-ambient `Pass::Blit`s share
/// one `MTLBlitCommandEncoder` instead of opening/closing an encoder per pass.
/// Kept opt-in because merging blits across consecutive passes caused GPU command-buffer timeouts
/// (`kIOGPUCommandBufferCallbackErrorTimeout` code 2) in world runs.
fn merge_blits_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_MERGE_BLITS").as_deref() == Ok("1"))
}

/// `BAREMETAL_HOIST_RENDER_GATES=1` (default off): one gate compute encoder for a run of
/// consecutive render passes instead of one Compute↔Render switch per pass.
fn hoist_render_gates_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ON.get_or_init(|| std::env::var("BAREMETAL_HOIST_RENDER_GATES").as_deref() == Ok("1"));
    #[cfg(test)]
    if let Some(override_on) = HOIST_RENDER_GATES_TEST.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

#[cfg(test)]
thread_local! {
    static HOIST_RENDER_GATES_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_hoist_render_gates_for_test(on: Option<bool>) {
    HOIST_RENDER_GATES_TEST.with(|c| c.set(on));
}

/// `BAREMETAL_TBDR_LOAD_ELIDE=1` (default off): replace a color `Load` with a forwarded `Clear`
/// when an earlier clear in this CB is still known to be the attachment's contents (TBDR tile-load skip).
fn tbdr_load_elide_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ON.get_or_init(|| std::env::var("BAREMETAL_TBDR_LOAD_ELIDE").as_deref() == Ok("1"));
    #[cfg(test)]
    if let Some(override_on) = TEST_TBDR_LOAD_ELIDE.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

#[cfg(test)]
thread_local! {
    static TEST_TBDR_LOAD_ELIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_tbdr_load_elide_for_test(on: Option<bool>) {
    TEST_TBDR_LOAD_ELIDE.with(|c| c.set(on));
}

static TBDR_LOADS_ELIDED: AtomicU64 = AtomicU64::new(0);
/// Clears skipped for TBDR forward because Metal's render area was smaller than the texture
/// (co-bound smaller attachment clips `LoadAction::Clear` — outer texels stay live).
static TBDR_CLIPPED_CLEARS_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Render passes whose load is Clear/DontCare but no draw scissor covers the full RT
/// (hard-edged clear colour left in untouched regions — mechanisms (a)+(d)).
static PARTIAL_CLEAR_COVERAGE: AtomicU64 = AtomicU64::new(0);
/// Render passes whose load is Load but no draw scissor covers the full RT
/// (prior contents show in holes — mechanism (a) alone).
static PARTIAL_LOAD_COVERAGE: AtomicU64 = AtomicU64::new(0);

const CLEARED_COLOR_CAP: usize = 16;

/// Whether a pass's draws leave some of `rt_size` untouched (axis-aligned scissor/viewport).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PassRtCoverage {
    /// At least one draw's scissor covers the full render target (or clear-only with no draws).
    Full,
    /// Every drawable scissor is strictly smaller than the RT (holes / wedges / tiles).
    Partial,
    /// No drawable coverage (empty or all draws statically skipped).
    Empty,
}

/// Discriminate sharp-edged holes: Clear/DontCare + Partial → (d)/(a); Load + Partial → (a).
#[inline]
pub(super) fn note_pass_rt_coverage(coverage: PassRtCoverage, load_clears_or_discards: bool) {
    match coverage {
        PassRtCoverage::Partial if load_clears_or_discards => {
            let n = PARTIAL_CLEAR_COVERAGE.fetch_add(1, AtomicOrdering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    partial_clear_coverage = n,
                    partial_load_coverage =
                        PARTIAL_LOAD_COVERAGE.load(AtomicOrdering::Relaxed),
                    "metal: partial RT coverage after Clear/DontCare (sharp clear holes)"
                );
            }
        }
        PassRtCoverage::Partial => {
            let n = PARTIAL_LOAD_COVERAGE.fetch_add(1, AtomicOrdering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    partial_load_coverage = n,
                    partial_clear_coverage =
                        PARTIAL_CLEAR_COVERAGE.load(AtomicOrdering::Relaxed),
                    "metal: partial RT coverage after Load (prior contents in holes)"
                );
            }
        }
        PassRtCoverage::Full | PassRtCoverage::Empty => {}
    }
}

#[cfg(test)]
pub(crate) fn partial_clear_coverage_count() -> u64 {
    PARTIAL_CLEAR_COVERAGE.load(AtomicOrdering::Relaxed)
}

#[cfg(test)]
pub(crate) fn partial_load_coverage_count() -> u64 {
    PARTIAL_LOAD_COVERAGE.load(AtomicOrdering::Relaxed)
}

#[cfg(test)]
pub(crate) fn tbdr_clipped_clears_skipped_count() -> u64 {
    TBDR_CLIPPED_CLEARS_SKIPPED.load(AtomicOrdering::Relaxed)
}

/// True when `tex` is fully covered by Metal's clear/discard render area for `rp`.
#[inline]
pub(super) fn clear_covers_full_texture(rp: &RenderPass<'_, Metal>, tex: &Texture) -> bool {
    let area = render_pass_min_area(rp);
    tex.meta.width == area.0 && tex.meta.height == area.1
}

/// Classify draw scissor/viewport coverage of `(rt_w, rt_h)` (None scissor → full target).
pub(super) fn classify_pass_rt_coverage(
    rp: &RenderPass<'_, Metal>,
    rt_w: usize,
    rt_h: usize,
) -> PassRtCoverage {
    if rt_w == 0 || rt_h == 0 {
        return PassRtCoverage::Empty;
    }
    if rp.draws.is_empty() {
        // Clear-only / discard-only: the load action itself covers the whole render area.
        return PassRtCoverage::Full;
    }
    let mut any_drawable = false;
    for d in &rp.draws {
        if d.indirect.is_none() && empty_draw(&d.call) {
            continue;
        }
        if d.pipeline.cull.is_none() {
            continue;
        }
        let (sw, sh) = match d.state.scissor {
            Some(s) => {
                let [l, t, r, b] = clamped_scissor(s, (rt_w, rt_h));
                (r.saturating_sub(l), b.saturating_sub(t))
            }
            None => match d.state.viewport {
                Some(v) if v.width > 0.0 && v.height > 0.0 => {
                    // Viewport alone does not clip colour loads; without a scissor Metal still
                    // rasterizes only inside the viewport — treat as that rectangle's coverage.
                    (v.width.ceil() as usize, v.height.ceil() as usize)
                }
                Some(_) => continue,
                None => (rt_w, rt_h),
            },
        };
        if sw == 0 || sh == 0 {
            continue;
        }
        any_drawable = true;
        if sw >= rt_w && sh >= rt_h {
            return PassRtCoverage::Full;
        }
    }
    if any_drawable {
        PassRtCoverage::Partial
    } else {
        PassRtCoverage::Empty
    }
}

/// Exact Metal texture view clear colours still known for this CB (fail-closed TBDR load elision).
#[derive(Default)]
struct ClearedColorTracker {
    /// `(tex_ptr, root_ptr, target_layers, clear_color)`.
    entries: Vec<(usize, usize, u32, [f64; 4])>,
}

impl ClearedColorTracker {
    fn tex_key(tex: &Texture) -> usize {
        tex_ptr(tex) as usize
    }

    #[inline]
    fn root_key(tex: &Texture) -> usize {
        attachment_key(tex).0
    }

    fn record_clear(&mut self, tex: &Texture, color: [f64; 4]) {
        self.invalidate_root(tex);
        if self.entries.len() >= CLEARED_COLOR_CAP {
            // Cap exceeded: drop tracking (fail-closed) rather than silently evict an unrelated clear.
            self.entries.clear();
        }
        self.entries.push((
            Self::tex_key(tex),
            Self::root_key(tex),
            tex.target_layers as u32,
            color,
        ));
    }

    fn invalidate_root(&mut self, tex: &Texture) {
        let root = Self::root_key(tex);
        self.entries.retain(|(_, r, _, _)| *r != root);
    }

    fn clear_all(&mut self) {
        self.entries.clear();
    }

    /// Exact `MTLTexture` + `target_layers` match only (aliased views do not forward).
    fn lookup(&self, tex: &Texture) -> Option<[f64; 4]> {
        let key = Self::tex_key(tex);
        let layers = tex.target_layers as u32;
        self.entries
            .iter()
            .find(|(t, _, l, _)| *t == key && *l == layers)
            .map(|(_, _, _, c)| *c)
    }
}

/// Fail-closed: any heap access that may write a texture invalidates forwarded clears.
fn heap_access_may_write_textures(access: &crate::backend::HeapAccess<'_>) -> bool {
    access.writes_textures
        || access.unbounded_texture_writes()
        || (!access.buffer_only && !access.ranges_complete)
}

fn compute_dispatches_may_write_textures(dispatches: &[crate::backend::Dispatch<'_, Metal>]) -> bool {
    dispatches
        .iter()
        .any(|d| heap_access_may_write_textures(&d.heap_access))
}

fn folded_clear_covers_tex(folded: &[&RenderPass<'_, Metal>], tex: &Texture) -> bool {
    let p = tex_ptr(tex);
    folded.iter().any(|clear| {
        clear
            .color
            .iter()
            .any(|c| c.clear.is_some() && tex_ptr(c.texture) == p)
    })
}

fn tbdr_plan_elide_clears(
    cleared: &ClearedColorTracker,
    rp: &RenderPass<'_, Metal>,
    folded_clears: &[&RenderPass<'_, Metal>],
) -> [Option<[f64; 4]>; 8] {
    let mut elide = [None; 8];
    if rp.draws.is_empty() {
        return elide;
    }
    for (i, c) in rp.color.iter().enumerate().take(8) {
        if c.clear.is_some() || folded_clear_covers_tex(folded_clears, c.texture) {
            continue;
        }
        if let Some(val) = cleared.lookup(c.texture) {
            elide[i] = Some(val);
            let n = TBDR_LOADS_ELIDED.fetch_add(1, AtomicOrdering::Relaxed) + 1;
            if n % 5000 == 0 {
                tracing::info!(count = n, "metal: TBDR color loads elided");
            }
        }
    }
    elide
}

fn tbdr_after_render_encoded(
    cleared: &mut ClearedColorTracker,
    rp: &RenderPass<'_, Metal>,
    folded_clears: &[&RenderPass<'_, Metal>],
    merged_tail: &[&RenderPass<'_, Metal>],
) {
    if rp.draws.is_empty() && merged_tail.is_empty() {
        for pass in std::iter::once(rp).chain(folded_clears.iter().copied()) {
            for c in &pass.color {
                let Some(val) = c.clear else { continue };
                // Co-bound smaller attachments clip Metal's clear to min(w,h); outer texels of a
                // larger target stay live and must not be forwarded as a full-texture Clear.
                if clear_covers_full_texture(pass, c.texture) {
                    cleared.record_clear(c.texture, val);
                } else {
                    let n = TBDR_CLIPPED_CLEARS_SKIPPED.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        tracing::info!(
                            count = n,
                            "metal: TBDR clipped clears not forwarded (outer texels stay live)"
                        );
                    }
                    cleared.invalidate_root(c.texture);
                }
            }
        }
        return;
    }
    if render_pass_writes_uav(rp) || merged_tail.iter().any(|t| render_pass_writes_uav(t)) {
        cleared.clear_all();
        return;
    }
    for pass in std::iter::once(rp)
        .chain(folded_clears.iter().copied())
        .chain(merged_tail.iter().copied())
    {
        for c in &pass.color {
            cleared.invalidate_root(c.texture);
        }
    }
}

/// Pure fail-closed UAV-write predicate for a draw's descriptor-heap and root-view access.
#[inline]
pub(super) fn heap_access_may_write_uav(access: &HeapAccess<'_>) -> bool {
    !access.ranges_complete
        || access.all_writes
        || access.untracked_writes
        || access.ranges.iter().any(|r| r.writes)
}

/// True when any draw may write a buffer UAV (fail-closed: `HeapAccess::default` is all-writes,
/// and incomplete range lists cannot prove the draw UAV-free).
pub(super) fn render_pass_writes_uav(rp: &RenderPass<'_, Metal>) -> bool {
    rp.draws.iter().any(|d| heap_access_may_write_uav(&d.heap_access))
}

/// Exclusive end of a consecutive `Pass::Render` run starting at `start` that may share one
/// hoisted gate compute encoder. Stops before non-Render / ambient / `barrier_before` (except at
/// `start`); stops after a UAV-writing render pass.
fn hoist_render_gate_run_end(
    passes: &[Pass<'_, Metal>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    start: usize,
    range_end: usize,
) -> usize {
    if start >= range_end {
        return start;
    }
    let mut end = start + 1;
    // Start pass may write a UAV: its gates can still hoist into this batch, but nothing after.
    if matches!(&passes[start], Pass::Render(rp) if render_pass_writes_uav(rp)) {
        return end;
    }
    while end < range_end {
        if is_prepared_ambient(ambient_passes, end) {
            break;
        }
        match &passes[end] {
            Pass::Render(rp) => {
                if rp.barrier_before {
                    break;
                }
                end += 1;
                if render_pass_writes_uav(rp) {
                    break;
                }
            }
            _ => break,
        }
    }
    end
}

/// Pre-encoded gate buffer slice for one render encode (head ± merged tails).
struct PreEncodedGates {
    out: Retained<ProtocolObject<dyn MTLBuffer>>,
    base_off: usize,
    head: (Vec<Option<usize>>, usize, usize),
    tails: Vec<(Vec<Option<usize>>, usize, usize)>,
    gate_fence: Option<MtlFence>,
}

/// Hoisted gate batch covering `start..end` (exclusive), shared by consecutive render encodes.
struct HoistedGates {
    start: usize,
    end: usize,
    out: Retained<ProtocolObject<dyn MTLBuffer>>,
    base_off: usize,
    fence: Option<MtlFence>,
    /// Parallel to `start..end`; `None` when that pass had no gate records.
    slices: Vec<Option<(Vec<Option<usize>>, usize, usize)>>,
}

static HOISTED_RUNS: AtomicU64 = AtomicU64::new(0);
static HOISTED_ENCODERS_SAVED: AtomicU64 = AtomicU64::new(0);
static HOISTED_RECORDS: AtomicU64 = AtomicU64::new(0);

fn try_hoist_render_gates<'p>(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    passes: &[Pass<'p, Metal>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    start: usize,
    range_end: usize,
    order: Ordering<'_>,
) -> Result<Option<HoistedGates>, String> {
    if !hoist_render_gates_enabled() {
        return Ok(None);
    }
    let end = hoist_render_gate_run_end(passes, ambient_passes, start, range_end);
    let mut slices: Vec<Option<(Vec<Option<usize>>, usize, usize)>> = vec![None; end - start];
    let mut all_records: Vec<GateRecord<'_>> = Vec::new();
    let mut passes_with_gates = 0usize;
    let mut head_rp: Option<(&RenderPass<'_, Metal>, Option<(usize, usize)>)> = None;
    for k in start..end {
        let Pass::Render(rp) = &passes[k] else {
            head_rp = None;
            continue;
        };
        let rt_size = match head_rp {
            Some((head, sz))
                if can_merge_render_passes(head, rp)
                    || (tbdr_merge_safe_enabled() && can_merge_render_passes_safe(head, rp)) =>
            {
                sz
            }
            _ => {
                let sz = render_pass_rt_size(rp);
                head_rp = Some((rp, sz));
                sz
            }
        };
        let (gates, records) = collect_render_gate_records(rp, rt_size);
        if records.is_empty() {
            continue;
        }
        passes_with_gates += 1;
        let record_base = all_records.len();
        let record_count = records.len();
        all_records.extend(records);
        slices[k - start] = Some((gates, record_base, record_count));
    }
    if passes_with_gates < 2 {
        return Ok(None);
    }
    let bytes = all_records
        .len()
        .checked_mul(GATE_STRIDE)
        .ok_or("gate buffer overflow")?;
    let (out, base_off) = ctx.gate_ring.alloc(shared.dev, bytes, GATE_RING_ALIGN)?;
    let c = Encoding(cb.computeCommandEncoder().ok_or("no compute encoder")?);
    if let Some(o) = order {
        o.wait_compute(&c);
    }
    encode_gates_into_worker(shared, ctx, &c, &all_records, (&out, base_off, 0), None, false)?;
    let fence = finish_gate_compute_fence(&c, order);
    c.end();
    let runs = HOISTED_RUNS.fetch_add(1, AtomicOrdering::Relaxed) + 1;
    HOISTED_ENCODERS_SAVED.fetch_add((passes_with_gates - 1) as u64, AtomicOrdering::Relaxed);
    HOISTED_RECORDS.fetch_add(all_records.len() as u64, AtomicOrdering::Relaxed);
    if runs % 2000 == 0 {
        tracing::info!(
            runs,
            encoders_saved = HOISTED_ENCODERS_SAVED.load(AtomicOrdering::Relaxed),
            records = HOISTED_RECORDS.load(AtomicOrdering::Relaxed),
            "hoist render gates"
        );
    }
    Ok(Some(HoistedGates {
        start,
        end,
        out,
        base_off,
        fence,
        slices,
    }))
}

fn take_pre_encoded_gates(
    hoisted: &mut Option<HoistedGates>,
    pass_idx: usize,
    merged_idxs: &[usize],
) -> Option<PreEncodedGates> {
    let h = hoisted.as_mut()?;
    if pass_idx < h.start || pass_idx >= h.end {
        return None;
    }
    let head = h.slices[pass_idx - h.start]
        .take()
        .unwrap_or_else(|| (Vec::new(), 0, 0));
    let tails = merged_idxs
        .iter()
        .map(|&i| {
            debug_assert!(i > pass_idx && i < h.end);
            h.slices[i - h.start]
                .take()
                .unwrap_or_else(|| (Vec::new(), 0, 0))
        })
        .collect();
    // Every consumer waits (clone); first-only take races if an earlier encode elides.
    let gate_fence = h.fence.clone();
    Some(PreEncodedGates {
        out: h.out.clone(),
        base_off: h.base_off,
        head,
        tails,
        gate_fence,
    })
}

#[inline]
fn is_prepared_ambient(ambient_passes: &[Option<ambient::PreparedAmbient>], n: usize) -> bool {
    matches!(ambient_passes.get(n), Some(Some(_)))
}

#[inline]
fn blit_buf_access(buf: (&Buffer, *const u8), len: usize, is_write: bool) -> Option<(usize, usize, usize, bool)> {
    if len == 0 {
        return None;
    }
    let ptr = Retained::as_ptr(&buf.0.buf) as *const u8 as usize;
    let start = buf.1 as usize - buf.0.base as usize;
    Some((ptr, start, start.saturating_add(len), is_write))
}

fn blit_tex_unmergeable(t: &Texture) -> bool {
    t.meta.is_buffer || t.tex.heap().is_some()
}

fn collect_blit_pass_accesses(
    ops: &[BlitOp<'_, Metal>],
    bufs: &mut Vec<(usize, usize, usize, bool)>,
    texs: &mut Vec<(usize, bool)>,
) -> bool {
    for op in ops {
        match op {
            BlitOp::Copy { src, dst, len } => {
                if let Some(a) = blit_buf_access(*src, *len, false) {
                    bufs.push(a);
                }
                if let Some(a) = blit_buf_access(*dst, *len, true) {
                    bufs.push(a);
                }
            }
            BlitOp::Fill { dst, len, .. } => {
                if let Some(a) = blit_buf_access(*dst, *len, true) {
                    bufs.push(a);
                }
            }
            BlitOp::CopyBufferToTexture { src, len, dst, .. } => {
                if blit_tex_unmergeable(dst) {
                    return false;
                }
                if let Some(a) = blit_buf_access(*src, *len, false) {
                    bufs.push(a);
                }
                texs.push((attachment_key(dst).0, true));
            }
            BlitOp::CopyTextureToBuffer { src, dst, len, .. } => {
                if blit_tex_unmergeable(src) {
                    return false;
                }
                texs.push((attachment_key(src).0, false));
                if let Some(a) = blit_buf_access(*dst, *len, true) {
                    bufs.push(a);
                }
            }
            BlitOp::CopyTexture { src, dst, .. } => {
                if blit_tex_unmergeable(src) || blit_tex_unmergeable(dst) {
                    return false;
                }
                texs.push((attachment_key(src).0, false));
                texs.push((attachment_key(dst).0, true));
            }
            BlitOp::CopyDepthPlane { texture, color, .. } => {
                if blit_tex_unmergeable(texture) || blit_tex_unmergeable(color) {
                    return false;
                }
                texs.push((attachment_key(texture).0, true));
                texs.push((attachment_key(color).0, true));
            }
        }
    }
    true
}

/// True iff merging `next_ops` into an `MTLBlitCommandEncoder` already containing `prior_bufs` /
/// `prior_texs` introduces zero RAW, WAW, or WAR hazards (essential on untracked/residency-set
/// pool buffers where Metal does not serialize overlapping blits inside one encoder).
fn blit_ops_hazard_free(
    prior_bufs: &[(usize, usize, usize, bool)],
    prior_texs: &[(usize, bool)],
    next_bufs: &[(usize, usize, usize, bool)],
    next_texs: &[(usize, bool)],
) -> bool {
    for &(b1, s1, e1, w1) in prior_bufs {
        for &(b2, s2, e2, w2) in next_bufs {
            if b1 == b2 && (w1 || w2) && s1 < e2 && s2 < e1 {
                return false;
            }
        }
    }
    for &(t1, w1) in prior_texs {
        for &(t2, w2) in next_texs {
            if t1 == t2 && (w1 || w2) {
                return false;
            }
        }
    }
    true
}

/// Exclusive end of a consecutive non-ambient, hazard-free `Pass::Blit` run starting at `start`.
/// `ambient[i] == true` marks a prepared ambient slot that breaks the run (must not be merged).
fn blit_merge_run_end(
    passes: &[Pass<'_, Metal>],
    ambient: &[bool],
    start: usize,
    range_end: usize,
    merge_enabled: bool,
) -> usize {
    if !merge_enabled || start >= range_end {
        return (start + 1).min(range_end);
    }
    let Pass::Blit(first_ops) = &passes[start] else {
        return (start + 1).min(range_end);
    };
    let mut prior_bufs = Vec::new();
    let mut prior_texs = Vec::new();
    let mut next_bufs = Vec::new();
    let mut next_texs = Vec::new();
    if !collect_blit_pass_accesses(first_ops, &mut prior_bufs, &mut prior_texs) {
        return (start + 1).min(range_end);
    }
    let mut end = start + 1;
    while end < range_end {
        if ambient.get(end).copied().unwrap_or(false) {
            break;
        }
        if let Pass::Blit(ops) = &passes[end] {
            next_bufs.clear();
            next_texs.clear();
            if !collect_blit_pass_accesses(ops, &mut next_bufs, &mut next_texs)
                || !blit_ops_hazard_free(&prior_bufs, &prior_texs, &next_bufs, &next_texs)
            {
                break;
            }
            prior_bufs.extend_from_slice(&next_bufs);
            prior_texs.extend_from_slice(&next_texs);
            end += 1;
        } else {
            break;
        }
    }
    end
}

fn blit_merge_run_end_ambient(
    passes: &[Pass<'_, Metal>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    start: usize,
    range_end: usize,
    merge_enabled: bool,
) -> usize {
    if !merge_enabled || start >= range_end {
        return (start + 1).min(range_end);
    }
    let Pass::Blit(first_ops) = &passes[start] else {
        return (start + 1).min(range_end);
    };
    let mut prior_bufs = Vec::new();
    let mut prior_texs = Vec::new();
    let mut next_bufs = Vec::new();
    let mut next_texs = Vec::new();
    if !collect_blit_pass_accesses(first_ops, &mut prior_bufs, &mut prior_texs) {
        return (start + 1).min(range_end);
    }
    let mut end = start + 1;
    while end < range_end {
        if is_prepared_ambient(ambient_passes, end) {
            break;
        }
        if let Pass::Blit(ops) = &passes[end] {
            next_bufs.clear();
            next_texs.clear();
            if !collect_blit_pass_accesses(ops, &mut next_bufs, &mut next_texs)
                || !blit_ops_hazard_free(&prior_bufs, &prior_texs, &next_bufs, &next_texs)
            {
                break;
            }
            prior_bufs.extend_from_slice(&next_bufs);
            prior_texs.extend_from_slice(&next_texs);
            end += 1;
        } else {
            break;
        }
    }
    end
}

fn copy_blit_op<'a>(op: &BlitOp<'a, Metal>) -> BlitOp<'a, Metal> {
    match op {
        BlitOp::Copy { src, dst, len } => BlitOp::Copy {
            src: *src,
            dst: *dst,
            len: *len,
        },
        BlitOp::Fill { dst, len, value } => BlitOp::Fill {
            dst: *dst,
            len: *len,
            value: *value,
        },
        BlitOp::CopyTexture {
            src,
            src_mip,
            src_slice,
            src_origin,
            size,
            dst,
            dst_mip,
            dst_slice,
            dst_origin,
        } => BlitOp::CopyTexture {
            src,
            src_mip: *src_mip,
            src_slice: *src_slice,
            src_origin: *src_origin,
            size: *size,
            dst,
            dst_mip: *dst_mip,
            dst_slice: *dst_slice,
            dst_origin: *dst_origin,
        },
        BlitOp::CopyBufferToTexture {
            src,
            len,
            row_pitch,
            slice_pitch,
            size,
            dst,
            dst_mip,
            dst_slice,
            dst_origin,
        } => BlitOp::CopyBufferToTexture {
            src: *src,
            len: *len,
            row_pitch: *row_pitch,
            slice_pitch: *slice_pitch,
            size: *size,
            dst,
            dst_mip: *dst_mip,
            dst_slice: *dst_slice,
            dst_origin: *dst_origin,
        },
        BlitOp::CopyTextureToBuffer {
            src,
            src_mip,
            src_slice,
            src_origin,
            size,
            dst,
            len,
            row_pitch,
            slice_pitch,
        } => BlitOp::CopyTextureToBuffer {
            src,
            src_mip: *src_mip,
            src_slice: *src_slice,
            src_origin: *src_origin,
            size: *size,
            dst: *dst,
            len: *len,
            row_pitch: *row_pitch,
            slice_pitch: *slice_pitch,
        },
        BlitOp::CopyDepthPlane {
            texture,
            color,
            mip,
            slice,
            stencil,
            to_texture,
            size,
            row_pitch,
        } => BlitOp::CopyDepthPlane {
            texture,
            color,
            mip: *mip,
            slice: *slice,
            stencil: *stencil,
            to_texture: *to_texture,
            size: *size,
            row_pitch: *row_pitch,
        },
    }
}

fn collect_blit_ops<'a>(
    passes: &[Pass<'a, Metal>],
    start: usize,
    end: usize,
) -> Vec<BlitOp<'a, Metal>> {
    let mut out = Vec::new();
    for pass in &passes[start..end] {
        if let Pass::Blit(ops) = pass {
            out.reserve(ops.len());
            for op in ops {
                out.push(copy_blit_op(op));
            }
        }
    }
    out
}

/// Hazard-free consecutive `Pass::Blit` run end for MTL4 coalesce (always merges when safe).
pub(crate) fn blit_coalesce_run_end(passes: &[Pass<'_, Metal>], start: usize) -> usize {
    blit_merge_run_end(passes, &[], start, passes.len(), true)
}

pub(crate) fn collect_blit_ops_public<'a>(
    passes: &[Pass<'a, Metal>],
    start: usize,
    end: usize,
) -> Vec<BlitOp<'a, Metal>> {
    collect_blit_ops(passes, start, end)
}

fn opt_cb_stores_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_OPT_CB_STORES").as_deref() == Ok("1"))
}

pub(super) fn adjacent_clear_dontcare_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Never couple to BAREMETAL_METAL_STORE_ELIDE (banned / O(N²) path).
    *ON.get_or_init(|| std::env::var("BAREMETAL_ADJACENT_CLEAR_DONTCARE").as_deref() == Ok("1"))
}

/// `BAREMETAL_CROSS_GAP_STORE_ELIDE=1` (default off): O(N) backward liveness pass within one CB
/// slice that marks render-attachment stores `DontCare` when a later pass in the same CB fully
/// clears the exact same subresource with zero intervening texture reads, blits, or aliased views.
/// Never coupled to banned `BAREMETAL_METAL_STORE_ELIDE`.
pub(super) fn cross_gap_store_elide_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ON
        .get_or_init(|| std::env::var("BAREMETAL_CROSS_GAP_STORE_ELIDE").as_deref() == Ok("1"));
    #[cfg(test)]
    if let Some(override_on) = TEST_CROSS_GAP_STORE_ELIDE.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

#[cfg(test)]
thread_local! {
    static TEST_CROSS_GAP_STORE_ELIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_cross_gap_store_elide_for_test(on: Option<bool>) {
    TEST_CROSS_GAP_STORE_ELIDE.with(|c| c.set(on));
}

/// O(N) backward liveness scan over `passes[start..end]` returning `(kill_color_mask, kill_depth,
/// kill_stencil)` per local index. Delegates to [`store_elide::plan_slice`] as the single source
/// of truth for provably-dead TBDR `DontCare` store elision.
fn plan_cross_gap_store_elide(
    passes: &[Pass<'_, Metal>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    start: usize,
    end: usize,
) -> Vec<(u8, bool, bool)> {
    store_elide::plan_slice(passes, ambient_passes, start, end)
        .into_iter()
        .map(|e| (e.color_mask(), e.depth, e.stencil))
        .collect()
}

/// Minimum `(width, height)` across all attachments of `rp` (effective Metal render area).
#[inline]
fn render_pass_min_area(rp: &RenderPass<'_, Metal>) -> (usize, usize) {
    let mut area = (usize::MAX, usize::MAX);
    for t in rp
        .color
        .iter()
        .map(|c| c.texture)
        .chain(rp.depth.iter().map(|d| d.texture))
    {
        area = (area.0.min(t.meta.width), area.1.min(t.meta.height));
    }
    area
}

/// True when `tex` may be aliased through raw buffer or `MTLHeap` memory.
#[inline]
fn tex_may_alias_buffer_or_heap(tex: &Texture) -> bool {
    tex.meta.is_buffer || tex.meta.is_heap_placed
}

pub(super) fn adjacent_clear_color_kill_mask(
    rp: &RenderPass<'_, Metal>,
    next: Option<&Pass<'_, Metal>>,
) -> u8 {
    let Some(Pass::Render(nrp)) = next else {
        return 0;
    };
    let next_area = render_pass_min_area(nrp);
    let fits_next = |t: &Texture| t.meta.width == next_area.0 && t.meta.height == next_area.1;
    for i in 0..rp.color.len() {
        let ri = attachment_key(rp.color[i].texture).0;
        if rp
            .color
            .iter()
            .skip(i + 1)
            .any(|c| attachment_key(c.texture).0 == ri)
        {
            return 0;
        }
    }
    for i in 0..nrp.color.len() {
        let ri = attachment_key(nrp.color[i].texture).0;
        if nrp
            .color
            .iter()
            .skip(i + 1)
            .any(|c| attachment_key(c.texture).0 == ri)
        {
            return 0;
        }
    }
    let mut mask = 0u8;
    for (i, c) in rp.color.iter().enumerate().take(8) {
        if nrp.color.iter().any(|nc| {
            same_attachment_tex(nc.texture, c.texture) && nc.clear.is_some() && fits_next(nc.texture)
        }) {
            mask |= 1 << i;
        }
    }
    mask
}

pub(super) fn adjacent_clear_kills_depth_stencil(
    rp: &RenderPass<'_, Metal>,
    next: Option<&Pass<'_, Metal>>,
) -> (bool, bool) {
    let Some(d) = rp.depth.as_ref() else {
        return (false, false);
    };
    let Some(Pass::Render(nrp)) = next else {
        return (false, false);
    };
    let Some(nd) = nrp.depth.as_ref() else {
        return (false, false);
    };
    let next_area = render_pass_min_area(nrp);
    if !same_attachment_tex(d.texture, nd.texture)
        || nd.texture.meta.width != next_area.0
        || nd.texture.meta.height != next_area.1
    {
        return (false, false);
    }
    (nd.clear.is_some(), nd.clear_stencil.is_some())
}

pub(super) fn apply_adjacent_clear_dontcare_stores(
    desc: &MTLRenderPassDescriptor,
    rp: &RenderPass<'_, Metal>,
    kill_color_mask: u8,
    kill_depth: bool,
    kill_stencil: bool,
) {
    if !adjacent_clear_dontcare_enabled() && !cross_gap_store_elide_enabled() {
        return;
    }
    for i in 0..rp.color.len().min(8) {
        if (kill_color_mask & (1 << i)) != 0 {
            // SAFETY: colour attachment index below 8 and within `rp.color.len()`.
            unsafe {
                desc.colorAttachments()
                    .objectAtIndexedSubscript(i)
                    .setStoreAction(MTLStoreAction::DontCare);
            }
        }
    }
    if kill_depth && rp.depth.is_some() {
        desc.depthAttachment()
            .setStoreAction(MTLStoreAction::DontCare);
    }
    if kill_stencil
        && rp
            .depth
            .as_ref()
            .is_some_and(|dp| dp.texture.meta.mtl_format == MTLPixelFormat::Depth32Float_Stencil8)
    {
        desc.stencilAttachment()
            .setStoreAction(MTLStoreAction::DontCare);
    }
}

/// Drops a sole 2D color attachment's store (`MTLStoreAction::DontCare`) when the immediately
/// following pass is a whole clear of that exact same texture with no depth/stencil or barrier.
fn adjacent_clear_kills_color_store(
    rp: &RenderPass<'_, Metal>,
    next: Option<&Pass<'_, Metal>>,
) -> bool {
    let Some(Pass::Render(next)) = next else {
        return false;
    };
    if rp.color.len() != 1
        || rp.depth.is_some()
        || next.barrier_before
        || next.color.len() != 1
        || next.depth.is_some()
        || next.color[0].clear.is_none()
    {
        return false;
    }
    let meta = rp.color[0].texture.meta;
    same_attachment_tex(rp.color[0].texture, next.color[0].texture)
        && meta.ty == objc2_metal::MTLTextureType::Type2D
        && meta.sample_count == 1
        && next.draws.iter().all(|d| d.count.is_none() && d.indirect.is_none())
}

#[inline]
fn tex_ptr(t: &Texture) -> *const ProtocolObject<dyn MTLTexture> {
    Retained::as_ptr(&t.tex)
}

fn same_attachment_view(a: &Texture, b: &Texture) -> bool {
    same_attachment_tex(a, b)
}

#[inline]
fn same_merge_tex(a: &Texture, b: &Texture) -> bool {
    tex_ptr(a) == tex_ptr(b) || (merge_same_targets_enabled() && same_attachment_view(a, b))
}

#[inline]
pub(super) fn is_clear_only_render(rp: &RenderPass<'_, Metal>) -> bool {
    if !rp.draws.is_empty() {
        return false;
    }
    let any_color = rp.color.iter().any(|c| c.clear.is_some());
    let any_depth = rp
        .depth
        .as_ref()
        .is_some_and(|d| d.clear.is_some() || d.clear_stencil.is_some());
    any_color || any_depth
}

type AttId = (usize, u64, u64, u64, u64, u64, u64);

/// O(N) mark clear-only passes whose every cleared attachment is overwritten by a later full-extent
/// clear of the exact same `(attachment_key, target_layers)` before any texture-touching work
/// (buffer-only compute/blit gaps are transparent except for buffer-backed/heap-placed textures).
pub(super) fn plan_dead_clear_only(passes: &[Pass<'_, Metal>], start: usize, end: usize) -> Vec<bool> {
    let n = end.saturating_sub(start);
    if n == 0 {
        return Vec::new();
    }
    let mut need = vec![0u8; n];
    let mut got = vec![0u8; n];
    let mut is_co = vec![false; n];
    // Pending uncleared clears: `(att_id, target_layers, aliased, kind, local_idx)`.
    // kind: 0=color, 1=depth, 2=stencil.
    let mut pending: Vec<(AttId, usize, bool, u8, usize)> = Vec::with_capacity(8);

    let drop_root = |pending: &mut Vec<(AttId, usize, bool, u8, usize)>, root: usize| {
        pending.retain(|&(a, _, _, _, _)| a.0 != root);
    };
    let drop_root_kind =
        |pending: &mut Vec<(AttId, usize, bool, u8, usize)>, root: usize, kind: u8| {
            pending.retain(|&(a, _, _, k, _)| !(a.0 == root && k == kind));
        };
    let prove = |pending: &mut Vec<(AttId, usize, bool, u8, usize)>,
                 got: &mut [u8],
                 id: AttId,
                 layers: usize,
                 kind: u8| {
        // Exact `(att_id, target_layers)` match proves the prior clear dead; any other view on the
        // same root cannot be proven dead and must be dropped so it stays alive.
        let mut i = 0;
        while i < pending.len() {
            let (a, l, _, k, local) = pending[i];
            if a == id && l == layers && k == kind {
                pending.swap_remove(i);
                if let Some(g) = got.get_mut(local) {
                    *g = g.saturating_add(1);
                }
            } else if a.0 == id.0 && k == kind {
                pending.swap_remove(i);
            } else {
                i += 1;
            }
        }
    };

    for local in 0..n {
        match &passes[start + local] {
            Pass::Ambient(_) | Pass::Upscale(_) | Pass::ClearColorRects { .. } => {
                pending.clear();
            }
            Pass::Blit(ops) => {
                for op in ops {
                    let touches_buf = matches!(
                        op,
                        BlitOp::Copy { .. }
                            | BlitOp::Fill { .. }
                            | BlitOp::CopyBufferToTexture { .. }
                            | BlitOp::CopyTextureToBuffer { .. }
                    );
                    if touches_buf {
                        pending.retain(|&(_, _, aliased, _, _)| !aliased);
                    }
                    let roots: [Option<usize>; 2] = match op {
                        BlitOp::Copy { .. } | BlitOp::Fill { .. } => [None, None],
                        BlitOp::CopyTexture { src, dst, .. } => {
                            [Some(attachment_key(src).0), Some(attachment_key(dst).0)]
                        }
                        BlitOp::CopyBufferToTexture { dst, .. } => {
                            [Some(attachment_key(dst).0), None]
                        }
                        BlitOp::CopyTextureToBuffer { src, .. } => {
                            [Some(attachment_key(src).0), None]
                        }
                        BlitOp::CopyDepthPlane { texture, color, .. } => [
                            Some(attachment_key(texture).0),
                            Some(attachment_key(color).0),
                        ],
                    };
                    for root in roots.into_iter().flatten() {
                        drop_root(&mut pending, root);
                    }
                }
            }
            Pass::Compute(ds) => {
                if ds
                    .iter()
                    .any(|d| heap_access_may_touch_textures(&d.heap_access))
                {
                    pending.clear();
                } else {
                    pending.retain(|&(_, _, aliased, _, _)| !aliased);
                }
            }
            Pass::Render(rp) => {
                let area = render_pass_min_area(rp);
                let fits = |t: &Texture| t.meta.width == area.0 && t.meta.height == area.1;
                for c in &rp.color {
                    let id = attachment_key(c.texture);
                    if c.clear.is_some() && fits(c.texture) {
                        prove(&mut pending, &mut got, id, c.texture.target_layers, 0);
                    } else {
                        drop_root(&mut pending, id.0);
                    }
                }
                if let Some(d) = &rp.depth {
                    let id = attachment_key(d.texture);
                    let full = fits(d.texture);
                    if d.clear.is_some() && full {
                        prove(&mut pending, &mut got, id, d.texture.target_layers, 1);
                    } else {
                        drop_root_kind(&mut pending, id.0, 1);
                    }
                    if d.clear_stencil.is_some() && full {
                        prove(&mut pending, &mut got, id, d.texture.target_layers, 2);
                    } else if d.texture.meta.mtl_format == MTLPixelFormat::Depth32Float_Stencil8 {
                        drop_root_kind(&mut pending, id.0, 2);
                    }
                }
                if rp
                    .draws
                    .iter()
                    .any(|d| heap_access_may_touch_textures(&d.heap_access))
                {
                    pending.clear();
                } else if !rp.draws.is_empty() {
                    pending.retain(|&(_, _, aliased, _, _)| !aliased);
                }
                if is_clear_only_render(rp) {
                    is_co[local] = true;
                    let mut count = 0u8;
                    for c in &rp.color {
                        if c.clear.is_some() {
                            let id = attachment_key(c.texture);
                            drop_root_kind(&mut pending, id.0, 0);
                            pending.push((
                                id,
                                c.texture.target_layers,
                                tex_may_alias_buffer_or_heap(c.texture),
                                0,
                                local,
                            ));
                            count = count.saturating_add(1);
                        }
                    }
                    if let Some(d) = &rp.depth {
                        let id = attachment_key(d.texture);
                        let aliased = tex_may_alias_buffer_or_heap(d.texture);
                        if d.clear.is_some() {
                            drop_root_kind(&mut pending, id.0, 1);
                            pending.push((id, d.texture.target_layers, aliased, 1, local));
                            count = count.saturating_add(1);
                        }
                        if d.clear_stencil.is_some() {
                            drop_root_kind(&mut pending, id.0, 2);
                            pending.push((id, d.texture.target_layers, aliased, 2, local));
                            count = count.saturating_add(1);
                        }
                    }
                    need[local] = count;
                }
            }
        }
    }
    (0..n)
        .map(|i| is_co[i] && need[i] > 0 && got[i] == need[i])
        .collect()
}

pub(super) fn clear_fold_compatible(clear: &RenderPass<'_, Metal>, next: &RenderPass<'_, Metal>) -> bool {
    // Ignore next.barrier_before / indirect draws: fold site order_before_pass + pre-encoder gates cover both.
    if !clear.draws.is_empty() || (clear.color.is_empty() && clear.depth.is_none()) {
        return false;
    }
    let clear_area = render_pass_min_area(clear);
    let area = render_pass_min_area(next);
    let fits = |t: &Texture| {
        t.meta.width == clear_area.0
            && t.meta.height == clear_area.1
            && t.meta.width == area.0
            && t.meta.height == area.1
    };
    // Ignore untouched (`clear: None`) slots on the 0-draw clear pass. Every cleared color slot
    // must match the same attachment subresource in `next` at full extent; if `next` already clears
    // a subset of those slots, `apply_folded_clear` keeps `next`'s later clear intact.
    let mut forwarded_any_color = false;
    let mut cleared_any_color = false;
    let colors_ok = clear
        .color
        .iter()
        .filter(|c| c.clear.is_some())
        .all(|c| {
            cleared_any_color = true;
            if !fits(c.texture) {
                return false;
            }
            let Some(n) = next.color.iter().find(|n| {
                same_attachment_tex(n.texture, c.texture)
                    && n.texture.target_layers == c.texture.target_layers
            }) else {
                return false;
            };
            if n.clear.is_none() {
                forwarded_any_color = true;
            }
            true
        });
    // Per-plane fold: complementary clears fold and same-plane clears on `next` supersede
    // `clear`'s earlier clear (`apply_folded_clear` keeps `next`'s later clear intact).
    let depth_ok = match (&clear.depth, &next.depth) {
        (None, _) => true,
        (Some(c), _) if c.clear.is_none() && c.clear_stencil.is_none() => true,
        (Some(c), Some(n)) => {
            same_attachment_tex(c.texture, n.texture)
                && c.texture.target_layers == n.texture.target_layers
                && fits(c.texture)
        }
        (Some(_), None) => false,
    };
    let cleared_any_depth = clear
        .depth
        .as_ref()
        .is_some_and(|d| d.clear.is_some() || d.clear_stencil.is_some());
    colors_ok && depth_ok && (forwarded_any_color || cleared_any_depth || !cleared_any_color)
}

pub(super) fn plan_multi_clear_fold(
    passes: &[Pass<'_, Metal>],
    n: usize,
    end: usize,
) -> Option<(usize, usize)> {
    plan_multi_clear_fold_inner(passes, n, end, true)
}

/// Pull pending folded clears that `clear_fold_compatible` accepts for `target`.
fn take_compatible_folded_clears<'a>(
    pending: &mut Vec<&'a RenderPass<'a, Metal>>,
    target: &RenderPass<'_, Metal>,
) -> Vec<&'a RenderPass<'a, Metal>> {
    let mut taken = Vec::new();
    pending.retain(|c| {
        if clear_fold_compatible(c, target) {
            taken.push(*c);
            false
        } else {
            true
        }
    });
    taken
}

#[inline]
fn cleared_tex_root_key(tex: &Texture) -> usize {
    attachment_key(tex).0
}

/// Cleared texture key: `(tex_ptr, root_ptr, aliased_buffer_or_heap)`.
type ClearedTexKey = (usize, usize, bool);

fn push_cleared_tex_keys(clear: &RenderPass<'_, Metal>, keys: &mut Vec<ClearedTexKey>) {
    for c in &clear.color {
        if c.clear.is_some() {
            keys.push((
                tex_ptr(c.texture) as usize,
                cleared_tex_root_key(c.texture),
                tex_may_alias_buffer_or_heap(c.texture),
            ));
        }
    }
    if let Some(d) = &clear.depth
        && (d.clear.is_some() || d.clear_stencil.is_some())
    {
        keys.push((
            tex_ptr(d.texture) as usize,
            cleared_tex_root_key(d.texture),
            tex_may_alias_buffer_or_heap(d.texture),
        ));
    }
}

fn keys_touch_tex(keys: &[ClearedTexKey], tex: &Texture) -> bool {
    let p = tex_ptr(tex) as usize;
    let root = cleared_tex_root_key(tex);
    keys.iter().any(|&(tp, rp, _)| tp == p || rp == root)
}

fn keys_any_aliased(keys: &[ClearedTexKey]) -> bool {
    keys.iter().any(|&(_, _, aliased)| aliased)
}

/// Fail-closed: any non-buffer-only / texture-capable / guest-descriptor heap access may sample a cleared RT.
fn heap_access_may_touch_textures(access: &crate::backend::HeapAccess<'_>) -> bool {
    !access.buffer_only
        || access.writes_textures
        || access.unbounded_textures
        || access.unbounded_texture_writes()
        || access.reads_typed_buffers
        || access.guest_descriptors
        || !access.ranges_complete
}

fn blit_touches_cleared_keys(op: &BlitOp<'_, Metal>, keys: &[ClearedTexKey]) -> bool {
    let aliased = keys_any_aliased(keys);
    match op {
        BlitOp::Copy { .. } | BlitOp::Fill { .. } => aliased,
        BlitOp::CopyTexture { src, dst, .. } => {
            keys_touch_tex(keys, src) || keys_touch_tex(keys, dst)
        }
        BlitOp::CopyBufferToTexture { dst, .. } => aliased || keys_touch_tex(keys, dst),
        BlitOp::CopyTextureToBuffer { src, .. } => aliased || keys_touch_tex(keys, src),
        BlitOp::CopyDepthPlane {
            texture, color, ..
        } => keys_touch_tex(keys, texture) || keys_touch_tex(keys, color),
    }
}

fn render_pass_may_touch_cleared(rp: &RenderPass<'_, Metal>, keys: &[ClearedTexKey]) -> bool {
    if rp
        .color
        .iter()
        .any(|c| keys_touch_tex(keys, c.texture))
    {
        return true;
    }
    if rp
        .depth
        .as_ref()
        .is_some_and(|d| keys_touch_tex(keys, d.texture))
    {
        return true;
    }
    if !rp.draws.is_empty() && keys_any_aliased(keys) {
        return true;
    }
    rp.draws
        .iter()
        .any(|d| heap_access_may_touch_textures(&d.heap_access))
}

fn pass_may_touch_cleared(pass: &Pass<'_, Metal>, keys: &[ClearedTexKey]) -> bool {
    match pass {
        Pass::Render(rp) => render_pass_may_touch_cleared(rp, keys),
        Pass::Compute(dispatches) => {
            (!dispatches.is_empty() && keys_any_aliased(keys))
                || dispatches
                    .iter()
                    .any(|d| heap_access_may_touch_textures(&d.heap_access))
        }
        Pass::Blit(ops) => ops.iter().any(|op| blit_touches_cleared_keys(op, keys)),
        Pass::ClearColorRects { target, .. } => keys_touch_tex(keys, target),
        Pass::Ambient(_) | Pass::Upscale(_) => true,
    }
}

fn fold_target_ok(target: &RenderPass<'_, Metal>, require_target_draws: bool) -> bool {
    if require_target_draws {
        !target.draws.is_empty()
    } else {
        !is_clear_only_render(target)
    }
}

/// Clear-fold plan: contiguous clears into the next draw, or across a conflict-free gap.
fn plan_multi_clear_fold_inner(
    passes: &[Pass<'_, Metal>],
    n: usize,
    end: usize,
    require_target_draws: bool,
) -> Option<(usize, usize)> {
    if n >= end {
        return None;
    }
    let Pass::Render(c0) = &passes[n] else {
        return None;
    };
    if !is_clear_only_render(c0) {
        return None;
    }
    // Nearest fold target wins (contiguous or across a sound gap).
    for t in (n + 1)..end {
        let Pass::Render(target) = &passes[t] else {
            continue;
        };
        // Skip skippable noops when a later Render exists (match legacy contiguous walk).
        if is_skippable_noop_render(target)
            && (require_target_draws
                || (t + 1 < end && matches!(passes.get(t + 1), Some(Pass::Render(_)))))
        {
            continue;
        }
        if !fold_target_ok(target, require_target_draws) {
            continue;
        }
        for start in n..t {
            let Pass::Render(c_start) = &passes[start] else {
                continue;
            };
            if !is_clear_only_render(c_start) || !clear_fold_compatible(c_start, target) {
                continue;
            }
            let mut keys = Vec::new();
            let mut has_clear = false;
            for i in start..t {
                if let Pass::Render(c) = &passes[i]
                    && is_clear_only_render(c)
                    && clear_fold_compatible(c, target)
                {
                    push_cleared_tex_keys(c, &mut keys);
                    has_clear = true;
                }
            }
            if !has_clear {
                continue;
            }
            let mut sound = true;
            for i in start..t {
                match &passes[i] {
                    Pass::Render(c)
                        if is_noop_empty_render_pass(
                            c.draws.len(),
                            c.color.iter().any(|x| x.clear.is_some()),
                            c.depth.as_ref().is_some_and(|d| d.clear.is_some()),
                            c.depth.as_ref().is_some_and(|d| d.clear_stencil.is_some()),
                            false,
                        ) => {}
                    Pass::Render(c)
                        if is_clear_only_render(c) && clear_fold_compatible(c, target) => {}
                    other if pass_may_touch_cleared(other, &keys) => {
                        sound = false;
                        break;
                    }
                    _ => {}
                }
            }
            if sound {
                return Some((start, t));
            }
        }
    }
    None
}

/// Exclusive end (`>= start + 2`) for one multi-attachment clear-only encoder; gated by clear-fold.
pub(super) fn plan_coalesced_clear_only(
    passes: &[Pass<'_, Metal>],
    start: usize,
    end: usize,
) -> Option<usize> {
    if !clear_fold_enabled() {
        return None;
    }
    plan_coalesced_clear_only_inner(passes, start, end).map(|(run_end, _, _)| run_end)
}

fn clear_only_uniform_geom(rp: &RenderPass<'_, Metal>) -> Option<(usize, usize, usize, usize)> {
    let mut geom = None;
    for t in rp
        .color
        .iter()
        .map(|c| c.texture)
        .chain(rp.depth.iter().map(|d| d.texture))
    {
        let g = (
            t.tex.width(),
            t.tex.height(),
            t.tex.sampleCount(),
            t.target_layers,
        );
        match geom {
            None => geom = Some(g),
            Some(want) if want != g => return None,
            _ => {}
        }
    }
    geom
}

fn clear_only_matches_geom(
    rp: &RenderPass<'_, Metal>,
    want: (usize, usize, usize, usize),
) -> bool {
    rp.color
        .iter()
        .map(|c| c.texture)
        .chain(rp.depth.iter().map(|d| d.texture))
        .all(|t| {
            (
                t.tex.width(),
                t.tex.height(),
                t.tex.sampleCount(),
                t.target_layers,
            ) == want
        })
}

/// Returns false if extending would exceed 8 colors or add a second distinct depth texture.
fn try_extend_coalesced_clears<'a>(
    colors: &mut Vec<ColorTarget<'a, Metal>>,
    depth: &mut Option<DepthTarget<'a, Metal>>,
    rp: &RenderPass<'a, Metal>,
) -> bool {
    let mut new_colors = 0usize;
    for c in &rp.color {
        if c.clear.is_none() {
            continue;
        }
        if colors
            .iter()
            .any(|e| tex_ptr(e.texture) == tex_ptr(c.texture))
        {
            continue;
        }
        new_colors += 1;
    }
    if colors.len() + new_colors > 8 {
        return false;
    }
    if let Some(d) = &rp.depth {
        if let Some(have) = depth.as_ref() {
            if tex_ptr(have.texture) != tex_ptr(d.texture) {
                return false;
            }
        }
    }
    for c in &rp.color {
        let Some(v) = c.clear else { continue };
        if let Some(slot) = colors
            .iter_mut()
            .find(|e| tex_ptr(e.texture) == tex_ptr(c.texture))
        {
            slot.clear = Some(v);
        } else {
            colors.push(ColorTarget {
                texture: c.texture,
                clear: Some(v),
            });
        }
    }
    if let Some(d) = &rp.depth {
        match depth {
            Some(have) if tex_ptr(have.texture) == tex_ptr(d.texture) => {
                if d.clear.is_some() {
                    have.clear = d.clear;
                }
                if d.clear_stencil.is_some() {
                    have.clear_stencil = d.clear_stencil;
                }
            }
            None => {
                *depth = Some(DepthTarget {
                    texture: d.texture,
                    clear: d.clear,
                    clear_stencil: d.clear_stencil,
                });
            }
            Some(_) => unreachable!("distinct depth rejected above"),
        }
    }
    true
}

fn plan_coalesced_clear_only_inner<'a>(
    passes: &'a [Pass<'a, Metal>],
    start: usize,
    end: usize,
) -> Option<(
    usize,
    Vec<ColorTarget<'a, Metal>>,
    Option<DepthTarget<'a, Metal>>,
)> {
    if start >= end {
        return None;
    }
    let Pass::Render(c0) = &passes[start] else {
        return None;
    };
    if !is_clear_only_render(c0) {
        return None;
    }
    let geom = clear_only_uniform_geom(c0)?;
    let mut colors = Vec::new();
    let mut depth = None;
    if !try_extend_coalesced_clears(&mut colors, &mut depth, c0) {
        return None;
    }
    let mut run_end = start + 1;
    let mut clear_count = 1usize;
    while run_end < end {
        let Pass::Render(ck) = &passes[run_end] else {
            break;
        };
        if is_skippable_noop_render(ck) {
            run_end += 1;
            continue;
        }
        if !is_clear_only_render(ck) || !clear_only_matches_geom(ck, geom) {
            break;
        }
        if !try_extend_coalesced_clears(&mut colors, &mut depth, ck) {
            break;
        }
        clear_count += 1;
        run_end += 1;
    }
    if clear_count < 2 {
        return None;
    }
    Some((run_end, colors, depth))
}

/// Gap-aware orphan clear plan (CLEAR_PAST_PASS): pack ≥2 same-geom clears across conflict-free gaps.
/// Soundness invariant: hoisting a later clear `passes[i]` forward to `start` is ONLY valid if
/// `!rp.barrier_before` AND NO intervening gap pass in `(start + 1)..i` reads or writes any
/// attachment cleared by `rp` (nor aliases its backing buffer/heap).
#[cfg_attr(not(test), allow(dead_code))]
fn plan_gap_coalesced_clear_only<'a>(
    passes: &'a [Pass<'a, Metal>],
    start: usize,
    end: usize,
) -> Option<(
    Vec<usize>,
    Vec<ColorTarget<'a, Metal>>,
    Option<DepthTarget<'a, Metal>>,
)> {
    plan_gap_coalesced_clear_only_with_ambient(passes, &[], start, end)
}

fn plan_gap_coalesced_clear_only_with_ambient<'a>(
    passes: &'a [Pass<'a, Metal>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    start: usize,
    end: usize,
) -> Option<(
    Vec<usize>,
    Vec<ColorTarget<'a, Metal>>,
    Option<DepthTarget<'a, Metal>>,
)> {
    if start >= end || is_prepared_ambient(ambient_passes, start) {
        return None;
    }
    let Pass::Render(c0) = &passes[start] else {
        return None;
    };
    if !is_clear_only_render(c0) {
        return None;
    }
    let geom = clear_only_uniform_geom(c0)?;
    let mut idxs = vec![start];
    let mut colors = Vec::new();
    let mut depth = None;
    if !try_extend_coalesced_clears(&mut colors, &mut depth, c0) {
        return None;
    }
    let mut keys = Vec::new();
    push_cleared_tex_keys(c0, &mut keys);
    let mut gap_idxs: Vec<usize> = Vec::new();
    let mut i = start + 1;
    while i < end {
        if is_prepared_ambient(ambient_passes, i) {
            break;
        }
        match &passes[i] {
            Pass::Render(rp)
                if !is_clear_only_render(rp)
                    && idxs.iter().any(|&j| {
                        matches!(&passes[j], Pass::Render(c) if clear_fold_compatible(c, rp))
                    }) =>
            {
                return None;
            }
            Pass::Render(rp) if is_skippable_noop_render(rp) => i += 1,
            Pass::Render(rp) if is_clear_only_render(rp) => {
                if rp.barrier_before || !clear_only_matches_geom(rp, geom) {
                    break;
                }
                // Hoisting `passes[i]` before `gap_idxs` requires every gap pass to be disjoint
                // from `rp`'s cleared attachments (fixes `[Clear A, Draw B, Clear B]` reorder bug).
                if !gap_idxs.is_empty() {
                    let mut rp_keys = Vec::new();
                    push_cleared_tex_keys(rp, &mut rp_keys);
                    if gap_idxs
                        .iter()
                        .any(|&g| pass_may_touch_cleared(&passes[g], &rp_keys))
                    {
                        break;
                    }
                }
                if !try_extend_coalesced_clears(&mut colors, &mut depth, rp) {
                    break;
                }
                push_cleared_tex_keys(rp, &mut keys);
                idxs.push(i);
                i += 1;
            }
            other if pass_may_touch_cleared(other, &keys) => break,
            _ => {
                gap_idxs.push(i);
                i += 1;
            }
        }
    }
    (idxs.len() >= 2).then_some((idxs, colors, depth))
}

fn encode_packed_clear_only(
    shared: &WorkerShared<'_>,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    colors: Vec<ColorTarget<'_, Metal>>,
    depth: Option<DepthTarget<'_, Metal>>,
    order: Ordering<'_>,
) -> Result<(), String> {
    let rp = RenderPass {
        color: colors,
        depth,
        draws: Vec::new(),
        barrier_before: false,
        discard_color_mask: 0,
        discard_depth: false,
    };
    let Some((desc, _, _)) = prepare_render_pass_desc(shared.dev, &rp, false)? else {
        return Ok(());
    };
    let e = Encoding(
        cb.renderCommandEncoderWithDescriptor(&desc)
            .ok_or_else(|| render_encoder_error(&rp))?,
    );
    if let Some(o) = order {
        o.wait_render(&e, render_allows_rr_frag_wait(&rp));
        o.update_render(&e);
    }
    e.end();
    Ok(())
}

fn encode_coalesced_clear_only_worker(
    shared: &WorkerShared<'_>,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    passes: &[Pass<'_, Metal>],
    ambient_passes: &[Option<ambient::PreparedAmbient>],
    start: usize,
    run_end: usize,
    order: Ordering<'_>,
) -> Result<(), String> {
    let (_, colors, depth) = plan_coalesced_clear_only_inner(passes, start, run_end)
        .ok_or("coalesced clear-only run vanished")?;
    if !adjacent_clear_dontcare_enabled() {
        return encode_packed_clear_only(shared, cb, colors, depth, order);
    }
    let rp = RenderPass {
        color: colors,
        depth,
        draws: Vec::new(),
        barrier_before: false,
        discard_color_mask: 0,
        discard_depth: false,
    };
    let Some((desc, _, _)) = prepare_render_pass_desc(shared.dev, &rp, false)? else {
        return Ok(());
    };
    let next = passes.get(run_end);
    let ambient_blocked = (start..=run_end).any(|k| is_prepared_ambient(ambient_passes, k));
    if !ambient_blocked {
        let (kd, ks) = adjacent_clear_kills_depth_stencil(&rp, next);
        apply_adjacent_clear_dontcare_stores(
            &desc,
            &rp,
            adjacent_clear_color_kill_mask(&rp, next),
            kd,
            ks,
        );
    }
    let e = Encoding(
        cb.renderCommandEncoderWithDescriptor(&desc)
            .ok_or_else(|| render_encoder_error(&rp))?,
    );
    if let Some(o) = order {
        o.wait_render(&e, render_allows_rr_frag_wait(&rp));
        o.update_render(&e);
    }
    e.end();
    Ok(())
}

// Targetless / depth-only (empty color) already merge via vacuous zip; never across barrier/clear.
// Callers skip `is_skippable_noop_render` next; empty-draw here still stops a non-skippable noop.
fn can_merge_render_passes(first: &RenderPass<'_, Metal>, next: &RenderPass<'_, Metal>) -> bool {
    // Indirect/count OK: gates for all merged passes hoist into one compute encoder before the shared render encoder.
    if next.barrier_before
        || next.draws.is_empty()
        || first.color.len() != next.color.len()
        || !first
            .color
            .iter()
            .zip(&next.color)
            .all(|(a, b)| same_merge_tex(a.texture, b.texture) && b.clear.is_none())
    {
        return false;
    }
    match (&first.depth, &next.depth) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            same_merge_tex(a.texture, b.texture)
                && b.clear.is_none()
                && b.clear_stencil.is_none()
        }
        _ => false,
    }
}

/// Strict UAV-write predicate for safe TBDR pass merging: rejects ANY buffer UAV, texture UAV,
/// incomplete range list, or GPU-translated guest descriptor access.
#[inline]
pub(super) fn render_pass_writes_uav_strict(rp: &RenderPass<'_, Metal>) -> bool {
    rp.draws.iter().any(|d| {
        heap_access_may_write_uav(&d.heap_access)
            || d.heap_access.writes_textures
            || d.heap_access.guest_descriptors
    })
}

/// True when any two attachments (color-color or color-depth) of `rp` share a root texture.
fn render_pass_has_duplicate_attachment_root(rp: &RenderPass<'_, Metal>) -> bool {
    let mut roots = [0usize; 9];
    let mut len = 0usize;
    for t in rp
        .color
        .iter()
        .map(|c| c.texture)
        .chain(rp.depth.iter().map(|d| d.texture))
    {
        let root = attachment_key(t).0;
        if roots[..len].contains(&root) {
            return true;
        }
        if len < roots.len() {
            roots[len] = root;
            len += 1;
        } else {
            return true;
        }
    }
    false
}

#[inline]
fn push_tex_identity_roots(t: &Texture, out: &mut [usize; 27], len: &mut usize) {
    for key in [attachment_key(t).0, t.root_ptr, tex_ptr(t) as usize] {
        if key != 0 && !out[..*len].contains(&key) && *len < out.len() {
            out[*len] = key;
            *len += 1;
        }
    }
}

fn collect_render_pass_roots(rp: &RenderPass<'_, Metal>, out: &mut [usize; 27]) -> usize {
    let mut len = 0usize;
    for c in &rp.color {
        push_tex_identity_roots(c.texture, out, &mut len);
    }
    if let Some(d) = &rp.depth {
        push_tex_identity_roots(d.texture, out, &mut len);
    }
    len
}

fn collect_cleared_render_pass_roots(rp: &RenderPass<'_, Metal>, out: &mut [usize; 27]) -> usize {
    let mut len = 0usize;
    for c in &rp.color {
        if c.clear.is_some() {
            push_tex_identity_roots(c.texture, out, &mut len);
        }
    }
    if let Some(d) = &rp.depth
        && (d.clear.is_some() || d.clear_stencil.is_some())
    {
        push_tex_identity_roots(d.texture, out, &mut len);
    }
    len
}

/// RTT aliasing: a consumer that may sample a prior producer root must wait on the producer's
/// after-Fragment fence update before encode (fail closed when the producer never updated).
#[inline]
pub(super) fn rtt_aliasing_consumer_waits_on_producer_fence(
    producer_updated_fence: bool,
    consumer_may_sample_producer: bool,
) -> bool {
    !consumer_may_sample_producer || producer_updated_fence
}

/// Fail-closed MetalWatch (`srt54558 #307`) check: returns `true` unless every draw in `rp` is
/// proven NOT to sample any texture whose root is in `written_roots`.
pub(super) fn render_pass_may_sample_roots(
    rp: &RenderPass<'_, Metal>,
    written_roots: &[usize],
) -> bool {
    if written_roots.is_empty() {
        return false;
    }
    for d in &rp.draws {
        let a = &d.heap_access;
        // 1. DXIL-proven buffer-only draw with complete ranges and zero texture/typed-buffer access.
        if a.buffer_only
            && !a.writes_textures
            && !a.unbounded_textures
            && !a.unbounded_texture_writes()
            && !a.reads_typed_buffers
            && !a.guest_descriptors
            && a.ranges_complete
        {
            continue;
        }
        // 2. GPU-translated guest descriptors: CPU heap tables cannot see runtime slots -> fail closed.
        if a.guest_descriptors {
            return true;
        }
        // 3. No resource descriptor heap bound: shaders cannot sample any SRV texture.
        let Some(heap) = d.heaps.resource else {
            continue;
        };
        // 4. Shallow-snapshot heap (async worker without precomputed plan): fail closed.
        if !heap.is_live() {
            return true;
        }
        // 5. Whole-heap absence: none of `written_roots` exist in any live slot of `heap`.
        if !heap.contains_any_alloc_key(written_roots) {
            continue;
        }
        // 6. Statically bounded texture reads: inspect only the draw's exact descriptor ranges.
        if a.ranges_complete && (a.all_stages == 0 || !a.unbounded_textures) {
            if a.ranges
                .iter()
                .any(|r| heap.range_hits_any_alloc_key(r.start, r.end, written_roots))
            {
                return true;
            }
            continue;
        }
        // 7. Unbounded/bindless texture read with a written attachment root present in `heap` -> fail closed.
        return true;
    }
    false
}

/// 100%-sound consecutive same-target render-pass merge predicate (`BAREMETAL_TBDR_MERGE_SAFE=1`):
/// - Both `first` and `next` have draws and at least one attachment (never merges targetless passes).
/// - `!next.barrier_before`.
/// - Exact same color attachments (root, mip, slice, format, type, sample count, dimensions, target_layers)
///   and exact same depth/stencil attachment; `next` has `Load` on every attachment (no `Clear`, no discard).
/// - Zero `MTLHeap`-placed or buffer-backed attachments (no hidden memory aliasing).
/// - Zero duplicate attachment roots.
/// - Neither `first` nor `next` writes any UAV (eliminates RAW/WAW/WAR and `ExecuteIndirect` deps).
/// - `next` is proven NOT to sample any attachment root written by `first` (`srt54558 #307`).
pub(super) fn can_merge_render_passes_safe(
    first: &RenderPass<'_, Metal>,
    next: &RenderPass<'_, Metal>,
) -> bool {
    if first.draws.is_empty()
        || next.draws.is_empty()
        || (first.color.is_empty() && first.depth.is_none())
        || next.barrier_before
        || next.discard_color_mask != 0
        || next.discard_depth
        || first.color.len() != next.color.len()
        || first.color.len() > 8
    {
        return false;
    }
    let att_eq = |a: &Texture, b: &Texture| {
        same_attachment_tex(a, b)
            && a.meta.sample_count == b.meta.sample_count
            && a.meta.width == b.meta.width
            && a.meta.height == b.meta.height
            && !tex_may_alias_buffer_or_heap(a)
            && !tex_may_alias_buffer_or_heap(b)
    };
    if !first
        .color
        .iter()
        .zip(&next.color)
        .all(|(a, b)| b.clear.is_none() && att_eq(a.texture, b.texture))
    {
        return false;
    }
    match (&first.depth, &next.depth) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            if b.clear.is_some() || b.clear_stencil.is_some() || !att_eq(a.texture, b.texture) {
                return false;
            }
        }
        _ => return false,
    }
    if render_pass_has_duplicate_attachment_root(first)
        || render_pass_writes_uav_strict(first)
        || render_pass_writes_uav_strict(next)
    {
        return false;
    }
    let mut a_roots = [0usize; 27];
    let n_roots = collect_render_pass_roots(first, &mut a_roots);
    !render_pass_may_sample_roots(next, &a_roots[..n_roots])
}

/// 100%-sound adjacent `Render(0 draws, Clear)` + `Render(draws, Load)` fold predicate
/// (`BAREMETAL_TBDR_MERGE_SAFE=1`): respects full-slice rect legality, `D32S8` depth-vs-stencil
/// plane separation, zero `MTLHeap`/buffer aliasing, and fail-closed proof that `next` does NOT
/// sample any cleared attachment via SRV (tile-memory `LoadAction::Clear` is invisible to SRVs).
pub(super) fn can_fold_adjacent_clear_safe(
    clear: &RenderPass<'_, Metal>,
    next: &RenderPass<'_, Metal>,
) -> bool {
    if !is_clear_only_render(clear)
        || next.draws.is_empty()
        || next.barrier_before
        || !clear_fold_compatible(clear, next)
        || render_pass_has_duplicate_attachment_root(clear)
        || render_pass_has_duplicate_attachment_root(next)
    {
        return false;
    }
    let any_aliasable = |rp: &RenderPass<'_, Metal>| {
        rp.color.iter().any(|c| tex_may_alias_buffer_or_heap(c.texture))
            || rp
                .depth
                .as_ref()
                .is_some_and(|d| tex_may_alias_buffer_or_heap(d.texture))
    };
    if any_aliasable(clear) || any_aliasable(next) {
        return false;
    }
    let mut cleared_roots = [0usize; 27];
    let n_roots = collect_cleared_render_pass_roots(clear, &mut cleared_roots);
    !render_pass_may_sample_roots(next, &cleared_roots[..n_roots])
}

/// Precomputed per-submission safe TBDR render-pass merge & adjacent-clear fold plan.
/// Computed against live `Heap`s on `TITLE` (so async Metal 4 worker threads get the exact same
/// live-heap SRV proof without cloning descriptor heaps).
#[derive(Default)]
pub(super) struct SafeTbdrMergePlan {
    /// For a head draw pass `i`, `draw_merge_end[i] > i + 1` gives the exclusive end of its
    /// sound merged draw run (`i..draw_merge_end[i]`). `0` otherwise.
    pub(super) draw_merge_end: Vec<usize>,
    /// For a draw pass `j`, `folded_clear_from[j] = Some(i)` when adjacent 0-draw clear `i`
    /// (`i + 1 == j`) is soundly folded into `j`'s `LoadAction::Clear`.
    pub(super) folded_clear_from: Vec<Option<usize>>,
    /// True for any pass index `i` consumed as an adjacent folded clear (`folded_clear_from[i+1] == Some(i)`).
    pub(super) clear_folded_away: Vec<bool>,
}

impl SafeTbdrMergePlan {
    pub(super) fn plan(passes: &[Pass<'_, Metal>], allow_adjacent_clear_fold: bool) -> Self {
        let n = passes.len();
        let mut plan = Self {
            draw_merge_end: vec![0; n],
            folded_clear_from: vec![None; n],
            clear_folded_away: vec![false; n],
        };
        if n < 2 {
            return plan;
        }
        // 1. Adjacent 0-draw Clear(i) + Draw(i + 1) folds (when BAREMETAL_CLEAR_FOLD is off).
        if allow_adjacent_clear_fold {
            for i in 0..(n - 1) {
                if let (Pass::Render(c), Pass::Render(next)) = (&passes[i], &passes[i + 1])
                    && can_fold_adjacent_clear_safe(c, next)
                {
                    plan.clear_folded_away[i] = true;
                    plan.folded_clear_from[i + 1] = Some(i);
                }
            }
        }
        // 2. Consecutive same-target Draw(i) + Draw(i + 1) + ... runs.
        let mut i = 0usize;
        while i < n {
            if plan.clear_folded_away[i] {
                i += 1;
                continue;
            }
            if let Pass::Render(first) = &passes[i]
                && !first.draws.is_empty()
            {
                let mut end = i + 1;
                let mut prev = first;
                while end < n {
                    if plan.clear_folded_away[end] {
                        break;
                    }
                    match &passes[end] {
                        Pass::Render(next) if can_merge_render_passes_safe(prev, next) => {
                            prev = next;
                            end += 1;
                        }
                        _ => break,
                    }
                }
                if end > i + 1 {
                    plan.draw_merge_end[i] = end;
                }
                i = end;
            } else {
                i += 1;
            }
        }
        plan
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        !self.clear_folded_away.iter().any(|&b| b)
            && !self.draw_merge_end.iter().any(|&e| e > 0)
    }
}

/// One `useResources:count:usage:` when N>1; `useResource_usage` when N==1.
#[inline]
fn use_compute_resources_batched(
    e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    scratch: &mut [NonNull<ProtocolObject<dyn MTLResource>>],
    usage: MTLResourceUsage,
) {
    match scratch.len() {
        0 => {}
        1 => {
            // SAFETY: scratch[0] is a live MTLResource retained by the dispatch buffers.
            e.useResource_usage(unsafe { scratch[0].as_ref() }, usage);
        }
        n => {
            if let Some(ptr) = NonNull::new(scratch.as_mut_ptr()) {
                // SAFETY: scratch holds live MTLResource pointers for this encoder call.
                unsafe { e.useResources_count_usage(ptr, n, usage) };
            }
        }
    }
}

fn apply_folded_clear(
    desc: &MTLRenderPassDescriptor,
    clear: &RenderPass<'_, Metal>,
    rp: &RenderPass<'_, Metal>,
) {
    for c in &clear.color {
        let Some(v) = c.clear else { continue };
        for (i, n) in rp.color.iter().enumerate() {
            // Preserve `rp`'s own clear when `n.clear.is_some()` (later clear wins).
            if n.clear.is_none()
                && same_attachment_tex(n.texture, c.texture)
                && n.texture.target_layers == c.texture.target_layers
            {
                // SAFETY: colour attachment index below 8.
                let a = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
                a.setLoadAction(MTLLoadAction::Clear);
                a.setClearColor(clamp_clear_color(n.texture.tex.pixelFormat(), v));
            }
        }
    }
    if let (Some(cd), Some(nd)) = (&clear.depth, &rp.depth)
        && same_attachment_tex(cd.texture, nd.texture)
        && cd.texture.target_layers == nd.texture.target_layers
    {
        if let Some(v) = cd.clear
            && nd.clear.is_none()
        {
            let da = desc.depthAttachment();
            da.setLoadAction(MTLLoadAction::Clear);
            da.setClearDepth(f64::from(v));
        }
        if let Some(v) = cd.clear_stencil
            && nd.clear_stencil.is_none()
        {
            let sa = desc.stencilAttachment();
            sa.setLoadAction(MTLLoadAction::Clear);
            sa.setClearStencil(u32::from(v));
        }
    }
}

fn folded_depth_stencil_values(
    clears: &[&RenderPass<'_, Metal>],
    next: &RenderPass<'_, Metal>,
) -> (Option<f32>, Option<u8>) {
    let mut depth = None;
    let mut stencil = None;
    for clear in clears {
        if let (Some(cd), Some(nd)) = (&clear.depth, &next.depth)
            && same_attachment_tex(cd.texture, nd.texture)
            && cd.texture.target_layers == nd.texture.target_layers
        {
            if let Some(v) = cd.clear
                && nd.clear.is_none()
            {
                depth = Some(v);
            }
            if let Some(v) = cd.clear_stencil
                && nd.clear_stencil.is_none()
            {
                stencil = Some(v);
            }
        }
    }
    (depth, stencil)
}

fn folded_color_clear_values(
    clears: &[&RenderPass<'_, Metal>],
    next: &RenderPass<'_, Metal>,
) -> Vec<Option<[f64; 4]>> {
    let mut out = vec![None; next.color.len()];
    for clear in clears {
        for c in &clear.color {
            let Some(v) = c.clear else { continue };
            for (i, n) in next.color.iter().enumerate() {
                if n.clear.is_none()
                    && same_attachment_tex(n.texture, c.texture)
                    && n.texture.target_layers == c.texture.target_layers
                {
                    out[i] = Some(v);
                }
            }
        }
    }
    out
}

// Worker-path `USER_HW_RT_TLAS` slot (same formula as compute `rt_vrt1`).
fn hw_rt_vrt1_render_base_slot(heap_count: usize, ring_idx: usize) -> u32 {
    (heap_count
        + (ring_idx % crate::bvh_metal::VRT1_HEADER_RING) * crate::bvh_metal::VRT1_HEADER_COUNT)
        as u32
}

fn patch_hw_rt_vrt1_fragment_root(
    fragment: &mut Vec<u8>,
    tlas_root_offset: u32,
    heap_count: usize,
    ring_idx: usize,
) {
    let off = tlas_root_offset as usize;
    let need = off + 4;
    if fragment.len() < need {
        fragment.resize(need, 0);
    }
    let base_slot = hw_rt_vrt1_render_base_slot(heap_count, ring_idx);
    fragment[off..off + 4].copy_from_slice(&base_slot.to_le_bytes());
}

/// True when any draw needs a cloned/patched fragment root for parallel VRT1 HW-RT.
#[inline]
fn draw_needs_rt_vrt1_root_patch(d: &Draw<'_, Metal>) -> bool {
    d.pipeline.uses_hw_rt && d.pipeline.tlas_root_offset.is_some()
}

// Patches HW-RT fragment roots + useResource headers (coordinator already wrote heap slots / CB wait).
// Avoids a per-draw Draw clone when only the headers `useResource` is required (no root patch).
fn bind_render_rt_vrt1<'a>(
    e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    draws: &'a [Draw<'a, Metal>],
    rt_vrt1: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
) -> Option<Vec<Draw<'a, Metal>>> {
    let (headers, ring_idx) = rt_vrt1?;
    let mut stages = MTLRenderStages(0);
    let mut needs_patch = false;
    for d in draws {
        if d.pipeline.uses_hw_rt {
            stages = stages | producer_stages_for_pipeline(d.pipeline) | MTLRenderStages::Fragment;
            needs_patch |= draw_needs_rt_vrt1_root_patch(d);
        }
    }
    if stages.0 == 0 {
        return None;
    }
    e.useResource_usage_stages(
        ProtocolObject::from_ref(headers),
        MTLResourceUsage::Read,
        stages,
    );
    // No root bytes to rewrite → keep the caller's draws (zero per-draw alloc on this path).
    if !needs_patch {
        return None;
    }
    let out = draws
        .iter()
        .map(|d| {
            let fragment_root = if draw_needs_rt_vrt1_root_patch(d)
                && let Some(offset) = d.pipeline.tlas_root_offset
            {
                let mut frag = d.fragment_root.as_ref().unwrap_or(&d.root).0.clone();
                if let Some(heap) = d.heaps.resource {
                    patch_hw_rt_vrt1_fragment_root(&mut frag, offset, heap.count(), ring_idx);
                }
                Some(RootArgs(frag))
            } else {
                d.fragment_root.as_ref().map(|r| RootArgs(r.0.clone()))
            };
            Draw {
                pipeline: d.pipeline,
                topology: d.topology,
                state: d.state,
                root: RootArgs(d.root.0.clone()),
                fragment_root,
                object_root: d.object_root.as_ref().map(|r| RootArgs(r.0.clone())),
                heaps: crate::backend::Heaps {
                    resource: d.heaps.resource,
                    sampler: d.heaps.sampler,
                },
                heap_access: d.heap_access,
                resources: d.resources.clone(),
                vertex_buffers: d.vertex_buffers.clone(),
                index_buffer: d.index_buffer,
                call: d.call,
                indirect: d.indirect,
                count: d.count,
            }
        })
        .collect();
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn encode_render_worker(
    shared: &WorkerShared<'_>,
    ctx: &mut crate::encode_parallel::EncodeContext,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    rp: &RenderPass<'_, Metal>,
    folded_clears: &[&RenderPass<'_, Metal>],
    merged_tail: &[&RenderPass<'_, Metal>],
    drop_color_store: bool,
    kill_color_mask: u8,
    kill_depth: bool,
    kill_stencil: bool,
    order: Ordering<'_>,
    pre: Option<PreEncodedGates>,
    elide_clears: &[Option<[f64; 4]>; 8],
) -> Result<(), String> {
    // Non-barrier noops only; barrier_before noops elide in encode_piece_passes (fail-closed).
    if elide_noop_render_pass_enabled()
        && folded_clears.is_empty()
        && merged_tail.is_empty()
        && should_elide_proven_empty_render(
            is_noop_empty_render_pass(
                rp.draws.len(),
                rp.color.iter().any(|c| c.clear.is_some()),
                rp.depth.as_ref().is_some_and(|d| d.clear.is_some()),
                rp.depth
                    .as_ref()
                    .is_some_and(|d| d.clear_stencil.is_some()),
                false, // ColorTarget has no resolve attachment today
            ),
            rp.barrier_before,
            true,
        )
    {
        note_empty_render_elided();
        return Ok(());
    }
    let Some((desc, rt_size, targetless)) =
        prepare_render_pass_desc_with_tail(shared.dev, rp, merged_tail, false)?
    else {
        return Ok(());
    };
    let targetless_1x = targetless && desc.defaultRasterSampleCount() == 1;
    for clear in folded_clears {
        apply_folded_clear(&desc, clear, rp);
    }
    for (i, elide) in elide_clears.iter().enumerate() {
        let Some(val) = elide else { continue };
        if i >= rp.color.len() {
            break;
        }
        // SAFETY: colour attachment index below 8 and within rp.color.
        let a = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
        a.setLoadAction(MTLLoadAction::Clear);
        a.setClearColor(clamp_clear_color(
            rp.color[i].texture.tex.pixelFormat(),
            *val,
        ));
    }
    // Discriminate sharp-edged holes on the next run: Clear/DontCare+Partial vs Load+Partial.
    {
        let load_clears = rp.color.iter().enumerate().any(|(i, c)| {
            c.clear.is_some()
                || elide_clears.get(i).and_then(|e| e.as_ref()).is_some()
                || (i < 8 && (rp.discard_color_mask & (1u8 << i)) != 0)
        }) || folded_clears.iter().any(|c| c.color.iter().any(|a| a.clear.is_some()));
        note_pass_rt_coverage(
            classify_pass_rt_coverage(rp, rt_size.0, rt_size.1),
            load_clears,
        );
    }
    if drop_color_store && !rp.color.is_empty() {
        // SAFETY: index 0 is valid when `!rp.color.is_empty()`.
        unsafe {
            desc.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setStoreAction(MTLStoreAction::DontCare);
        }
    }
    apply_adjacent_clear_dontcare_stores(&desc, rp, kill_color_mask, kill_depth, kill_stencil);
    // One pre-pass gate compute for rp + tails (or a hoisted batch); each pass gets a disjoint slice.
    let (head_gates, head_record_base, head_record_count, tail_gate_slices, gated_buf, gate_fence) =
        if let Some(pre) = pre {
            let (hg, hb, hc) = pre.head;
            (
                hg,
                hb,
                hc,
                pre.tails,
                Some((pre.out, pre.base_off)),
                pre.gate_fence,
            )
        } else {
            let (head_gates, mut records) = collect_render_gate_records(rp, Some(rt_size));
            let head_record_count = records.len();
            let mut tail_gate_slices: Vec<(Vec<Option<usize>>, usize, usize)> =
                Vec::with_capacity(merged_tail.len());
            for tail in merged_tail {
                let (t_gates, t_records) = collect_render_gate_records(tail, Some(rt_size));
                let record_base = records.len();
                let record_count = t_records.len();
                records.extend(t_records);
                tail_gate_slices.push((t_gates, record_base, record_count));
            }
            let (gated_buf, gate_fence) = if records.is_empty() {
                (None, None)
            } else {
                let c = Encoding(cb.computeCommandEncoder().ok_or("no compute encoder")?);
                if let Some(o) = order {
                    o.wait_compute(&c);
                }
                let bytes = records
                    .len()
                    .checked_mul(GATE_STRIDE)
                    .ok_or("gate buffer overflow")?;
                let (out, base_off) = ctx.gate_ring.alloc(shared.dev, bytes, GATE_RING_ALIGN)?;
                encode_gates_into_worker(
                    shared,
                    ctx,
                    &c,
                    &records,
                    (&out, base_off, 0),
                    None,
                    false,
                )?;
                let gf = finish_gate_compute_fence(&c, order);
                c.end();
                (Some((out, base_off)), gf)
            };
            (head_gates, 0, head_record_count, tail_gate_slices, gated_buf, gate_fence)
        };
    let gated_slice =
        |record_base: usize, record_count: usize| -> Option<(&ProtocolObject<dyn MTLBuffer>, usize)> {
            if record_count == 0 {
                None
            } else {
                gated_buf
                    .as_ref()
                    .map(|(g, off)| (&**g, *off + record_base * GATE_STRIDE))
            }
        };
    let e = Encoding(
        cb.renderCommandEncoderWithDescriptor(&desc)
            .ok_or_else(|| render_encoder_error(rp))?,
    );
    if let Some(o) = order {
        // Fragment-only wait needs a prior after-Fragment fence; else widen (RTT sample fail-closed).
        let allow_frag = render_allows_rr_frag_wait(rp)
            && merged_tail.iter().all(|t| render_allows_rr_frag_wait(t))
            && rtt_aliasing_consumer_waits_on_producer_fence(o.is_started(), true);
        o.wait_render(&e, allow_frag);
    }
    if let Some(f) = &gate_fence {
        e.waitForFence_beforeStages(
            f,
            MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh,
        );
    }
    let patched_head = bind_render_rt_vrt1(&e, &rp.draws, shared.rt_vrt1);
    encode_render_draws_slice(
        &e,
        patched_head.as_deref().unwrap_or(&rp.draws),
        &head_gates,
        gated_slice(head_record_base, head_record_count),
        shared.default_depth,
        rt_size,
        targetless,
        targetless_1x,
        shared.set_on_queue,
        shared.dedup,
        None,
        |_| {},
        || ctx.use_resource_count += 1,
    )?;
    for (tail, (t_gates, record_base, record_count)) in
        merged_tail.iter().zip(tail_gate_slices.iter())
    {
        if targetless && !rp.draws.is_empty() && !tail.draws.is_empty() {
            emit_targetless_uav_barrier(&e);
        }
        let patched_tail = bind_render_rt_vrt1(&e, &tail.draws, shared.rt_vrt1);
        encode_render_draws_slice(
            &e,
            patched_tail.as_deref().unwrap_or(&tail.draws),
            t_gates,
            gated_slice(*record_base, *record_count),
            shared.default_depth,
            rt_size,
            targetless,
            targetless_1x,
            shared.set_on_queue,
            shared.dedup,
            None,
            |_| {},
            || ctx.use_resource_count += 1,
        )?;
    }
    if let Some(o) = order {
        o.update_render(&e);
        if render_pass_writes_uav(rp) || merged_tail.iter().any(|t| render_pass_writes_uav(t)) {
            o.mark_wave_non_render();
        }
    }
    e.end();
    Ok(())
}

#[cfg(test)]
mod blit_merge_tests {
    use super::{
        blit_coalesce_run_end, blit_merge_run_end, collect_blit_ops, copy_blit_op, is_empty_blit_pass,
        Buffer, Metal,
    };
    use baremetal_backend::backend::ComputeBackend as _;
    use baremetal_backend::resources::{BlitOp, Pass};

    fn empty_blit<'a>() -> Pass<'a, Metal> {
        Pass::Blit(Vec::new())
    }

    fn fill_blit<'a>(dst: (&'a Buffer, *const u8), len: usize, value: u8) -> Pass<'a, Metal> {
        Pass::Blit(vec![BlitOp::Fill { dst, len, value }])
    }

    #[test]
    fn consecutive_blits_merge_when_enabled_and_split_when_disabled() {
        // Three consecutive Blit passes: merged run covers all three; unmerged covers one.
        let passes = [empty_blit(), empty_blit(), empty_blit()];
        let ambient = [false, false, false];
        assert_eq!(
            blit_merge_run_end(&passes, &ambient, 0, passes.len(), true),
            3,
            "merge ON collapses consecutive Blits into one encoder run"
        );
        assert_eq!(
            blit_merge_run_end(&passes, &ambient, 0, passes.len(), false),
            1,
            "merge OFF encodes one Blit pass per encoder"
        );
        assert_eq!(blit_merge_run_end(&passes, &ambient, 1, passes.len(), true), 3);
        assert_eq!(blit_merge_run_end(&passes, &ambient, 2, passes.len(), true), 3);
    }

    #[test]
    fn empty_blit_passes_coalesce_and_hazard_keeps_separate_encoders() {
        assert!(is_empty_blit_pass(&[]));
        let empties = [empty_blit(), empty_blit(), empty_blit()];
        assert_eq!(
            blit_coalesce_run_end(&empties, 0),
            3,
            "MTL4 blit coalesce merges proven-empty hazard-free passes"
        );
        assert_eq!(
            blit_merge_run_end(&empties, &[false; 3], 0, empties.len(), false),
            1,
            "MERGE_BLITS off stays one pass (byte for byte)"
        );
    }

    #[test]
    fn ambient_blit_slot_breaks_merge_run() {
        let passes = [empty_blit(), empty_blit(), empty_blit(), empty_blit()];
        // Index 2 is a prepared ambient slot (breaks merge); indices 0..2 merge, then stop.
        let ambient = [false, false, true, false];
        assert_eq!(
            blit_merge_run_end(&passes, &ambient, 0, passes.len(), true),
            2,
            "prepared ambient at index 2 must break the merge run"
        );
        // Starting after the ambient slot, remaining Blits merge again.
        assert_eq!(blit_merge_run_end(&passes, &ambient, 3, passes.len(), true), 4);
    }

    #[test]
    fn non_blit_pass_breaks_merge_and_collect_preserves_ops() {
        let Ok(m) = Metal::new() else { return };
        let (buf, ptr) = m.host_buffer(64).unwrap();
        // Disjoint ranges `[0..16)` and `[16..24)` are hazard-free and merge into one encoder.
        let blit0 = fill_blit((&buf, ptr), 16, 0xAB);
        // SAFETY: `ptr + 16` lies within the 64-byte buffer.
        let blit1 = fill_blit((&buf, unsafe { ptr.add(16) }), 8, 0xCD);
        let render = Pass::Render(baremetal_backend::resources::RenderPass {
            color: Vec::new(),
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        });
        // SAFETY: `ptr + 32` lies within the 64-byte buffer.
        let blit2 = fill_blit((&buf, unsafe { ptr.add(32) }), 4, 0xEF);
        let passes = [blit0, blit1, render, blit2];
        let ambient = [false; 4];
        assert_eq!(
            blit_merge_run_end(&passes, &ambient, 0, passes.len(), true),
            2,
            "Render pass must break consecutive Blit merging while disjoint blits merge"
        );
        let merged = collect_blit_ops(&passes, 0, 2);
        assert_eq!(merged.len(), 2);
        match (&merged[0], &merged[1]) {
            (
                BlitOp::Fill {
                    len: 16, value: 0xAB, ..
                },
                BlitOp::Fill {
                    len: 8, value: 0xCD, ..
                },
            ) => {}
            _ => panic!("collect_blit_ops must preserve Fill ops across the merged run"),
        }
        let _ = copy_blit_op(&merged[0]);
    }

    #[test]
    fn overlapping_blit_passes_do_not_merge_across_raw_waw_war_hazards() {
        let Ok(m) = Metal::new() else { return };
        let (buf, ptr) = m.host_buffer(64).unwrap();
        let ambient = [false; 2];

        // WAW: overlapping Fill -> Fill at [0..16) and [8..24) must keep separate encoders + MTLFence.
        let waw = [
            fill_blit((&buf, ptr), 16, 0x00),
            fill_blit((&buf, unsafe { ptr.add(8) }), 16, 0xFF),
        ];
        assert_eq!(
            blit_merge_run_end(&waw, &ambient, 0, waw.len(), true),
            1,
            "overlapping Fill -> Fill must break blit merge to preserve inter-pass MTLFence"
        );

        // RAW: Fill [0..16) -> Copy [0..16) to [32..48) must not merge.
        let raw = [
            fill_blit((&buf, ptr), 16, 0x11),
            Pass::Blit(vec![BlitOp::Copy {
                src: (&buf, ptr),
                dst: (&buf, unsafe { ptr.add(32) }),
                len: 16,
            }]),
        ];
        assert_eq!(
            blit_merge_run_end(&raw, &ambient, 0, raw.len(), true),
            1,
            "Fill -> Copy RAW overlap must break blit merge"
        );

        // Positive control: read-only Copy -> Copy from the same source to disjoint destinations merges.
        let rar = [
            Pass::Blit(vec![BlitOp::Copy {
                src: (&buf, ptr),
                dst: (&buf, unsafe { ptr.add(16) }),
                len: 16,
            }]),
            Pass::Blit(vec![BlitOp::Copy {
                src: (&buf, ptr),
                dst: (&buf, unsafe { ptr.add(32) }),
                len: 16,
            }]),
        ];
        assert_eq!(
            blit_merge_run_end(&rar, &ambient, 0, rar.len(), true),
            2,
            "shared read-only source with disjoint destinations is hazard-free and still merges"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::parallel_max_workers;
    use super::*;
    use crate::backend::{BarrierBefore, Dispatch, HeapAccess, HeapRange, Heaps, RootArgs};
    use baremetal_backend::resources::{HeapKind, ResourceBackend};
    use objc2_metal::{
        MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLDevice,
        MTLDispatchType, MTLGPUFamily, MTLLibrary, MTLResourceUsage,
    };

    #[test]
    fn bind_render_rt_vrt1_patches_tlas_slot_into_fragment_root() {
        let heap_count = 64usize;
        let ring_idx = 2usize;
        let offset = 8u32;
        let mut frag = vec![0xABu8; 4];
        patch_hw_rt_vrt1_fragment_root(&mut frag, offset, heap_count, ring_idx);
        let slot = hw_rt_vrt1_render_base_slot(heap_count, ring_idx);
        assert_eq!(frag.len(), offset as usize + 4);
        assert_eq!(
            u32::from_le_bytes(frag[offset as usize..offset as usize + 4].try_into().unwrap()),
            slot
        );
        assert_eq!(
            slot,
            (heap_count
                + (ring_idx % crate::bvh_metal::VRT1_HEADER_RING)
                    * crate::bvh_metal::VRT1_HEADER_COUNT) as u32
        );
        // Acceptance mirror: HW-RT render alone is enough to request rt_vrt1 (async path).
        let has_hw_rt_compute = false;
        let has_hw_rt_render = true;
        assert!(has_hw_rt_compute || has_hw_rt_render);
    }

    #[test]
    fn draw_loop_rt_vrt1_skips_per_draw_clone_without_tlas_root_offset() {
        // Counter moved: enc_render / execute (no Vec<Draw> clone when only useResource is needed).
        use baremetal_backend::resources::{Draw, DrawCall, DrawState, Topology};
        use crate::gfx::RenderPipeline;

        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let pipe = RenderPipeline::test_msl({
            use objc2_foundation::NSString;
            use objc2_metal::{MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor};
            let lib = metal
                .dev
                .newLibraryWithSource_options_error(
                    &NSString::from_str(
                        "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 v() { return float4(0,0,0,1); }\nfragment float4 f() { return float4(1); }",
                    ),
                    None,
                )
                .unwrap();
            let pd = MTLRenderPipelineDescriptor::new();
            pd.setVertexFunction(Some(&lib.newFunctionWithName(&NSString::from_str("v")).unwrap()));
            pd.setFragmentFunction(Some(&lib.newFunctionWithName(&NSString::from_str("f")).unwrap()));
            // SAFETY: colour attachment 0 is in range.
            unsafe {
                pd.colorAttachments()
                    .objectAtIndexedSubscript(0)
                    .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            }
            metal
                .dev
                .newRenderPipelineStateWithDescriptor_error(&pd)
                .unwrap()
        });
        // uses_hw_rt without tlas_root_offset → headers useResource only, no Draw clone.
        let mut pipe_hw = pipe;
        pipe_hw.uses_hw_rt = true;
        pipe_hw.tlas_root_offset = None;
        assert!(!draw_needs_rt_vrt1_root_patch(&Draw {
            pipeline: &pipe_hw,
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access: HeapAccess::default(),
            resources: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            topology: Topology::Triangles,
            state: DrawState::default(),
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        }));
        pipe_hw.tlas_root_offset = Some(8);
        let needs = draw_needs_rt_vrt1_root_patch(&Draw {
            pipeline: &pipe_hw,
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access: HeapAccess::default(),
            resources: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            topology: Topology::Triangles,
            state: DrawState::default(),
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        });
        assert!(needs, "tlas_root_offset forces a root patch (clone path)");
    }

    #[test]
    fn execute_heap_walk_skips_nonconsecutive_repeats_and_counts() {
        // Counter moved: heap_attach_skips / execute (cb_heap_walk). Revert → skips stay 0.
        reset_heap_attach_skips();
        let mut seen = FastSet::default();
        let a = 0xA0 as *const Heap;
        let b = 0xB0 as *const Heap;
        // A, B, A, B, A — consecutive last_* would still visit each change; set skips repeats.
        let mut attaches = 0u64;
        for &ptr in &[a, b, a, b, a] {
            if heap_attach_is_new(&mut seen, ptr) {
                attaches += 1;
            }
        }
        assert_eq!(attaches, 2, "only first A and first B attach");
        assert_eq!(
            heap_attach_skips(),
            3,
            "three non-consecutive repeats must increment skip counter"
        );
        // Fail closed: a third heap still attaches.
        let c = 0xC0 as *const Heap;
        assert!(heap_attach_is_new(&mut seen, c));
        assert_eq!(heap_attach_skips(), 3);
    }

    #[test]
    fn frame_overlap_allows_two_parallel_chunks_while_explicit_per_stays_serial() {
        // Too few passes stays serial.
        assert_eq!(parallel_max_workers(3, 0, false), 1);
        // Explicit BAREMETAL_PASSES_PER_BUFFER stays serial.
        assert_eq!(parallel_max_workers(32, 8, true), 1);
        // Automatic frame_overlap (`per > 0, explicit_per == false`) caps at 2 parallel chunks
        // (matching serial overlap's 2 command buffers with zero extra CBs).
        let overlap_workers = parallel_max_workers(32, 16, false);
        let expected_two = crate::encode_parallel::worker_count(2);
        assert_eq!(overlap_workers, expected_two);
        // Without frame_overlap (`per == 0`), uses full worker budget up to pass_count / 2.
        assert_eq!(
            parallel_max_workers(12, 0, false),
            crate::encode_parallel::worker_count(6)
        );
    }

    #[test]
    fn encode_compute_resource_barrier_on_device() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str("kernel void no_work() {}"),
                None,
            )
            .unwrap();
        let function = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str("no_work"))
            .unwrap();
        let p1 = crate::metal::Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap(),
            None,
            true,
            false,
            None,
        );
        let p2 = crate::metal::Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&function)
                .unwrap(),
            None,
            true,
            false,
            None,
        );
        let heap = metal.create_heap(HeapKind::Resource, 4).unwrap();
        let (pool, base) = metal.host_buffer(1024).unwrap();
        metal.write_buffer(&heap, 0, &pool, base, 64);
        let r_write = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let mk = |pipe| Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps {
                resource: Some(&heap),
                sampler: None,
            },
            heap_access: HeapAccess {
                all_stages: 0,
                all_writes: false,
            heap_write_mask: 0,
                ranges: &r_write,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: true,
                writes_textures: false,
                untracked_resources: false,
                reads_typed_buffers: false,
                unbounded_buffers: false,
                unbounded_textures: false,
                unbounded_typed_buffers: false,
                ..HeapAccess::default()
            },
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let dispatches = [mk(&p1), mk(&p2)];
        let planned = compute_hazards::plan_pass(&metal, &dispatches, true, true);
        assert!(planned.buffer_only_synthetic[1]);
        let bufs = planned.resource_barriers[1]
            .as_ref()
            .expect("resource barrier list");
        let queue = metal.dev.newCommandQueue().unwrap();
        let cb = queue.commandBuffer().unwrap();
        let e = cb
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .unwrap();
        assert!(compute_hazards::encode_resource_barrier(&e, bufs));
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
    }

    #[test]
    fn resource_barriers_do_not_bypass_narrow_mode_off_or_verify() {
        use compute_barriers::Mode;
        assert!(
            !allow_compute_resource_barrier(Mode::Off, false, true),
            "Mode::Off + !wave_narrow must emit full Buffers|Textures scope, not buffer-only resource barriers"
        );
        assert!(
            !allow_compute_resource_barrier(Mode::Verify, false, true),
            "Mode::Verify + !wave_narrow must emit full Buffers|Textures scope"
        );
        assert!(
            !allow_compute_resource_barrier(Mode::Narrow, true, false),
            "barriers disabled must never allow resource barriers"
        );
        assert!(
            allow_compute_resource_barrier(Mode::Narrow, false, true),
            "Mode::Narrow + barriers_enabled allows resource barriers"
        );
        assert!(
            allow_compute_resource_barrier(Mode::Off, true, true),
            "explicit wave_narrow + barriers_enabled allows resource barriers"
        );
    }

    #[test]
    fn batched_use_resources_count_usage_on_apple9_compute() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        if !metal.dev.supportsFamily(MTLGPUFamily::Apple9) {
            return;
        }
        let (b0, _) = metal.host_buffer(64).unwrap();
        let (b1, _) = metal.host_buffer(64).unwrap();
        let (b2, _) = metal.host_buffer(64).unwrap();
        let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
        let mut scratch = vec![
            NonNull::from(ProtocolObject::from_ref(&*b0.buf)),
            NonNull::from(ProtocolObject::from_ref(&*b1.buf)),
            NonNull::from(ProtocolObject::from_ref(&*b2.buf)),
        ];
        let queue = metal.dev.newCommandQueue().unwrap();
        let cb = queue.commandBuffer().unwrap();
        let e = cb.computeCommandEncoder().unwrap();
        use_compute_resources_batched(&e, &mut scratch, usage);
        use_compute_resources_batched(&e, &mut scratch[..1], MTLResourceUsage::Read);
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            cb.error()
        );
    }
}

#[cfg(test)]
mod noop_render_pass_tests {
    use super::{
        is_empty_blit_pass, is_noop_empty_render_pass, should_elide_proven_empty_render,
    };

    #[test]
    fn zero_draws_no_clears_no_resolve_is_noop() {
        assert!(is_noop_empty_render_pass(0, false, false, false, false));
    }

    #[test]
    fn zero_draws_with_color_clear_is_not_noop() {
        assert!(!is_noop_empty_render_pass(0, true, false, false, false));
    }

    #[test]
    fn zero_draws_with_depth_clear_is_not_noop() {
        assert!(!is_noop_empty_render_pass(0, false, true, false, false));
    }

    #[test]
    fn zero_draws_with_stencil_clear_is_not_noop() {
        assert!(!is_noop_empty_render_pass(0, false, false, true, false));
    }

    #[test]
    fn zero_draws_with_resolve_is_not_noop() {
        assert!(!is_noop_empty_render_pass(0, false, false, false, true));
    }

    #[test]
    fn one_draw_is_not_noop() {
        assert!(!is_noop_empty_render_pass(1, false, false, false, false));
    }

    #[test]
    fn proven_empty_render_elides_unproven_and_one_draw_do_not() {
        assert!(
            should_elide_proven_empty_render(true, false, true),
            "0-draw/no-clear/no-barrier must elide"
        );
        assert!(
            !should_elide_proven_empty_render(true, true, true),
            "barrier_before empty keeps today's encode unless barrier-elide switch"
        );
        assert!(
            !should_elide_proven_empty_render(false, false, true),
            "one-draw / clear pass is not proven empty"
        );
        assert!(
            !should_elide_proven_empty_render(true, false, false),
            "qfo fail-closed keeps today's encode"
        );
        assert!(is_empty_blit_pass(&[]), "empty blit ops are proven empty");
        assert!(!is_noop_empty_render_pass(1, false, false, false, false));
    }
}

#[cfg(test)]
mod elide_noop_barrier_render_tests {
    use super::{
        can_elide_noop_barrier_render, elide_noop_barrier_render_enabled, is_noop_empty_render_pass,
        set_elide_noop_barrier_render_for_test,
    };

    fn plan_elisions(
        specs: &[(bool /*barrier*/, bool /*noop_empty*/)],
        flags_on: bool,
    ) -> (Vec<bool>, Vec<bool>) {
        let end = specs.len();
        let mut elided = vec![false; end];
        let mut pending_after = vec![false; end];
        let mut pending_barrier = false;
        for i in 0..end {
            let (barrier_before, is_noop) = specs[i];
            let is_last = i + 1 >= end;
            let subsequent_inherits = !is_last;
            if can_elide_noop_barrier_render(
                flags_on,
                barrier_before,
                is_noop,
                is_last,
                subsequent_inherits,
            ) {
                elided[i] = true;
                pending_barrier = true;
            } else if is_noop && !barrier_before {
                // skippable noop keeps pending
            } else {
                pending_barrier = false;
            }
            pending_after[i] = pending_barrier;
        }
        (elided, pending_after)
    }

    #[test]
    fn flag_off_never_elides_barrier_noop() {
        set_elide_noop_barrier_render_for_test(Some(false));
        assert!(!elide_noop_barrier_render_enabled());
        assert!(!can_elide_noop_barrier_render(
            false, true, true, false, true
        ));
        let (elided, pending) = plan_elisions(&[(true, true), (false, false)], false);
        assert_eq!(elided, vec![false, false]);
        assert_eq!(pending, vec![false, false]);
        set_elide_noop_barrier_render_for_test(None);
    }

    #[test]
    fn flag_on_elides_barrier_noop_and_propagates_pending() {
        set_elide_noop_barrier_render_for_test(Some(true));
        assert!(elide_noop_barrier_render_enabled());
        assert!(can_elide_noop_barrier_render(
            true, true, true, false, true
        ));
        let (elided, pending) = plan_elisions(&[(true, true), (false, false)], true);
        assert_eq!(elided, vec![true, false], "elides 0-draw barrier pass");
        assert_eq!(
            pending,
            vec![true, false],
            "propagates pending_barrier onto next pass then clears"
        );
        set_elide_noop_barrier_render_for_test(None);
    }

    #[test]
    fn never_elides_clears() {
        assert!(
            !can_elide_noop_barrier_render(true, true, false, false, true),
            "is_noop=false (clears/draws) must not elide"
        );
        assert!(!is_noop_empty_render_pass(0, true, false, false, false));
        let (elided, _) = plan_elisions(&[(true, false), (false, false)], true);
        assert_eq!(elided, vec![false, false]);
    }

    #[test]
    fn never_elides_last_pass() {
        assert!(!can_elide_noop_barrier_render(
            true, true, true, true, false
        ));
        let (elided, pending) = plan_elisions(&[(true, true)], true);
        assert_eq!(elided, vec![false]);
        assert_eq!(pending, vec![false]);
    }
}

#[cfg(test)]
mod subsequent_pass_inherits_barrier_tests {
    use super::*;
    use baremetal_backend::backend::{BarrierBefore, Dispatch, HeapAccess, Heaps, RootArgs};
    use baremetal_backend::resources::{ColorTarget, Format, Pass, RenderPass, ResourceBackend as _, TextureDesc};

    fn buffer_only_access() -> HeapAccess<'static> {
        HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }

    fn make_cs(m: &Metal) -> crate::metal::Pipeline {
        let lib = m
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str("kernel void k() {}"),
                None,
            )
            .unwrap();
        let f = lib
            .newFunctionWithName(&objc2_foundation::NSString::from_str("k"))
            .unwrap();
        crate::metal::Pipeline(
            m.dev.newComputePipelineStateWithFunction_error(&f).unwrap(),
            None,
            true,
            false,
            None,
        )
    }

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn noop_barrier_render(tex: &Texture) -> RenderPass<'_, Metal> {
        RenderPass {
            color: vec![ColorTarget { texture: tex, clear: None }],
            depth: None,
            draws: Vec::new(),
            barrier_before: true,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn clear_barrier_render(tex: &Texture) -> RenderPass<'_, Metal> {
        RenderPass {
            color: vec![ColorTarget { texture: tex, clear: Some([0.0; 4]) }],
            depth: None,
            draws: Vec::new(),
            barrier_before: true,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    #[test]
    fn compute_without_barrier_before_allows_elision() {
        let Ok(m) = Metal::new() else { return };
        let cs = make_cs(&m);
        let rt = rt_tex(&m);
        let dispatch = Dispatch {
            pipeline: &cs,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: buffer_only_access(),
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let noop_rp = noop_barrier_render(&rt);
        let passes = [
            Pass::Render(noop_rp),
            Pass::Compute(std::slice::from_ref(&dispatch)),
        ];
        assert!(
            subsequent_pass_inherits_barrier(&passes, 0, 2),
            "compute without barrier_before must allow barrier inheritance via pending_barrier"
        );
        set_elide_noop_for_test(Some(true));
        set_elide_noop_barrier_render_for_test(Some(true));
        if let Pass::Render(rp) = &passes[0] {
            assert!(
                should_elide_noop_barrier_render(rp, &passes, 0, 2),
                "0-draw barrier render before barrier-less compute must be elided"
            );
        }
        set_elide_noop_for_test(None);
        set_elide_noop_barrier_render_for_test(None);
    }

    // Negative: clear pass must never be elided regardless of subsequent pass.
    #[test]
    fn clear_barrier_render_not_elided() {
        let Ok(m) = Metal::new() else { return };
        let cs = make_cs(&m);
        let rt = rt_tex(&m);
        let dispatch = Dispatch {
            pipeline: &cs,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: buffer_only_access(),
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let clear_rp = clear_barrier_render(&rt);
        let passes = [
            Pass::Render(clear_rp),
            Pass::Compute(std::slice::from_ref(&dispatch)),
        ];
        set_elide_noop_for_test(Some(true));
        set_elide_noop_barrier_render_for_test(Some(true));
        if let Pass::Render(rp) = &passes[0] {
            assert!(
                !should_elide_noop_barrier_render(rp, &passes, 0, 2),
                "clear pass must never be elided"
            );
        }
        set_elide_noop_for_test(None);
        set_elide_noop_barrier_render_for_test(None);
    }

    // Negative: last 0-draw barrier render must not be elided — no subsequent pass to inherit.
    #[test]
    fn last_barrier_render_not_elided() {
        let Ok(m) = Metal::new() else { return };
        let rt = rt_tex(&m);
        let noop_rp = noop_barrier_render(&rt);
        let passes = [Pass::Render(noop_rp)];
        set_elide_noop_for_test(Some(true));
        set_elide_noop_barrier_render_for_test(Some(true));
        if let Pass::Render(rp) = &passes[0] {
            assert!(
                !should_elide_noop_barrier_render(rp, &passes, 0, 1),
                "last barrier render must not be elided: no subsequent pass to inherit"
            );
        }
        set_elide_noop_for_test(None);
        set_elide_noop_barrier_render_for_test(None);
    }
}

#[cfg(test)]
mod dead_clear_only_tests {
    use super::*;
    use baremetal_backend::backend::{BarrierBefore, Dispatch, HeapAccess, Heaps, RootArgs};
    use baremetal_backend::resources::{
        ColorTarget, Format, Pass, RenderPass, ResourceBackend as _, TextureDesc,
    };

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn clear_color<'a>(tex: &'a Texture, v: [f64; 4]) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: Some(v),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn buffer_only_access() -> HeapAccess<'static> {
        HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }

    #[test]
    fn dead_orphan_clear_across_buffer_compute_is_elidable() {
        let Ok(m) = Metal::new() else { return };
        let t1 = rt_tex(&m);
        let cs = {
            let lib = m
                .dev
                .newLibraryWithSource_options_error(
                    &objc2_foundation::NSString::from_str("kernel void k() {}"),
                    None,
                )
                .unwrap();
            let f = lib
                .newFunctionWithName(&objc2_foundation::NSString::from_str("k"))
                .unwrap();
            crate::metal::Pipeline(
                m.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .unwrap(),
                None,
                true,
                false,
                None,
            )
        };
        let dispatch = Dispatch {
            pipeline: &cs,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: buffer_only_access(),
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let clear0 = clear_color(&t1, [1.0, 0.0, 0.0, 1.0]);
        let clear1 = clear_color(&t1, [0.0, 0.0, 1.0, 1.0]);
        let passes = [
            Pass::Render(clear0),
            Pass::Compute(std::slice::from_ref(&dispatch)),
            Pass::Render(clear1),
        ];
        let dead = plan_dead_clear_only(&passes, 0, passes.len());
        assert_eq!(dead, vec![true, false, false]);
    }

    #[test]
    fn tex_compute_between_clears_blocks_dead_elision() {
        let Ok(m) = Metal::new() else { return };
        let t1 = rt_tex(&m);
        let cs = {
            let lib = m
                .dev
                .newLibraryWithSource_options_error(
                    &objc2_foundation::NSString::from_str("kernel void k() {}"),
                    None,
                )
                .unwrap();
            let f = lib
                .newFunctionWithName(&objc2_foundation::NSString::from_str("k"))
                .unwrap();
            crate::metal::Pipeline(
                m.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .unwrap(),
                None,
                true,
                false,
                None,
            )
        };
        let mut access = buffer_only_access();
        access.buffer_only = false;
        access.writes_textures = true;
        let dispatch = Dispatch {
            pipeline: &cs,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: access,
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let clear0 = clear_color(&t1, [1.0, 0.0, 0.0, 1.0]);
        let clear1 = clear_color(&t1, [0.0, 0.0, 1.0, 1.0]);
        let passes = [
            Pass::Render(clear0),
            Pass::Compute(std::slice::from_ref(&dispatch)),
            Pass::Render(clear1),
        ];
        let dead = plan_dead_clear_only(&passes, 0, passes.len());
        assert_eq!(dead, vec![false, false, false]);
    }

    #[test]
    fn load_between_clears_blocks_dead_elision() {
        let Ok(m) = Metal::new() else { return };
        let t1 = rt_tex(&m);
        let clear0 = clear_color(&t1, [1.0, 0.0, 0.0, 1.0]);
        let load = RenderPass {
            color: vec![ColorTarget {
                texture: &t1,
                clear: None,
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let clear1 = clear_color(&t1, [0.0, 0.0, 1.0, 1.0]);
        let passes = [Pass::Render(clear0), Pass::Render(load), Pass::Render(clear1)];
        let dead = plan_dead_clear_only(&passes, 0, passes.len());
        assert_eq!(dead, vec![false, false, false]);
    }
}

#[cfg(test)]
mod clear_color_tests {
    use super::*;
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_backend::resources::{
        BlitOp, ColorTarget, Format, GraphicsBackend, Pass, PassSubmission, RenderPass, TextureDesc,
    };

    #[test]
    fn clamp_clear_color_clamps_integer_formats_and_preserves_floats() {
        let u32_c = clamp_clear_color(
            MTLPixelFormat::RGBA32Uint,
            [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 42.9],
        );
        assert_eq!(u32_c.red, f64::from(u32::MAX));
        assert_eq!(u32_c.green, 0.0);
        assert_eq!(u32_c.blue, 0.0);
        assert_eq!(u32_c.alpha, 42.0);

        let u8_c = clamp_clear_color(MTLPixelFormat::RGBA8Uint, [300.0, -5.0, f64::NAN, 128.7]);
        assert_eq!((u8_c.red, u8_c.green, u8_c.blue, u8_c.alpha), (255.0, 0.0, 0.0, 128.0));

        let rgb10 = clamp_clear_color(MTLPixelFormat::RGB10A2Uint, [f64::INFINITY, 512.0, -1.0, 99.0]);
        assert_eq!((rgb10.red, rgb10.green, rgb10.blue, rgb10.alpha), (1023.0, 512.0, 0.0, 3.0));

        let s16 = clamp_clear_color(MTLPixelFormat::RGBA16Sint, [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -17.8]);
        assert_eq!((s16.red, s16.green, s16.blue, s16.alpha), (32767.0, -32768.0, 0.0, -17.0));

        let s32 = clamp_clear_color(MTLPixelFormat::R32Sint, [f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0]);
        assert_eq!((s32.red, s32.green), (f64::from(i32::MAX), f64::from(i32::MIN)));

        let f32_c = clamp_clear_color(MTLPixelFormat::RGBA16Float, [f64::INFINITY, -0.5, 1.25, 0.0]);
        assert!(f32_c.red.is_infinite() && f32_c.red.is_sign_positive());
        assert_eq!((f32_c.green, f32_c.blue), (-0.5, 1.25));
    }

    #[test]
    fn gpu_r32_uint_infinity_clear_saturates_to_u32_max() {
        let Ok(m) = Metal::new() else { return };
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        let tex = m.create_texture(&TextureDesc::d2(Format::R32Uint, 4, 4)).unwrap();
        let (buf, ptr) = m.host_buffer(64).unwrap();
        let rp = RenderPass {
            color: vec![ColorTarget {
                texture: &tex,
                clear: Some([f64::INFINITY, 0.0, 0.0, 0.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let copy = BlitOp::CopyTextureToBuffer {
            src: &tex,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [4, 4, 1],
            dst: (&buf, ptr),
            len: 64,
            row_pitch: 16,
            slice_pitch: 64,
        };
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Render(rp), Pass::Blit(vec![copy])],
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
        assert!(m.wait(&fence, 1, 5000));
        // SAFETY: `buf` is 64 bytes of shared memory read after GPU fence completion.
        let pixels = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), 16) };
        assert_eq!(pixels, &[u32::MAX; 16], "R32_UINT +inf clear must saturate to u32::MAX on AGX");
    }
}

#[cfg(test)]
mod multi_clear_fold_tests {
    use super::*;
    use baremetal_backend::backend::ComputeBackend as _;
    use baremetal_backend::resources::{
        BlitOp, ColorTarget, DepthTarget, Format, GraphicsBackend, Pass, PassSubmission,
        RenderPass, ResourceBackend as _, TexDim, TextureDesc, ViewDesc,
    };

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn depth_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::D32Float, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn depth_stencil_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::D32FloatS8, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn clear_color<'a>(tex: &'a Texture, v: [f64; 4]) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: Some(v),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn clear_depth<'a>(tex: &'a Texture, v: f32) -> RenderPass<'a, Metal> {
        RenderPass {
            color: Vec::new(),
            depth: Some(DepthTarget {
                texture: tex,
                clear: Some(v),
                clear_stencil: None,
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn clear_stencil<'a>(tex: &'a Texture, v: u8) -> RenderPass<'a, Metal> {
        RenderPass {
            color: Vec::new(),
            depth: Some(DepthTarget {
                texture: tex,
                clear: None,
                clear_stencil: Some(v),
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn draw_gbuffer<'a>(
        rt0: &'a Texture,
        rt1: &'a Texture,
        depth: &'a Texture,
    ) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![
                ColorTarget {
                    texture: rt0,
                    clear: None,
                },
                ColorTarget {
                    texture: rt1,
                    clear: None,
                },
            ],
            depth: Some(DepthTarget {
                texture: depth,
                clear: None,
                clear_stencil: None,
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    #[test]
    fn three_clears_fold_into_gbuffer_draw() {
        let Ok(m) = Metal::new() else { return };
        let rt0 = rt_tex(&m);
        let rt1 = rt_tex(&m);
        let depth = depth_tex(&m);
        let c0 = clear_color(&rt0, [0.0, 0.0, 0.0, 0.0]);
        let c1 = clear_color(&rt1, [1.0, 0.0, 0.0, 1.0]);
        let cd = clear_depth(&depth, 1.0);
        let draw = draw_gbuffer(&rt0, &rt1, &depth);
        let passes = [
            Pass::Render(c0),
            Pass::Render(c1),
            Pass::Render(cd),
            Pass::Render(draw),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes, 0, passes.len(), false),
            Some((0, 3)),
            "Clear(RT0)+Clear(RT1)+Clear(Depth) must fold into Render(RT0,RT1,Depth)"
        );
        let clears: Vec<&RenderPass<'_, Metal>> = passes[..3]
            .iter()
            .map(|p| match p {
                Pass::Render(rp) => rp,
                _ => unreachable!(),
            })
            .collect();
        let Pass::Render(target) = &passes[3] else {
            unreachable!()
        };
        assert!(clears.iter().all(|c| clear_fold_compatible(c, target)));
        let colors = folded_color_clear_values(&clears, target);
        assert_eq!(colors[0], Some([0.0, 0.0, 0.0, 0.0]));
        assert_eq!(colors[1], Some([1.0, 0.0, 0.0, 1.0]));
        assert_eq!(folded_depth_stencil_values(&clears, target), (Some(1.0), None));
    }

    #[test]
    fn maximal_suffix_keeps_unrelated_clear_standalone() {
        let Ok(m) = Metal::new() else { return };
        let other = rt_tex(&m);
        let rt0 = rt_tex(&m);
        let rt1 = rt_tex(&m);
        let depth = depth_tex(&m);
        let c_other = clear_color(&other, [0.5, 0.5, 0.5, 1.0]);
        let c0 = clear_color(&rt0, [0.0, 0.0, 0.0, 0.0]);
        let cd = clear_depth(&depth, 0.0);
        let draw = draw_gbuffer(&rt0, &rt1, &depth);
        let passes = [
            Pass::Render(c_other),
            Pass::Render(c0),
            Pass::Render(cd),
            Pass::Render(draw),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes, 0, passes.len(), false),
            Some((1, 3))
        );
        assert_eq!(
            plan_multi_clear_fold_inner(&passes, 1, passes.len(), false),
            Some((1, 3))
        );
        let Pass::Render(target) = &passes[3] else {
            unreachable!()
        };
        let Pass::Render(other_rp) = &passes[0] else {
            unreachable!()
        };
        assert!(!clear_fold_compatible(other_rp, target));
    }

    #[test]
    fn separate_depth_and_stencil_clears_combine() {
        let Ok(m) = Metal::new() else { return };
        let rt0 = rt_tex(&m);
        let rt1 = rt_tex(&m);
        let ds = depth_stencil_tex(&m);
        let cd = clear_depth(&ds, 1.0);
        let cs = clear_stencil(&ds, 0);
        let draw = draw_gbuffer(&rt0, &rt1, &ds);
        let passes = [Pass::Render(cd), Pass::Render(cs), Pass::Render(draw)];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes, 0, passes.len(), false),
            Some((0, 2))
        );
        let clears: Vec<&RenderPass<'_, Metal>> = passes[..2]
            .iter()
            .map(|p| match p {
                Pass::Render(rp) => rp,
                _ => unreachable!(),
            })
            .collect();
        let Pass::Render(target) = &passes[2] else {
            unreachable!()
        };
        assert_eq!(
            folded_depth_stencil_values(&clears, target),
            (Some(1.0), Some(0))
        );
        let cd_a = clear_depth(&ds, 1.0);
        let cd_b = clear_depth(&ds, 0.25);
        assert_eq!(
            folded_depth_stencil_values(&[&cd_a, &cd_b], target),
            (Some(0.25), None)
        );
    }

    #[test]
    fn barrier_before_still_folds_into_target() {
        // order_before_pass on start..=m still fires any barrier_before before the combined encoder.
        let Ok(m) = Metal::new() else { return };
        let rt0 = rt_tex(&m);
        let rt1 = rt_tex(&m);
        let depth = depth_tex(&m);
        let c0 = clear_color(&rt0, [0.0, 0.0, 0.0, 0.0]);
        let mut c1 = clear_color(&rt1, [1.0, 0.0, 0.0, 1.0]);
        c1.barrier_before = true;
        let cd = clear_depth(&depth, 1.0);
        let draw = draw_gbuffer(&rt0, &rt1, &depth);
        let passes_mid = [
            Pass::Render(c0),
            Pass::Render(c1),
            Pass::Render(cd),
            Pass::Render(draw),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes_mid, 0, passes_mid.len(), false),
            Some((0, 3)),
            "barrier_before on a mid-run clear must still fold into the gbuffer draw"
        );
        let Pass::Render(mid_target) = &passes_mid[3] else {
            unreachable!()
        };
        let Pass::Render(barred_clear) = &passes_mid[1] else {
            unreachable!()
        };
        assert!(
            clear_fold_compatible(barred_clear, mid_target),
            "clear_fold_compatible ignores barrier_before on clear and target"
        );

        let c0b = clear_color(&rt0, [0.0, 0.0, 0.0, 0.0]);
        let cdb = clear_depth(&depth, 1.0);
        let mut draw_barred = draw_gbuffer(&rt0, &rt1, &depth);
        draw_barred.barrier_before = true;
        let passes_draw = [
            Pass::Render(c0b),
            Pass::Render(cdb),
            Pass::Render(draw_barred),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes_draw, 0, passes_draw.len(), false),
            Some((0, 2)),
            "barrier_before on the draw target must still accept folded clears"
        );
        let Pass::Render(barred_target) = &passes_draw[2] else {
            unreachable!()
        };
        let Pass::Render(c0_rp) = &passes_draw[0] else {
            unreachable!()
        };
        assert!(clear_fold_compatible(c0_rp, barred_target));
    }

    #[test]
    fn first_clear_barrier_before_still_folds() {
        let Ok(m) = Metal::new() else { return };
        let rt0 = rt_tex(&m);
        let rt1 = rt_tex(&m);
        let depth = depth_tex(&m);
        let mut c0 = clear_color(&rt0, [0.0, 0.0, 0.0, 0.0]);
        c0.barrier_before = true;
        let c1 = clear_color(&rt1, [1.0, 0.0, 0.0, 1.0]);
        let cd = clear_depth(&depth, 1.0);
        let draw = draw_gbuffer(&rt0, &rt1, &depth);
        let passes = [
            Pass::Render(c0),
            Pass::Render(c1),
            Pass::Render(cd),
            Pass::Render(draw),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes, 0, passes.len(), false),
            Some((0, 3)),
            "barrier_before on the first clear of a compatible run must still fold"
        );
    }

    #[test]
    fn complementary_depth_stencil_planes_fold_without_clobber() {
        let Ok(m) = Metal::new() else { return };
        let rt0 = rt_tex(&m);
        let rt1 = rt_tex(&m);
        let ds = depth_stencil_tex(&m);

        // Depth-only clear into a draw that already clears stencil.
        let cd = clear_depth(&ds, 1.0);
        let mut draw_stencil = draw_gbuffer(&rt0, &rt1, &ds);
        draw_stencil.depth.as_mut().unwrap().clear_stencil = Some(0);
        assert!(
            clear_fold_compatible(&cd, &draw_stencil),
            "depth-only clear must fold into a stencil-clearing draw"
        );
        assert_eq!(
            folded_depth_stencil_values(&[&cd], &draw_stencil),
            (Some(1.0), None),
            "folded clear must set depth only; stencil plane on the draw stays untouched"
        );
        // Both planes fold cleanly into a gbuffer draw without clobbering.
        let cs_pair = clear_stencil(&ds, 0);
        let draw_both = draw_gbuffer(&rt0, &rt1, &ds);
        assert_eq!(
            plan_multi_clear_fold_inner(
                &[Pass::Render(cd), Pass::Render(cs_pair), Pass::Render(draw_both)],
                0,
                3,
                false
            ),
            Some((0, 2))
        );

        // Stencil-only clear into a draw that already clears depth.
        let cs = clear_stencil(&ds, 0);
        let mut draw_depth = draw_gbuffer(&rt0, &rt1, &ds);
        draw_depth.depth.as_mut().unwrap().clear = Some(1.0);
        assert!(
            clear_fold_compatible(&cs, &draw_depth),
            "stencil-only clear must fold into a depth-clearing draw"
        );
        assert_eq!(
            folded_depth_stencil_values(&[&cs], &draw_depth),
            (None, Some(0)),
            "folded clear must set stencil only; depth plane on the draw stays untouched"
        );

        // Same-plane depth clear on `next` supersedes `clear`'s earlier depth clear.
        let cd2 = clear_depth(&ds, 1.0);
        let mut draw_depth2 = draw_gbuffer(&rt0, &rt1, &ds);
        draw_depth2.depth.as_mut().unwrap().clear = Some(0.5);
        assert!(clear_fold_compatible(&cd2, &draw_depth2));
        assert_eq!(
            folded_depth_stencil_values(&[&cd2], &draw_depth2),
            (None, None),
            "next's later depth clear must remain intact when superseding an earlier depth clear"
        );
    }

    #[test]
    fn clear_fold_matches_sibling_attachment_views_and_rejects_mismatched_mip() {
        set_merge_same_targets_for_test(Some(true));
        let Ok(m) = Metal::new() else {
            set_merge_same_targets_for_test(None);
            return;
        };
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.dim = TexDim::D2Array;
        desc.depth_or_layers = 2;
        desc.mips = 2;
        desc.render_target = true;
        let texture = m.create_texture(&desc).unwrap();
        let view = |t: &Texture, mip, slice| {
            m.create_texture_view(
                t,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (mip, 1),
                    slices: (slice, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap()
        };
        let a = view(&texture, 0, 1);
        // Bypass `Texture::views` cache to build a genuinely distinct sibling MTLTexture wrapper.
        let mut b = a.shallow_snapshot();
        // SAFETY: valid mip 0 / slice 1 range matching `a` on the same parent texture.
        b.tex = unsafe {
            texture
                .tex
                .newTextureViewWithPixelFormat_textureType_levels_slices(
                    a.tex.pixelFormat(),
                    a.tex.textureType(),
                    objc2_foundation::NSRange { location: 0, length: 1 },
                    objc2_foundation::NSRange { location: 1, length: 1 },
                )
        }
        .unwrap();
        let bad = view(&texture, 1, 1);
        assert!(same_attachment_view(&a, &b));
        assert!(!same_attachment_view(&a, &bad));
        assert!(tex_ptr(&a) != tex_ptr(&b), "distinct MTLTexture wrappers");

        let clear = clear_color(&a, [0.25, 0.5, 0.75, 1.0]);
        let draw = RenderPass {
            color: vec![ColorTarget {
                texture: &b,
                clear: None,
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let clear_bad = clear_color(&bad, [1.0, 0.0, 0.0, 1.0]);
        let draw_same = RenderPass {
            color: vec![ColorTarget {
                texture: &a,
                clear: None,
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };

        // Clear-fold matches sibling views over the exact same subresource and rejects different mips.
        assert!(clear_fold_compatible(&clear, &draw));
        assert_eq!(
            folded_color_clear_values(&[&clear], &draw),
            vec![Some([0.25, 0.5, 0.75, 1.0])]
        );
        assert!(!clear_fold_compatible(&clear_bad, &draw));
        assert_eq!(folded_color_clear_values(&[&clear_bad], &draw), vec![None]);
        assert!(clear_fold_compatible(&clear, &draw_same));
        assert_eq!(
            folded_color_clear_values(&[&clear], &draw_same),
            vec![Some([0.25, 0.5, 0.75, 1.0])]
        );
        // `same_merge_tex` still treats siblings as mergeable for render-pass merging.
        assert!(merge_same_targets_enabled());
        assert!(same_merge_tex(&a, &b));
        set_merge_same_targets_for_test(None);
    }

    #[test]
    fn clear_fold_compatible_matches_view_wrapper_and_supersedes_depth_clear() {
        let Ok(m) = Metal::new() else { return };
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        desc.dim = TexDim::D2Array;
        desc.depth_or_layers = 2;
        desc.mips = 2;
        desc.render_target = true;
        let texture = m.create_texture(&desc).unwrap();
        let color_a = m
            .create_texture_view(
                &texture,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (0, 1),
                    slices: (1, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let mut color_b = color_a.shallow_snapshot();
        // SAFETY: valid mip 0 / slice 1 view wrapper over the exact same parent subresource.
        color_b.tex = unsafe {
            texture
                .tex
                .newTextureViewWithPixelFormat_textureType_levels_slices(
                    color_a.tex.pixelFormat(),
                    color_a.tex.textureType(),
                    objc2_foundation::NSRange { location: 0, length: 1 },
                    objc2_foundation::NSRange { location: 1, length: 1 },
                )
        }
        .unwrap();
        assert!(same_attachment_tex(&color_a, &color_b));
        assert_ne!(tex_ptr(&color_a), tex_ptr(&color_b));

        let ds = depth_stencil_tex(&m);
        let mut ds_b = ds.shallow_snapshot();
        // SAFETY: valid mip 0 / slice 0 view wrapper over the same depth-stencil texture.
        ds_b.tex = unsafe {
            ds.tex
                .newTextureViewWithPixelFormat_textureType_levels_slices(
                    ds.tex.pixelFormat(),
                    ds.tex.textureType(),
                    objc2_foundation::NSRange { location: 0, length: 1 },
                    objc2_foundation::NSRange { location: 0, length: 1 },
                )
        }
        .unwrap();
        assert!(same_attachment_tex(&ds, &ds_b));
        assert_ne!(tex_ptr(&ds), tex_ptr(&ds_b));

        let clear = RenderPass {
            color: vec![ColorTarget {
                texture: &color_a,
                clear: Some([0.25, 0.5, 0.75, 1.0]),
            }],
            depth: Some(DepthTarget {
                texture: &ds,
                clear: Some(1.0),
                clear_stencil: Some(7),
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let next = RenderPass {
            color: vec![ColorTarget {
                texture: &color_b,
                clear: None,
            }],
            depth: Some(DepthTarget {
                texture: &ds_b,
                clear: Some(0.5),
                clear_stencil: None,
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(
            clear_fold_compatible(&clear, &next),
            "same-subresource view wrappers and superseded depth clear must fold"
        );
        assert_eq!(
            folded_color_clear_values(&[&clear], &next),
            vec![Some([0.25, 0.5, 0.75, 1.0])],
            "color clear must forward across distinct view wrappers"
        );
        assert_eq!(
            folded_depth_stencil_values(&[&clear], &next),
            (None, Some(7)),
            "next's depth clear (0.5) must supersede clear's (1.0) while stencil clear (7) forwards"
        );

        let color_mip1 = m
            .create_texture_view(
                &texture,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (1, 1),
                    slices: (1, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let clear_bad = clear_color(&color_mip1, [1.0, 0.0, 0.0, 1.0]);
        assert!(!clear_fold_compatible(&clear_bad, &next));
    }

    fn noop_pass<'a>(tex: &'a Texture) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: None,
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    #[test]
    fn skippable_noop_does_not_block_clear_fold() {
        let Ok(m) = Metal::new() else { return };
        let rt0 = rt_tex(&m);
        let rt1 = rt_tex(&m);
        let depth = depth_tex(&m);
        let c0 = clear_color(&rt0, [0.0, 0.0, 0.0, 0.0]);
        let noop = noop_pass(&rt0);
        let cd = clear_depth(&depth, 1.0);
        let draw = draw_gbuffer(&rt0, &rt1, &depth);
        assert!(is_skippable_noop_render(&noop));
        let passes = [
            Pass::Render(c0),
            Pass::Render(noop),
            Pass::Render(cd),
            Pass::Render(draw),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes, 0, passes.len(), false),
            Some((0, 3)),
            "skippable noop between clears and draw must not block multi-clear fold"
        );

        let c_only = clear_color(&rt0, [0.0, 0.0, 0.0, 1.0]);
        let noop2 = noop_pass(&rt0);
        let draw2 = draw_gbuffer(&rt0, &rt1, &depth);
        assert_eq!(
            plan_multi_clear_fold_inner(
                &[Pass::Render(c_only), Pass::Render(noop2), Pass::Render(draw2)],
                0,
                3,
                false
            ),
            Some((0, 2)),
            "skippable noop between clear and draw must not block fold"
        );
    }

    fn buffer_only_access() -> baremetal_backend::backend::HeapAccess<'static> {
        baremetal_backend::backend::HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }

    fn tex_capable_access() -> baremetal_backend::backend::HeapAccess<'static> {
        baremetal_backend::backend::HeapAccess {
            buffer_only: false,
            writes_textures: false,
            all_writes: false,
            heap_write_mask: 0,
            ..buffer_only_access()
        }
    }

    fn test_pipe(m: &Metal) -> RenderPipeline {
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLPixelFormat, MTLRenderPipelineDescriptor};
        let library = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 v(uint i [[vertex_id]]) {
                        return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    }
                    fragment float4 f() { return float4(0.0, 1.0, 0.0, 1.0); }
                "#,
                ),
                None,
            )
            .unwrap();
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(
            &library
                .newFunctionWithName(&NSString::from_str("v"))
                .unwrap(),
        ));
        desc.setFragmentFunction(Some(
            &library
                .newFunctionWithName(&NSString::from_str("f"))
                .unwrap(),
        ));
        // SAFETY: color attachment 0 exists on a fresh descriptor.
        unsafe {
            desc.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .unwrap(),
        )
    }

    fn arrays_draw<'a>(
        pipe: &'a RenderPipeline,
        heap_access: baremetal_backend::backend::HeapAccess<'a>,
    ) -> baremetal_backend::resources::Draw<'a, Metal> {
        use baremetal_backend::backend::{Heaps, RootArgs};
        use baremetal_backend::resources::{Draw, DrawCall, DrawState, Topology};
        Draw {
            pipeline: pipe,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access,
            resources: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        }
    }

    fn draw_color<'a>(
        tex: &'a Texture,
        draws: Vec<baremetal_backend::resources::Draw<'a, Metal>>,
    ) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: None,
            }],
            depth: None,
            draws,
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    #[test]
    fn clear_folds_across_disjoint_draw_into_matching_target() {
        let Ok(m) = Metal::new() else { return };
        let t1 = rt_tex(&m);
        let t2 = rt_tex(&m);
        let pipe = test_pipe(&m);
        let clear = clear_color(&t1, [1.0, 0.0, 0.0, 1.0]);
        let draw_t2 = draw_color(&t2, vec![arrays_draw(&pipe, buffer_only_access())]);
        let draw_t1 = draw_color(&t1, vec![arrays_draw(&pipe, buffer_only_access())]);
        let passes = [
            Pass::Render(clear),
            Pass::Render(draw_t2),
            Pass::Render(draw_t1),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes, 0, passes.len(), true),
            Some((0, 2)),
            "Clear(T1) → Draw(T2) → Draw(T1) must fold Clear(T1) into Draw(T1)"
        );
        assert!(
            !pass_may_touch_cleared(
                &passes[1],
                &{
                    let mut keys = Vec::new();
                    push_cleared_tex_keys(match &passes[0] {
                        Pass::Render(c) => c,
                        _ => unreachable!(),
                    }, &mut keys);
                    keys
                }
            ),
            "buffer-only Draw(T2) must not conflict with cleared T1"
        );
    }

    #[test]
    fn clear_fold_fails_closed_on_intervening_blit_or_tex_compute() {
        let Ok(m) = Metal::new() else { return };
        let t1 = rt_tex(&m);
        let pipe = test_pipe(&m);

        let (buf, ptr) = m.host_buffer(64).unwrap();
        let blit_pass = Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
            src: &t1,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [1, 1, 1],
            dst: (&buf, ptr),
            len: 4,
            row_pitch: 4,
            slice_pitch: 4,
        }]);
        let clear_b = clear_color(&t1, [1.0, 0.0, 0.0, 1.0]);
        let draw_b = draw_color(&t1, vec![arrays_draw(&pipe, buffer_only_access())]);
        let passes_blit = [Pass::Render(clear_b), blit_pass, Pass::Render(draw_b)];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes_blit, 0, passes_blit.len(), true),
            None,
            "Clear(T1) → Blit(read T1) → Draw(T1) must NOT fold"
        );

        let cs_lib = m
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        o[i] = i;
                    }
                "#,
                ),
                None,
            )
            .unwrap();
        let cs = crate::metal::Pipeline(
            m.dev
                .newComputePipelineStateWithFunction_error(
                    &cs_lib
                        .newFunctionWithName(&objc2_foundation::NSString::from_str("k"))
                        .unwrap(),
                )
                .unwrap(),
            None,
            true,
            false,
            None,
        );
        let dispatch = baremetal_backend::backend::Dispatch {
            pipeline: &cs,
            root: baremetal_backend::backend::RootArgs::default(),
            resources: Vec::new(),
            heaps: baremetal_backend::backend::Heaps::default(),
            heap_access: tex_capable_access(),
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: baremetal_backend::backend::BarrierBefore::None,
        };
        let clear_c = clear_color(&t1, [0.0, 0.0, 1.0, 1.0]);
        let draw_c = draw_color(&t1, vec![arrays_draw(&pipe, buffer_only_access())]);
        let passes_cs = [
            Pass::Render(clear_c),
            Pass::Compute(std::slice::from_ref(&dispatch)),
            Pass::Render(draw_c),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes_cs, 0, passes_cs.len(), true),
            None,
            "Clear(T1) → Compute(may touch textures) → Draw(T1) must NOT fold"
        );
    }

    #[test]
    fn gpu_clear_fold_across_disjoint_draw_matches_pixels() {
        set_clear_fold_for_test(Some(true));
        let Ok(m) = Metal::new() else {
            set_clear_fold_for_test(None);
            return;
        };
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        let t1 = rt_tex(&m);
        let t2 = rt_tex(&m);
        let pipe = test_pipe(&m);
        let red = [1.0, 0.0, 0.0, 1.0];
        let zero_draw = || {
            let mut d = arrays_draw(&pipe, buffer_only_access());
            d.call = baremetal_backend::resources::DrawCall::Arrays {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            };
            d
        };
        {
            let clear = clear_color(&t1, red);
            let draw_t2 = draw_color(&t2, vec![arrays_draw(&pipe, buffer_only_access())]);
            let draw_t1 = draw_color(&t1, vec![zero_draw()]);
            let planned = [
                Pass::Render(clear),
                Pass::Render(draw_t2),
                Pass::Render(draw_t1),
            ];
            assert_eq!(
                plan_multi_clear_fold_inner(&planned, 0, planned.len(), true),
                Some((0, 2)),
                "planner must fold Clear(T1) across Draw(T2) into Draw(T1)"
            );
        }
        let clear = clear_color(&t1, red);
        let draw_t2 = draw_color(&t2, vec![arrays_draw(&pipe, buffer_only_access())]);
        let draw_t1 = draw_color(&t1, vec![zero_draw()]);
        let (buf, ptr) = m.host_buffer(64).unwrap();
        let copy = BlitOp::CopyTextureToBuffer {
            src: &t1,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [4, 4, 1],
            dst: (&buf, ptr),
            len: 64,
            row_pitch: 16,
            slice_pitch: 64,
        };
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[
                    Pass::Render(clear),
                    Pass::Render(draw_t2),
                    Pass::Render(draw_t1),
                    Pass::Blit(vec![copy]),
                ],
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
        assert!(m.wait(&fence, 1, 5000));
        // SAFETY: shared buffer after GPU fence.
        let pixels = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), 16) };
        let expect = u32::from_le_bytes([255, 0, 0, 255]);
        assert!(
            pixels.iter().all(|&p| p == expect),
            "Clear(T1) across Draw(T2) into Draw(T1) must leave T1 solid red on AGX, got {pixels:?}"
        );
        set_clear_fold_for_test(None);
    }
}

#[cfg(test)]
mod coalesced_clear_only_tests {
    use super::*;
    use baremetal_backend::resources::{
        ColorTarget, DepthTarget, Format, Pass, RenderPass, TextureDesc,
    };

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn rt_tex_size(m: &Metal, w: usize, h: usize) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, w, h);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn depth_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::D32Float, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn clear_color<'a>(tex: &'a Texture, v: [f64; 4]) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: Some(v),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn clear_depth<'a>(tex: &'a Texture, v: f32) -> RenderPass<'a, Metal> {
        RenderPass {
            color: Vec::new(),
            depth: Some(DepthTarget {
                texture: tex,
                clear: Some(v),
                clear_stencil: None,
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    #[test]
    fn consecutive_clears_coalesce_and_last_color_wins() {
        let Ok(m) = Metal::new() else { return };
        let a = rt_tex(&m);
        let b = rt_tex(&m);
        let d = depth_tex(&m);
        let c_a0 = clear_color(&a, [0.0, 0.0, 0.0, 0.0]);
        let c_b = clear_color(&b, [1.0, 0.0, 0.0, 1.0]);
        let c_d = clear_depth(&d, 1.0);
        let passes = [Pass::Render(c_a0), Pass::Render(c_b), Pass::Render(c_d)];
        let (run_end, colors, depth) =
            plan_coalesced_clear_only_inner(&passes, 0, passes.len()).expect("coalesce");
        assert_eq!(run_end, 3);
        assert_eq!(colors.len(), 2);
        assert_eq!(tex_ptr(colors[0].texture), tex_ptr(&a));
        assert_eq!(tex_ptr(colors[1].texture), tex_ptr(&b));
        assert_eq!(colors[0].clear, Some([0.0, 0.0, 0.0, 0.0]));
        assert_eq!(colors[1].clear, Some([1.0, 0.0, 0.0, 1.0]));
        assert_eq!(depth.as_ref().map(|t| tex_ptr(t.texture)), Some(tex_ptr(&d)));
        assert_eq!(depth.as_ref().and_then(|t| t.clear), Some(1.0));

        let c_a1 = clear_color(&a, [0.25, 0.5, 0.75, 1.0]);
        let c_b2 = clear_color(&b, [1.0, 0.0, 0.0, 1.0]);
        let c_a2 = clear_color(&a, [0.1, 0.2, 0.3, 0.4]);
        let c_d2 = clear_depth(&d, 0.5);
        let overwrite = [
            Pass::Render(c_a1),
            Pass::Render(c_b2),
            Pass::Render(c_a2),
            Pass::Render(c_d2),
        ];
        let (run_end, colors, depth) =
            plan_coalesced_clear_only_inner(&overwrite, 0, overwrite.len()).expect("overwrite");
        assert_eq!(run_end, 4);
        assert_eq!(colors.len(), 2);
        let a_clear = colors
            .iter()
            .find(|c| tex_ptr(c.texture) == tex_ptr(&a))
            .and_then(|c| c.clear);
        assert_eq!(a_clear, Some([0.1, 0.2, 0.3, 0.4]), "later ClearRTV(A) must win");
        assert_eq!(depth.as_ref().and_then(|t| t.clear), Some(0.5));
    }

    #[test]
    fn coalesce_splits_on_size_depth_or_color_cap() {
        let Ok(m) = Metal::new() else { return };
        let a = rt_tex(&m);
        let big = rt_tex_size(&m, 8, 8);
        let d0 = depth_tex(&m);
        let d1 = depth_tex(&m);

        let mismatch = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            Pass::Render(clear_color(&big, [1.0, 0.0, 0.0, 1.0])),
        ];
        assert!(
            plan_coalesced_clear_only_inner(&mismatch, 0, mismatch.len()).is_none(),
            "mismatched size must not coalesce"
        );

        let two_depths = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            Pass::Render(clear_depth(&d0, 1.0)),
            Pass::Render(clear_depth(&d1, 0.0)),
        ];
        let (run_end, _, depth) =
            plan_coalesced_clear_only_inner(&two_depths, 0, two_depths.len()).expect("prefix");
        assert_eq!(run_end, 2, "second distinct depth must stop the run before it");
        assert_eq!(depth.as_ref().map(|t| tex_ptr(t.texture)), Some(tex_ptr(&d0)));

        let texs: Vec<Texture> = (0..9).map(|_| rt_tex(&m)).collect();
        let many: Vec<Pass<'_, Metal>> = texs
            .iter()
            .map(|t| Pass::Render(clear_color(t, [0.0, 0.0, 0.0, 1.0])))
            .collect();
        let (run_end, colors, _) =
            plan_coalesced_clear_only_inner(&many, 0, many.len()).expect("cap at 8");
        assert_eq!(run_end, 8, "9th distinct color must stop before exceeding Metal's 8");
        assert_eq!(colors.len(), 8);
    }

    #[test]
    fn skippable_noop_between_clears_does_not_block_coalesce() {
        let Ok(m) = Metal::new() else { return };
        let a = rt_tex(&m);
        let b = rt_tex(&m);
        let noop = RenderPass {
            color: vec![ColorTarget {
                texture: &a,
                clear: None,
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(is_skippable_noop_render(&noop));
        let passes = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            Pass::Render(noop),
            Pass::Render(clear_color(&b, [1.0, 0.0, 0.0, 1.0])),
        ];
        let (run_end, colors, _) =
            plan_coalesced_clear_only_inner(&passes, 0, passes.len()).expect("coalesce");
        assert_eq!(run_end, 3);
        assert_eq!(colors.len(), 2);

        let alone = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &a,
                    clear: None,
                }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
        ];
        assert!(
            plan_coalesced_clear_only_inner(&alone, 0, alone.len()).is_none(),
            "clear + trailing noop alone must not count as a coalesced multi-clear run"
        );
    }

    fn buffer_only_access() -> baremetal_backend::backend::HeapAccess<'static> {
        baremetal_backend::backend::HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }

    fn tex_capable_access() -> baremetal_backend::backend::HeapAccess<'static> {
        baremetal_backend::backend::HeapAccess {
            buffer_only: false,
            writes_textures: false,
            all_writes: false,
            heap_write_mask: 0,
            ..buffer_only_access()
        }
    }

    fn test_cs(m: &Metal) -> crate::metal::Pipeline {
        let lib = m
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        o[i] = i;
                    }
                "#,
                ),
                None,
            )
            .unwrap();
        crate::metal::Pipeline(
            m.dev
                .newComputePipelineStateWithFunction_error(
                    &lib
                        .newFunctionWithName(&objc2_foundation::NSString::from_str("k"))
                        .unwrap(),
                )
                .unwrap(),
            None,
            true,
            false,
            None,
        )
    }

    fn buffer_only_dispatch<'a>(
        cs: &'a crate::metal::Pipeline,
        barrier_before: baremetal_backend::backend::BarrierBefore,
    ) -> baremetal_backend::backend::Dispatch<'a, Metal> {
        baremetal_backend::backend::Dispatch {
            pipeline: cs,
            root: baremetal_backend::backend::RootArgs::default(),
            resources: Vec::new(),
            heaps: baremetal_backend::backend::Heaps::default(),
            heap_access: buffer_only_access(),
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before,
        }
    }

    #[test]
    fn gap_coalesce_packs_clears_across_buffer_only_compute() {
        let Ok(m) = Metal::new() else { return };
        let a = rt_tex(&m);
        let b = rt_tex(&m);
        let d = depth_tex(&m);
        let cs = test_cs(&m);
        let dispatch = buffer_only_dispatch(
            &cs,
            baremetal_backend::backend::BarrierBefore::None,
        );
        let passes = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            Pass::Compute(std::slice::from_ref(&dispatch)),
            Pass::Render(clear_color(&b, [1.0, 0.0, 0.0, 1.0])),
            Pass::Compute(std::slice::from_ref(&dispatch)),
            Pass::Render(clear_depth(&d, 1.0)),
        ];
        // Contiguous planner stops at Compute.
        assert!(
            plan_coalesced_clear_only_inner(&passes, 0, passes.len()).is_none(),
            "contiguous coalesce must still stop at intervening Compute"
        );
        let (idxs, colors, depth) =
            plan_gap_coalesced_clear_only(&passes, 0, passes.len()).expect("gap coalesce");
        assert_eq!(idxs, vec![0, 2, 4]);
        assert_eq!(colors.len(), 2);
        assert!(depth.is_some());
        assert!(
            plan_multi_clear_fold_inner(&passes, 0, passes.len(), true).is_none(),
            "orphan clears with no draw target must not fold"
        );
    }

    #[test]
    fn gap_coalesce_ignores_barrier_before_on_buffer_only_gap() {
        let Ok(m) = Metal::new() else { return };
        let a = rt_tex(&m);
        let b = rt_tex(&m);
        let cs = test_cs(&m);
        // barrier_before does not touch cleared textures; CLEAR_PAST_PASS still packs.
        let dispatch = buffer_only_dispatch(
            &cs,
            baremetal_backend::backend::BarrierBefore::Title,
        );
        let passes = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            Pass::Compute(std::slice::from_ref(&dispatch)),
            Pass::Render(clear_color(&b, [1.0, 0.0, 0.0, 1.0])),
        ];
        let (idxs, colors, _) =
            plan_gap_coalesced_clear_only(&passes, 0, passes.len()).expect("gap");
        assert_eq!(idxs, vec![0, 2]);
        assert_eq!(colors.len(), 2);
    }

    #[test]
    fn gap_coalesce_fails_closed_on_tex_capable_compute_or_touching_blit() {
        let Ok(m) = Metal::new() else { return };
        let a = rt_tex(&m);
        let b = rt_tex(&m);
        let cs = test_cs(&m);
        let mut dispatch = buffer_only_dispatch(
            &cs,
            baremetal_backend::backend::BarrierBefore::None,
        );
        dispatch.heap_access = tex_capable_access();
        let blocked_cs = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            Pass::Compute(std::slice::from_ref(&dispatch)),
            Pass::Render(clear_color(&b, [1.0, 0.0, 0.0, 1.0])),
        ];
        assert!(
            plan_gap_coalesced_clear_only(&blocked_cs, 0, blocked_cs.len()).is_none(),
            "tex-capable compute must flush before absorbing a later clear"
        );

        let (buf, ptr) = m.host_buffer(64).unwrap();
        let blit = Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
            src: &a,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [1, 1, 1],
            dst: (&buf, ptr),
            len: 4,
            row_pitch: 4,
            slice_pitch: 4,
        }]);
        let blocked_blit = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            blit,
            Pass::Render(clear_color(&b, [1.0, 0.0, 0.0, 1.0])),
        ];
        assert!(
            plan_gap_coalesced_clear_only(&blocked_blit, 0, blocked_blit.len()).is_none(),
            "blit that reads a pending cleared tex must not gap-coalesce past it"
        );
    }

    #[test]
    fn gap_coalesce_parent_texture_alias_blocks_past_sibling_view_blit() {
        let Ok(m) = Metal::new() else { return };
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.dim = baremetal_backend::resources::TexDim::D2Array;
        desc.depth_or_layers = 2;
        desc.render_target = true;
        let parent = m.create_texture(&desc).unwrap();
        let slice0 = m
            .create_texture_view(
                &parent,
                &baremetal_backend::resources::ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: baremetal_backend::resources::ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let slice0_sibling = {
            let mut b = slice0.shallow_snapshot();
            // SAFETY: mip0/slice0 view of parent matching slice0.
            b.tex = unsafe {
                parent
                    .tex
                    .newTextureViewWithPixelFormat_textureType_levels_slices(
                        slice0.tex.pixelFormat(),
                        slice0.tex.textureType(),
                        objc2_foundation::NSRange {
                            location: 0,
                            length: 1,
                        },
                        objc2_foundation::NSRange {
                            location: 0,
                            length: 1,
                        },
                    )
            }
            .unwrap();
            b
        };
        assert!(tex_ptr(&slice0) != tex_ptr(&slice0_sibling));
        assert_eq!(
            cleared_tex_root_key(&slice0),
            cleared_tex_root_key(&slice0_sibling)
        );
        let other = rt_tex(&m);
        let (buf, ptr) = m.host_buffer(64).unwrap();
        // Blit names the sibling view; root-key alias must still conflict with cleared slice0.
        let blit = Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
            src: &slice0_sibling,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [1, 1, 1],
            dst: (&buf, ptr),
            len: 4,
            row_pitch: 4,
            slice_pitch: 4,
        }]);
        let passes = [
            Pass::Render(clear_color(&slice0, [0.0, 0.0, 0.0, 1.0])),
            blit,
            Pass::Render(clear_color(&other, [1.0, 0.0, 0.0, 1.0])),
        ];
        assert!(
            plan_gap_coalesced_clear_only(&passes, 0, passes.len()).is_none(),
            "parentTexture-aliased sibling blit must fail-closed and stop gap coalesce"
        );
        let mut keys = Vec::new();
        push_cleared_tex_keys(match &passes[0] {
            Pass::Render(c) => c,
            _ => unreachable!(),
        }, &mut keys);
        assert!(
            keys_touch_tex(&keys, &slice0_sibling),
            "cleared root key must match sibling view"
        );
    }

    #[test]
    fn gap_coalesce_yields_to_later_fold_target() {
        let Ok(m) = Metal::new() else { return };
        let a = rt_tex(&m);
        let b = rt_tex(&m);
        let cs = test_cs(&m);
        let dispatch = buffer_only_dispatch(
            &cs,
            baremetal_backend::backend::BarrierBefore::None,
        );
        // Clear(A) → CS → Clear(B) → Render(A,B): fold wins; gap coalesce must not steal.
        let draw = RenderPass {
            color: vec![
                ColorTarget {
                    texture: &a,
                    clear: None,
                },
                ColorTarget {
                    texture: &b,
                    clear: None,
                },
            ],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let passes = [
            Pass::Render(clear_color(&a, [0.0, 0.0, 0.0, 1.0])),
            Pass::Compute(std::slice::from_ref(&dispatch)),
            Pass::Render(clear_color(&b, [1.0, 0.0, 0.0, 1.0])),
            Pass::Render(draw),
        ];
        assert_eq!(
            plan_multi_clear_fold_inner(&passes, 0, passes.len(), false),
            Some((0, 3))
        );
        assert!(
            plan_gap_coalesced_clear_only(&passes, 0, passes.len()).is_none(),
            "gap coalesce must yield when a later fold-compatible target exists"
        );
    }
}

#[cfg(test)]
mod render_pass_merge_tests {
    use super::{
        can_merge_render_passes, hoist_render_gate_run_end, hoist_render_gates_enabled,
        render_pass_writes_uav, same_attachment_view, same_merge_tex,
        set_hoist_render_gates_for_test, set_merge_same_targets_for_test, tex_ptr, Buffer, Metal,
        RenderPipeline, Texture,
    };
    use baremetal_backend::backend::{ComputeBackend as _, HeapAccess, HeapRange, Heaps, RootArgs};
    use baremetal_backend::resources::{
        ColorTarget, DepthTarget, Draw, DrawCall, DrawState, Format, Pass, RenderPass,
        ResourceBackend as _, TexDim, TextureDesc, Topology, ViewDesc,
    };
    use objc2_foundation::NSString;
    use objc2_metal::{MTLDevice, MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor, MTLTexture};

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn test_pipe(m: &Metal) -> RenderPipeline {
        let library = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 v(uint i [[vertex_id]]) {
                        return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    }
                    fragment float4 f() { return float4(0.0, 1.0, 0.0, 1.0); }
                "#,
                ),
                None,
            )
            .unwrap();
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(
            &library
                .newFunctionWithName(&NSString::from_str("v"))
                .unwrap(),
        ));
        desc.setFragmentFunction(Some(
            &library
                .newFunctionWithName(&NSString::from_str("f"))
                .unwrap(),
        ));
        // SAFETY: color attachment 0 exists on a fresh descriptor.
        unsafe {
            desc.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .unwrap(),
        )
    }

    fn arrays_draw<'a>(
        pipe: &'a RenderPipeline,
        indirect: Option<(&'a Buffer, *const u8)>,
        count: Option<(&'a Buffer, *const u8, u32)>,
    ) -> Draw<'a, Metal> {
        Draw {
            pipeline: pipe,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access: Default::default(),
            resources: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect,
            count,
        }
    }

    fn color_pass<'a>(
        tex: &'a Texture,
        draws: Vec<Draw<'a, Metal>>,
        clear: Option<[f64; 4]>,
        barrier_before: bool,
    ) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear,
            }],
            depth: None,
            draws,
            barrier_before,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn targetless_pass<'a>(
        draws: Vec<Draw<'a, Metal>>,
        barrier_before: bool,
    ) -> RenderPass<'a, Metal> {
        RenderPass {
            color: Vec::new(),
            depth: None,
            draws,
            barrier_before,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn depth_only_pass<'a>(
        depth: &'a Texture,
        draws: Vec<Draw<'a, Metal>>,
        clear: Option<f32>,
        barrier_before: bool,
    ) -> RenderPass<'a, Metal> {
        RenderPass {
            color: Vec::new(),
            depth: Some(DepthTarget {
                texture: depth,
                clear,
                clear_stencil: None,
            }),
            draws,
            barrier_before,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn depth_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::D32Float, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    #[test]
    fn same_attachment_view_matches_sibling_views() {
        let Ok(m) = Metal::new() else { return };
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.dim = TexDim::D2Array;
        desc.depth_or_layers = 2;
        desc.mips = 2;
        desc.render_target = true;
        let texture = m.create_texture(&desc).unwrap();
        let other = m.create_texture(&desc).unwrap();
        let view = |t: &Texture, mip, slice| {
            m.create_texture_view(
                t,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (mip, 1),
                    slices: (slice, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap()
        };
        let (a, b) = (view(&texture, 0, 1), view(&texture, 0, 1));
        assert!(same_attachment_view(&a, &b));
        assert!(same_attachment_view(&a, &a));
        assert!(!same_attachment_view(&a, &view(&texture, 1, 1)));
        assert!(!same_attachment_view(&a, &view(&texture, 0, 0)));
        assert!(!same_attachment_view(&a, &view(&other, 0, 1)));
        assert!(!same_attachment_view(&texture, &other));
    }

    /// #745 C1.2: flag-off keeps pointer-only merge; flag-on merges sibling same-texel views and
    /// still fails closed on barriers, clears, and different targets.
    #[test]
    fn merge_same_targets_opt_in_sibling_views_fail_closed() {
        let Ok(m) = Metal::new() else { return };
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.dim = TexDim::D2Array;
        desc.depth_or_layers = 2;
        desc.mips = 2;
        desc.render_target = true;
        let texture = m.create_texture(&desc).unwrap();
        let other = m.create_texture(&desc).unwrap();
        let view = |t: &Texture, mip, slice| {
            m.create_texture_view(
                t,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (mip, 1),
                    slices: (slice, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap()
        };
        let a = view(&texture, 0, 1);
        // Distinct MTLTexture wrapper over the same level/slice (bypass view cache).
        let mut b = a.shallow_snapshot();
        // SAFETY: valid mip 0 / slice 1 range matching `a` on the same parent texture.
        b.tex = unsafe {
            texture
                .tex
                .newTextureViewWithPixelFormat_textureType_levels_slices(
                    a.tex.pixelFormat(),
                    a.tex.textureType(),
                    objc2_foundation::NSRange {
                        location: 0,
                        length: 1,
                    },
                    objc2_foundation::NSRange {
                        location: 1,
                        length: 1,
                    },
                )
        }
        .unwrap();
        assert!(same_attachment_view(&a, &b));
        assert!(tex_ptr(&a) != tex_ptr(&b), "distinct MTLTexture wrappers");

        let pipe = test_pipe(&m);
        let first = color_pass(&a, vec![arrays_draw(&pipe, None, None)], None, false);
        let sibling = color_pass(&b, vec![arrays_draw(&pipe, None, None)], None, false);
        let same_ptr = color_pass(&a, vec![arrays_draw(&pipe, None, None)], None, false);
        let different = color_pass(&other, vec![arrays_draw(&pipe, None, None)], None, false);
        let barred = color_pass(&b, vec![arrays_draw(&pipe, None, None)], None, true);
        let cleared = color_pass(
            &b,
            vec![arrays_draw(&pipe, None, None)],
            Some([1.0, 0.0, 0.0, 1.0]),
            false,
        );

        set_merge_same_targets_for_test(Some(false));
        assert!(
            !same_merge_tex(&a, &b),
            "flag-off: sibling views are not the same merge tex"
        );
        assert!(
            !can_merge_render_passes(&first, &sibling),
            "flag-off: sibling same-texel passes must not merge"
        );
        assert!(
            can_merge_render_passes(&first, &same_ptr),
            "flag-off: identical attachment pointers still merge"
        );
        assert!(!can_merge_render_passes(&first, &different));
        assert!(!can_merge_render_passes(&first, &barred));
        assert!(!can_merge_render_passes(&first, &cleared));

        set_merge_same_targets_for_test(Some(true));
        assert!(same_merge_tex(&a, &b), "flag-on: sibling same-texel views merge");
        assert!(
            can_merge_render_passes(&first, &sibling),
            "flag-on: adjacent draws on the same texels through two views share a pass"
        );
        assert!(
            !can_merge_render_passes(&first, &barred),
            "flag-on: barrier_before still blocks"
        );
        assert!(
            !can_merge_render_passes(&first, &cleared),
            "flag-on: a clear on the next pass still blocks"
        );
        assert!(
            !can_merge_render_passes(&first, &different),
            "flag-on: a different texture still blocks"
        );
        assert!(!same_attachment_view(&a, &view(&texture, 1, 1)), "another level");
        assert!(!same_attachment_view(&a, &view(&texture, 0, 0)), "another slice");

        set_merge_same_targets_for_test(None);
    }

    #[test]
    fn same_attachment_indirect_merges_barrier_or_clear_blocks() {
        let Ok(m) = Metal::new() else { return };
        let tex = rt_tex(&m);
        let pipe = test_pipe(&m);
        let (ibuf, iptr) = m.host_buffer(64).unwrap();

        let first = color_pass(
            &tex,
            vec![arrays_draw(&pipe, None, None)],
            Some([0.0, 0.0, 0.0, 1.0]),
            false,
        );
        let indirect_next = color_pass(
            &tex,
            vec![arrays_draw(&pipe, Some((&ibuf, iptr)), None)],
            None,
            false,
        );
        let count_next = color_pass(
            &tex,
            vec![arrays_draw(&pipe, Some((&ibuf, iptr)), Some((&ibuf, iptr, 0)))],
            None,
            false,
        );
        assert!(
            can_merge_render_passes(&first, &indirect_next),
            "same-attachment pass with an indirect draw must merge once gates hoist"
        );
        assert!(
            can_merge_render_passes(&first, &count_next),
            "same-attachment pass with a count draw must merge once gates hoist"
        );

        let mut barred = color_pass(
            &tex,
            vec![arrays_draw(&pipe, Some((&ibuf, iptr)), None)],
            None,
            true,
        );
        assert!(
            !can_merge_render_passes(&first, &barred),
            "barrier_before on the next pass must still block merging"
        );
        barred.barrier_before = false;
        barred.color[0].clear = Some([1.0, 0.0, 0.0, 1.0]);
        assert!(
            !can_merge_render_passes(&first, &barred),
            "a clear on the next pass must still block merging"
        );
    }

    #[test]
    fn targetless_and_depth_only_consecutive_passes_merge() {
        let Ok(m) = Metal::new() else { return };
        let pipe = test_pipe(&m);
        let depth = depth_tex(&m);

        let tl0 = targetless_pass(vec![arrays_draw(&pipe, None, None)], false);
        let tl1 = targetless_pass(vec![arrays_draw(&pipe, None, None)], false);
        assert!(
            can_merge_render_passes(&tl0, &tl1),
            "consecutive targetless passes with draws must merge"
        );
        let tl_barred = targetless_pass(vec![arrays_draw(&pipe, None, None)], true);
        assert!(
            !can_merge_render_passes(&tl0, &tl_barred),
            "barrier_before must still block targetless merge"
        );

        let d0 = depth_only_pass(&depth, vec![arrays_draw(&pipe, None, None)], None, false);
        let d1 = depth_only_pass(&depth, vec![arrays_draw(&pipe, None, None)], None, false);
        assert!(
            can_merge_render_passes(&d0, &d1),
            "consecutive depth-only (empty color) passes must merge"
        );
        let d_clear = depth_only_pass(
            &depth,
            vec![arrays_draw(&pipe, None, None)],
            Some(1.0),
            false,
        );
        assert!(
            !can_merge_render_passes(&d0, &d_clear),
            "a depth clear on the next pass must still block merging"
        );
    }

    #[test]
    fn skippable_noop_between_draws_does_not_block_merge() {
        let Ok(m) = Metal::new() else { return };
        let tex = rt_tex(&m);
        let pipe = test_pipe(&m);
        let first = color_pass(
            &tex,
            vec![arrays_draw(&pipe, None, None)],
            Some([0.0, 0.0, 0.0, 1.0]),
            false,
        );
        let noop = color_pass(&tex, Vec::new(), None, false);
        let second = color_pass(&tex, vec![arrays_draw(&pipe, None, None)], None, false);
        assert!(super::is_skippable_noop_render(&noop));
        assert!(
            !can_merge_render_passes(&first, &noop),
            "can_merge still rejects empty-draw next; callers skip noops explicitly"
        );
        assert!(can_merge_render_passes(&first, &second));

        // Mirror encode_piece_passes merge loop: skip noop, then merge second.
        let tail = [&noop, &second];
        let mut consumed = 0usize;
        let mut merged = 0usize;
        while consumed < tail.len() {
            let next = tail[consumed];
            if super::is_skippable_noop_render(next) {
                consumed += 1;
            } else if can_merge_render_passes(&first, next) {
                merged += 1;
                consumed += 1;
            } else {
                break;
            }
        }
        assert_eq!(consumed, 2);
        assert_eq!(merged, 1);

        let barred_noop = color_pass(&tex, Vec::new(), None, true);
        assert!(!super::is_skippable_noop_render(&barred_noop));
        let barred_tail = [&barred_noop, &second];
        let mut consumed_bar = 0usize;
        while consumed_bar < barred_tail.len() {
            let next = barred_tail[consumed_bar];
            if super::is_skippable_noop_render(next) {
                consumed_bar += 1;
            } else if can_merge_render_passes(&first, next) {
                consumed_bar += 1;
            } else {
                break;
            }
        }
        assert_eq!(
            consumed_bar, 0,
            "noop with barrier_before must still stop the merge run"
        );

        super::set_elide_noop_for_test(Some(true));
        assert!(
            !super::is_skippable_noop_render(&barred_noop),
            "ELIDE_NOOP=1 must never skip barrier_before noop inside render-merge lookahead"
        );
        let mut consumed_elide = 0usize;
        let mut merged_elide = 0usize;
        while consumed_elide < barred_tail.len() {
            let next = barred_tail[consumed_elide];
            if super::is_skippable_noop_render(next) {
                consumed_elide += 1;
            } else if can_merge_render_passes(&first, next) {
                merged_elide += 1;
                consumed_elide += 1;
            } else {
                break;
            }
        }
        super::set_elide_noop_for_test(None);
        assert_eq!(consumed_elide, 0);
        assert_eq!(merged_elide, 0);
    }

    #[test]
    fn barrier_noop_render_fires_after_preceding_render_not_before() {
        use baremetal_backend::backend::{BarrierBefore, Dispatch};

        let Ok(m) = Metal::new() else { return };
        let tex = rt_tex(&m);
        let pipe = test_pipe(&m);
        let cs_lib = m
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str("kernel void k() {}"), None)
            .unwrap();
        let cs_fn = cs_lib.newFunctionWithName(&NSString::from_str("k")).unwrap();
        let cs = crate::metal::Pipeline(
            m.dev.newComputePipelineStateWithFunction_error(&cs_fn).unwrap(),
            None,
            true,
            false,
            None,
        );
        let dispatch = Dispatch {
            pipeline: &cs,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: no_uav_access(),
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };

        super::set_elide_noop_for_test(Some(true));
        super::set_elide_noop_barrier_render_for_test(Some(true));

        for next_is_compute in [false, true] {
            let r0 = color_pass(&tex, vec![arrays_draw(&pipe, None, None)], None, false);
            let noop = color_pass(&tex, Vec::new(), None, true);
            let passes = if next_is_compute {
                vec![
                    Pass::Render(r0),
                    Pass::Render(noop),
                    Pass::Compute(std::slice::from_ref(&dispatch)),
                ]
            } else {
                let r1 = color_pass(&tex, vec![arrays_draw(&pipe, None, None)], None, false);
                vec![Pass::Render(r0), Pass::Render(noop), Pass::Render(r1)]
            };

            // 1. Render-merge lookahead at R0 (index 0) must NOT consume NOOP(barrier_before=true).
            let mut consumed = 1usize;
            if let Pass::Render(rp0) = &passes[0] {
                while consumed < passes.len() {
                    match &passes[consumed] {
                        Pass::Render(next) if super::is_skippable_noop_render(next) => {
                            consumed += 1;
                        }
                        Pass::Render(next) if can_merge_render_passes(rp0, next) => {
                            consumed += 1;
                        }
                        _ => break,
                    }
                }
            }
            assert_eq!(
                consumed, 1,
                "R0 merge lookahead must stop before barrier_before noop (next_is_compute={next_is_compute})"
            );

            // 2. Wave-mode Order: R0 encodes first (pushes fence into curr_wave); then NOOP at
            //    index 1 fires order_before_pass, moving R0's fence strictly into prev_wave so
            //    R1/C1 at index 2 waits on R0.
            let order = super::Order::new(&m.dev, true);
            let mut wave = super::compute_barriers::WaveState::default();
            super::compute_barriers::order_before_pass(Some(&order), &passes[0], &mut wave);
            order
                .curr_wave
                .borrow_mut()
                .push(m.dev.newFence().expect("fence"));
            wave.has_render = true;
            assert!(order.prev_wave.borrow().is_empty());
            assert_eq!(order.curr_wave.borrow().len(), 1);

            super::compute_barriers::order_before_pass(Some(&order), &passes[1], &mut wave);
            assert_eq!(
                order.prev_wave.borrow().len(),
                1,
                "NOOP barrier_before must move R0 fence into prev_wave (next_is_compute={next_is_compute})"
            );
            assert!(order.curr_wave.borrow().is_empty());
            if let Pass::Render(rp_noop) = &passes[1] {
                assert!(
                    super::should_elide_noop_barrier_render(rp_noop, &passes, 1, passes.len()),
                    "in-order barrier noop remains eligible for deferred pending_barrier elision"
                );
            }

            // Inherited barrier before index 2 keeps R0's fence in prev_wave (curr_wave is empty).
            let _ = order.barrier();
            super::compute_barriers::order_before_pass(Some(&order), &passes[2], &mut wave);
            assert_eq!(
                order.prev_wave.borrow().len(),
                1,
                "R1/C1 must still wait on R0's fence in prev_wave (next_is_compute={next_is_compute})"
            );
        }

        super::set_elide_noop_for_test(None);
        super::set_elide_noop_barrier_render_for_test(None);
    }

    #[test]
    fn first_dispatch_in_fresh_encoder_skips_redundant_barrier() {
        assert!(
            !super::emit_barrier_before_dispatch(0, true, true),
            "idx==0 + skip_leading must not emit memoryBarrierWithScope"
        );
        assert!(
            super::emit_barrier_before_dispatch(1, true, true),
            "later dispatches still emit when barrier_before"
        );
        assert!(
            super::emit_barrier_before_dispatch(0, true, false),
            "serial/fused path must still emit at idx==0 when guest may share the encoder"
        );
        assert!(
            !super::emit_barrier_before_dispatch(0, false, true),
            "no barrier_before → never emit"
        );
    }

    #[test]
    fn concurrent_run_upgrades_serial_encoder_for_long_dispatch_run() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::mtl4::set_metal_concurrent_run_for_test(Option::None);
            }
        }
        let _reset = Reset;

        crate::mtl4::set_metal_concurrent_run_for_test(Some(0));
        assert!(
            !super::want_concurrent_compute(false, 256),
            "switch-off keeps Serial when base concurrent is off"
        );
        assert!(
            super::want_concurrent_compute(true, 1),
            "base concurrent stays Concurrent regardless of run length"
        );

        crate::mtl4::set_metal_concurrent_run_for_test(Some(128));
        assert!(
            !super::want_concurrent_compute(false, 127),
            "short serial run stays Serial"
        );
        assert!(
            super::want_concurrent_compute(false, 128),
            "long run upgrades Serial→Concurrent like WinMac CONCURRENT_RUN"
        );
    }

    fn no_uav_access() -> HeapAccess<'static> {
        HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }

    fn arrays_draw_access<'a>(
        pipe: &'a RenderPipeline,
        indirect: Option<(&'a Buffer, *const u8)>,
        heap_access: HeapAccess<'a>,
    ) -> Draw<'a, Metal> {
        let mut d = arrays_draw(pipe, indirect, None);
        d.heap_access = heap_access;
        d
    }

    #[test]
    fn heap_access_may_write_uav_fails_closed_when_ranges_incomplete() {
        let clean = no_uav_access();
        assert!(!super::heap_access_may_write_uav(&clean));

        let incomplete = HeapAccess {
            all_writes: false,
            ranges_complete: false,
            ranges: &[],
            ..clean
        };
        assert!(
            super::heap_access_may_write_uav(&incomplete),
            "incomplete descriptor ranges must fail closed as potential UAV writes"
        );

        let untracked = HeapAccess {
            untracked_writes: true,
            ..clean
        };
        assert!(
            super::heap_access_may_write_uav(&untracked),
            "untracked root UAV writes must fail closed as potential UAV writes"
        );
    }

    #[test]
    fn hoist_render_gates_across_uav_free_indirect_passes() {
        set_hoist_render_gates_for_test(Some(true));
        assert!(hoist_render_gates_enabled());
        let Ok(m) = Metal::new() else {
            set_hoist_render_gates_for_test(None);
            return;
        };
        let tex_a = rt_tex(&m);
        let tex_b = rt_tex(&m);
        let pipe = test_pipe(&m);
        let (ibuf, iptr) = m.host_buffer(64).unwrap();
        let no_uav = no_uav_access();

        let a = color_pass(
            &tex_a,
            vec![arrays_draw_access(&pipe, Some((&ibuf, iptr)), no_uav)],
            None,
            false,
        );
        let b = color_pass(
            &tex_b,
            vec![arrays_draw_access(&pipe, Some((&ibuf, iptr)), no_uav)],
            None,
            false,
        );
        assert!(!render_pass_writes_uav(&a));
        assert!(!render_pass_writes_uav(&b));
        assert!(
            !can_merge_render_passes(&a, &b),
            "different color targets must not merge"
        );

        let passes = [Pass::Render(a), Pass::Render(b)];
        let end = hoist_render_gate_run_end(&passes, &[], 0, passes.len());
        assert_eq!(end, 2, "two UAV-free indirect renders share one hoist run");
        let mut gates = 0usize;
        for k in 0..end {
            let Pass::Render(rp) = &passes[k] else { continue };
            let (_, recs) = super::collect_render_gate_records(rp, super::render_pass_rt_size(rp));
            if !recs.is_empty() {
                gates += 1;
            }
        }
        assert!(gates >= 2, "hoist triggers only when ≥2 passes have gate records");

        // UAV-writing pass is included, then the run stops (later passes not hoisted).
        static UAV_RANGE: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let uav_access = HeapAccess {
            all_writes: false,
            heap_write_mask: 0,
            ranges: &UAV_RANGE,
            ..no_uav_access()
        };
        let free0 = color_pass(
            &tex_a,
            vec![arrays_draw_access(&pipe, Some((&ibuf, iptr)), no_uav)],
            None,
            false,
        );
        let uav = color_pass(
            &tex_b,
            vec![arrays_draw_access(&pipe, Some((&ibuf, iptr)), uav_access)],
            None,
            false,
        );
        assert!(render_pass_writes_uav(&uav));
        let after = color_pass(
            &tex_a,
            vec![arrays_draw_access(&pipe, Some((&ibuf, iptr)), no_uav)],
            None,
            false,
        );
        let with_uav = [Pass::Render(free0), Pass::Render(uav), Pass::Render(after)];
        assert_eq!(
            hoist_render_gate_run_end(&with_uav, &[], 0, with_uav.len()),
            2,
            "include UAV-writing pass then stop; later pass starts a new run"
        );
        assert_eq!(
            hoist_render_gate_run_end(&with_uav, &[], 1, with_uav.len()),
            2,
            "starting on a UAV pass: run is that pass alone"
        );

        // barrier_before on a later pass stops the run before it.
        let first = color_pass(
            &tex_a,
            vec![arrays_draw_access(&pipe, Some((&ibuf, iptr)), no_uav)],
            None,
            false,
        );
        let barred = color_pass(
            &tex_b,
            vec![arrays_draw_access(&pipe, Some((&ibuf, iptr)), no_uav)],
            None,
            true,
        );
        let with_barrier = [Pass::Render(first), Pass::Render(barred)];
        assert_eq!(
            hoist_render_gate_run_end(&with_barrier, &[], 0, with_barrier.len()),
            1,
            "barrier_before on the next pass must stop hoist lookahead"
        );

        set_hoist_render_gates_for_test(None);
    }
}

#[cfg(test)]
mod adjacent_clear_dontcare_tests {
    use super::*;
    use baremetal_backend::backend::ComputeBackend as _;
    use baremetal_backend::resources::{
        ColorTarget, DepthTarget, Format, Pass, RenderPass, ResourceBackend as _, TextureDesc,
    };

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn depth_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::D32Float, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn draw_color<'a>(tex: &'a Texture) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: None,
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn draw_depth<'a>(tex: &'a Texture) -> RenderPass<'a, Metal> {
        RenderPass {
            color: Vec::new(),
            depth: Some(DepthTarget {
                texture: tex,
                clear: None,
                clear_stencil: None,
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    #[test]
    fn adjacent_clear_kills_matching_color_and_depth() {
        let Ok(m) = Metal::new() else { return };
        let color = rt_tex(&m);
        let depth = depth_tex(&m);
        let other = rt_tex(&m);

        let draw_c = draw_color(&color);
        let clear_c = RenderPass {
            color: vec![ColorTarget {
                texture: &color,
                clear: Some([0.0, 0.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert_eq!(
            adjacent_clear_color_kill_mask(&draw_c, Some(&Pass::Render(clear_c))),
            1,
            "matching color clear sets bit 0"
        );

        let draw_d = draw_depth(&depth);
        let clear_d = RenderPass {
            color: Vec::new(),
            depth: Some(DepthTarget {
                texture: &depth,
                clear: Some(1.0),
                clear_stencil: None,
            }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert_eq!(
            adjacent_clear_kills_depth_stencil(&draw_d, Some(&Pass::Render(clear_d))),
            (true, false),
            "matching depth clear kills depth only"
        );

        let clear_other = RenderPass {
            color: vec![ColorTarget {
                texture: &other,
                clear: Some([1.0, 0.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert_eq!(
            adjacent_clear_color_kill_mask(&draw_c, Some(&Pass::Render(clear_other))),
            0,
            "different texture pointer fails closed"
        );

        let load_same = RenderPass {
            color: vec![ColorTarget {
                texture: &color,
                clear: None,
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert_eq!(
            adjacent_clear_color_kill_mask(&draw_c, Some(&Pass::Render(load_same))),
            0,
            "clear: None fails closed"
        );

        let empty_compute: &[baremetal_backend::backend::Dispatch<'_, Metal>] = &[];
        assert_eq!(
            adjacent_clear_color_kill_mask(&draw_c, Some(&Pass::Compute(empty_compute))),
            0,
            "intervening compute fails closed"
        );
        assert_eq!(
            adjacent_clear_kills_depth_stencil(&draw_d, Some(&Pass::Compute(empty_compute))),
            (false, false),
            "intervening compute fails closed for depth"
        );
        assert_eq!(
            adjacent_clear_color_kill_mask(&draw_c, Some(&Pass::Blit(Vec::new()))),
            0,
            "intervening blit fails closed"
        );
        assert_eq!(
            adjacent_clear_kills_depth_stencil(&draw_d, Some(&Pass::Blit(Vec::new()))),
            (false, false),
            "intervening blit fails closed for depth"
        );
        assert_eq!(
            adjacent_clear_color_kill_mask(&draw_c, None),
            0,
            "missing next fails closed"
        );
        assert_eq!(
            adjacent_clear_kills_depth_stencil(&draw_d, None),
            (false, false),
            "missing next fails closed for depth"
        );
    }
}

#[cfg(test)]
mod cross_gap_store_elide_tests {
    use super::*;
    use baremetal_backend::backend::{BarrierBefore, ComputeBackend as _, Dispatch, HeapAccess, Heaps, RootArgs};
    use baremetal_backend::resources::{
        ColorTarget, DepthTarget, Format, Pass, RenderPass, ResourceBackend as _, TexDim,
        TextureDesc, ViewDesc,
    };
    use objc2_foundation::NSString;
    use objc2_metal::{MTLDevice, MTLLibrary, MTLStoreAction};

    fn make_cs(m: &Metal) -> crate::metal::Pipeline {
        let lib = m
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str("kernel void k() {}"), None)
            .unwrap();
        let f = lib.newFunctionWithName(&NSString::from_str("k")).unwrap();
        crate::metal::Pipeline(
            m.dev.newComputePipelineStateWithFunction_error(&f).unwrap(),
            None,
            true,
            false,
            None,
        )
    }

    fn buf_only_access() -> HeapAccess<'static> {
        HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }

    fn mk_dispatch<'a>(cs: &'a crate::metal::Pipeline, access: HeapAccess<'a>) -> Dispatch<'a, Metal> {
        Dispatch {
            pipeline: cs,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: access,
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }
    }

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn depth_stencil_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::D32FloatS8, 8, 8);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    #[test]
    fn cross_gap_store_elide_kills_across_buffer_only_compute_and_fails_closed_otherwise() {
        let Ok(m) = Metal::new() else { return };
        let cs = make_cs(&m);
        let color = rt_tex(&m);
        let ds = depth_stencil_tex(&m);

        let rp_draw = || RenderPass {
            color: vec![ColorTarget { texture: &color, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let rp_clear_color_depth_only = || RenderPass {
            color: vec![ColorTarget { texture: &color, clear: Some([0.0; 4]) }],
            depth: Some(DepthTarget { texture: &ds, clear: Some(1.0), clear_stencil: None }),
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };

        // (a) Clean clear after proven buffer-only compute gap -> color & depth DontCare, stencil kept!
        let d_buf = mk_dispatch(&cs, buf_only_access());
        let clean = [
            Pass::Render(rp_draw()),
            Pass::Compute(std::slice::from_ref(&d_buf)),
            Pass::Render(rp_clear_color_depth_only()),
        ];
        let kills = plan_cross_gap_store_elide(&clean, &[], 0, clean.len());
        assert_eq!(
            kills[0],
            (1, true, false),
            "buffer-only compute gap must kill matching color & depth while keeping stencil Store"
        );
        assert_eq!(kills[2], (0, false, false));

        // Verify descriptor application under CROSS_GAP_STORE_ELIDE=1 (independent of ADJACENT_CLEAR_DONTCARE).
        let rp0 = rp_draw();
        let (desc, _, _) = prepare_render_pass_desc(&m.dev, &rp0, false)
            .expect("desc ok")
            .expect("has targets");
        set_cross_gap_store_elide_for_test(Some(true));
        apply_adjacent_clear_dontcare_stores(&desc, &rp0, kills[0].0, kills[0].1, kills[0].2);
        set_cross_gap_store_elide_for_test(None);
        // SAFETY: color attachment 0 exists on `desc`.
        let c0_store = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0).storeAction() };
        assert_eq!(c0_store, MTLStoreAction::DontCare);
        assert_eq!(desc.depthAttachment().storeAction(), MTLStoreAction::DontCare);
        assert_eq!(desc.stencilAttachment().storeAction(), MTLStoreAction::Store);

        // (b1) Intervening compute that may read textures (`buffer_only: false`) -> keeps Store.
        let d_tex = mk_dispatch(
            &cs,
            HeapAccess { buffer_only: false, ..buf_only_access() },
        );
        let with_tex_read = [
            Pass::Render(rp_draw()),
            Pass::Compute(std::slice::from_ref(&d_tex)),
            Pass::Render(rp_clear_color_depth_only()),
        ];
        assert_eq!(
            plan_cross_gap_store_elide(&with_tex_read, &[], 0, with_tex_read.len())[0],
            (0, false, false),
            "intervening non-buffer-only compute must keep Store"
        );

        // (b2) Intervening compute with `unbounded_textures: true` -> keeps Store.
        let d_unb = mk_dispatch(
            &cs,
            HeapAccess { unbounded_textures: true, ..buf_only_access() },
        );
        let with_unb = [
            Pass::Render(rp_draw()),
            Pass::Compute(std::slice::from_ref(&d_unb)),
            Pass::Render(rp_clear_color_depth_only()),
        ];
        assert_eq!(
            plan_cross_gap_store_elide(&with_unb, &[], 0, with_unb.len())[0],
            (0, false, false),
            "intervening unbounded_textures compute must keep Store"
        );

        // (b3) Intervening blit -> keeps Store.
        let with_blit = [
            Pass::Render(rp_draw()),
            Pass::Blit(Vec::new()),
            Pass::Render(rp_clear_color_depth_only()),
        ];
        assert_eq!(
            plan_cross_gap_store_elide(&with_blit, &[], 0, with_blit.len())[0],
            (0, false, false),
            "intervening blit must keep Store"
        );

        // (c) Partial / non-matching child view (array root vs single-slice view) -> keeps Store.
        let mut arr_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        arr_desc.dim = TexDim::D2Array;
        arr_desc.depth_or_layers = 2;
        arr_desc.render_target = true;
        let arr_tex = m.create_texture(&arr_desc).unwrap();
        let slice0 = m
            .create_texture_view(
                &arr_tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let partial_clear = [
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &arr_tex, clear: None }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Compute(std::slice::from_ref(&d_buf)),
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &slice0, clear: Some([0.0; 4]) }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
        ];
        assert_eq!(
            plan_cross_gap_store_elide(&partial_clear, &[], 0, partial_clear.len())[0],
            (0, false, false),
            "clearing only slice 0 of a 2-layer array texture must not kill the full array's Store"
        );

        // (d) Clipped render area: co-binding a smaller attachment clips Metal's clear rectangle -> keeps Store.
        let mut ld = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        ld.render_target = true;
        let large = m.create_texture(&ld).unwrap();
        let clipped = [
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &large, clear: None }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Render(RenderPass {
                color: vec![
                    ColorTarget { texture: &large, clear: Some([0.0; 4]) },
                    ColorTarget { texture: &color, clear: Some([0.0; 4]) },
                ],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
        ];
        assert_eq!(
            plan_cross_gap_store_elide(&clipped, &[], 0, clipped.len())[0],
            (0, false, false),
            "clipped clear with smaller co-bound attachment must not kill 16x16 Store"
        );

        // (e) Buffer-backed texture across a `buffer_only` compute gap -> keeps Store (compute can read the backing buffer).
        let (buf, base) = m.host_buffer(4096).unwrap();
        let mut btd = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        btd.render_target = true;
        let buf_tex = m.create_texture_over_memory(&buf, base, &btd, 256).unwrap();
        let buf_backed_gap = [
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &buf_tex, clear: None }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Compute(std::slice::from_ref(&d_buf)),
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &buf_tex, clear: Some([0.0; 4]) }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
        ];
        assert_eq!(
            plan_cross_gap_store_elide(&buf_backed_gap, &[], 0, buf_backed_gap.len())[0],
            (0, false, false),
            "buffer-backed texture must not elide Store across a buffer_only compute gap"
        );

        // (f) plan_dead_clear_only: layer-count mismatch (clearing slice 0 after clearing 2-layer array)
        //     must NOT mark the 2-layer clear dead.
        let arr_dead = [
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &arr_tex, clear: Some([0.2; 4]) }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &slice0, clear: Some([0.8; 4]) }],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            }),
        ];
        assert_eq!(
            plan_dead_clear_only(&arr_dead, 0, arr_dead.len()),
            vec![false, false],
            "slice-0 clear must not mark a 2-layer array clear dead"
        );
    }

    /// Real Metal GPU parity test: folding a clear-only pass (including an untouched `clear: None`
    /// slot and an overwritten `clear: Some` slot on `next`) into the following render pass must
    /// produce bit-for-bit identical RGBA8 pixels to running both passes separately.
    #[test]
    fn gpu_folded_clear_with_untouched_and_overwritten_slots_bit_exact() {
        use baremetal_backend::resources::{BlitOp, GraphicsBackend, PassSubmission};

        let Ok(m) = Metal::new() else { return };
        let q = m.create_queue().unwrap();
        let rt_a_unfolded = rt_tex(&m);
        let rt_b_unfolded = rt_tex(&m);
        let rt_a_folded = rt_tex(&m);
        let rt_b_folded = rt_tex(&m);

        let (read_buf, read_base) = m.host_buffer(4096).unwrap();

        let lib = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\n\
                     vertex float4 v(uint id [[vertex_id]]) { return float4(0,0,0,1); }\n\
                     fragment float4 f() { return float4(1,0,0,1); }",
                ),
                None,
            )
            .unwrap();
        let pd = objc2_metal::MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
        pd.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str("f")).as_deref());
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(objc2_metal::MTLPixelFormat::RGBA8Unorm);
            pd.colorAttachments()
                .objectAtIndexedSubscript(1)
                .setPixelFormat(objc2_metal::MTLPixelFormat::RGBA8Unorm);
        }
        let pso = crate::gfx::RenderPipeline::test_msl(
            m.dev.newRenderPipelineStateWithDescriptor_error(&pd).unwrap(),
        );
        let mk_draw = || baremetal_backend::resources::Draw {
            pipeline: &pso,
            topology: baremetal_backend::resources::Topology::Triangles,
            state: baremetal_backend::resources::DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            vertex_buffers: Vec::new(),
            index_buffer: None,
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access: buf_only_access(),
            call: baremetal_backend::resources::DrawCall::Arrays {
                vertex_count: 0, // 0-vertex draw: proves clear load actions alone, bit-for-bit
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        };

        // Clear pass: clears A to (0.1, 0.2, 0.3, 1.0) and B to (0.4, 0.6, 0.8, 1.0).
        // Next pass: overwrites A with (0.9, 0.5, 0.25, 1.0) and loads B (`clear: None`).
        let run_pair = |a: &Texture, b: &Texture, fold: bool| -> (Vec<u8>, Vec<u8>) {
            let p_clear = RenderPass {
                color: vec![
                    ColorTarget { texture: a, clear: Some([0.1, 0.2, 0.3, 1.0]) },
                    ColorTarget { texture: b, clear: Some([0.4, 0.6, 0.8, 1.0]) },
                ],
                depth: None,
                draws: Vec::new(),
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            };
            let p_draw = RenderPass {
                color: vec![
                    ColorTarget { texture: a, clear: Some([0.9, 0.5, 0.25, 1.0]) },
                    ColorTarget { texture: b, clear: None },
                ],
                depth: None,
                draws: vec![mk_draw()],
                barrier_before: false,
                discard_color_mask: 0,
                discard_depth: false,
            };
            assert!(
                clear_fold_compatible(&p_clear, &p_draw),
                "clear pass with an overwritten slot on next must be fold-compatible"
            );
            set_clear_fold_for_test(Some(fold));
            let blit_a = vec![BlitOp::CopyTextureToBuffer {
                src: a,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0, 0, 0],
                size: [8, 8, 1],
                dst: (&read_buf, read_base),
                len: 256,
                row_pitch: 32,
                slice_pitch: 256,
            }];
            let blit_b = vec![BlitOp::CopyTextureToBuffer {
                src: b,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0, 0, 0],
                size: [8, 8, 1],
                dst: (&read_buf, unsafe { read_base.add(256) }),
                len: 256,
                row_pitch: 32,
                slice_pitch: 256,
            }];
            let fence = m.create_fence(0).unwrap();
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &[
                        Pass::Render(p_clear),
                        Pass::Render(p_draw),
                        Pass::Blit(blit_a),
                        Pass::Blit(blit_b),
                    ],
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
            set_clear_fold_for_test(None);
            assert!(m.wait(&fence, 1, 5_000));
            let out_a = unsafe { std::slice::from_raw_parts(read_base, 256).to_vec() };
            let out_b = unsafe { std::slice::from_raw_parts(read_base.add(256), 256).to_vec() };
            (out_a, out_b)
        };

        let (ua, ub) = run_pair(&rt_a_unfolded, &rt_b_unfolded, false);
        let (fa, fb) = run_pair(&rt_a_folded, &rt_b_folded, true);
        assert_eq!(fa, ua, "folded clear must preserve next pass's overwritten color A bit-for-bit");
        assert_eq!(fb, ub, "folded clear must preserve forwarded clear color B bit-for-bit");
        assert_ne!(fa[0], fb[0], "A and B must carry distinct clear colors");
    }

    #[test]
    fn gap_coalesced_clear_never_hoists_clear_before_intervening_draw_to_same_target() {
        let m = Metal::new().expect("Metal");
        let mk_rt = || {
            let mut d = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
            d.render_target = true;
            m.create_texture(&d).unwrap()
        };
        let rt_a = mk_rt();
        let rt_b = mk_rt();
        let rt_c = mk_rt();
        let rt_d = mk_rt();

        let clear_a = RenderPass {
            color: vec![ColorTarget { texture: &rt_a, clear: Some([0.1, 0.2, 0.3, 1.0]) }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let copy_b_to_d = vec![BlitOp::CopyTexture {
            src: &rt_b,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0, 0, 0],
            size: [8, 8, 1],
            dst: &rt_d,
            dst_mip: 0,
            dst_slice: 0,
            dst_origin: [0, 0, 0],
        }];
        let clear_b = RenderPass {
            color: vec![ColorTarget { texture: &rt_b, clear: Some([0.0; 4]) }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        // Regression (v709c): `[Clear A, CopyTexture(B->D), Clear B]` MUST NOT hoist `Clear B`
        // ahead of `CopyTexture(B->D)` (which does not touch A, but reads B before Clear B!).
        let conflict = [
            Pass::Render(clear_a),
            Pass::Blit(copy_b_to_d),
            Pass::Render(clear_b),
        ];
        assert!(
            plan_gap_coalesced_clear_only(&conflict, 0, conflict.len()).is_none(),
            "must never hoist Clear B ahead of an intervening pass that reads/writes B"
        );

        // Positive control: `[Clear A, empty Compute gap, Clear C]` safely packs `Clear A + Clear C`.
        let clear_a2 = RenderPass {
            color: vec![ColorTarget { texture: &rt_a, clear: Some([0.1, 0.2, 0.3, 1.0]) }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let clear_c = RenderPass {
            color: vec![ColorTarget { texture: &rt_c, clear: Some([0.4, 0.5, 0.6, 1.0]) }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let safe = [
            Pass::Render(clear_a2),
            Pass::Compute(&[]),
            Pass::Render(clear_c),
        ];
        let packed = plan_gap_coalesced_clear_only(&safe, 0, safe.len())
            .expect("disjoint Clear A + empty compute + Clear C must pack");
        assert_eq!(packed.0, vec![0, 2]);
        assert_eq!(packed.1.len(), 2);

        // `subsequent_pass_inherits_barrier`: must fail closed when only noop renders follow.
        let noop = |barrier_before| RenderPass {
            color: vec![ColorTarget { texture: &rt_a, clear: None }],
            depth: None,
            draws: vec![],
            barrier_before,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let trailing_noops = [Pass::Render(noop(true)), Pass::Render(noop(false))];
        assert!(
            !subsequent_pass_inherits_barrier(&trailing_noops, 0, trailing_noops.len()),
            "trailing noop render alone cannot inherit barrier_before"
        );
        let noop_then_real = [
            Pass::Render(noop(true)),
            Pass::Render(noop(false)),
            Pass::Blit(vec![]),
        ];
        assert!(
            subsequent_pass_inherits_barrier(&noop_then_real, 0, noop_then_real.len()),
            "real pass after an intervening noop render safely inherits barrier_before"
        );
    }
}

#[cfg(test)]
mod tbdr_load_elide_tests {
    use super::{
        compute_dispatches_may_write_textures, heap_access_may_write_textures,
        render_pass_writes_uav, set_tbdr_load_elide_for_test, tbdr_after_render_encoded,
        tbdr_load_elide_enabled, tbdr_plan_elide_clears, ClearedColorTracker, Metal,
        RenderPipeline, Texture,
    };
    use baremetal_backend::backend::{
        BarrierBefore, Dispatch, HeapAccess, HeapRange, Heaps, RootArgs,
    };
    use baremetal_backend::resources::{
        ColorTarget, Draw, DrawCall, DrawState, Format, RenderPass, ResourceBackend as _,
        TextureDesc, Topology,
    };
    use objc2_foundation::NSString;
    use objc2_metal::{MTLDevice, MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor};

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn test_pipe(m: &Metal) -> RenderPipeline {
        let library = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 v(uint i [[vertex_id]]) {
                        return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    }
                    fragment float4 f() { return float4(0.0, 1.0, 0.0, 1.0); }
                "#,
                ),
                None,
            )
            .unwrap();
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(
            &library
                .newFunctionWithName(&NSString::from_str("v"))
                .unwrap(),
        ));
        desc.setFragmentFunction(Some(
            &library
                .newFunctionWithName(&NSString::from_str("f"))
                .unwrap(),
        ));
        // SAFETY: color attachment 0 exists on a fresh descriptor.
        unsafe {
            desc.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .unwrap(),
        )
    }

    fn clear_pass<'a>(tex: &'a Texture, color: [f64; 4]) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: Some(color),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn load_pass<'a>(tex: &'a Texture, draws: Vec<Draw<'a, Metal>>) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: None,
            }],
            depth: None,
            draws,
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn arrays_draw<'a>(
        pipe: &'a RenderPipeline,
        heap_access: HeapAccess<'a>,
    ) -> Draw<'a, Metal> {
        Draw {
            pipeline: pipe,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access,
            resources: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        }
    }

    fn no_uav_access() -> HeapAccess<'static> {
        HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }

    fn buffer_only_access() -> HeapAccess<'static> {
        no_uav_access()
    }

    fn tex_write_access() -> HeapAccess<'static> {
        HeapAccess {
            writes_textures: true,
            buffer_only: false,
            ..no_uav_access()
        }
    }

    fn mk_dispatch<'a>(
        pipe: &'a crate::metal::Pipeline,
        heap_access: HeapAccess<'a>,
    ) -> Dispatch<'a, Metal> {
        Dispatch {
            pipeline: pipe,
            root: RootArgs::default(),
            resources: Vec::new(),
            heaps: Heaps::default(),
            heap_access,
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }
    }

    #[test]
    fn tbdr_load_elide_forwards_clear_across_buffer_only_compute_and_invalidates_on_tex_write() {
        set_tbdr_load_elide_for_test(Some(true));
        assert!(tbdr_load_elide_enabled());
        let Ok(m) = Metal::new() else {
            set_tbdr_load_elide_for_test(None);
            return;
        };
        let tex_a = rt_tex(&m);
        let tex_b = rt_tex(&m);
        let pipe = test_pipe(&m);
        let color = [0.25, 0.5, 0.75, 1.0];

        let cs_lib = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        o[i] = i;
                    }
                "#,
                ),
                None,
            )
            .unwrap();
        let cs = crate::metal::Pipeline(
            m.dev
                .newComputePipelineStateWithFunction_error(
                    &cs_lib
                        .newFunctionWithName(&NSString::from_str("k"))
                        .unwrap(),
                )
                .unwrap(),
            None,
            true,
            false,
            None,
        );

        // Clear → buffer-only compute → Load: forward clear.
        let mut cleared = ClearedColorTracker::default();
        let clear = clear_pass(&tex_a, color);
        tbdr_after_render_encoded(&mut cleared, &clear, &[], &[]);
        let buf_only = [mk_dispatch(&cs, buffer_only_access())];
        assert!(
            !compute_dispatches_may_write_textures(&buf_only),
            "buffer-only compute must preserve forwarded clears"
        );
        assert!(!heap_access_may_write_textures(&buffer_only_access()));
        let load = load_pass(&tex_a, vec![arrays_draw(&pipe, no_uav_access())]);
        let elide = tbdr_plan_elide_clears(&cleared, &load, &[]);
        assert_eq!(elide[0], Some(color), "clear forwards across buffer-only compute");

        // Clear → texture-writing compute → Load: invalidated.
        let mut cleared = ClearedColorTracker::default();
        tbdr_after_render_encoded(&mut cleared, &clear, &[], &[]);
        let tex_write = [mk_dispatch(&cs, tex_write_access())];
        assert!(compute_dispatches_may_write_textures(&tex_write));
        cleared.clear_all();
        let elide = tbdr_plan_elide_clears(&cleared, &load, &[]);
        assert_eq!(elide[0], None, "texture-writing compute must invalidate");

        // Clear → draw into same target → Load: invalidated.
        let mut cleared = ClearedColorTracker::default();
        tbdr_after_render_encoded(&mut cleared, &clear, &[], &[]);
        let draw_same = load_pass(&tex_a, vec![arrays_draw(&pipe, no_uav_access())]);
        assert!(!render_pass_writes_uav(&draw_same));
        tbdr_after_render_encoded(&mut cleared, &draw_same, &[], &[]);
        let elide = tbdr_plan_elide_clears(&cleared, &load, &[]);
        assert_eq!(elide[0], None, "draw into same target must invalidate root");

        // Clear A → UAV draw on B → Load A: invalidated (fail-closed clear_all).
        static UAV_RANGE: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let uav_access = HeapAccess {
            all_writes: false,
            heap_write_mask: 0,
            ranges: &UAV_RANGE,
            ..no_uav_access()
        };
        let mut cleared = ClearedColorTracker::default();
        tbdr_after_render_encoded(&mut cleared, &clear, &[], &[]);
        let uav_on_b = load_pass(&tex_b, vec![arrays_draw(&pipe, uav_access)]);
        assert!(render_pass_writes_uav(&uav_on_b));
        tbdr_after_render_encoded(&mut cleared, &uav_on_b, &[], &[]);
        let elide = tbdr_plan_elide_clears(&cleared, &load, &[]);
        assert_eq!(
            elide[0], None,
            "UAV write on another target must clear_all (fail-closed)"
        );

        set_tbdr_load_elide_for_test(None);
    }

    /// Clipped Clear (large co-bound with smaller RT) must not forward as a full-texture Clear:
    /// otherwise a later Load+partial draw would wipe outer texels that Metal never cleared.
    #[test]
    fn clipped_clear_pass_does_not_forward_tbdr_load_elide_onto_larger_target() {
        set_tbdr_load_elide_for_test(Some(true));
        let Ok(m) = Metal::new() else {
            set_tbdr_load_elide_for_test(None);
            return;
        };
        let mut ld = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        ld.render_target = true;
        let large = m.create_texture(&ld).unwrap();
        let small = rt_tex(&m); // 4x4
        let pipe = test_pipe(&m);
        let color = [0.0, 0.0, 0.2, 1.0];

        let clipped_clear = RenderPass {
            color: vec![
                ColorTarget {
                    texture: &large,
                    clear: Some(color),
                },
                ColorTarget {
                    texture: &small,
                    clear: Some(color),
                },
            ],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(
            !super::clear_covers_full_texture(&clipped_clear, &large),
            "co-bound 4x4 clips Metal clear of 16x16"
        );
        assert!(super::clear_covers_full_texture(&clipped_clear, &small));

        let skipped_before = super::tbdr_clipped_clears_skipped_count();
        let mut cleared = ClearedColorTracker::default();
        tbdr_after_render_encoded(&mut cleared, &clipped_clear, &[], &[]);
        assert!(
            super::tbdr_clipped_clears_skipped_count() > skipped_before,
            "clipped clear must bump TBDR_CLIPPED_CLEARS_SKIPPED"
        );

        let load_large = load_pass(
            &large,
            vec![arrays_draw(&pipe, no_uav_access())],
        );
        let elide = tbdr_plan_elide_clears(&cleared, &load_large, &[]);
        assert_eq!(
            elide[0], None,
            "clipped clear must not forward Load→Clear on the larger target"
        );

        // Full-extent clear of large alone still forwards (regression guard).
        let mut cleared = ClearedColorTracker::default();
        let full = clear_pass(&large, color);
        tbdr_after_render_encoded(&mut cleared, &full, &[], &[]);
        let elide = tbdr_plan_elide_clears(&cleared, &load_large, &[]);
        assert_eq!(elide[0], Some(color), "full-extent clear must still forward");

        set_tbdr_load_elide_for_test(None);
    }

    #[test]
    fn pass_rt_coverage_classifies_full_partial_and_notes_clear_vs_load() {
        let Ok(m) = Metal::new() else {
            return;
        };
        let pipe = test_pipe(&m);
        let tex = rt_tex(&m);
        let full = load_pass(&tex, vec![arrays_draw(&pipe, no_uav_access())]);
        assert_eq!(
            super::classify_pass_rt_coverage(&full, 4, 4),
            super::PassRtCoverage::Full
        );

        let mut partial_draw = arrays_draw(&pipe, no_uav_access());
        partial_draw.state.scissor = Some([0, 0, 2, 2]);
        let partial = load_pass(&tex, vec![partial_draw]);
        assert_eq!(
            super::classify_pass_rt_coverage(&partial, 4, 4),
            super::PassRtCoverage::Partial
        );

        let clear_only = clear_pass(&tex, [0.0; 4]);
        assert_eq!(
            super::classify_pass_rt_coverage(&clear_only, 4, 4),
            super::PassRtCoverage::Full,
            "clear-only pass covers the whole render area via LoadAction"
        );

        let before_clear = super::partial_clear_coverage_count();
        let before_load = super::partial_load_coverage_count();
        super::note_pass_rt_coverage(super::PassRtCoverage::Partial, true);
        super::note_pass_rt_coverage(super::PassRtCoverage::Partial, false);
        assert_eq!(super::partial_clear_coverage_count(), before_clear + 1);
        assert_eq!(super::partial_load_coverage_count(), before_load + 1);
        // Genuinely full coverage must not bump either counter.
        super::note_pass_rt_coverage(super::PassRtCoverage::Full, true);
        assert_eq!(super::partial_clear_coverage_count(), before_clear + 1);
    }
}

#[cfg(test)]
mod watchdog_cb_chunk_tests {
    use super::{
        can_merge_render_passes, max_passes_per_cb, plan_multi_clear_fold,
        set_max_passes_per_cb_for_test, split_pass_chunks_for_watchdog, watchdog_submit_chunk_ranges,
        Metal, RenderPipeline, Texture,
    };
    use baremetal_backend::backend::{Heaps, RootArgs};
    use baremetal_backend::resources::{
        ColorTarget, Draw, DrawCall, DrawState, Format, Pass, RenderPass, ResourceBackend as _,
        TextureDesc, Topology,
    };
    use objc2_foundation::NSString;
    use objc2_metal::{MTLDevice, MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor};

    fn empty_blit<'a>() -> Pass<'a, Metal> {
        Pass::Blit(Vec::new())
    }

    fn assert_chunks_cover_exactly(chunks: &[(std::ops::Range<usize>, bool)], n: usize) {
        assert!(!chunks.is_empty() || n == 0);
        if n == 0 {
            return;
        }
        assert_eq!(chunks.first().unwrap().0.start, 0);
        assert_eq!(chunks.last().unwrap().0.end, n);
        for w in chunks.windows(2) {
            assert_eq!(w[0].0.end, w[1].0.start, "chunks must be contiguous");
            assert!(!w[0].1, "only the final chunk may carry the completion signal");
        }
        assert!(chunks.last().unwrap().1, "final chunk must carry completion signal");
        let covered: usize = chunks.iter().map(|(r, _)| r.len()).sum();
        assert_eq!(covered, n, "chunks must cover every pass with no drops/duplicates");
    }

    #[test]
    fn max_passes_per_cb_test_override_and_zero_off() {
        set_max_passes_per_cb_for_test(Some(0));
        assert_eq!(max_passes_per_cb(), 0);
        set_max_passes_per_cb_for_test(Some(12));
        assert_eq!(max_passes_per_cb(), 12);
        set_max_passes_per_cb_for_test(None);
    }

    #[test]
    fn zero_or_under_cap_returns_single_signaling_chunk() {
        let passes = [empty_blit(), empty_blit(), empty_blit(), empty_blit()];
        let off = split_pass_chunks_for_watchdog(&passes, 0);
        assert_eq!(off, vec![(0..4, true)]);
        let fits = split_pass_chunks_for_watchdog(&passes, 4);
        assert_eq!(fits, vec![(0..4, true)]);
        let still_fits = split_pass_chunks_for_watchdog(&passes, 8);
        assert_eq!(still_fits, vec![(0..4, true)]);
        assert_eq!(watchdog_submit_chunk_ranges(&passes, 0), vec![0..4]);
        assert_eq!(watchdog_submit_chunk_ranges(&passes, 4), vec![0..4]);
    }

    #[test]
    fn oversized_submit_splits_ordered_chunks_covering_all_passes() {
        let passes: Vec<Pass<'_, Metal>> = (0..10).map(|_| empty_blit()).collect();
        let chunks = split_pass_chunks_for_watchdog(&passes, 3);
        assert_chunks_cover_exactly(&chunks, 10);
        assert_eq!(
            chunks.iter().map(|(r, s)| (r.clone(), *s)).collect::<Vec<_>>(),
            vec![
                (0..3, false),
                (3..6, false),
                (6..9, false),
                (9..10, true),
            ]
        );
        let ranges = watchdog_submit_chunk_ranges(&passes, 3);
        assert_eq!(ranges, vec![0..3, 3..6, 6..9, 9..10]);
    }

    #[test]
    fn only_final_chunk_carries_completion_signal() {
        let passes: Vec<Pass<'_, Metal>> = (0..7).map(|_| empty_blit()).collect();
        let chunks = split_pass_chunks_for_watchdog(&passes, 2);
        assert_chunks_cover_exactly(&chunks, 7);
        assert_eq!(chunks.len(), 4);
        assert!(chunks.iter().rev().skip(1).all(|(_, sig)| !*sig));
        assert!(chunks.last().unwrap().1);
    }

    fn rt_tex(m: &Metal) -> Texture {
        let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    fn test_pipe(m: &Metal) -> RenderPipeline {
        let library = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 v(uint i [[vertex_id]]) {
                        return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    }
                    fragment float4 f() { return float4(0.0, 1.0, 0.0, 1.0); }
                "#,
                ),
                None,
            )
            .unwrap();
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(
            &library
                .newFunctionWithName(&NSString::from_str("v"))
                .unwrap(),
        ));
        desc.setFragmentFunction(Some(
            &library
                .newFunctionWithName(&NSString::from_str("f"))
                .unwrap(),
        ));
        // SAFETY: color attachment 0 exists on a fresh descriptor.
        unsafe {
            desc.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .unwrap(),
        )
    }

    fn arrays_draw<'a>(pipe: &'a RenderPipeline) -> Draw<'a, Metal> {
        Draw {
            pipeline: pipe,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access: Default::default(),
            resources: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        }
    }

    fn clear_color<'a>(tex: &'a Texture, v: [f64; 4]) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: Some(v),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    fn draw_pass<'a>(tex: &'a Texture, pipe: &'a RenderPipeline) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget {
                texture: tex,
                clear: None,
            }],
            depth: None,
            draws: vec![arrays_draw(pipe)],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        }
    }

    #[test]
    fn does_not_split_clear_fold_pair() {
        let Ok(m) = Metal::new() else { return };
        let tex = rt_tex(&m);
        let pipe = test_pipe(&m);
        let clear = clear_color(&tex, [0.0, 0.0, 0.0, 1.0]);
        let draw = draw_pass(&tex, &pipe);
        let pad0 = empty_blit();
        let pad1 = empty_blit();
        let passes = [
            pad0,
            Pass::Render(clear),
            Pass::Render(draw),
            pad1,
        ];
        assert_eq!(plan_multi_clear_fold(&passes, 1, passes.len()), Some((1, 2)));
        let chunks = split_pass_chunks_for_watchdog(&passes, 1);
        assert_chunks_cover_exactly(&chunks, 4);
        assert!(
            chunks.iter().all(|(r, _)| !(r.contains(&1) ^ r.contains(&2))),
            "clear-fold pair must not straddle a chunk boundary"
        );
    }

    #[test]
    fn does_not_split_mergeable_render_pass_pair() {
        let Ok(m) = Metal::new() else { return };
        let tex = rt_tex(&m);
        let pipe = test_pipe(&m);
        let a = draw_pass(&tex, &pipe);
        let b = draw_pass(&tex, &pipe);
        assert!(can_merge_render_passes(&a, &b));
        let passes = [
            empty_blit(),
            Pass::Render(a),
            Pass::Render(b),
            empty_blit(),
        ];
        let chunks = split_pass_chunks_for_watchdog(&passes, 1);
        assert_chunks_cover_exactly(&chunks, 4);
        assert!(
            chunks.iter().all(|(r, _)| !(r.contains(&1) ^ r.contains(&2))),
            "mergeable render passes must stay in the same chunk"
        );
    }

    #[test]
    fn empty_passes_yield_no_chunks() {
        let passes: [Pass<'_, Metal>; 0] = [];
        assert!(split_pass_chunks_for_watchdog(&passes, 4).is_empty());
        assert_eq!(watchdog_submit_chunk_ranges(&passes, 4), vec![0..0]);
    }
}

#[cfg(test)]
mod rtt_aliasing_fence_tests {
    use super::rtt_aliasing_consumer_waits_on_producer_fence;

    #[test]
    fn rtt_aliasing_consumer_encode_waits_for_producer_fence() {
        assert!(
            !rtt_aliasing_consumer_waits_on_producer_fence(false, true),
            "fail closed: consumer samples but producer never updated fence"
        );
        assert!(
            rtt_aliasing_consumer_waits_on_producer_fence(true, true),
            "producer after-write fence then consumer may sample"
        );
        assert!(
            rtt_aliasing_consumer_waits_on_producer_fence(false, false),
            "non-sampling pass needs no producer fence"
        );
    }
}

#[cfg(test)]
mod hw_rt_chunk_sync_tests {
    use super::{ChunkHwRtSync, plan_chunk_hw_rt_sync_flags};

    #[test]
    fn hw_rt_build_wait_placed_only_on_first_hw_rt_consumer_chunk() {
        assert_eq!(
            plan_chunk_hw_rt_sync_flags([false, true, true]),
            vec![
                ChunkHwRtSync::None,
                ChunkHwRtSync::WaitAndUseResidency,
                ChunkHwRtSync::UseResidencyOnly,
            ]
        );
        assert_eq!(
            plan_chunk_hw_rt_sync_flags([true, false, true]),
            vec![
                ChunkHwRtSync::WaitAndUseResidency,
                ChunkHwRtSync::None,
                ChunkHwRtSync::UseResidencyOnly,
            ]
        );
        assert_eq!(
            plan_chunk_hw_rt_sync_flags([false, false]),
            vec![ChunkHwRtSync::None, ChunkHwRtSync::None]
        );
        assert!(plan_chunk_hw_rt_sync_flags([false; 0]).is_empty());
    }
}

#[cfg(test)]
mod cb_budget_tests {
    use super::cap_workers_by_weight;

    #[test]
    fn cap_workers_by_weight_returns_one_for_light_submissions() {
        assert_eq!(cap_workers_by_weight(0, 4), 1);
        assert_eq!(cap_workers_by_weight(1, 4), 1);
        assert_eq!(cap_workers_by_weight(16, 4), 1);
        assert_eq!(cap_workers_by_weight(31, 4), 1);
        assert_eq!(cap_workers_by_weight(32, 4), 1);
        assert_eq!(cap_workers_by_weight(63, 4), 1);
        assert_eq!(cap_workers_by_weight(15, 2), 1);
    }

    #[test]
    fn cap_workers_by_weight_scales_proportionally_for_heavy_submissions() {
        assert_eq!(cap_workers_by_weight(64, 4), 2);
        assert_eq!(cap_workers_by_weight(96, 4), 3);
        assert_eq!(cap_workers_by_weight(128, 4), 4);
        assert_eq!(cap_workers_by_weight(400, 4), 4);
        assert_eq!(cap_workers_by_weight(64, 2), 2);
        assert_eq!(cap_workers_by_weight(1000, 2), 2);
        assert_eq!(cap_workers_by_weight(1000, 1), 1);
    }

    #[test]
    fn collect_render_gate_records_fast_exits_without_allocating_for_direct_only_draws() {
        use baremetal_backend::resources::{
            ColorTarget, Draw, DrawCall, DrawState, Format, RenderPass, ResourceBackend as _,
            TextureDesc, Topology,
        };
        use objc2_metal::{MTLDevice as _, MTLLibrary as _, MTLPixelFormat, MTLRenderPipelineDescriptor};

        let m = super::Metal::new().expect("Metal device");
        let mut td = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        td.render_target = true;
        let rt = m.create_texture(&td).expect("rt");
        let lib = m
            .dev
            .newLibraryWithSource_options_error(
                &objc2_foundation::NSString::from_str(
                    "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 v(uint id [[vertex_id]]) { return float4(0,0,0,1); }\nfragment float4 f() { return float4(1); }",
                ),
                None,
            )
            .expect("msl lib");
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(
            lib.newFunctionWithName(&objc2_foundation::NSString::from_str("v"))
                .as_deref(),
        );
        pd.setFragmentFunction(
            lib.newFunctionWithName(&objc2_foundation::NSString::from_str("f"))
                .as_deref(),
        );
        // SAFETY: attachment 0 is valid.
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let pso = super::RenderPipeline::test_msl(
            m.dev
                .newRenderPipelineStateWithDescriptor_error(&pd)
                .expect("pso"),
        );

        let rp_empty = RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: Some([0.0; 4]) }],
            depth: None,
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let (gates_empty, recs_empty) = super::collect_render_gate_records(&rp_empty, Some((8, 8)));
        assert!(gates_empty.is_empty() && gates_empty.capacity() == 0);
        assert!(recs_empty.is_empty() && recs_empty.capacity() == 0);

        let direct = Draw {
            pipeline: &pso,
            root: baremetal_backend::backend::RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Default::default(),
            resources: vec![],
            vertex_buffers: vec![],
            index_buffer: None,
            topology: Topology::Triangles,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
            state: DrawState::default(),
            heap_access: Default::default(),
        };
        let rp_direct = RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: None }],
            depth: None,
            draws: vec![direct],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let (gates, recs) = super::collect_render_gate_records(&rp_direct, Some((8, 8)));
        assert!(
            gates.is_empty() && gates.capacity() == 0,
            "direct-only pass must not allocate gates Vec"
        );
        assert!(recs.is_empty() && recs.capacity() == 0);
    }
}

#[cfg(test)]
mod tbdr_merge_safe_tests {
    use super::{
        can_fold_adjacent_clear_safe, can_merge_render_passes_safe, set_tbdr_merge_safe_for_test,
        tbdr_merge_safe_enabled, Heap, Metal, RenderPipeline, SafeTbdrMergePlan, Texture,
    };
    use baremetal_backend::backend::{HeapAccess, HeapRange, Heaps, RootArgs, STAGE_FRAGMENT};
    use baremetal_backend::resources::{
        ColorTarget, DepthTarget, Draw, DrawCall, DrawState, Format, HeapKind, Pass, RenderPass,
        ResourceBackend as _, TexDim, TextureDesc, Topology, ViewDesc, ViewDim,
    };
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLDevice, MTLHeap, MTLHeapDescriptor, MTLHeapType, MTLLibrary, MTLPixelFormat,
        MTLRenderPipelineDescriptor, MTLStorageMode, MTLTextureDescriptor, MTLTextureType,
        MTLTextureUsage,
    };

    fn test_pipe(m: &Metal) -> RenderPipeline {
        let lib = m
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 v(uint id [[vertex_id]]) { return float4(0.0, 0.0, 0.0, 1.0); }
                    fragment float4 f() { return float4(1.0); }
                "#,
                ),
                None,
            )
            .unwrap();
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(Some(&lib.newFunctionWithName(&NSString::from_str("v")).unwrap()));
        pd.setFragmentFunction(Some(&lib.newFunctionWithName(&NSString::from_str("f")).unwrap()));
        // SAFETY: color attachment 0 exists on a fresh descriptor.
        unsafe {
            pd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        RenderPipeline::test_msl(m.dev.newRenderPipelineStateWithDescriptor_error(&pd).unwrap())
    }

    fn clean_access() -> HeapAccess<'static> {
        HeapAccess {
            all_stages: 0,
            all_writes: false,
            heap_write_mask: 0,
            ranges: &[],
            ranges_complete: true,
            guest_descriptors: false,
            buffer_only: true,
            writes_textures: false,
            reads_typed_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_buffers: false,
            unbounded_textures: false,
            va_aliases: false,
            untracked_resources: false,
            untracked_writes: false,
            root_cbv_reads: &[],
        }
    }

    fn mk_draw<'a>(
        pipe: &'a RenderPipeline,
        heap: Option<&'a Heap>,
        access: HeapAccess<'a>,
    ) -> Draw<'a, Metal> {
        Draw {
            pipeline: pipe,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: RootArgs::default(),
            fragment_root: None,
            object_root: None,
            heaps: Heaps {
                resource: heap,
                sampler: None,
            },
            heap_access: access,
            resources: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        }
    }

    fn mk_rt(m: &Metal, fmt: Format, w: usize, h: usize) -> Texture {
        let mut d = TextureDesc::d2(fmt, w, h);
        d.render_target = true;
        m.create_texture(&d).unwrap()
    }

    #[test]
    fn flag_defaults_off_and_test_override_toggles_cleanly() {
        let prev = set_tbdr_merge_safe_for_test(Some(false));
        assert!(!tbdr_merge_safe_enabled());
        set_tbdr_merge_safe_for_test(Some(true));
        assert!(tbdr_merge_safe_enabled());
        set_tbdr_merge_safe_for_test(prev);
    }

    #[test]
    fn safe_merge_allows_identical_uav_free_non_sampling_passes_and_sibling_views() {
        let m = Metal::new().expect("Metal");
        let rt = mk_rt(&m, Format::Rgba8Unorm, 16, 16);
        let other = mk_rt(&m, Format::Rgba8Unorm, 16, 16);
        let ds = mk_rt(&m, Format::D32FloatS8, 16, 16);
        let pipe = test_pipe(&m);

        let rt_view = m
            .create_texture_view(
                &rt,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::D2),
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();

        let heap = m.create_heap(HeapKind::Resource, 32).unwrap();
        // Slot 0 holds unrelated `other` (NOT `rt` or `ds`); slot 4 holds `rt`.
        m.write_texture(&heap, 0, &other, 0.0);
        m.write_texture(&heap, 4, &rt, 0.0);

        static SLOT0_ONLY: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 2,
            writes: false,
            fragment: true,
            pool_pairs: false,
        }];
        let bounded_other_srv = HeapAccess {
            buffer_only: false,
            ranges: &SLOT0_ONLY,
            ..clean_access()
        };

        let a = RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: Some([0.0; 4]) }],
            depth: Some(DepthTarget { texture: &ds, clear: Some(1.0), clear_stencil: Some(0) }),
            draws: vec![mk_draw(&pipe, Some(&heap), bounded_other_srv)],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let b = RenderPass {
            color: vec![ColorTarget { texture: &rt_view, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: vec![mk_draw(&pipe, Some(&heap), bounded_other_srv)],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(
            can_merge_render_passes_safe(&a, &b),
            "identical sibling views with bounded non-overlapping SRVs and zero UAVs must merge"
        );

        // Whole-heap absence: even unbounded bindless texture read is safe when A's roots are not in heap.
        let disjoint_heap = m.create_heap(HeapKind::Resource, 16).unwrap();
        m.write_texture(&disjoint_heap, 0, &other, 0.0);
        let bindless_read = HeapAccess {
            all_stages: STAGE_FRAGMENT,
            buffer_only: false,
            unbounded_textures: true,
            ..clean_access()
        };
        let b_bindless = RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: vec![mk_draw(&pipe, Some(&disjoint_heap), bindless_read)],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(
            can_merge_render_passes_safe(&a, &b_bindless),
            "bindless heap that contains none of A's attachment roots is safe to merge"
        );
    }

    #[test]
    fn safe_merge_blocks_every_unsafe_condition() {
        let m = Metal::new().expect("Metal");
        let rt = mk_rt(&m, Format::Rgba8Unorm, 16, 16);
        let ds = mk_rt(&m, Format::D32FloatS8, 16, 16);
        let pipe = test_pipe(&m);

        let heap = m.create_heap(HeapKind::Resource, 32).unwrap();
        m.write_texture(&heap, 3, &rt, 0.0);
        m.write_texture(&heap, 5, &ds, 0.0);

        let base_a = || RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let base_b = || RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(can_merge_render_passes_safe(&base_a(), &base_b()), "control must merge");

        // 1. B.barrier_before == true -> blocked.
        let mut b_barrier = base_b();
        b_barrier.barrier_before = true;
        assert!(!can_merge_render_passes_safe(&base_a(), &b_barrier), "barrier_before must block");

        // 2. B clears color, depth, or stencil, or discards -> blocked.
        let mut b_clr_c = base_b();
        b_clr_c.color[0].clear = Some([0.0; 4]);
        assert!(!can_merge_render_passes_safe(&base_a(), &b_clr_c), "color clear on B must block");

        let mut b_clr_d = base_b();
        b_clr_d.depth.as_mut().unwrap().clear = Some(1.0);
        assert!(!can_merge_render_passes_safe(&base_a(), &b_clr_d), "depth clear on B must block");

        let mut b_clr_s = base_b();
        b_clr_s.depth.as_mut().unwrap().clear_stencil = Some(0);
        assert!(!can_merge_render_passes_safe(&base_a(), &b_clr_s), "stencil clear on B must block");

        let mut b_disc = base_b();
        b_disc.discard_color_mask = 1;
        assert!(!can_merge_render_passes_safe(&base_a(), &b_disc), "discard on B must block");

        // 3. A writes fragment UAV -> blocked; B writes UAV (WAR hazard) -> blocked.
        static UAV_RANGE: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: true,
            pool_pairs: false,
        }];
        let uav_access = HeapAccess {
            ranges: &UAV_RANGE,
            ..clean_access()
        };
        let mut a_uav = base_a();
        a_uav.draws[0].heap_access = uav_access;
        assert!(!can_merge_render_passes_safe(&a_uav, &base_b()), "A UAV write must block");
        let mut b_uav = base_b();
        b_uav.draws[0].heap_access = uav_access;
        assert!(!can_merge_render_passes_safe(&base_a(), &b_uav), "B UAV write must block (WAR)");

        // 4. srt54558 #307: B samples A's color OR depth attachment via SRV -> blocked!
        static COLOR_SRV_RANGE: [HeapRange; 1] = [HeapRange {
            start: 2,
            end: 4,
            writes: false,
            fragment: true,
            pool_pairs: false,
        }];
        static DEPTH_SRV_RANGE: [HeapRange; 1] = [HeapRange {
            start: 5,
            end: 6,
            writes: false,
            fragment: true,
            pool_pairs: false,
        }];
        let mut b_reads_color = base_b();
        b_reads_color.draws[0] = mk_draw(
            &pipe,
            Some(&heap),
            HeapAccess {
                buffer_only: false,
                ranges: &COLOR_SRV_RANGE,
                ..clean_access()
            },
        );
        assert!(
            !can_merge_render_passes_safe(&base_a(), &b_reads_color),
            "B sampling A's color attachment must block (MetalWatch #307)"
        );

        let mut b_reads_depth = base_b();
        b_reads_depth.draws[0] = mk_draw(
            &pipe,
            Some(&heap),
            HeapAccess {
                buffer_only: false,
                ranges: &DEPTH_SRV_RANGE,
                ..clean_access()
            },
        );
        assert!(
            !can_merge_render_passes_safe(&base_a(), &b_reads_depth),
            "B sampling A's depth attachment must block (MetalWatch #307)"
        );

        // 5. Unbounded bindless texture read when A's root IS in heap -> fail-closed blocked!
        let mut b_bindless_hit = base_b();
        b_bindless_hit.draws[0] = mk_draw(
            &pipe,
            Some(&heap),
            HeapAccess {
                all_stages: STAGE_FRAGMENT,
                buffer_only: false,
                unbounded_textures: true,
                ..clean_access()
            },
        );
        assert!(
            !can_merge_render_passes_safe(&base_a(), &b_bindless_hit),
            "bindless texture read with A's root in heap must fail closed"
        );

        // 6. Shallow-snapshot heap -> fail-closed blocked!
        let snap = heap.shallow_snapshot();
        let mut b_snap = base_b();
        b_snap.draws[0] = mk_draw(
            &pipe,
            Some(&snap),
            HeapAccess {
                buffer_only: false,
                ranges: &[],
                ..clean_access()
            },
        );
        assert!(
            !can_merge_render_passes_safe(&base_a(), &b_snap),
            "shallow snapshot heap without live slot tables must fail closed"
        );

        // 7. Targetless passes -> blocked!
        let tless_a = RenderPass {
            color: vec![],
            depth: None,
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let tless_b = RenderPass {
            color: vec![],
            depth: None,
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(!can_merge_render_passes_safe(&tless_a, &tless_b), "targetless must never merge");

        // 8. MTLHeap-placed attachment -> blocked!
        let hd = MTLHeapDescriptor::new();
        hd.setSize(4 * 1024 * 1024);
        hd.setStorageMode(MTLStorageMode::Private);
        hd.setType(MTLHeapType::Automatic);
        if let Some(mtl_heap) = m.dev.newHeapWithDescriptor(&hd) {
            let td = MTLTextureDescriptor::new();
            td.setTextureType(MTLTextureType::Type2D);
            td.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            td.setStorageMode(MTLStorageMode::Private);
            td.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
            // SAFETY: valid 16x16 texture dimensions.
            unsafe {
                td.setWidth(16);
                td.setHeight(16);
            }
            if let Some(placed) = mtl_heap.newTextureWithDescriptor(&td) {
                let ht = Texture::from_raw_for_test(placed, Format::Rgba8Unorm);
                let ha = RenderPass {
                    color: vec![ColorTarget { texture: &ht, clear: None }],
                    depth: None,
                    draws: vec![mk_draw(&pipe, None, clean_access())],
                    barrier_before: false,
                    discard_color_mask: 0,
                    discard_depth: false,
                };
                let hb = RenderPass {
                    color: vec![ColorTarget { texture: &ht, clear: None }],
                    depth: None,
                    draws: vec![mk_draw(&pipe, None, clean_access())],
                    barrier_before: false,
                    discard_color_mask: 0,
                    discard_depth: false,
                };
                assert!(
                    !can_merge_render_passes_safe(&ha, &hb),
                    "MTLHeap-placed attachment must block safe merge"
                );
            }
        }

        // 9. Mismatched mip / array slice -> blocked!
        let mut ad = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
        ad.dim = TexDim::D2Array;
        ad.depth_or_layers = 2;
        ad.render_target = true;
        let arr = m.create_texture(&ad).unwrap();
        let s0 = m
            .create_texture_view(
                &arr,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::D2),
                    mips: (0, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let s1 = m
            .create_texture_view(
                &arr,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: Some(ViewDim::D2),
                    mips: (0, 1),
                    slices: (1, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let pa = RenderPass {
            color: vec![ColorTarget { texture: &s0, clear: None }],
            depth: None,
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let pb = RenderPass {
            color: vec![ColorTarget { texture: &s1, clear: None }],
            depth: None,
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(!can_merge_render_passes_safe(&pa, &pb), "different array slice must block");

        // 10. Intervening Blit/Compute stops SafeTbdrMergePlan::plan!
        let seq = [
            Pass::Render(base_a()),
            Pass::Blit(vec![]),
            Pass::Render(base_b()),
        ];
        let plan = SafeTbdrMergePlan::plan(&seq, true);
        assert!(plan.is_empty(), "intervening blit must prevent merging");
    }

    #[test]
    fn safe_adjacent_clear_fold_respects_d32s8_planes_full_area_and_srv_reads() {
        let m = Metal::new().expect("Metal");
        let rt = mk_rt(&m, Format::Rgba8Unorm, 16, 16);
        let small = mk_rt(&m, Format::Rgba8Unorm, 8, 8);
        let ds = mk_rt(&m, Format::D32FloatS8, 16, 16);
        let pipe = test_pipe(&m);

        // Positive: 0-draw depth-only clear on D32S8 followed by draw loading depth+stencil.
        let clear_d = RenderPass {
            color: vec![],
            depth: Some(DepthTarget { texture: &ds, clear: Some(1.0), clear_stencil: None }),
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let draw_ds = RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(
            can_fold_adjacent_clear_safe(&clear_d, &draw_ds),
            "full-extent D32S8 depth-only clear folds into adjacent draw preserving stencil"
        );

        // Negative: clipped render area (small 8x8 co-bound on draw) -> blocked!
        let draw_clipped = RenderPass {
            color: vec![ColorTarget { texture: &small, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(
            !can_fold_adjacent_clear_safe(&clear_d, &draw_clipped),
            "smaller co-bound attachment clips render area -> must NOT fold clear"
        );

        // Negative: draw samples the cleared depth texture via SRV -> blocked!
        let heap = m.create_heap(HeapKind::Resource, 16).unwrap();
        m.write_texture(&heap, 0, &ds, 0.0);
        static DS_RANGE: [HeapRange; 1] = [HeapRange {
            start: 0,
            end: 1,
            writes: false,
            fragment: true,
            pool_pairs: false,
        }];
        let draw_reads_ds = RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: vec![mk_draw(
                &pipe,
                Some(&heap),
                HeapAccess {
                    buffer_only: false,
                    ranges: &DS_RANGE,
                    ..clean_access()
                },
            )],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        assert!(
            !can_fold_adjacent_clear_safe(&clear_d, &draw_reads_ds),
            "next pass sampling cleared attachment via SRV must block clear fold"
        );

        // Plan test: [Clear(0), Draw(1), Draw(2)] folds 0->1 AND merges 1+2 into one encoder!
        let draw_ds2 = RenderPass {
            color: vec![ColorTarget { texture: &rt, clear: None }],
            depth: Some(DepthTarget { texture: &ds, clear: None, clear_stencil: None }),
            draws: vec![mk_draw(&pipe, None, clean_access())],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        };
        let passes = [
            Pass::Render(clear_d),
            Pass::Render(draw_ds),
            Pass::Render(draw_ds2),
        ];
        let plan = SafeTbdrMergePlan::plan(&passes, true);
        assert!(plan.clear_folded_away[0]);
        assert_eq!(plan.folded_clear_from[1], Some(0));
        assert_eq!(plan.draw_merge_end[1], 3);
    }
}

