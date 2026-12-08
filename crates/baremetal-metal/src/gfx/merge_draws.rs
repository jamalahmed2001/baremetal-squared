//! `BAREMETAL_MERGE_DRAWS`: merge runs of indirect mesh draws into one draw of a merged pipeline.
//!
//! Table layout (dwords): 0 = draw count; 1–2 mesh user-data stride and first row; 3–4 pixel
//! stride and first row; from 8 each draw's first group in the merged grid, then the grid end.
//! A compute pass (`merge_runs`) fills the group starts and writes `{total, 1, 1}` for the
//! indirect mesh draw. Off by default: one `OnceLock` check, no other work.

use super::*;
use baremetal_backend::backend::MergedDrawLayout;
use objc2_foundation::NSString;
use std::sync::OnceLock;

/// Most draws in one merged run (seven-step binary search in the merged mesh program).
pub const MERGE_MAX_RUN: usize = 128;

/// MSL for the per-run prefix sum over indirect mesh group counts.
pub const MERGE_RUNS_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct MergeJob { uint table_off, addrs_off, args_off, n; };
kernel void merge_runs(device const MergeJob *jobs [[buffer(0)]], device uchar *base [[buffer(1)]],
                       uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint sums[128];
    MergeJob j = jobs[tg];
    device uint *table = (device uint *)(base + j.table_off);
    device const ulong *addrs = (device const ulong *)(base + j.addrs_off);
    uint groups = 0;
    if (lane < j.n) {
        device const uint *a = (device const uint *)addrs[lane];
        groups = min(a[0], 65535u) * min(a[1], 1u) * min(a[2], 1u);
    }
    sums[lane] = groups;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1; step < 128; step <<= 1) {
        uint add = lane >= step ? sums[lane - step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[lane] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < j.n) table[8 + lane] = sums[lane] - groups;
    if (lane == 0) {
        uint end = sums[j.n - 1];
        table[8 + j.n] = end;
        uint total = min(end, 65535u);
        device uint *g = (device uint *)(base + j.args_off);
        g[0] = total; g[1] = total ? 1u : 0u; g[2] = total ? 1u : 0u;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MergeJob {
    pub table_off: u32,
    pub addrs_off: u32,
    pub args_off: u32,
    pub n: u32,
}

/// Whether `BAREMETAL_MERGE_DRAWS=1` (zero-overhead when off).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::switches::MERGE_DRAWS.on();
        if on {
            tracing::info!(
                "BAREMETAL_MERGE_DRAWS=1: runs of indirect mesh draws run as one draw of a merged pipeline"
            );
        }
        on
    })
}

/// Role of one draw in a pass after [`plan_runs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeRole {
    /// Drawn normally.
    Alone,
    /// Head of merged run `run` (0-based into the planned runs).
    Head(usize),
    /// Covered by an earlier head.
    Member,
}

/// One planned merged run: draw indices into the pass (at least two).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeRun {
    pub draws: Vec<usize>,
}

/// Candidate facts for one draw when planning runs (CPU-side; no Metal types).
#[derive(Clone, Copy, Debug)]
pub struct DrawMergeKey<'a> {
    /// Identity of the merged pipeline variant; `None` = cannot merge.
    pub merged: Option<usize>,
    pub counted: bool,
    pub indirect_mesh: bool,
    pub state: DrawState,
    pub heaps: [usize; 2],
    /// Mesh root args of the title (non-merged) pipeline.
    pub mesh_root: &'a [u8],
    pub fragment_root: Option<&'a [u8]>,
    pub layout: MergedDrawLayout,
}

/// Whether two draws' root args agree everywhere but in user data and the draw-table address.
pub fn roots_alike(a: &[u8], b: &[u8], user_at: u32, user_dwords: u32, table_at: u32) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let u0 = user_at as usize;
    let u1 = u0 + 4 * user_dwords as usize;
    let t0 = if table_at == u32::MAX {
        usize::MAX
    } else {
        table_at as usize
    };
    let t1 = if t0 == usize::MAX { t0 } else { t0 + 8 };
    let mut at = 0usize;
    while at < a.len() {
        if at >= u0 && at < u1 {
            at = u1;
            continue;
        }
        if t0 != usize::MAX && at >= t0 && at < t1 {
            at = t1;
            continue;
        }
        let mut end = a.len();
        if u0 > at && u0 < end {
            end = u0;
        }
        if t0 != usize::MAX && t0 > at && t0 < end {
            end = t0;
        }
        if a[at..end] != b[at..end] {
            return false;
        }
        at = end;
    }
    true
}

fn keys_alike(a: &DrawMergeKey<'_>, b: &DrawMergeKey<'_>) -> bool {
    if a.merged != b.merged || a.merged.is_none() || a.state != b.state || a.heaps != b.heaps {
        return false;
    }
    let l = a.layout;
    if !roots_alike(a.mesh_root, b.mesh_root, l.mesh_user_at, l.mesh_user_dwords, l.mesh_table_at) {
        return false;
    }
    match (a.fragment_root, b.fragment_root) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            roots_alike(x, y, l.fragment_user_at, l.fragment_user_dwords, l.fragment_table_at)
        }
        _ => false,
    }
}

/// Split a pass's draws into merge roles and runs of two or more.
///
/// A run breaks on: no merged variant, counted draw, non-indirect mesh, pipeline change,
/// non-user-data root mismatch, or [`MERGE_MAX_RUN`].
pub fn plan_runs(keys: &[DrawMergeKey<'_>]) -> (Vec<MergeRole>, Vec<MergeRun>) {
    let mut roles = vec![MergeRole::Alone; keys.len()];
    let mut runs = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let close = |cur: &mut Vec<usize>, roles: &mut [MergeRole], runs: &mut Vec<MergeRun>| {
        if cur.len() >= 2 {
            let run_i = runs.len();
            roles[cur[0]] = MergeRole::Head(run_i);
            for &d in &cur[1..] {
                roles[d] = MergeRole::Member;
            }
            runs.push(MergeRun {
                draws: std::mem::take(cur),
            });
        } else {
            cur.clear();
        }
    };
    for (i, k) in keys.iter().enumerate() {
        let can = k.merged.is_some() && k.indirect_mesh && !k.counted;
        if !can {
            close(&mut cur, &mut roles, &mut runs);
            continue;
        }
        let joins = cur
            .first()
            .map(|&h| keys_alike(&keys[h], k) && cur.len() < MERGE_MAX_RUN)
            .unwrap_or(false);
        if !joins {
            close(&mut cur, &mut roles, &mut runs);
        }
        cur.push(i);
    }
    close(&mut cur, &mut roles, &mut runs);
    (roles, runs)
}

/// Insert the draw-table GPU address into non-merged root args at the merged layout's slot.
pub fn with_draw_table(args: &[u8], table_at: u32, table_gpu: u64) -> Vec<u8> {
    if table_at == u32::MAX {
        return args.to_vec();
    }
    let at = table_at as usize;
    let mut out = Vec::with_capacity(args.len() + 8);
    let head = at.min(args.len());
    out.extend_from_slice(&args[..head]);
    if out.len() < at {
        out.resize(at, 0);
    }
    out.extend_from_slice(&table_gpu.to_le_bytes());
    if at < args.len() {
        out.extend_from_slice(&args[at..]);
    }
    out
}

/// Plan merge roles for a render pass's draws (`BAREMETAL_MERGE_DRAWS`).
pub(super) fn plan_pass(draws: &[Draw<'_, Metal>]) -> (Vec<MergeRole>, Vec<MergeRun>) {
    if !enabled() {
        return (Vec::new(), Vec::new());
    }
    let keys: Vec<DrawMergeKey<'_>> = draws
        .iter()
        .map(|d| {
            let merged = d.pipeline.merged();
            DrawMergeKey {
                merged: merged.map(|m| Retained::as_ptr(&m.pipeline.pso) as *const u8 as usize),
                counted: d.count.is_some(),
                indirect_mesh: d.indirect.is_some()
                    && matches!(d.call, DrawCall::Mesh { .. })
                    && d.pipeline.mesh.is_some()
                    && d.pipeline.cull.is_some()
                    && d.pipeline.mesh_passes() <= 1,
                state: d.state,
                heaps: heap_key(&d.heaps),
                mesh_root: &d.root.0,
                fragment_root: d.fragment_root.as_ref().map(|r| r.0.as_slice()),
                layout: merged.map(|m| m.layout).unwrap_or_default(),
            }
        })
        .collect();
    plan_runs(&keys)
}

impl Metal {
    pub(super) fn merge_runs_pipeline(
        &self,
    ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        self.merge_runs
            .get_or_init(|| {
                let lib = self
                    .dev
                    .newLibraryWithSource_options_error(&NSString::from_str(MERGE_RUNS_SOURCE), None)
                    .map_err(|e| e.localizedDescription().to_string())?;
                let f = lib
                    .newFunctionWithName(&NSString::from_str("merge_runs"))
                    .ok_or_else(|| "no merge_runs function".to_string())?;
                self.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| e.localizedDescription().to_string())
            })
            .as_deref()
            .map_err(Clone::clone)
    }

    /// Build draw tables and dispatch `merge_runs` for planned runs; returns scratch + per-run offsets.
    pub(super) fn encode_merge_runs(
        &self,
        c: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        rp: &RenderPass<'_, Metal>,
        runs: &[MergeRun],
        set_on_queue: bool,
    ) -> Result<Option<(Retained<ProtocolObject<dyn MTLBuffer>>, Vec<(usize, usize)>)>, String> {
        if runs.is_empty() {
            return Ok(None);
        }
        let pso = self.merge_runs_pipeline()?;
        // Estimate scratch: per run table + addrs + args + jobs header.
        let mut need = 64usize;
        for run in runs {
            let n = run.draws.len();
            let d0 = &rp.draws[run.draws[0]];
            let lay = d0.pipeline.merged().map(|m| m.layout).unwrap_or_default();
            let sm = lay.mesh_user_dwords as usize;
            let sp = lay.fragment_user_dwords as usize;
            let rows_m = (8 + n + 1 + 3) & !3;
            let words = rows_m + n * sm + n * sp;
            need = need.next_multiple_of(16) + words * 4;
            need = need.next_multiple_of(16) + n * 8;
            need = need.next_multiple_of(16) + 16;
        }
        need = need.next_multiple_of(16) + runs.len() * std::mem::size_of::<MergeJob>();
        let scratch = self
            .dev
            .newBufferWithLength_options(need, MTLResourceOptions::StorageModeShared)
            .ok_or("no merge-draws scratch")?;
        let base = scratch.contents().as_ptr() as *mut u8;
        unsafe { std::ptr::write_bytes(base, 0, need) };
        let mut used = 0usize;
        let mut jobs = Vec::with_capacity(runs.len());
        let mut run_offs = Vec::with_capacity(runs.len());
        for run in runs {
            let n = run.draws.len();
            let d0 = &rp.draws[run.draws[0]];
            let lay = d0.pipeline.merged().map(|m| m.layout).unwrap_or_default();
            let sm = lay.mesh_user_dwords as usize;
            let sp = lay.fragment_user_dwords as usize;
            let rows_m = (8 + n + 1 + 3) & !3;
            let rows_p = rows_m + n * sm;
            let words = rows_p + n * sp;
            let t_off = used.next_multiple_of(16);
            let a_off = (t_off + words * 4).next_multiple_of(16);
            let g_off = (a_off + n * 8).next_multiple_of(16);
            used = g_off + 16;
            if used > need {
                return Err("merge-draws scratch overflow".into());
            }
            unsafe {
                let t = base.add(t_off) as *mut u32;
                *t.add(0) = n as u32;
                *t.add(1) = sm as u32;
                *t.add(2) = rows_m as u32;
                *t.add(3) = sp as u32;
                *t.add(4) = rows_p as u32;
                let ad = base.add(a_off) as *mut u64;
                for (i, &di) in run.draws.iter().enumerate() {
                    let d = &rp.draws[di];
                    let mesh = &d.root.0;
                    let u0 = lay.mesh_user_at as usize;
                    let ub = 4 * sm;
                    if u0 + ub <= mesh.len() && sm > 0 {
                        std::ptr::copy_nonoverlapping(
                            mesh.as_ptr().add(u0),
                            t.add(rows_m + i * sm) as *mut u8,
                            ub,
                        );
                    }
                    if sp > 0 {
                        let frag = d.fragment_root.as_ref().unwrap_or(&d.root);
                        let fu0 = lay.fragment_user_at as usize;
                        let fb = 4 * sp;
                        if fu0 + fb <= frag.0.len() {
                            std::ptr::copy_nonoverlapping(
                                frag.0.as_ptr().add(fu0),
                                t.add(rows_p + i * sp) as *mut u8,
                                fb,
                            );
                        }
                    }
                    let (ab, title) = d.indirect.ok_or("merged draw missing indirect")?;
                    if self.names(ab, set_on_queue) {
                        c.useResource_usage(ProtocolObject::from_ref(&*ab.buf), MTLResourceUsage::Read);
                    }
                    *ad.add(i) = self.gpu_address(ab, title);
                }
            }
            jobs.push(MergeJob {
                table_off: t_off as u32,
                addrs_off: a_off as u32,
                args_off: g_off as u32,
                n: n as u32,
            });
            run_offs.push((t_off, g_off));
        }
        let jobs_off = used.next_multiple_of(16);
        if jobs_off + jobs.len() * std::mem::size_of::<MergeJob>() > need {
            return Err("merge-draws jobs overflow".into());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                jobs.as_ptr().cast::<u8>(),
                base.add(jobs_off),
                jobs.len() * std::mem::size_of::<MergeJob>(),
            );
        }
        c.setComputePipelineState(pso);
        unsafe {
            c.setBuffer_offset_atIndex(Some(&scratch), jobs_off, 0);
            c.setBuffer_offset_atIndex(Some(&scratch), 0, 1);
        }
        c.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: jobs.len(),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: MERGE_MAX_RUN,
                height: 1,
                depth: 1,
            },
        );
        static MERGE_RUNS_LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static MERGE_DRAWS_SAVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let saved: u64 = runs.iter().map(|r| (r.draws.len().saturating_sub(1)) as u64).sum();
        let prev_runs = MERGE_RUNS_LOGGED.fetch_add(runs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let total_saved = MERGE_DRAWS_SAVED.fetch_add(saved, std::sync::atomic::Ordering::Relaxed) + saved;
        if prev_runs == 0 || (prev_runs / 5000) != ((prev_runs + runs.len() as u64) / 5000) {
            tracing::info!(
                runs = prev_runs + runs.len() as u64,
                draws_saved = total_saved,
                "BAREMETAL_MERGE_DRAWS progress"
            );
        }
        Ok(Some((scratch, run_offs)))
    }
}

/// Merged-draw variant attached to a title mesh pipeline.
pub struct MergedVariant {
    pub pipeline: Box<RenderPipeline>,
    pub layout: MergedDrawLayout,
}

impl RenderPipeline {
    /// Whether merged-draw attachment already ran for this pipeline.
    pub fn merged_checked(&self) -> bool {
        self.merged.get().is_some()
    }

    /// Record a merged-draw variant (or `None` if refused); subsequent calls are no-ops.
    pub fn set_merged_result(&self, merged: Option<(RenderPipeline, MergedDrawLayout)>) {
        let _ = self.merged.set(merged.map(|(p, layout)| {
            Box::new(MergedVariant {
                pipeline: Box::new(p),
                layout,
            })
        }));
    }

    pub fn merged(&self) -> Option<&MergedVariant> {
        self.merged.get().and_then(|o| o.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::backend::MergedDrawLayout;

    fn layout(user: u32, table_at: u32) -> MergedDrawLayout {
        MergedDrawLayout {
            mesh_user_at: 0,
            mesh_user_dwords: user,
            fragment_user_at: 0,
            fragment_user_dwords: user,
            mesh_table_at: table_at,
            fragment_table_at: table_at,
        }
    }

    fn key<'a>(
        merged: Option<usize>,
        root: &'a [u8],
        frag: Option<&'a [u8]>,
        counted: bool,
        layout: MergedDrawLayout,
    ) -> DrawMergeKey<'a> {
        DrawMergeKey {
            merged,
            counted,
            indirect_mesh: true,
            state: DrawState::default(),
            heaps: [0, 0],
            mesh_root: root,
            fragment_root: frag,
            layout,
        }
    }

    #[test]
    fn plan_runs_splits_on_pipeline_change_counted_and_root_mismatch() {
        let lay = layout(2, u32::MAX);
        // 8 bytes user + 8 bytes other
        let a = vec![1u8, 0, 0, 0, 2, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0];
        let mut b = a.clone();
        b[0] = 7; // user data only — still joins
        let mut c = a.clone();
        c[8] = 3; // non-user mismatch — breaks
        let keys = [
            key(Some(1), &a, None, false, lay),
            key(Some(1), &b, None, false, lay),
            key(Some(1), &c, None, false, lay),
            key(Some(1), &a, None, false, lay),
            key(Some(2), &a, None, false, lay),
            key(Some(2), &b, None, true, lay),
            key(Some(2), &a, None, false, lay),
        ];
        let (roles, runs) = plan_runs(&keys);
        assert_eq!(runs.len(), 1, "{runs:?}");
        assert_eq!(runs[0].draws, vec![0, 1]);
        assert_eq!(roles[0], MergeRole::Head(0));
        assert_eq!(roles[1], MergeRole::Member);
        assert_eq!(roles[2], MergeRole::Alone);
        assert_eq!(roles[3], MergeRole::Alone);
        assert_eq!(roles[4], MergeRole::Alone);
        assert_eq!(roles[5], MergeRole::Alone);
        assert_eq!(roles[6], MergeRole::Alone);
    }

    #[test]
    fn plan_runs_splits_on_draw_state_and_heap_change() {
        let lay = layout(2, u32::MAX);
        let a = vec![1u8, 0, 0, 0, 2, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0];
        let mut k0 = key(Some(1), &a, None, false, lay);
        let mut k1 = key(Some(1), &a, None, false, lay);
        let mut k2 = key(Some(1), &a, None, false, lay);
        k0.state.scissor = Some([0, 0, 640, 360]);
        k1.state.scissor = Some([640, 0, 1280, 360]);
        k2.heaps = [1, 0];
        let (_, runs) = plan_runs(&[k0, k1, k2]);
        assert!(runs.is_empty(), "different scissor/heap must not merge: {runs:?}");
    }

    #[test]
    fn plan_runs_respects_merge_max_run() {
        let lay = layout(0, u32::MAX);
        let root = [0u8; 8];
        let keys: Vec<_> = (0..MERGE_MAX_RUN + 2)
            .map(|_| key(Some(1), &root, None, false, lay))
            .collect();
        let (roles, runs) = plan_runs(&keys);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].draws.len(), MERGE_MAX_RUN);
        assert_eq!(runs[1].draws.len(), 2);
        assert_eq!(roles[0], MergeRole::Head(0));
        assert_eq!(roles[MERGE_MAX_RUN - 1], MergeRole::Member);
        assert_eq!(roles[MERGE_MAX_RUN], MergeRole::Head(1));
        assert_eq!(roles[MERGE_MAX_RUN + 1], MergeRole::Member);
    }

    #[test]
    fn roots_alike_ignores_user_data_and_table_slot() {
        let mut a = vec![0u8; 24];
        a[0..4].copy_from_slice(&1u32.to_le_bytes());
        a[8..16].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
        a[16..24].copy_from_slice(&99u64.to_le_bytes());
        let mut b = a.clone();
        b[0..4].copy_from_slice(&7u32.to_le_bytes());
        b[8..16].copy_from_slice(&0xAAAAu64.to_le_bytes());
        assert!(roots_alike(&a, &b, 0, 1, 8));
        b[16] = 1;
        assert!(!roots_alike(&a, &b, 0, 1, 8));
    }

    #[test]
    fn merge_runs_msl_compiles_and_prefix_sums_on_gpu() {
        let metal = Metal::new().expect("Metal device");
        let pso = metal.merge_runs_pipeline().expect("merge_runs PSO");
        // One run of 4 draws with groups 0, 3, 0, 2 → starts [0,0,3,3,5], total 5.
        let groups = [0u32, 3, 0, 2];
        let n = groups.len() as u32;
        let table_off = 0u32;
        let addrs_off = 256u32;
        let args_off = 512u32;
        let records_off = 768u32;
        let buf_len = 1024usize;
        let buf = metal
            .dev
            .newBufferWithLength_options(buf_len, MTLResourceOptions::StorageModeShared)
            .expect("scratch");
        let ptr = buf.contents().as_ptr() as *mut u8;
        unsafe {
            std::ptr::write_bytes(ptr, 0, buf_len);
            let table = ptr.add(table_off as usize) as *mut u32;
            *table.add(0) = n;
            *table.add(1) = 4; // mesh stride
            *table.add(2) = 8 + n + 1;
            *table.add(3) = 0;
            *table.add(4) = 0;
            let addrs = ptr.add(addrs_off as usize) as *mut u64;
            for (i, &g) in groups.iter().enumerate() {
                let rec = ptr.add(records_off as usize + i * 16) as *mut u32;
                *rec.add(0) = g;
                *rec.add(1) = 1;
                *rec.add(2) = 1;
                *addrs.add(i) = buf.gpuAddress() + records_off as u64 + (i as u64) * 16;
            }
            let job = MergeJob {
                table_off,
                addrs_off,
                args_off,
                n,
            };
            std::ptr::copy_nonoverlapping(
                (&job as *const MergeJob).cast::<u8>(),
                ptr.add(640),
                std::mem::size_of::<MergeJob>(),
            );
        }
        let queue = metal.dev.newCommandQueue().unwrap();
        let cb = queue.commandBuffer().unwrap();
        let e = cb.computeCommandEncoder().unwrap();
        e.setComputePipelineState(pso);
        unsafe {
            e.setBuffer_offset_atIndex(Some(&buf), 640, 0);
            e.setBuffer_offset_atIndex(Some(&buf), 0, 1);
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: MERGE_MAX_RUN,
                height: 1,
                depth: 1,
            },
        );
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
        let table = unsafe {
            std::slice::from_raw_parts(ptr.add(table_off as usize) as *const u32, 8 + n as usize + 1)
        };
        assert_eq!(&table[8..8 + n as usize + 1], &[0, 0, 3, 3, 5]);
        let args = unsafe { std::slice::from_raw_parts(ptr.add(args_off as usize) as *const u32, 3) };
        assert_eq!(args, &[5, 1, 1]);
    }

    #[test]
    fn merge_runs_handles_all_zero_group_draws() {
        let metal = Metal::new().expect("Metal device");
        let pso = metal.merge_runs_pipeline().expect("merge_runs PSO");
        let groups = [0u32, 0, 0];
        let n = groups.len() as u32;
        let (table_off, addrs_off, args_off, records_off) = (0u32, 256u32, 512u32, 768u32);
        let buf = metal
            .dev
            .newBufferWithLength_options(1024, MTLResourceOptions::StorageModeShared)
            .expect("scratch");
        let ptr = buf.contents().as_ptr() as *mut u8;
        unsafe {
            std::ptr::write_bytes(ptr, 0, 1024);
            let table = ptr.add(table_off as usize) as *mut u32;
            *table = n;
            let addrs = ptr.add(addrs_off as usize) as *mut u64;
            for (i, &g) in groups.iter().enumerate() {
                let rec = ptr.add(records_off as usize + i * 16) as *mut u32;
                *rec.add(0) = g;
                *rec.add(1) = 1;
                *rec.add(2) = 1;
                *addrs.add(i) = buf.gpuAddress() + records_off as u64 + (i as u64) * 16;
            }
            let job = MergeJob {
                table_off,
                addrs_off,
                args_off,
                n,
            };
            std::ptr::copy_nonoverlapping(
                (&job as *const MergeJob).cast::<u8>(),
                ptr.add(640),
                std::mem::size_of::<MergeJob>(),
            );
        }
        let queue = metal.dev.newCommandQueue().unwrap();
        let cb = queue.commandBuffer().unwrap();
        let e = cb.computeCommandEncoder().unwrap();
        e.setComputePipelineState(pso);
        unsafe {
            e.setBuffer_offset_atIndex(Some(&buf), 640, 0);
            e.setBuffer_offset_atIndex(Some(&buf), 0, 1);
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: MERGE_MAX_RUN,
                height: 1,
                depth: 1,
            },
        );
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        let table = unsafe {
            std::slice::from_raw_parts(ptr.add(table_off as usize) as *const u32, 8 + n as usize + 1)
        };
        assert_eq!(&table[8..], &[0, 0, 0, 0]);
        let args = unsafe { std::slice::from_raw_parts(ptr.add(args_off as usize) as *const u32, 3) };
        assert_eq!(args, &[0, 0, 0]);
    }
}
