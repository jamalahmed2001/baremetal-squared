//! Off-lock asynchronous Metal command-buffer encoding (`BAREMETAL_METAL_ENCODE_WORKER=1`).
//!
//! The coordinator thread (under the title lock) commits dirty residency sets, pre-plans compute
//! hazards/dependencies, allocates and `enqueue()`s all `MTLCommandBuffer`s on the Metal queue
//! (locking in strict FIFO GPU order), encodes any pending guest descriptor commands on chunk 0,
//! snapshots lightweight `Retained` Metal handles into an `OwnedPassBundle`, and immediately
//! hands the encoding + `cb.commit()` work to a dedicated `QOS_CLASS_USER_INTERACTIVE` worker
//! thread so Metal encoding overlaps directly with the next submission's CPU `prep`.

use super::parallel_submit::{
    PendingChunkCommit, WorkerShared, encode_and_commit_chunk, parallel_max_workers,
};
use super::*;
use crate::backend::{BarrierBefore, Dispatch};
use crate::encode_parallel::{EncodeContext, EncodeWorkerPool, ReorderCommitQueue, SendObj};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Condvar, Mutex, OnceLock, mpsc};

const QUEUE_CAPACITY: usize = 12;

static ASYNC_PENDING: AtomicUsize = AtomicUsize::new(0);
static ASYNC_COMMITTED_SERIAL: AtomicU64 = AtomicU64::new(0);
static IDLE_SYNC: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();
static WORKER_TX: OnceLock<mpsc::SyncSender<AsyncJob>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static ASYNC_ENCODE_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn idle_sync() -> &'static (Mutex<usize>, Condvar) {
    IDLE_SYNC.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

pub(crate) fn enabled() -> bool {
    static ENV_ON: OnceLock<bool> = OnceLock::new();
    let env_on = *ENV_ON
        .get_or_init(|| std::env::var("BAREMETAL_METAL_ENCODE_WORKER").ok().as_deref() == Some("1"));
    #[cfg(test)]
    if let Some(override_on) = ASYNC_ENCODE_TEST.with(|c| c.get()) {
        return override_on;
    }
    env_on
}

/// Fast atomic check for `work_done(mark)`: returns `false` if any command buffer below `mark`
/// has been enqueued onto the async worker but has not yet pushed its `Flight` and called `commit()`.
#[inline]
pub(crate) fn committed_past(mark: u64) -> bool {
    if ASYNC_PENDING.load(AtomicOrdering::Acquire) == 0 {
        return true;
    }
    ASYNC_COMMITTED_SERIAL.load(AtomicOrdering::Acquire) >= mark
}

/// Blocks until all in-flight async encode jobs have pushed their `Flight`s and called `cb.commit()`.
#[inline]
pub(crate) fn drain() {
    if ASYNC_PENDING.load(AtomicOrdering::Acquire) == 0 {
        return;
    }
    let (lock, cv) = idle_sync();
    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
    while *pending > 0 {
        pending = cv.wait(pending).unwrap_or_else(|e| e.into_inner());
    }
}

struct OwnedShared {
    dev: SendObj<dyn MTLDevice>,
    gate_pso: Option<SendObj<dyn MTLComputePipelineState>>,
    gates_pso: Option<SendObj<dyn MTLComputePipelineState>>,
    default_depth: SendObj<dyn MTLDepthStencilState>,
    set_on_queue: bool,
    fence_on_barrier: bool,
    narrow_mode: compute_barriers::Mode,
    batch_gates: bool,
    concurrent: bool,
    dedup: bool,
    rt_vrt1: Option<(SendObj<dyn MTLBuffer>, usize)>,
}

struct OwnedHeaps {
    resource: Option<u32>,
    sampler: Option<u32>,
}

struct OwnedDispatch {
    pipeline: u32,
    root: RootArgs,
    resources: Vec<u32>,
    heaps: OwnedHeaps,
    buffer_only: bool,
    writes_textures: bool,
    guest_descriptors: bool,
    groups: [usize; 3],
    threads_per_group: [usize; 3],
    indirect: Option<(u32, usize)>,
    count: Option<(u32, usize, u32)>,
    barrier_before: BarrierBefore,
}

struct OwnedColorTarget {
    texture: u32,
    clear: Option<[f64; 4]>,
}

struct OwnedDepthTarget {
    texture: u32,
    clear: Option<f32>,
    clear_stencil: Option<u8>,
}

struct OwnedDraw {
    pipeline: u32,
    topology: Topology,
    state: DrawState,
    root: RootArgs,
    fragment_root: Option<RootArgs>,
    object_root: Option<RootArgs>,
    heaps: OwnedHeaps,
    resources: Vec<u32>,
    vertex_buffers: Vec<(usize, u32, usize)>,
    index_buffer: Option<(u32, usize)>,
    call: DrawCall,
    indirect: Option<(u32, usize)>,
    count: Option<(u32, usize, u32)>,
}

struct OwnedRenderPass {
    color: Vec<OwnedColorTarget>,
    depth: Option<OwnedDepthTarget>,
    draws: Vec<OwnedDraw>,
    barrier_before: bool,
    discard_color_mask: u8,
    discard_depth: bool,
}

enum OwnedBlitOp {
    Copy {
        src: (u32, usize),
        dst: (u32, usize),
        len: usize,
    },
    Fill {
        dst: (u32, usize),
        len: usize,
        value: u8,
    },
    CopyTexture {
        src: u32,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: u32,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyBufferToTexture {
        src: (u32, usize),
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: u32,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyTextureToBuffer {
        src: u32,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: (u32, usize),
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    },
    CopyDepthPlane {
        texture: u32,
        color: u32,
        mip: usize,
        stencil: bool,
        to_texture: bool,
        size: [usize; 2],
        row_pitch: usize,
    },
}

enum OwnedPass {
    Compute(Vec<OwnedDispatch>),
    Render(OwnedRenderPass),
    Blit(Vec<OwnedBlitOp>),
}

struct OwnedPlan {
    active: Vec<(usize, BarrierBefore)>,
    buffer_only_synthetic: Vec<bool>,
}

struct OwnedPassBundle {
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    heaps: Vec<Heap>,
    compute_pipelines: Vec<crate::metal::Pipeline>,
    render_pipelines: Vec<RenderPipeline>,
    passes: Vec<OwnedPass>,
    plans: Vec<Option<OwnedPlan>>,
}

// SAFETY: Every `Buffer`, `Texture`, `Heap`, `Pipeline`, and `RenderPipeline` stored inside
// `OwnedPassBundle` is a freshly created unshared `shallow_snapshot` owning only thread-safe
// `Retained` Metal objects and plain `Copy` metadata (zero shared `Rc`/`RefCell` with the
// coordinator thread and zero Drop side effects on coordinator residency/liveness state).
unsafe impl Send for OwnedPassBundle {}

struct BundleIntern {
    buf_map: FastMap<usize, u32>,
    tex_map: FastMap<usize, u32>,
    heap_map: FastMap<usize, u32>,
    cp_map: FastMap<usize, u32>,
    rp_map: FastMap<usize, u32>,
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    heaps: Vec<Heap>,
    compute_pipelines: Vec<crate::metal::Pipeline>,
    render_pipelines: Vec<RenderPipeline>,
}

impl BundleIntern {
    fn new() -> Self {
        Self {
            buf_map: FastMap::default(),
            tex_map: FastMap::default(),
            heap_map: FastMap::default(),
            cp_map: FastMap::default(),
            rp_map: FastMap::default(),
            buffers: Vec::new(),
            textures: Vec::new(),
            heaps: Vec::new(),
            compute_pipelines: Vec::new(),
            render_pipelines: Vec::new(),
        }
    }

    fn buf(&mut self, b: &Buffer) -> u32 {
        let k = b as *const Buffer as usize;
        if let Some(&i) = self.buf_map.get(&k) {
            return i;
        }
        let i = self.buffers.len() as u32;
        self.buffers.push(b.shallow_snapshot());
        self.buf_map.insert(k, i);
        i
    }

    fn tex(&mut self, t: &Texture) -> u32 {
        let k = t as *const Texture as usize;
        if let Some(&i) = self.tex_map.get(&k) {
            return i;
        }
        let i = self.textures.len() as u32;
        self.textures.push(t.shallow_snapshot());
        self.tex_map.insert(k, i);
        i
    }

    fn heap(&mut self, h: &Heap) -> u32 {
        let k = h as *const Heap as usize;
        if let Some(&i) = self.heap_map.get(&k) {
            return i;
        }
        let i = self.heaps.len() as u32;
        self.heaps.push(h.shallow_snapshot());
        self.heap_map.insert(k, i);
        i
    }

    fn heaps(&mut self, h: &Heaps<'_, Metal>) -> OwnedHeaps {
        OwnedHeaps {
            resource: h.resource.map(|r| self.heap(r)),
            sampler: h.sampler.map(|s| self.heap(s)),
        }
    }

    fn compute_pipe(&mut self, p: &crate::metal::Pipeline) -> u32 {
        let k = p as *const crate::metal::Pipeline as usize;
        if let Some(&i) = self.cp_map.get(&k) {
            return i;
        }
        let i = self.compute_pipelines.len() as u32;
        self.compute_pipelines.push(p.shallow_snapshot());
        self.cp_map.insert(k, i);
        i
    }

    fn render_pipe(&mut self, p: &RenderPipeline) -> u32 {
        let k = p as *const RenderPipeline as usize;
        if let Some(&i) = self.rp_map.get(&k) {
            return i;
        }
        let i = self.render_pipelines.len() as u32;
        self.render_pipelines.push(p.shallow_snapshot());
        self.rp_map.insert(k, i);
        i
    }
}

impl OwnedPassBundle {
    fn capture(
        passes: &[Pass<'_, Metal>],
        plans: &[Option<compute_hazards::PlannedPass<'_, '_>>],
    ) -> Self {
        let mut intern = BundleIntern::new();
        let mut owned_passes = Vec::with_capacity(passes.len());
        let mut owned_plans = Vec::with_capacity(plans.len());

        for (pass_idx, pass) in passes.iter().enumerate() {
            match pass {
                Pass::Compute(dispatches) => {
                    let base_ptr = dispatches.as_ptr() as usize;
                    let stride = std::mem::size_of::<Dispatch<'_, Metal>>();
                    let mut out = Vec::with_capacity(dispatches.len());
                    for d in *dispatches {
                        out.push(OwnedDispatch {
                            pipeline: intern.compute_pipe(d.pipeline),
                            root: d.root.clone(),
                            resources: d.resources.iter().map(|b| intern.buf(b)).collect(),
                            heaps: intern.heaps(&d.heaps),
                            buffer_only: d.heap_access.buffer_only,
                            writes_textures: d.heap_access.writes_textures,
                            guest_descriptors: d.heap_access.guest_descriptors,
                            groups: d.groups,
                            threads_per_group: d.threads_per_group,
                            indirect: d.indirect.map(|(b, ptr)| (intern.buf(b), ptr as usize)),
                            count: d.count.map(|(b, ptr, idx)| (intern.buf(b), ptr as usize, idx)),
                            barrier_before: d.barrier_before,
                        });
                    }
                    let plan = plans[pass_idx].as_ref().map(|p| {
                        let active = p
                            .active
                            .iter()
                            .map(|&(d, b)| {
                                let idx = (d as *const Dispatch<'_, Metal> as usize - base_ptr) / stride;
                                (idx, b)
                            })
                            .collect();
                        OwnedPlan {
                            active,
                            buffer_only_synthetic: p.buffer_only_synthetic.clone(),
                        }
                    });
                    owned_passes.push(OwnedPass::Compute(out));
                    owned_plans.push(plan);
                }
                Pass::Render(rp) => {
                    let color = rp
                        .color
                        .iter()
                        .map(|c| OwnedColorTarget {
                            texture: intern.tex(c.texture),
                            clear: c.clear,
                        })
                        .collect();
                    let depth = rp.depth.as_ref().map(|d| OwnedDepthTarget {
                        texture: intern.tex(d.texture),
                        clear: d.clear,
                        clear_stencil: d.clear_stencil,
                    });
                    let mut draws = Vec::with_capacity(rp.draws.len());
                    for d in &rp.draws {
                        draws.push(OwnedDraw {
                            pipeline: intern.render_pipe(d.pipeline),
                            topology: d.topology,
                            state: d.state.clone(),
                            root: d.root.clone(),
                            fragment_root: d.fragment_root.clone(),
                            object_root: d.object_root.clone(),
                            heaps: intern.heaps(&d.heaps),
                            resources: d.resources.iter().map(|b| intern.buf(b)).collect(),
                            vertex_buffers: d
                                .vertex_buffers
                                .iter()
                                .map(|&(slot, b, ptr)| (slot, intern.buf(b), ptr as usize))
                                .collect(),
                            index_buffer: d.index_buffer.map(|(b, ptr)| (intern.buf(b), ptr as usize)),
                            call: d.call,
                            indirect: d.indirect.map(|(b, ptr)| (intern.buf(b), ptr as usize)),
                            count: d.count.map(|(b, ptr, idx)| (intern.buf(b), ptr as usize, idx)),
                        });
                    }
                    owned_passes.push(OwnedPass::Render(OwnedRenderPass {
                        color,
                        depth,
                        draws,
                        barrier_before: rp.barrier_before,
                        discard_color_mask: rp.discard_color_mask,
                        discard_depth: rp.discard_depth,
                    }));
                    owned_plans.push(None);
                }
                Pass::Blit(ops) => {
                    let mut out = Vec::with_capacity(ops.len());
                    for op in ops {
                        out.push(match op {
                            BlitOp::Copy { src, dst, len } => OwnedBlitOp::Copy {
                                src: (intern.buf(src.0), src.1 as usize),
                                dst: (intern.buf(dst.0), dst.1 as usize),
                                len: *len,
                            },
                            BlitOp::Fill { dst, len, value } => OwnedBlitOp::Fill {
                                dst: (intern.buf(dst.0), dst.1 as usize),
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
                            } => OwnedBlitOp::CopyTexture {
                                src: intern.tex(src),
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: intern.tex(dst),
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
                            } => OwnedBlitOp::CopyBufferToTexture {
                                src: (intern.buf(src.0), src.1 as usize),
                                len: *len,
                                row_pitch: *row_pitch,
                                slice_pitch: *slice_pitch,
                                size: *size,
                                dst: intern.tex(dst),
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
                            } => OwnedBlitOp::CopyTextureToBuffer {
                                src: intern.tex(src),
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: (intern.buf(dst.0), dst.1 as usize),
                                len: *len,
                                row_pitch: *row_pitch,
                                slice_pitch: *slice_pitch,
                            },
                            BlitOp::CopyDepthPlane {
                                texture,
                                color,
                                mip,
                                stencil,
                                to_texture,
                                size,
                                row_pitch,
                            } => OwnedBlitOp::CopyDepthPlane {
                                texture: intern.tex(texture),
                                color: intern.tex(color),
                                mip: *mip,
                                stencil: *stencil,
                                to_texture: *to_texture,
                                size: *size,
                                row_pitch: *row_pitch,
                            },
                        });
                    }
                    owned_passes.push(OwnedPass::Blit(out));
                    owned_plans.push(None);
                }
                _ => unreachable!("only Compute/Render/Blit routed to async encode"),
            }
        }

        OwnedPassBundle {
            buffers: intern.buffers,
            textures: intern.textures,
            heaps: intern.heaps,
            compute_pipelines: intern.compute_pipelines,
            render_pipelines: intern.render_pipelines,
            passes: owned_passes,
            plans: owned_plans,
        }
    }

    fn build_compute_storage(&self) -> Vec<Vec<Dispatch<'_, Metal>>> {
        self.passes
            .iter()
            .map(|p| match p {
                OwnedPass::Compute(ds) => ds
                    .iter()
                    .map(|d| Dispatch {
                        pipeline: &self.compute_pipelines[d.pipeline as usize],
                        root: d.root.clone(),
                        resources: d.resources.iter().map(|&i| &self.buffers[i as usize]).collect(),
                        heaps: Heaps {
                            resource: d.heaps.resource.map(|i| &self.heaps[i as usize]),
                            sampler: d.heaps.sampler.map(|i| &self.heaps[i as usize]),
                        },
                        heap_access: HeapAccess {
                            buffer_only: d.buffer_only,
                            writes_textures: d.writes_textures,
                            guest_descriptors: d.guest_descriptors,
                            ..HeapAccess::default()
                        },
                        root_heap_views: None,
                        groups: d.groups,
                        threads_per_group: d.threads_per_group,
                        indirect: d.indirect.map(|(i, p)| (&self.buffers[i as usize], p as *const u8)),
                        count: d
                            .count
                            .map(|(i, p, idx)| (&self.buffers[i as usize], p as *const u8, idx)),
                        barrier_before: d.barrier_before,
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .collect()
    }

    fn build_passes<'a>(
        &'a self,
        compute_storage: &'a [Vec<Dispatch<'a, Metal>>],
    ) -> Vec<Pass<'a, Metal>> {
        self.passes
            .iter()
            .enumerate()
            .map(|(idx, p)| match p {
                OwnedPass::Compute(_) => Pass::Compute(compute_storage[idx].as_slice()),
                OwnedPass::Render(rp) => Pass::Render(RenderPass {
                    color: rp
                        .color
                        .iter()
                        .map(|c| ColorTarget {
                            texture: &self.textures[c.texture as usize],
                            clear: c.clear,
                        })
                        .collect(),
                    depth: rp.depth.as_ref().map(|d| DepthTarget {
                        texture: &self.textures[d.texture as usize],
                        clear: d.clear,
                        clear_stencil: d.clear_stencil,
                    }),
                    draws: rp
                        .draws
                        .iter()
                        .map(|d| Draw {
                            pipeline: &self.render_pipelines[d.pipeline as usize],
                            topology: d.topology,
                            state: d.state.clone(),
                            root: d.root.clone(),
                            fragment_root: d.fragment_root.clone(),
                            object_root: d.object_root.clone(),
                            heaps: Heaps {
                                resource: d.heaps.resource.map(|i| &self.heaps[i as usize]),
                                sampler: d.heaps.sampler.map(|i| &self.heaps[i as usize]),
                            },
                            heap_access: HeapAccess::default(),
                            resources: d.resources.iter().map(|&i| &self.buffers[i as usize]).collect(),
                            vertex_buffers: d
                                .vertex_buffers
                                .iter()
                                .map(|&(slot, i, ptr)| (slot, &self.buffers[i as usize], ptr as *const u8))
                                .collect(),
                            index_buffer: d
                                .index_buffer
                                .map(|(i, ptr)| (&self.buffers[i as usize], ptr as *const u8)),
                            call: d.call,
                            indirect: d.indirect.map(|(i, p)| (&self.buffers[i as usize], p as *const u8)),
                            count: d
                                .count
                                .map(|(i, p, idx)| (&self.buffers[i as usize], p as *const u8, idx)),
                        })
                        .collect(),
                    barrier_before: rp.barrier_before,
                    discard_color_mask: rp.discard_color_mask,
                    discard_depth: rp.discard_depth,
                }),
                OwnedPass::Blit(ops) => Pass::Blit(
                    ops.iter()
                        .map(|op| match op {
                            OwnedBlitOp::Copy { src, dst, len } => BlitOp::Copy {
                                src: (&self.buffers[src.0 as usize], src.1 as *const u8),
                                dst: (&self.buffers[dst.0 as usize], dst.1 as *const u8),
                                len: *len,
                            },
                            OwnedBlitOp::Fill { dst, len, value } => BlitOp::Fill {
                                dst: (&self.buffers[dst.0 as usize], dst.1 as *const u8),
                                len: *len,
                                value: *value,
                            },
                            OwnedBlitOp::CopyTexture {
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
                                src: &self.textures[*src as usize],
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: &self.textures[*dst as usize],
                                dst_mip: *dst_mip,
                                dst_slice: *dst_slice,
                                dst_origin: *dst_origin,
                            },
                            OwnedBlitOp::CopyBufferToTexture {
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
                                src: (&self.buffers[src.0 as usize], src.1 as *const u8),
                                len: *len,
                                row_pitch: *row_pitch,
                                slice_pitch: *slice_pitch,
                                size: *size,
                                dst: &self.textures[*dst as usize],
                                dst_mip: *dst_mip,
                                dst_slice: *dst_slice,
                                dst_origin: *dst_origin,
                            },
                            OwnedBlitOp::CopyTextureToBuffer {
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
                                src: &self.textures[*src as usize],
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: (&self.buffers[dst.0 as usize], dst.1 as *const u8),
                                len: *len,
                                row_pitch: *row_pitch,
                                slice_pitch: *slice_pitch,
                            },
                            OwnedBlitOp::CopyDepthPlane {
                                texture,
                                color,
                                mip,
                                stencil,
                                to_texture,
                                size,
                                row_pitch,
                            } => BlitOp::CopyDepthPlane {
                                texture: &self.textures[*texture as usize],
                                color: &self.textures[*color as usize],
                                mip: *mip,
                                stencil: *stencil,
                                to_texture: *to_texture,
                                size: *size,
                                row_pitch: *row_pitch,
                            },
                        })
                        .collect(),
                ),
            })
            .collect()
    }

    fn build_plans<'a>(
        &'a self,
        compute_storage: &'a [Vec<Dispatch<'a, Metal>>],
    ) -> Vec<Option<compute_hazards::PlannedPass<'a, 'a>>> {
        self.plans
            .iter()
            .enumerate()
            .map(|(idx, opt)| {
                opt.as_ref().map(|p| compute_hazards::PlannedPass {
                    active: p
                        .active
                        .iter()
                        .map(|&(d_idx, b)| (&compute_storage[idx][d_idx], b))
                        .collect(),
                    buffer_only_synthetic: p.buffer_only_synthetic.clone(),
                })
            })
            .collect()
    }
}

type ChunkJobSpec = (
    usize,
    u64,
    SendObj<dyn MTLCommandBuffer>,
    Range<usize>,
    u64,
    u64,
    Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    Vec<(SendObj<dyn MTLSharedEvent>, u64)>,
    usize,
    Option<SendObj<dyn MTLFence>>,
);

struct AsyncJob {
    shared: OwnedShared,
    queue_id: usize,
    queue_event: SendObj<dyn MTLSharedEvent>,
    bundle: OwnedPassBundle,
    jobs: Vec<ChunkJobSpec>,
    end_serial: u64,
}

fn worker_tx() -> &'static mpsc::SyncSender<AsyncJob> {
    WORKER_TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<AsyncJob>(QUEUE_CAPACITY);
        std::thread::Builder::new()
            .name("metal-async-encode".into())
            .spawn(move || {
                #[cfg(target_os = "macos")]
                {
                    unsafe extern "C" {
                        fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
                    }
                    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
                    // SAFETY: sets QoS class on this dedicated Metal encode coordinator thread.
                    unsafe {
                        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                    }
                }
                let gate_opts = MTLResourceOptions::StorageModePrivate;
                let mut pool = EncodeWorkerPool::new(gate_opts);
                let mut single_ctx = EncodeContext::new(gate_opts);
                while let Ok(job) = rx.recv() {
                    run_async_job(job, &mut pool, &mut single_ctx);
                    let (lock, cv) = idle_sync();
                    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *pending = pending.saturating_sub(1);
                    ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
                    if *pending == 0 {
                        cv.notify_all();
                    }
                }
            })
            .expect("spawn metal-async-encode worker thread");
        tx
    })
}

fn run_async_job(
    mut job: AsyncJob,
    worker_pool: &mut EncodeWorkerPool,
    single_ctx: &mut EncodeContext,
) {
    let _pool = SubmitPool::push();
    let compute_storage = job.bundle.build_compute_storage();
    let passes = job.bundle.build_passes(&compute_storage);
    let plans = job.bundle.build_plans(&compute_storage);

    let shared = WorkerShared {
        dev: &job.shared.dev.0,
        gate_pso: job.shared.gate_pso.as_ref().map(|p| &*p.0),
        gates_pso: job.shared.gates_pso.as_ref().map(|p| &*p.0),
        default_depth: &job.shared.default_depth.0,
        set_on_queue: job.shared.set_on_queue,
        fence_on_barrier: job.shared.fence_on_barrier,
        narrow_mode: job.shared.narrow_mode,
        batch_gates: job.shared.batch_gates,
        concurrent: job.shared.concurrent,
        dedup: job.shared.dedup,
        rt_vrt1: job.shared.rt_vrt1.as_ref().map(|(h, idx)| (&*h.0, *idx)),
    };
    let queue_event = &*job.queue_event.0;
    let commit_queue = ReorderCommitQueue::<PendingChunkCommit>::new();
    let num_chunks = job.jobs.len();

    if num_chunks == 1 {
        single_ctx.reset_counters();
        let single_job = job.jobs.pop().expect("num_chunks == 1");
        let _ = encode_and_commit_chunk(
            &shared,
            single_ctx,
            job.queue_id,
            queue_event,
            &passes,
            &plans,
            single_job,
            &commit_queue,
        );
        single_ctx.retire_rings(job.end_serial);
    } else {
        let queue_event_ref = crate::encode_parallel::SendRef(queue_event);
        let passes_ref = crate::encode_parallel::SendRef(passes.as_slice());
        let plans_ref = crate::encode_parallel::SendRef(plans.as_slice());
        let last_job = job.jobs.pop().expect("num_chunks >= 2");
        worker_pool.with_scoped(num_chunks, |contexts, pool| {
            let (worker_ctxs, last_ctx_slice) = contexts.split_at_mut(num_chunks - 1);
            let last_ctx = &mut last_ctx_slice[0];
            let mut closures = Vec::with_capacity(num_chunks - 1);
            for (chunk_job, ctx) in job.jobs.into_iter().zip(worker_ctxs.iter_mut()) {
                let mut chunk_job = Some(chunk_job);
                let shared = &shared;
                let commit_queue = &commit_queue;
                let queue_id = job.queue_id;
                closures.push(move || {
                    if let Some(chunk_job) = chunk_job.take() {
                        let _pool = SubmitPool::push();
                        let _ = encode_and_commit_chunk(
                            shared,
                            ctx,
                            queue_id,
                            queue_event_ref.get(),
                            passes_ref.get(),
                            plans_ref.get(),
                            chunk_job,
                            commit_queue,
                        );
                    }
                });
            }
            pool.dispatch(closures, || {
                let _ = encode_and_commit_chunk(
                    &shared,
                    last_ctx,
                    job.queue_id,
                    queue_event,
                    &passes,
                    &plans,
                    last_job,
                    &commit_queue,
                );
            });
        });
        worker_pool.retire_all(job.end_serial);
    }

    {
        let flying = flights();
        update_min_in_flight(&flying, true);
    }
    ASYNC_COMMITTED_SERIAL.fetch_max(job.end_serial, AtomicOrdering::Release);
}

impl Metal {
    /// Attempts to hand off a Compute/Render/Blit submission to the dedicated off-lock Metal
    /// encode worker so encoding + `cb.commit()` overlap with the next submission's CPU `prep`.
    pub(super) fn try_submit_passes_async(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        guest: &mut Vec<guest::Pending>,
        per: usize,
        allow_guest: bool,
    ) -> Option<Result<(), SubmitFailure>> {
        if !enabled()
            || work.passes.is_empty()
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
        let rt_bind = if has_hw_rt_compute {
            Some(self.hw_rt_vrt1_bind_headers_only()?)
        } else {
            None
        };
        #[cfg(test)]
        if REFUSE_BLITS.with(|r| r.get() != 0) {
            return None;
        }

        // Decide whether to split into 2..=4 parallel chunks or encode as 1 chunk on the async worker.
        let max_workers =
            parallel_max_workers(work.passes.len(), per, self.passes_per_buffer.is_some());
        let allow_split = max_workers >= 2
            && (guest.is_empty()
                || (allow_guest
                    && work
                        .passes
                        .iter()
                        .map(|p| match p {
                            Pass::Compute(d) => d.len(),
                            Pass::Render(rp) => rp.draws.len(),
                            _ => 0,
                        })
                        .sum::<usize>()
                        >= 32));
        let chunks = if allow_split {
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
            crate::encode_parallel::plan_pass_chunks(&weights, max_workers)
        } else {
            vec![0..work.passes.len()]
        };
        let guest = std::mem::take(guest);
        Some(self.submit_passes_async_chunks(queue, work, guest, &chunks, rt_bind))
    }

    fn submit_passes_async_chunks(
        &self,
        queue: &Queue,
        work: &PassSubmission<'_, Self>,
        guest: Vec<guest::Pending>,
        chunks: &[Range<usize>],
        rt_bind: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize, [u64; crate::bvh_metal::VRT1_HEADER_COUNT])>,
    ) -> Result<(), SubmitFailure> {
        let _submitting = SubmittingGuard::enter();
        let num_chunks = chunks.len();
        // 1. Coordinator: commit dirty heap residency sets (drains async only if membership changed).
        let sets = self.commit_heaps_and_collect_sets(work.passes);

        // 2. Coordinator: pre-plan all compute passes.
        let batch_gates = compute_batch_gates();
        let concurrent = concurrent_compute();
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
                if !planned.active.is_empty() && barriers_enabled {
                    compute_dependencies::plan(self, &mut planned.active);
                }
                compute_plans.push(Some(planned));
            } else {
                compute_plans.push(None);
            }
        }

        // 3. Coordinator: allocate CBs, attach residency sets + HW-RT waits, encode guest, enqueue.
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
        let queue_id = Retained::as_ptr(&queue.0) as *const u8 as usize;
        let fence_on_barrier = fence_on_barrier();
        let set_on_queue = queue.1.get();
        if let Some((_, ring_idx, ref header_vas)) = rt_bind {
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
        for cb in &cbs {
            for set in &sets {
                cb.useResidencySet(set);
            }
            if rt_bind.is_some() {
                self.encode_hw_rt_build_wait(cb);
            }
        }

        let base_serial = SERIAL.fetch_add(num_chunks as u64, AtomicOrdering::AcqRel);
        let end_serial = base_serial + num_chunks as u64;
        let mut chunk0_pre_fence: Option<SendObj<dyn MTLFence>> = None;
        let mut chunk0_waits_encoded = false;
        if !guest.is_empty() {
            for (ev, raw) in initial_waits.drain(..) {
                cbs[0].encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev), raw);
            }
            if base_seq > 0 {
                cbs[0].encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.2), base_seq);
            }
            let guest_order =
                set_on_queue.then(|| Order::new(&self.dev, false).with_fence_pool(&queue.4));
            self.encode_guest(&cbs[0], guest_order.as_ref(), guest)
                .map_err(SubmitFailure::uncommitted)?;
            chunk0_pre_fence = guest_order
                .and_then(Order::take_guest_fence)
                .map(SendObj);
            chunk0_waits_encoded = true;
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
        queue.3.set(base_seq + num_chunks as u64);

        // 4. Snapshot owned passes + plans and hand off to dedicated async Metal encode worker.
        let bundle = OwnedPassBundle::capture(work.passes, &compute_plans);
        let gate_pso = self.gate_pipeline().ok().map(|p| SendObj(p.retain()));
        let gates_pso = self.gate_kernel(&self.gates, "gates").ok().map(|p| SendObj(p.retain()));
        let owned_shared = OwnedShared {
            dev: SendObj(self.dev.clone()),
            gate_pso,
            gates_pso,
            default_depth: SendObj(self.default_depth.clone()),
            set_on_queue,
            fence_on_barrier,
            narrow_mode,
            batch_gates,
            concurrent,
            dedup: encode_dedup(),
            rt_vrt1: rt_bind.map(|(h, idx, _)| (SendObj(h), idx)),
        };
        let wrap = |v: Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>| {
            v.into_iter().map(|(e, val)| (SendObj(e), val)).collect::<Vec<_>>()
        };
        let jobs: Vec<ChunkJobSpec> = cbs
            .into_iter()
            .enumerate()
            .map(|(idx, cb)| {
                let wait_seq = if idx == 0 {
                    if chunk0_waits_encoded { 0 } else { base_seq }
                } else {
                    base_seq + idx as u64
                };
                let waits = if idx == 0 { std::mem::take(&mut initial_waits) } else { Vec::new() };
                let signals = if idx + 1 == num_chunks { std::mem::take(&mut final_signals) } else { Vec::new() };
                let pre_fence = if idx == 0 { chunk0_pre_fence.take() } else { None };
                (
                    idx,
                    base_serial + idx as u64,
                    SendObj(cb),
                    chunks[idx].clone(),
                    wait_seq,
                    base_seq + idx as u64 + 1,
                    wrap(waits),
                    wrap(signals),
                    if idx + 1 == num_chunks { work.signals.len() } else { 0 },
                    pre_fence,
                )
            })
            .collect();

        {
            let (lock, _) = idle_sync();
            let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
            *pending += 1;
            ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
        }
        let tx = worker_tx();
        let send_res = tx.send(AsyncJob {
            shared: owned_shared,
            queue_id,
            queue_event: SendObj(queue.2.clone()),
            bundle,
            jobs,
            end_serial,
        });
        if send_res.is_err() {
            let (lock, cv) = idle_sync();
            let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
            *pending = pending.saturating_sub(1);
            ASYNC_PENDING.store(*pending, AtomicOrdering::Release);
            if *pending == 0 {
                cv.notify_all();
            }
            return Err(SubmitFailure::uncommitted("async encode worker stopped"));
        }
        self.committed.set(self.committed.get() + num_chunks as u64);

        match signal_error {
            Some(error) => Err(SubmitFailure {
                committed: true,
                refused: Vec::new(),
                error,
            }),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;

    #[test]
    fn async_encode_worker_clears_and_copies_texture_on_apple9() {
        let Some(m) = Metal::new().ok() else { return };
        let q = m.create_queue().unwrap();
        let f = m.create_fence(0).unwrap();
        let tex = m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let mut out = vec![0u8; 4 * 4 * 4];

        ASYNC_ENCODE_TEST.with(|c| c.set(Some(true)));
        let clear = Pass::Render(RenderPass {
            color: vec![ColorTarget {
                texture: &tex,
                clear: Some([0.0, 1.0, 0.0, 1.0]),
            }],
            depth: None,
            draws: Vec::new(),
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        });
        let res = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[clear],
                signals: &[(&f, 1)],
            },
        );
        ASYNC_ENCODE_TEST.with(|c| c.set(None));
        res.expect("async submit_passes");
        assert!(m.wait(&f, 1, 5_000), "async encode fence signaled");
        m.read_texture(&tex, 0, 0, &mut out, 16, 0);
        assert_eq!(&out[..4], &[0, 255, 0, 255], "async clear produced green pixels");
    }
}
