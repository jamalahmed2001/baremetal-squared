//! Own the ready Metal arguments and resource leases before submitting them from a worker.

use super::{RenderPipeline, Res, SealedHeaps, Texture, pass_heaps};
use crate::backend::{BarrierBefore, Dispatch, HeapAccess, HeapRange, RootArgs, RootTable};
use crate::metal::{Buffer, Fence, Metal, Pipeline, Queue};
use crate::packet_backing::{self, Lease};
use crate::resources::*;
use baremetal_core::fast_hash::{FxHashMap, HashMap as FastMap};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLSamplerState};
use std::cell::Cell;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

mod root_tables;

type Capture<T> = Result<T, &'static str>;
type BufferLocation = (usize, usize);
/// `(offset, len)` inside a packet-wide flat arena (`root_slab`, `table_slab`, `range_slab`, `res_slab`).
type SlabSpan = (u32, u32);
/// `(root_bytes_span, root_tables_span)` in `Objects`.
type RootSpan = (SlabSpan, SlabSpan);

#[inline]
fn slab_slice<T>(slab: &[T], (off, len): SlabSpan) -> &[T] {
    let start = off as usize;
    &slab[start..start + len as usize]
}

#[inline]
fn slab_slice_mut<T>(slab: &mut [T], (off, len): SlabSpan) -> &mut [T] {
    let start = off as usize;
    &mut slab[start..start + len as usize]
}

thread_local! {
    /// Reusable `RootArgs` byte buffers on the background encode worker so unpacking `root_slab`
    /// allocates zero per-command `Vec<u8>`s in steady state.
    static WORKER_ROOT_POOL: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn unpack_root(slab: &[u8], span: SlabSpan, pool: &mut Vec<Vec<u8>>) -> RootArgs {
    let mut buf = pool.pop().unwrap_or_default();
    buf.clear();
    buf.extend_from_slice(slab_slice(slab, span));
    RootArgs::from_bytes(buf)
}

#[inline]
fn recycle_root(mut root: RootArgs, pool: &mut Vec<Vec<u8>>) {
    if pool.len() < 1024 && root.0.capacity() > 0 && root.0.capacity() <= 4096 {
        root.0.clear();
        pool.push(root.0);
    }
}

/// A ready packet owns its commands, descriptor generations, and references to Metal objects.
pub struct OwnedPassPacket {
    objects: Objects,
    passes: Vec<OwnedPass>,
    heaps: Vec<Vec<SealedHeaps>>,
    backing: FxHashMap<usize, Lease>,
    waits: Vec<(Fence, u64)>,
    signals: Vec<(Fence, u64)>,
}

// SAFETY: The packet is transferred exclusively. Its Metal objects are retained, its wrapper
// caches are independent, and the shared fence epoch state is protected by its mutex.
// Captured Metal objects and any required native pool pins cover every backing allocation.
unsafe impl Send for OwnedPassPacket {}

impl OwnedPassPacket {
    pub fn capture(
        work: &PassSubmission<'_, Metal>,
        heaps: Vec<Vec<SealedHeaps>>,
    ) -> Capture<Self> {
        let slices: Vec<_> = heaps.iter().map(Vec::as_slice).collect();
        pass_heaps::validate_generations(work.passes, &slices)
            .map_err(|_| "invalid ready descriptor generations")?;
        let annotated = |root: &RootArgs| root.has_tables();
        if work.passes.iter().any(|pass| match pass {
            Pass::Compute(commands) => commands.iter().any(|command| annotated(&command.root)),
            Pass::Render(render) => render.draws.iter().any(|draw| {
                annotated(&draw.root)
                    || draw.fragment_root.as_ref().is_some_and(annotated)
                    || draw.object_root.as_ref().is_some_and(annotated)
            }),
            _ => false,
        }) {
            return Err("mutable root tables need a ready Metal submission");
        }
        Self::capture_ready(work, heaps, FxHashMap::default())
    }

    pub(super) fn capture_ready(
        work: &PassSubmission<'_, Metal>,
        heaps: Vec<Vec<SealedHeaps>>,
        backing: FxHashMap<usize, Lease>,
    ) -> Capture<Self> {
        Self::capture_ready_with_metal(None, work, heaps, backing)
    }

    pub(super) fn capture_ready_with_metal(
        metal: Option<&Metal>,
        work: &PassSubmission<'_, Metal>,
        heaps: Vec<Vec<SealedHeaps>>,
        backing: FxHashMap<usize, Lease>,
    ) -> Capture<Self> {
        let mut capture = Graph {
            backing,
            root_slab: Vec::with_capacity(16 * 1024),
            range_slab: Vec::with_capacity(256),
            res_slab: Vec::with_capacity(64),
            ..Graph::default()
        };
        let passes = work
            .passes
            .iter()
            .map(|pass| capture.pass(metal, pass))
            .collect::<Capture<_>>()?;
        let fences = |fences: &[(&Fence, u64)]| {
            fences
                .iter()
                .map(|&(fence, value)| (fence.clone(), value))
                .collect()
        };
        let backing = std::mem::take(&mut capture.backing);
        Ok(Self {
            objects: capture.into(),
            passes,
            heaps,
            backing,
            waits: fences(work.waits),
            signals: fences(work.signals),
        })
    }

    pub(super) fn has_passes(&self) -> bool {
        !self.passes.is_empty()
    }

    pub(super) fn compare_ready(&self, work: &PassSubmission<'_, Metal>) -> (u64, u64) {
        let mut compared = 1 + self.waits.len() as u64 + self.signals.len() as u64;
        let mut differences = u64::from(
            self.passes.len() != work.passes.len()
                || self.waits.len() != work.waits.len()
                || self.signals.len() != work.signals.len()
                || self
                    .waits
                    .iter()
                    .zip(work.waits)
                    .chain(self.signals.iter().zip(work.signals))
                    .any(|((a, av), (b, bv))| !a.same_timeline(b) || av != bv),
        );
        let backing_matches = |buffer: &Buffer| {
            buffer.packet_owned
                || self
                    .backing
                    .contains_key(&packet_backing::allocation_id(&buffer.buf))
        };
        let root_matches = |(bytes, tables): RootSpan, root: &RootArgs| {
            tables.1 == 0
                && !root.has_tables()
                && slab_slice(&self.objects.root_slab, bytes) == root.0.as_slice()
        };
        let opt_root_matches = |span: Option<RootSpan>, root: &Option<RootArgs>| match (span, root) {
            (None, None) => true,
            (Some(s), Some(r)) => root_matches(s, r),
            _ => false,
        };
        let args_match =
            |args: &Arguments, root: &RootArgs, buffers: &[&Buffer], access: HeapAccess<'_>| {
                let res_ids = slab_slice(&self.objects.res_slab, args.resources);
                let ranges = slab_slice(&self.objects.range_slab, args.access.ranges);
                root_matches(args.root, root)
                    && res_ids.len() == buffers.len()
                    && res_ids.iter().zip(buffers).all(|(&id, buffer)| {
                        let owned = &self.objects.buffers[id];
                        Retained::as_ptr(&owned.buf) == Retained::as_ptr(&buffer.buf)
                            && owned.base == buffer.base
                            && backing_matches(buffer)
                    })
                    && args.access.all_stages == access.all_stages
                    && args.access.all_writes == access.all_writes
                    && ranges == access.ranges
            };
        let same_texture = |id: usize, texture: &Texture| {
            Retained::as_ptr(&self.objects.textures[id].tex) == Retained::as_ptr(&texture.tex)
        };
        let same_transfer_texture = |id, texture: &Texture| {
            same_texture(id, texture)
                && super::ready_packet::texture_buffer(texture.tex.clone()).is_none_or(|backing| {
                    self.backing
                        .contains_key(&packet_backing::allocation_id(&backing))
                })
        };
        let same_buffer = |location, (buffer, address): (&Buffer, *const u8)| {
            let (owned, owned_address) = self.objects.buffer(location);
            Retained::as_ptr(&owned.buf) == Retained::as_ptr(&buffer.buf)
                && owned_address == address
                && backing_matches(buffer)
        };
        for (ready, current) in self.passes.iter().zip(work.passes) {
            compared += 1;
            let same = match (ready, current) {
                (OwnedPass::Compute(ready), Pass::Compute(current)) => {
                    compared += current.len() as u64;
                    ready.len() == current.len()
                        && ready.iter().zip(*current).all(|(a, b)| {
                            args_match(&a.arguments, &b.root, &b.resources, b.heap_access)
                                && Retained::as_ptr(&self.objects.compute[a.pipeline].0)
                                    == Retained::as_ptr(&b.pipeline.0)
                                && a.groups == b.groups
                                && a.threads_per_group == b.threads_per_group
                                && a.barrier_before == b.barrier_before
                        })
                }
                (OwnedPass::Render(ready), Pass::Render(current)) => {
                    compared += current.draws.len() as u64;
                    ready.barrier_before == current.barrier_before
                        && ready.color.len() == current.color.len()
                        && ready
                            .color
                            .iter()
                            .zip(&current.color)
                            .all(|(&(id, clear), target)| {
                                same_texture(id, target.texture)
                                    && clear.map(|c| c.map(f64::to_bits))
                                        == target.clear.map(|c| c.map(f64::to_bits))
                            })
                        && ready.depth.map(|(id, clear, stencil)| {
                            (
                                Retained::as_ptr(&self.objects.textures[id].tex),
                                clear.map(f32::to_bits),
                                stencil,
                            )
                        }) == current.depth.as_ref().map(|d| {
                            (
                                Retained::as_ptr(&d.texture.tex),
                                d.clear.map(f32::to_bits),
                                d.clear_stencil,
                            )
                        })
                        && ready.draws.len() == current.draws.len()
                        && ready.draws.iter().zip(&current.draws).all(|(a, b)| {
                            args_match(&a.arguments, &b.root, &b.resources, b.heap_access)
                                && opt_root_matches(a.fragment_root, &b.fragment_root)
                                && opt_root_matches(a.object_root, &b.object_root)
                                && Retained::as_ptr(&self.objects.render[a.pipeline].pso)
                                    == Retained::as_ptr(&b.pipeline.pso)
                                && a.vertex_buffers.len() == b.vertex_buffers.len()
                                && a.vertex_buffers.iter().zip(&b.vertex_buffers).all(
                                    |(&(slot, at), &(expected_slot, buffer, address))| {
                                        let (owned, ptr) = self.objects.buffer(at);
                                        slot == expected_slot
                                            && ptr == address
                                            && backing_matches(buffer)
                                            && Retained::as_ptr(&owned.buf)
                                                == Retained::as_ptr(&buffer.buf)
                                    },
                                )
                                && a.index_buffer.map(|at| {
                                    let (buffer, ptr) = self.objects.buffer(at);
                                    (Retained::as_ptr(&buffer.buf), ptr)
                                }) == b
                                    .index_buffer
                                    .map(|(buffer, ptr)| (Retained::as_ptr(&buffer.buf), ptr))
                                && b.index_buffer
                                    .is_none_or(|(buffer, _)| backing_matches(buffer))
                        })
                }
                (
                    OwnedPass::Clear {
                        target,
                        color,
                        rects,
                    },
                    Pass::ClearColorRects {
                        target: texture,
                        color: value,
                        rects: expected,
                    },
                ) => {
                    same_texture(*target, texture)
                        && color.map(f64::to_bits) == value.map(f64::to_bits)
                        && rects.len() == expected.len()
                        && rects.iter().zip(*expected).all(|(a, b)| {
                            [a.left, a.top, a.right, a.bottom] == [b.left, b.top, b.right, b.bottom]
                        })
                }
                (OwnedPass::Blit(ready), Pass::Blit(current)) => {
                    compared += current.len() as u64;
                    ready.len() == current.len()
                        && ready.iter().zip(current).all(|(a, b)| match (a, b) {
                            (
                                OwnedBlit::Copy { src, dst, len },
                                BlitOp::Copy {
                                    src: s,
                                    dst: d,
                                    len: n,
                                },
                            ) => same_buffer(*src, *s) && same_buffer(*dst, *d) && len == n,
                            (
                                OwnedBlit::CopyBufferToTexture {
                                    src,
                                    dst,
                                    len,
                                    row_pitch,
                                    slice_pitch,
                                    size,
                                    dst_mip,
                                    dst_slice,
                                    dst_origin,
                                },
                                BlitOp::CopyBufferToTexture {
                                    src: s,
                                    dst: d,
                                    len: n,
                                    row_pitch: row,
                                    slice_pitch: slice,
                                    size: dims,
                                    dst_mip: mip,
                                    dst_slice: layer,
                                    dst_origin: origin,
                                },
                            ) => {
                                same_buffer(*src, *s)
                                    && same_transfer_texture(*dst, d)
                                    && (
                                        len,
                                        row_pitch,
                                        slice_pitch,
                                        size,
                                        dst_mip,
                                        dst_slice,
                                        dst_origin,
                                    ) == (n, row, slice, dims, mip, layer, origin)
                            }
                            (
                                OwnedBlit::CopyTextureToBuffer {
                                    src,
                                    dst,
                                    len,
                                    row_pitch,
                                    slice_pitch,
                                    size,
                                    src_mip,
                                    src_slice,
                                    src_origin,
                                },
                                BlitOp::CopyTextureToBuffer {
                                    src: s,
                                    dst: d,
                                    len: n,
                                    row_pitch: row,
                                    slice_pitch: slice,
                                    size: dims,
                                    src_mip: mip,
                                    src_slice: layer,
                                    src_origin: origin,
                                },
                            ) => {
                                same_transfer_texture(*src, s)
                                    && same_buffer(*dst, *d)
                                    && (
                                        len,
                                        row_pitch,
                                        slice_pitch,
                                        size,
                                        src_mip,
                                        src_slice,
                                        src_origin,
                                    ) == (n, row, slice, dims, mip, layer, origin)
                            }
                            (
                                OwnedBlit::CopyTexture {
                                    src,
                                    src_mip,
                                    src_slice,
                                    src_origin,
                                    size,
                                    dst,
                                    dst_mip,
                                    dst_slice,
                                    dst_origin,
                                },
                                BlitOp::CopyTexture {
                                    src: s,
                                    src_mip: sm,
                                    src_slice: ss,
                                    src_origin: so,
                                    size: n,
                                    dst: d,
                                    dst_mip: dm,
                                    dst_slice: ds,
                                    dst_origin: do_,
                                },
                            ) => {
                                same_transfer_texture(*src, s)
                                    && same_transfer_texture(*dst, d)
                                    && (
                                        src_mip, src_slice, src_origin, size, dst_mip, dst_slice,
                                        dst_origin,
                                    ) == (sm, ss, so, n, dm, ds, do_)
                            }
                            (
                                OwnedBlit::Fill { dst, len, value },
                                BlitOp::Fill {
                                    dst: d,
                                    len: n,
                                    value: v,
                                },
                            ) => same_buffer(*dst, *d) && (len, value) == (n, v),
                            (
                                OwnedBlit::CopyDepthPlane {
                                    texture,
                                    mip,
                                    stencil,
                                    to_texture,
                                    color,
                                    size,
                                    row_pitch,
                                },
                                BlitOp::CopyDepthPlane {
                                    texture: t,
                                    mip: m,
                                    stencil: s,
                                    to_texture: to,
                                    color: c,
                                    size: sz,
                                    row_pitch: row,
                                },
                            ) => {
                                same_transfer_texture(*texture, t)
                                    && same_transfer_texture(*color, c)
                                    && (mip, stencil, to_texture, size, row_pitch)
                                        == (m, s, to, sz, row)
                            }
                            _ => false,
                        })
                }
                _ => false,
            };
            differences += u64::from(!same);
        }
        (compared, differences)
    }

    /// The caller holds the queue's ordered admission through submission.
    pub fn submit(self, metal: &Metal, queue: &Queue) -> Result<(), SubmitFailure> {
        let _ordered = super::encode_worker::ordered();
        let uploads = self
            .has_passes()
            .then(|| metal.capture_upload_prefix())
            .flatten();
        self.submit_on_worker(metal, queue, Vec::new(), uploads)
    }

    pub(super) fn submit_on_worker(
        self,
        metal: &Metal,
        queue: &Queue,
        guest_pending: Vec<super::guest::Pending>,
        uploads: Option<crate::texture_upload::UploadPrefix>,
    ) -> Result<(), SubmitFailure> {
        let objects = &self.objects;
        let mut root_pool = WORKER_ROOT_POOL.with(|p| std::mem::take(&mut *p.borrow_mut()));
        let mut computed: Vec<Vec<Dispatch<'_, Metal>>> = self
            .passes
            .iter()
            .map(|pass| match pass {
                OwnedPass::Compute(commands) => {
                    let mut cmds = Vec::with_capacity(commands.len());
                    cmds.extend(
                        commands
                            .iter()
                            .map(|d| d.dispatch(objects, &mut root_pool)),
                    );
                    cmds
                }
                _ => Vec::new(),
            })
            .collect();
        let ambient: Vec<_> = self
            .passes
            .iter()
            .map(|pass| match pass {
                OwnedPass::Ambient(ambient) => Some(AmbientPass {
                    stage: ambient.stage,
                    image: Rc::new(objects.textures[ambient.image].snapshot()),
                    depth: ambient
                        .depth
                        .map(|i| Rc::new(objects.textures[i].snapshot())),
                    constants: ambient.constants,
                    gather: ambient.gather,
                }),
                _ => None,
            })
            .collect();
        let mut renders: Vec<Option<RenderPass<'_, Metal>>> = self
            .passes
            .iter()
            .map(|pass| match pass {
                OwnedPass::Render(render) => Some(render.pass(objects, &mut root_pool)),
                _ => None,
            })
            .collect();
        let mut passes: Vec<_> = self
            .passes
            .iter()
            .enumerate()
            .map(|(i, pass)| match pass {
                OwnedPass::Compute(_) => Pass::Compute(&computed[i]),
                OwnedPass::Render(_) => Pass::Render(renders[i].take().expect("owned render pass")),
                OwnedPass::Blit(ops) => {
                    Pass::Blit(ops.iter().map(|op| op.borrow(objects)).collect())
                }
                OwnedPass::Ambient(_) => {
                    Pass::Ambient(ambient[i].as_ref().expect("owned ambient pass"))
                }
                OwnedPass::Clear {
                    target,
                    color,
                    rects,
                } => Pass::ClearColorRects {
                    target: &objects.textures[*target],
                    color: *color,
                    rects,
                },
            })
            .collect();
        let waits: Vec<_> = self
            .waits
            .iter()
            .map(|(fence, value)| (fence, *value))
            .collect();
        let signals: Vec<_> = self
            .signals
            .iter()
            .map(|(fence, value)| (fence, *value))
            .collect();
        let heaps: Vec<_> = self.heaps.iter().map(Vec::as_slice).collect();
        let keep = Arc::new(objects.gpu_lease(self.backing.into_values().collect()));
        let res = metal.submit_passes_inner::<true>(
            queue,
            &PassSubmission {
                waits: &waits,
                passes: &passes,
                signals: &signals,
            },
            &heaps,
            Some(&keep),
            guest_pending,
            uploads,
        );
        for pass in passes.drain(..) {
            if let Pass::Render(rp) = pass {
                for d in rp.draws {
                    recycle_root(d.root, &mut root_pool);
                    if let Some(r) = d.fragment_root {
                        recycle_root(r, &mut root_pool);
                    }
                    if let Some(r) = d.object_root {
                        recycle_root(r, &mut root_pool);
                    }
                }
            }
        }
        for cmds in computed.drain(..) {
            for d in cmds {
                recycle_root(d.root, &mut root_pool);
            }
        }
        WORKER_ROOT_POOL.with(|p| *p.borrow_mut() = root_pool);
        res
    }
}

struct Store<T> {
    ids: FastMap<usize, usize>,
    objects: Vec<T>,
}

impl<T> Default for Store<T> {
    fn default() -> Self {
        Self {
            ids: FastMap::default(),
            objects: Vec::new(),
        }
    }
}

impl<T> Store<T> {
    fn retain(&mut self, object: &T, snapshot: impl FnOnce() -> T) -> usize {
        *self
            .ids
            .entry(std::ptr::from_ref(object) as usize)
            .or_insert_with(|| {
                let index = self.objects.len();
                self.objects.push(snapshot());
                index
            })
    }
}

#[derive(Default)]
struct Graph {
    buffers: Store<Buffer>,
    textures: Store<Texture>,
    compute: Store<Pipeline>,
    render: Store<RenderPipeline>,
    backing: FxHashMap<usize, Lease>,
    root_slab: Vec<u8>,
    table_slab: Vec<RootTable>,
    range_slab: Vec<HeapRange>,
    res_slab: Vec<usize>,
}

struct Objects {
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    compute: Vec<Pipeline>,
    render: Vec<RenderPipeline>,
    root_slab: Vec<u8>,
    table_slab: Vec<RootTable>,
    range_slab: Vec<HeapRange>,
    res_slab: Vec<usize>,
}

pub(super) struct GpuLease {
    _resources: Vec<Res>,
    _samplers: Vec<Retained<ProtocolObject<dyn MTLSamplerState>>>,
    _backing: Vec<Lease>,
}

// SAFETY: The lease only keeps retained Metal objects and thread-safe pool pins alive.
unsafe impl Send for GpuLease {}
unsafe impl Sync for GpuLease {}

impl GpuLease {
    pub(super) fn keep(self: &Arc<Self>, command: &ProtocolObject<dyn MTLCommandBuffer>) {
        let lease = Mutex::new(Some(self.clone()));
        let completed =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                objc2::rc::autoreleasepool(|_| {
                    let retired = lease.lock().unwrap_or_else(|e| e.into_inner()).take();
                    drop(retired);
                });
            });
        // SAFETY: Metal retains the block. The lease can drop after GPU use or buffer abandonment.
        unsafe { command.addCompletedHandler(&*completed as *const _ as *mut _) };
    }
}

impl From<Graph> for Objects {
    fn from(graph: Graph) -> Self {
        Self {
            buffers: graph.buffers.objects,
            textures: graph.textures.objects,
            compute: graph.compute.objects,
            render: graph.render.objects,
            root_slab: graph.root_slab,
            table_slab: graph.table_slab,
            range_slab: graph.range_slab,
            res_slab: graph.res_slab,
        }
    }
}

impl Objects {
    fn buffer(&self, (index, offset): BufferLocation) -> (&Buffer, *const u8) {
        let buffer = &self.buffers[index];
        (buffer, buffer.base.wrapping_add(offset))
    }

    fn gpu_lease(&self, backing: Vec<Lease>) -> GpuLease {
        let mut resources: Vec<Res> = self
            .buffers
            .iter()
            .map(|b| ProtocolObject::from_ref(&*b.buf).retain())
            .chain(
                self.textures
                    .iter()
                    .map(|t| ProtocolObject::from_ref(&*t.tex).retain()),
            )
            .collect();
        let mut samplers = Vec::new();
        for table in
            self.compute
                .iter()
                .filter_map(|p| p.1.as_ref())
                .chain(self.render.iter().flat_map(|p| {
                    [&p.object_static, &p.vs_static, &p.ps_static]
                        .into_iter()
                        .flatten()
                }))
        {
            resources.push(ProtocolObject::from_ref(&*table.table).retain());
            samplers.extend(table._samplers.iter().cloned());
        }
        GpuLease {
            _resources: resources,
            _samplers: samplers,
            _backing: backing,
        }
    }
}

impl Texture {
    fn snapshot(&self) -> Self {
        Self {
            tex: self.tex.clone(),
            staged_upload: self.staged_upload,
            format: self.format,
            target_layers: self.target_layers,
            present_view: Default::default(),
            views: Default::default(),
            lazy_usage: Cell::new(self.lazy_usage.get()),
            // Snapshots must not re-enter the depth-twin pool (the live texture still owns it).
            twin_pool: None,
        }
    }
}

pub(super) fn snapshot_buffer(buffer: &Buffer) -> Buffer {
    Buffer {
        buf: buffer.buf.clone(),
        base: buffer.base,
        pool: false,
        packet_owned: true,
        root_table: buffer.root_table,
        _compute_pool_range: None,
        gpu: buffer.gpu.clone(),
        resident: Default::default(),
        views: Default::default(),
    }
}

impl Graph {
    fn buffer(&mut self, buffer: &Buffer) -> Capture<usize> {
        if !buffer.packet_owned
            && !self
                .backing
                .contains_key(&packet_backing::allocation_id(&buffer.buf))
        {
            return Err("Metal buffer requires an external backing lease");
        }
        Ok(self.buffers.retain(buffer, || snapshot_buffer(buffer)))
    }

    fn location(&mut self, buffer: &Buffer, address: *const u8) -> Capture<BufferLocation> {
        let offset = (address as usize)
            .checked_sub(buffer.base as usize)
            .filter(|&offset| offset <= buffer.buf.length())
            .ok_or("buffer location lies outside its allocation")?;
        Ok((self.buffer(buffer)?, offset))
    }

    fn texture(&mut self, texture: &Texture) -> usize {
        self.textures.retain(texture, || texture.snapshot())
    }
}

struct Access {
    all_stages: u8,
    all_writes: bool,
    ranges_complete: bool,
    guest_descriptors: bool,
    buffer_only: bool,
    writes_textures: bool,
    has_root_buffers: bool,
    ranges: SlabSpan,
}

impl Access {
    fn borrow<'a>(&self, slab: &'a [HeapRange]) -> HeapAccess<'a> {
        HeapAccess {
            all_stages: self.all_stages,
            all_writes: self.all_writes,
            ranges: slab_slice(slab, self.ranges),
            ranges_complete: self.ranges_complete,
            guest_descriptors: self.guest_descriptors,
            buffer_only: self.buffer_only,
            writes_textures: self.writes_textures,
            has_root_buffers: self.has_root_buffers,
        }
    }
}

struct Arguments {
    root: RootSpan,
    resources: SlabSpan,
    access: Access,
    indirect: Option<BufferLocation>,
    count: Option<(BufferLocation, u32)>,
}

impl Graph {
    #[inline]
    fn push_root(&mut self, root: &RootArgs) -> RootSpan {
        let off = self.root_slab.len() as u32;
        self.root_slab.extend_from_slice(&root.0);
        let bytes = (off, root.0.len() as u32);
        let tables = if root.has_tables() {
            let mut copy = root.clone();
            let list = copy.take_tables();
            let toff = self.table_slab.len() as u32;
            let tlen = list.len() as u32;
            self.table_slab.extend(list);
            (toff, tlen)
        } else {
            (0, 0)
        };
        (bytes, tables)
    }

    #[inline]
    fn push_ranges(&mut self, ranges: &[HeapRange]) -> SlabSpan {
        let off = self.range_slab.len() as u32;
        self.range_slab.extend_from_slice(ranges);
        (off, ranges.len() as u32)
    }

    fn arguments(
        &mut self,
        root: &RootArgs,
        resources: &[&Buffer],
        access: HeapAccess<'_>,
        indirect: Option<(&Buffer, *const u8)>,
        count: Option<(&Buffer, *const u8, u32)>,
    ) -> Capture<Arguments> {
        let root_span = self.push_root(root);
        let res_off = self.res_slab.len() as u32;
        for buffer in resources {
            let id = self.buffer(buffer)?;
            self.res_slab.push(id);
        }
        let res_span = (res_off, resources.len() as u32);
        let range_span = self.push_ranges(access.ranges);
        Ok(Arguments {
            root: root_span,
            resources: res_span,
            access: Access {
                all_stages: access.all_stages,
                all_writes: access.all_writes,
                ranges_complete: access.ranges_complete,
                guest_descriptors: access.guest_descriptors,
                buffer_only: access.buffer_only,
                writes_textures: access.writes_textures,
                has_root_buffers: access.has_root_buffers,
                ranges: range_span,
            },
            indirect: indirect
                .map(|(buffer, address)| self.location(buffer, address))
                .transpose()?,
            count: count
                .map(|(buffer, address, index)| {
                    self.location(buffer, address).map(|at| (at, index))
                })
                .transpose()?,
        })
    }
}

impl Arguments {
    fn resources<'a>(&self, objects: &'a Objects) -> Vec<&'a Buffer> {
        if self.resources.1 == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.resources.1 as usize);
        out.extend(
            slab_slice(&objects.res_slab, self.resources)
                .iter()
                .map(|&index| &objects.buffers[index]),
        );
        out
    }

    fn indirect<'a>(&self, objects: &'a Objects) -> Option<(&'a Buffer, *const u8)> {
        self.indirect.map(|at| objects.buffer(at))
    }

    fn count<'a>(&self, objects: &'a Objects) -> Option<(&'a Buffer, *const u8, u32)> {
        self.count.map(|(at, index)| {
            let (buffer, address) = objects.buffer(at);
            (buffer, address, index)
        })
    }
}

struct OwnedDispatch {
    pipeline: usize,
    arguments: Arguments,
    groups: [usize; 3],
    threads_per_group: [usize; 3],
    barrier_before: BarrierBefore,
}

impl OwnedDispatch {
    fn dispatch<'a>(&'a self, objects: &'a Objects, pool: &mut Vec<Vec<u8>>) -> Dispatch<'a, Metal> {
        let args = &self.arguments;
        Dispatch {
            pipeline: &objects.compute[self.pipeline],
            root: unpack_root(&objects.root_slab, args.root.0, pool),
            resources: args.resources(objects),
            heaps: Default::default(),
            heap_access: args.access.borrow(&objects.range_slab),
            root_heap_views: None,
            groups: self.groups,
            threads_per_group: self.threads_per_group,
            indirect: args.indirect(objects),
            count: args.count(objects),
            barrier_before: self.barrier_before,
        }
    }
}

struct OwnedDraw {
    pipeline: usize,
    topology: Topology,
    state: DrawState,
    arguments: Arguments,
    fragment_root: Option<RootSpan>,
    object_root: Option<RootSpan>,
    vertex_buffers: Vec<(usize, BufferLocation)>,
    index_buffer: Option<BufferLocation>,
    call: DrawCall,
}

impl OwnedDraw {
    fn draw<'a>(&'a self, objects: &'a Objects, pool: &mut Vec<Vec<u8>>) -> Draw<'a, Metal> {
        let args = &self.arguments;
        let mut vertex_buffers = Vec::with_capacity(self.vertex_buffers.len());
        vertex_buffers.extend(self.vertex_buffers.iter().map(|&(slot, at)| {
            let (buffer, address) = objects.buffer(at);
            (slot, buffer, address)
        }));
        Draw {
            pipeline: &objects.render[self.pipeline],
            topology: self.topology,
            state: self.state,
            root: unpack_root(&objects.root_slab, args.root.0, pool),
            fragment_root: self
                .fragment_root
                .map(|s| unpack_root(&objects.root_slab, s.0, pool)),
            object_root: self
                .object_root
                .map(|s| unpack_root(&objects.root_slab, s.0, pool)),
            heaps: Default::default(),
            heap_access: args.access.borrow(&objects.range_slab),
            resources: args.resources(objects),
            vertex_buffers,
            index_buffer: self.index_buffer.map(|at| objects.buffer(at)),
            call: self.call,
            indirect: args.indirect(objects),
            count: args.count(objects),
        }
    }
}

struct OwnedRender {
    color: Vec<(usize, Option<[f64; 4]>)>,
    depth: Option<(usize, Option<f32>, Option<u8>)>,
    draws: Vec<OwnedDraw>,
    barrier_before: bool,
}

impl OwnedRender {
    fn pass<'a>(&'a self, objects: &'a Objects, pool: &mut Vec<Vec<u8>>) -> RenderPass<'a, Metal> {
        let mut color = Vec::with_capacity(self.color.len());
        color.extend(self.color.iter().map(|&(texture, clear)| ColorTarget {
            texture: &objects.textures[texture],
            clear,
        }));
        let mut draws = Vec::with_capacity(self.draws.len());
        draws.extend(self.draws.iter().map(|draw| draw.draw(objects, pool)));
        RenderPass {
            color,
            depth: self
                .depth
                .map(|(texture, clear, clear_stencil)| DepthTarget {
                    texture: &objects.textures[texture],
                    clear,
                    clear_stencil,
                }),
            draws,
            barrier_before: self.barrier_before,
        }
    }
}

enum OwnedPass {
    Compute(Vec<OwnedDispatch>),
    Ambient(AmbientPass<usize>),
    Render(OwnedRender),
    Blit(Vec<OwnedBlit>),
    Clear {
        target: usize,
        color: [f64; 4],
        rects: Vec<ClearRect>,
    },
}

impl Graph {
    fn pass(&mut self, metal: Option<&Metal>, pass: &Pass<'_, Metal>) -> Capture<OwnedPass> {
        Ok(match pass {
            Pass::Compute(dispatches) => {
                // Elide proven-independent title compute barriers on the calling thread while
                // `d.heaps.resource` and `guest` descriptor state are live (`GUEST_DESCRIPTORS=1`).
                let mut elided: Option<Vec<BarrierBefore>> = None;
                if let Some(metal) = metal
                    && dispatches.len() > 1
                    && dispatches
                        .iter()
                        .skip(1)
                        .any(|d| d.barrier_before == BarrierBefore::Title)
                {
                    let mut active_indices = Vec::with_capacity(dispatches.len());
                    let mut active = Vec::with_capacity(dispatches.len());
                    for (idx, d) in dispatches.iter().enumerate() {
                        if d.indirect.is_some() || !d.groups.contains(&0) {
                            active_indices.push(idx);
                            active.push((d, d.barrier_before));
                        }
                    }
                    if active.len() > 1 {
                        super::compute_dependencies::plan::<false>(
                            metal,
                            &mut active,
                            dispatches,
                            &[],
                        );
                        let mut out: Vec<BarrierBefore> =
                            dispatches.iter().map(|d| d.barrier_before).collect();
                        for (idx, &(_, barrier)) in active_indices.iter().zip(&active) {
                            out[*idx] = barrier;
                        }
                        elided = Some(out);
                    }
                }
                OwnedPass::Compute(
                    dispatches
                        .iter()
                        .enumerate()
                        .map(|(i, d)| {
                            Ok(OwnedDispatch {
                                pipeline: self.compute.retain(d.pipeline, || d.pipeline.clone()),
                                arguments: self.arguments(
                                    &d.root,
                                    &d.resources,
                                    d.heap_access,
                                    d.indirect,
                                    d.count,
                                )?,
                                groups: d.groups,
                                threads_per_group: d.threads_per_group,
                                barrier_before: elided
                                    .as_ref()
                                    .map_or(d.barrier_before, |v| v[i]),
                            })
                        })
                        .collect::<Capture<_>>()?,
                )
            }
            Pass::Render(pass) => OwnedPass::Render(OwnedRender {
                color: pass
                    .color
                    .iter()
                    .map(|color| (self.texture(color.texture), color.clear))
                    .collect(),
                depth: pass.depth.as_ref().map(|depth| {
                    (
                        self.texture(depth.texture),
                        depth.clear,
                        depth.clear_stencil,
                    )
                }),
                draws: pass
                    .draws
                    .iter()
                    .map(|d| {
                        Ok(OwnedDraw {
                            pipeline: self.render.retain(d.pipeline, || d.pipeline.clone()),
                            topology: d.topology,
                            state: d.state,
                            arguments: self.arguments(
                                &d.root,
                                &d.resources,
                                d.heap_access,
                                d.indirect,
                                d.count,
                            )?,
                            fragment_root: d.fragment_root.as_ref().map(|r| self.push_root(r)),
                            object_root: d.object_root.as_ref().map(|r| self.push_root(r)),
                            vertex_buffers: d
                                .vertex_buffers
                                .iter()
                                .map(|&(slot, buffer, address)| {
                                    self.location(buffer, address).map(|at| (slot, at))
                                })
                                .collect::<Capture<_>>()?,
                            index_buffer: d
                                .index_buffer
                                .map(|(buffer, address)| self.location(buffer, address))
                                .transpose()?,
                            call: d.call,
                        })
                    })
                    .collect::<Capture<_>>()?,
                barrier_before: pass.barrier_before,
            }),
            Pass::Upscale(_) => return Err("MetalFX stays on the ordered backend"),
            Pass::Ambient(ambient) => OwnedPass::Ambient(AmbientPass {
                stage: ambient.stage,
                image: self.texture(&ambient.image),
                depth: ambient.depth.as_ref().map(|depth| self.texture(depth)),
                constants: ambient.constants,
                gather: ambient.gather,
            }),
            Pass::Blit(ops) => OwnedPass::Blit(
                ops.iter()
                    .map(|op| OwnedBlit::capture(op, self))
                    .collect::<Capture<_>>()?,
            ),
            Pass::ClearColorRects {
                target,
                color,
                rects,
            } => OwnedPass::Clear {
                target: self.texture(target),
                color: *color,
                rects: rects.to_vec(),
            },
        })
    }
}

enum OwnedBlit {
    Copy {
        src: BufferLocation,
        dst: BufferLocation,
        len: usize,
    },
    Fill {
        dst: BufferLocation,
        len: usize,
        value: u8,
    },
    CopyTexture {
        src: usize,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: usize,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyBufferToTexture {
        src: BufferLocation,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: usize,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyTextureToBuffer {
        src: usize,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: BufferLocation,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    },
    CopyDepthPlane {
        texture: usize,
        mip: usize,
        stencil: bool,
        to_texture: bool,
        color: usize,
        size: [usize; 2],
        row_pitch: usize,
    },
}

impl OwnedBlit {
    fn capture(op: &BlitOp<'_, Metal>, graph: &mut Graph) -> Capture<Self> {
        Ok(match op {
            BlitOp::Copy { src, dst, len } => Self::Copy {
                src: graph.location(src.0, src.1)?,
                dst: graph.location(dst.0, dst.1)?,
                len: *len,
            },
            BlitOp::Fill { dst, len, value } => Self::Fill {
                dst: graph.location(dst.0, dst.1)?,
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
            } => Self::CopyTexture {
                src: graph.texture(src),
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: graph.texture(dst),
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
            } => Self::CopyBufferToTexture {
                src: graph.location(src.0, src.1)?,
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
                size: *size,
                dst: graph.texture(dst),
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
            } => Self::CopyTextureToBuffer {
                src: graph.texture(src),
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: graph.location(dst.0, dst.1)?,
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
            },
            BlitOp::CopyDepthPlane {
                texture,
                mip,
                stencil,
                to_texture,
                color,
                size,
                row_pitch,
            } => Self::CopyDepthPlane {
                texture: graph.texture(texture),
                mip: *mip,
                stencil: *stencil,
                to_texture: *to_texture,
                color: graph.texture(color),
                size: *size,
                row_pitch: *row_pitch,
            },
        })
    }

    fn borrow<'a>(&self, objects: &'a Objects) -> BlitOp<'a, Metal> {
        match self {
            Self::Copy { src, dst, len } => BlitOp::Copy {
                src: objects.buffer(*src),
                dst: objects.buffer(*dst),
                len: *len,
            },
            Self::Fill { dst, len, value } => BlitOp::Fill {
                dst: objects.buffer(*dst),
                len: *len,
                value: *value,
            },
            Self::CopyTexture {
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
                src: &objects.textures[*src],
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: &objects.textures[*dst],
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
            Self::CopyBufferToTexture {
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
                src: objects.buffer(*src),
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
                size: *size,
                dst: &objects.textures[*dst],
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
            Self::CopyTextureToBuffer {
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
                src: &objects.textures[*src],
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: objects.buffer(*dst),
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
            },
            Self::CopyDepthPlane {
                texture,
                mip,
                stencil,
                to_texture,
                color,
                size,
                row_pitch,
            } => BlitOp::CopyDepthPlane {
                texture: &objects.textures[*texture],
                mip: *mip,
                stencil: *stencil,
                to_texture: *to_texture,
                color: &objects.textures[*color],
                size: *size,
                row_pitch: *row_pitch,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;

    #[test]
    fn owned_blit_keeps_buffer_offsets_and_the_fence_epoch() {
        let metal = Metal::new().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let (source, at) = metal.host_buffer(4096).unwrap();
        let (target, target_at) = metal.host_buffer(4096).unwrap();
        // SAFETY: the shared buffer is idle and its first 20 bytes are mapped.
        unsafe { target_at.write_bytes(0, 20) };
        let passes = [
            Pass::Blit(vec![BlitOp::Fill {
                dst: (&source, at.wrapping_add(8)),
                len: 4,
                value: 0x6a,
            }]),
            Pass::Blit(vec![BlitOp::Copy {
                src: (&source, at.wrapping_add(8)),
                dst: (&target, target_at.wrapping_add(16)),
                len: 4,
            }]),
        ];
        let work = PassSubmission {
            waits: &[],
            passes: &passes,
            signals: &[(&fence, 7)],
        };
        let packet = OwnedPassPacket::capture(&work, vec![vec![], vec![]]).unwrap();
        drop(passes);
        drop(source);
        std::thread::spawn(move || {
            let metal = Metal::new().unwrap().with_passes_per_buffer(1);
            let queue = metal.create_queue().unwrap();
            packet.submit(&metal, &queue).unwrap();
            assert_eq!(metal.command_buffers(), 2);
        })
        .join()
        .unwrap();
        assert!(metal.wait(&fence, 7, 2_000));
        // SAFETY: the target buffer is still retained and the fence follows both blits.
        let bytes = unsafe { std::slice::from_raw_parts(target_at, 20) };
        assert_eq!(&bytes[..16], &[0; 16]);
        assert_eq!(&bytes[16..], &[0x6a; 4]);
    }

    #[test]
    fn untracked_guest_memory_stays_on_the_ordered_path() {
        let metal = Metal::new().unwrap();
        let memory = crate::mem::Alias::new(65536).unwrap();
        let buffer = metal.wrap_title_memory(memory.primary, memory.len).unwrap();
        let fence = metal.create_fence(0).unwrap();
        let passes = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&buffer, memory.primary),
            len: 4,
            value: 0x7e,
        }])];
        let work = PassSubmission {
            waits: &[],
            passes: &passes,
            signals: &[(&fence, 1)],
        };
        assert_eq!(
            OwnedPassPacket::capture(&work, vec![vec![]]).err(),
            Some("Metal buffer requires an external backing lease")
        );
        let queue = metal.create_queue().unwrap();
        metal.submit_passes(&queue, &work).unwrap();
        assert!(metal.wait(&fence, 1, 2_000));
    }
}
