//! Own the ready Metal arguments and resource leases before submitting them from a worker.

use super::{RenderPipeline, Res, SealedHeaps, Texture, pass_heaps};
use crate::backend::{BarrierBefore, Dispatch, HeapAccess, HeapRange, RootArgs};
use crate::metal::{Buffer, Fence, Metal, Pipeline, Queue};
use crate::resources::*;
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLSamplerState};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

type Capture<T> = Result<T, &'static str>;
type BufferLocation = (usize, usize);

/// A ready packet owns its commands, descriptor generations, and references to Metal objects.
pub struct OwnedPassPacket {
    objects: Objects,
    passes: Vec<OwnedPass>,
    heaps: Vec<Vec<SealedHeaps>>,
    waits: Vec<(Fence, u64)>,
    signals: Vec<(Fence, u64)>,
}

// SAFETY: The packet is transferred exclusively. Its Metal objects are retained, its wrapper
// caches are independent, and the shared fence epoch state is protected by its mutex.
// Each captured buffer retain keeps its backing allocation or deallocator lease alive.
unsafe impl Send for OwnedPassPacket {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Check,
    Worker,
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match baremetal_core::switches::METAL_ENCODE_WORKER.var().as_deref() {
        Ok("check") => Mode::Check,
        Ok("1") => Mode::Worker,
        _ => Mode::Off,
    })
}

pub(super) fn ready_packet(work: &PassSubmission<'_, Metal>) -> Option<OwnedPassPacket> {
    // Default off: one OnceLock load, then the ordered path unchanged.
    if mode() == Mode::Off {
        return None;
    }
    // MERGE_DRAWS attaches OnceCell variants on live pipelines; owned packets clone pipelines
    // without those variants, so fall back to the ordered encoder while that switch is on.
    if baremetal_core::switches::MERGE_DRAWS.on() {
        return None;
    }
    let heaps = ready_generations(work)?;
    let packet = OwnedPassPacket::capture(work, heaps).ok()?;
    // `check` compares when a producer supplies generations; until then stay ordered.
    if mode() == Mode::Check {
        return None;
    }
    Some(packet)
}

fn ready_generations(_work: &PassSubmission<'_, Metal>) -> Option<Vec<Vec<SealedHeaps>>> {
    // A1 supplies these after resolving the ready segment's descriptor words. Until that
    // producer is installed, the caller keeps its queue position on the ordered path (#745).
    None
}

impl OwnedPassPacket {
    pub fn capture(
        work: &PassSubmission<'_, Metal>,
        heaps: Vec<Vec<SealedHeaps>>,
    ) -> Capture<Self> {
        let slices: Vec<_> = heaps.iter().map(Vec::as_slice).collect();
        pass_heaps::validate_generations(work.passes, &slices)
            .map_err(|_| "invalid ready descriptor generations")?;
        let mut capture = Graph::default();
        let passes = work
            .passes
            .iter()
            .map(|pass| capture.pass(pass))
            .collect::<Capture<_>>()?;
        let fences = |fences: &[(&Fence, u64)]| {
            fences
                .iter()
                .map(|&(fence, value)| (fence.clone(), value))
                .collect()
        };
        Ok(Self {
            objects: capture.into(),
            passes,
            heaps,
            waits: fences(work.waits),
            signals: fences(work.signals),
        })
    }

    /// The caller holds the queue's ordered admission through submission.
    pub fn submit(self, metal: &Metal, queue: &Queue) -> Result<(), SubmitFailure> {
        let objects = &self.objects;
        let computed: Vec<Vec<Dispatch<'_, Metal>>> = self
            .passes
            .iter()
            .map(|pass| match pass {
                OwnedPass::Compute(commands) => {
                    commands.iter().map(|d| d.dispatch(objects)).collect()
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
        let passes: Vec<_> = self
            .passes
            .iter()
            .enumerate()
            .map(|(i, pass)| match pass {
                OwnedPass::Compute(_) => Pass::Compute(&computed[i]),
                OwnedPass::Render(render) => Pass::Render(render.pass(objects)),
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
        let keep = Arc::new(objects.gpu_lease());
        metal.submit_passes_inner::<true>(
            queue,
            &PassSubmission {
                waits: &waits,
                passes: &passes,
                signals: &signals,
            },
            &heaps,
            Some(&keep),
        )
    }
}

struct Store<T> {
    ids: HashMap<usize, usize>,
    objects: Vec<T>,
}

impl<T> Default for Store<T> {
    fn default() -> Self {
        Self {
            ids: HashMap::new(),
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
}

struct Objects {
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    compute: Vec<Pipeline>,
    render: Vec<RenderPipeline>,
}

pub(super) struct GpuLease {
    _resources: Vec<Res>,
    _samplers: Vec<Retained<ProtocolObject<dyn MTLSamplerState>>>,
}

// SAFETY: The lease only keeps retained Metal objects alive through completion.
unsafe impl Send for GpuLease {}
unsafe impl Sync for GpuLease {}

impl GpuLease {
    pub(super) fn keep(self: &Arc<Self>, command: &ProtocolObject<dyn MTLCommandBuffer>) {
        let lease = Mutex::new(Some(self.clone()));
        let completed =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let retired = lease.lock().unwrap_or_else(|e| e.into_inner()).take();
                drop(retired);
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
        }
    }
}

impl Objects {
    fn buffer(&self, (index, offset): BufferLocation) -> (&Buffer, *const u8) {
        let buffer = &self.buffers[index];
        (buffer, buffer.base.wrapping_add(offset))
    }

    fn gpu_lease(&self) -> GpuLease {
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
        }
    }
}

impl Texture {
    fn snapshot(&self) -> Self {
        Self {
            tex: self.tex.clone(),
            format: self.format,
            target_layers: self.target_layers,
            present_view: Default::default(),
            views: Default::default(),
        }
    }
}

impl Graph {
    fn buffer(&mut self, buffer: &Buffer) -> Capture<usize> {
        if !buffer.packet_owned {
            return Err("Metal buffer requires an external backing lease");
        }
        Ok(self.buffers.retain(buffer, || Buffer {
            buf: buffer.buf.clone(),
            base: buffer.buf.contents().as_ptr().cast(),
            pool: false,
            _compute_pool_range: None,
            packet_owned: true,
            gpu: buffer.gpu.clone(),
            resident: Default::default(),
            views: Default::default(),
        }))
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
    ranges: Vec<HeapRange>,
    ranges_complete: bool,
    guest_descriptors: bool,
    buffer_only: bool,
}

impl From<HeapAccess<'_>> for Access {
    fn from(access: HeapAccess<'_>) -> Self {
        Self {
            all_stages: access.all_stages,
            all_writes: access.all_writes,
            ranges: access.ranges.to_vec(),
            ranges_complete: access.ranges_complete,
            guest_descriptors: access.guest_descriptors,
            buffer_only: access.buffer_only,
        }
    }
}

impl Access {
    fn borrow(&self) -> HeapAccess<'_> {
        HeapAccess {
            all_stages: self.all_stages,
            all_writes: self.all_writes,
            ranges: &self.ranges,
            ranges_complete: self.ranges_complete,
            guest_descriptors: self.guest_descriptors,
            buffer_only: self.buffer_only,
        }
    }
}

struct Arguments {
    root: RootArgs,
    resources: Vec<usize>,
    access: Access,
    indirect: Option<BufferLocation>,
    count: Option<(BufferLocation, u32)>,
}

impl Graph {
    fn arguments(
        &mut self,
        root: &RootArgs,
        resources: &[&Buffer],
        access: HeapAccess<'_>,
        indirect: Option<(&Buffer, *const u8)>,
        count: Option<(&Buffer, *const u8, u32)>,
    ) -> Capture<Arguments> {
        Ok(Arguments {
            root: root.clone(),
            resources: resources
                .iter()
                .map(|buffer| self.buffer(buffer))
                .collect::<Capture<_>>()?,
            access: access.into(),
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
        self.resources
            .iter()
            .map(|&index| &objects.buffers[index])
            .collect()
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
    fn dispatch<'a>(&'a self, objects: &'a Objects) -> Dispatch<'a, Metal> {
        let args = &self.arguments;
        Dispatch {
            pipeline: &objects.compute[self.pipeline],
            root: args.root.clone(),
            resources: args.resources(objects),
            heaps: Default::default(),
            heap_access: args.access.borrow(),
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
    fragment_root: Option<RootArgs>,
    object_root: Option<RootArgs>,
    vertex_buffers: Vec<(usize, BufferLocation)>,
    index_buffer: Option<BufferLocation>,
    call: DrawCall,
}

impl OwnedDraw {
    fn draw<'a>(&'a self, objects: &'a Objects) -> Draw<'a, Metal> {
        let args = &self.arguments;
        Draw {
            pipeline: &objects.render[self.pipeline],
            topology: self.topology,
            state: self.state,
            root: args.root.clone(),
            fragment_root: self.fragment_root.clone(),
            object_root: self.object_root.clone(),
            heaps: Default::default(),
            heap_access: args.access.borrow(),
            resources: args.resources(objects),
            vertex_buffers: self
                .vertex_buffers
                .iter()
                .map(|&(slot, at)| {
                    let (buffer, address) = objects.buffer(at);
                    (slot, buffer, address)
                })
                .collect(),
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
    fn pass<'a>(&'a self, objects: &'a Objects) -> RenderPass<'a, Metal> {
        RenderPass {
            color: self
                .color
                .iter()
                .map(|&(texture, clear)| ColorTarget {
                    texture: &objects.textures[texture],
                    clear,
                })
                .collect(),
            depth: self
                .depth
                .map(|(texture, clear, clear_stencil)| DepthTarget {
                    texture: &objects.textures[texture],
                    clear,
                    clear_stencil,
                }),
            draws: self.draws.iter().map(|draw| draw.draw(objects)).collect(),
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
    fn pass(&mut self, pass: &Pass<'_, Metal>) -> Capture<OwnedPass> {
        Ok(match pass {
            Pass::Compute(dispatches) => OwnedPass::Compute(
                dispatches
                    .iter()
                    .map(|d| {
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
                            barrier_before: d.barrier_before,
                        })
                    })
                    .collect::<Capture<_>>()?,
            ),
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
                            fragment_root: d.fragment_root.clone(),
                            object_root: d.object_root.clone(),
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
        color: usize,
        mip: usize,
        stencil: bool,
        to_texture: bool,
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
                color,
                mip,
                stencil,
                to_texture,
                size,
                row_pitch,
            } => Self::CopyDepthPlane {
                texture: graph.texture(texture),
                color: graph.texture(color),
                mip: *mip,
                stencil: *stencil,
                to_texture: *to_texture,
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
                color,
                mip,
                stencil,
                to_texture,
                size,
                row_pitch,
            } => BlitOp::CopyDepthPlane {
                texture: &objects.textures[*texture],
                color: &objects.textures[*color],
                mip: *mip,
                stencil: *stencil,
                to_texture: *to_texture,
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
        assert!(ready_packet(&work).is_none());
        let queue = metal.create_queue().unwrap();
        metal.submit_passes(&queue, &work).unwrap();
        assert!(metal.wait(&fence, 1, 2_000));
    }
}
