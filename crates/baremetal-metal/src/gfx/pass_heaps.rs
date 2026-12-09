//! Encoder access to ordered heaps and to descriptor generations from ready packets (#745).

use super::{Heap, RawRes, SealedHeap};
use crate::backend::Heaps;
use crate::metal::Metal;
use crate::resources::{HeapKind, Pass, SubmitFailure};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::cell::Ref;

/// The descriptor generations for one draw or dispatch. Keep the entries in command order,
/// including commands with neither heap bound.
#[derive(Clone, Default)]
pub struct SealedHeaps {
    resource: Option<SealedHeap>,
    sampler: Option<SealedHeap>,
}

impl SealedHeaps {
    pub(super) fn resource(&self) -> Option<&SealedHeap> {
        self.resource.as_ref()
    }

    pub fn new(
        resource: Option<SealedHeap>,
        sampler: Option<SealedHeap>,
    ) -> Result<Self, &'static str> {
        if resource
            .as_ref()
            .is_some_and(|heap| heap.kind() != HeapKind::Resource)
            || sampler
                .as_ref()
                .is_some_and(|heap| heap.kind() != HeapKind::Sampler)
        {
            return Err("descriptor generation has the wrong heap kind");
        }
        Ok(Self { resource, sampler })
    }
}

#[derive(Clone, Copy)]
pub(super) enum EncoderHeap<'a> {
    Ordered(&'a Heap),
    Sealed(&'a SealedHeap),
}

impl<'a> EncoderHeap<'a> {
    pub(super) fn key(self) -> usize {
        match self {
            Self::Ordered(heap) => std::ptr::from_ref(heap) as usize,
            Self::Sealed(heap) => Retained::as_ptr(heap.buffer()) as usize,
        }
    }

    pub(super) fn buffer(self) -> &'a Retained<ProtocolObject<dyn MTLBuffer>> {
        match self {
            Self::Ordered(heap) => heap.buf(),
            Self::Sealed(heap) => heap.buffer(),
        }
    }

    pub(super) fn count(self) -> usize {
        match self {
            Self::Ordered(heap) => heap.count,
            Self::Sealed(heap) => heap.buffer_slots(),
        }
    }

    pub(super) fn has_residency_set(self) -> bool {
        match self {
            Self::Ordered(heap) => heap.set.is_some(),
            Self::Sealed(heap) => heap.has_residency_set(),
        }
    }

    pub(super) fn named_resources(self) -> (u64, u64) {
        let (slots, allocations) = match self {
            Self::Ordered(heap) => (heap.named_entries(), heap.named_allocations()),
            Self::Sealed(heap) => heap.named_resources(),
        };
        (slots as u64, allocations as u64)
    }

    pub(super) fn with_slices(self, use_resources: impl FnOnce(&[RawRes], &[RawRes])) {
        match self {
            Self::Ordered(heap) => heap.with_slices(use_resources),
            Self::Sealed(heap) => {
                let (read_only, writable) = heap.resource_slices();
                use_resources(read_only, writable);
            }
        }
    }

    pub(super) fn scoped_resources(self) -> ScopedResources<'a> {
        match self {
            Self::Ordered(heap) => ScopedResources::Ordered(heap, heap.read_only.borrow()),
            Self::Sealed(heap) => ScopedResources::Sealed(heap),
        }
    }
}

pub(super) enum ScopedResources<'a> {
    Ordered(&'a Heap, Ref<'a, super::ReadOnlySet>),
    Sealed(&'a SealedHeap),
}

impl ScopedResources<'_> {
    pub(super) fn entry(&self, index: usize) -> Option<(RawRes, bool)> {
        match self {
            Self::Ordered(heap, read_only) => heap
                .entry_resource(index)
                .map(|allocation| (allocation, read_only.contains(&index))),
            Self::Sealed(heap) => heap.entry_resource(index),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct EncoderHeaps<'a>(pub(super) [Option<EncoderHeap<'a>>; 2]);

impl<'a> EncoderHeaps<'a> {
    pub(super) fn for_command<const SEALED: bool>(
        ordered: &Heaps<'a, Metal>,
        sealed: &'a [SealedHeaps],
        index: usize,
    ) -> Self {
        if SEALED {
            let heaps = &sealed[index];
            Self(
                [heaps.resource.as_ref(), heaps.sampler.as_ref()]
                    .map(|h| h.map(EncoderHeap::Sealed)),
            )
        } else {
            Self([ordered.resource, ordered.sampler].map(|h| h.map(EncoderHeap::Ordered)))
        }
    }

    pub(super) fn key(self) -> [usize; 2] {
        self.0.map(|heap| heap.map_or(0, EncoderHeap::key))
    }
}

impl Metal {
    pub(super) fn keep_heaps_for_buffer(
        &self,
        command: &ProtocolObject<dyn MTLCommandBuffer>,
        heaps: EncoderHeaps<'_>,
        attached: &mut Vec<usize>,
    ) -> Result<(), String> {
        for heap in heaps.0.into_iter().flatten() {
            match heap {
                EncoderHeap::Ordered(heap) => {
                    self.use_heap_cb(heap, attached, |set| command.useResidencySet(set));
                }
                EncoderHeap::Sealed(sealed) => {
                    let key = heap.key();
                    if !attached.contains(&key) {
                        sealed.keep_for_command_buffer(command)?;
                        attached.push(key);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Reject malformed packets before reserving queue order or encoding a fence.
pub(super) fn validate_generations(
    passes: &[Pass<'_, Metal>],
    generations: &[&[SealedHeaps]],
) -> Result<(), SubmitFailure> {
    if passes.len() != generations.len() {
        return Err(SubmitFailure::uncommitted(
            "descriptor generations do not match the pass count",
        ));
    }
    let ordered_heap =
        |heaps: &Heaps<'_, Metal>| heaps.resource.is_some() || heaps.sampler.is_some();
    for (pass, heaps) in passes.iter().zip(generations) {
        let matches = match pass {
            Pass::Compute(dispatches) => {
                dispatches.len() == heaps.len()
                    && !dispatches
                        .iter()
                        .any(|dispatch| ordered_heap(&dispatch.heaps))
            }
            Pass::Render(render) => {
                render.draws.len() == heaps.len()
                    && !render.draws.iter().any(|draw| ordered_heap(&draw.heaps))
            }
            _ => heaps.is_empty(),
        };
        if !matches {
            return Err(SubmitFailure::uncommitted(
                "descriptor generations do not match the pass commands",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BarrierBefore, ComputeBackend, Dispatch, HeapAccess, HeapRange, RootArgs, STAGE_FIRST};
    use crate::gfx::{FLIGHTS_IN_TESTS, OwnedPassPacket, Raster, RenderPipeline};
    use crate::metal::Pipeline;
    use crate::resources::{
        ColorTarget, Draw, DrawCall, DrawState, Format, GraphicsBackend, PassSubmission,
        RenderPass, ResourceBackend, TextureDesc, Topology,
    };
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLCullMode, MTLDevice, MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor,
    };

    fn replay(
        metal: &Metal,
        ordered: Option<&Heap>,
        generation: Option<SealedHeap>,
        sets: bool,
    ) -> [u8; 16] {
        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                #include <metal_stdlib>
                using namespace metal;
                struct BufferEntry { device uint *data; ulong unused; ulong size; };
                kernel void write_value(constant BufferEntry *heap [[buffer(0)]],
                                        constant uint &value [[buffer(2)]]) {
                    heap[0].data[0] = value;
                }
                vertex float4 fullscreen(uint i [[vertex_id]]) {
                    return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                }
                fragment float4 read_value(constant BufferEntry *heap [[buffer(0)]]) {
                    return float4(float(heap[0].data[0]) / 255.0, 0.0, 0.0, 1.0);
                }
            "#,
                ),
                None,
            )
            .expect("compile test shaders");
        let function = |name| {
            library
                .newFunctionWithName(&NSString::from_str(name))
                .unwrap()
        };
        let compute = Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(&function("write_value"))
                .unwrap(),
            None,
            false,
            false,
            None,
        );
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&function("fullscreen")));
        desc.setFragmentFunction(Some(&function("read_value")));
        // SAFETY: color attachment zero exists in every render pipeline descriptor.
        unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }
            .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        let render = RenderPipeline {
            pso: metal
                .dev
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .unwrap(),
            depth: None,
            cull: Some(MTLCullMode::None),
            raster: Raster::default(),
            stencil: false,
            targetless: false,
            mesh: None,
            object_static: None,
            vs_static: None,
            ps_static: None,
            uses_hw_rt: false,
            tlas_root_offset: None,
            merged: std::cell::OnceCell::new(),
        };
        let range = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let fragment_range = [HeapRange {
            writes: false,
            fragment: true,
            ..range[0]
        }];
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let target = metal
            .create_texture(&TextureDesc {
                render_target: true,
                ..TextureDesc::d2(Format::Rgba8Unorm, 2, 2)
            })
            .unwrap();
        let heaps = || Heaps {
            resource: ordered,
            sampler: None,
        };
        let dispatch = |groups, heaps| Dispatch {
            pipeline: &compute,
            root: RootArgs::from_bytes(64_u32.to_ne_bytes().to_vec()),
            resources: vec![],
            heaps,
            heap_access: HeapAccess {
                all_stages: STAGE_FIRST,
                all_writes: true,
                ranges: &range,
                ranges_complete: true,
                guest_descriptors: false,
                buffer_only: false,
            writes_textures: true,
            has_root_buffers: true,
            },
            root_heap_views: None,
            groups,
            threads_per_group: [1, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let dispatches = [
            dispatch([0, 1, 1], Heaps::default()),
            dispatch([1; 3], heaps()),
        ];
        let passes = [
            Pass::Compute(&dispatches),
            Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &target,
                    clear: Some([0.0; 4]),
                }],
                depth: None,
                draws: vec![Draw {
                    pipeline: &render,
                    topology: Topology::Triangles,
                    state: DrawState::default(),
                    root: RootArgs::default(),
                    fragment_root: None,
                    object_root: None,
                    heaps: heaps(),
                    heap_access: HeapAccess {
                        all_stages: 0,
                        all_writes: false,
                        ranges: &fragment_range,
                        ranges_complete: true,
                        guest_descriptors: false,
                        buffer_only: false,
            writes_textures: true,
            has_root_buffers: true,
                    },
                    resources: vec![],
                    vertex_buffers: vec![],
                    index_buffer: None,
                    call: DrawCall::Arrays {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    indirect: None,
                    count: None,
                }],
                barrier_before: true,
            }),
        ];
        let work = PassSubmission {
            passes: &passes,
            waits: &[],
            signals: &[(&fence, 1)],
        };
        let pieces = if let Some(generation) = generation {
            let bound = SealedHeaps::new(Some(generation), None).unwrap();
            assert!(OwnedPassPacket::capture(&work, vec![vec![], vec![bound.clone()]]).is_err());
            let packet = OwnedPassPacket::capture(
                &work,
                vec![vec![SealedHeaps::default(), bound.clone()], vec![bound]],
            )
            .unwrap();
            drop(passes);
            drop(dispatches);
            drop(compute);
            drop(render);
            std::thread::spawn(move || {
                let worker = Metal::new()
                    .unwrap()
                    .with_residency_sets(sets)
                    .with_passes_per_buffer(1);
                let queue = worker.create_queue().unwrap();
                packet.submit(&worker, &queue).unwrap();
                worker.command_buffers()
            })
            .join()
            .unwrap()
        } else {
            let before = metal.command_buffers();
            metal.submit_passes(&queue, &work).unwrap();
            metal.command_buffers() - before
        };
        assert!(metal.wait(&fence, 1, 2_000));
        assert_eq!(pieces, 2);
        let mut picture = [0; 16];
        metal.read_texture(&target, 0, 0, &mut picture, 8, 0);
        picture
    }

    #[test]
    fn sealed_generations_replay_on_another_thread_at_existing_piece_cuts() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        for sets in [false, true] {
            let owner = Metal::new()
                .unwrap()
                .with_residency_sets(sets)
                .with_passes_per_buffer(1);
            let make_heap = || {
                let (buffer, address) = owner.host_buffer(4096).unwrap();
                let heap = owner.create_heap(HeapKind::Resource, 1).unwrap();
                owner.write_buffer(&heap, 0, &buffer, address, 4);
                heap
            };
            let ordered = replay(&owner, Some(&make_heap()), None, sets);
            let generation = owner.seal_heap(make_heap()).ok().unwrap();
            let sealed = replay(&owner, None, Some(generation), sets);
            assert_eq!(ordered.as_slice(), [64, 0, 0, 255].repeat(4).as_slice());
            assert_eq!(ordered, sealed);
        }
    }
}
