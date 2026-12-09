use crate::backend::BarrierBefore;
use super::*;
use crate::backend::{Dispatch, HeapRange, RootArgs};
use crate::gfx::FLIGHTS_IN_TESTS;
use crate::metal::Pipeline;
use crate::resources::{Format, GraphicsBackend, SamplerDesc, TextureDesc};
use crate::texture_upload::TextureUpload;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLLibrary, MTLSharedEvent};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn raw_pipeline(metal: &Metal) -> Pipeline {
    let library = metal
        .dev
        .newLibraryWithSource_options_error(
            &NSString::from_str(
                r#"
        #include <metal_stdlib>
        using namespace metal;
        struct Entry { device uint *data; ulong unused; ulong size; };
        kernel void write_value(constant Entry *heap [[buffer(0)]],
                                constant uint &value [[buffer(2)]]) {
            heap[0].data[0] = value;
        }
    "#,
            ),
            None,
        )
        .unwrap();
    let function = library
        .newFunctionWithName(&NSString::from_str("write_value"))
        .unwrap();
    Pipeline(metal
            .dev
            .newComputePipelineStateWithFunction_error(&function)
            .unwrap(), None, false, false, None)
}

struct Workload {
    metal: Metal,
    pipeline: Pipeline,
    queue: Queue,
    raw: [Heap; 6],
    typed: Heap,
    texture: Texture,
    depth: Texture,
    depth_source: Texture,
    depth_result: Texture,
    samplers: Heap,
    output: Buffer,
    output_at: *mut u8,
    source: Buffer,
    source_at: *mut u8,
    result: Buffer,
    result_at: *mut u8,
}

impl Workload {
    fn new() -> Self {
        let metal = Metal::new().unwrap();
        let pipeline = raw_pipeline(&metal);
        let queue = metal.create_queue().unwrap();
        let typed = metal.create_heap_as(HeapKind::Resource, 16, true).unwrap();
        let samplers = metal.create_heap_as(HeapKind::Sampler, 8, true).unwrap();
        let texture = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1))
            .unwrap();
        let depth = metal
            .create_texture(&TextureDesc::d2(Format::D32Float, 1, 1))
            .unwrap();
        let depth_color = TextureDesc::d2(Format::R32Float, 1, 1);
        let depth_source = metal.create_texture(&depth_color).unwrap();
        let depth_result = metal.create_texture(&depth_color).unwrap();
        let (output, output_at) = metal.host_buffer(4096).unwrap();
        let (source, source_at) = metal.host_buffer(4096).unwrap();
        let (result, result_at) = metal.host_buffer(4096).unwrap();
        // SAFETY: the shared input is idle and contains both aligned source ranges.
        unsafe {
            source_at.copy_from_nonoverlapping([13, 17, 23, 255].as_ptr(), 4);
        }
        let raw = std::array::from_fn(|index| {
            let heap = metal.create_heap_as(HeapKind::Resource, 16, true).unwrap();
            let offset = if index < 4 {
                index * 4
            } else {
                (index + 1) * 4
            };
            metal.write_buffer(&heap, 0, &output, output_at.wrapping_add(offset), 4);
            heap
        });
        assert!(metal.write_typed_buffer(
            &typed,
            0,
            &output,
            output_at.wrapping_add(16),
            4,
            Format::R32Uint,
            true
        ));
        metal.write_texture(&typed, 1, &texture, 0.0);
        metal.write_sampler(
            &samplers,
            0,
            &metal.create_sampler(&SamplerDesc::default()).unwrap(),
            0.5,
        );
        Self {
            metal,
            pipeline,
            queue,
            raw,
            typed,
            texture,
            depth,
            depth_source,
            depth_result,
            samplers,
            output,
            output_at,
            source,
            source_at,
            result,
            result_at,
        }
    }

    fn run(&self, baseline: bool) -> encode_stats::Snapshot {
        PREVIOUS_WORKER.with(|flag| flag.set(baseline));
        let metal = &self.metal;
        let done = metal.create_fence(0).unwrap();
        let ready = metal.create_fence(3).unwrap();
        let pending = metal.create_fence(0).unwrap();
        // SAFETY: each replay's completion fence has landed before the next starts.
        unsafe {
            self.output_at.write_bytes(0, 28);
            self.result_at.write_bytes(0, 772);
        }
        metal.upload_texture(&self.texture, 0, 0, &[0; 4], 4, 0);
        metal.upload_texture(&self.depth_source, 0, 0, &0.25f32.to_ne_bytes(), 4, 0);
        metal.upload_texture(&self.depth_result, 0, 0, &[0; 4], 4, 0);
        let _ = encode_stats::take();
        let mut compared = 0;
        let mut differences = 0;
        let mut submit =
            |work: PassSubmission<'_, Metal>, admitted: bool, needs_work_mark: bool| {
                let expected = publish(metal, &work);
                assert_eq!(expected.is_ok(), admitted);
                if let Ok((_, checked, different)) = expected {
                    compared += checked;
                    differences += different;
                }
                metal
                    .submit_ready_passes(&self.queue, &work, needs_work_mark)
                    .unwrap();
                // Hold the producer rate constant so neither arm falls back because the worker is full.
                drop(encode_worker::ordered());
            };
        let bounds = [HeapRange {
            start: 0,
            end: 1,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }];
        let described = [HeapRange {
            end: 2,
            ..bounds[0]
            }];
        let dispatch = |resource, sampler, resources, stages, ranges| Dispatch {
            pipeline: &self.pipeline,
            root: RootArgs::from_bytes(91_u32.to_ne_bytes().to_vec()),
            resources,
            heaps: Heaps { resource, sampler },
            heap_access: HeapAccess {
                all_stages: stages,
                all_writes: stages != 0,
                ranges,
                ranges_complete: false,
                guest_descriptors: false,
                buffer_only: false,
                writes_textures: true,
                has_root_buffers: true,
            },
            root_heap_views: None,
            groups: [1; 3],
            threads_per_group: [1; 3],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let raw = |index| dispatch(Some(&self.raw[index]), None, vec![&self.output], 0, &bounds);
        for dispatches in [
            vec![raw(0), raw(0)],
            vec![dispatch(Some(&self.raw[1]), None, vec![], 0, &bounds)],
            vec![dispatch(
                Some(&self.raw[2]),
                None,
                vec![&self.output],
                1,
                &bounds,
            )],
            vec![dispatch(
                Some(&self.raw[3]),
                Some(&self.samplers),
                vec![&self.output],
                0,
                &bounds,
            )],
            vec![dispatch(Some(&self.typed), None, vec![], 0, &described)],
        ] {
            submit(
                PassSubmission {
                    passes: &[Pass::Compute(&dispatches)],
                    waits: &[],
                    signals: &[],
                },
                true,
                false,
            );
        }
        let source = (&self.source, self.source_at.cast_const());
        let result = (&self.result, self.result_at.cast_const());
        for op in [
            BlitOp::Copy {
                src: source,
                dst: result,
                len: 4,
            },
            BlitOp::CopyBufferToTexture {
                src: source,
                len: 256,
                row_pitch: 256,
                slice_pitch: 256,
                size: [1, 1, 1],
                dst: &self.texture,
                dst_mip: 0,
                dst_slice: 0,
                dst_origin: [0; 3],
            },
            BlitOp::CopyTextureToBuffer {
                src: &self.texture,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0; 3],
                size: [1, 1, 1],
                dst: (&self.result, self.result_at.wrapping_add(256)),
                len: 256,
                row_pitch: 256,
                slice_pitch: 256,
            },
        ] {
            submit(
                PassSubmission {
                    passes: &[Pass::Blit(vec![op])],
                    waits: &[],
                    signals: &[],
                },
                true,
                false,
            );
        }
        for op in [
            BlitOp::Fill {
                dst: (&self.result, self.result_at.wrapping_add(768)),
                len: 4,
                value: 0x3a,
            },
            BlitOp::CopyDepthPlane {
                texture: &self.depth,
                mip: 0,
                stencil: false,
                to_texture: true,
                color: &self.depth_source,
                size: [1, 1],
                row_pitch: 256,
            },
            BlitOp::CopyDepthPlane {
                texture: &self.depth,
                mip: 0,
                stencil: false,
                to_texture: false,
                color: &self.depth_result,
                size: [1, 1],
                row_pitch: 256,
            },
        ] {
            submit(
                PassSubmission {
                    passes: &[Pass::Blit(vec![op])],
                    waits: &[],
                    signals: &[],
                },
                !baseline,
                false,
            );
        }
        submit(
            PassSubmission {
                passes: &[Pass::Compute(&[raw(4)])],
                waits: &[(&ready, 3)],
                signals: &[],
            },
            true,
            false,
        );
        submit(
            PassSubmission {
                passes: &[Pass::Compute(&[raw(5)])],
                waits: &[(&pending, 1)],
                signals: &[],
            },
            !baseline,
            false,
        );
        metal.signal(&pending, 1);
        submit(
            PassSubmission {
                passes: &[],
                waits: &[],
                signals: &[(&done, 1)],
            },
            !baseline,
            false,
        );
        assert!(metal.wait(&done, 1, 5_000));
        // SAFETY: the ordered fence follows both copies and all shader writes.
        let outputs = unsafe { std::slice::from_raw_parts(self.output_at.cast::<u32>(), 7) };
        assert_eq!(outputs, [91; 7]);
        for offset in [0, 256] {
            // SAFETY: the same-queue fence completed both copies into this allocation.
            let bytes = unsafe { std::slice::from_raw_parts(self.result_at.add(offset), 4) };
            assert_eq!(bytes, [13, 17, 23, 255]);
        }
        let mut depth = [0; 4];
        metal.read_texture(&self.depth_result, 0, 0, &mut depth, 4, 0);
        assert_eq!(f32::from_ne_bytes(depth), 0.25);
        // SAFETY: the fill finished and its result offset is in the shared allocation.
        unsafe {
            assert_eq!(self.result_at.add(768).cast::<u32>().read(), 0x3a3a_3a3a);
        }
        assert!(compared > 0);
        assert_eq!(differences, 0);
        let snapshot = encode_stats::take();
        eprintln!(
            "coverage baseline={baseline} compared={compared} differences={differences}{snapshot}"
        );
        PREVIOUS_WORKER.with(|flag| flag.set(false));
        snapshot
    }
}

#[test]
fn same_metal_workload_has_higher_worker_share_with_proven_leases() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    if mode() == Mode::Off {
        return;
    }
    let workload = Workload::new();
    let before = workload.run(true);
    let after = workload.run(false);
    if mode() == Mode::Worker && frame_time::enabled() {
        assert_eq!(
            (before.worker.submissions, before.ordered.submissions),
            (9, 5)
        );
        assert_eq!(
            (after.worker.submissions, after.ordered.submissions),
            (14, 0)
        );
        assert_eq!((before.worker.commands, before.ordered.commands), (10, 4));
        assert_eq!((after.worker.commands, after.ordered.commands), (14, 0));
    }
}

#[test]
fn a_tracked_transfer_pins_backing_until_both_metal_queues_complete() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    for buffer_backed in [false, true] {
        // The production registry exists only when ready packet preparation is enabled.
        if buffer_backed && mode() == Mode::Off {
            continue;
        }
        let metal = Metal::new().unwrap();
        let queues = [metal.create_queue().unwrap(), metal.create_queue().unwrap()];
        let gates = [
            metal.create_fence(0).unwrap(),
            metal.create_fence(0).unwrap(),
        ];
        let done = [
            metal.create_fence(0).unwrap(),
            metal.create_fence(0).unwrap(),
        ];
        let alias = crate::mem::Alias::new(65_536).unwrap();
        let released = Arc::new(AtomicBool::new(false));
        let source = metal
            .wrap_title_memory_tracked(alias.primary, alias.len, released.clone())
            .unwrap();
        let results = [
            metal.host_buffer(4096).unwrap(),
            metal.host_buffer(4096).unwrap(),
        ];
        // SAFETY: this tracked source is idle and mapped.
        unsafe { alias.primary.cast::<u32>().write(0x3821_4422) };
        let format = Format::Rgba8Unorm;
        let pitch = metal.linear_alignment(format).max(256);
        let texture = buffer_backed.then(|| {
            metal
                .create_texture_over_memory(
                    &source,
                    alias.primary,
                    &TextureDesc::d2(format, 1, 1),
                    pitch,
                )
                .unwrap()
        });
        let mut packets = Vec::new();
        for (dst, address) in &results {
            let op = if let Some(texture) = &texture {
                BlitOp::CopyTextureToBuffer {
                    src: texture,
                    src_mip: 0,
                    src_slice: 0,
                    src_origin: [0; 3],
                    dst: (dst, address.cast_const()),
                    len: pitch,
                    row_pitch: pitch,
                    slice_pitch: pitch,
                    size: [1, 1, 1],
                }
            } else {
                BlitOp::Copy {
                    src: (&source, alias.primary),
                    dst: (dst, address.cast_const()),
                    len: 4,
                }
            };
            let passes = [Pass::Blit(vec![op])];
            let work = PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[],
            };
            let (packet, compared, differences) = publish(&metal, &work).unwrap();
            assert!(compared > 0);
            assert_eq!(differences, 0);
            packets.push(packet);
        }
        drop(texture);
        drop(source);
        assert!(!released.load(Ordering::Acquire));

        for ((queue, gate), packet) in queues.iter().zip(&gates).zip(packets) {
            metal
                .submit_passes(
                    queue,
                    &PassSubmission {
                        waits: &[(gate, 1)],
                        passes: &[],
                        signals: &[],
                    },
                )
                .unwrap();
            encode_worker::enqueue(&metal, queue, packet, 1, false)
                .unwrap()
                .unwrap();
        }
        for (queue, done) in queues.iter().zip(&done) {
            metal
                .submit_passes(
                    queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[],
                        signals: &[(done, 1)],
                    },
                )
                .unwrap();
            assert_eq!(metal.completed(done), 0);
        }
        for (index, ((gate, completed), (_, result))) in
            gates.iter().zip(&done).zip(&results).enumerate()
        {
            assert!(!released.load(Ordering::Acquire));
            metal.signal(gate, 1);
            assert!(metal.wait(completed, 1, 5_000));
            // SAFETY: this queue's final signal follows its transfer.
            assert_eq!(unsafe { result.cast::<u32>().read() }, 0x3821_4422);
            if index == 0 {
                assert_eq!(metal.completed(&done[1]), 0);
            }
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while !released.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "the Metal deallocator never retired the source"
            );
            std::thread::yield_now();
        }
    }
}

#[test]
fn two_queues_preserve_waits_and_signals_across_split_and_standalone_packets() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    for ready in [false, true] {
        let mut metal = Metal::new().unwrap();
        metal.passes_per_buffer = Some(1);
        let producer = metal.create_queue().unwrap();
        let consumer = metal.create_queue().unwrap();
        let gate = metal.create_fence(0).unwrap();
        let available = metal.create_fence(0).unwrap();
        let done = metal.create_fence(0).unwrap();
        let (stage, stage_at) = metal.host_buffer(4096).unwrap();
        let (output, output_at) = metal.host_buffer(4096).unwrap();
        let (result, result_at) = metal.host_buffer(4096).unwrap();
        let stage = (&stage, stage_at.cast_const());
        let output = (&output, output_at.cast_const());
        let result = (&result, result_at.cast_const());
        let submit = |queue, passes, waits, signals, needs_mark| {
            let work = PassSubmission {
                passes,
                waits,
                signals,
            };
            if ready {
                metal.submit_ready_passes(queue, &work, needs_mark).unwrap();
            } else {
                metal.submit_passes(queue, &work).unwrap();
            }
        };
        let producer_passes = [
            Pass::Blit(vec![BlitOp::Fill {
                dst: stage,
                len: 4,
                value: 0xa5,
            }]),
            Pass::Blit(vec![BlitOp::Copy {
                src: stage,
                dst: output,
                len: 4,
            }]),
        ];
        let gate_wait = [(&gate, 1)];
        submit(&producer, &producer_passes, &gate_wait, &[], false);
        let available_signal = [(&available, 1)];
        submit(&producer, &[], &[], &available_signal, false);
        submit(&consumer, &[], &available_signal, &[], false);
        let consumer_passes = [Pass::Blit(vec![BlitOp::Copy {
            src: output,
            dst: result,
            len: 4,
        }])];
        // The host can obtain its write-tracking mark as soon as ready submission returns.
        let before = metal.work_mark().unwrap();
        submit(&consumer, &consumer_passes, &[], &[], true);
        let mark = metal.work_mark().unwrap();
        assert_eq!(mark, before + 1);
        assert!(!metal.work_done(mark));
        let done_signal = [(&done, 1)];
        submit(&consumer, &[], &[], &done_signal, false);
        assert_eq!(metal.completed(&available), 0);
        assert_eq!(metal.completed(&done), 0);
        metal.signal(&gate, 1);
        assert!(metal.wait(&done, 1, 5_000));
        assert_eq!(metal.completed(&available), 1);
        // SAFETY: the consumer's last signal follows both queues' transfers.
        assert_eq!(unsafe { result_at.cast::<u32>().read() }, 0xa5a5_a5a5);
    }
}

#[test]
fn a_pending_rewind_blocks_a_previously_satisfied_wait_on_another_queue() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let metal = Metal::new().unwrap();
    let producer = metal.create_queue().unwrap();
    let consumer = metal.create_queue().unwrap();
    let gate = metal.create_fence(0).unwrap();
    let fence = metal.create_fence(5).unwrap();
    let done = metal.create_fence(0).unwrap();
    metal
        .submit_ready_passes(
            &producer,
            &PassSubmission {
                waits: &[(&gate, 1)],
                passes: &[],
                signals: &[(&fence, 1)],
            },
            false,
        )
        .unwrap();
    metal
        .submit_ready_passes(
            &consumer,
            &PassSubmission {
                waits: &[(&fence, 4)],
                passes: &[],
                signals: &[(&done, 1)],
            },
            false,
        )
        .unwrap();
    assert_eq!(metal.completed(&done), 0);
    metal.signal(&gate, 1);
    assert!(metal.wait(&fence, 1, 5_000));
    assert_eq!(metal.completed(&fence), 1);
    assert_eq!(metal.completed(&done), 0);
    metal.signal(&fence, 4);
    assert!(metal.wait(&done, 1, 5_000));
}

#[test]
fn the_caller_can_retry_a_worker_signal_that_never_committed() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let metal = Metal::new().unwrap();
    let queue = metal.create_queue().unwrap();
    let done = metal.create_fence(0).unwrap();
    let work = PassSubmission {
        passes: &[],
        waits: &[],
        signals: &[(&done, 1)],
    };
    super::super::REFUSE_COMMAND_BUFFER.with(|flag| flag.set(true));
    let error = metal.submit_ready_passes(&queue, &work, false).unwrap_err();
    assert!(!error.committed);
    assert_eq!(error.error, "no command buffer (test)");
    assert_eq!(metal.completed(&done), 0);
    metal.submit_ready_passes(&queue, &work, false).unwrap();
    assert!(metal.wait(&done, 1, 5_000));
}

#[test]
fn an_untracked_buffer_backed_texture_stays_ordered() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let metal = Metal::new().unwrap();
    let alias = crate::mem::Alias::new(65_536).unwrap();
    let external = metal.wrap_title_alias(alias.primary, alias.len).unwrap();
    let d = TextureDesc::d2(Format::Rgba8Unorm, 1, 1);
    let pitch = metal.linear_alignment(d.format).max(256);
    let texture = metal
        .create_texture_over_memory(&external, alias.primary, &d, pitch)
        .unwrap();
    let (buffer, address) = metal.host_buffer(4096).unwrap();
    let passes = [Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
        src: &texture,
        src_mip: 0,
        src_slice: 0,
        src_origin: [0; 3],
        dst: (&buffer, address),
        len: pitch,
        row_pitch: pitch,
        slice_pitch: pitch,
        size: [1, 1, 1],
    }])];
    let work = PassSubmission {
        waits: &[],
        passes: &passes,
        signals: &[],
    };
    assert!(matches!(publish(&metal, &work), Err(Fallback::Backing)));
}

#[test]
fn a_registered_pool_reached_only_through_a_descriptor_is_pinned() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let metal = Metal::new().unwrap();
    let queue = metal.create_queue().unwrap();
    let gate = metal.create_fence(0).unwrap();
    let done = metal.create_fence(0).unwrap();
    let pipeline = raw_pipeline(&metal);
    let alias = crate::mem::Alias::new(65_536).unwrap();
    let external = metal.wrap_title_memory(alias.primary, alias.len).unwrap();
    let heap = metal.create_heap_as(HeapKind::Resource, 1, true).unwrap();
    metal.write_buffer(&heap, 0, &external, alias.primary, 4);
    let pipeline_dispatch = [Dispatch {
        pipeline: &pipeline,
        root: RootArgs::from_bytes(91_u32.to_ne_bytes().to_vec()),
        resources: Vec::new(),
        heaps: Heaps {
            resource: Some(&heap),
            sampler: None,
        },
        heap_access: HeapAccess {
            ranges: &[HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            }],
            all_stages: 0,
            all_writes: false,
            ranges_complete: false,
            guest_descriptors: false,
            buffer_only: false,
            writes_textures: true,
            has_root_buffers: true,
        },
        root_heap_views: None,
        groups: [1; 3],
        threads_per_group: [1; 3],
        indirect: None,
        count: None,
        barrier_before: BarrierBefore::None,
    }];
    let passes = [Pass::Compute(&pipeline_dispatch)];
    let work = PassSubmission {
        waits: &[(&gate, 1)],
        passes: &passes,
        signals: &[(&done, 1)],
    };
    assert!(matches!(publish(&metal, &work), Err(Fallback::Backing)));

    let pin = Arc::new(());
    let registry = Arc::downgrade(&pin);
    let alive = Arc::new(AtomicBool::new(true));
    let live = alive.clone();
    metal.register_pool_backing(
        &external,
        Box::new(move || {
            live.load(Ordering::Acquire)
                .then(|| registry.upgrade())
                .flatten()
        }),
    );
    let (packet, checked, differences) = publish(&metal, &work).unwrap();
    assert!(checked > 0);
    assert_eq!(differences, 0);
    assert_eq!(Arc::strong_count(&pin), 2);
    encode_worker::enqueue(&metal, &queue, packet, 1, true)
        .unwrap()
        .unwrap();

    // A released pool can no longer provide a fresh lease. The queued use keeps its old one.
    alive.store(false, Ordering::Release);
    let still_pinned = Arc::strong_count(&pin) == 2;
    let refused = matches!(publish(&metal, &work), Err(Fallback::Backing));
    metal.signal(&gate, 1);
    assert!(metal.wait(&done, 1, 5_000));
    assert!(still_pinned);
    assert!(refused);
    // SAFETY: the GPU write precedes the signal and the pool's test mapping remains live.
    assert_eq!(unsafe { alias.primary.cast::<u32>().read() }, 91);
    let deadline = Instant::now() + Duration::from_secs(5);
    while Arc::strong_count(&pin) != 1 {
        assert!(
            Instant::now() < deadline,
            "the descriptor's pool pin did not retire"
        );
        std::thread::yield_now();
    }
}

#[test]
fn work_mark_includes_async_worker_packets() {
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLSharedEvent};
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let queue = metal.create_queue().unwrap();
    let (src, src_at) = metal.host_buffer(4096).unwrap();
    let (dst, dst_at) = metal.host_buffer(4096).unwrap();
    // SAFETY: both shared allocations are idle and mapped.
    unsafe {
        src_at.cast::<u32>().write(0x3141_5926);
        dst_at.cast::<u32>().write(0);
    }
    let gate = metal.dev.newSharedEvent().unwrap();
    let blocker = queue.0.commandBuffer().unwrap();
    blocker.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), 1);
    blocker.commit();

    let passes = [Pass::Blit(vec![BlitOp::Copy {
        src: (&src, src_at),
        dst: (&dst, dst_at),
        len: 4,
    }])];
    let work = PassSubmission {
        passes: &passes,
        waits: &[],
        signals: &[],
    };
    let (packet, compared, differences) = publish(&metal, &work).unwrap();
    assert!(compared > 0 && differences == 0);
    // Async enqueue (acknowledge_commit = false): work_mark must still include the packet.
    encode_worker::enqueue(&metal, &queue, packet, 1, false)
        .unwrap()
        .unwrap();
    let mark = metal.work_mark().expect("Metal work mark");
    assert!(
        !metal.work_done(mark),
        "work_mark must not report done before the worker command buffer finishes"
    );
    gate.setSignaledValue(1);
    blocker.waitUntilCompleted();
    let until = Instant::now() + Duration::from_secs(5);
    while !metal.work_done(mark) {
        assert!(Instant::now() < until, "worker command buffer did not finish");
        std::thread::yield_now();
    }
    // SAFETY: the worker command buffer completed.
    assert_eq!(unsafe { dst_at.cast::<u32>().read() }, 0x3141_5926);
}

#[test]
fn staged_uploads_match_ordered_and_worker_consumers() {
    let metal = Metal::new().unwrap();
    if !metal.texture_upload_ring_enabled() || mode() != Mode::Worker {
        return;
    }
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    const WIDTH: usize = 512;
    const ROW: usize = WIDTH * 4;
    const ROWS: usize = 66;
    const IMAGE: usize = ROW * ROWS;
    let mut results = Vec::new();
    for worker in [false, true] {
        let queue = metal.create_queue().unwrap();
        let source = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, WIDTH, ROWS))
            .unwrap();
        let (output, at) = metal.host_buffer(IMAGE).unwrap();
        let done = metal.create_fence(0).unwrap();
        let initial = vec![23; IMAGE];
        metal.upload_texture(&source, 0, 0, &initial, ROW, 0);
        assert!(metal.stage_texture_upload(
            &source,
            &[TextureUpload {
                mip: 0,
                slice: 0,
                rows: Some(1..ROWS - 1),
                bytes: &vec![174; (ROWS - 2) * ROW],
                row_pitch: ROW,
                slice_pitch: 0,
            }]
        ));
        let expected_prefix = metal.upload_prefix_state().0 + 1;
        // Gate the queue's GPU while CPU encoding runs. Read the ring state before releasing it.
        let gate = metal.dev.newSharedEvent().unwrap();
        let blocker = queue.0.commandBuffer().unwrap();
        blocker.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), 1);
        blocker.commit();
        let passes = [Pass::Blit(vec![BlitOp::CopyTextureToBuffer {
            src: &source,
            src_mip: 0,
            src_slice: 0,
            src_origin: [0; 3],
            size: [WIDTH, ROWS, 1],
            dst: (&output, at),
            len: IMAGE,
            row_pitch: ROW,
            slice_pitch: IMAGE,
        }])];
        let work = PassSubmission {
            passes: &passes,
            waits: &[],
            signals: &[(&done, 1)],
        };
        let refused_cleanly = if worker {
            super::super::REFUSE_COMMAND_BUFFER.with(|flag| flag.set(true));
            let refused = admit(&metal, &queue, &work, true);
            matches!(refused, Ok(Err(error)) if !error.committed)
                && metal.upload_prefix_state() == (expected_prefix - 1, 1, 0)
                && metal.completed(&done) == 0
        } else {
            true
        };
        let submitted = if worker {
            admit(&metal, &queue, &work, true)
                .map_err(|reason| format!("{reason:?}"))
                .and_then(|result| result.map_err(|error| error.to_string()))
        } else {
            metal
                .submit_sealed_passes(&queue, &work, &[&[]])
                .map_err(|error| error.to_string())
        };
        let pending_gpu = metal.upload_prefix_state();
        gate.setSignaledValue(1);
        blocker.waitUntilCompleted();
        submitted.expect("the worker must accept the consuming upload packet");
        assert!(
            refused_cleanly,
            "a refused worker packet consumed its staging or signalled its fence"
        );
        assert_eq!(pending_gpu, (expected_prefix, 0, 1));
        assert!(metal.wait(&done, 1, 5_000));
        let mark = metal.work_mark().expect("Metal work mark");
        let until = Instant::now() + Duration::from_secs(5);
        while metal.upload_prefix_state().2 != 0 || !metal.work_done(mark) {
            assert!(
                Instant::now() < until,
                "the consuming buffer never retired its staging page"
            );
            std::thread::yield_now();
        }
        // SAFETY: the shared output is initialized and its writing command buffer has completed.
        results.push(unsafe { std::slice::from_raw_parts(at, IMAGE) }.to_vec());
    }
    assert_eq!(results[0], results[1]);
    let mut expected = vec![23; IMAGE];
    expected[ROW..IMAGE - ROW].fill(174);
    assert_eq!(results[0], expected);
}
