use super::*;
use objc2_foundation::NSString;

#[test]
fn indirect_dispatch_observes_the_compute_gate_output() {
    assert!(!baremetal_core::switches::COMPUTE_GATE_OUTPUT_BARRIER.on_for(None));
    assert!(baremetal_core::switches::COMPUTE_GATE_OUTPUT_BARRIER.on_for(Some(
        std::ffi::OsStr::new("1")
    )));
    let Ok(m) = Metal::new() else {
        return;
    };
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::encode_parallel::set_compute_gate_output_barrier_for_test(None);
        }
    }
    let _reset = Reset;
    let (input, input_ptr) = m.host_buffer(10 * size_of::<u32>()).unwrap();
    let (output, output_ptr) = m.host_buffer(3 * size_of::<u32>()).unwrap();
    let lib = m
        .dev
        .newLibraryWithSource_options_error(
            &NSString::from_str(
                r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void echo_groups(device uint *out [[buffer(0)]],
                                uint3 t [[thread_position_in_grid]],
                                uint3 groups [[threadgroups_per_grid]]) {
            if (all(t == 0)) {
                out[0] = groups.x;
            }
        }
    "#,
            ),
            None,
        )
        .unwrap();
    let function = lib
        .newFunctionWithName(&NSString::from_str("echo_groups"))
        .unwrap();
    let pipeline = m
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let queue = m.dev.newCommandQueue().unwrap();

    for scoped in [false, true] {
        crate::encode_parallel::set_compute_gate_output_barrier_for_test(Some(scoped));
        for (groups, batch) in [(3, false), (5, true)] {
            let cb = queue.commandBuffer().unwrap();
            let e = cb
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .unwrap();
            let (args, base_off) = m.gate_buffer(3).unwrap();
            // SAFETY: either buffer is idle and has room for the complete array written to it.
            unsafe {
                input_ptr
                    .cast::<[u32; 10]>()
                    .write([1, groups, 1, 1, 8, 1, 1, 4_194_305, 1, 1]);
                output_ptr.cast::<[u32; 3]>().write([0; 3]);
            }
            let records = [Some(0), Some(1), None].map(|index| {
                let i = index.unwrap_or(2);
                GateRecord {
                    count: index.map(|i| (&input, input.base, i)),
                    record: (
                        &input,
                        input
                            .base
                            .wrapping_add((1 + 3 * i as usize) * size_of::<u32>()),
                    ),
                    words: 3,
                    kind: 2,
                    pipe: 0,
                }
            });
            if batch {
                m.encode_gates_into(&e, &records, false, (&args, base_off, 0), None, true)
                    .unwrap();
            }
            for (i, record) in records.iter().enumerate() {
                if !batch {
                    m.encode_gate(
                        &e,
                        record.count,
                        record.record,
                        record.words,
                        record.kind,
                        false,
                        record.pipe,
                        (&args, base_off + i * GATE_STRIDE),
                    )
                    .unwrap();
                }
                e.setComputePipelineState(&pipeline);
                // SAFETY: output holds three words and args holds three gated records.
                unsafe {
                    e.setBuffer_offset_atIndex(Some(&output.buf), i * size_of::<u32>(), 0);
                    e.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &args,
                        base_off + i * GATE_STRIDE,
                        size([1, 1, 1]),
                    );
                }
            }
            e.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
            // SAFETY: the GPU finished and output holds the complete array.
            assert_eq!(
                unsafe { output_ptr.cast::<[u32; 3]>().read() },
                [groups, 0, 0]
            );
        }
    }
}
