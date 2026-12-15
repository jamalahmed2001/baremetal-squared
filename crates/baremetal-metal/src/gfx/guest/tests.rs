use super::*;
use baremetal_backend::guest_descriptor::{buffer_dword3, buffer_words, checked_words, fnv32};
use std::time::{Duration, Instant};

#[test]
fn guest_fnv32_matches_known_values() {
    assert_eq!(fnv32(b""), 0x811c9dc5);
    assert_eq!(fnv32(b"foobar"), 0xbf9cf968);
    assert_eq!(fnv32(&[0; 16]), 0x69691905);
}

#[test]
fn guest_descriptors_translate_and_verify() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = metal.create_queue().unwrap();
    let fence = metal.create_fence(0).unwrap();
    const PAGE: usize = 1 << 16;
    const FIRST: u32 = 8;
    let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
    let pool_a = crate::mem::Region::new(PAGE, None).unwrap();
    let pool_b = crate::mem::Region::new(PAGE, None).unwrap();
    let a = metal.wrap_title_memory(pool_a.ptr, PAGE).unwrap();
    let b = metal.wrap_title_memory(pool_b.ptr, PAGE).unwrap();
    let (pair_a, pair_b) = (FIRST + 2, FIRST + 4);
    for (view, buffer) in [(pair_a, &a), (pair_b, &b)] {
        metal.write_buffer(&heap, view as usize, buffer, buffer.base, PAGE as u32);
    }

    // Adjacent guest pages, across an L1 boundary and the low dword's wrap.
    let (addr_a, addr_b) = (0x12_ffff_0000u64, 0x13_0000_0000u64);
    let mut words = vec![0u32; 4096 + 3 * 8192];
    for entry in words[4096..].chunks_exact_mut(2) {
        entry[0] = FIRST;
    }
    for (block, addr, view) in [(1, addr_a, pair_a), (2, addr_b, pair_b)] {
        words[(addr >> 28) as usize] = block as u32;
        let at = 4096 + 2 * ((block << 12) | ((addr >> 16) as usize & 0xfff));
        words[at..at + 2].copy_from_slice(&[view, addr as u32]);
    }
    let (table, table_ptr) = metal.host_buffer(words.len() * 4).unwrap();
    // SAFETY: the table buffer is new and holds all words.
    unsafe {
        table_ptr
            .cast::<u32>()
            .copy_from_nonoverlapping(words.as_ptr(), words.len())
    };

    let descriptors: [(usize, [u32; 4]); 4] = [
        (0, buffer_words(addr_a + 32, 0, 64, buffer_dword3(true))),
        (1, buffer_words(addr_b + 64, 32, 4, buffer_dword3(false))),
        (3, buffer_words(addr_b - 16, 0, 32, buffer_dword3(true))),
        (4, buffer_words(addr_b + 96, 16, 2, CONSTANT_DWORD3)),
    ];
    let mut entries: Vec<_> = descriptors
        .into_iter()
        .map(|(index, words)| entry(index as u32, words))
        .collect();
    let mut cpu_owned = entry(2, buffer_words(addr_a, 0, 16, buffer_dword3(true)));
    cpu_owned.slot[12..16].fill(0);
    entries.insert(2, cpu_owned);
    let (addresses, addr_ptr) = metal.host_buffer(5 * 32).unwrap();
    let (readback, read_ptr) = metal.host_buffer(5 * 32).unwrap();
    let (strides, stride_ptr) = metal.host_buffer(HEAP_VIEWS as usize * 8).unwrap();
    let cpu_words = [1, 2, 3, 4, 5, 6, 7, 8];
    // SAFETY: slot 2 is within each shared buffer.
    unsafe {
        addr_ptr.cast::<[u32; 8]>().add(2).write(cpu_words);
        stride_ptr.cast::<u32>().add(2).write(44);
    }
    metal.write_buffer(&heap, 2, &a, a.base, 16);
    let cpu_entry = heap.argument_words(2);
    let cpu = metal.create_heap(HeapKind::Resource, 5).unwrap();
    metal.write_buffer(&cpu, 0, &a, a.base.wrapping_add(32), 64);
    metal.write_buffer(&cpu, 1, &b, b.base.wrapping_add(64), 128);
    metal.write_buffer(&cpu, 4, &b, b.base.wrapping_add(96), 32);
    let job = GuestJob {
        entries: &entries,
        table: Some(&table),
        pairs_first: FIRST,
        addresses: Some(&addresses),
        strides: Some(&strides),
        verify: false,
    };
    let poll = || poll_feedback(&metal, &heap, |report| !report.rejected.is_empty());

    assert!(metal.translate_guest(&heap, &job).is_empty());
    let copy = vec![BlitOp::Copy {
        src: (&addresses, addr_ptr),
        dst: (&readback, read_ptr),
        len: 5 * 32,
    }];
    metal
        .submit_passes(
            &queue,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Blit(copy)],
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
    assert!(metal.wait(&fence, 1, 5000));
    let report = poll();
    assert_eq!(
        (
            report.matched,
            report.gpu_differs + report.size_differs + report.cpu_pending.len() as u64,
            report.rejected.iter().map(|&(i, _)| i).collect::<Vec<_>>()
        ),
        (0, 0, vec![3])
    );
    assert_eq!(heap.argument_words(2), cpu_entry);
    // SAFETY: the copy and descriptor writes completed before the fence was signalled.
    unsafe {
        assert_eq!(read_ptr.cast::<[u32; 8]>().add(2).read(), cpu_words);
        assert_eq!(stride_ptr.cast::<u32>().add(2).read(), 44);
    }
    for (index, words) in descriptors {
        let expected = if index == 3 {
            [0; 3]
        } else {
            cpu.argument_words(index)
        };
        assert_eq!(heap.argument_words(index), expected);
        // SAFETY: the copies and descriptor writes completed before the fence was signalled.
        let shown = unsafe { read_ptr.cast::<[u32; 8]>().add(index).read() };
        assert_eq!(
            shown,
            if index == 3 {
                [0; 8]
            } else {
                [words[0], words[1], words[2], words[3], 0, 0, 0, 0]
            }
        );
        assert_eq!(
            unsafe { stride_ptr.cast::<u32>().add(index).read() },
            [4, 32, 0, 0, 4][index]
        );
    }

    // The CPU entry the compare sees is the one staged with the job (#46).
    metal.write_buffer(&heap, 1, &b, b.base.wrapping_add(64), 256);
    assert!(
        metal
            .translate_guest(
                &heap,
                &GuestJob {
                    verify: true,
                    ..job
                }
            )
            .is_empty()
    );
    metal
        .submit_passes(
            &queue,
            &PassSubmission {
                waits: &[],
                passes: &[],
                signals: &[(&fence, 2)],
            },
        )
        .unwrap();
    assert!(metal.wait(&fence, 2, 5000));
    let report = poll();
    assert_eq!(report.matched, 2);
    assert_eq!(report.gpu_differs, 0);
    assert_eq!(report.size_differs, 1);
    assert!(report.cpu_pending.is_empty());
    assert_eq!(
        report.rejected.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
        [3]
    );
    assert_eq!(
        heap.argument_words(1)[2],
        256,
        "verify preserves the CPU entry"
    );
}

fn entry(index: u32, words: [u32; 4]) -> GuestEntry {
    let [check, lo, hi, count, kind] = checked_words([index, 1], words);
    let words = [VIEW_TAG, index, 1, check, lo, hi, count, kind];
    let mut slot = [0; 32];
    for (bytes, word) in slot.chunks_exact_mut(4).zip(words) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    GuestEntry { index, slot }
}

fn poll_feedback(
    metal: &Metal,
    heap: &Heap,
    ready: impl Fn(&GuestFeedback) -> bool,
) -> GuestFeedback {
    let started = Instant::now();
    loop {
        let feedback = metal.take_guest_feedback(heap);
        if ready(&feedback) {
            return feedback;
        }
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "guest feedback did not arrive"
        );
        std::thread::yield_now();
    }
}

/// `test` gets the heap, a verify job, and a writer that points heap entry 1 at a pool offset
/// (size 64), as a CPU mirror does. Entry 1's V# names offset 64; the setup points it at 256.
fn with_verify_job(
    metal: &Metal,
    test: impl FnOnce(&Heap, &GuestJob<'_, Buffer>, &dyn Fn(usize)),
) {
    const FIRST: u32 = 8;
    const PAGE: usize = 1 << 16;
    let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
    let (pool, base) = metal.host_buffer(PAGE).unwrap();
    let (table, ptr) = metal.host_buffer((4096 + 2) * 4).unwrap();
    // SAFETY: the table has room for its L1 and the selected page entry.
    unsafe {
        ptr.cast::<u32>().write(0);
        ptr.cast::<[u32; 2]>().add(2048).write([FIRST + 2, 0]);
    }
    metal.write_buffer(&heap, (FIRST + 2) as usize, &pool, base, PAGE as u32);
    metal.write_buffer(&heap, 1, &pool, base.wrapping_add(256), 64);
    let entries = [
        entry(0, buffer_words(32, 0, 64, buffer_dword3(true))),
        entry(1, buffer_words(64, 0, 64, buffer_dword3(true))),
    ];
    let point_entry_1 =
        |offset: usize| metal.write_buffer(&heap, 1, &pool, base.wrapping_add(offset), 64);
    test(
        &heap,
        &GuestJob {
            entries: &entries,
            table: Some(&table),
            pairs_first: FIRST,
            addresses: None,
            strides: None,
            verify: true,
        },
        &point_entry_1,
    );
}

fn submit_guest(metal: &Metal, heap: &Heap, job: &GuestJob<'_, Buffer>) -> GuestFeedback {
    assert!(metal.translate_guest(heap, job).is_empty());
    run_staged_guest(metal, heap)
}

/// Encodes and runs the staged guest jobs, then returns their feedback.
fn run_staged_guest(metal: &Metal, heap: &Heap) -> GuestFeedback {
    let queue = metal.create_queue().unwrap();
    let cb = queue.0.commandBuffer().unwrap();
    let order = Order::new(&metal.dev, false);
    metal
        .encode_guest(&cb, Some(&order), metal.guest.pending.take())
        .unwrap();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    metal.take_guest_feedback(heap)
}

#[test]
fn feedback_counts_each_reason() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    with_verify_job(&metal, |heap, job, _| {
        let feedback = submit_guest(&metal, heap, job);
        assert_eq!(feedback.matched, 0);
        assert_eq!(feedback.gpu_differs, 1);
        assert_eq!(feedback.size_differs, 0);
        assert_eq!(feedback.cpu_pending, [job.entries[0]]);
        assert!(feedback.rejected.is_empty());
        assert_eq!(feedback.differences.len(), 2);
        for (entry, kind) in job.entries.iter().zip([
            GuestDifferenceKind::CpuPending,
            GuestDifferenceKind::GpuDiffers,
        ]) {
            assert!(
                feedback
                    .differences
                    .iter()
                    .any(|d| d.entry == *entry && d.kind == kind)
            );
        }
    });
}

#[test]
fn verify_compares_the_cpu_entry_staged_with_the_job() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    with_verify_job(&metal, |heap, job, point_entry_1| {
        // This submission's mirror agrees with the V#.
        point_entry_1(64);
        assert!(metal.translate_guest(heap, job).is_empty());
        // The next submission's mirror rewrites the slot before the GPU runs this job (#46).
        point_entry_1(256);
        let feedback = run_staged_guest(&metal, heap);
        assert_eq!((feedback.matched, feedback.gpu_differs), (1, 0));
    });
}

#[test]
fn second_job_allocates_no_buffers() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    with_verify_job(&metal, |heap, job, _| {
        let allocated = || {
            metal
                .guest
                .pool
                .allocated
                .load(std::sync::atomic::Ordering::Relaxed)
        };
        assert_eq!(allocated(), 0);
        assert_eq!(submit_guest(&metal, heap, job).gpu_differs, 1);
        assert_eq!(allocated(), 3);
        assert_eq!(submit_guest(&metal, heap, job).gpu_differs, 1);
        assert_eq!(allocated(), 3);
    });
}

#[test]
fn fused_compute_pass_observes_translated_guest_descriptor() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    const FIRST: u32 = 8;
    const PAGE: usize = 1 << 16;
    let queue = metal.create_queue().unwrap();
    let fence = metal.create_fence(0).unwrap();
    let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
    let pool_mem = crate::mem::Region::new(PAGE, None).unwrap();
    let pool = metal.wrap_title_memory(pool_mem.ptr, PAGE).unwrap();
    metal.write_buffer(&heap, (FIRST + 2) as usize, &pool, pool.base, PAGE as u32);

    let (table, table_ptr) = metal.host_buffer((4096 + 2) * 4).unwrap();
    // SAFETY: table holds L1 and block 0 entry 0.
    unsafe {
        table_ptr.cast::<u32>().write(0);
        table_ptr.cast::<[u32; 2]>().add(2048).write([FIRST + 2, 0]);
    }
    let entries = [entry(0, buffer_words(128, 0, 256, buffer_dword3(true)))];
    let (addresses, _) = metal.host_buffer(32).unwrap();
    let (strides, _) = metal.host_buffer(HEAP_VIEWS as usize * 8).unwrap();
    let job = GuestJob {
        entries: &entries,
        table: Some(&table),
        pairs_first: FIRST,
        addresses: Some(&addresses),
        strides: Some(&strides),
        verify: false,
    };
    assert!(metal.translate_guest(&heap, &job).is_empty());

    let library = metal
        .dev
        .newLibraryWithSource_options_error(
            &NSString::from_str(
                "struct Entry { ulong gpu, texture, size; };
                 kernel void read_guest(device const Entry *heap [[buffer(0)]],
                                        constant ulong *out_addr [[buffer(2)]]) {
                     device ulong *out = (device ulong *)(*out_addr);
                     out[0] = heap[0].gpu;
                     out[1] = heap[0].size;
                 }",
            ),
            None,
        )
        .unwrap();
    let function = library.newFunctionWithName(&NSString::from_str("read_guest")).unwrap();
    let pipeline = crate::metal::Pipeline(
        metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap(),
        None,
        true,
        false,
        None,
    );
    let (out_buf, out_ptr) = metal.host_buffer(16).unwrap();
    let out_gpu = metal.gpu_address(&out_buf, out_ptr);
    let dispatch = crate::backend::Dispatch {
        pipeline: &pipeline,
        root: crate::backend::RootArgs::default().address(out_gpu),
        resources: vec![&out_buf],
        heaps: crate::backend::Heaps {
            resource: Some(&heap),
            sampler: None,
        },
        heap_access: crate::backend::HeapAccess::default(),
        root_heap_views: None,
        groups: [1, 1, 1],
        threads_per_group: [1, 1, 1],
        indirect: None,
        count: None,
        barrier_before: crate::backend::BarrierBefore::None,
    };
    metal
        .submit_passes(
            &queue,
            &PassSubmission {
                waits: &[],
                passes: &[Pass::Compute(&[dispatch])],
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
    assert!(metal.wait(&fence, 1, 5000));
    // SAFETY: fence completed; out_ptr holds two u64 values written by read_guest.
    let got = unsafe { out_ptr.cast::<[u64; 2]>().read() };
    assert_eq!(got, [metal.gpu_address(&pool, pool.base) + 128, 256]);
}

#[test]
fn compact_guest_descriptors_translate_and_report_fallbacks() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    const FIRST: u32 = 8;
    const PAGE: usize = 1 << 16;
    let queue = metal.create_queue().unwrap();
    let fence = metal.create_fence(0).unwrap();
    let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
    let pool_mem = crate::mem::Region::new(PAGE, None).unwrap();
    let pool = metal.wrap_title_memory(pool_mem.ptr, PAGE).unwrap();
    let pair = FIRST + 2;
    metal.write_buffer(&heap, pair as usize, &pool, pool.base, PAGE as u32);

    let (table, table_ptr) = metal.host_buffer((4096 + 2) * 4).unwrap();
    // SAFETY: table holds L1 and block 0 entry 0 at VA page 0.
    unsafe {
        table_ptr.cast::<u32>().write(0);
        table_ptr.cast::<[u32; 2]>().add(2048).write([pair, 0]);
    }
    let valid_v = buffer_words(128, 0, 256, buffer_dword3(true));
    let struct_v = buffer_words(256, 32, 4, buffer_dword3(false));
    let unmapped_v = buffer_words(0x1_0000, 0, 64, buffer_dword3(true));
    // Intentionally unsorted indices to verify compact path does not require sorted input.
    let entries = [
        GuestCompactEntry { index: 3, v: unmapped_v },
        GuestCompactEntry { index: 0, v: valid_v },
        GuestCompactEntry { index: 2, v: struct_v },
    ];
    let (addresses, addr_ptr) = metal.host_buffer(5 * 32).unwrap();
    let (strides, stride_ptr) = metal.host_buffer(HEAP_VIEWS as usize * 8).unwrap();
    let job = GuestCompactJob {
        entries: &entries,
        max_index: 3,
        table: Some(&table),
        pairs_first: FIRST,
        addresses: Some(&addresses),
        strides: Some(&strides),
    };
    assert!(metal.translate_guest_compact(&heap, &job).is_empty());
    metal
        .submit_passes(
            &queue,
            &PassSubmission {
                waits: &[],
                passes: &[],
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
    assert!(metal.wait(&fence, 1, 5000));
    let feedback = poll_feedback(&metal, &heap, |report| !report.rejected_compact.is_empty());
    assert_eq!(feedback.rejected_compact, vec![(3, unmapped_v)]);
    assert_eq!(heap.argument_words(0), [metal.gpu_address(&pool, pool.base) + 128, 0, 256]);
    assert_eq!(heap.argument_words(2), [metal.gpu_address(&pool, pool.base) + 256, 0, 128]);
    assert_eq!(heap.argument_words(3), [0; 3]);
    // SAFETY: fence completed and buffers cover indices 0..=3.
    unsafe {
        assert_eq!(addr_ptr.cast::<[u32; 8]>().read(), [valid_v[0], valid_v[1], valid_v[2], valid_v[3], 0, 0, 0, 0]);
        assert_eq!(stride_ptr.cast::<u32>().add(0).read(), 4);
        assert_eq!(stride_ptr.cast::<u32>().add(2).read(), 32);
        assert_eq!(stride_ptr.cast::<u32>().add(3).read(), 0);
    }
    assert_eq!(
        heap.guest.lookup_or_resolve(heap.buf(), 2),
        Some(Some((metal.gpu_address(&pool, pool.base) + 256, 128)))
    );
}

#[test]
fn guest_large_contiguous_buffer_above_4mib_translates() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    const FIRST: u32 = 8;
    const PAGES: usize = 80;
    const LEN: usize = PAGES << 16; // 5 MiB (> 4 MiB / 64 pages)
    let queue = metal.create_queue().unwrap();
    let fence = metal.create_fence(0).unwrap();
    let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
    let pool_mem = crate::mem::Region::new(LEN, None).unwrap();
    let pool = metal.wrap_title_memory(pool_mem.ptr, LEN).unwrap();
    let pair = FIRST + 2;
    metal.write_buffer(&heap, pair as usize, &pool, pool.base, LEN as u32);

    let (table, table_ptr) = metal.host_buffer((4096 + PAGES * 2) * 4).unwrap();
    // SAFETY: table has L1 + PAGES page entries.
    unsafe {
        table_ptr.cast::<u32>().write(0);
        for p in 0..PAGES {
            table_ptr.cast::<[u32; 2]>().add(2048 + p).write([pair, 0]);
        }
    }
    let v = buffer_words(1024, 0, (LEN - 1024) as u32, buffer_dword3(true));
    let entries = [GuestCompactEntry { index: 1, v }];
    let job = GuestCompactJob {
        entries: &entries,
        max_index: 1,
        table: Some(&table),
        pairs_first: FIRST,
        addresses: None,
        strides: None,
    };
    assert!(metal.translate_guest_compact(&heap, &job).is_empty());
    metal
        .submit_passes(
            &queue,
            &PassSubmission {
                waits: &[],
                passes: &[],
                signals: &[(&fence, 1)],
            },
        )
        .unwrap();
    assert!(metal.wait(&fence, 1, 5000));
    let feedback = metal.take_guest_feedback(&heap);
    assert!(feedback.rejected_compact.is_empty());
    let expected_gpu = metal.gpu_address(&pool, pool.base) + 1024;
    let expected_size = (LEN - 1024) as u32;
    assert_eq!(heap.argument_words(1), [expected_gpu, 0, u64::from(expected_size)]);
    assert_eq!(
        heap.guest.lookup_or_resolve(heap.buf(), 1),
        Some(Some((expected_gpu, expected_size)))
    );
}

#[test]
fn release_entries_drops_dense_allocations_without_zeroing_words() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
    let pool_mem = crate::mem::Region::new(4096, None).unwrap();
    let pool = metal.wrap_title_memory(pool_mem.ptr, 4096).unwrap();
    metal.write_buffer(&heap, 1, &pool, pool.base, 256);
    metal.write_buffer(&heap, 3, &pool, pool.base, 512);
    assert_eq!(heap.named_entries(), 2);
    let words1 = heap.argument_words(1);
    let words3 = heap.argument_words(3);

    metal.release_entries(&heap, &[1, 3]);
    assert_eq!(heap.named_entries(), 0);
    assert_eq!(heap.argument_words(1), words1);
    assert_eq!(heap.argument_words(3), words3);
}

/// Pairs 10 (pool A, 256 bytes), 12 (pool B) and 14 (never written) over pages 0, 1 and 2;
/// page 3 has no pair. `test` gets the heap and the table.
fn with_reject_table(metal: &Metal, test: impl FnOnce(&Heap, &Buffer, u32)) {
    const FIRST: u32 = 8;
    const PAGE: usize = 1 << 16;
    let heap = metal.create_heap(HeapKind::Resource, 16).unwrap();
    let (a, a_ptr) = metal.host_buffer(PAGE).unwrap();
    let (b, b_ptr) = metal.host_buffer(PAGE).unwrap();
    metal.write_buffer(&heap, (FIRST + 2) as usize, &a, a_ptr, 256);
    metal.write_buffer(&heap, (FIRST + 4) as usize, &b, b_ptr, PAGE as u32);
    let mut words = vec![0u32; 4096 + 8192];
    for entry in words[4096..].chunks_exact_mut(2) {
        entry[0] = FIRST;
    }
    for (page, pair) in [(0usize, FIRST + 2), (1, FIRST + 4), (2, FIRST + 6)] {
        words[4096 + 2 * page..4098 + 2 * page].copy_from_slice(&[pair, (page << 16) as u32]);
    }
    let (table, ptr) = metal.host_buffer(words.len() * 4).unwrap();
    // SAFETY: the table buffer is new and holds all words.
    unsafe { ptr.cast::<u32>().copy_from_nonoverlapping(words.as_ptr(), words.len()) };
    test(&heap, &table, FIRST);
}

#[test]
fn each_rejection_rule_reports_its_reason() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    with_reject_table(&metal, |heap, table, first| {
        let raw = |addr: u64, size: u32| buffer_words(addr, 0, size, buffer_dword3(true));
        let views = [
            (0, raw(32, 64)),
            (1, raw(0, 64)),
            (2, raw(0x3_0040, 64)),
            (3, raw(0xff00, 0x200)),
            (4, raw(0x2_0040, 64)),
            (5, raw(128, 256)),
        ];
        let entries = views.map(|(index, v)| GuestCompactEntry { index, v });
        let job = GuestCompactJob {
            entries: &entries,
            max_index: 5,
            table: Some(table),
            pairs_first: first,
            addresses: None,
            strides: None,
        };
        assert!(metal.translate_guest_compact(heap, &job).is_empty());
        let feedback = run_staged_guest(&metal, heap);
        let mut rejected = feedback.rejected_compact.clone();
        rejected.sort_unstable_by_key(|&(index, _)| index);
        assert_eq!(rejected, views[1..]);
        assert_eq!(feedback.reasons, [1; 5], "range, no pair, mixed, null pair, past end");
        assert_ne!(heap.argument_words(0)[0], 0);
    });
}

#[test]
fn the_kernel_rejects_exactly_what_the_cpu_rule_rejects() {
    use baremetal_backend::guest_descriptor::{check_vsharp, table_page};
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    const N: u32 = 4096;
    const FIRST: u32 = N;
    const PAGE: u32 = 1 << 16;
    let heap = metal.create_heap(HeapKind::Resource, (N + 16) as usize).unwrap();
    // Pair 2: 4 pages; pair 4: 3 pages and 100 bytes (short); pair 6: never written (null);
    // pair 8: 1 page.
    let (pool, pool_ptr) = metal.host_buffer(8 * PAGE as usize).unwrap();
    for (pair, size) in [(2, 4 * PAGE), (4, 3 * PAGE + 100), (8, PAGE)] {
        let at = pool_ptr.wrapping_add((pair as usize) << 16);
        metal.write_buffer(&heap, (FIRST + pair) as usize, &pool, at, size);
    }
    let mut words = vec![0u32; 4096 + 8192];
    for entry in words[4096..].chunks_exact_mut(2) {
        entry[0] = FIRST;
    }
    // Pages 0-3 pair 2, 4-7 pair 4, 8 pair 6, 9 none, 10 and 11 pair 8 at two starts (mixed),
    // 12 an odd index, 13 past the pairs, 14-15 pair 2 again at its own start.
    let pages: [(u32, u32); 16] = std::array::from_fn(|page| {
        let page = page as u32;
        match page {
            0..4 => (FIRST + 2, 0),
            4..8 => (FIRST + 4, 4 * PAGE),
            8 => (FIRST + 6, 8 * PAGE),
            9 => (FIRST, 0),
            10 | 11 => (FIRST + 8, page * PAGE),
            12 => (FIRST + 3, 12 * PAGE),
            13 => (FIRST + 600, 13 * PAGE),
            _ => (FIRST + 2, 14 * PAGE),
        }
    });
    for (page, (pair, start)) in pages.into_iter().enumerate() {
        words[4096 + 2 * page..4098 + 2 * page].copy_from_slice(&[pair, start]);
    }
    let (table, table_ptr) = metal.host_buffer(words.len() * 4).unwrap();
    // SAFETY: the table buffer is new and holds all words.
    unsafe { table_ptr.cast::<u32>().copy_from_nonoverlapping(words.as_ptr(), words.len()) };

    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let entries: Vec<_> = (0..N)
        .map(|index| {
            let addr = match next(16) {
                0 => 0,
                1 => 0xff_0000_0000 + next(1 << 20),
                _ => next(17 * u64::from(PAGE)),
            };
            let size = match next(4) {
                0 => next(64) as u32,
                1 => next(u64::from(PAGE)) as u32,
                _ => next(5 * u64::from(PAGE)) as u32,
            };
            let v = match next(3) {
                0 => buffer_words(addr, 0, size, buffer_dword3(true)),
                1 => buffer_words(addr, 16, size / 16, buffer_dword3(false)),
                _ => buffer_words(addr, 0, size / 16, CONSTANT_DWORD3),
            };
            GuestCompactEntry { index, v }
        })
        .collect();
    let job = GuestCompactJob {
        entries: &entries,
        max_index: N - 1,
        table: Some(&table),
        pairs_first: FIRST,
        addresses: None,
        strides: None,
    };
    assert!(metal.translate_guest_compact(&heap, &job).is_empty());
    let feedback = run_staged_guest(&metal, &heap);

    let mut reasons = [0u64; 5];
    let mut cpu_refused = Vec::new();
    for entry in &entries {
        let base = |pair: u32| {
            let [gpu, _, size] = heap.argument_words(pair as usize);
            (gpu, size)
        };
        let page = |a| table_page(&words, FIRST, a);
        match check_vsharp(entry.v, FIRST, FIRST + 16, page, base) {
            Ok((gpu, size)) => assert_eq!(heap.argument_words(entry.index as usize), [gpu, 0, size]),
            Err(reason) => {
                reasons[reason as usize] += 1;
                cpu_refused.push((entry.index, entry.v));
            }
        }
    }
    let mut gpu_refused = feedback.rejected_compact.clone();
    gpu_refused.sort_unstable_by_key(|&(index, _)| index);
    assert_eq!(gpu_refused, cpu_refused);
    assert_eq!(feedback.reasons, reasons);
    assert!(reasons.iter().all(|&n| n > 0), "every rule is exercised: {reasons:?}");
}

#[test]
fn pair_entries_follow_pool_chunks_switch() {
    assert_eq!(pair_entries_for(None), PAIR_ENTRIES);
    assert_eq!(pair_entries_for(Some("0")), PAIR_ENTRIES);
    assert_eq!(pair_entries_for(Some("1")), CHUNKED_PAIR_ENTRIES);
    assert_eq!(pair_entries_for(Some("2")), CHUNKED_PAIR_ENTRIES);
    assert_eq!(pair_entries_for(Some("3")), CHUNKED_PAIR_ENTRIES);
}

#[test]
fn explicit_null_vsharp_writes_zero_entry_without_rejection() {
    use baremetal_backend::guest_descriptor::{NULL_VSHARP, check_vsharp};
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    with_reject_table(&metal, |heap, table, first| {
        // Pre-populate slot 0 with a non-zero buffer entry so the GPU must actually overwrite it.
        let (buf, ptr) = metal.host_buffer(64).unwrap();
        metal.write_buffer(heap, 0, &buf, ptr, 64);
        assert_ne!(heap.argument_words(0)[0], 0);

        let entries = [
            GuestCompactEntry { index: 0, v: NULL_VSHARP },
            GuestCompactEntry { index: 1, v: buffer_words(0, 0, 64, buffer_dword3(true)) },
        ];
        let job = GuestCompactJob {
            entries: &entries,
            max_index: 1,
            table: Some(table),
            pairs_first: first,
            addresses: None,
            strides: None,
        };
        assert!(metal.translate_guest_compact(heap, &job).is_empty());
        let feedback = run_staged_guest(&metal, heap);
        assert_eq!(heap.argument_words(0), [0, 0, 0], "NULL_VSHARP must zero the GPU slot");
        assert_eq!(
            feedback.rejected_compact,
            vec![(1, entries[1].v)],
            "NULL_VSHARP must not reject while non-null addr==0 still rejects as Range"
        );
        assert_eq!(feedback.reasons, [1, 0, 0, 0, 0]);
        assert_eq!(check_vsharp(NULL_VSHARP, first, first + 16, |_| (first, 0), |_| (0, 0)), Ok((0, 0)));
    });
}
