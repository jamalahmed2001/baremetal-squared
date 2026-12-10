//! Integration: GPU descriptor translate verify vs CPU write_buffer/clear_entry.

use baremetal_backend::backend::ComputeBackend;
use baremetal_backend::guest_descriptor::{GpuDescSlots, PoolMapEntry};
use baremetal_backend::resources::{HeapKind, ResourceBackend};
use baremetal_metal::metal::Metal;
use super::super::memory::{PoolInfo, PoolObserver};
use super::mirror_tests::Recording;
use super::*;
use crate::native::command_verify::PrepMode;

const CBV_TAG_16: u16 = u16::from_le_bytes(*b"vC");
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
const PLACED_TAG_16: u16 = u16::from_le_bytes(*b"vP");
const RAW_SLOT: usize = 32;

fn encode_cbv(title_va: u64, size: u32) -> [u32; 3] {
    [
        u32::from(CBV_TAG_16) | (((title_va >> 32) as u32) << 16),
        title_va as u32,
        size,
    ]
}

fn write_raw(raw: &mut [u8], slot: usize, words: [u32; 3]) {
    let off = slot * RAW_SLOT;
    for (n, w) in words.iter().enumerate() {
        raw[off + n * 4..][..4].copy_from_slice(&w.to_le_bytes());
    }
}

#[test]
fn gpu_desc_translate_verify_mixed_slots_match_cpu_remirror() {
    let metal = Metal::new().expect("Metal");
    const N: usize = 256;
    let (pool_host, pool_base) = metal.host_buffer(128 * 1024).expect("pool");
    let pool_entry = PoolMapEntry {
        title_va: 0x0000_1000_0000,
        len: 128 * 1024,
        metal_gpu_va: metal.gpu_address(&pool_host, pool_base as *const u8),
    };
    let heap = metal.create_heap(HeapKind::Resource, N).expect("heap");
    let (raw_buf, raw_ptr) = metal.host_buffer(N * RAW_SLOT).expect("raw");

    let mut expect_fallback = vec![false; N];
    // SAFETY: exclusive host buffer before GPU encode.
    let raw_bytes = unsafe { std::slice::from_raw_parts_mut(raw_ptr, N * RAW_SLOT) };
    for slot in 0..N {
        match slot % 6 {
            0 | 1 => {
                let offset = ((slot * 64) % 60_000) as u64;
                write_raw(raw_bytes, slot, encode_cbv(pool_entry.title_va + offset, 64));
                let title = unsafe { pool_base.add(offset as usize) };
                metal.write_buffer(&heap, slot, &pool_host, title, 64);
            }
            2 => {
                write_raw(raw_bytes, slot, [0, 0, 0]);
                metal.clear_entry(&heap, slot);
            }
            3 => {
                write_raw(raw_bytes, slot, [0xDEAD_BEEF, 0xCAFE_BABE, 0x1122_3344]);
                metal.clear_entry(&heap, slot);
            }
            4 => {
                write_raw(raw_bytes, slot, [VIEW_TAG, slot as u32, 7]);
                expect_fallback[slot] = true;
            }
            _ => {
                write_raw(
                    raw_bytes,
                    slot,
                    [u32::from(PLACED_TAG_16) | (1 << 16), 0, 3],
                );
                expect_fallback[slot] = true;
            }
        }
    }

    let cpu_words: Vec<[u64; 3]> = (0..N).map(|slot| heap.argument_words(slot)).collect();
    let mut mask = vec![0xFFu8; N];
    assert!(
        metal.gpu_translate_descriptors_inner(
            &heap,
            &raw_buf,
            0,
            GpuDescSlots::Range {
                base: 0,
                count: N as u32,
            },
            &[pool_entry],
            &mut mask,
            true,
            Some(&cpu_words),
        ),
        "GPU translate verify should run"
    );
    let fb = metal.take_gpu_desc_feedback();
    assert_eq!(fb.differs, 0, "mismatches={fb:?}");
    assert!(fb.matched > 0);
    for slot in 0..N {
        if expect_fallback[slot] {
            assert_eq!(mask[slot], 1, "slot {slot} must fallback");
        } else {
            assert_eq!(mask[slot], 0, "slot {slot} should be GPU-handled");
        }
    }
    let _ = raw_buf;
}

#[test]
fn gpu_desc_translate_verify_at_nonzero_pool_offset() {
    let metal = Metal::new().expect("Metal");
    const N: usize = 64;
    const RAW_OFF: usize = 0x400;
    let (pool_host, pool_base) = metal.host_buffer(64 * 1024).expect("cbv pool");
    let pool_entry = PoolMapEntry {
        title_va: 0x0000_2000_0000,
        len: 64 * 1024,
        metal_gpu_va: metal.gpu_address(&pool_host, pool_base as *const u8),
    };
    let heap = metal.create_heap(HeapKind::Resource, N).expect("heap");
    let (raw_buf, raw_ptr) = metal.host_buffer(RAW_OFF + N * RAW_SLOT).expect("raw");
    // SAFETY: exclusive host buffer.
    let raw_bytes = unsafe { std::slice::from_raw_parts_mut(raw_ptr, RAW_OFF + N * RAW_SLOT) };
    raw_bytes[..RAW_OFF].fill(0xEE);
    let heap_raw = &mut raw_bytes[RAW_OFF..];

    let mut cpu_words = Vec::with_capacity(N);
    for slot in 0..N {
        match slot % 3 {
            0 => {
                let offset = (slot * 48) as u64 % 30_000;
                write_raw(heap_raw, slot, encode_cbv(pool_entry.title_va + offset, 64));
                let title = unsafe { pool_base.add(offset as usize) };
                metal.write_buffer(&heap, slot, &pool_host, title, 64);
            }
            1 => {
                write_raw(heap_raw, slot, [0, 0, 0]);
                metal.clear_entry(&heap, slot);
            }
            _ => {
                write_raw(heap_raw, slot, [0x1111_2222, 0x3333_4444, 0x5555_6666]);
                metal.clear_entry(&heap, slot);
            }
        }
        cpu_words.push(heap.argument_words(slot));
    }

    let indices: Vec<u32> = (0..N as u32).collect();
    let mut mask = vec![0xFFu8; N];
    assert!(metal.gpu_translate_descriptors_inner(
        &heap,
        &raw_buf,
        RAW_OFF as u64,
        GpuDescSlots::Indices(&indices),
        &[pool_entry],
        &mut mask,
        true,
        Some(&cpu_words),
    ));
    let fb = metal.take_gpu_desc_feedback();
    assert_eq!(fb.differs, 0, "nonzero offset mismatches={fb:?}");
    assert_eq!(fb.matched, N as u64);
    assert!(mask.iter().all(|&b| b == 0));
}

#[test]
fn gpu_desc_stage_skips_cpu_writes_for_handled_candidates() {
    // Recording mocks GPU translate success; remirror must skip write_buffer/clear_entry for
    // ≥16 GPU candidates while still updating MirrorStamp / null_slots.
    const N: usize = 32;
    const RAW_OFF: usize = 0x400;
    const CBV_BASE: u64 = 0x7000_0000;

    let mut recording = Recording::default();
    recording.gpu_translate = Cell::new(true);
    let mut h = NativeHost::new(recording);
    h.set_gpu_desc_translate_for_tests(PrepMode::On);
    h.dense_entries = true;
    h.fast_buffers = true;
    h.quick_run = quick_run::Switch::new(PrepMode::On);

    // Descriptor-heap records live at pool.base + 0x400 (non-zero raw_byte_offset).
    let mut records = vec![0u32; (RAW_OFF / 4) + N * 8];
    let pool_base = records.as_mut_ptr() as usize;
    let heap_start = (pool_base + RAW_OFF) as u64;
    let desc_pool = PoolInfo {
        id: 42,
        base: pool_base,
        len: records.len() * 4,
        memory_entry: None,
    };
    h.memory.pool_created(&desc_pool);
    h.memory.mapped(heap_start as usize, N * RAW_SLOT, &desc_pool, RAW_OFF);

    let cbv_pool = PoolInfo {
        id: 43,
        base: CBV_BASE as usize,
        len: 64 * 1024,
        memory_entry: None,
    };
    h.memory.pool_created(&cbv_pool);
    h.memory.mapped(CBV_BASE as usize, cbv_pool.len, &cbv_pool, 0);

    let heap = h.heap(HeapKind::Resource, heap_start, N).unwrap();
    // Title records must be inline "vC" (not VIEW_TAG Constant) for is_gpu_candidate.
    for i in 0..N {
        let title_va = CBV_BASE + i as u64 * 64;
        let words = encode_cbv(title_va, 64);
        let off = RAW_OFF / 4 + i * 8;
        records[off] = words[0];
        records[off + 1] = words[1];
        records[off + 2] = words[2];
    }

    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding {
        table_entries: vec![(0, N)],
        ..Binding::default()
    };
    h.release_generation.set(h.memory.generation());
    h.clean_tables.invalidate(heap.start, 0, N);
    h.bust_seen_tables();

    let writes_before = h.backend.writes.get();
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(
        h.backend.writes.get(),
        writes_before,
        "GPU-handled inline-CBV slots must skip write_buffer"
    );
    assert_eq!(heap.mirrored.borrow().len(), N, "MirrorStamp bookkeeping must update");
    for i in 0..N {
        assert!(heap.mirrored.borrow().contains_key(&i), "slot {i} stamped");
        assert!(!heap.null_slots.borrow().is_set(i), "CBV clears null bit");
    }

    // Second pass: empty records → Nothing::Empty; clear_entry skipped, null_slots set.
    for i in 0..N {
        let off = RAW_OFF / 4 + i * 8;
        records[off..off + 3].fill(0);
    }
    heap.mirrored.borrow_mut().clear();
    heap.null_slots.borrow_mut().clear_all();
    h.clean_tables.invalidate(heap.start, 0, N);
    h.bust_seen_tables();
    let writes_before = h.backend.writes.get();
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(
        h.backend.writes.get(),
        writes_before,
        "GPU-handled empty slots must skip clear_entry"
    );
    for i in 0..N {
        assert!(
            heap.null_slots.borrow().is_set(i),
            "slot {i} null_slots bit must be set"
        );
    }
}

#[test]
fn gpu_desc_stage_and_verify_on_guest_heap_nonzero_offset() {
    // Guest heap + GPU_DESC_TRANSLATE On/Verify at raw offset 0x400 (quick indices ≠ guest slots).
    const N: usize = 32;
    const RAW_OFF: usize = 0x400;
    const CBV_BASE: u64 = 0x7100_0000;

    let mut recording = Recording::default();
    recording.gpu_translate = Cell::new(true);
    let mut h = NativeHost::new(recording);
    h.set_guest_mode_on_for_tests();
    h.set_gpu_desc_translate_for_tests(PrepMode::On);
    h.dense_entries = true;
    h.fast_buffers = true;
    h.quick_run = quick_run::Switch::new(PrepMode::On);

    let mut records = vec![0u32; (RAW_OFF / 4) + N * 8];
    let pool_base = records.as_mut_ptr() as usize;
    let heap_start = (pool_base + RAW_OFF) as u64;
    let desc_pool = PoolInfo {
        id: 52,
        base: pool_base,
        len: records.len() * 4,
        memory_entry: None,
    };
    h.memory.pool_created(&desc_pool);
    h.memory.mapped(heap_start as usize, N * RAW_SLOT, &desc_pool, RAW_OFF);

    let cbv_pool = PoolInfo {
        id: 53,
        base: CBV_BASE as usize,
        len: 64 * 1024,
        memory_entry: None,
    };
    h.memory.pool_created(&cbv_pool);
    h.memory.mapped(CBV_BASE as usize, cbv_pool.len, &cbv_pool, 0);

    let heap = h.heap(HeapKind::Resource, heap_start, N).unwrap();
    assert!(h.guest_heap(&heap), "guest resource heap must be active");
    for i in 0..N {
        let title_va = CBV_BASE + i as u64 * 64;
        let words = encode_cbv(title_va, 64);
        let off = RAW_OFF / 4 + i * 8;
        records[off] = words[0];
        records[off + 1] = words[1];
        records[off + 2] = words[2];
    }

    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding {
        table_entries: vec![(0, N)],
        ..Binding::default()
    };
    h.release_generation.set(h.memory.generation());
    h.clean_tables.invalidate(heap.start, 0, N);
    h.bust_seen_tables();

    let writes_before = h.backend.writes.get();
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(
        h.backend.writes.get(),
        writes_before,
        "guest heap + GPU_DESC_TRANSLATE=1 must stage and skip write_buffer"
    );
    assert_eq!(heap.mirrored.borrow().len(), N);
    for i in 0..N {
        assert!(heap.mirrored.borrow().contains_key(&i), "slot {i} stamped");
        assert!(!heap.null_slots.borrow().is_set(i), "CBV clears null bit");
    }

    // Empty overwrite + verify mode: CPU remirrors, then GPU verify runs on the guest heap.
    for i in 0..N {
        let off = RAW_OFF / 4 + i * 8;
        records[off..off + 3].fill(0);
    }
    heap.mirrored.borrow_mut().clear();
    heap.null_slots.borrow_mut().clear_all();
    h.set_gpu_desc_translate_for_tests(PrepMode::Verify);
    h.clean_tables.invalidate(heap.start, 0, N);
    h.bust_seen_tables();
    h.remirror_tables(&roots, Some(&binding));
    for i in 0..N {
        assert!(
            heap.null_slots.borrow().is_set(i),
            "verify on guest heap: slot {i} null_slots"
        );
    }
}
