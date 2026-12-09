//! Integration: GPU descriptor translate verify vs CPU write_buffer/clear_entry.

use baremetal_backend::backend::ComputeBackend;
use baremetal_backend::guest_descriptor::{GpuDescSlots, PoolMapEntry};
use baremetal_backend::resources::{HeapKind, ResourceBackend};
use baremetal_metal::metal::Metal;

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
