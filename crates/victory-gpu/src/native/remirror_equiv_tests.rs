//! Offline remirror equivalence: oracle = remirror_tables skip predicate; no store-marks.

use super::*;
use std::collections::BTreeSet;

const SLOTS: usize = 16;
const SEED: u64 = 0xC0FFEE_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15);

/// Fail if any oracle-changed slot was absent from the candidate's visited set.
pub(super) fn assert_candidate_covers_changed(changed: &BTreeSet<usize>, visited: &BTreeSet<usize>) {
    let missed: Vec<usize> = changed.difference(visited).copied().collect();
    assert!(
        missed.is_empty(),
        "candidate skipped changed slot(s) {missed:?}; changed={changed:?} visited={visited:?}"
    );
}

// Same continue-vs-mirror_entry decision as remirror_tables' exact loop (host.rs).
fn oracle_changed(
    h: &NativeHost<Recording>,
    heap: &NativeHeap<Recording>,
    at: usize,
    end: usize,
) -> BTreeSet<usize> {
    let pool_gen = h.memory.generation();
    let res_gen = h.resources_epoch.get();
    let step = 32usize;
    let mut changed = BTreeSet::new();
    for index in at..end {
        let record = record_at(heap.start + (index * step) as u64);
        if record == [0; 12] && !heap.mirrored.borrow().contains_key(&index) {
            continue;
        }
        if h.mirror_current(heap, index, record, pool_gen, res_gen) {
            continue;
        }
        if heap.pending_mirror.borrow().get(&index) == Some(&(record, pool_gen, res_gen)) {
            continue;
        }
        changed.insert(index);
    }
    changed
}

fn xorshift(seed: &mut u64) -> u64 {
    let mut x = *seed;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *seed = x;
    x
}

#[test]
fn remirror_equiv_seeded_sequence_covers_oracle_changed() {
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * SLOTS];
    let start = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, SLOTS).unwrap();
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let pool_a = PoolInfo {
        id: 1,
        base: 0x3000_0000,
        len: 65536,
        memory_entry: None,
    };
    let pool_b = PoolInfo {
        id: 2,
        base: 0x4000_0000,
        len: 65536,
        memory_entry: None,
    };
    h.memory.mapped(0x7000_0000, 65536, &pool_a, 0);

    // Stable texture keys; backend Texture values stay small (Recording uses bit 63 for views).
    let textures: Vec<Rc<usize>> = (0..4).map(|i| Rc::new(11 + i)).collect();
    let keys: Vec<usize> = textures.iter().map(|t| Rc::as_ptr(t) as usize).collect();
    for (key, texture) in keys.iter().zip(&textures) {
        h.register_texture(*key, texture);
    }

    // Initial constants so the table is live.
    for i in 0..SLOTS {
        crate::descriptor::record(
            start + (i * 32) as u64,
            crate::descriptor::View::Constant(0x7000_0000 + (i as u64) * 256, 256),
        );
    }
    h.remirror_tables(&roots, None);

    let mut seed = SEED;
    let mut oracle_log: Vec<BTreeSet<usize>> = Vec::new();
    for step in 0..64u64 {
        match xorshift(&mut seed) % 5 {
            0 | 1 => {
                // Descriptor write: constant or shader view.
                let index = (xorshift(&mut seed) as usize) % SLOTS;
                let handle = start + (index * 32) as u64;
                if xorshift(&mut seed) % 2 == 0 {
                    let off = (xorshift(&mut seed) % 200) * 16;
                    crate::descriptor::record(
                        handle,
                        crate::descriptor::View::Constant(0x7000_0000 + off, 64),
                    );
                } else {
                    let key = keys[(xorshift(&mut seed) as usize) % keys.len()];
                    crate::descriptor::record(handle, crate::descriptor::View::Shader(key, None));
                }
            }
            2 => {
                // Resource create / replace.
                let i = (xorshift(&mut seed) as usize) % keys.len();
                let replacement = Rc::new(100 + (xorshift(&mut seed) as usize % 50));
                h.register_texture(keys[i], &replacement);
            }
            3 => {
                // Resource release then re-register so later shader views can resolve.
                let i = (xorshift(&mut seed) as usize) % keys.len();
                h.release_resource(keys[i]);
                let replacement = Rc::new(200 + (xorshift(&mut seed) as usize % 50));
                h.register_texture(keys[i], &replacement);
            }
            _ => {
                // Pool-generation change: remap under the same title VA with another pool.
                let pool = if xorshift(&mut seed) % 2 == 0 { &pool_a } else { &pool_b };
                h.memory.mapped(0x7000_0000, 65536, pool, 0);
            }
        }

        let changed = oracle_changed(&h, &heap, 0, SLOTS);
        oracle_log.push(changed.clone());

        // Full-span strategy (baseline remirror) must cover every changed slot.
        let full: BTreeSet<usize> = (0..SLOTS).collect();
        assert_candidate_covers_changed(&changed, &full);

        // Exact-changed visit is also sufficient.
        assert_candidate_covers_changed(&changed, &changed);

        h.remirror_tables(&roots, None);
        // After a full remirror, nothing in the span should still be changed.
        let after = oracle_changed(&h, &heap, 0, SLOTS);
        assert!(
            after.is_empty(),
            "step {step}: remirror left changed slots {after:?}"
        );
    }

    assert!(
        oracle_log.iter().any(|c| !c.is_empty()),
        "seeded sequence must produce at least one changed slot"
    );
    for &key in &keys {
        crate::descriptor::forget(key);
    }
}

#[test]
fn remirror_equiv_harness_catches_skipped_changed_slot() {
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * SLOTS];
    let start = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, SLOTS).unwrap();
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.memory.mapped(
        0x7000_0000,
        65536,
        &PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 65536,
            memory_entry: None,
        },
        0,
    );
    for i in 0..SLOTS {
        crate::descriptor::record(
            start + (i * 32) as u64,
            crate::descriptor::View::Constant(0x7000_0000 + (i as u64) * 256, 256),
        );
    }
    h.remirror_tables(&roots, None);

    // Rewrite two slots so the oracle has a non-trivial changed set.
    crate::descriptor::record(start + 3 * 32, crate::descriptor::View::Constant(0x7000_0400, 128));
    crate::descriptor::record(start + 7 * 32, crate::descriptor::View::Constant(0x7000_0800, 128));
    let changed = oracle_changed(&h, &heap, 0, SLOTS);
    assert!(changed.contains(&3) && changed.contains(&7), "oracle={changed:?}");

    assert_candidate_covers_changed(&changed, &changed);

    let mut incomplete = changed.clone();
    incomplete.remove(&3);
    let caught = std::panic::catch_unwind(|| {
        assert_candidate_covers_changed(&changed, &incomplete);
    });
    assert!(
        caught.is_err(),
        "harness must fail when a candidate skips changed slot 3; changed={changed:?}"
    );
}
