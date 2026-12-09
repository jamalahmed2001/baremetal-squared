use super::*;
use crate::native::host::mirror_tests::Recording;
use baremetal_formats::texture::{Desc, Swizzle};

#[test]
fn barrier_ownership_stops_unloaded_and_watch_uploads_until_cpu_write() {
    let _guard = switch::force(switch::BARRIER_OWNERSHIP);
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 4,
        height: 4,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let size = layout.size as usize;
    let mut mem_rt = vec![0x11u8; size];
    let mut mem_uav = vec![0x22u8; size];
    let mut mem_late = vec![0x33u8; size];
    let make_info = |ptr: *const u8, flags: u32| TextureInfo {
        dimension: Dimension::Tex2d,
        format: 26,
        width: 4,
        height: 4,
        depth_or_layers: 1,
        flags,
        layout: layout.clone(),
        memory: ptr,
        size,
    };

    let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    t.texture_created(
        1,
        make_info(mem_rt.as_ptr(), RENDER_TARGET | UNORDERED_ACCESS),
    );
    t.texture_created(2, make_info(mem_uav.as_ptr(), UNORDERED_ACCESS));
    t.texture_created(3, make_info(mem_late.as_ptr(), UNORDERED_ACCESS));

    assert!(t.realize(1));
    assert!(t.realize(2));
    t.gpu_owned_by_barrier(1);
    t.gpu_owned_by_barrier(2);
    t.gpu_owned_by_barrier(3);
    assert!(t.realize(3));

    mem_rt.fill(0xaa);
    mem_uav.fill(0xbb);
    mem_late.fill(0xcc);
    t.sync_dirty_without_probe_deadline();

    for key in [1, 2, 3] {
        assert_eq!(
            t.uploads_of(key),
            0,
            "texture {key} should not upload once barrier-owned"
        );
        assert!(
            t.jobs(vec![key]).is_empty(),
            "texture {key} should have no sync jobs"
        );
    }

    // A CPU write restores watching and uploads subsequent changes.
    t.cpu_wrote_texture(2, false);
    let before = t.uploads_of(2);
    mem_uav.fill(0xdd);
    let jobs = t.jobs(vec![2]);
    assert_eq!(jobs.len(), 1);
    t.sync(jobs);
    assert_eq!(t.uploads_of(2), before + 1);

    // Post-write `Unmap` (`unmapped = true`) uploads without a prior pre-write `Map`.
    mem_late.fill(0xee);
    t.cpu_wrote_texture(3, true);
    t.sync_dirty_without_probe_deadline();
    assert_eq!(t.uploads_of(3), 1, "Unmap-only CPU write must upload");

    // A barrier-owned texture sharing memory/shape with an existing non-RT texture skips
    // `identical_copy` so it is not aliased to the memory-watched owner.
    t.texture_created(4, make_info(mem_rt.as_ptr(), UNORDERED_ACCESS));
    assert!(t.realize(4));
    mem_rt.fill(0xf1);
    t.texture_created(5, make_info(mem_rt.as_ptr(), UNORDERED_ACCESS));
    t.gpu_owned_by_barrier(5);
    assert!(t.realize(5));
    mem_rt.fill(0xf2);
    t.sync_dirty_without_probe_deadline();
    assert_eq!(
        t.uploads_of(5),
        0,
        "pre-realize barrier-owned texture must not share identical_copy"
    );
}

/// #489: after an `Unmap` of a barrier-owned sampled texture its host texture still holds
/// what the GPU wrote, so the levels the CPU wrote as zeros must be uploaded as zeros, not
/// skipped as "still zero in a fresh host texture".
#[test]
fn unmap_of_a_gpu_written_texture_uploads_its_zero_levels() {
    let _guard = switch::force(switch::BARRIER_OWNERSHIP);
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 8,
        height: 8,
        depth: 1,
        mips: 2,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let size = layout.size as usize;
    // Key 1: the CPU writes zeros over all of it. Key 2: texels in level 0, zeros in level 1.
    let blank = vec![0u8; size];
    let mut half = vec![0u8; size];
    half[layout.mips[0].offset as usize..layout.slice_size as usize].fill(0x5a);
    let info = |memory: *const u8| TextureInfo {
        dimension: Dimension::Tex2d,
        format: 28,
        width: 8,
        height: 8,
        depth_or_layers: 1,
        flags: 0,
        layout: layout.clone(),
        memory,
        size,
    };
    let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    t.texture_created(1, info(blank.as_ptr()));
    t.texture_created(2, info(half.as_ptr()));
    for key in [1, 2] {
        assert!(t.realize(key));
        // An enhanced barrier from `UNDEFINED`: the GPU writes every level from here on.
        t.gpu_owned_by_barrier(key);
    }
    t.sync_dirty_without_probe_deadline();
    assert!(
        t.host.backend.take_texture_uploads().is_empty(),
        "GPU-owned: nothing uploaded"
    );

    // A post-write `Unmap` with no pre-write `Map` seen.
    t.cpu_wrote_texture(1, true);
    t.cpu_wrote_texture(2, true);
    t.sync_dirty_without_probe_deadline();
    let uploads = t.host.backend.take_texture_uploads();
    for (key, zero) in [(1, [true, true]), (2, [false, true])] {
        let host = *t.textures[&key].texture;
        let mut levels: Vec<_> = uploads
            .iter()
            .filter(|u| u.0 == host)
            .map(|u| (u.1, u.3))
            .collect();
        levels.sort_unstable();
        assert_eq!(
            levels,
            [(0, zero[0]), (1, zero[1])],
            "texture {key}: every level replaces what the GPU wrote"
        );
    }
}

#[test]
fn unmapped_leading_mips_trims_and_upgrades_when_mapped() {
    let (t, serial) = trimmed_2d_upgrade(false);
    assert_ne!(t.textures[&1].serial, serial);
    assert_eq!(t.textures[&1].dropped, 0);
    assert!(!t.trimmed.contains(&1));
    assert_eq!(t.host.dropped_count(1), 0);
}

/// A GPU-written texture keeps its host texture on upgrade: a fresh one would lose what the
/// GPU wrote (#528).
#[test]
fn upgrade_of_a_gpu_written_trimmed_texture_keeps_its_host_texture() {
    let (t, serial) = trimmed_2d_upgrade(true);
    assert_eq!(t.textures[&1].serial, serial);
    assert_eq!(t.textures[&1].dropped, 2);
    assert!(t.textures[&1].gpu_written);
    assert!(t.trimmed.contains(&1));
    assert_eq!(t.host.dropped_count(1), 2);
}

/// Trims a 2D texture, maps its leading mips, and runs the upgrade; returns the title and the
/// texture's serial before it.
fn trimmed_2d_upgrade(gpu_written: bool) -> (Title<Recording>, u64) {
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use baremetal_formats::texture::{Desc, Swizzle};

    let pools = Arc::new(PoolTable::default());
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth: 1,
        mips: 4,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    })
    .unwrap();
    let size = layout.size as usize;
    let pool_mem = vec![0u8; size + 0x20000];
    let pool = PoolInfo {
        id: 1,
        base: pool_mem.as_ptr() as usize,
        len: pool_mem.len(),
        memory_entry: None,
    };
    pools.pool_created(&pool);

    let va = 0x4_0000_0000usize;
    let mip1_off = layout.mips[1].offset as usize;
    // Map only the coarse tail [0 .. mip1_off); leading mips 0 and 1 are unmapped.
    pools.mapped(va, mip1_off, &pool, 0);

    let info = TextureInfo {
        dimension: Dimension::Tex2d,
        format: 28,
        width: 512,
        height: 512,
        depth_or_layers: 1,
        flags: 0,
        layout,
        memory: va as *const u8,
        size,
    };
    assert_eq!(unmapped_leading_mips(&info, &pools), 2);

    let mut t = Title::new(Recording::default(), pools.clone());
    t.texture_created(1, info.clone());
    assert!(t.realize(1));
    assert_eq!(t.textures[&1].dropped, 2);
    assert!(t.trimmed.contains(&1));
    assert_eq!(t.host.dropped_count(1), 2);
    if gpu_written {
        t.gpu_written(1);
    }
    let serial = t.textures[&1].serial;

    // Map mips 0..2 as well; upgrade_trimmed_textures recreates it with 0 dropped mips,
    // unless the GPU wrote it.
    pools.mapped(va + mip1_off, size - mip1_off, &pool, mip1_off);
    t.upgrade_trimmed_textures();
    (t, serial)
}

fn aliased_texture_pair() -> (Title<Recording>, TextureInfo, TextureInfo, Vec<u8>) {
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use baremetal_formats::texture::{Desc, Swizzle};

    let pools = Arc::new(PoolTable::default());
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 64,
        height: 64,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let size = layout.size as usize;
    let pool_mem = vec![0u8; size];
    let pool = PoolInfo {
        id: 7,
        base: pool_mem.as_ptr() as usize,
        len: pool_mem.len(),
        memory_entry: None,
    };
    pools.pool_created(&pool);
    let va1 = 0x5_0000_0000usize;
    let va2 = 0x6_0000_0000usize;
    pools.mapped(va1, size, &pool, 0);
    pools.mapped(va2, size, &pool, 0);

    let make = |va: usize| TextureInfo {
        dimension: Dimension::Tex2d,
        format: 28,
        width: 64,
        height: 64,
        depth_or_layers: 1,
        flags: 0,
        layout: layout.clone(),
        memory: va as *const u8,
        size,
    };
    (
        Title::new(Recording::default(), pools),
        make(va1),
        make(va2),
        pool_mem,
    )
}

#[test]
fn inherited_copy_can_be_found_and_original_address_reused() {
    let (mut t, owner, heir, _pool_memory) = aliased_texture_pair();
    let owner_at = owner.memory as usize;
    let heir_at = heir.memory as usize;
    t.texture_created(1, owner.clone());
    t.texture_created(2, heir.clone());
    assert!(t.realize(1));
    assert!(t.realize(2));
    assert_eq!(t.owner_of(2), 1);

    t.texture_released(1);
    let found_heir = t.identical_copy(&heir, None);
    let watched_at = watch(|w| w.entries.get(&2).map(|entry| entry.0));
    let heir_pool_keys = t.at_pool.get(&(7, 0)).cloned();

    t.texture_released(2);
    t.texture_created(3, owner);
    assert!(t.realize(3));
    assert_eq!(
        t.at_memory.get(&owner_at).map(Vec::as_slice),
        Some(&[3][..])
    );
    assert!(!t.at_memory.contains_key(&heir_at));
    assert_eq!(t.at_pool.get(&(7, 0)).map(Vec::as_slice), Some(&[3][..]));
    assert_eq!(found_heir, Some(2));
    assert_eq!(watched_at, Some(heir_at));
    assert_eq!(heir_pool_keys, Some(vec![2]));
    t.texture_released(3);
}

#[test]
fn unmapped_heir_loses_pool_origin_and_splits_remaining_alias() {
    use crate::native::memory::PoolObserver;

    let (mut t, owner, heir, _pool_memory) = aliased_texture_pair();
    t.texture_created(1, owner.clone());
    t.texture_created(2, heir.clone());
    t.texture_created(3, owner);
    assert!(t.realize(1));
    assert!(t.realize(2));
    assert!(t.realize(3));
    assert_eq!(t.owner_of(2), 1);
    assert_eq!(t.owner_of(3), 1);
    t.refresh_pool_aliases();

    t.host.memory().unmapped(heir.memory as usize, heir.size);
    t.texture_released(1);
    let promoted_origin = t.textures[&2].pool_origin;
    t.refresh_pool_aliases();
    assert_eq!(t.owner_of(3), 3, "the old pool alias has its own copy");
    assert_eq!(promoted_origin, None, "the heir is unmapped at promotion");
    t.texture_released(2);
    t.texture_released(3);
}

#[test]
fn keep_to_budget_evicts_cold_heap_textures_after_retired_epoch() {
    use baremetal_formats::texture::{Desc, Swizzle};

    let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 64,
        height: 64,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let mem = vec![0u8; layout.size as usize];
    t.texture_created(
        1,
        TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags: 0,
            layout,
            memory: mem.as_ptr(),
            size: mem.len(),
        },
    );
    assert!(t.realize(1));
    let heap = t
        .host
        .heap(baremetal_backend::resources::HeapKind::Resource, 0x1000, 4)
        .unwrap();
    heap.shows(0, Some(1));
    assert!(t.host.texture_in_use(1));
    t.set_texture_budget(1);
    t.retired_epoch = 5;
    t.textures.get_mut(&1).unwrap().last_named_epoch = 4;

    // By default (`cold_heap_evict == false`), a shown-but-never-named heap texture survives
    // `keep_to_budget` and refreshes `used` so compute dispatches / missed bindless reads stay safe.
    t.budget.serial = 200;
    t.budget.next_check = 0;
    t.keep_to_budget();
    assert!(
        t.textures.contains_key(&1),
        "shown texture survives when cold_heap_evict is off"
    );
    assert_eq!(t.textures[&1].used, 201);

    // Under `cold_heap_evict = true`, not yet idle for 128 submissions: stays.
    t.cold_heap_evict = true;
    t.budget.serial = 210;
    t.budget.next_check = 0;
    t.keep_to_budget();
    assert!(
        t.textures.contains_key(&1),
        "recently used heap texture stays"
    );

    // Advance past COLD_HEAP_IDLE (128).
    t.budget.serial = 400;
    t.budget.next_check = 0;
    t.keep_to_budget();
    assert!(
        !t.textures.contains_key(&1),
        "cold heap texture after retired epoch is evicted"
    );
    assert!(t.host.is_evicted(1));
}

#[test]
fn names_wanted_fires_on_the_same_submission_as_keep_to_budget_recheck() {
    use baremetal_formats::texture::{Desc, Swizzle};

    let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 64,
        height: 64,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let mem = vec![0u8; layout.size as usize];
    t.texture_created(
        1,
        TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags: 0,
            layout,
            memory: mem.as_ptr(),
            size: mem.len(),
        },
    );
    assert!(t.realize(1));
    t.set_texture_budget(1);
    t.budget.serial = 63;
    t.budget.next_check = 64;
    // `names_wanted` runs before `keep_to_budget` increments `serial` to 64.
    assert!(
        t.names_wanted(),
        "names_wanted must fire on the submission that checks budget"
    );
}

#[test]
fn pending_epochs_retires_under_budget_without_unbounded_growth() {
    use baremetal_backend::backend::ComputeBackend as _;

    let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    let fence = Rc::new(t.host.backend.create_fence(0).unwrap());
    t.host.backend.signal(&fence, 5);
    t.pending_epochs.push_back((1, vec![(fence.clone(), 3)]));
    t.pending_epochs.push_back((2, vec![(fence, 5)]));
    // Budget is 0 (under budget), so `check` is false, yet `keep_to_budget` still retires.
    t.keep_to_budget();
    assert!(t.pending_epochs.is_empty());
    assert_eq!(t.retired_epoch, 2);
}

#[test]
fn held_piece_stamps_last_named_epoch_at_execution_not_submission() {
    use crate::native::list::NativeList;
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use crate::native::title::Wait;
    use baremetal_formats::texture::{Desc, Swizzle};

    let pools = Arc::new(PoolTable::default());
    let mut gate_page = vec![0u8; 0x10000];
    let pool = PoolInfo {
        id: 1,
        base: gate_page.as_ptr() as usize,
        len: gate_page.len(),
        memory_entry: None,
    };
    pools.pool_created(&pool);
    let gate_va = 0x7_0000_0000usize;
    pools.mapped(gate_va, gate_page.len(), &pool, 0);

    let mut t = Title::new(Recording::default(), pools);
    t.cold_heap_evict = true;
    t.set_texture_budget(1);
    assert!(t.ensure_queue(0x100).is_ok());

    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 64,
        height: 64,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let mem = vec![0u8; layout.size as usize];
    t.texture_created(
        1,
        TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags: 0,
            layout,
            memory: mem.as_ptr(),
            size: mem.len(),
        },
    );
    assert!(t.realize(1));

    // Put a held segment on queue 0x100 waiting on a mapped memory value, and advance
    // `gpu_epoch` while it is still held.
    let wait = Wait {
        address: gate_va as u64,
        bytes: 4,
        comparison: 3, // EQUAL
        reference: 1,
        mask: u64::MAX,
    };
    t.submit_synced(0x100, vec![(NativeList::default(), vec![wait])]);
    t.gpu_epoch = 10;
    assert_eq!(
        t.textures[&1].last_named_epoch, 0,
        "not stamped while still held"
    );

    // Satisfy the wait and pump: execution advances `gpu_epoch` to 11 and records pending_epochs.
    gate_page[..4].copy_from_slice(&1u32.to_le_bytes());
    t.pump();
    assert_eq!(t.gpu_epoch, 11);
    assert_eq!(t.pending_epochs.back().map(|(e, _)| *e), Some(11));
}

#[test]
fn pool_alias_share_splits_when_remapped_to_different_pages() {
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use baremetal_formats::texture::{Desc, Swizzle};

    let pools = Arc::new(PoolTable::default());
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 64,
        height: 64,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let size = layout.size as usize;
    let pool_mem1 = vec![0u8; size];
    let pool_mem2 = vec![1u8; size];
    let pool1 = PoolInfo {
        id: 7,
        base: pool_mem1.as_ptr() as usize,
        len: size,
        memory_entry: None,
    };
    let pool2 = PoolInfo {
        id: 8,
        base: pool_mem2.as_ptr() as usize,
        len: size,
        memory_entry: None,
    };
    pools.pool_created(&pool1);
    pools.pool_created(&pool2);
    let va1 = 0x5_0000_0000usize;
    let va2 = 0x6_0000_0000usize;
    pools.mapped(va1, size, &pool1, 0);
    pools.mapped(va2, size, &pool1, 0);

    let mut t = Title::new(Recording::default(), pools.clone());
    let make = |va: usize| TextureInfo {
        dimension: Dimension::Tex2d,
        format: 28,
        width: 64,
        height: 64,
        depth_or_layers: 1,
        flags: 0,
        layout: layout.clone(),
        memory: va as *const u8,
        size,
    };
    t.texture_created(1, make(va1));
    t.texture_created(2, make(va2));
    assert!(t.realize(1));
    assert!(t.realize(2));
    assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1));

    // Remap va2 to pool2: `refresh_pool_aliases` must split key 2 onto its own host texture.
    pools.mapped(va2, size, &pool2, 0);
    t.refresh_pool_aliases();
    assert!(
        !t.copies_of.contains_key(&2),
        "remapped alias must no longer share owner 1"
    );
    assert!(
        t.textures.contains_key(&2),
        "remapped alias gets its own host texture"
    );
}

/// `refresh_pool_aliases` checks again only the textures over ranges whose mappings changed
/// since its last look: a remap elsewhere asks no texture's pool ranges, and a share whose
/// owner was remapped, not the share itself, is still split.
#[test]
fn pool_alias_refresh_checks_only_textures_over_changed_ranges() {
    use crate::native::memory::{POOL_RANGES_ASKED, PoolInfo, PoolObserver, PoolTable};
    use baremetal_formats::texture::{Desc, Swizzle};

    let pools = Arc::new(PoolTable::default());
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 64,
        height: 64,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let size = layout.size as usize;
    let pool_mem1 = vec![0u8; 8 * size];
    let pool_mem2 = vec![1u8; size];
    let pool1 = PoolInfo {
        id: 7,
        base: pool_mem1.as_ptr() as usize,
        len: 8 * size,
        memory_entry: None,
    };
    let pool2 = PoolInfo {
        id: 8,
        base: pool_mem2.as_ptr() as usize,
        len: size,
        memory_entry: None,
    };
    pools.pool_created(&pool1);
    pools.pool_created(&pool2);
    // Owners 1 and 3..=6 over their own pages of pool 1; 2 aliases 1's pages at another address.
    let va = |i: usize| 0x5_0000_0000usize + i * 0x1000_0000;
    pools.mapped(va(1), size, &pool1, 0);
    pools.mapped(va(2), size, &pool1, 0);
    for i in 3..=6 {
        pools.mapped(va(i), size, &pool1, i * size);
    }
    let mut t = Title::new(Recording::default(), pools.clone());
    let make = |va: usize| TextureInfo {
        dimension: Dimension::Tex2d,
        format: 28,
        width: 64,
        height: 64,
        depth_or_layers: 1,
        flags: 0,
        layout: layout.clone(),
        memory: va as *const u8,
        size,
    };
    for i in 1..=6 {
        t.texture_created(i, make(va(i)));
        assert!(t.realize(i));
    }
    assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1));
    t.refresh_pool_aliases();

    // A mapping no texture is over: nothing to check.
    pools.mapped(va(9), size, &pool2, 0);
    let asked = POOL_RANGES_ASKED.with(std::cell::Cell::get);
    t.refresh_pool_aliases();
    assert_eq!(
        POOL_RANGES_ASKED.with(std::cell::Cell::get) - asked,
        0,
        "no texture is over the change"
    );
    assert_eq!(
        t.copies_of.get(&2).map(|&(o, _)| o),
        Some(1),
        "the share stays"
    );

    // The owner's pages move to pool 2: its share is checked again and split.
    pools.mapped(va(1), size, &pool2, 0);
    let asked = POOL_RANGES_ASKED.with(std::cell::Cell::get);
    t.refresh_pool_aliases();
    // The owner, its share, and the share made again on its own pages (`realize`).
    assert_eq!(
        POOL_RANGES_ASKED.with(std::cell::Cell::get) - asked,
        3,
        "the owner and its share only"
    );
    assert!(
        !t.copies_of.contains_key(&2),
        "the share of a remapped owner goes"
    );
    assert!(t.textures.contains_key(&2), "and gets its own host texture");
    assert_eq!(
        t.textures[&1].pool_origin,
        Some((8, 0)),
        "the owner's origin follows its pages"
    );
}
