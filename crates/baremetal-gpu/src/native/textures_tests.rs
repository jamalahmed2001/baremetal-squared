use super::*;

#[test]
fn covered_clear_history_is_bounded_and_keeps_exemptions() {
    let mut h = CoveredHistory::default();
    assert!(h.may_cover(1, 2));
    h.record(1, 2);
    assert!(h.may_cover(2, 1), "a query is not a new title placement");
    assert!(!h.placed_over(2, 1));
    for i in 3..2 * CoveredHistory::LIMIT + 3 {
        assert!(h.may_cover(i, 0));
        h.record(i, 0);
    }
    assert_eq!(h.released.len(), CoveredHistory::LIMIT);
    assert_eq!(
        h.order.len(),
        CoveredHistory::LIMIT,
        "streaming rotates recent history only"
    );
    assert!(!h.may_cover(1, 2) && !h.may_cover(2, 1));
    assert_eq!(h.ping_pong, 1);
    // Every reverse displacement exempts its pair, however many there are: one left out
    // would be cleared by turns, a live texture reading null each time.
    for i in 3..3 * CoveredHistory::LIMIT + 3 {
        h.record(i, 0);
        assert!(!h.placed_over(0, i), "pair {i}");
        assert!(!h.may_cover(i, 0) && !h.may_cover(0, i));
    }
    assert_eq!(h.exemptions(), 3 * CoveredHistory::LIMIT + 1);
    assert!(
        h.may_cover(usize::MAX, 0),
        "exemptions do not disable clearing of other pairs"
    );
    assert!(h.placed_over(usize::MAX, 0));
    assert!(
        !h.may_cover(1, 2) && !h.may_cover(2, 1),
        "existing exemptions survive"
    );
    // A view placed or copied before it was cleared exempts its pair too, once.
    h.exempt(7, usize::MAX - 1);
    h.exempt(7, usize::MAX - 1);
    assert!(!h.may_cover(usize::MAX - 1, 7));
    assert_eq!(h.copied, 1);
    // Views released with their pool take their pairs along.
    h.forget(&FastSet::from_iter([0]));
    assert_eq!(h.exemptions(), 2);
    assert!(h.may_cover(5, 0) && !h.may_cover(1, 2));

    // A history full of exemptions still lets the real clearing path release a shown copy.
    let mut f = super::super::host::mirror_tests::CoveredCopies::new();
    f.title.covered_history = h;
    let old = f.place(0, 32);
    let heap = f.show(old);
    let weak = Rc::downgrade(&f.title.host.texture_at(old).unwrap());
    f.place(0x800, 16);
    assert!(f.title.covered.contains_key(&old));
    f.title.sync_dirty();
    assert!(weak.upgrade().is_none() && f.title.host.is_covered(old));
    assert!(!heap.shows_texture(old));
    assert_eq!(heap.heap.borrow()[&0], (0, 0));
}

#[test]
fn unmapped_level_bytes_counts_only_wholly_unmapped_levels() {
    use baremetal_formats::texture::{Desc, Swizzle};

    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 4,
        height: 4,
        depth: 1,
        mips: 3,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let mem = [0u8; 256];
    let info = TextureInfo {
        dimension: Dimension::Tex2d,
        format: 28,
        width: 4,
        height: 4,
        depth_or_layers: 1,
        flags: 0,
        layout: layout.clone(),
        memory: mem.as_ptr(),
        size: mem.len(),
    };
    let span = |m: usize| {
        layout.mips[m].pitch as u64
            * layout.mips[m].rows as u64
            * u64::from(layout.mips[m].depth_pitch.max(1))
    };
    // Only level 0's range is mapped; levels 1 and 2 are wholly unmapped.
    let mapped_len = |at: usize, len: usize| {
        let at0 = mem.as_ptr() as usize + layout.mips[0].offset as usize;
        usize::from(at >= at0 && at + len <= at0 + span(0) as usize) * len
    };
    let (levels, bytes) = unmapped_level_bytes(&info, mapped_len);
    assert_eq!(levels, 2);
    assert_eq!(bytes, span(1) + span(2));
    // Everything mapped: nothing counts.
    assert_eq!(unmapped_level_bytes(&info, |_, len| len), (0, 0));
    // Nothing mapped: every level counts.
    assert_eq!(
        unmapped_level_bytes(&info, |_, _| 0),
        (3, span(0) + span(1) + span(2))
    );
}

#[test]
fn sync_keys_include_overlaps_once_and_keep_unloaded_first() {
    let unloaded = (0..20_000).collect();
    let dirty = (10_000..30_000).collect();
    let mut keys = keys_to_sync(&unloaded, &dirty);

    let (first, rest) = keys.split_at_mut(unloaded.len());
    first.sort_unstable();
    rest.sort_unstable();
    assert!(first.iter().copied().eq(0..20_000));
    assert!(rest.iter().copied().eq(20_000..30_000));
}

#[test]
fn sync_keys_empty_and_one_sided_match_full_merge() {
    let empty = FastSet::default();
    let dirty: FastSet<usize> = (0..100).collect();
    let unloaded: FastSet<usize> = (50..150).collect();

    assert!(keys_to_sync(&empty, &empty).is_empty());

    let mut only_dirty = keys_to_sync(&empty, &dirty);
    only_dirty.sort_unstable();
    assert!(only_dirty.iter().copied().eq(0..100));

    let mut only_unloaded = keys_to_sync(&unloaded, &empty);
    only_unloaded.sort_unstable();
    assert!(only_unloaded.iter().copied().eq(50..150));

    let mut both = keys_to_sync(&unloaded, &dirty);
    let (first, rest) = both.split_at_mut(unloaded.len());
    first.sort_unstable();
    rest.sort_unstable();
    assert!(first.iter().copied().eq(50..150));
    assert!(rest.iter().copied().eq(0..50));
}

fn watched(entries: impl IntoIterator<Item = (usize, (usize, usize, bool, u64))>) -> Watched {
    Watched::new(Some(Watch {
        entries: entries.into_iter().collect(),
        ..Default::default()
    }))
}

fn dirty_this_round(watched: &Watched) -> std::collections::HashSet<usize> {
    let _ = scan_round(watched, &mut [0; 2], true);
    watch_in(watched, |w| std::mem::take(&mut w.dirty).into_iter().collect())
}

fn seen(watched: &Watched) -> FastMap<usize, crate::native::content_hash::Hash> {
    watch_in(watched, |w| w.seen.iter().map(|(&k, &v)| (k, v)).collect())
}

#[test]
fn scanner_forgets_removed_keys_and_reports_them_when_they_reappear() {
    let bytes = [1u8, 2, 3];
    let entry = (bytes.as_ptr() as usize, bytes.len(), false, 0);
    let w = watched([(1, entry), (2, entry)]);

    assert_eq!(dirty_this_round(&w), [1, 2].into());
    assert!(dirty_this_round(&w).is_empty());

    watch_in(&w, |w| w.entries.remove(&1));
    assert!(dirty_this_round(&w).is_empty());
    assert_eq!(
        seen(&w),
        FastMap::from_iter([(2, crate::native::content_hash::hash(&bytes))])
    );

    watch_in(&w, |w| w.entries.insert(1, entry));
    assert_eq!(dirty_this_round(&w), [1].into());
}

/// The trace's counts: a target's first reading is its baseline, a texture's first is a change.
#[test]
fn a_scanner_round_counts_targets_apart_from_textures() {
    let mut target = [3u8; 4];
    let texture = [5u8; 2];
    let w = watched([
        (1, (target.as_ptr() as usize, target.len(), true, 0)),
        (2, (texture.as_ptr() as usize, texture.len(), false, 0)),
    ]);
    assert_eq!(
        scan_round(&w, &mut [0; 2], true),
        RoundCount {
            targets: [1, 4, 0],
            textures: [1, 2, 1]
        }
    );
    target[0] = 4;
    assert_eq!(
        scan_round(&w, &mut [0; 2], true),
        RoundCount {
            targets: [1, 4, 1],
            textures: [1, 2, 0]
        }
    );
    // By default (`BAREMETAL_SCAN_TARGETS` off) targets are not read at all.
    target[0] = 5;
    assert_eq!(
        scan_round(&w, &mut [0; 2], false),
        RoundCount {
            targets: [0, 0, 0],
            textures: [1, 2, 0]
        }
    );
}

#[test]
fn scanner_uses_the_first_render_target_hash_as_its_baseline() {
    let mut bytes = [3u8];
    let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), true, 0))]);
    assert!(dirty_this_round(&w).is_empty());
    assert_eq!(seen(&w)[&1], crate::native::content_hash::hash(&bytes));

    bytes[0] = 4;
    assert_eq!(dirty_this_round(&w), [1].into());
    assert_eq!(seen(&w)[&1], crate::native::content_hash::hash(&bytes));
}

/// What a submission read whole is what the scanner compares with: it reports the write after
/// it, not that content once more.
#[test]
fn scanner_compares_with_what_a_submission_read() {
    let mut bytes = [3u8];
    let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), false, 0))]);
    assert_eq!(dirty_this_round(&w), [1].into());
    bytes[0] = 4;
    // A submission read it meanwhile (`sync_apply`).
    watch_in(&w, |w| {
        w.seen.insert(1, crate::native::content_hash::hash(&bytes))
    });
    assert!(dirty_this_round(&w).is_empty());
    bytes[0] = 5;
    assert_eq!(dirty_this_round(&w), [1].into());
}

/// A render target released and made again under the same key (an object's address is used
/// again) starts over: its first sight is its baseline. Compared with the old texture's hash
/// it counted as written, and its memory was uploaded over what the GPU had drawn into it.
#[test]
fn scanner_starts_over_for_a_render_target_made_again_under_a_released_key() {
    let mut bytes = [3u8];
    let entry = |serial| (bytes.as_ptr() as usize, bytes.len(), true, serial);
    let (old, new) = (entry(0), entry(1));
    let w = watched([(1, old)]);
    assert!(dirty_this_round(&w).is_empty());
    assert_eq!(seen(&w)[&1], crate::native::content_hash::hash(&bytes));

    // Released and made again between two rounds, its memory holding something else by then.
    watch_in(&w, |w| {
        w.released(1);
        w.entries.insert(1, new);
    });
    bytes[0] = 6;
    assert!(
        dirty_this_round(&w).is_empty(),
        "the new texture's first sight is not a change"
    );
    assert_eq!(seen(&w)[&1], crate::native::content_hash::hash(&bytes));
    bytes[0] = 7;
    assert_eq!(
        dirty_this_round(&w),
        [1].into(),
        "a write into it after that is"
    );
}

#[test]
fn copy_back_initializes_the_hash_and_preserves_later_title_writes() {
    use crate::native::host::mirror_tests::Recording;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_formats::texture::{Desc, Swizzle};

    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 1,
        height: 1,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let mut memory = vec![0u8; layout.size as usize];
    let base = memory.as_mut_ptr() as usize;
    let size = memory.len();
    let pool = PoolInfo {
        id: 1,
        base,
        len: size,
        memory_entry: None,
    };
    let pools = Arc::new(PoolTable::default());
    pools.mapped(base, size, &pool, 0);
    let mapped_at = pools
        .with_linear_mapping(base as u64, size as u64, |_, _, version| version)
        .unwrap();
    let mut t = Title::new(Recording::default(), pools);
    let key = 1;
    t.texture_created(
        key,
        TextureInfo {
            dimension: Dimension::Tex2d,
            format: 41,
            width: 1,
            height: 1,
            depth_or_layers: 1,
            flags: RENDER_TARGET | UNORDERED_ACCESS,
            layout,
            memory: base as *const u8,
            size,
        },
    );
    assert!(t.realize(key));
    assert_eq!(t.textures[&key].last, None);
    let target = BackTarget {
        key,
        serial: t.textures[&key].serial,
        mapped_at,
    };

    t.host.backend.texture_readback = Some(vec![0x31; 4]);
    t.write_back(target);
    let first_copy = memory.clone();
    let first_hash = t.textures[&key].last;

    memory.fill(0x5a);
    t.host.backend.texture_readback = Some(vec![0x62; 4]);
    t.write_back(target);
    let last = t.textures[&key].last;
    t.texture_released(key);

    assert_eq!(first_copy[..4], [0x31; 4]);
    assert_eq!(first_hash, Some(crate::native::content_hash::hash(&first_copy)));
    assert!(memory.iter().all(|&b| b == 0x5a));
    assert_eq!(last, first_hash);
}

#[test]
fn water_readback_selects_the_four_windows_texture_kinds() {
    use baremetal_formats::texture::{Desc, Swizzle};

    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 1,
        height: 1,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let mut info = TextureInfo {
        dimension: Dimension::Tex2d,
        format: 0,
        width: 0,
        height: 0,
        depth_or_layers: 1,
        flags: UNORDERED_ACCESS,
        layout,
        memory: std::ptr::null(),
        size: 4,
    };
    for (width, height, format) in [(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)] {
        (info.width, info.height, info.format) = (width, height, format);
        assert!(BackMode::Water.includes(&info));
        assert!(!BackMode::Off.includes(&info));
    }
    (info.width, info.height, info.format) = (256, 256, 41);
    info.flags = RENDER_TARGET | UNORDERED_ACCESS;
    assert!(BackMode::Water.includes(&info));
    assert!(!BackMode::All.includes(&info));
    info.flags = RENDER_TARGET;
    assert!(!BackMode::Water.includes(&info));
    info.flags = UNORDERED_ACCESS;
    info.depth_or_layers = 2;
    assert!(!BackMode::Water.includes(&info));
    info.depth_or_layers = 1;
    info.format = 28;
    assert!(!BackMode::Water.includes(&info));
    assert!(BackMode::All.includes(&info));
}

#[test]
fn water_height_readback_alignment_applies_only_to_render_xor() {
    use baremetal_formats::texture::{Desc, Swizzle};

    let desc = Desc {
        dimension: Dimension::Tex2d,
        width: 256,
        height: 256,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::SW_64KB_R_X,
    };
    let mut info = TextureInfo {
        dimension: Dimension::Tex2d,
        format: 41,
        width: 256,
        height: 256,
        depth_or_layers: 1,
        flags: UNORDERED_ACCESS,
        layout: Layout::new(&desc).unwrap(),
        memory: std::ptr::without_provenance(0x10000),
        size: 256 * 256 * 4,
    };
    assert!(BackMode::Water.includes(&info));
    assert!(BackMode::accepts_layout(&info, true));
    info.memory = std::ptr::without_provenance(0x10100);
    assert!(!BackMode::accepts_layout(&info, true));
    assert!(BackMode::accepts_layout(&info, false));
    info.layout = Layout::new(&Desc {
        swizzle: Swizzle::LINEAR,
        ..desc
    })
    .unwrap();
    assert!(BackMode::accepts_layout(&info, true));
}

/// Every mip, array slice and depth slice goes up and comes back where it was: 1D, 2D and 3D,
/// element sizes 1 to 8, the shapes a world run names (#46).
#[test]
fn download_undoes_upload_for_every_mip_and_slice() {
    use baremetal_formats::texture::{Desc, Swizzle};
    let Some(metal) = baremetal_metal::msc::test_resource(baremetal_metal::metal::Metal::new())
    else {
        return;
    };
    use Dimension::{Tex1d, Tex2d, Tex3d};
    // (dimension, DXGI format, element bytes, width, height, depth or layers, mips)
    let shapes = [
        (Tex1d, 28, 4, 256, 1, 1, 1),
        (Tex2d, 61, 1, 128, 64, 1, 5),
        (Tex2d, 10, 8, 256, 256, 1, 9),
        (Tex2d, 41, 4, 64, 64, 4, 6),
        (Tex3d, 41, 4, 256, 256, 16, 1),
        (Tex3d, 17, 8, 64, 64, 64, 1),
        (Tex3d, 28, 4, 32, 32, 32, 6),
    ];
    let mut ran = 0;
    for (dimension, format, element_bytes, width, height, depth, mips) in shapes {
        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_4KB_S,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D_X,
        ] {
            let what =
                format!("{dimension:?} {format} {width}x{height}x{depth} mips {mips} {swizzle:?}");
            let desc = Desc {
                dimension,
                width,
                height,
                depth,
                mips,
                element_bytes,
                block: 1,
                samples: 1,
                swizzle,
            };
            // Not every mode exists for every shape.
            let Ok(layout) = Layout::new(&desc) else {
                continue;
            };
            let mut want = vec![0u8; layout.size as usize];
            let slices = if dimension == Tex3d { 1 } else { layout.slices };
            let tiled = (0..layout.mips.len() as u32).all(|mip| {
                let m = &layout.mips[mip as usize];
                let row = (m.width * element_bytes) as usize;
                let pitch = row * m.height as usize;
                (0..slices).all(|slice| {
                    let n = pitch * layout.subresource_depth(mip).max(1) as usize;
                    let linear: Vec<u8> = (0..n)
                        .map(|i| (i % 251) as u8 ^ (mip * 37 + slice * 11) as u8)
                        .collect();
                    layout
                        .tile(&mut want, mip, slice, &linear, row, pitch)
                        .is_ok()
                })
            });
            if !tiled {
                continue;
            }
            let info = TextureInfo {
                dimension,
                format,
                width,
                height,
                depth_or_layers: depth,
                flags: UNORDERED_ACCESS,
                size: want.len(),
                layout,
                memory: std::ptr::null(),
            };
            let tex = metal.create_texture(&info.desc().unwrap()).unwrap();
            upload(&metal, &tex, &info, &want).unwrap();
            let mut got = vec![0u8; want.len()];
            download(&metal, &tex, &info, &mut got).unwrap();
            let at = got.iter().zip(&want).position(|(a, b)| a != b);
            assert!(at.is_none(), "{what}: differs first at byte {at:?}");
            eprintln!("round trip: {what}");
            ran += 1;
        }
    }
    // Linear at least, for each shape.
    assert!(ran >= shapes.len(), "{ran}");
}

#[test]
fn from_host_undoes_to_host() {
    let title: Vec<u8> = (0..=255).collect();
    for format in [28, 115] {
        let mut texels = title.clone();
        to_host(format, &mut texels);
        from_host(format, &mut texels);
        assert_eq!(texels, title, "{format}");
    }
}

/// A read the host refused leaves the buffer as it was: that is not taken for texels, which
/// can be any bytes.
#[test]
fn a_refused_read_is_not_taken_for_texels() {
    let mut out = vec![0u8; 64];
    assert!(!read_checked(&mut out, |_| {}), "refused");
    for fill in [0, 0xA5, 0x5A] {
        assert!(
            read_checked(&mut out, |o| o.fill(fill)),
            "texels that are all {fill:#x}"
        );
        assert!(out.iter().all(|&b| b == fill), "{fill:#x}");
    }
    assert!(read_checked(&mut out, |o| o[63] = 1), "one byte written");
}

#[test]
fn an_inaccessible_megabyte_takes_one_failed_read_and_one_region_query() {
    use baremetal_metal::mem::Region;
    use baremetal_platform::mem::{Protect, next_region, protect};

    let len = 1 << 20;
    let memory = Region::new(len, None).unwrap();
    // SAFETY: the test owns this entire mapping until the reader finishes.
    unsafe { protect(memory.ptr, len, Protect::NO_ACCESS) }.unwrap();
    let mut out = vec![0xff; len];
    let (mut reads, mut queries) = (0, 0);
    read_texture_chunk(
        memory.ptr,
        &mut out,
        false,
        |at, out| {
            reads += 1;
            crate::native::safe_read(at, out)
        },
        |at| {
            queries += 1;
            next_region(at)
        },
    );
    assert!(out.iter().all(|&b| b == 0));
    assert_eq!((reads, queries), (1, 1));
}

#[test]
fn a_region_that_changes_after_the_query_still_preserves_readable_pages() {
    use baremetal_metal::mem::Region;
    use baremetal_platform::mem::{Protect, next_region, page_size, protect};

    let page = page_size();
    let memory = Region::new(4 * page, None).unwrap();
    // SAFETY: the test owns all four pages and writes them before changing protection.
    unsafe {
        memory.ptr.write_bytes(0x72, 4 * page);
        protect(memory.ptr, page, Protect::NO_ACCESS).unwrap();
    }
    let mut out = vec![0xff; 4 * page - 2];
    read_texture_chunk(
        memory.ptr.wrapping_add(1),
        &mut out,
        false,
        crate::native::safe_read,
        |at| {
            let region = next_region(at);
            if at == memory.ptr.addr() + page {
                // SAFETY: the third page is ours. Revoke access just after querying the span.
                unsafe { protect(memory.ptr.add(2 * page), page, Protect::NO_ACCESS) }.unwrap();
            }
            region
        },
    );
    for (offset, &byte) in out.iter().enumerate() {
        let readable = matches!((offset + 1) / page, 1 | 3);
        assert_eq!(byte, if readable { 0x72 } else { 0 });
    }
}

#[test]
fn a_texture_read_preserves_texels_on_both_sides_of_an_unreadable_page() {
    use baremetal_metal::mem::Region;
    use baremetal_platform::mem::{Protect, page_size, protect};

    let page = page_size();
    let memory = Region::new(3 * page, None).unwrap();
    // SAFETY: all three pages belong to this test. Protect only the middle one after filling it.
    unsafe {
        memory.ptr.write_bytes(0x31, 2 * page);
        memory.ptr.add(2 * page).write_bytes(0x72, page);
        protect(memory.ptr.add(page), page, Protect::NO_ACCESS).unwrap();
    }
    let start = memory.ptr.wrapping_add(page - 7);
    let mut expected = vec![0; 7 + page + 11];
    expected[..7].fill(0x31);
    expected[7 + page..].fill(0x72);

    let bytes = read_memory(start, expected.len());
    assert_eq!(&bytes[..7], &expected[..7]);
    assert!(bytes[7..7 + page].iter().all(|&b| b == 0));
    assert_eq!(&bytes[7 + page..], &expected[7 + page..]);
    let mut scratch = vec![0xff; expected.len()];
    assert_eq!(
        probe_hash(
            None,
            start as usize,
            expected.len(),
            None,
            true,
            false,
            &mut scratch
        ),
        crate::native::content_hash::hash(&expected)
    );
}

#[test]
fn probe_hash_detects_writes_in_sampled_and_whole_modes() {
    let mut mem = vec![0u8; 16 * 4096];
    let mut scratch = Vec::new();
    let h0_sampled = probe_hash(
        None,
        mem.as_ptr() as usize,
        mem.len(),
        None,
        false,
        false,
        &mut scratch,
    );
    let h0_whole = probe_hash(
        None,
        mem.as_ptr() as usize,
        mem.len(),
        None,
        true,
        false,
        &mut scratch,
    );
    // Flip a byte in the first sampled window.
    mem[42] = 0xAB;
    let h1_sampled = probe_hash(
        None,
        mem.as_ptr() as usize,
        mem.len(),
        None,
        false,
        false,
        &mut scratch,
    );
    let h1_whole = probe_hash(
        None,
        mem.as_ptr() as usize,
        mem.len(),
        None,
        true,
        false,
        &mut scratch,
    );
    assert_ne!(h0_sampled, h1_sampled);
    assert_ne!(h0_whole, h1_whole);
    // Flip a byte outside sampled windows: whole mode catches it.
    mem[42] = 0;
    mem[1000] = 0xCD;
    assert_ne!(
        h0_whole,
        probe_hash(
            None,
            mem.as_ptr() as usize,
            mem.len(),
            None,
            true,
            false,
            &mut scratch
        )
    );
}

#[test]
fn mip_aware_probes_catch_tail_and_coarse_mips_in_reverse_mip_layout() {
    use baremetal_formats::texture::{Desc, PipeConfig, Swizzle};

    // 1024x1024 BC7 (16 B per 4x4 block), 11 mips, 64 KiB XOR-swizzled with non-zero pipe-bank XOR:
    // mips 4..10 sit in the 64 KiB mip tail (past byte 0x400, leaving 0..256 permanently zero),
    // mips 3..1 sit in [64 KiB .. 0.25 * size), and mip 0 occupies the top 75% of the buffer.
    let desc = Desc {
        dimension: Dimension::Tex2d,
        width: 1024,
        height: 1024,
        depth: 1,
        mips: 11,
        element_bytes: 16,
        block: 4,
        samples: 1,
        swizzle: Swizzle::SW_64KB_S_X,
    };
    let layout = Layout::new(&desc)
        .unwrap()
        .with_pipe_bank_xor(0x1b, PipeConfig::DEFAULT);
    let mut tiled = vec![0u8; layout.size as usize];
    let mut scratch = Vec::new();
    assert!(!probe_nonzero(
        None,
        tiled.as_ptr() as usize,
        tiled.len(),
        &layout,
        &mut scratch
    ));

    // Tile only the smallest 1x1 mip (`mip = 10`) into the 64 KiB tail while mip 0 stays zero:
    // `probe_nonzero` must catch it on the next submission despite `(size / 2) & !4095` and
    // `0..256` both being zero.
    layout
        .tile(&mut tiled, 10, 0, &[0x5au8; 16], 16, 16)
        .unwrap();
    assert_eq!(
        &tiled[..256],
        &[0u8; 256],
        "tail padding at 0..256 stays zero"
    );
    assert!(
        probe_nonzero(None, tiled.as_ptr() as usize, tiled.len(), &layout, &mut scratch),
        "blank probe must detect writes into the coarsest tail mip while mip 0 is zero"
    );

    // Now step from smallest mip to mip 0 and confirm every single mip write changes the
    // sampled `probe_hash` (keeping `sampled_sees_writes == true`).
    tiled.fill(0);
    let mut prev = probe_hash(
        None,
        tiled.as_ptr() as usize,
        tiled.len(),
        Some(&layout),
        false,
        true,
        &mut scratch,
    );
    for mip in (0..desc.mips).rev() {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * 16;
        let linear = vec![0x30u8.wrapping_add(mip as u8 * 13); row * m.height as usize];
        layout
            .tile(&mut tiled, mip, 0, &linear, row, linear.len())
            .unwrap();
        let next = probe_hash(
            None,
            tiled.as_ptr() as usize,
            tiled.len(),
            Some(&layout),
            false,
            true,
            &mut scratch,
        );
        assert_ne!(
            next, prev,
            "sampled probe missed streaming write of mip {mip}"
        );
        prev = next;
    }
}

#[test]
fn read_texture_chunk_coalesces_adjacent_readable_regions() {
    use baremetal_platform::mem::{Protect, Region};

    let chunk = 64 << 10;
    let backing = vec![0x4du8; 8 * chunk];
    let base = backing.as_ptr().addr();
    let mut out = vec![0xffu8; 8 * chunk];
    let mut reads = 0usize;
    // Simulate 4 separate 64 KiB `mach_vm_map` regions (all readable) followed by one 256 KiB
    // `NO_ACCESS` reservation tail.
    let whole = read_texture_chunk(
        backing.as_ptr(),
        &mut out,
        true,
        |at, buf| {
            reads += 1;
            let off = at.addr() - base;
            buf.copy_from_slice(&backing[off..off + buf.len()]);
            true
        },
        |cur| {
            let idx = (cur - base) / chunk;
            if idx < 4 {
                Some(Region {
                    base: base + idx * chunk,
                    len: chunk,
                    protect: Protect::READ_WRITE,
                })
            } else if idx < 8 {
                Some(Region {
                    base: base + 4 * chunk,
                    len: 4 * chunk,
                    protect: Protect::NO_ACCESS,
                })
            } else {
                None
            }
        },
    );
    assert!(!whole);
    assert_eq!(
        reads, 1,
        "4 adjacent readable 64 KiB regions must coalesce into 1 read"
    );
    assert!(out[..4 * chunk].iter().all(|&b| b == 0x4d));
    assert!(out[4 * chunk..].iter().all(|&b| b == 0));
}

#[test]
fn a_known_partial_chunk_skips_the_whole_read_until_every_page_is_readable() {
    use baremetal_metal::mem::Region;
    use baremetal_platform::mem::{Protect, next_region, page_size, protect};

    let page = page_size();
    let memory = Region::new(4 * page, None).unwrap();
    // SAFETY: the test owns all four pages; pages 0..2 hold coarse-mip data and 2..4 are unmapped/no-access.
    unsafe {
        memory.ptr.write_bytes(0x5a, 2 * page);
        protect(memory.ptr.add(2 * page), 2 * page, Protect::NO_ACCESS).unwrap();
    }

    let mut out = vec![0xff; 4 * page];
    let (mut reads, mut queries) = (0, 0);
    let whole = read_texture_chunk(
        memory.ptr,
        &mut out,
        false,
        |at, buf| {
            reads += 1;
            crate::native::safe_read(at, buf)
        },
        |at| {
            queries += 1;
            next_region(at)
        },
    );
    assert!(!whole);
    assert_eq!((reads, queries), (2, 2));
    assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
    assert!(out[2 * page..].iter().all(|&b| b == 0));

    // Once marked partial, the doomed whole-span read is skipped and only readable spans are read.
    out.fill(0xff);
    (reads, queries) = (0, 0);
    let whole = read_texture_chunk(
        memory.ptr,
        &mut out,
        true,
        |at, buf| {
            reads += 1;
            crate::native::safe_read(at, buf)
        },
        |at| {
            queries += 1;
            next_region(at)
        },
    );
    assert!(!whole);
    assert_eq!((reads, queries), (1, 2));
    assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
    assert!(out[2 * page..].iter().all(|&b| b == 0));

    // SAFETY: restore access to pages 2..4 (fine mips mapped) and fill them.
    unsafe {
        protect(memory.ptr.add(2 * page), 2 * page, Protect::READ_WRITE).unwrap();
        memory.ptr.add(2 * page).write_bytes(0xa5, 2 * page);
    }
    out.fill(0xff);
    (reads, queries) = (0, 0);
    let whole = read_texture_chunk(
        memory.ptr,
        &mut out,
        true,
        |at, buf| {
            reads += 1;
            crate::native::safe_read(at, buf)
        },
        |at| {
            queries += 1;
            next_region(at)
        },
    );
    assert!(
        whole,
        "once every page is readable again, the partial flag clears"
    );
    assert_eq!((reads, queries), (1, 1));
    assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
    assert!(out[2 * page..].iter().all(|&b| b == 0xa5));
}

#[test]
fn probe_round_wraparound_removals_visit_each_live_entry_once() {
    use crate::native::vertex_tests::Capture;
    use baremetal_formats::texture::{Desc, Swizzle};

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
    let mem = [0x42u8; 256];
    let pools = PoolTable::default();
    let mut scratch = Vec::new();
    let probe = probe_hash(
        Some(&pools),
        mem.as_ptr() as usize,
        mem.len(),
        Some(&layout),
        false,
        false,
        &mut scratch,
    );
    let sync_serial = 10u64;

    let make_tracked = |hot_until: u64| Tracked::<Capture> {
        #[cfg(target_os = "macos")]
        write_watch: Default::default(),
        #[cfg(target_os = "macos")]
        over_memory: None,
        texture: Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 4, 4)),
        used: 0,
        info: TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory: mem.as_ptr(),
            size: mem.len(),
        },
        serial: 1,
        last: Some(crate::native::content_hash::hash(&mem)),
        parts: Default::default(),
        uploads: 2,
        uploaded_mips: u32::MAX,
        hot_until,
        probe: Some(probe),
        sampled_sees_writes: true,
        partial_rewrites: 0,
        unchanged_whole: 1,
        skipped: 0,
        partial: false,
        blank: false,
        target_views: Vec::new(),
        gpu_written: false,
        barrier_owned: false,
        dropped: 0,
        host_bytes: 0,
        pool_origin: None,
        last_named_epoch: 0,
    };

    // 1. Explicit trace removing entries after wraparound (`cursor = 4` on 6 entries `[0..6]`,
    //    so `[4, 5]` are visited before wrap and `[0, 2]` are removed after wrap while `[1, 3]`
    //    survive).
    let mut textures: Textures<Capture> = [
        (0, make_tracked(5)),  // expired before probe (removed after wrap)
        (1, make_tracked(20)), // survives after wrap
        (2, make_tracked(10)), // probed once, then cools (`hot_until == sync_serial`) after wrap
        (3, make_tracked(20)), // survives after wrap
        (4, make_tracked(20)), // visited and kept before wrap
        (5, make_tracked(20)), // visited and kept before wrap
    ]
    .into_iter()
    .collect();
    let mut keys = vec![0, 1, 2, 3, 4, 5];
    let mut cursor = 4usize;
    let mut dirty = FastSet::default();
    probe_round(
        &pools,
        &mut textures,
        &mut keys,
        &mut cursor,
        None,
        Some(sync_serial),
        &[],
        &mut scratch,
        &mut dirty,
    );
    assert!(dirty.is_empty());
    assert_eq!(
        textures[&0].skipped, 0,
        "expired entry evicted without probing"
    );
    for k in [1, 2, 3, 4, 5] {
        assert_eq!(
            textures[&k].skipped, 1,
            "live entry {k} must be visited once, not skipped or visited twice"
        );
    }
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, vec![1, 3, 4, 5]);

    // 2. Exhaustive check across all 6 initial cursor positions and all 3^6 = 729 combinations
    //    of (already expired = 5, cools after probe = 10, stays hot = 20): 4,374 schedules.
    const N: usize = 6;
    for total_states in 0..3usize.pow(N as u32) {
        let mut state = [0u64; N];
        let mut rem = total_states;
        for s in &mut state {
            *s = match rem % 3 {
                0 => 5,
                1 => 10,
                _ => 20,
            };
            rem /= 3;
        }
        for start_cursor in 0..N {
            let mut textures: Textures<Capture> =
                (0..N).map(|k| (k, make_tracked(state[k]))).collect();
            let mut keys: Vec<usize> = (0..N).collect();
            let mut cursor = start_cursor;
            let mut dirty = FastSet::default();
            probe_round(
                &pools,
                &mut textures,
                &mut keys,
                &mut cursor,
                None,
                Some(sync_serial),
                &[],
                &mut scratch,
                &mut dirty,
            );
            let mut want_survivors = Vec::new();
            for k in 0..N {
                let expected_visits = u32::from(state[k] >= sync_serial);
                assert_eq!(
                    textures[&k].skipped, expected_visits,
                    "state={state:?} start={start_cursor} key={k}"
                );
                if state[k] > sync_serial {
                    want_survivors.push(k);
                } else {
                    assert_eq!(textures[&k].hot_until, 0);
                }
            }
            keys.sort_unstable();
            assert_eq!(keys, want_survivors, "state={state:?} start={start_cursor}");
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn bench_hot_texture_serial_cooling_under_probe_budget() {
    use crate::native::vertex_tests::Capture;
    use baremetal_formats::texture::{Desc, Swizzle};
    use std::time::{Duration, Instant};

    const N: usize = 5_000;
    const SUBMISSIONS: u64 = 800;
    const SIZE: usize = 64 << 10;
    let backing = vec![0x5au8; N * SIZE];
    let pools = PoolTable::default();
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 128,
        height: 128,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let mut scratch = Vec::new();
    let mut textures: Textures<Capture> = (0..N)
        .map(|i| {
            let ptr = unsafe { backing.as_ptr().add(i * SIZE) };
            let probe = probe_hash(
                Some(&pools),
                ptr as usize,
                SIZE,
                Some(&layout),
                false,
                false,
                &mut scratch,
            );
            (
                i,
                Tracked {
                    #[cfg(target_os = "macos")]
                    write_watch: Default::default(),
                    #[cfg(target_os = "macos")]
                    over_memory: None,
                    texture: Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 128, 128)),
                    used: 0,
                    info: TextureInfo {
                        dimension: Dimension::Tex2d,
                        format: 28,
                        width: 128,
                        height: 128,
                        depth_or_layers: 1,
                        flags: 0,
                        layout: layout.clone(),
                        memory: ptr,
                        size: SIZE,
                    },
                    serial: 1,
                    last: None,
                    parts: Default::default(),
                    uploads: 1,
                    uploaded_mips: u32::MAX,
                    hot_until: u64::from(HOT),
                    probe: Some(probe),
                    sampled_sees_writes: true,
                    partial_rewrites: 0,
                    unchanged_whole: 1,
                    skipped: 0,
                    partial: false,
                    blank: false,
                    target_views: Vec::new(),
                    gpu_written: false,
                    barrier_owned: false,
                    dropped: 0,
                    host_bytes: 0,
                    pool_origin: None,
                    last_named_epoch: 0,
                },
            )
        })
        .collect();
    let mut keys: Vec<usize> = (0..N).collect();
    let mut cursor = 0usize;
    let mut dirty = FastSet::default();
    let mut early_ms = 0.0;
    let mut post_cool_ms = 0.0;
    for s in 1..=SUBMISSIONS {
        let t0 = Instant::now();
        probe_round(
            &pools,
            &mut textures,
            &mut keys,
            &mut cursor,
            Some(t0 + PROBE_BUDGET),
            Some(s),
            &[],
            &mut scratch,
            &mut dirty,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if s <= u64::from(HOT) {
            early_ms += ms;
        } else {
            post_cool_ms += ms;
        }
        let _ = Duration::ZERO;
    }
    eprintln!(
        "BENCH #252 ({N} hot 64 KiB textures, {SUBMISSIONS} submissions, 2 ms budget):\n\
         - submissions 1..={HOT}: avg {:.3} ms/sub (budget-bound at 2.0 ms)\n\
         - submission {}: hot_keys remaining = {} (vs {N} under per-visit decrement until ~{} submissions)\n\
         - submissions {}..={SUBMISSIONS}: avg {:.4} ms/sub",
        early_ms / f64::from(HOT),
        SUBMISSIONS,
        keys.len(),
        N * HOT as usize / 180,
        HOT + 1,
        post_cool_ms / (SUBMISSIONS - u64::from(HOT)) as f64,
    );
    assert_eq!(keys.len(), 0);
}

#[test]
fn pool_owners_touched_matches_full_textures_scan() {
    use crate::native::vertex_tests::Capture;
    use baremetal_formats::texture::{Desc, Swizzle};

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
    let mem = [0u8; 64];
    let make = |pool_origin: Option<(usize, u64)>, memory: usize| Tracked::<Capture> {
        #[cfg(target_os = "macos")]
        write_watch: Default::default(),
        #[cfg(target_os = "macos")]
        over_memory: None,
        texture: Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 4, 4)),
        used: 0,
        info: TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory: memory as *const u8,
            size: 64,
        },
        serial: 1,
        last: None,
        parts: Default::default(),
        uploads: 0,
        uploaded_mips: 0,
        hot_until: 0,
        probe: None,
        sampled_sees_writes: false,
        partial_rewrites: 0,
        unchanged_whole: 0,
        skipped: 0,
        partial: false,
        blank: false,
        target_views: Vec::new(),
        gpu_written: false,
        barrier_owned: false,
        dropped: 0,
        host_bytes: 0,
        pool_origin,
        last_named_epoch: 0,
    };

    // Thousands without a pool origin, a few owners indexed in at_pool (and one stale index entry).
    let mut textures: Textures<Capture> = (0..2_000)
        .map(|i| (i, make(None, mem.as_ptr() as usize + i)))
        .collect();
    textures.insert(2_000, make(Some((7, 0)), mem.as_ptr() as usize));
    textures.insert(2_001, make(Some((7, 64)), mem.as_ptr() as usize + 16));
    textures.insert(2_002, make(Some((8, 0)), mem.as_ptr() as usize + 32));
    let mut at_pool: FastMap<(usize, u64), Vec<usize>> = FastMap::default();
    at_pool.insert((7, 0), vec![2_000]);
    at_pool.insert((7, 64), vec![2_001]);
    at_pool.insert((8, 0), vec![2_002, 9_999]); // 9_999 missing from textures

    let touched = |info: &TextureInfo| info.memory as usize != mem.as_ptr() as usize + 16;
    let mut via_index = pool_owners_touched(&at_pool, &textures, &touched);
    let mut via_scan: Vec<usize> = textures
        .iter()
        .filter(|(_, t)| t.pool_origin.is_some() && touched(&t.info))
        .map(|(&k, _)| k)
        .collect();
    via_index.sort_unstable();
    via_scan.sort_unstable();
    assert_eq!(via_index, via_scan);
    assert_eq!(via_index, vec![2_000, 2_002]);
}

#[test]
fn texture_census_cache_defaults_off() {
    assert!(!texture_census_cache());
}

#[test]
fn texture_census_cache_hash_matches_the_ordered_stream_hash() {
    for address in [0, 0x12_3456_789a, u64::MAX] {
        let words = std::array::from_fn(|index| (index as u32).wrapping_mul(0x915d_013b));
        assert_eq!(placed_key_once(address, &words), {
            let mut h = blake3::Hasher::new();
            h.update(&address.to_le_bytes());
            for (i, w) in words.iter().enumerate() {
                h.update(&(if i == 1 || i == 13 { 0 } else { *w }).to_le_bytes());
            }
            tagged_placed_key(h.finalize())
        });
        assert_eq!(placed_key_once(address, &words), placed_key(address, &words));
    }
}

#[test]
fn texture_census_cache_protects_the_current_alias_owner_from_eviction() {
    use crate::descriptor::{View, record};
    use crate::native::host::mirror_tests::Recording;
    use crate::native::list::{ComputePso, NativeList};
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use baremetal_backend::resources::HeapKind;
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
    let mut t = Title::new(Recording::default(), pools);
    let owner = make(va1);
    let heir = make(va2);

    let object = 0x5e00_5220;
    let description = [4; 14];
    let address = heir.memory as u64;
    let key = placed_key(address, &description);
    t.texture_created(object, owner);
    t.texture_created(key, heir);
    assert!(t.realize(object));
    assert!(t.realize(key));
    assert_eq!(t.owner_of(key), object);

    let mut records = [0u32; 8];
    let start = records.as_mut_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 1).unwrap();
    let mut view = [0; 16];
    view[10] = address as u32;
    view[11] = (address >> 32) as u32;
    record(start, View::Placed(false, description, view));
    let mut list = NativeList::default();
    let pso = Rc::new(ComputePso {
        pso: (),
        threads: [1; 3],
        binding: None,
    });
    list.set_compute_pipeline(&pso);
    list.set_compute_root_table(0, &heap, 0);
    list.dispatch(1, 1, 1).unwrap();

    t.set_texture_budget(1);
    let named = t.keep_named(std::iter::once(&list));
    assert_eq!(named, FxHashSet::from_iter([key]));
    assert_eq!(t.textures[&object].used, t.budget.serial);
    t.let_named_go(named);

    t.texture_released(object);
    assert_eq!(t.owner_of(key), key);
    t.budget.serial += 1;
    let named = t.keep_named(std::iter::once(&list));
    assert_eq!(named, FxHashSet::from_iter([key]));
    assert_eq!(t.textures[&key].used, t.budget.serial);
    t.keep_to_budget();
    assert!(t.textures.contains_key(&key));
    t.let_named_go(named);
    t.texture_released(key);
}

#[test]
fn alias_keys_overlapping_matches_interval_tests() {
    let spans = vec![
        (100, 150, 1usize),
        (200, 250, 2),
        (300, 400, 3),
    ];
    assert!(alias_keys_overlapping(&spans, &[]).is_empty());
    assert!(alias_keys_overlapping(&spans, &[(0, 50)]).is_empty());
    assert!(alias_keys_overlapping(&spans, &[(150, 200)]).is_empty());
    assert!(alias_keys_overlapping(&spans, &[(500, 600)]).is_empty());

    let hit = alias_keys_overlapping(&spans, &[(140, 210)]);
    assert_eq!(hit, FastSet::from_iter([1, 2]));

    let hit = alias_keys_overlapping(&spans, &[(250, 301)]);
    assert_eq!(hit, FastSet::from_iter([3]));
}

/// Pool remaps that miss every aliased span must not ask `pool_ranges` or split shares.
#[test]
fn pool_alias_refresh_skips_when_changes_miss_alias_spans() {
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
    let pool_mem1 = vec![0u8; 4 * size];
    let pool_mem2 = vec![1u8; size];
    let pool1 = PoolInfo {
        id: 7,
        base: pool_mem1.as_ptr() as usize,
        len: 4 * size,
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
    let va = |i: usize| 0x5_0000_0000usize + i * 0x1000_0000;
    pools.mapped(va(1), size, &pool1, 0);
    pools.mapped(va(2), size, &pool1, 0);
    let mut t = Title::new(
        crate::native::host::mirror_tests::Recording::default(),
        pools.clone(),
    );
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
    t.texture_created(1, make(va(1)));
    t.texture_created(2, make(va(2)));
    assert!(t.realize(1));
    assert!(t.realize(2));
    assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1));
    t.refresh_pool_aliases();
    assert!(t.alias_spans_valid);
    assert!(!t.alias_spans.is_empty());

    // Remap far from every aliased span: fast-path skip, share stays, no pool_ranges.
    pools.mapped(va(9), size, &pool2, 0);
    let asked = POOL_RANGES_ASKED.with(std::cell::Cell::get);
    t.refresh_pool_aliases();
    assert_eq!(
        POOL_RANGES_ASKED.with(std::cell::Cell::get) - asked,
        0,
        "unchanged alias set must not re-resolve pool origins"
    );
    assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1));
    assert!(t.alias_spans_valid);

    // Owner pages move: must invalidate the share (no stale alias).
    pools.mapped(va(1), size, &pool2, 0);
    t.refresh_pool_aliases();
    assert!(
        !t.copies_of.contains_key(&2),
        "remap of an aliased owner must split the share"
    );
    assert!(t.textures.contains_key(&2));
    assert_eq!(t.textures[&1].pool_origin, Some((8, 0)));
}

/// Cached frame names move (no clone) on reuse; pins and used stamps stay equivalent.
#[cfg(target_os = "macos")]
#[test]
fn frame_names_cache_hit_moves_keys_without_losing_pins() {
    use super::names::Mode;
    use crate::native::host::mirror_tests::CoveredCopies;

    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let t = &mut f.title;
    let first = t.names_for_frame(1, Mode::On, |_| FxHashSet::from_iter([old]));
    assert!(first.contains(&old));
    t.finish_submission_names(first);
    assert!(t.budget.frame_names.keys.contains(&old));

    t.budget.serial += 1;
    let second = t.names_for_frame(1, Mode::On, |_| panic!("same frame rescanned"));
    assert!(second.contains(&old));
    assert!(
        t.budget.frame_names.keys.is_empty(),
        "cache hit moves the set out until handoff"
    );
    assert_eq!(t.name_pins(old), 1);
    assert_eq!(t.textures[&old].used, t.budget.serial);
    assert!(t.is_named(old));
    t.finish_submission_names(second);
    assert_eq!(t.name_pins(old), 0);
    assert!(
        t.budget.frame_names.keys.contains(&old),
        "handoff restores the cached set for the next submission"
    );
}

/// A new placement after a miss-span skip must not leave a stale alias_spans index.
#[test]
fn alias_spans_invalidate_when_new_pool_alias_arrives() {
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
    let pool_mem = vec![0u8; 4 * size];
    let pool = PoolInfo {
        id: 3,
        base: pool_mem.as_ptr() as usize,
        len: 4 * size,
        memory_entry: None,
    };
    pools.pool_created(&pool);
    let va = |i: usize| 0x6_0000_0000usize + i * 0x1000_0000;
    pools.mapped(va(1), size, &pool, 0);
    pools.mapped(va(2), size, &pool, 0);
    pools.mapped(va(3), size, &pool, 2 * size);
    let mut t = Title::new(
        crate::native::host::mirror_tests::Recording::default(),
        pools.clone(),
    );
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
    t.texture_created(1, make(va(1)));
    assert!(t.realize(1));
    t.refresh_pool_aliases();
    assert!(t.alias_spans_valid);

    t.texture_created(2, make(va(2)));
    assert!(t.realize(2));
    assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1));
    assert!(
        !t.alias_spans_valid,
        "new share must invalidate the cached span index"
    );

    // Far remap while spans are stale: rebuild then skip (no false stale split).
    pools.mapped(va(9), size, &pool, 3 * size);
    t.refresh_pool_aliases();
    assert_eq!(t.copies_of.get(&2).map(|&(o, _)| o), Some(1));
    assert!(t.alias_spans_valid);

    // Remap that hits the new share's owner: split with zero stale alias.
    pools.mapped(va(1), size, &pool, size);
    t.refresh_pool_aliases();
    assert!(!t.copies_of.contains_key(&2));
    assert!(t.textures.contains_key(&2));
}

/// `give_up_covered` still reclaims after `refresh_pool_aliases` (including a no-op/miss skip).
#[cfg(target_os = "macos")]
#[test]
fn give_up_covered_still_reclaims_after_alias_refresh() {
    use crate::native::host::mirror_tests::CoveredCopies;

    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let weak = Rc::downgrade(&f.title.host.texture_at(old).unwrap());
    f.place(0x800, 16);
    assert!(f.title.covered.contains_key(&old));
    f.title.refresh_pool_aliases();
    assert!(f.title.covered.contains_key(&old));
    f.title.sync_dirty();
    assert!(weak.upgrade().is_none() && f.title.host.is_covered(old));
    assert!(!heap.shows_texture(old));
}
