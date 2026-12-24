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
fn heap_read_protection_survives_100_submissions_and_releases_after_keep_window() {
    let mut f = super::super::host::mirror_tests::CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let weak = Rc::downgrade(&f.title.host.texture_at(old).unwrap());
    f.place(0x800, 16);
    assert!(f.title.covered.contains_key(&old));

    // Stamp `old` as heap-read at the current submission.
    let stamp = f.title.sync_serial;
    f.title.heap_read.insert(old, stamp);

    // 100 submissions later (past the old 64-submission window, within HEAP_READ_KEEP = 512):
    // `old` stays protected from `give_up_covered`.
    f.title.sync_serial = stamp + 100;
    assert!(f.title.heap_read_lately(old));
    assert!(!f.title.covered_needs_names());
    f.title.give_up_covered();
    assert!(weak.upgrade().is_some(), "kept across 100 submissions");
    assert!(!f.title.host.is_covered(old));
    assert!(heap.shows_texture(old));

    // Once older than HEAP_READ_KEEP submissions, `give_up_covered` releases it cleanly.
    f.title.sync_serial = stamp + HEAP_READ_KEEP + 1;
    assert!(!f.title.heap_read_lately(old));
    assert!(f.title.covered_needs_names());
    f.title.give_up_covered();
    assert!(weak.upgrade().is_none(), "released once older than HEAP_READ_KEEP");
    assert!(f.title.host.is_covered(old));
    assert!(!heap.shows_texture(old));
}

#[test]
fn covered_history_retains_more_than_4096_pairs_up_to_limit() {
    assert_eq!(CoveredHistory::LIMIT, 16384);
    let mut h = CoveredHistory::default();
    h.record(1, 2);
    for i in 3..8003 {
        h.record(i, 0);
    }
    assert_eq!(h.released.len(), 8001);
    assert_eq!(h.order.len(), 8001);
    // Still retained well past the old 4096 cap, so reviving `2` exempts `(1, 2)`.
    h.revived(2);
    assert!(!h.may_cover(1, 2) && !h.may_cover(2, 1));
    assert_eq!(h.copied, 1);

    // Recording past `LIMIT` (16384) evicts the oldest remaining un-exempted pair (`(3, 0)`).
    let next = 8003;
    for i in next..next + CoveredHistory::LIMIT {
        h.record(i, 0);
    }
    assert_eq!(h.released.len(), CoveredHistory::LIMIT);
    assert_eq!(h.order.len(), CoveredHistory::LIMIT);
    assert!(h.placed_over(0, 3), "oldest un-exempted pair rotated out past 16384");
    assert!(
        !h.placed_over(0, next + CoveredHistory::LIMIT - 1),
        "recent pair within 16384 window still triggers ping-pong exemption"
    );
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

fn watched(entries: impl Into<HashMap<usize, (usize, usize, bool, u64)>>) -> Watched {
    Watched::new(Some(Watch {
        entries: entries.into().into_iter().collect(),
        ..Default::default()
    }))
}

fn dirty_this_round(watched: &Watched) -> std::collections::HashSet<usize> {
    let _ = scan_round(watched, &mut [0; 2], true);
    watch_in(watched, |w| std::mem::take(&mut w.dirty).into_iter().collect())
}

fn seen(watched: &Watched) -> HashMap<usize, crate::native::content_hash::Hash> {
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
        HashMap::from([(2, crate::native::content_hash::hash(&bytes))])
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
fn stop_scanner_marks_stopped_and_aborts_scan_round() {
    struct RestoreScanner {
        was_running: bool,
    }
    impl Drop for RestoreScanner {
        fn drop(&mut self) {
            SCANNER_STOP.store(false, std::sync::atomic::Ordering::Release);
            if self.was_running {
                start_scanner();
            }
        }
    }

    let _restore = RestoreScanner {
        was_running: SCANNER_RUNNING.load(std::sync::atomic::Ordering::Acquire),
    };
    let bytes = [1u8, 2, 3, 4];
    let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), false, 0))]);

    assert!(!scanner_stopped());
    stop_scanner();
    assert!(scanner_stopped());
    assert_eq!(
        scan_round(&w, &mut [0; 2], true),
        RoundCount::default(),
        "scan_round must exit immediately once stop_scanner has been called"
    );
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

#[test]
fn r32_typeless_uav_uses_r32uint_and_serves_r32float_identical_copy() {
    use crate::native::host::mirror_tests::Recording;
    use baremetal_formats::texture::{Desc, Swizzle};

    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 16,
        height: 16,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    let mem = [0u8; 16 * 16 * 4];
    let make_info = |format: u32, flags: u32| TextureInfo {
        dimension: Dimension::Tex2d,
        format,
        width: 16,
        height: 16,
        depth_or_layers: 1,
        flags,
        layout: layout.clone(),
        memory: mem.as_ptr(),
        size: mem.len(),
    };

    // DXGI_FORMAT_R32_TYPELESS (39) with UAV (and neither RT nor depth) becomes R32Uint so
    // Metal enables MTLTextureUsage::ShaderAtomic while keeping PixelFormatView for R32Float casts.
    let uav = make_info(R32_TYPELESS, UNORDERED_ACCESS);
    let uav_desc = uav.desc().expect("typeless UAV desc");
    assert_eq!(uav_desc.format, Format::R32Uint);
    assert!(uav_desc.unordered_access);

    // Render targets, depth targets, sampled-only typeless, and concrete R32_FLOAT (41) stay unchanged.
    assert_eq!(make_info(R32_TYPELESS, RENDER_TARGET | UNORDERED_ACCESS).desc().unwrap().format, Format::R32Float);
    assert_eq!(make_info(R32_TYPELESS, DEPTH_STENCIL | UNORDERED_ACCESS).desc().unwrap().format, Format::D32Float);
    assert_eq!(make_info(R32_TYPELESS, 0).desc().unwrap().format, Format::R32Float);
    assert_eq!(make_info(41, UNORDERED_ACCESS).desc().unwrap().format, Format::R32Float);

    let insert = |title: &mut Title<Recording>, key: usize, info: TextureInfo| {
        let addr = info.memory as usize;
        title.at_memory.entry(addr).or_default().push(key);
        title.textures.insert(
            key,
            Tracked {
                write_watch: Default::default(),
                texture: Rc::new(key),
                info,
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
                used: 0,
                dropped: 0,
                host_bytes: 0,
                pool_origin: None,
                last_named_epoch: 0,
            },
        );
    };

    // An R32_TYPELESS UAV owner (R32Uint) serves an R32_FLOAT UAV alias at the same memory.
    let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    insert(&mut t, 1, uav.clone());
    let f32_uav = make_info(41, UNORDERED_ACCESS);
    assert_eq!(t.identical_copy(&f32_uav, None), Some(1));

    // Conversely, a concrete R32_FLOAT UAV owner lacks ShaderAtomic and must not serve R32_TYPELESS UAV.
    let mut t2 = Title::new(Recording::default(), Arc::new(PoolTable::default()));
    insert(&mut t2, 2, f32_uav);
    assert_eq!(t2.identical_copy(&uav, None), None);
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
fn neon_is_all_zero_and_b4g4r4a4_nibble_rotation_match_scalar() {
    for len in [0usize, 1, 15, 63, 64, 65, 127, 128, 133] {
        let mut buf = vec![0u8; len];
        assert!(is_all_zero(&buf), "len={len}");
        for pos in 0..len {
            buf[pos] = 0x80;
            assert!(!is_all_zero(&buf), "len={len}, pos={pos}");
            buf[pos] = 0;
        }
    }
    let orig: Vec<u8> = (0..138u8).map(|i| i.wrapping_mul(37)).collect();
    let mut got = orig.clone();
    to_host(115, &mut got);
    for (idx, chunk) in got.chunks_exact(2).enumerate() {
        let exp = u16::from_le_bytes([orig[idx * 2], orig[idx * 2 + 1]])
            .rotate_left(4)
            .to_le_bytes();
        assert_eq!(chunk, exp, "to_host idx={idx}");
    }
    from_host(115, &mut got);
    assert_eq!(got, orig);
}

#[cfg(target_os = "macos")]
#[test]
fn read_plain_samples_reads_contiguous_pool_and_stops_on_break() {
    use crate::native::memory::{PoolInfo, PoolObserver};

    let mut pool_bytes = vec![0u8; 0x10000];
    for (i, b) in pool_bytes.iter_mut().enumerate() {
        *b = (i.wrapping_mul(17) ^ (i >> 8)) as u8;
    }
    let title_bytes = vec![0u8; 0x10000];
    let pools = PoolTable::default();
    let info = PoolInfo {
        id: 77,
        base: pool_bytes.as_ptr() as usize,
        len: pool_bytes.len(),
        memory_entry: None,
    };
    let at = title_bytes.as_ptr() as usize;
    pools.pool_created(&info);
    pools.mapped(at, 0x10000, &info, 0);

    let offsets = [0usize, 0x1000, 0x5200, 0xf000];
    let mut scratch = [0u8; 256];
    let mut seen = Vec::new();
    assert!(read_plain_samples(
        &pools,
        at,
        0x10000,
        &offsets,
        256,
        &mut scratch,
        |chunk| {
            seen.push(chunk.to_vec());
            if seen.len() == 2 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        },
    ));
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], pool_bytes[0..256]);
    assert_eq!(seen[1], pool_bytes[0x1000..0x1100]);

    // Unmapping a middle page turns the range non-linear: `read_plain_samples` returns `false`
    // without invoking `seen` so callers fall back cleanly to per-offset `read_plain` / `safe_read`.
    pools.unmapped(at + 0x5000, 0x1000);
    let mut calls = 0usize;
    assert!(!read_plain_samples(
        &pools,
        at,
        0x10000,
        &offsets,
        256,
        &mut scratch,
        |_| {
            calls += 1;
            std::ops::ControlFlow::Continue(())
        },
    ));
    assert_eq!(calls, 0);
}

/// Differential test comparing spatial bucketed `BucketMap` / `AliasIndex` queries against a
/// linear-scan oracle across insertions, removals, boundary-crossing spans, >128 MiB large spans,
/// and random `changed_since` intervals.
#[test]
fn spatial_bucket_alias_index_matches_linear_scan_differential() {
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut buckets = BucketMap::default();
    let mut oracle: FastMap<usize, (usize, usize)> = FastMap::default();

    // Populate with a mix of tiny, multi-bucket, bucket-boundary, and large (>128 MiB) textures.
    for key in 1..=400usize {
        let base_bucket = (next_u64() as usize) % 256;
        let offset = (next_u64() as usize) & ((1 << ALIAS_BUCKET_SHIFT) - 1);
        let addr = (base_bucket << ALIAS_BUCKET_SHIFT) + offset;
        let size = match key % 10 {
            0 => 0,
            1 => (1 << ALIAS_BUCKET_SHIFT) * 35 + 4096, // > ALIAS_LARGE_BUCKETS -> `large` side list
            2 => (1 << ALIAS_BUCKET_SHIFT) * 3 + 123,
            _ => 4096 + ((next_u64() as usize) % (2 << 20)),
        };
        buckets.insert(key, addr, size);
        oracle.insert(key, (addr, size));
    }

    let mut out = Vec::new();
    let mut seen = FastSet::default();
    for round in 0..200usize {
        // Mutate a few entries every round (remove, re-insert at new address).
        for _ in 0..5 {
            let key = ((next_u64() as usize) % 400) + 1;
            if next_u64() & 1 == 0 {
                buckets.remove(key);
                oracle.remove(&key);
            } else {
                let addr = ((next_u64() as usize) % 256) << ALIAS_BUCKET_SHIFT | ((next_u64() as usize) & 0x3f_ffff);
                let size = 4096 + ((next_u64() as usize) % (8 << 20));
                buckets.insert(key, addr, size);
                oracle.insert(key, (addr, size));
            }
        }
        // Build sorted merged `changed_since` ranges (occasionally huge to hit fallback path).
        let n_ranges = 1 + ((next_u64() as usize) % 5);
        let mut ranges: Vec<(usize, usize)> = (0..n_ranges)
            .map(|_| {
                let lo = ((next_u64() as usize) % 260) << ALIAS_BUCKET_SHIFT
                    | ((next_u64() as usize) & 0x3f_ffff);
                let span = if round % 40 == 0 {
                    // Spans > ALIAS_MAX_QUERY_BUCKETS to exercise fallback scan.
                    (ALIAS_MAX_QUERY_BUCKETS + 16) << ALIAS_BUCKET_SHIFT
                } else {
                    4096 + ((next_u64() as usize) % (12 << 20))
                };
                (lo, lo.saturating_add(span))
            })
            .collect();
        ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (lo, hi) in ranges {
            match merged.last_mut() {
                Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
                _ => merged.push((lo, hi)),
            }
        }
        buckets.query_ranges(&merged, &mut out, &mut seen);
        // Exact overlap filter on bucket candidates must equal exact overlap on full oracle.
        let mut got_exact: Vec<usize> = out
            .iter()
            .copied()
            .filter(|k| {
                let &(a, s) = oracle.get(k).expect("bucket key exists in oracle");
                let b = a.saturating_add(s);
                let i = merged.partition_point(|&(_, end)| end <= a);
                merged.get(i).is_some_and(|&(start, _)| start < b)
            })
            .collect();
        got_exact.sort_unstable();
        let mut expected: Vec<usize> = oracle
            .iter()
            .filter_map(|(&k, &(a, s))| {
                let b = a.saturating_add(s);
                let i = merged.partition_point(|&(_, end)| end <= a);
                merged.get(i).is_some_and(|&(start, _)| start < b).then_some(k)
            })
            .collect();
        expected.sort_unstable();
        assert_eq!(got_exact, expected, "round {round} mismatch");
    }
}

#[test]
fn lru_list_maintains_o1_eviction_order_across_inserts_touches_and_removals() {
    let mut lru = LruList::default();
    for k in 1..=5usize {
        lru.insert(k, k as u64);
    }
    assert_eq!(lru.len(), 5);
    // Touch 1 and 3 -> order becomes [2, 4, 5, 1, 3].
    lru.touch(1, 10);
    lru.touch(3, 11);
    // Remove 4 (middle) and 2 (head) -> order becomes [5, 1, 3].
    lru.remove(4);
    lru.remove(2);
    // Re-insert 4 -> reuses freed slab slot, goes to tail -> [5, 1, 3, 4].
    lru.insert(4, 12);
    let mut order = Vec::new();
    let mut cur = lru.head;
    while cur != LruList::NONE {
        let (k, used, next) = lru.peek(cur);
        order.push((k, used));
        cur = next;
    }
    assert_eq!(order, vec![(5, 5), (1, 10), (3, 11), (4, 12)]);
    assert_eq!(lru.len(), 4);
}

#[test]
fn download_completed_reuses_scratch_and_skips_read_texture() {
    use baremetal_formats::texture::{Desc, Swizzle};

    let Ok(metal) = baremetal_metal::metal::Metal::new() else {
        return;
    };
    let mut linear_scratch = Vec::new();
    let mut cap_after_first = 0usize;
    let mut ptr_after_first = 0usize;

    for (idx, (w, format, element_bytes)) in [
        (256u32, 41u32, 4u32), // R32_FLOAT (256 KiB)
        (64u32, 16u32, 8u32),  // R32G32_FLOAT (32 KiB)
        (128u32, 36u32, 4u32), // R16G16_UINT (64 KiB)
        (256u32, 41u32, 4u32), // R32_FLOAT again (reuses allocation)
    ]
    .into_iter()
    .enumerate()
    {
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: w,
            depth: 1,
            mips: 1,
            element_bytes,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_D_X,
        };
        let layout = Layout::new(&desc).unwrap();
        let mut want = vec![0u8; layout.size as usize];
        let row = w as usize * element_bytes as usize;
        let pitch = row * w as usize;
        // Include an all-0xA5 pattern on the second 256x256 pass to verify no sentinel false refusal.
        let linear: Vec<u8> = if idx == 3 {
            vec![0xA5u8; pitch]
        } else {
            (0..pitch).map(|i| ((i * 17 + idx * 31) & 0xFF) as u8).collect()
        };
        layout.tile(&mut want, 0, 0, &linear, row, pitch).unwrap();
        let info = TextureInfo {
            dimension: Dimension::Tex2d,
            format,
            width: w,
            height: w,
            depth_or_layers: 1,
            flags: UNORDERED_ACCESS,
            size: want.len(),
            layout,
            memory: std::ptr::null(),
        };
        let tex = metal.create_texture(&info.desc().unwrap()).unwrap();
        upload(&metal, &tex, &info, &want).unwrap();
        let mut got = vec![0u8; want.len()];
        download_completed(&metal, &tex, &info, &mut got, &mut linear_scratch).unwrap();
        assert_eq!(got, want, "round-trip mismatch for case {idx}");
        if idx == 0 {
            cap_after_first = linear_scratch.capacity();
            ptr_after_first = linear_scratch.as_ptr() as usize;
            assert!(cap_after_first >= 256 * 256 * 4);
        } else {
            assert_eq!(
                linear_scratch.capacity(),
                cap_after_first,
                "case {idx} reallocated linear_scratch"
            );
            assert_eq!(
                linear_scratch.as_ptr() as usize,
                ptr_after_first,
                "case {idx} moved linear_scratch"
            );
        }
    }
}

#[cfg(target_os = "macos")]
fn arm_write_watch_baseline(key: usize, t: &mut Tracked<impl ResourceBackend>) {
    let pages: Vec<_> = (0..t.info.size.div_ceil(write_watch::HASH_CHUNK))
        .map(|_| crate::native::content_hash::hash(&[0u8; 8]))
        .collect();
    let hash = t.last.unwrap_or_else(|| crate::native::content_hash::hash(&[0u8; 8]));
    write_watch::TextureState::apply(
        t,
        write_watch::Comparison::baseline_only(pages),
        hash,
        false,
    );
    probe_watch::note_baseline(key, t.serial);
}

/// Unchanged backing + write-watch baseline: repeat submit probes drop to 0 reads.
#[test]
#[cfg(target_os = "macos")]
fn write_watch_clean_skips_redundant_probe_reads() {
    use write_watch::{Mode, with_test_mode};
    with_test_mode(Mode::On, || {
        let _ = probe_watch::take_stats();
        let memory = [0x42u8; 256];
        let mut t = offlock_probe_tests::fixture(&memory, 1);
        arm_write_watch_baseline(0, t.textures.get_mut(&0).unwrap());

        let (_, jobs1) = t.probe_jobs();
        assert_eq!(jobs1.rounds[0].len(), 1, "first submit must probe");
        t.apply_probes(read_probes(jobs1));
        assert!(
            probe_watch::is_clean(0, t.textures[&0].serial),
            "clean probe must record write-watch generation"
        );

        let (_, jobs2) = t.probe_jobs();
        assert!(
            jobs2.rounds[0].is_empty() && jobs2.rounds[1].is_empty() && jobs2.glyphs.is_empty(),
            "repeat submit must skip re-hash when write-watch gen is unchanged"
        );
        let (_changed, _dups, skipped) = probe_watch::stats();
        assert!(skipped >= 1, "write_watch_skipped must count the drop");
    });
}

/// A noted write clears the clean mark so the next submit re-probes and uploads.
#[test]
#[cfg(target_os = "macos")]
fn write_watch_advance_immediately_reprobes() {
    use write_watch::{Mode, with_test_mode};
    with_test_mode(Mode::On, || {
        let mut memory = vec![0x42u8; 256];
        let mut t = offlock_probe_tests::fixture(&memory, 1);
        arm_write_watch_baseline(0, t.textures.get_mut(&0).unwrap());
        let (_, jobs1) = t.probe_jobs();
        t.apply_probes(read_probes(jobs1));
        assert!(probe_watch::is_clean(0, t.textures[&0].serial));

        // SAFETY: fixture holds a raw pointer into `memory`; nothing else reads it meanwhile.
        unsafe { std::ptr::write_bytes(memory.as_mut_ptr(), 0x99, memory.len()) };
        note_texture_write(memory.as_ptr() as usize, memory.len());

        let (_, jobs2) = t.probe_jobs();
        assert_eq!(
            jobs2.rounds[0].len(),
            1,
            "write-watch hit must force an immediate re-probe"
        );
        let results = read_probes(jobs2);
        let dirty: Vec<_> = t.apply_probes(results).into_iter().map(|j| j.key).collect();
        assert!(
            dirty.contains(&0),
            "re-probe must notice updated texels (zero stale)"
        );
    });
}

/// First-write / blank, movie, and glyph exceptions still probe without a write-watch bump.
#[test]
#[cfg(target_os = "macos")]
fn write_watch_exceptions_still_probe_without_bump() {
    use write_watch::{Mode, with_test_mode};
    with_test_mode(Mode::On, || {
        // Blank / not-yet-valid: always in blank round.
        {
            let memory = [0u8; 256];
            let mut t = offlock_probe_tests::fixture(&memory, 1);
            {
                let tr = t.textures.get_mut(&0).unwrap();
                tr.blank = true;
                tr.uploads = 1;
                tr.hot_until = 0;
                arm_write_watch_baseline(0, tr);
                probe_watch::mark_clean(0, tr.serial);
            }
            t.hot_keys.clear();
            t.blank_keys = vec![0];
            let (_, jobs) = t.probe_jobs();
            assert_eq!(jobs.rounds[1].len(), 1, "blank/zeroed must still probe");
        }

        // Movie plane (≥256 KiB, single-mip 1 Bpp).
        {
            let plane = vec![0x42u8; 512 * 512];
            let mut t = offlock_probe_tests::fixture(&plane, 1);
            let layout = Layout::new(&baremetal_formats::texture::Desc {
                dimension: Dimension::Tex2d,
                width: 512,
                height: 512,
                depth: 1,
                mips: 1,
                element_bytes: 1,
                block: 1,
                samples: 1,
                swizzle: baremetal_formats::texture::Swizzle::LINEAR,
            })
            .unwrap();
            {
                let tr = t.textures.get_mut(&0).unwrap();
                tr.info.format = 61;
                tr.info.width = 512;
                tr.info.height = 512;
                tr.info.layout = layout;
                tr.info.size = plane.len();
                tr.hot_until = 100;
                arm_write_watch_baseline(0, tr);
                probe_watch::mark_clean(0, tr.serial);
            }
            let (_, jobs) = t.probe_jobs();
            assert_eq!(jobs.rounds[0].len(), 1, "movie plane must still probe");
        }

        // Glyph / dynamic UI atlas.
        {
            let atlas = vec![0x42u8; 64 * 1024];
            let mut t = offlock_probe_tests::fixture(&atlas, 1);
            let layout = Layout::new(&baremetal_formats::texture::Desc {
                dimension: Dimension::Tex2d,
                width: 256,
                height: 256,
                depth: 1,
                mips: 1,
                element_bytes: 1,
                block: 1,
                samples: 1,
                swizzle: baremetal_formats::texture::Swizzle::LINEAR,
            })
            .unwrap();
            {
                let tr = t.textures.get_mut(&0).unwrap();
                tr.info.format = 65; // A8_UNORM
                tr.info.width = 256;
                tr.info.height = 256;
                tr.info.layout = layout;
                tr.info.size = atlas.len();
                tr.partial_rewrites = GLYPH_CACHE_REWRITES;
                tr.uploads = 2;
                tr.blank = false;
                arm_write_watch_baseline(0, tr);
                probe_watch::mark_clean(0, tr.serial);
            }
            t.glyph_keys = vec![0];
            t.hot_keys = vec![0];
            let (_, jobs) = t.probe_jobs_for_frame(9);
            assert!(
                !jobs.glyphs.is_empty() || !jobs.rounds[0].is_empty(),
                "glyph/UI atlas must still probe"
            );
        }
    });
}

/// Duplicate references to the same texture in one submit coalesce to a single probe.
#[test]
#[cfg(target_os = "macos")]
fn duplicate_probe_candidates_coalesce_in_one_submit() {
    use write_watch::{Mode, with_test_mode};
    with_test_mode(Mode::Off, || {
        let _ = probe_watch::take_stats();
        let memory = [0x42u8; 256];
        let mut t = offlock_probe_tests::fixture(&memory, 1);
        t.hot_keys = vec![0, 0, 0];
        let (_, jobs) = t.probe_jobs();
        assert_eq!(
            jobs.rounds[0].len(),
            1,
            "same key listed thrice must probe once"
        );
        let (_c, dups, _s) = probe_watch::stats();
        assert!(dups >= 2, "coalesced_dups must count the duplicates");
    });
}
