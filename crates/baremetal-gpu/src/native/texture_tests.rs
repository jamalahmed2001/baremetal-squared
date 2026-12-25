//! Title textures on the native host: textures laid out in the console's tiled layouts in title
//! memory, detiled into host textures; textures the title places in memory itself; render targets
//! cleared through the title's views. Our own synthetic texels. Skipped without Metal.

use super::Pool;
use crate::native::glue::{self, with_list, with_title};
use crate::native::list::NativeList;
use crate::native::title::Title;
use crate::native::memory::{PoolInfo, PoolObserver};
use crate::object::{This, slot};
use baremetal_backend::resources::*;
use baremetal_formats::texture::Swizzle;
use baremetal_metal::mem::{Alias, page_size};

/// A pool of `pages` pages in the title's pool table, under `id` ([`super::take_pool_id`]).
pub(super) fn pool(id: usize, pages: usize) -> Option<Pool> {
    super::take_pool_id(id);
    // Needs a device; the title is made on first use.
    with_title(|_| ())?;
    let mem = Alias::new(pages * page_size().max(16384)).unwrap();
    // Textures earlier tests left over memory now freed and mapped here again: a new texture laid
    // out as one of them would share its copy (`Title::realize`). The title releases its own.
    let span = mem.alias as usize..mem.alias as usize + mem.len;
    with_title(|t| loop {
        let stale: Vec<usize> =
            t.at_memory.iter().filter(|(a, _)| span.contains(a)).flat_map(|(_, k)| k.clone()).collect();
        if stale.is_empty() {
            break;
        }
        for k in stale {
            t.host.release_resource(k);
            t.texture_released(k);
        }
    });
    let info = PoolInfo {
        id,
        base: mem.primary as usize,
        len: mem.len,
        memory_entry: None,
    };
    let observer = glue::pool_observer();
    observer.pool_created(&info);
    observer.mapped(mem.alias as usize, mem.len, &info, 0);
    Some(Pool { mem, release: Some((std::sync::Arc::clone(glue::pools()), info)) })
}

/// What `x`, `y` hold in mip `mip` of the test texture.
pub(super) fn texel(mip: u32, x: u32, y: u32) -> [u8; 4] {
    [x as u8, y as u8, mip as u8 * 40, 255]
}

/// Tiles a texture's mips into `pool` memory at `at`, texel by `texel`.
pub(super) fn tile(pool: &Pool, at: usize, layout: &baremetal_formats::texture::Layout) {
    let mut bytes = vec![0u8; layout.size as usize];
    for mip in 0..layout.mips.len() as u32 {
        let m = &layout.mips[mip as usize];
        let linear: Vec<u8> = (0..m.height)
            .flat_map(|y| (0..m.width).flat_map(move |x| texel(mip, x, y)))
            .collect();
        layout
            .tile(&mut bytes, mip, 0, &linear, m.width as usize * 4, linear.len())
            .unwrap();
    }
    pool.write(at, &bytes);
}

pub(super) fn read_mip(key: usize, mip: usize, w: usize, h: usize) -> Vec<u8> {
    with_title(|t| {
        let tex = t.texture_of(key).or_else(|| t.host.texture_at(key)).expect("a host texture");
        let mut out = vec![0u8; w * h * 4];
        t.host.backend.read_texture(&tex, mip, 0, &mut out, w * 4, 0);
        out
    })
    .unwrap()
}

/// A completed write through another alias updates only the band containing its texels.
#[test]
fn texture_write_watch_uploads_dirty_rows_and_preserves_unreported_changes() {
    use crate::native::textures::{prepare, write_watch::{Mode, with_test_mode}};
    with_test_mode(Mode::On, || {
        let Some(pool) = pool(9521, 64) else { return };
        let res = crate::resource::test_texture_at(
            pool.va(0), (256, 256), 3, 28, Swizzle::SW_4KB_S_X.0, 0,
        );
        let info = crate::resource::texture_info(res).unwrap();
        let key = res as usize;
        let layout = info.layout;
        tile(&pool, 0, &layout);

        let alias = baremetal_metal::mem::Stitch::new(
            pool.mem.len, &[(0, pool.mem.primary, pool.mem.len)],
        ).expect("second view of the same pool");
        let observer = glue::pool_observer();
        let pool_info = PoolInfo { id: 9521, base: pool.mem.primary as usize, len: pool.mem.len, memory_entry: None };
        observer.mapped(alias.ptr as usize, pool.mem.len, &pool_info, 0);
        let write_alias = |offset: usize, bytes: [u8; 4]| {
            // SAFETY: all fixture texels are inside the pool and GPU work is idle.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), alias.ptr.add(offset), bytes.len()) };
            crate::native::note_texture_write(alias.ptr as usize + offset, bytes.len());
        };

        with_title(|t| {
            assert!(t.realize(key));
            let jobs = t.dirty_jobs();
            t.sync(jobs);

            let first = layout.offset(0, 17, 144, 0).unwrap() as usize;
            write_alias(first, [1, 2, 3, 4]);
            let prepared = prepare(&t.dirty_jobs());
            let bands = prepared.row_uploads_for_tests(key);
            assert_eq!(bands.len(), 1);
            assert!(bands[0].contains(&144));
            assert!(bands[0].len() < 256);
            t.sync_apply(prepared);
            assert_eq!(t.uploads_of(key), 2);
        });
        let expected = |x, y, first, second| match (x, y) {
            (17, 144) => first,
            (9, 9) => second,
            _ => texel(0, x as u32, y as u32),
        };
        let check = |first, second| {
            let out = read_mip(key, 0, 256, 256);
            for (index, bytes) in out.chunks_exact(4).enumerate() {
                assert_eq!(bytes, expected(index % 256, index / 256, first, second));
            }
        };
        check([1, 2, 3, 4], texel(0, 9, 9));

        with_title(|t| {
            let first = layout.offset(0, 17, 144, 0).unwrap() as usize;
            let second = layout.offset(0, 9, 9, 0).unwrap() as usize;
            pool.write(second, &[9u8, 10, 11, 12]);
            write_alias(first, [5, 6, 7, 8]);
            let prepared = prepare(&t.dirty_jobs());
            assert!(prepared.row_uploads_for_tests(key).is_empty(), "an unreported page requires a full upload");
            t.sync_apply(prepared);
            assert_eq!(t.uploads_of(key), 3);
        });
        check([5, 6, 7, 8], [9, 10, 11, 12]);
        observer.unmapped(alias.ptr as usize, alias.len);
        glue::resource_released(res);
    });
}

/// The final compressed block row can end at a mip edge that is not block aligned.
#[test]
fn texture_write_watch_uploads_the_last_compressed_row() {
    use crate::native::textures::{prepare, write_watch::{Mode, with_test_mode}};
    with_test_mode(Mode::On, || {
        let Some(pool) = pool(9522, 16) else { return };
        let res = crate::resource::test_texture_at(
            pool.va(0), (256, 257), 3, 71, Swizzle::SW_4KB_S_X.0, 0,
        );
        let info = crate::resource::texture_info(res).unwrap();
        let key = res as usize;
        let row = Format::Bc1.row_bytes(256);
        let mut expected = vec![0x27u8; row * 65];
        pool.write(0, &vec![0x27u8; info.size]);

        with_title(|t| {
            assert!(t.realize(key));
            let jobs = t.dirty_jobs();
            t.sync(jobs);
            let changed = [3u8, 12, 23, 34, 45, 56, 67, 78];
            let at = info.layout.offset(0, 1, 64, 0).unwrap() as usize;
            pool.write(at, &changed);
            crate::native::note_texture_write(pool.va(at) as usize, changed.len());
            let prepared = prepare(&t.dirty_jobs());
            let bands = prepared.row_uploads_for_tests(key);
            assert_eq!(bands.len(), 1);
            assert_eq!(bands[0], 256..257);
            t.sync_apply(prepared);

            let texture = t.texture_of(key).unwrap();
            let mut actual = vec![0u8; expected.len()];
            t.host.backend.read_texture(&texture, 0, 0, &mut actual, row, 0);
            let at = 64 * row + changed.len();
            expected[at..at + changed.len()].copy_from_slice(&changed);
            assert_eq!(actual, expected);
        });
        glue::resource_released(res);
    });
}

/// A tiled texture with a mip chain is detiled mip by mip into its host texture when work is
/// submitted, again only when its memory changed.
#[test]
fn a_tiled_title_texture_is_detiled_into_the_host_texture() {
    let Some(pool) = pool(9101, 8) else { return };
    // The XOR modes (`_X`, `_T`) too: their equations come from the pipe configuration, not a
    // fixed pattern, and a texture of theirs is no longer left empty.
    for swizzle in [
        Swizzle::LINEAR,
        Swizzle::SW_256B_S,
        Swizzle::SW_4KB_S,
        Swizzle::SW_64KB_D,
        Swizzle::SW_4KB_S_X,
        Swizzle::SW_64KB_D_X,
        Swizzle::SW_64KB_S_T,
    ] {
        let at = 0;
        let res = crate::resource::test_texture_at(pool.va(at), (64, 32), 4, 28, swizzle.0, 0);
        let info = crate::resource::texture_info(res).unwrap();
        tile(&pool, at, &info.layout);
        let key = res as usize;
        let uploads = |key| with_title(|t| t.uploads_of(key)).unwrap();
        with_title(|t| t.sync_textures());
        // Nothing named the texture yet: no host texture, nothing detiled.
        assert_eq!(uploads(key), 0);
        let mips: Vec<(usize, usize)> = (0..4).map(|m| (64 >> m, 32 >> m)).collect();
        // Naming it makes it; the next sync fills it.
        with_title(|t| {
            assert!(t.realize(key));
            t.sync_textures();
        });
        for (mip, &(w, h)) in mips.iter().enumerate() {
            let out = read_mip(key, mip, w, h);
            for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w / 2, h / 2)] {
                let at = (y * w + x) * 4;
                assert_eq!(
                    out[at..at + 4],
                    texel(mip as u32, x as u32, y as u32),
                    "{swizzle:?} mip {mip} at {x},{y}"
                );
            }
        }
        assert_eq!(uploads(key), 1, "uploaded once");
        // Unchanged memory is not detiled again; changed memory is.
        with_title(|t| t.sync_textures());
        assert_eq!(uploads(key), 1);
        pool.write(at, &[0xFFu8; 16]);
        with_title(|t| t.sync_textures());
        assert_eq!(uploads(key), 2);
    }
}

/// `BAREMETAL_TEXTURE_DROP_TOP_MIP`: a host texture made without the top level receives the title's
/// level 1 as its level 0, and so on down the chain.
#[test]
fn a_texture_made_without_its_top_level_gets_the_lower_levels() {
    let Some(pool) = pool(9301, 8) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (64, 32), 4, 28, Swizzle::SW_64KB_D.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    tile(&pool, 0, &info.layout);
    let tiled = super::super::textures::read_memory(info.memory, info.size);
    let mut desc = info.desc().unwrap();
    (desc.width, desc.height, desc.mips) = (32, 16, 3);
    with_title(|t| {
        let tex = t.host.backend.create_texture(&desc).unwrap();
        super::super::textures::upload_from(&t.host.backend, &tex, &info, &tiled, 1).unwrap();
        for host_mip in 0..3usize {
            let (w, h) = (32 >> host_mip, 16 >> host_mip);
            let mut out = vec![0u8; w * h * 4];
            t.host.backend.read_texture(&tex, host_mip, 0, &mut out, w * 4, 0);
            for (x, y) in [(0, 0), (w - 1, h - 1), (w / 2, h / 2)] {
                let at = (y * w + x) * 4;
                assert_eq!(out[at..at + 4], texel(host_mip as u32 + 1, x as u32, y as u32), "host mip {host_mip} at {x},{y}");
            }
        }
    })
    .unwrap();
}

/// `BAREMETAL_TEXTURE_DROP_TOP_MIP=2`: a host texture made without two levels receives the title's
/// level 2 as its level 0.
#[test]
fn a_texture_made_without_two_levels_gets_the_levels_below() {
    let Some(pool) = pool(9302, 8) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (64, 32), 4, 28, Swizzle::SW_64KB_D.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    tile(&pool, 0, &info.layout);
    let tiled = super::super::textures::read_memory(info.memory, info.size);
    let mut desc = info.desc().unwrap();
    (desc.width, desc.height, desc.mips) = (16, 8, 2);
    with_title(|t| {
        let tex = t.host.backend.create_texture(&desc).unwrap();
        super::super::textures::upload_from(&t.host.backend, &tex, &info, &tiled, 2).unwrap();
        for host_mip in 0..2usize {
            let (w, h) = (16 >> host_mip, 8 >> host_mip);
            let mut out = vec![0u8; w * h * 4];
            t.host.backend.read_texture(&tex, host_mip, 0, &mut out, w * 4, 0);
            for (x, y) in [(0, 0), (w - 1, h - 1), (w / 2, h / 2)] {
                let at = (y * w + x) * 4;
                assert_eq!(out[at..at + 4], texel(host_mip as u32 + 2, x as u32, y as u32), "host mip {host_mip} at {x},{y}");
            }
        }
    })
    .unwrap();
}

/// `BAREMETAL_TRACE_PASSES`: `PASSTEX` reads each title level of a block-compressed texture
/// (`mips_nonzero`) from the host texture. With `BAREMETAL_TEXTURE_DROP_TOP_MIP` the host texture
/// has no title level 0, so title level `n` is host level `n - 1`. Read by the title's index, every
/// level came back a quarter filled and the last was past the host texture's levels (Metal: "Specified
/// mipmap level OOB"). The dropped level shows as `-`.
#[test]
fn the_pass_trace_reads_each_title_level_where_the_host_texture_has_it() {
    use super::super::textures::force_drop_top_mip;
    let _drop = force_drop_top_mip();
    let Some(pool) = pool(9380, 64) else { return };
    // DXGI 71 (BC1) 1024x1024, three levels: large enough to lose its top level.
    let res = crate::resource::test_texture_at(pool.va(0), (1024, 1024), 3, 71, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    pool.write(0, &vec![0xA5u8; info.layout.size as usize]);
    let key = res as usize;
    let line = with_title(|t| {
        assert!(t.realize(key));
        assert_eq!(t.host.dropped_count(key), 1, "made without its top level");
        t.sync_textures();
        glue::pass_mips(t, key, &info)
    })
    .unwrap();
    glue::resource_released(res);
    assert!(line.contains(" mips_nonzero=[-,1.000,1.000] "), "{line}");
}

/// `PASSTEX`'s image of a texture made without its top level is the host texture's level 0 (the
/// title's level 1), read at its own size. Read at the title's level 0 size, it filled a quarter
/// of the image and the rest read as zero.
#[test]
fn the_pass_trace_image_of_a_texture_without_its_top_level_is_its_level_1() {
    use super::super::textures::force_drop_top_mip;
    let _drop = force_drop_top_mip();
    let Some(pool) = pool(9381, 384) else { return };
    // DXGI 28 (RGBA8) 1024x1024, two levels.
    let res = crate::resource::test_texture_at(pool.va(0), (1024, 1024), 2, 28, Swizzle::SW_64KB_D.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    tile(&pool, 0, &info.layout);
    let key = res as usize;
    let (top, w, h, raw) = with_title(|t| {
        assert!(t.realize(key));
        t.sync_textures();
        let tex = t.texture_of(key).unwrap();
        glue::pass_read(t, key, &tex, [1024, 1024, 1], false, 4)
    })
    .unwrap();
    glue::resource_released(res);
    assert_eq!((top, w, h, raw.len()), (1, 512, 512, 512 * 512 * 4));
    for (x, y) in [(0, 0), (511, 0), (0, 511), (511, 511), (256, 300)] {
        let at = (y * w + x) * 4;
        assert_eq!(raw[at..at + 4], texel(1, x as u32, y as u32), "at {x},{y}");
    }
}

/// The `w`, `h` and `dropped` of each "flow: late draw texture" event.
struct FlowLines(std::sync::Arc<std::sync::Mutex<Vec<(u64, u64, u64)>>>);

impl tracing::Subscriber for FlowLines {
    fn register_callsite(&self, _: &'static tracing::Metadata<'static>) -> tracing::subscriber::Interest {
        tracing::subscriber::Interest::sometimes()
    }

    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.is_event() && metadata.target() == "baremetal_gpu::native::glue"
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        #[derive(Default)]
        struct Fields {
            message: String,
            w: u64,
            h: u64,
            dropped: u64,
        }
        impl tracing::field::Visit for Fields {
            fn record_u64(&mut self, field: &tracing::field::Field, v: u64) {
                match field.name() {
                    "w" => self.w = v,
                    "h" => self.h = v,
                    "dropped" => self.dropped = v,
                    _ => {}
                }
            }
            fn record_debug(&mut self, field: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.message = format!("{v:?}");
                }
            }
        }
        let mut fields = Fields::default();
        event.record(&mut fields);
        if fields.message == "flow: late draw texture" {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).push((fields.w, fields.h, fields.dropped));
        }
    }
}

/// `BAREMETAL_TRACE_FLOW`: the late readback of a texture made without its top level reads the
/// host texture's level 0 (the title's level 1) at its own size. The flow trace once took the
/// host's size and halved it again, and read a 1024x1024 texture's 512x512 level 0 as 256x256.
#[test]
fn the_flow_trace_reads_a_texture_without_its_top_level_at_its_host_size() {
    use super::super::textures::force_drop_top_mip;
    let _drop = force_drop_top_mip();
    let Some(pool) = pool(9382, 384) else { return };
    // DXGI 28 (RGBA8) 1024x1024, two levels.
    let res = crate::resource::test_texture_at(pool.va(0), (1024, 1024), 2, 28, Swizzle::SW_64KB_D.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    tile(&pool, 0, &info.layout);
    let key = res as usize;
    with_title(|t| {
        assert!(t.realize(key));
        assert_eq!(t.host.dropped_count(key), 1, "made without its top level");
        t.sync_textures();
    })
    .unwrap();
    let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    tracing::dispatcher::with_default(&tracing::Dispatch::new(FlowLines(lines.clone())), || glue::flow_read_back_late(key));
    glue::resource_released(res);
    let lines = lines.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert_eq!(lines, [(512, 512, 1)], "w, h and dropped of each \"flow: late draw texture\"");
}

/// Held by the tests that count on a texture staying hot: the many submissions of
/// `a_texture_blank_for_thousands_of_submissions_is_still_probed` and
/// `hot_textures_cool_by_submissions_even_when_probe_round_is_capped` cool every other test's
/// textures.
static AGING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A texture uploaded blank and written whole later (a movie's planes) is uploaded again at the
/// next submission, not a scanner round later (a round is seconds long once the title streams).
#[test]
fn a_texture_uploaded_blank_is_probed_at_each_submission() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    // 256 KiB: 64 pages, more than a sampling probe reads.
    let Some(pool) = pool(9105, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    // One title lock for the whole test, and no probe deadline: see
    // `a_texture_rewritten_whole_is_read_whole_only_now_and_then`.
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 1, "the blank first upload");
        pool.write(0, &vec![0xABu8; info.size]);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 2, "uploaded again at the next submission");
        // Its samples showed that write, as they show a streamed texture's: it is not read whole
        // at every submission after it (thousands of those were most of what a world submission
        // read).
        let reads = (0..crate::native::textures::WHOLE_EVERY)
            .filter(|_| {
                let jobs = t.sync_jobs();
                let read = jobs.iter().any(|j| j.key == key);
                t.sync(jobs);
                read
            })
            .count();
        assert!(reads <= 1, "read whole {reads} times in a whole-read period");
        // A glyph's worth of bytes in page 3 (a page a sampling probe would skip).
        pool.write(3 * 4096 + 100, &[1u8; 16]);
        // (Twice the period: other tests' textures share what a submission spares for these reads.)
        let n = (1..=2 * crate::native::textures::WHOLE_EVERY).find(|_| {
            t.sync_dirty_without_probe_deadline();
            t.uploads_of(key) == 3
        });
        assert!(n.is_some(), "a small write is seen within a whole-read period or two");
        pool.write(5 * 4096 + 100, &[1u8; 16]);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 4, "and, its samples having missed one, the next at the next submission");
    });
}

/// A texture uploaded blank stays hot however long it stays blank: the boot movie's planes are
/// made about 40 s (thousands of submissions) before the movie decodes into them, and once cold
/// their first frames waited seconds for the scanner (green).
#[test]
fn a_texture_blank_for_thousands_of_submissions_is_still_probed() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9123, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    // One title lock for the whole test, and no probe deadline for the submission after the write:
    // other tests leave hundreds of blank textures, and a round the deadline cuts short under load
    // probes only `MIN_SYNC_HOT` of them, so a few submissions may not reach this one.
    with_title(|t| {
        assert!(t.realize(key));
        for _ in 0..2000 {
            t.sync_dirty();
        }
        assert_eq!(t.uploads_of(key), 1, "the blank first upload");
        pool.write(0, &vec![0xABu8; info.size]);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 2, "still probed: the first frame is uploaded at the next submission");
    });
}

/// What the submission's probes (not the scanner) find written, over enough rounds to reach every
/// texture another test left. All that was found is uploaded only at the end, so a mark of the
/// scanner's cannot hide a probe's.
fn found_by_probes(t: &mut glue::MetalTitle) -> std::collections::HashSet<usize> {
    let (mut found, mut jobs) = (std::collections::HashSet::new(), Vec::new());
    for _ in 0..64 {
        let (initial, probes) = t.probe_jobs();
        let written = t.apply_probes(crate::native::textures::read_probes(probes));
        found.extend(written.iter().map(|j| j.key));
        jobs.extend(initial);
        jobs.extend(written);
    }
    t.sync(jobs);
    found
}

/// A movie's planes made over old bytes (memory the title uses again) are not blank at their first
/// upload. Each is still probed until it is first written, however long that takes and whenever the
/// others are: left to the scanner, its old bytes show as noise for as long as a round takes. Once
/// written it cools as any other.
#[test]
fn planes_made_over_old_bytes_are_probed_until_each_is_written() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    const STRIDE: usize = 256 << 10;
    let Some(pool) = pool(9370, 3 * STRIDE / page_size() + 1) else { return };
    pool.write(0, &vec![0x5Au8; 3 * STRIDE]);
    let keys: Vec<usize> = [(128, 128), (256, 256), (128, 128)]
        .into_iter()
        .enumerate()
        .map(|(i, size)| crate::resource::test_texture_at(pool.va(i * STRIDE), size, 1, 61, Swizzle::LINEAR.0, 0) as usize)
        .collect();
    let sizes: Vec<usize> = keys.iter().map(|&k| crate::resource::texture_info(k as _).unwrap().size).collect();
    assert!(sizes.iter().all(|&n| n <= STRIDE));
    with_title(|t| {
        assert!(keys.iter().all(|&k| t.realize(k)));
        for _ in 0..2000 {
            t.sync_dirty();
        }
        assert!(keys.iter().all(|&k| t.uploads_of(k) == 1), "the first upload, of the old bytes");
        for i in 0..3 {
            pool.write(i * STRIDE, &vec![0x11 * (i as u8 + 1); sizes[i]]);
            let found = found_by_probes(t);
            assert!(found.contains(&keys[i]), "plane {i} is found by a probe, not left to the scanner");
            assert!(keys[i + 1..].iter().all(|k| !found.contains(k)), "the planes not written yet are not");
            assert_eq!(t.uploads_of(keys[i]), 2, "plane {i} is uploaded again");
        }
        for _ in 0..=crate::native::textures::HOT + 1 {
            t.sync_dirty_without_probe_deadline();
        }
        assert!(keys.iter().all(|k| !t.hot_keys.contains(k)), "written once, they cool");
    });
}

/// Textures of other kinds made over old bytes are left to the scanner until they are written: the
/// world streams thousands, and all of them probed would take the time the others' probes need.
#[test]
fn other_textures_made_over_old_bytes_are_left_to_the_scanner() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    const STRIDE: usize = 256 << 10;
    // Four bytes a texel, a mip chain, blocks, and one shaders may write (0x4).
    let kinds = [(1, 28, 0), (3, 61, 0), (1, 80, 0), (1, 61, 0x4)];
    let Some(pool) = pool(9371, kinds.len() * STRIDE / page_size() + 1) else { return };
    pool.write(0, &vec![0x5Au8; kinds.len() * STRIDE]);
    let keys: Vec<usize> = kinds
        .into_iter()
        .enumerate()
        .map(|(i, (mips, format, flags))| {
            crate::resource::test_texture_at(pool.va(i * STRIDE), (128, 128), mips, format, Swizzle::LINEAR.0, flags) as usize
        })
        .collect();
    with_title(|t| {
        assert!(keys.iter().all(|&k| t.realize(k)));
        t.sync_dirty_without_probe_deadline();
        for (k, kind) in keys.iter().zip(kinds) {
            assert_eq!(t.uploads_of(*k), 1, "{kind:?}: the first upload");
            assert!(!t.hot_keys.contains(k) && !t.blank_keys.contains(k), "{kind:?} is probed");
        }
    });
}

/// A blank texture written in the same submission as other blank textures is still probed in it:
/// one leaving the round after the wrap moved the last key into its place, which was probed a
/// second time if the round had probed it already, and the key just before the round's start not
/// at all.
#[test]
fn a_blank_texture_leaving_after_the_wrap_does_not_skip_another() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    const SIZE: usize = 64 * 64 * 4;
    let Some(pool) = pool(9141, 8 * SIZE / page_size().max(16384) + 1) else { return };
    // Four blank textures, only they in the list in this order, the round starting at the last:
    // it probes 3, wraps to 0. Writing 1 and 2: 1 leaves and its place takes 3, probed already.
    // Writing 0, 1 and 2: 0 leaves (3 takes its place, probed), then 1 leaves and 2 takes its
    // place, not probed yet.
    for (case, written, uploads) in [(0, &[1, 2][..], [1, 2, 2, 1]), (1, &[0, 1, 2][..], [2, 2, 2, 1])] {
        let at = |i: usize| (4 * case + i) * SIZE;
        let keys: Vec<usize> = (0..4)
            .map(|i| crate::resource::test_texture_at(pool.va(at(i)), (64, 64), 1, 28, Swizzle::LINEAR.0, 0) as usize)
            .collect();
        with_title(|t| {
            for &key in &keys {
                assert!(t.realize(key));
            }
            t.sync_dirty_without_probe_deadline();
            let others = std::mem::replace(&mut t.blank_keys, keys.clone());
            t.blank_cursor = 3;
            for &i in written {
                pool.write(at(i), &[1u8; SIZE]);
            }
            t.sync_dirty_without_probe_deadline();
            let got: Vec<u64> = keys.iter().map(|&k| t.uploads_of(k)).collect();
            t.blank_keys.extend(others);
            assert_eq!(got, uploads, "every written texture is uploaded at the next submission (writing {written:?})");
        });
    }
}

/// A texture rewritten whole (a movie's chroma plane) is not read whole at every submission, yet
/// a small write its samples miss is still seen within `WHOLE_EVERY` submissions, and from then
/// on at the next one (a glyph atlas).
#[test]
fn a_texture_rewritten_whole_is_read_whole_only_now_and_then() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9124, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    // The title is shared, so the test holds its lock throughout: another test's submission in
    // between probes and uploads this texture too, and the follow-up whole read after a missed
    // write may then already be spent when the next write comes ("at the next" fails). And no
    // probe deadline: other tests' textures stay hot after them (the 200 of
    // `a_hot_texture_is_probed_at_each_submission_among_hundreds`), and a round the deadline cuts
    // short under load may not reach this one ("at once" fails).
    with_title(|t| {
        assert!(t.realize(key));
        let mut sync = || {
            t.sync_dirty_without_probe_deadline();
            t.uploads_of(key)
        };
        assert_eq!(sync(), 1, "the blank first upload");
        for (i, n) in [(1u8, 2), (2, 3), (3, 4)] {
            pool.write(0, &vec![i; info.size]);
            assert_eq!(sync(), n, "a whole rewrite is seen by the samples at once");
            sync();
        }
        // A glyph's worth of bytes in page 3 (a page the samples skip).
        pool.write(3 * 4096 + 100, &[9u8; 16]);
        // (Twice the period: other tests' textures share what a submission spares for these reads.)
        let n = (1..=2 * crate::native::textures::WHOLE_EVERY).find(|_| sync() == 5);
        assert!(n.is_some(), "a write the samples miss is seen within a whole-read period or two");
        pool.write(5 * 4096 + 100, &[9u8; 16]);
        assert_eq!(sync(), 6, "and the next one at the next submission");
    });
}

/// A texture whose last write missed the sampled pages (a streamed mip tail, or a single glyph) is
/// checked whole at the next probe for a burst, then returns to periodic checks with backoff once
/// a whole read finds nothing changed instead of reading whole at every probe until it cools.
#[test]
fn a_missed_write_not_followed_by_another_backs_off_whole_reads() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9131, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty();
        assert_eq!(t.uploads_of(key), 1);
    });
    pool.write(0, &vec![0xABu8; info.size]);
    with_title(|t| {
        t.sync_dirty();
        assert_eq!(t.uploads_of(key), 2);
    });
    // Write in page 3, which the 8 sampled pages skip.
    pool.write(3 * 4096 + 100, &[7u8; 16]);
    with_title(|t| {
        let found = (1..=2 * crate::native::textures::WHOLE_EVERY).any(|_| {
            t.sync_dirty();
            t.uploads_of(key) == 3
        });
        assert!(found, "missed-sample write uploaded");
    });
    // Over 64 idle submissions: 1 immediate follow-up check, then +8, +16, +32 (at most 4 reads,
    // instead of all 64).
    with_title(|t| {
        let reads = (0..64)
            .filter(|_| {
                let jobs = t.sync_jobs();
                let read = jobs.iter().any(|j| j.key == key);
                t.sync(jobs);
                read
            })
            .count();
        assert!(reads <= 4, "unchanged texture read whole {reads} times across 64 idle submissions");
    });
}

/// A movie plane uploaded blank among hundreds of other hot textures (a title streaming) is still
/// probed at the next submission when the probe deadline allows it: a count limit on the probes
/// left its first frames green.
/// (Every texture is written, so which one a limited probe reaches first does not matter.)
#[test]
fn a_hot_texture_is_probed_at_each_submission_among_hundreds() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    const N: usize = 200;
    const STRIDE: usize = 64 << 10;
    let Some(pool) = pool(9121, N * STRIDE / page_size() + 1) else { return };
    let keys: Vec<usize> = (0..N)
        .map(|i| crate::resource::test_texture_at(pool.va(i * STRIDE), (64, 64), 1, 28, Swizzle::LINEAR.0, 0) as usize)
        .collect();
    let size = crate::resource::texture_info(keys[0] as _).unwrap().size;
    with_title(|t| {
        for &k in &keys {
            assert!(t.realize(k));
        }
        t.sync_dirty();
        assert!(keys.iter().all(|&k| t.uploads_of(k) == 1), "every blank upload");
        let bytes = vec![0xABu8; size];
        for i in 0..N {
            pool.write(i * STRIDE, &bytes);
        }
        t.sync_dirty_without_probe_deadline();
        // The scanner can trigger uploads too. The probe removes written textures from blank_keys.
        let probed = keys.iter().filter(|&k| !t.blank_keys.contains(k)).count();
        assert_eq!(probed, N, "all {N} blank textures probed in one submission");
        let seen = keys.iter().filter(|&&k| t.uploads_of(k) == 2).count();
        assert_eq!(seen, N, "all {N} hot textures written, seen at the next submission");
    });
}

/// Hundreds of hot textures cool after `HOT` submissions even when each submission's probe budget
/// can visit only `MIN_SYNC_HOT` of them, while a texture written again inside the window stays hot.
#[test]
fn hot_textures_cool_by_submissions_even_when_probe_round_is_capped() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    const N: usize = 128;
    const STRIDE: usize = 64 << 10;
    let Some(pool) = pool(9132, N * STRIDE / page_size() + 1) else { return };
    let keys: Vec<usize> = (0..N)
        .map(|i| crate::resource::test_texture_at(pool.va(i * STRIDE), (64, 64), 1, 28, Swizzle::LINEAR.0, 0) as usize)
        .collect();
    let size = crate::resource::texture_info(keys[0] as _).unwrap().size;
    let refreshed = keys[N - 1];
    with_title(|t| {
        for &k in &keys {
            assert!(t.realize(k));
        }
        t.sync_dirty_without_probe_deadline();
        assert!(keys.iter().all(|&k| t.uploads_of(k) == 1));
        let first = vec![0x33u8; size];
        for i in 0..N {
            pool.write(i * STRIDE, &first);
        }
        t.sync_dirty_without_probe_deadline();
        assert!(keys.iter().all(|&k| t.uploads_of(k) == 2 && t.hot_keys.contains(&k)));

        let hot = crate::native::textures::HOT as usize;
        for step in 0..hot {
            if step == hot / 2 {
                pool.write((N - 1) * STRIDE, &vec![0x77u8; size]);
                t.sync_dirty_without_probe_deadline();
                assert_eq!(t.uploads_of(refreshed), 3);
                continue;
            }
            let jobs = t.sync_jobs_within(Some(std::time::Duration::ZERO));
            t.sync(jobs);
        }
        // One more submission sweeps every expired texture. Without a deadline: the shared title
        // can hold other tests' hot textures that take a capped round's probes before ours.
        t.sync_dirty_without_probe_deadline();

        let still_hot = keys[..N - 1].iter().filter(|&&k| t.hot_keys.contains(&k)).count();
        assert_eq!(still_hot, 0, "all unchanged textures cooled after HOT submissions");
        assert!(t.hot_keys.contains(&refreshed), "texture written inside the window stays hot");

        pool.write((N - 1) * STRIDE, &vec![0xCCu8; size]);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(refreshed), 4, "still-hot texture is probed on the next submission");
    });
}

/// #229: a 4 MiB A8 glyph atlas rewritten in place goes minutes between new strings while world
/// streaming fills `hot_keys` past a submission's probe budget and dozens of small static A8 UI
/// masks load ahead of it at boot. Even after `HOT` submissions and repeated idle probes, a new
/// glyph written outside the sampled pages must reach the host at the next submission, on both the
/// off-lock and locked probe paths.
#[test]
fn a_glyph_written_into_a_4_mib_atlas_long_after_its_last_change_uploads_next_submission() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    const SMALL_A8: usize = 32;
    const SMALL_STRIDE: usize = 4096;
    const ATLAS_OFF: usize = SMALL_A8 * SMALL_STRIDE;
    const ATLAS: usize = 2048 * 2048;
    const RGBA_OFF: usize = ATLAS_OFF + ATLAS;
    const RGBA_SIZE: usize = 512 * 512 * 4;
    const STREAMED_OFF: usize = RGBA_OFF + RGBA_SIZE;
    const STREAMED: usize = 96;
    const STRIDE: usize = 16 << 10;
    let total = STREAMED_OFF + STREAMED * STRIDE;
    let Some(pool) = pool(9199, total / page_size() + 2) else { return };
    // 32 small static A8 UI masks loaded non-blank ahead of the 4 MiB glyph atlas (26 observed at
    // boot in the title): #258 keeps them sampled in `hot_keys` until a first write, and they must
    // not enter `glyph_keys` or crowd whole probes of the 2048x2048 atlas.
    for i in 0..SMALL_A8 {
        pool.write(i * SMALL_STRIDE, &[0x80u8; 64 * 64]);
    }
    let small_icons: Vec<usize> = (0..SMALL_A8)
        .map(|i| crate::resource::test_texture_at(pool.va(i * SMALL_STRIDE), (64, 64), 1, 65, Swizzle::LINEAR.0, 0) as usize)
        .collect();
    // DXGI 65 (A8_UNORM), 2048x2048, single mip: 4 MiB, as the UI text atlas is.
    let atlas = crate::resource::test_texture_at(pool.va(ATLAS_OFF), (2048, 2048), 1, 65, Swizzle::LINEAR.0, 0) as usize;
    let rgba_atlas = crate::resource::test_texture_at(pool.va(RGBA_OFF), (512, 512), 1, 28, Swizzle::LINEAR.0, 0) as usize;
    let streamed: Vec<usize> = (0..STREAMED)
        .map(|i| crate::resource::test_texture_at(pool.va(STREAMED_OFF + i * STRIDE), (64, 64), 1, 28, Swizzle::LINEAR.0, 0) as usize)
        .collect();
    with_title(|t| {
        for &k in &small_icons {
            assert!(t.realize(k));
        }
        assert!(t.realize(atlas));
        for &k in &streamed {
            assert!(t.realize(k));
        }
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(atlas), 1, "initial blank upload");

        // First glyph packed near the top of the blank 4 MiB atlas (page 3, missed by `probe_nonzero`'s
        // middle sample) must upload on the next frame, and a second glyph at page 5 on the frame
        // after (using explicit frame numbers so earlier `frame::tests` cannot leave a non-zero
        // `frame::current()` frozen across submissions).
        let test_frame = std::cell::Cell::new(crate::frame::current().saturating_add(1000));
        let next_frame = || {
            let f = test_frame.get() + 1;
            test_frame.set(f);
            f
        };
        pool.write(ATLAS_OFF + 3 * 4096 + 128, &[0xE0u8; 32]);
        let submit_offlock = |t: &mut crate::native::glue::MetalTitle| {
            let (mut jobs, snap) = t.probe_jobs_for_frame(next_frame());
            let res = crate::native::textures::read_probes(snap);
            let extra = t.apply_probes(res);
            let mut seen: std::collections::HashSet<_> = jobs.iter().map(|j| j.key).collect();
            jobs.extend(extra.into_iter().filter(|j| seen.insert(j.key)));
            t.sync(jobs);
        };
        submit_offlock(t);
        assert_eq!(t.uploads_of(atlas), 2, "first glyph into blank atlas uploads on next frame");
        pool.write(ATLAS_OFF + 5 * 4096 + 128, &[0xE0u8; 32]);
        submit_offlock(t);
        assert_eq!(t.uploads_of(atlas), 3, "second glyph batch uploads on next frame");

        // Streamed textures become hot after the atlas, filling `hot_keys` past `MIN_SYNC_HOT`.
        let full = vec![0x5Au8; 64 * 64 * 4];
        for i in 0..STREAMED {
            pool.write(STREAMED_OFF + i * STRIDE, &full);
        }
        t.sync_dirty_without_probe_deadline();

        // Long quiet spell: advance `sync_serial` well past `HOT` (`dirty_jobs`) and run 16 full
        // probe rounds past `WHOLE_BACKOFF_MAX` without spending minutes in unoptimized debug
        // hashing on 4 MiB * 2,500 rounds.
        let age_past_hot = |t: &mut crate::native::glue::MetalTitle| {
            for _ in 0..(crate::native::textures::HOT as usize + 16) {
                let d = t.dirty_jobs();
                t.sync(d);
            }
        };
        age_past_hot(t);
        for _ in 0..16 {
            submit_offlock(t);
        }
        assert!(
            small_icons.iter().all(|k| !t.glyph_keys.contains(k)),
            "small static A8 masks must not enter glyph_keys or crowd whole glyph probes"
        );
        assert!(t.glyph_keys.contains(&atlas), "2048x2048 A8 atlas stays in glyph_keys");
        for i in 0..STREAMED {
            pool.write(STREAMED_OFF + i * STRIDE, &vec![0x6Bu8; 64 * 64 * 4]);
        }
        t.sync_dirty_without_probe_deadline();
        t.hot_cursor = 0;

        // Write a new glyph at row 241, x 815 (page 120, outside all 8 sampled windows): must
        // reach the host at the very next submission on the off-lock path.
        pool.write(ATLAS_OFF + 241 * 2048 + 815, &[0xFFu8; 24]);
        submit_offlock(t);
        assert_eq!(t.uploads_of(atlas), 4, "off-lock path uploads new glyph at the next submission");

        // And on the locked reference path after another quiet spell past `HOT`.
        age_past_hot(t);
        for _ in 0..16 {
            let jobs = t.sync_jobs_within_for_frame(Some(std::time::Duration::ZERO), next_frame());
            t.sync(jobs);
        }
        for i in 0..STREAMED {
            pool.write(STREAMED_OFF + i * STRIDE, &vec![0x7Cu8; 64 * 64 * 4]);
        }
        t.sync_dirty_without_probe_deadline();
        t.hot_cursor = 0;

        pool.write(ATLAS_OFF + 260 * 2048 + 900, &[0xEEu8; 24]);
        let jobs = t.sync_jobs_within_for_frame(Some(std::time::Duration::ZERO), next_frame());
        t.sync(jobs);
        assert_eq!(t.uploads_of(atlas), 5, "locked path uploads new glyph on next frame");

        // Also cover a non-A8 (RGBA8) single-mip glyph cache identified by `GLYPH_CACHE_REWRITES`.
        t.texture_released(atlas);
        pool.write(RGBA_OFF, &vec![0u8; RGBA_SIZE]);
        assert!(t.realize(rgba_atlas));
        t.sync_dirty_without_probe_deadline();
        pool.write(RGBA_OFF, &vec![0x11u8; RGBA_SIZE]);
        t.sync_dirty_without_probe_deadline();
        for (page, expected) in [(3usize, 3u64), (5, 4)] {
            pool.write(RGBA_OFF + page * 4096 + 64, &[0xA5u8; 32]);
            let uploaded = (0..=2 * crate::native::textures::WHOLE_EVERY as usize).any(|_| {
                t.sync_dirty_without_probe_deadline();
                t.uploads_of(rgba_atlas) == expected
            });
            assert!(uploaded);
        }
        age_past_hot(t);
        for _ in 0..16 {
            submit_offlock(t);
        }
        pool.write(RGBA_OFF + 7 * 4096 + 64, &[0x5Au8; 32]);
        submit_offlock(t);
        assert_eq!(t.uploads_of(rgba_atlas), 5, "RGBA8 glyph cache uploads at the next submission");

        t.texture_released(rgba_atlas);
        for k in small_icons {
            t.texture_released(k);
        }
        for k in streamed {
            t.texture_released(k);
        }
    });
}

/// A submission's textures are read and detiled on several threads: each host texture gets its
/// own memory's texels, once.
#[test]
fn textures_read_on_several_threads_get_their_own_texels() {
    const N: usize = 48;
    const STRIDE: usize = 64 << 10;
    let Some(pool) = pool(9125, N * STRIDE / page_size() + 1) else { return };
    let keys: Vec<usize> = (0..N)
        .map(|i| {
            let res = crate::resource::test_texture_at(pool.va(i * STRIDE), (64, 64), 1, 28, Swizzle::SW_4KB_S.0, 0);
            let layout = crate::resource::texture_info(res).unwrap().layout;
            let mut bytes = vec![0u8; layout.size as usize];
            let texels = vec![i as u8 + 1; 64 * 64 * 4];
            layout.tile(&mut bytes, 0, 0, &texels, 64 * 4, texels.len()).unwrap();
            pool.write(i * STRIDE, &bytes);
            res as usize
        })
        .collect();
    with_title(|t| {
        for &k in &keys {
            assert!(t.realize(k));
        }
        t.sync_dirty();
        assert!(keys.iter().all(|&k| t.uploads_of(k) == 1), "each uploaded once");
    });
    for (i, &k) in keys.iter().enumerate() {
        assert!(read_mip(k, 0, 64, 64).iter().all(|&b| b == i as u8 + 1), "texture {i} holds its own texels");
    }
}

/// A texture released while a submission read its memory (without the host's lock): what was read
/// is not uploaded into the texture that has its key by then.
#[test]
fn memory_read_for_a_texture_released_meanwhile_is_dropped() {
    let Some(pool) = pool(9126, 8) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![7u8; info.size]);
    with_title(|t| {
        assert!(t.realize(key));
        let jobs = t.sync_jobs();
        assert!(jobs.iter().any(|j| j.key == key));
        let prepared = crate::native::textures::prepare(&jobs);
        // Released, and another made at its key, while the memory was read.
        t.texture_released(key);
        t.texture_created(key, info.clone());
        assert!(t.realize(key));
        t.sync_apply(prepared);
        assert_eq!(t.uploads_of(key), 0, "the new texture gets nothing read for the old one");
        t.sync_dirty();
        assert_eq!(t.uploads_of(key), 1, "and is filled at the next submission");
    });
}

/// A GPU copy into a texture recorded while a submission read its memory (without the host's
/// lock): the texture is the GPU's by then, and what was read is not uploaded over it.
#[test]
fn memory_read_for_a_texture_a_copy_writes_meanwhile_is_dropped() {
    let Some(pool) = pool(9128, 8) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![7u8; info.size]);
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty();
        assert_eq!(t.uploads_of(key), 1);
        pool.write(0, &vec![8u8; info.size]);
        let jobs = t.jobs(vec![key]);
        assert_eq!(jobs.len(), 1);
        let prepared = crate::native::textures::prepare(&jobs);
        t.gpu_written(key);
        t.sync_apply(prepared);
        assert_eq!(t.uploads_of(key), 1, "the copy's destination is not filled from title memory");
        assert!(t.jobs(vec![key]).is_empty(), "nor read for it again");
    });
}

/// A texture just uploaded is not read whole again until its memory changes: neither its first
/// probe as a hot texture nor the scanner's next round reports what the submission read.
#[test]
fn a_texture_just_uploaded_is_not_read_again_until_it_changes() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    // 8 MiB: more than a probe reads whole.
    let Some(pool) = pool(9127, (8 << 20) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (2048, 1024), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    // A submission: whether it reads the texture, and the texture's uploads after it.
    let submit = || {
        with_title(|t| {
            let jobs = t.sync_jobs();
            let read = jobs.iter().any(|j| j.key == key);
            t.sync(jobs);
            (read, t.uploads_of(key))
        })
        .unwrap()
    };
    // Written under the lock, so that no other test's submission reads half of it.
    let write = |bytes: &[u8]| with_title(|_| pool.write(0, bytes)).unwrap();
    with_title(|t| assert!(t.realize(key)));
    assert_eq!(submit().1, 1, "the blank first upload");
    write(&vec![0xABu8; info.size]);
    // Within a few submissions (other tests' blank textures share the probe's time budget), this
    // test's or another's.
    assert!((1..=4).any(|_| submit().1 == 2), "written, so uploaded again");
    for _ in 0..20 {
        // Time for a round of the scanner.
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(submit(), (false, 2), "read again though nothing was written");
    }
    write(&[1u8; 16]);
    assert!((1..=4).any(|_| submit().1 == 3), "a write is seen");
}

/// A texture whose memory was partly unreadable when first uploaded (a page the title had not
/// mapped yet: zeros there) is uploaded again once that page can be read, though no byte of title
/// memory changed: the zeros it read were not the memory's.
#[test]
fn a_page_that_becomes_readable_after_the_upload_is_uploaded() {
    use baremetal_platform::mem::{Protect, protect};
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    if with_title(|_| ()).is_none() {
        return;
    }
    let page = page_size().max(16384);
    let mem = Alias::new(8 * page).unwrap();
    // 128x128 RGBA8, linear: 64 KiB, its rows 32 at a time a 16 KiB page. Keeping this mapping
    // outside PoolTable exercises page-level `NO_ACCESS` -> `READ_WRITE` fault-checked reads
    // even with `BAREMETAL_PLAIN_READS=1`.
    let res = crate::resource::test_texture_at(mem.alias as u64, (128, 128), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    let init = vec![0xABu8; info.size];
    with_title(|_| {
        // SAFETY: `mem.alias` covers `8 * page >= info.size` bytes and is currently `READ_WRITE`.
        unsafe { std::ptr::copy_nonoverlapping(init.as_ptr(), mem.alias, info.size) };
    });
    // SAFETY: a page of this test's alias; protected and opened again only here.
    let hole = unsafe { mem.alias.add(page) };
    // SAFETY: `hole` is one aligned page inside `mem.alias`.
    unsafe { protect(hole, page, Protect::NO_ACCESS).unwrap() };
    let texel = || read_mip(key, 0, 128, 128)[page + 4];
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
    });
    assert_eq!(read_mip(key, 0, 128, 128)[page - 4], 0xAB, "the readable page");
    assert_eq!(texel(), 0, "the unreadable page reads zeros");
    // SAFETY: as above.
    unsafe { protect(hole, page, Protect::READ_WRITE).unwrap() };
    let filled = (0..200).any(|_| {
        with_title(|t| t.sync_dirty_without_probe_deadline());
        std::thread::sleep(std::time::Duration::from_millis(5));
        texel() == 0xAB
    });
    with_title(|t| {
        t.host.release_resource(key);
        t.texture_released(key);
    });
    drop(mem);
    assert!(filled, "the page read zeros after it became readable");
}

/// A block-compressed texture: 16 bytes a 4x4 block, in the console's layout, detiled as blocks.
#[test]
fn a_block_compressed_title_texture_is_detiled_as_blocks() {
    let Some(pool) = pool(9102, 4) else { return };
    // BC7 (98): a 32x16 texture is 8x4 blocks.
    let res = crate::resource::test_texture_at(pool.va(0), (32, 16), 1, 98, Swizzle::SW_64KB_D.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    assert_eq!(info.layout.desc.element_bytes, 16);
    let m = &info.layout.mips[0];
    let blocks: Vec<u8> = (0..m.width * m.height * 16).map(|i| (i * 7) as u8).collect();
    let mut bytes = vec![0u8; info.layout.size as usize];
    info.layout
        .tile(&mut bytes, 0, 0, &blocks, m.width as usize * 16, blocks.len())
        .unwrap();
    pool.write(0, &bytes);
    let key = res as usize;
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_textures();
        let tex = t.texture_of(key).unwrap();
        let mut out = vec![0u8; blocks.len()];
        t.host.backend.read_texture(&tex, 0, 0, &mut out, m.width as usize * 16, 0);
        assert_eq!(out, blocks);
    });
}

/// A texture a view names by memory address and description, without a resource object (the
/// console's `CreateShaderResourceViewPlaced`): the host makes it when the view is written.
#[test]
fn a_placed_texture_view_makes_and_fills_its_texture() {
    let Some(pool) = pool(9103, 4) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::SW_64KB_S.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    tile(&pool, 0, &info.layout);
    let words = crate::resource::texture_desc(res).unwrap();
    let heap = crate::descriptor::test_heap(false, 4);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let mut view = [0u32; 16];
    (view[0], view[1], view[5]) = (28, 4, 1);
    (view[10], view[11]) = (pool.va(0) as u32, (pool.va(0) >> 32) as u32);
    crate::descriptor::create_placed_srv(std::ptr::null(), &words, &view, start);
    // The heap is made (and the view written into it) when a list names it.
    let key = crate::native::textures::placed_key(pool.va(0), &words);
    with_title(|t| {
        assert!(t.host.knows(key), "made when the view was written");
        t.sync_textures();
    });
    let out = read_mip(key, 0, 32, 32);
    assert_eq!(out[(5 * 32 + 9) * 4..][..4], texel(0, 9, 5));
}

/// A placed texture has no object the title releases: it goes when another description is placed
/// at its address, and when its pool is released.
#[test]
fn a_placed_texture_goes_when_replaced_and_with_its_pool() {
    let Some(pool) = pool(9107, 4) else { return };
    let heap = crate::descriptor::test_heap(false, 4);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let place = |size: u32| {
        let res = crate::resource::test_texture_at(pool.va(0), (size.into(), size), 1, 28, Swizzle::SW_64KB_S.0, 0);
        let words = crate::resource::texture_desc(res).unwrap();
        let mut view = [0u32; 16];
        (view[0], view[1], view[5]) = (28, 4, 1);
        (view[10], view[11]) = (pool.va(0) as u32, (pool.va(0) >> 32) as u32);
        crate::descriptor::create_placed_srv(std::ptr::null(), &words, &view, start);
        crate::native::textures::placed_key(pool.va(0), &words)
    };
    let first = place(32);
    assert!(with_title(|t| t.host.knows(first)).unwrap());
    let second = place(16);
    assert_ne!(first, second);
    with_title(|t| {
        assert!(t.host.knows(second));
        assert!(!t.host.knows(first), "replaced at its address");
    });
    let info = PoolInfo {
        id: 9107,
        base: pool.mem.primary as usize,
        len: pool.mem.len,
        memory_entry: None,
    };
    glue::pool_observer().pool_released(&info);
    with_title(|t| {
        t.sync_dirty();
        assert!(!t.host.knows(second), "released with its pool");
        assert!(t.texture_of(second).is_none());
    });
}

/// Synthetic placed SRVs use the resource's format and expose its full mip/layer range.
fn placed_srv(address: u64, words: &[u32; 14], handle: u64) -> usize {
    let layers = words[7] & 0xffff;
    let mut view = [0u32; 16];
    (view[0], view[1], view[5]) = (words[8], if layers > 1 { 5 } else { 4 }, u32::MAX);
    view[7] = layers;
    (view[10], view[11]) = (address as u32, (address >> 32) as u32);
    crate::descriptor::create_placed_srv(std::ptr::null(), words, &view, handle);
    crate::native::textures::placed_key(address, words)
}

#[test]
fn a_placed_view_at_a_gpu_written_textures_address_shows_that_texture() {
    let Some(pool) = pool(9251, 4) else { return };
    let object = crate::resource::test_texture_at(pool.va(0), (32, 16), 1, 42, Swizzle::LINEAR.0, 4);
    let owner = object as usize;
    let mut words = crate::resource::texture_desc(object).unwrap();
    (words[8], words[12]) = (67, 0);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let texels: Vec<u8> = (0..32 * 16u32).flat_map(|i| (0x8100_0000 + i).to_le_bytes()).collect();
    with_title(|t| {
        assert!(t.realize(owner));
        // A producer submission syncs the owner's initial contents before its GPU write.
        t.sync_textures();
        let texture = t.texture_of(owner).unwrap();
        t.host.backend.upload_texture(&texture, 0, 0, &texels, 32 * 4, 0);
        t.host.heap(HeapKind::Resource, handle, 4).unwrap();
    }).unwrap();
    let key = placed_srv(pool.va(0), &words, handle);
    with_title(|t| {
        assert!(std::rc::Rc::ptr_eq(&t.host.texture_at(key).unwrap(), &t.texture_of(owner).unwrap()));
        assert_eq!(t.format_of(key), None, "the placed view has no texture copy of its own");
        assert!(!t.textures.contains_key(&key) && !t.pending.contains_key(&key));
        assert!(!t.texture_watched(key) && !t.unloaded.contains(&key));
        assert!(t.jobs(vec![key]).is_empty());
        assert!(t.host.heap_at(handle).unwrap().0.mirrored.borrow().contains_key(&0), "the cast view was mirrored");
        let uploads = t.uploads_of(owner);
        t.sync_textures();
        t.sync_dirty();
        assert_eq!(t.uploads_of(owner), uploads, "alias creation must not schedule another owner upload");
        assert_eq!(t.uploads_of(key), 0);
    }).unwrap();
    assert_eq!(read_mip(key, 0, 32, 16), texels, "the zero title memory must not replace the GPU's words");
    glue::resource_released(object);
}

#[test]
fn releasing_a_gpu_written_texture_releases_its_placed_alias() {
    let Some(pool) = pool(9253, 4) else { return };
    let object = crate::resource::test_texture_at(pool.va(0), (32, 16), 1, 42, Swizzle::LINEAR.0, 4);
    let mut words = crate::resource::texture_desc(object).unwrap();
    (words[8], words[12]) = (67, 0);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    // The view must find and realize a pending object too.
    let key = placed_srv(pool.va(0), &words, handle);
    let old = with_title(|t| {
        assert!(t.shared.values().flatten().any(|(_, placed, _)| *placed == key));
        assert!(std::rc::Rc::ptr_eq(&t.host.texture_at(key).unwrap(), &t.texture_of(object as usize).unwrap()));
        t.host.texture_at(key).unwrap()
    }).unwrap();
    glue::resource_released(object);
    with_title(|t| {
        assert!(!t.host.knows(key));
        assert!(!t.shared.values().flatten().any(|(_, placed, _)| *placed == key) && !t.placed.contains_key(&pool.va(0)));
        assert!(t.host.texture_at(key).is_none());
    }).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, handle), key);
    with_title(|t| {
        assert!(t.host.knows(key) && t.textures.contains_key(&key));
        assert!(!t.shared.values().flatten().any(|(_, placed, _)| *placed == key));
        // The tests share one title: another test's submission may have uploaded it already.
        if t.unloaded.contains(&key) {
            assert!(!t.texture_watched(key), "sampled copies are watched after their initial upload");
        }
        t.sync_dirty();
        assert!(!t.unloaded.contains(&key));
        assert!(t.texture_watched(key));
        assert_eq!(t.uploads_of(key), 1);
        assert!(!std::rc::Rc::ptr_eq(&old, &t.host.texture_at(key).unwrap()));
        t.host.forget_resource(key);
        t.texture_released(key);
    }).unwrap();
}

#[test]
fn replacing_a_placed_alias_or_releasing_its_pool_keeps_its_owner() {
    let Some(pool) = pool(9254, 4) else { return };
    let object = crate::resource::test_texture_at(pool.va(0), (32, 16), 1, 42, Swizzle::LINEAR.0, 4);
    let mut words = crate::resource::texture_desc(object).unwrap();
    (words[8], words[12]) = (67, 0);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let key = placed_srv(pool.va(0), &words, handle);
    words[4] = 16;
    let replacement = placed_srv(pool.va(0), &words, handle);
    with_title(|t| {
        assert!(!t.host.knows(key));
        assert!(t.host.knows(object as usize));
        assert!(t.textures.contains_key(&replacement));
    }).unwrap();
    words[4] = 32;
    assert_eq!(placed_srv(pool.va(0), &words, handle), key);
    let info = PoolInfo { id: 9254, base: pool.mem.primary as usize, len: pool.mem.len, memory_entry: None };
    glue::pool_observer().pool_released(&info);
    with_title(|t| {
        t.sync_dirty();
        assert!(!t.host.knows(key));
        assert!(!t.placed.contains_key(&pool.va(0)));
        assert!(t.host.knows(object as usize));
        assert!(t.texture_of(object as usize).is_some());
    }).unwrap();
    glue::resource_released(object);
}

/// The title describes some of its R9G9B9E5 views with another level count or tile mode than the
/// R32_UINT object compute writes at the same memory (the two then differ in size and layout):
/// the view still names the object's texture. A copy of its own would be filled from title memory
/// alone, zeros, and the lighting would read no indirect light.
#[test]
fn a_placed_view_described_with_other_levels_or_tiling_shares_the_objects_texture() {
    let Some(pool) = pool(9257, 32) else { return };
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    for (case, object_mips, object_swizzle, view_mips, view_swizzle) in [
        ("the object has more levels", 3, Swizzle::LINEAR.0, 1, Swizzle::LINEAR.0),
        ("the view has more levels", 1, Swizzle::LINEAR.0, 3, Swizzle::LINEAR.0),
        ("another tile mode", 1, Swizzle::SW_64KB_S.0, 1, Swizzle::LINEAR.0),
    ] {
        let object = crate::resource::test_texture_at(pool.va(0), (64, 32), object_mips, 42, object_swizzle, 4);
        let described = crate::resource::test_texture_at(pool.va(1 << 20), (64, 32), view_mips, 67, view_swizzle, 0);
        let words = crate::resource::texture_desc(described).unwrap();
        let (a, b) = (crate::resource::texture_info(object).unwrap(), crate::resource::placed_info(pool.va(0), &words).unwrap());
        assert!(a.size != b.size || a.layout != b.layout, "{case}: the fixture's descriptions differ");
        let key = placed_srv(pool.va(0), &words, handle);
        with_title(|t| {
            let own = t.texture_of(object as usize).unwrap();
            assert!(std::rc::Rc::ptr_eq(&own, &t.host.texture_at(key).unwrap()), "{case}");
            assert!(!t.textures.contains_key(&key), "{case}: no copy of its own");
            // The view's levels are cut to the object's: the heap entry is written.
            t.host.heap(HeapKind::Resource, handle, 4).unwrap();
            assert_eq!(t.host.mirror(handle), Ok(true), "{case}");
        }).unwrap();
        glue::resource_released(object);
        with_title(|t| assert!(!t.host.knows(key), "{case}: released with the object")).unwrap();
        glue::resource_released(described);
    }
}

/// A view met before its object exists (a record left in a heap while the title makes the object
/// anew at the same address) has a copy of its own; when the object is made the view moves to the
/// object's texture, and an older object's share moves to the newest. Both views of one object go
/// with it.
#[test]
fn a_placed_view_moves_to_an_object_made_after_it() {
    let Some(pool) = pool(9258, 8) else { return };
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let described = crate::resource::test_texture_at(pool.va(1 << 20), (32, 16), 1, 67, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(described).unwrap();
    let key = placed_srv(pool.va(0), &words, handle);
    let copy = with_title(|t| {
        assert!(t.textures.contains_key(&key), "no object yet: a copy of its own");
        t.host.texture_at(key).unwrap()
    }).unwrap();
    let object = crate::resource::test_texture_at(pool.va(0), (32, 16), 1, 42, Swizzle::LINEAR.0, 4);
    with_title(|t| {
        let own = t.texture_of(object as usize).unwrap();
        let shown = t.host.texture_at(key).unwrap();
        assert!(std::rc::Rc::ptr_eq(&own, &shown) && !std::rc::Rc::ptr_eq(&copy, &shown), "the object's texture now");
        assert!(!t.textures.contains_key(&key) && !t.pending.contains_key(&key), "its copy is gone");
        assert!(t.placed.contains_key(&pool.va(0)));
    }).unwrap();
    // The title makes the object anew before it releases the old one: the view follows. (The old
    // one is the GPU's by now; two objects only memory fills would share one copy.)
    with_title(|t| t.gpu_written(object as usize)).unwrap();
    let newer = crate::resource::test_texture_at(pool.va(0), (32, 16), 1, 42, Swizzle::LINEAR.0, 4);
    with_title(|t| {
        let own = t.texture_of(newer as usize).unwrap();
        assert!(std::rc::Rc::ptr_eq(&own, &t.host.texture_at(key).unwrap()), "the newest object's texture");
        assert!(!std::rc::Rc::ptr_eq(&own, &t.texture_of(object as usize).unwrap()));
    }).unwrap();
    glue::resource_released(object);
    with_title(|t| assert!(t.host.knows(key), "the old object's release leaves the view")).unwrap();
    // Another description of the same texels placed there (it replaces the first at the address,
    // as any placement does) shares the object too, and the views go with the object.
    let mut other = words;
    other[12] = 4;
    let second = placed_srv(pool.va(0), &other, handle + 32);
    assert_ne!(second, key);
    with_title(|t| {
        let own = t.texture_of(newer as usize).unwrap();
        assert!(std::rc::Rc::ptr_eq(&own, &t.host.texture_at(second).unwrap()));
    }).unwrap();
    glue::resource_released(newer);
    with_title(|t| {
        assert!(!t.host.knows(key) && !t.host.knows(second), "released with the object");
        assert!(!t.shared.contains_key(&(newer as usize)) && !t.placed.contains_key(&pool.va(0)));
    }).unwrap();
    glue::resource_released(described);
}

#[test]
fn incompatible_placed_views_keep_their_own_texture() {
    let Some(pool) = pool(9256, 32) else { return };
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    // Each rejection is checked with both the object and the placement realized first.
    for object_first in [true, false] {
        for (case, own_format, flags, width, height, layers, view_format) in [
            ("width", 42, 4, 16, 16, 1, 67),
            ("height", 42, 4, 32, 8, 1, 67),
            ("layers", 42, 4, 32, 16, 2, 67),
            ("texel size", 42, 4, 32, 16, 1, 10),
            ("depth", 40, 2, 32, 16, 1, 41),
        ] {
            let object = crate::resource::test_texture_at(pool.va(0), (32, 16), 1, own_format, Swizzle::LINEAR.0, flags);
            let mut words = crate::resource::texture_desc(object).unwrap();
            (words[4], words[6], words[7], words[8], words[12]) = (width, height, 1 << 16 | layers, view_format, 0);
            if object_first {
                with_title(|t| assert!(t.realize(object as usize), "{case}")).unwrap();
            }
            let key = placed_srv(pool.va(0), &words, handle);
            with_title(|t| {
                let own = t.texture_of(object as usize).unwrap();
                let placed = t.host.texture_at(key).unwrap();
                assert!(!std::rc::Rc::ptr_eq(&own, &placed), "{case}, object first: {object_first}");
                assert!(t.textures.contains_key(&key) && !t.shared.values().flatten().any(|(_, placed, _)| *placed == key));
                t.host.forget_resource(key);
                t.texture_released(key);
            }).unwrap();
            glue::resource_released(object);
        }
    }
}

#[test]
fn a_placed_alias_preserves_the_render_targets_cpu_write_tracking() {
    let Some(pool) = pool(9505, 4) else { return };
    let object = crate::resource::test_texture_at(pool.va(0), (32, 16), 1, 42, Swizzle::LINEAR.0, 1);
    let info = crate::resource::texture_info(object).unwrap();
    let mut words = crate::resource::texture_desc(object).unwrap();
    (words[8], words[12]) = (67, 0);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let key = placed_srv(pool.va(0), &words, handle);
    with_title(|t| {
        assert!(t.texture_watched(object as usize) && !t.texture_watched(key));
        tile(&pool, 0, &info.layout);
        // Apply the owner's read just as the scanner does when it detects the CPU write.
        let jobs = t.jobs(vec![object as usize, key]);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].key, object as usize);
        t.sync(jobs);
        assert_eq!(t.uploads_of(key), 0);
    }).unwrap();
    let out = read_mip(key, 0, 32, 16);
    assert_eq!(out[(5 * 32 + 9) * 4..][..4], texel(0, 9, 5));
    glue::resource_released(object);
}

/// A render target the title clears through its view: the host texture is the target, never
/// filled from memory.
#[test]
fn a_render_target_is_cleared_through_the_titles_view() {
    let Some(pool) = pool(9104, 4) else { return };
    let rt = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
    pool.write(0, &[0x7Fu8; 64]);
    // An RTV in descriptor memory the title owns.
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    let list = crate::list::test_list(false, std::ptr::null());
    let (q, f) = (crate::queue::test_queue(false), {
        let mut f = std::ptr::null();
        crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f);
        f
    });
    // OMSetRenderTargets(1, &handle, false, null), then ClearRenderTargetView(handle, color).
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(
        list,
        1,
        &handle,
        0,
        std::ptr::null(),
    );
    let color = [0.0f32, 1.0, 0.0, 1.0];
    slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const u8)>(list, 0x1a0)(
        list,
        handle,
        &color,
        0,
        std::ptr::null(),
    );
    assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
    slot::<extern "system" fn(This, u32, *const This)>(q, 0x50)(q, 1, &list);
    slot::<extern "system" fn(This, This, u64) -> i32>(q, 0x70)(q, f, 1);
    assert_eq!(
        slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> i32>(f, 0x48)(
            f,
            1,
            std::ptr::null_mut()
        ),
        0
    );
    let out = read_mip(rt as usize, 0, 16, 16);
    assert!(out.chunks(4).all(|p| p == [0, 255, 0, 255]), "{:?}", &out[..8]);
}

/// A render target view names the format its writes are stored in. Through a plain view of an
/// sRGB texture a value is stored as it is (a movie's picture, which is display values already);
/// through an sRGB view of a plain texture it is encoded.
#[test]
fn a_render_target_view_stores_in_the_format_it_names() {
    let Some(pool) = pool(9120, 16) else { return };
    // The texture's format, the view's (0: none described), and the byte half grey is stored as.
    for (i, (own, named, stored)) in [(29, 28, 128), (28, 29, 188), (29, 0, 188), (28, 28, 128)]
        .into_iter()
        .enumerate()
    {
        let at = i * 0x10000;
        let rt = crate::resource::test_texture_at(
            pool.va(at),
            (16, 16),
            1,
            own,
            Swizzle::SW_64KB_R_X.0,
            1,
        );
        let heap = crate::descriptor::test_heap(false, 4);
        let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
        // A 2D view of mip 0.
        let desc = [named, 4, 0, 0, 0, 0];
        let desc = if named == 0 {
            std::ptr::null()
        } else {
            &raw const desc
        };
        crate::descriptor::create_rtv(std::ptr::null(), rt, desc, handle);
        let list = crate::list::test_list(false, std::ptr::null());
        let (q, f) = (crate::queue::test_queue(false), {
            let mut f = std::ptr::null();
            crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f);
            f
        });
        slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(
            list,
            1,
            &handle,
            0,
            std::ptr::null(),
        );
        let color = [0.5f32, 0.5, 0.5, 1.0];
        slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const u8)>(list, 0x1a0)(
            list,
            handle,
            &color,
            0,
            std::ptr::null(),
        );
        assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
        slot::<extern "system" fn(This, u32, *const This)>(q, 0x50)(q, 1, &list);
        slot::<extern "system" fn(This, This, u64) -> i32>(q, 0x70)(q, f, 1);
        assert_eq!(
            slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> i32>(f, 0x48)(
                f,
                1,
                std::ptr::null_mut()
            ),
            0
        );
        let out = read_mip(rt as usize, 0, 16, 16);
        assert!(
            out.chunks(4)
                .all(|p| p[0].abs_diff(stored) <= 1 && p[3] == 255),
            "texture {own} view {named}: {:?}",
            &out[..4]
        );
    }
}

/// A layout the host cannot address (`SW_4KB_R_X`, which has no equations) is counted and left empty, not
/// an error that stops the submission.
#[test]
fn an_undetilable_layout_is_counted_not_fatal() {
    let Some(pool) = pool(9500, 4) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::SW_4KB_R_X.0, 0);
    let before = with_title(|t| t.stats.undetilable).unwrap();
    with_title(|t| {
        assert!(t.realize(res as usize));
        t.sync_textures();
        t.sync_textures();
    });
    assert_eq!(with_title(|t| t.stats.undetilable).unwrap(), before + 1, "once per content");
}

// These tests share the app's surface. Keep their drawable counters and readbacks isolated.
static PRESENT_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// `PresentX`: a single plane's first resource is drawn over the app's layer (scaled,
/// whatever its channel order), after the queue's earlier work. Offscreen: the layer is not in a
/// window; its last drawable is read back.
#[test]
fn present_draws_the_back_buffer_over_the_apps_layer() {
    let _present = PRESENT_TEST.lock().unwrap_or_else(|e| e.into_inner());
    check_present_order(false);
    check_present_order(true);
}

/// Two independently sized planes, including a zero-alpha scene and straight-alpha UI,
/// unlike sRGB formats, and the single-plane override. No process environment is changed.
#[test]
fn present_composites_two_planes_and_keeps_single_plane_overrides() {
    let _present = PRESENT_TEST.lock().unwrap_or_else(|e| e.into_inner());
    for (case, (bottom_format, top_format, size)) in [
        (28, 28, 8),
        (29, 28, 24),
        (28, 29, 24),
    ].into_iter().enumerate() {
        for (choice, single) in [None, Some(0), Some(1)].into_iter().enumerate() {
            check_present_planes(9270 + case * 3 + choice, bottom_format, top_format, size, single);
        }
    }
}

fn check_present_planes(
    id: usize,
    bottom_format: u32,
    top_format: u32,
    size: usize,
    single: Option<usize>,
) {
    use std::rc::Rc;
    use baremetal_backend::backend::ComputeBackend;

    let Some(pool) = pool(id, 16) else { return };
    let bottom = crate::resource::test_texture_at(pool.va(0), (4, 4), 1, bottom_format, Swizzle::SW_64KB_S.0, 1);
    let top = crate::resource::test_texture_at(pool.va(0x10000), (8, 8), 1, top_format, Swizzle::SW_64KB_S.0, 1);
    let layer = glue::create_layer(size, size).expect("a layer");
    glue::set_layer(layer.as_ptr()).expect("a surface");
    let q = crate::queue::test_queue(false);
    let fence = || {
        let mut f = std::ptr::null();
        crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f);
        f
    };
    let (gate, done) = (fence(), fence());
    glue::queue_wait(q, gate, 1);
    let bottom_color = [160u8, 40, 80, 0];
    let top_color = [32u8, 180, 64, 255];
    let half = [32u8, 180, 64, 128];
    let retained = with_title(|t| {
        let bottom = t.texture_of(bottom as usize).unwrap();
        let top = t.texture_of(top as usize).unwrap();
        t.sync_textures();
        // Clear through plain views, just as the title stores display values in sRGB textures.
        let view = |tex: &_| Rc::new(t.host.backend.create_texture_view(tex, &ViewDesc {
            format: Format::Rgba8Unorm, dim: None, mips: (0, 1), slices: (0, 1), swizzle: ViewDesc::IDENTITY,
        }).unwrap());
        let (bottom_view, top_view) = (view(&bottom), view(&top));
        let mut list = NativeList::default();
        list.clear_render_target(&bottom_view, bottom_color.map(|c| f32::from(c) / 255.0));
        list.clear_render_target(&top_view, [0.0; 4]);
        list.clear_render_target_rects(&top_view, top_color.map(|c| f32::from(c) / 255.0), &[
            ClearRect { left: 4, top: 0, right: 8, bottom: 4 },
        ]);
        list.clear_render_target_rects(&top_view, half.map(|c| f32::from(c) / 255.0), &[
            ClearRect { left: 6, top: 1, right: 7, bottom: 2 },
        ]);
        t.submit_synced(q as usize, vec![(list, vec![])]);
        (Rc::downgrade(&bottom), Rc::downgrade(&top))
    }).unwrap();
    let before = glue::frames_presented();
    let frames = if single.is_none() { 3 } else { 1 };
    for _ in 0..frames {
        let planes = match single { Some(0) => vec![bottom], Some(1) => vec![top], _ => vec![bottom, top] };
        glue::present(q, &planes);
    }
    glue::queue_signal(q, done, 1);
    assert_eq!(glue::frames_presented(), before, "present bypassed the wait and clears");
    assert_eq!(slot::<extern "system" fn(This) -> u64>(done, 0x40)(done), 0);
    // Only the queued work may keep these resources alive now. Both must survive the wait,
    // all held presents, and asynchronous drawable acquisition, even after title release.
    glue::resource_released(bottom);
    glue::resource_released(top);
    with_title(|t| {
        if single != Some(1) { assert!(retained.0.upgrade().is_some()); }
        if single != Some(0) { assert!(retained.1.upgrade().is_some()); }
        let gate = t.fence(gate as usize, 0).unwrap();
        t.host.backend.signal(&gate, 1);
    });
    let start = std::time::Instant::now();
    while glue::frames_presented() < before + frames {
        assert!(start.elapsed() < std::time::Duration::from_secs(5), "worker failed to drain composites");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> i32>(done, 0x48)(done, 1, std::ptr::null_mut()), 0);
    let (w, h, bgra) = glue::last_frame().expect("a composite frame");
    assert_eq!((w, h), (size, size));
    let expected = |top: [f32; 4]| -> [u8; 4] {
        let rgba = match single {
            Some(0) => bottom_color,
            Some(1) => top.map(|c| c.round() as u8),
            _ => {
                let a = top[3] / 255.0;
                let factor = a;
                [
                    (f32::from(bottom_color[0]) * (1.0 - a) + top[0] * factor).round() as u8,
                    (f32::from(bottom_color[1]) * (1.0 - a) + top[1] * factor).round() as u8,
                    (f32::from(bottom_color[2]) * (1.0 - a) + top[2] * factor).round() as u8,
                    (f32::from(bottom_color[3]) * (1.0 - a) + top[3]).round() as u8,
                ]
            }
        };
        [rgba[2], rgba[1], rgba[0], rgba[3]]
    };
    let check = |x: usize, y: usize, color: [f32; 4]| {
        let pixel = &bgra[(y * w + x) * 4..][..4];
        let want = expected(color);
        assert!(pixel.iter().zip(want).all(|(&got, want)| got.abs_diff(want) <= 2),
            "{bottom_format}/{top_format} single={single:?} at {x},{y}: {pixel:?}, want {want:?}");
    };
    let scale = size / 8;
    check(scale, 7 * scale + scale / 2, [0.0; 4]);
    check(5 * scale + scale / 2, 2 * scale + scale / 2, top_color.map(f32::from));
    check(6 * scale + scale / 2, scale + scale / 2, half.map(f32::from));
    if scale == 3 {
        // One third of the UI colour/alpha at the quadrant's linearly filtered edge.
        check(11, 4, top_color.map(|c| f32::from(c) / 3.0));
    }
}

fn check_present_order(held: bool) {
    let Some(pool) = pool(if held { 9116 } else { 9106 }, 8) else { return };
    let rt = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::SW_64KB_S.0, 1);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    let layer = glue::create_layer(32, 32).expect("a layer");
    glue::set_layer(layer.as_ptr()).expect("a surface");
    let (q, f) = (crate::queue::test_queue(false), {
        let mut f = std::ptr::null();
        crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f);
        f
    });
    let mut gate = std::ptr::null();
    crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut gate);
    if held {
        glue::queue_wait(q, gate, 1);
    }
    let list = crate::list::test_list(false, std::ptr::null());
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(
        list,
        1,
        &handle,
        0,
        std::ptr::null(),
    );
    // Red in the title's RGBA.
    let color = [1.0f32, 0.0, 0.0, 1.0];
    slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const u8)>(list, 0x1a0)(
        list,
        handle,
        &color,
        0,
        std::ptr::null(),
    );
    slot::<extern "system" fn(This) -> i32>(list, 0x48)(list);
    slot::<extern "system" fn(This, u32, *const This)>(q, 0x50)(q, 1, &list);
    // One plane: the frame token, one resource, its address.
    #[repr(C)]
    struct Plane {
        token: u64,
        count: u32,
        pad: u32,
        resources: *const This,
    }
    let plane = Plane {
        token: 1,
        count: 1,
        pad: 0,
        resources: &rt,
    };
    let before = glue::frames_presented();
    let present = slot::<extern "system" fn(This, u32, *const Plane, *const u8) -> i32>(q, 0xf0);
    let frames = if held { 6 } else { 1 };
    for _ in 0..frames {
        assert_eq!(present(q, 1, &plane, std::ptr::null()), 0);
    }
    // A signal after the present must also stay behind it.
    slot::<extern "system" fn(This, This, u64) -> i32>(q, 0x70)(q, f, 1);
    if held {
        // Present must remain behind the unsignalled wait and the red clear.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(glue::frames_presented(), before, "present bypassed the fence wait");
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 0);
        // Signal the backend directly so only the timer worker drains the deferred presents.
        glue::with_title(|t| {
            use baremetal_backend::backend::ComputeBackend;
            let f = t.fence(gate as usize, 0).unwrap();
            t.host.backend.signal(&f, 1);
        });
    }
    let start = std::time::Instant::now();
    while glue::frames_presented() < before + frames {
        assert!(start.elapsed() < std::time::Duration::from_secs(5), "worker failed to drain presents");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(glue::frames_presented(), before + frames);
    // The frame is drawn when the fence is reached.
    assert_eq!(
        slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> i32>(f, 0x48)(f, 1, std::ptr::null_mut()),
        0
    );
    let (w, h, bgra) = glue::last_frame().expect("a frame");
    assert_eq!((w, h), (32, 32));
    assert!(
        bgra.chunks(4).all(|p| p == [0, 0, 255, 255]),
        "red as BGRA: {:?}",
        &bgra[..8]
    );
    drop(layer);
}

/// A colour target the host cannot make must keep its slot: binding the later ones would put
/// `SV_Target1` on slot 0 and write a surface this pass does not own. Nothing is bound instead,
/// and the draws that follow are refused.
#[test]
fn a_target_the_host_cannot_make_does_not_shift_the_ones_after_it() {
    let Some(pool) = pool(9201, 4) else { return };
    // 88 (B8G8R8X8_UNORM) has no host texture; 28 is R8G8B8A8_UNORM.
    let gone = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 88, Swizzle::SW_64KB_R_X.0, 1);
    let good = crate::resource::test_texture_at(pool.va(0x2000), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
    // Two view handles, 64 bytes apart, as a title's own descriptor memory holds them.
    let mut slots = vec![0u64; 16];
    let first = slots.as_mut_ptr() as u64;
    let second = first + 64;
    crate::descriptor::create_rtv(std::ptr::null(), gone, std::ptr::null(), first);
    crate::descriptor::create_rtv(std::ptr::null(), good, std::ptr::null(), second);
    let list = crate::list::test_list(false, std::ptr::null());
    let handles = [first, second];
    // OMSetRenderTargets(2, &handles, false, null).
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(
        list,
        handles.len() as u32,
        handles.as_ptr(),
        0,
        std::ptr::null(),
    );
    let bound = with_list(list, |_, l| l.targets.color.len()).unwrap();
    assert_eq!(bound, 0, "a target without a host texture must not renumber the ones after it");
    // A set the host can make is taken again.
    let only = [second];
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(
        list,
        only.len() as u32,
        only.as_ptr(),
        0,
        std::ptr::null(),
    );
    let bound = with_list(list, |_, l| l.targets.color.len()).unwrap();
    assert_eq!(bound, 1, "a makeable target binds again after a refused pass");
    drop(slots);
}

/// A dispatch whose bound table runs into a page that cannot be read (#445): the textures it may
/// write are still noted from the entries that can be, and the rest are skipped, not loaded. Here
/// the copy-back shows the UAV was noted.
#[test]
fn a_table_running_into_an_unreadable_page_is_noted_without_a_fault() {
    use baremetal_platform::mem::{Protect, protect};
    // Skips without the Shader Converter.
    if super::host().is_none() {
        return;
    }
    let dxil = include_bytes!("../../../baremetal-metal/tests/fixtures/tex_fill.dxil");
    const W: u32 = 64;
    let mut t = Title::new(baremetal_metal::metal::Metal::new().unwrap(), Default::default());
    let mem = Alias::new((64 << 10).max(page_size())).unwrap();
    let info = PoolInfo { id: 9133, base: mem.primary as usize, len: mem.len, memory_entry: None };
    t.host.memory().pool_created(&info);
    t.host.memory().mapped(mem.alias as usize, mem.len, &info, 0);
    let pool = Pool { mem, release: Some((t.host.memory(), info)) };
    t.set_texture_back(true);
    let res = crate::resource::test_texture_at(pool.va(0), (u64::from(W), W), 1, 28, Swizzle::LINEAR.0, 4);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![0u8; info.size]);
    t.texture_created(key, info.clone());
    assert!(t.realize(key));
    // Two pages of descriptor records: the UAV in the last entry of the first, the table bound
    // there, and its checked span (16 entries) running on into the second.
    let (page, step) = (page_size(), crate::descriptor::increment(0).unwrap_or(32) as usize);
    let mut records = 0u64;
    // SAFETY: no arguments; the task port of this process.
    let task = unsafe { super::mach_task_self() };
    // SAFETY: `records` is written with the new allocation's address.
    assert_eq!(unsafe { super::mach_vm_allocate(task, &mut records, 2 * page as u64, 1) }, 0);
    let at = page / step - 1;
    let uav = [28u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_uav(std::ptr::null(), res, std::ptr::null(), &uav, records + (at * step) as u64);
    let heap = t.host.heap(HeapKind::Resource, records, 2 * page / step).unwrap();
    // SAFETY: the second page of our own allocation.
    unsafe { protect((records as usize + page) as *mut u8, page, Protect::NO_ACCESS) }.unwrap();
    let pso = t.host.compute_pipeline(dxil, [8, 8, 1]).unwrap();
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, at);
    l.dispatch(W / 8, W / 8, 1).unwrap();
    t.ensure_queue(1).unwrap();
    t.submit(1, vec![(l, vec![])]);
    t.signal_queue(1, 11, 0, 1);
    let start = std::time::Instant::now();
    while !t.try_wait(11, 0, 1) {
        assert!(start.elapsed().as_secs() < 10, "the dispatch did not complete");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let mut out = vec![0u8; info.size];
    assert!(crate::native::safe_read(pool.va(0) as *const u8, &mut out));
    let linear: Vec<u8> = (0..W).flat_map(|y| (0..W).flat_map(move |x| [x as u8, y as u8, 64, 255])).collect();
    let mut want = vec![0u8; info.size];
    info.layout.tile(&mut want, 0, 0, &linear, W as usize * 4, linear.len()).unwrap();
    assert!(out == want, "the UAV in the readable entry was not noted");
    t.host.drop_heap(records);
    t.host.forget_resource(key);
    t.texture_released(key);
    // SAFETY: our allocation, which nothing uses any more.
    assert_eq!(unsafe { super::mach_vm_deallocate(task, records, 2 * page as u64) }, 0);
}

/// A compute dispatch writes a tiled title texture through a UAV; once its fence value shows, the
/// title's own memory holds the texels, in the texture's layout (the ocean maps' path, #46).
#[test]
fn a_texture_compute_writes_is_copied_back_into_title_memory() {
    // Skips without the Shader Converter.
    if super::host().is_none() {
        return;
    }
    let float_fill = include_bytes!("../../../baremetal-metal/tests/fixtures/tex_fill.dxil");
    let uint_fill = include_bytes!("../../../baremetal-metal/tests/fixtures/water_minmax_fill.dxil");
    const W: u32 = 64;
    // A title host of its own: no timer thread, and a pool no other test shares.
    let mut t = Title::new(baremetal_metal::metal::Metal::new().unwrap(), Default::default());
    let mem = Alias::new((512 << 10).max(page_size())).unwrap();
    let pool_info = PoolInfo { id: 9131, base: mem.primary as usize, len: mem.len, memory_entry: None };
    t.host.memory().pool_created(&pool_info);
    t.host.memory().mapped(mem.alias as usize, mem.len, &pool_info, 0);
    let pool = Pool { mem, release: Some((t.host.memory(), pool_info.clone())) };
    for (n, (swizzle, width, format)) in [
        (Swizzle::LINEAR, W, 28),
        (Swizzle::SW_4KB_S, W, 28),
        (Swizzle::SW_64KB_D_X, W, 28),
        (Swizzle::SW_64KB_D_X, 256, 41), // Height: R32_FLOAT.
        (Swizzle::SW_64KB_D_X, 256, 16), // Displacement: R32G32_FLOAT.
        (Swizzle::SW_64KB_D_X, 64, 16),  // Reduced displacement: R32G32_FLOAT.
        (Swizzle::SW_64KB_D_X, 128, 36), // Min/max: R16G16_UINT.
    ].into_iter().enumerate() {
        use crate::native::textures::BackMode;
        let label = format!("{width}x{width} DXGI {format} {swizzle:?}");
        let mode = if format == 28 { BackMode::All } else { BackMode::Water };
        t.back.set_mode(&t.host, mode);
        let dxil: &[u8] = if format == 36 { uint_fill } else { float_fill };
        let res = crate::resource::test_texture_at(pool.va(0), (u64::from(width), width), 1, format, swizzle.0, 4);
        let info = crate::resource::texture_info(res).unwrap();
        let key = res as usize;
        pool.write(0, &vec![0u8; info.size]);
        // The title's descriptor memory: one UAV (format, 2D, mip 0).
        let slots = vec![0u32; 8 * 8];
        let handle = slots.as_ptr() as u64;
        let uav = [format, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        crate::descriptor::create_uav(std::ptr::null(), res, std::ptr::null(), &uav, handle);
        let (queue, fence) = (1 + n, 11 + n);
        t.texture_created(key, info.clone());
        assert!(t.realize(key), "{label}: realization");
        let heap = t.host.heap(HeapKind::Resource, handle, 8).unwrap();
        let pso = t.host.compute_pipeline(dxil, [8, 8, 1]).unwrap();
        let dispatch = || {
            let mut list = NativeList::default();
            list.set_heaps(Some(&heap), None);
            list.set_compute_pipeline(&pso);
            list.set_compute_root_table(0, &heap, 0);
            list.dispatch(width / 8, width / 8, 1).unwrap();
            list
        };
        t.ensure_queue(queue).unwrap();
        let (copied, bytes, checks) = (t.stats.copied_back, t.stats.copied_back_bytes, t.stats.copy_back_checks);
        let mut value = 1;
        if format == 41 {
            t.submit(queue, vec![(dispatch(), vec![])]);
            t.signal_queue(queue, fence, 0, value);
            // Replace the mapping even though the pool, offset, and every byte are identical.
            let pools = t.host.memory();
            pools.unmapped(pool.mem.alias as usize, pool.mem.len);
            pools.mapped(pool.mem.alias as usize, pool.mem.len, &pool_info, 0);
            let start = std::time::Instant::now();
            while !t.try_wait(fence, 0, value) {
                assert!(start.elapsed().as_secs() < 10, "the dispatch did not complete");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(t.stats.copy_back_checks, checks, "checked a stale mapping");
            assert_eq!(t.stats.copied_back, copied, "wrote into a stale mapping");
            value += 1;
        }
        t.submit(queue, vec![(dispatch(), vec![])]);
        t.signal_queue(queue, fence, 0, value);
        let start = std::time::Instant::now();
        while !t.try_wait(fence, 0, value) {
            assert!(start.elapsed().as_secs() < 10, "the dispatch did not complete");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(t.stats.copied_back, copied + 1, "{label}: counted");
        assert!(t.stats.copy_back_checks > checks, "{label}: checked");
        assert_eq!(t.stats.copied_back_bytes, bytes + info.size as u64, "{label}");
        // The value shows, so the memory is there already.
        let mut out = vec![0u8; info.size];
        assert!(crate::native::safe_read(pool.va(0) as *const u8, &mut out));
        let texel_bytes = info.layout.desc.element_bytes as usize;
        let row = width as usize * texel_bytes;
        let mut linear = vec![0u8; row * width as usize];
        let pitch = linear.len();
        info.layout.detile(&out, 0, 0, &mut linear, row, pitch).unwrap();
        for (i, pixel) in linear.chunks_exact(texel_bytes).enumerate() {
            let (x, y) = (i % width as usize, i / width as usize);
            match format {
                41 | 16 => {
                    // The float shader writes (x, y, 64, 255) / 255. Read every channel
                    // present in the texture, including both displacement components.
                    for (channel, want) in pixel.chunks_exact(4).zip([x, y]) {
                        let actual = f32::from_le_bytes(channel.try_into().unwrap());
                        assert!((actual - want as f32 / 255.0).abs() < 1e-6, "{label} at {x},{y}: {actual}");
                    }
                }
                36 => {
                    let lo = u16::from_le_bytes(pixel[..2].try_into().unwrap());
                    let hi = u16::from_le_bytes(pixel[2..].try_into().unwrap());
                    assert_eq!((lo, hi), (0x1234 + x as u16, 0xAB00 + y as u16), "{label} at {x},{y}");
                }
                _ => assert_eq!(pixel, [x as u8, y as u8, 64, 255], "{label} at {x},{y}"),
            }
        }
        // Our own write is not mistaken for the title's: nothing is uploaded again.
        let uploads = t.uploads_of(key);
        t.sync_textures();
        assert_eq!(t.uploads_of(key), uploads, "{label}");
        // The title writes the memory while the same work runs: its bytes stay.
        value += 1;
        t.submit(queue, vec![(dispatch(), vec![])]);
        t.signal_queue(queue, fence, 0, value);
        pool.write(0, &vec![0x5Au8; info.size]);
        let start = std::time::Instant::now();
        while !t.try_wait(fence, 0, value) {
            assert!(start.elapsed().as_secs() < 10, "the dispatch did not complete");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(crate::native::safe_read(pool.va(0) as *const u8, &mut out));
        assert!(out.iter().all(|&b| b == 0x5A), "{label}: the title's own write was overwritten");
        t.host.drop_heap(handle);
        t.host.forget_resource(key);
        t.texture_released(key);
        eprintln!("{label}: verified {} texels through Metal readback", width * width);
    }
}

/// With copy-back off (the default), what a compute dispatch writes stays in the host texture:
/// title memory keeps its bytes.
#[test]
fn a_texture_compute_writes_stays_on_the_gpu_with_copy_back_off() {
    // Skips without the Shader Converter.
    if super::host().is_none() {
        return;
    }
    let dxil = include_bytes!("../../../baremetal-metal/tests/fixtures/tex_fill.dxil");
    const W: u32 = 64;
    let mut t = Title::new(baremetal_metal::metal::Metal::new().unwrap(), Default::default());
    let mem = Alias::new((64 << 10).max(page_size())).unwrap();
    let info = PoolInfo { id: 9132, base: mem.primary as usize, len: mem.len, memory_entry: None };
    t.host.memory().pool_created(&info);
    t.host.memory().mapped(mem.alias as usize, mem.len, &info, 0);
    let pool = Pool { mem, release: Some((t.host.memory(), info)) };
    t.set_texture_back(false);
    let res = crate::resource::test_texture_at(pool.va(0), (u64::from(W), W), 1, 28, Swizzle::LINEAR.0, 4);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![0u8; info.size]);
    let slots = vec![0u32; 8 * 8];
    let handle = slots.as_ptr() as u64;
    let uav = [28u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_uav(std::ptr::null(), res, std::ptr::null(), &uav, handle);
    t.texture_created(key, info.clone());
    assert!(t.realize(key));
    let heap = t.host.heap(HeapKind::Resource, handle, 8).unwrap();
    let pso = t.host.compute_pipeline(dxil, [8, 8, 1]).unwrap();
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(W / 8, W / 8, 1).unwrap();
    t.ensure_queue(1).unwrap();
    t.submit(1, vec![(l, vec![])]);
    t.signal_queue(1, 11, 0, 1);
    let start = std::time::Instant::now();
    while !t.try_wait(11, 0, 1) {
        assert!(start.elapsed().as_secs() < 10, "the dispatch did not complete");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let mut out = vec![0xFFu8; info.size];
    assert!(crate::native::safe_read(pool.va(0) as *const u8, &mut out));
    assert!(out.iter().all(|&b| b == 0), "title memory was written with copy-back off");
    assert_eq!(t.stats.copied_back, 0);
    // The GPU did write the texture: copy-back off is not a dispatch that never ran.
    let mut texels = vec![0u8; (W * W * 4) as usize];
    let tex = t.texture_of(key).expect("a host texture");
    t.host.backend.read_texture(&tex, 0, 0, &mut texels, W as usize * 4, 0);
    assert_eq!(texels[..4], [0, 0, 64, 255], "the dispatch's first texel");
    t.host.drop_heap(handle);
    t.host.forget_resource(key);
    t.texture_released(key);
}

/// Depth and depth-stencil textures are GPU targets whose CPU tile layout (e.g. a 4-byte or
/// 2-byte depth plane) does not match Metal's combined texel layout, so they must not be watched
/// or uploaded from CPU memory even when placed/typeless (not marked as a render target).
#[test]
fn depth_textures_are_not_watched_or_uploaded_from_cpu_memory() {
    let Some(pool) = pool(9202, (512 << 10) / page_size() + 1) else { return };
    // DXGI formats: 20 (D32_FLOAT_S8X24_UINT), 40 (D32_FLOAT), 55 (D16_UNORM),
    // and typeless 19 (R32G8X24_TYPELESS) with flags = 0 (not marked ALLOW_RENDER_TARGET).
    for (i, format) in [20u32, 40, 55, 19].into_iter().enumerate() {
        let at = i * 0x20000;
        let res = crate::resource::test_texture_at(
            pool.va(at),
            (64, 64),
            1,
            format,
            Swizzle::SW_64KB_R_X.0,
            0,
        );
        let key = res as usize;
        with_title(|t| {
            assert!(t.realize(key), "format {format} should realize");
            t.sync_textures();
            assert_eq!(t.uploads_of(key), 0, "depth format {format} must not upload on sync_textures");
        });
        pool.write(at, &[0xA5u8; 64]);
        with_title(|t| {
            t.sync_dirty();
            assert_eq!(t.uploads_of(key), 0, "depth format {format} must not upload on sync_dirty");
        });
    }
}

/// A described RTV binds and clears its selected subresource in the named format.
#[test]
fn a_render_target_view_selects_its_mip_and_slice() {
    use std::rc::Rc;
    use baremetal_backend::backend::ComputeBackend;

    let pool = pool(9138, 16).expect("Metal device and generated texture pool");
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let other_heap = crate::descriptor::test_heap(false, 4);
    let next_handle = slot::<extern "system" fn(This) -> u64>(other_heap, 0x48)(other_heap);
    let grey = [0.5, 0.5, 0.5, 1.0];

    for (case, own_format, layers, array_view, mip, slice) in [
        ("2D mip", 28, 1, false, 1, 0),
        ("array slice", 28, 2, true, 0, 1),
        ("array mip and slice", 28, 2, true, 1, 1),
        ("plain view of an sRGB array mip and slice", 29, 2, true, 1, 1),
        ("nonarray view of the first slice", 28, 2, false, 1, 0),
    ] {
        let rt = crate::resource::test_texture_array_at(pool.va(0), (8, 8), 2, layers, own_format, Swizzle::LINEAR.0, 1);
        let key = rt as usize;
        let subresources: Vec<_> = (0..usize::from(layers))
            .flat_map(|layer| (0..2).map(move |level| {
                (level, layer, 8 >> level, [17 + (level * 40 + layer * 80) as u8, 31, 47, 255])
            }))
            .collect();
        with_title(|title| {
            let texture = title.texture_of(key).expect("realized texture");
            for &(level, layer, n, sentinel) in &subresources {
                title.host.backend.upload_texture(&texture, level, layer, &sentinel.repeat(n * n), n * 4, 0);
            }
        }).expect("Metal title");
        let desc = if array_view {
            [28, 5, mip, slice, 1, 0]
        } else {
            [28, 4, mip, 0, 0, 0]
        };
        crate::descriptor::create_rtv(std::ptr::null(), rt, &desc, handle);
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), next_handle);
        let list = crate::list::test_list(false, std::ptr::null());
        glue::targets(list, &[handle], 0);
        with_list(list, |title, l| {
            let (expected, format) = title.target_of(crate::descriptor::rtv_record(handle).unwrap()).unwrap();
            let (base, base_format) = title.target_of(crate::descriptor::rtv_record(next_handle).unwrap()).unwrap();
            assert!(l.targets_ready);
            assert_eq!(l.targets.color, [Format::Rgba8Unorm]);
            assert_eq!(format, Format::Rgba8Unorm);
            let [attached] = l.list.color_targets() else { panic!("one attachment was expected") };
            assert!(Rc::ptr_eq(attached, &expected), "binding reuses the cached attachment");
            assert!(Rc::ptr_eq(&base, &title.texture_of(key).unwrap()), "default keeps base attachment");
            assert!(!Rc::ptr_eq(&base, attached));
            assert_eq!(base_format, if own_format == 29 { Format::Rgba8UnormSrgb } else { Format::Rgba8Unorm });
            if array_view {
                for (other_mip, other_slice) in [(1 - mip, slice), (mip, 1 - slice)] {
                    let other_desc = [28, 5, other_mip, other_slice, 1, 0];
                    crate::descriptor::create_rtv(std::ptr::null(), rt, &other_desc, next_handle);
                    let (other, _) = title.target_of(crate::descriptor::rtv_record(next_handle).unwrap()).unwrap();
                    assert!(!Rc::ptr_eq(attached, &other), "distinct subresources must keep distinct identities");
                }
            }
        }).expect("native command list");

        let clear = slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const u8)>(list, 0x1a0);
        clear(list, handle, &grey, 0, std::ptr::null());
        with_list(list, |_, l| {
            let [super::super::list::Cmd::Clear { color: Some((cleared, _)), .. }] = l.list.cmds.as_slice() else {
                panic!("one clear was expected");
            };
            assert!(Rc::ptr_eq(&l.list.color_targets()[0], cleared), "draw binding and clear resolve the same view");
        }).expect("native command list");
        if layers == 2 {
            for invalid in [
                [28, 5, 2, 0, 1, 0], // Out-of-range mip.
                [28, 5, 0, 2, 1, 0], // Out-of-range slice.
                [28, 5, 0, 0, 0, 0], // Empty array view.
                [28, 5, 0, 0, 3, 0], // Array range extends past the texture.
                [28, 5, 0, 0, 1, 1], // Unsupported plane.
                [28, 2, 0, 0, 0, 0], // 1D view of a 2D resource.
                [28, 6, 0, 0, 0, 0], // Multisampled view of a single-sampled resource.
            ] {
                crate::descriptor::create_rtv(std::ptr::null(), rt, &invalid, next_handle);
                glue::targets(list, &[next_handle, handle], 0);
                clear(list, next_handle, &[1.0, 0.0, 0.0, 1.0], 0, std::ptr::null());
                with_list(list, |_, l| {
                    assert!(!l.targets_ready, "{case} accepted {invalid:?}");
                    assert!(l.list.color_targets().is_empty(), "valid attachment must keep its slot");
                    assert_eq!(l.list.cmds.len(), 1, "an invalid clear must record no command");
                }).expect("native command list");
            }
        }

        assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
        let queue = crate::queue::test_queue(false);
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), 0);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        assert_eq!(slot::<extern "system" fn(This, This, u64) -> i32>(queue, 0x70)(queue, fence, 1), 0);
        with_title(|title| {
            let fence = title.fence(fence as usize, 0).expect("native fence");
            assert!(title.host.backend.wait(&fence, 1, 2000), "native clear did not finish");
            let texture = title.texture_of(key).expect("realized texture");
            let mut pixels = 0;
            for &(level, layer, n, sentinel) in &subresources {
                let expected = if (level, layer) == (mip as usize, slice as usize) { [128, 128, 128, 255] } else { sentinel };
                let mut data = vec![0u8; n * n * 4];
                title.host.backend.read_texture(&texture, level, layer, &mut data, n * 4, 0);
                assert!(data.as_chunks::<4>().0.iter().all(|p| *p == expected),
                        "{case} mip {level} slice {layer}: expected {expected:?}, got {:?}", &data[..4]);
                pixels += n * n;
            }
            println!("{case}: cleared mip {mip} slice {slice}, verified {pixels} texels");
        }).expect("Metal title");
    }
}

/// `ClearUnorderedAccessViewUint` through a title list: each channel gets the low bits of its
/// value, with no format conversion (D3D12). Not the value as a float: 2^24 + 1 survives in an
/// R32_UINT texture, the bits of 1.5 in an R32_FLOAT one, the byte 0x40 in an RGBA8_UNORM one
/// (64.0 would saturate to 255), and an RGBA8_UINT one keeps the low byte of 0x102. Metal's
/// clear writes back the bits of the normalized and half values the host passes. A depth
/// texture's view is cleared on its twin's plane in the plane's own format (an R32_UINT view of
/// a float plane holds the bits, an R16_UINT view of a unorm one the 16 bits), and an R16_UNORM
/// view of a float plane (the console's 16-bit depth) holds the unorm value. BGRA takes the
/// values red to alpha; all ones and zeros clear formats the host has no channels for (16-bit
/// packed BGR5A1), as before. A twin plane is cleared to other values first, so its zero clear
/// shows.
#[test]
fn unordered_access_uint_clears_copy_the_values_bits() {
    const W: usize = 8;
    // Render target (or depth) and unordered access, as a title's cleared view is.
    const COLOR: u32 = 1 | 4;
    const DEPTH: u32 = 2 | 4;
    let Some(pool) = pool(9520, 16) else { return };
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    // Name, resource and view DXGI formats, resource flags, values, the texel they clear to.
    type Case = (&'static str, u32, u32, u32, [u32; 4], &'static [u8]);
    let cases: [Case; 16] = [
        ("R32_UINT 2^24 + 1", 42, 42, COLOR, [0x0100_0001, 0, 0, 0], &[0x01, 0x00, 0x00, 0x01]),
        ("R32_UINT all ones", 42, 42, COLOR, [u32::MAX, 0, 0, 0], &[0xff; 4]),
        ("R32_FLOAT the bits of 1.5", 41, 41, COLOR, [0x3fc0_0000, 0, 0, 0], &[0x00, 0x00, 0xc0, 0x3f]),
        ("RGBA8_UNORM bytes", 28, 28, COLOR, [0x40, 0x80, 0xff, 0x01], &[0x40, 0x80, 0xff, 0x01]),
        ("RGBA8_UINT low bytes", 30, 30, COLOR, [0x1ff, 0x102, 3, 0x480], &[0xff, 0x02, 0x03, 0x80]),
        ("RG16_FLOAT 1.0 and the least subnormal", 34, 34, COLOR, [0x3c00, 0x0001, 0, 0], &[0x00, 0x3c, 0x01, 0x00]),
        ("RG16_UNORM halves", 35, 35, COLOR, [0x1_8000, 0x1234, 0, 0], &[0x00, 0x80, 0x34, 0x12]),
        ("R10G10B10A2_UNORM fields", 24, 24, COLOR, [0x3ff, 0x155, 0x2aa, 2], &[0xff, 0x57, 0xa5, 0xaa]),
        ("BGRA8_UNORM zeros", 87, 87, COLOR, [0; 4], &[0; 4]),
        ("BGRA8_UNORM red to alpha", 87, 87, COLOR, [0x40, 0x80, 0xff, 0x01], &[0xff, 0x80, 0x40, 0x01]),
        ("B5G5R5A1_UNORM all ones", 86, 86, COLOR, [u32::MAX; 4], &[0xff, 0xff]),
        ("D32_FLOAT twin, R32_UINT view, the bits of 1.0", 40, 42, DEPTH, [0x3f80_0000, 0, 0, 0], &[0x00, 0x00, 0x80, 0x3f]),
        ("D32_FLOAT twin, R32_UINT view, 2^24 + 1", 40, 42, DEPTH, [0x0100_0001, 0, 0, 0], &[0x01, 0x00, 0x00, 0x01]),
        ("D32_FLOAT twin, R16_UNORM view, 0xffff", 40, 56, DEPTH, [0xffff, 0, 0, 0], &[0x00, 0x00, 0x80, 0x3f]),
        ("D16_UNORM twin, R16_UINT view, 0x1234", 55, 57, DEPTH, [0x1234, 0, 0, 0], &[0x34, 0x12]),
        ("D16_UNORM twin, R16_UINT view, zeros", 55, 57, DEPTH, [0; 4], &[0x00, 0x00]),
    ];
    for (i, (case, format, view, flags, values, texel)) in cases.into_iter().enumerate() {
        let resource = crate::resource::test_texture_at(pool.va(i * 4096), (W as u64, W as u32), 1, format, Swizzle::LINEAR.0, flags);
        let key = resource as usize;
        let bytes = texel.len();
        with_title(|t| {
            let texture = t.texture_of(key).expect("realized texture");
            if flags == COLOR {
                t.host.backend.upload_texture(&texture, 0, 0, &vec![0x5a; W * W * bytes], W * bytes, 0);
            }
        }).expect("Metal title");
        crate::descriptor::create_uav(std::ptr::null(), resource, std::ptr::null(), &[view, 4, 0, 0, 0, 0, 0, 0, 0, 0], handle);
        let clear = |values: [u32; 4]| {
            let list = crate::list::test_list(false, std::ptr::null());
            let clear = slot::<extern "system" fn(This, u64, u64, This, *const [u32; 4], u32, *const u8)>(list, 0x1a8);
            clear(list, 0, handle, resource, &values, 0, std::ptr::null());
            run_title_list(list);
        };
        // A twin plane is made by the first clear, as zeros: other values first.
        if flags == DEPTH {
            clear([0x5a5a_5a5a; 4]);
        }
        clear(values);
        with_title(|t| {
            // A depth texture's view shows plane 0 of its twin.
            let texture = if flags == DEPTH { t.host.twin_plane_of(key, 0).expect("a twin plane") } else { t.texture_of(key).expect("realized texture") };
            let mut out = vec![0u8; W * W * bytes];
            t.host.backend.read_texture(&texture, 0, 0, &mut out, W * bytes, 0);
            assert!(out.chunks_exact(bytes).all(|p| p == texel), "{case}: expected {texel:02x?}, got {:02x?}", &out[..bytes]);
        }).expect("Metal title");
        println!("{case}: {values:08x?} cleared to {texel:02x?}");
    }
}

/// Described streams select an output-expansion variant for topology 17 and keep argument
/// counts in console units until the Metal backend expands them. Topology changes cannot
/// accidentally reuse the rectangle variant for an ordinary draw.
#[test]
fn described_rectangle_lists_select_the_expanded_pipeline_direct_and_indirect() {
    use std::rc::Rc;
    mod program { include!("../../../baremetal-shader/tests/programs/rect.rs"); }
    let Some(pool) = pool(9204, 4) else { return };
    let rt = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
    let vs = program::vertex_container();
    let ps = program::pixel_container();
    let mut stream = vec![0u8; 24 * 2 + 40];
    for (at, kind, bytes) in [(0, 1u32, &vs), (24, 2, &ps)] {
        stream[at..at + 4].copy_from_slice(&kind.to_le_bytes());
        stream[at + 8..at + 16].copy_from_slice(&(bytes.as_ptr() as u64).to_le_bytes());
        stream[at + 16..at + 24].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    }
    stream[48..52].copy_from_slice(&15u32.to_le_bytes()); // RT formats
    stream[52..56].copy_from_slice(&28u32.to_le_bytes());
    stream[84..88].copy_from_slice(&1u32.to_le_bytes()); // one RT
    let pipeline = crate::pipeline::test_stream(&stream);
    // Other tests may already have exhausted this frame's translation budget.
    for (stage, shader) in crate::pipeline::native_stages(pipeline).unwrap().0 {
        shader.native().unwrap();
        if stage == "vertex" { shader.native_rect().unwrap(); }
    }
    let list = crate::list::test_list(false, std::ptr::null());
    glue::set_pipeline(list, pipeline);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(list, 1, &handle, 0, std::ptr::null());
    let mut pipelines = Vec::new();
    for topology in [17, 4, 17] {
        glue::topology(list, topology);
        let before = with_list(list, |_, l| l.list.cmds.len()).unwrap();
        let start = std::time::Instant::now();
        loop {
            glue::draw(list, 6, 2, 3, 1);
            if with_list(list, |_, l| l.list.cmds.len() > before).unwrap() { break; }
            assert!(start.elapsed() < std::time::Duration::from_secs(30), "render pipeline did not compile");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let want = if topology == 17 { Topology::Rectangles } else { Topology::Triangles };
        with_list(list, |_, l| match l.list.cmds.last() {
            Some(crate::native::list::Cmd::Draw { pso, topology, call: DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance }, .. }) => {
                assert_eq!((*topology, *vertex_count, *instance_count, *first_vertex, *first_instance), (want, 6, 2, 3, 1));
                pipelines.push(pso.clone());
            }
            _ => panic!("no recorded direct draw"),
        }).unwrap();
        for count in [None, Some(pool.va(1040))] {
            assert!(glue::execute_indirect(list, crate::signature::Command::Draw, 16, 1, pool.va(1024), count));
            with_list(list, |_, l| match l.list.cmds.last() {
                Some(crate::native::list::Cmd::Draw { pso, topology, indirect, count: recorded_count, .. }) => {
                    assert_eq!(*topology, want);
                    assert!(Rc::ptr_eq(pso, pipelines.last().unwrap()), "direct and indirect draws use the same variant");
                    assert_eq!(*indirect, Some(pool.va(1024)));
                    assert_eq!(*recorded_count, count.map(|c| (c, 0)));
                }
                _ => panic!("no recorded indirect draw"),
            }).unwrap();
        }
    }
    assert!(!Rc::ptr_eq(&pipelines[0], &pipelines[1]), "ordinary draws use a different vertex program");
    assert!(Rc::ptr_eq(&pipelines[0], &pipelines[2]), "the rectangle variant is cached");
    glue::pipeline_released(pipeline);
}

/// A described stream whose vertex shader takes stage-in attributes draws topology 17 as a
/// guessed pipeline does: the rectangle variant of the shader (three corners an instance), a
/// four-vertex strip instance a rectangle from rectangle `first / 3`, and an indirect list as
/// `DrawCall::Rects`, whose record the backend rewrites on the GPU. Ordinary topologies keep the
/// ordinary pipeline and the title's arguments.
#[test]
fn described_stage_in_rectangle_lists_are_drawn_as_strip_instances() {
    use std::rc::Rc;
    use baremetal_shader::native::synthetic;
    let Some(pool) = pool(9206, 4) else { return };
    let rt = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
    let (vs, ps) = (synthetic::rect_vertex(), synthetic::rect_pixel());
    // The input layout: POSITION and TEXCOORD, two floats each (R32G32_FLOAT), in slot 0.
    let names = [c"POSITION", c"TEXCOORD"];
    let mut elements = Vec::new();
    for (n, offset) in [(0, 0u32), (1, 8)] {
        let mut e = [0u8; 32];
        e[..8].copy_from_slice(&(names[n].as_ptr() as u64).to_le_bytes());
        for (k, w) in [0, 16, 0, offset, 0, 0].into_iter().enumerate() {
            e[8 + 4 * k..12 + 4 * k].copy_from_slice(&u32::to_le_bytes(w));
        }
        elements.extend(e);
    }
    let mut stream = vec![0u8; 24 * 3 + 40];
    for (at, kind, bytes) in [(0, 1u32, &vs), (24, 2, &ps)] {
        stream[at..at + 4].copy_from_slice(&kind.to_le_bytes());
        stream[at + 8..at + 16].copy_from_slice(&(bytes.as_ptr() as u64).to_le_bytes());
        stream[at + 16..at + 24].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    }
    stream[48..52].copy_from_slice(&12u32.to_le_bytes()); // input layout
    stream[56..64].copy_from_slice(&(elements.as_ptr() as u64).to_le_bytes());
    stream[64..68].copy_from_slice(&2u32.to_le_bytes());
    stream[72..76].copy_from_slice(&15u32.to_le_bytes()); // RT formats
    stream[76..80].copy_from_slice(&28u32.to_le_bytes());
    stream[108..112].copy_from_slice(&1u32.to_le_bytes()); // one RT
    let pipeline = crate::pipeline::test_stream(&stream);
    // Other tests may already have exhausted this frame's translation budget.
    for (stage, shader) in crate::pipeline::native_stages(pipeline).unwrap().0 {
        shader.native().unwrap();
        if stage == "vertex" { shader.native_rect().unwrap(); }
    }
    let list = crate::list::test_list(false, std::ptr::null());
    glue::set_pipeline(list, pipeline);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(list, 1, &handle, 0, std::ptr::null());
    let mut pipelines = Vec::new();
    for topology in [17, 4, 17] {
        glue::topology(list, topology);
        let before = with_list(list, |_, l| l.list.cmds.len()).unwrap();
        let start = std::time::Instant::now();
        loop {
            glue::draw(list, 6, 1, 3, 0);
            if with_list(list, |_, l| l.list.cmds.len() > before).unwrap() { break; }
            assert!(start.elapsed() < std::time::Duration::from_secs(30), "render pipeline did not compile");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let (want, arguments) = if topology == 17 { (Topology::TriangleStrip, (4, 2, 0, 1)) } else { (Topology::Triangles, (6, 1, 3, 0)) };
        with_list(list, |_, l| match l.list.cmds.last() {
            Some(crate::native::list::Cmd::Draw { pso, binding, topology, call: DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance }, .. }) => {
                assert_eq!(*topology, want);
                assert_eq!((*vertex_count, *instance_count, *first_vertex, *first_instance), arguments);
                assert_eq!(binding.as_ref().is_some_and(|b| b.rect_strip), topology == &Topology::TriangleStrip);
                pipelines.push(pso.clone());
            }
            _ => panic!("no recorded direct draw"),
        }).unwrap();
        for count in [None, Some(pool.va(1040))] {
            assert!(glue::execute_indirect(list, crate::signature::Command::Draw, 16, 1, pool.va(1024), count));
            with_list(list, |_, l| match l.list.cmds.last() {
                Some(crate::native::list::Cmd::Draw { pso, topology, call, indirect, count: recorded_count, .. }) => {
                    assert_eq!(*topology, want);
                    assert_eq!(matches!(call, DrawCall::Rects), want == Topology::TriangleStrip, "{call:?}");
                    assert!(Rc::ptr_eq(pso, pipelines.last().unwrap()), "direct and indirect draws use the same variant");
                    assert_eq!(*indirect, Some(pool.va(1024)));
                    assert_eq!(*recorded_count, count.map(|c| (c, 0)));
                }
                _ => panic!("no recorded indirect draw"),
            }).unwrap();
        }
    }
    assert!(!Rc::ptr_eq(&pipelines[0], &pipelines[1]), "ordinary draws use a different vertex program");
    assert!(Rc::ptr_eq(&pipelines[0], &pipelines[2]), "the rectangle variant is cached");
    assert_eq!(with_title(|t| t.shaders.refused.iter().filter(|r| r.0.contains("stage-in")).count()), Some(0));
    glue::pipeline_released(pipeline);
}

/// `DispatchMeshX` with an argument address but no amplification launch (flags 0), or an
/// amplification launch (flags 1): the GDK reference makes the address where the console's
/// amplification stage writes its records, not records to read (#40). Both are refused and
/// counted; neither draws, even over a record that would colour the target.
#[test]
fn a_dispatch_mesh_x_with_an_argument_address_draws_nothing() {
    let Some(pool) = pool(9205, 4) else { return };
    let records = 0x8000;
    pool.write(records, &[1u32, 1, 1, 0]);
    for (i, flags) in [0u64, 1].into_iter().enumerate() {
        let before = glue::MESH_DROPPED[1].load(std::sync::atomic::Ordering::Relaxed);
        // DispatchMeshX(x, flags, indirect arguments, payload).
        let got = mesh_dispatch_into(&pool, 0x2000 * i, 0xDEAD_BEE8, |list| {
            slot::<extern "system" fn(This, u32, u64, u64, u64)>(list, 0x310)(list, 1, flags, pool.va(records), 0)
        });
        assert!(got.iter().all(|p| *p == [0; 4]), "flags {flags}: {:?}", &got[..2]);
        assert_eq!(glue::MESH_DROPPED[1].load(std::sync::atomic::Ordering::Relaxed), before + 1, "flags {flags}: counted");
    }
}

/// A console `DISPATCH_MESH_X` record (gate kind 4) is read on the GPU, 16 bytes and only its first
/// word a count: one group (a reserved 0 and payload words after it) colours the target; zero groups
/// (with non-zero words after) draw nothing.
#[test]
fn a_dispatch_mesh_x_record_draws_the_groups_its_first_word_holds() {
    use super::mesh_tests::{RED, TRIANGLE, translate};
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_shader::native::HwStage;
    let Some(pool) = pool(9502, 4) else { return };
    let (ms, ps) = (translate(HwStage::Vs, TRIANGLE), translate(HwStage::Ps, RED));
    let state = crate::native::state::Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let pso = match with_title(|t| t.render_pipe(&ms, Some(&ps), &state, "mesh")).unwrap() {
        crate::native::title::Pipe::Render(pso, _) => pso,
        _ => panic!("no mesh pipeline"),
    };
    let pipe_key = 0xDEAD_BEE8usize;
    glue::install_test_render_pipeline(pipe_key, pso);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let records = 0x8000;
    pool.write(records, &[1u32, 0, 0x5, 0x1234_5678, 0, 3, 3, 0]);
    for (i, want) in [(0usize, [255u8, 128, 128, 255]), (1, [0; 4])] {
        let rt = crate::resource::test_texture_at(pool.va(0x2000 * i), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
        let list = crate::list::test_list(false, std::ptr::null());
        glue::set_pipeline(list, pipe_key as This);
        slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(list, 1, &handle, 0, std::ptr::null());
        let record = pool.va(records + 16 * i);
        glue::dispatch_mesh(list, [0, 1, 1], Some(record));
        let recorded = with_list(list, |_, l| match l.list.cmds.last() {
            Some(crate::native::list::Cmd::Draw { call: DrawCall::Mesh { .. }, indirect, .. }) => *indirect,
            _ => None,
        })
        .flatten();
        assert_eq!(recorded, Some(record), "record {i}: an indirect mesh draw of the record");
        assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
        let queue = crate::queue::test_queue(false);
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), 0);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        assert_eq!(slot::<extern "system" fn(This, This, u64) -> i32>(queue, 0x70)(queue, fence, 1), 0);
        with_title(|t| {
            let fence = t.fence(fence as usize, 0).expect("native fence");
            assert!(t.host.backend.wait(&fence, 1, 2000), "the mesh draw did not finish");
            let texture = t.texture_of(rt as usize).expect("realized target");
            let mut data = vec![0u8; 16 * 16 * 4];
            t.host.backend.read_texture(&texture, 0, 0, &mut data, 16 * 4, 0);
            assert!(data.as_chunks::<4>().0.iter().all(|p| *p == want), "record {i}: {:?}", &data[..8]);
        })
        .unwrap();
    }
}

/// A list with a mesh pipeline (one triangle covering the target, red) bound and a 16x16 RGBA8
/// target at `pool` offset `at`, after `call` records its mesh dispatch through the method table;
/// the target's pixels once the list ran.
fn mesh_dispatch_into(pool: &Pool, at: usize, pipe_key: usize, call: impl FnOnce(This)) -> Vec<[u8; 4]> {
    use super::mesh_tests::{RED, TRIANGLE, translate};
    use baremetal_shader::native::HwStage;
    let (ms, ps) = (translate(HwStage::Vs, TRIANGLE), translate(HwStage::Ps, RED));
    let state = crate::native::state::Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let pso = match with_title(|t| t.render_pipe(&ms, Some(&ps), &state, "mesh")).unwrap() {
        crate::native::title::Pipe::Render(pso, _) => pso,
        _ => panic!("no mesh pipeline"),
    };
    glue::install_test_render_pipeline(pipe_key, pso);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let rt = crate::resource::test_texture_at(pool.va(at), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    let list = crate::list::test_list(false, std::ptr::null());
    glue::set_pipeline(list, pipe_key as This);
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(list, 1, &handle, 0, std::ptr::null());
    call(list);
    run_title_list(list);
    read_mip(rt as usize, 0, 16, 16).as_chunks::<4>().0.to_vec()
}

/// `DispatchMeshX` without an argument address runs `x` groups of the bound mesh pipeline (#353):
/// one group colours the target, zero groups leave it as it was. It was dropped before.
#[test]
fn a_direct_dispatch_mesh_x_draws_its_groups() {
    let Some(pool) = pool(9217, 4) else { return };
    let red = [255u8, 128, 128, 255];
    for (i, (x, want)) in [(1u32, red), (0, [0; 4])].into_iter().enumerate() {
        let before = glue::MESH_DROPPED[0].load(std::sync::atomic::Ordering::Relaxed);
        // DispatchMeshX(x, flags, indirect arguments, payload), no arguments.
        let got = mesh_dispatch_into(&pool, 0x2000 * i, 0xDEAD_BEF1, |list| {
            slot::<extern "system" fn(This, u32, u64, u64, u64)>(list, 0x310)(list, x, 0, 0, 0)
        });
        assert!(got.iter().all(|p| *p == want), "x {x}: {:?}", &got[..2]);
        assert_eq!(glue::MESH_DROPPED[0].load(std::sync::atomic::Ordering::Relaxed), before, "x {x}: not dropped");
    }
}

/// `DispatchMesh(x, y, z)` (method 0x3f8) runs those groups of the bound mesh pipeline (#353).
#[test]
fn a_direct_dispatch_mesh_draws_its_groups() {
    let Some(pool) = pool(9218, 4) else { return };
    let got = mesh_dispatch_into(&pool, 0, 0xDEAD_BEF2, |list| {
        slot::<extern "system" fn(This, u32, u32, u32)>(list, 0x3f8)(list, 1, 1, 1)
    });
    assert!(got.iter().all(|p| *p == [255, 128, 128, 255]), "{:?}", &got[..2]);
}

/// A render target a recorded draw wrote is the GPU's: when the title then changes the memory
/// under it, the next submission does not upload that memory over what was drawn.
#[test]
fn a_drawn_target_is_not_filled_from_title_memory_again() {
    use super::mesh_tests::{RED, TRIANGLE, translate};
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_shader::native::HwStage;
    let Some(pool) = pool(9503, 4) else { return };
    let (ms, ps) = (translate(HwStage::Vs, TRIANGLE), translate(HwStage::Ps, RED));
    let state = crate::native::state::Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let pso = match with_title(|t| t.render_pipe(&ms, Some(&ps), &state, "mesh")).unwrap() {
        crate::native::title::Pipe::Render(pso, _) => pso,
        _ => panic!("no mesh pipeline"),
    };
    let pipe_key = 0xDEAD_BEE9usize;
    glue::install_test_render_pipeline(pipe_key, pso);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let rt = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    let list = crate::list::test_list(false, std::ptr::null());
    glue::set_pipeline(list, pipe_key as This);
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(list, 1, &handle, 0, std::ptr::null());
    slot::<extern "system" fn(This, u32, u64, u64, u64)>(list, 0x310)(list, 1, 0, 0, 0);
    run_title_list(list);
    let red = [255u8, 128, 128, 255];
    let drawn = || read_mip(rt as usize, 0, 16, 16).as_chunks::<4>().0.iter().all(|p| *p == red);
    assert!(drawn(), "the draw coloured the target");
    // The title changes the memory under the target, and the scanner reports it at the next
    // submission.
    let uploads = with_title(|t| t.uploads_of(rt as usize)).unwrap();
    with_title(|_| pool.write(0, &[0x55u8; 16 * 16 * 4])).unwrap();
    run_title_list(crate::list::test_list(false, std::ptr::null()));
    with_title(|t| {
        let jobs = t.jobs(vec![rt as usize]);
        t.sync(jobs);
    });
    assert_eq!(with_title(|t| t.uploads_of(rt as usize)).unwrap(), uploads, "not uploaded again");
    assert!(drawn(), "what was drawn stays");
}

/// `CopyResource` between textures and `CopyTextureRegion` (subresource-to-subresource and
/// footprint-to/from-subresource) execute on Metal without dropping to `dropped_op`.
#[test]
fn copy_resource_and_copy_texture_region_run_on_the_gpu() {
    let Some(pool) = pool(9203, (512 << 10) / page_size() + 1) else { return };
    let tex_a = crate::resource::test_texture_at(
        pool.va(0),
        (16, 16),
        1,
        28,
        Swizzle::SW_64KB_R_X.0,
        1,
    );
    let tex_b = crate::resource::test_texture_at(
        pool.va(0x10000),
        (16, 16),
        1,
        28,
        Swizzle::SW_64KB_R_X.0,
        1,
    );
    let tex_c = crate::resource::test_texture_at(
        pool.va(0x20000),
        (16, 16),
        1,
        28,
        Swizzle::SW_64KB_R_X.0,
        1,
    );
    let up_buf = crate::resource::test_buffer_at(pool.va(0x30000), 0x4000);
    let down_buf = crate::resource::test_buffer_at(pool.va(0x40000), 0x4000);

    // Stage 8x8 linear texels at row pitch 256 into `up_buf`.
    let pitch = 256usize;
    let mut staged = vec![0u8; 7 * pitch + 8 * 4];
    for y in 0..8usize {
        for x in 0..8usize {
            let at = y * pitch + x * 4;
            staged[at..at + 4].copy_from_slice(&[x as u8 * 11, y as u8 * 23, 77, 255]);
        }
    }
    pool.write(0x30000, &staged);

    let list = crate::list::test_list(false, std::ptr::null());
    let q = crate::queue::test_queue(false);
    let mut f = std::ptr::null();
    crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f);

    // 1. CopyTextureRegion (footprint -> tex_a at (4, 4, 0) from 4x4 box starting at (2, 3))
    let src_fp = crate::list::CopyLocation::placed(
        up_buf,
        crate::resource::PlacedFootprint::new(0, 28, 8, 8, pitch as u32),
    );
    let dst_a = crate::list::CopyLocation::whole(tex_a);
    let box_a = [2u32, 3, 0, 6, 7, 1];
    slot::<extern "system" fn(This, *const crate::list::CopyLocation, u32, u32, u32, *const crate::list::CopyLocation, *const [u32; 6])>(
        list, 0x80,
    )(list, &dst_a, 4, 4, 0, &src_fp, &box_a);

    // 2. CopyResource (tex_a -> tex_b whole texture)
    slot::<extern "system" fn(This, This, This)>(list, 0x88)(list, tex_b, tex_a);

    // 3. CopyTextureRegion (tex_b subresource (4, 4)..(8, 8) -> tex_c at (1, 2))
    let src_b = crate::list::CopyLocation::whole(tex_b);
    let dst_c = crate::list::CopyLocation::whole(tex_c);
    let box_b = [4u32, 4, 0, 8, 8, 1];
    slot::<extern "system" fn(This, *const crate::list::CopyLocation, u32, u32, u32, *const crate::list::CopyLocation, *const [u32; 6])>(
        list, 0x80,
    )(list, &dst_c, 1, 2, 0, &src_b, &box_b);

    // 4. CopyTextureRegion (tex_c subresource (1, 2)..(5, 6) -> down_buf footprint at (0, 0))
    let src_c = crate::list::CopyLocation::whole(tex_c);
    let dst_fp = crate::list::CopyLocation::placed(
        down_buf,
        crate::resource::PlacedFootprint::new(0, 28, 4, 4, pitch as u32),
    );
    let box_c = [1u32, 2, 0, 5, 6, 1];
    slot::<extern "system" fn(This, *const crate::list::CopyLocation, u32, u32, u32, *const crate::list::CopyLocation, *const [u32; 6])>(
        list, 0x80,
    )(list, &dst_fp, 0, 0, 0, &src_c, &box_c);

    assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
    let before_drops = crate::native::glue::TEXTURE_COPIES_DROPPED.load(std::sync::atomic::Ordering::Relaxed);
    slot::<extern "system" fn(This, u32, *const This)>(q, 0x50)(q, 1, &list);
    slot::<extern "system" fn(This, This, u64) -> i32>(q, 0x70)(q, f, 1);
    assert_eq!(
        slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> i32>(f, 0x48)(
            f,
            1,
            std::ptr::null_mut()
        ),
        0
    );
    let after_drops = crate::native::glue::TEXTURE_COPIES_DROPPED.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(after_drops, before_drops, "texture copies must not be counted as dropped");

    let mut readback = vec![0u8; 3 * pitch + 16];
    assert!(crate::native::safe_read(pool.va(0x40000) as *const u8, &mut readback));
    for row in 0..4usize {
        for col in 0..4usize {
            let at = row * pitch + col * 4;
            assert_eq!(
                &readback[at..at + 4],
                &[(col as u8 + 2) * 11, (row as u8 + 3) * 23, 77, 255],
                "readback texel ({col}, {row})"
            );
        }
    }
}

#[test]
fn a_rectangular_color_clear_preserves_texels_outside_the_selected_regions() {
    for (n, (storage_format, view_format, color, pixel)) in [
        (28, 28, [1.0, 0.0, 0.0, 1.0], [255, 0, 0, 255]),
        (28, 29, [0.5, 0.5, 0.5, 1.0], [188, 188, 188, 255]),
        (30, 30, [17.0, 65.0, 201.0, 255.0], [17, 65, 201, 255]),
    ]
    .into_iter()
    .enumerate()
    {
        check_rectangular_color_clear(9506 + n, storage_format, view_format, color, pixel);
    }
}

fn check_rectangular_color_clear(
    id: usize,
    storage_format: u32,
    view_format: u32,
    color: [f32; 4],
    cleared_pixel: [u8; 4],
) {
    use crate::list::Rect;
    use baremetal_backend::backend::ComputeBackend;

    let pool = pool(id, 16).expect("Metal device and generated texture pool");
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let resource = crate::resource::test_texture_array_at(
        pool.va(0), (8, 6), 2, 2, storage_format, Swizzle::LINEAR.0, 1,
    );
    let key = resource as usize;
    let desc = [view_format, 5, 1, 1, 1, 0];
    crate::descriptor::create_rtv(std::ptr::null(), resource, &desc, handle);

    let sentinel = |mip, slice| [17 + (mip * 40 + slice * 80) as u8, 31, 47, 255];
    let queue = crate::queue::test_queue(false);
    let mut fence = std::ptr::null();
    assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), 0);
    let cases: [(&str, &[[i32; 4]], &[usize]); 6] = [
        ("interior", &[[1, 1, 3, 2]], &[5, 6]),
        ("bounded", &[[-2, 1, 2, 2]], &[4, 5]),
        ("empty and inverted", &[[1, 1, 1, 2], [3, 1, 1, 2]], &[]),
        ("wholly outside", &[[4, 0, 5, 3]], &[]),
        ("overlapping and disjoint", &[[0, 0, 2, 1], [1, 0, 3, 1], [2, 2, 8, 3]], &[0, 1, 2, 10, 11]),
        ("zero count", &[], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    ];

    for (case_index, (name, rects, required)) in cases.into_iter().enumerate() {
        with_title(|title| {
            let texture = title.texture_of(key).expect("realized texture");
            for slice in 0..2 {
                for mip in 0..2 {
                    let (w, h) = (8 >> mip, 6 >> mip);
                    let pixel = sentinel(mip, slice);
                    title.host.backend.upload_texture(&texture, mip, slice, &pixel.repeat(w * h), w * 4, 0);
                }
            }
        }).expect("Metal title");

        let list = crate::list::test_list(false, std::ptr::null());
        let clear = slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const Rect)>(list, 0x1a0);
        let unused = Rect { left: 0, top: 0, right: 0, bottom: 0 };
        let mut caller_rects: Vec<_> = rects.iter().map(|&[left, top, right, bottom]| {
            Rect { left, top, right, bottom }
        }).collect();
        let ptr = if caller_rects.is_empty() { &unused as *const _ } else { caller_rects.as_ptr() };
        clear(list, handle, &color, caller_rects.len() as u32, ptr);
        // The list must own the original coordinates at record time.
        caller_rects.fill(unused);
        std::hint::black_box(&caller_rects);

        assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
        let value = case_index as u64 + 1;
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        assert_eq!(slot::<extern "system" fn(This, This, u64) -> i32>(queue, 0x70)(queue, fence, value), 0);
        with_title(|title| {
            let fence = title.fence(fence as usize, 0).expect("native fence");
            assert!(title.host.backend.wait(&fence, value, 2000), "native clear did not finish");
            let texture = title.texture_of(key).expect("realized texture");
            for slice in 0..2 {
                for mip in 0..2 {
                    let (w, h) = (8 >> mip, 6 >> mip);
                    let mut data = vec![0; w * h * 4];
                    title.host.backend.read_texture(&texture, mip, slice, &mut data, w * 4, 0);
                    for (index, pixel) in data.as_chunks::<4>().0.iter().enumerate() {
                        let expected = if (mip, slice) == (1, 1) && required.contains(&index) {
                            cleared_pixel
                        } else {
                            sentinel(mip, slice)
                        };
                        assert_eq!(*pixel, expected, "DXGI {view_format}, {name}, mip {mip}, slice {slice}, pixel {index}");
                    }
                }
            }
        }).expect("Metal title");
        println!("DXGI {view_format}, {name}: {} changed / {} preserved in view, adjacent subresources unchanged", required.len(), 12 - required.len());
    }
}

#[test]
fn layered_rtv_clears_only_the_selected_uint_view_of_typeless_storage() {
    use crate::list::Rect;
    let pool = pool(9593, 16).expect("Metal device and generated texture pool");
    let mut slots = [0u64; 16];
    let handle = slots.as_mut_ptr() as u64;
    let resource = crate::resource::test_texture_array_at(
        pool.va(0), (8, 8), 2, 3, 39, Swizzle::LINEAR.0, 1,
    );
    let key = resource as usize;
    let clear_color = [91.0, 0.0, 0.0, 0.0];
    let rect = Rect { left: 1, top: 0, right: 2, bottom: 1 };
    for (array_size, rect_count) in [(2, 0), (u32::MAX, 1)] {
        with_title(|title| {
            let texture = title.texture_of(key).unwrap();
            for layer in 0..3 {
                for mip in 0..2 {
                    let w = 8 >> mip;
                    let initial = (layer as u32 + 1).to_ne_bytes().repeat(w * w);
                    title.host.backend.upload_texture(&texture, mip, layer, &initial, w * 4, 0);
                }
            }
        }).unwrap();
        let desc = [42, 5, 1, 1, array_size, 0];
        crate::descriptor::create_rtv(std::ptr::null(), resource, &desc, handle);
        let list = crate::list::test_list(false, std::ptr::null());
        glue::targets(list, &[handle], 0);
        with_list(list, |_, l| {
            assert!(l.targets_ready);
            assert_eq!(l.targets.color, [Format::R32Uint]);
        }).unwrap();
        let clear = slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const Rect)>(list, 0x1a0);
        clear(list, handle, &clear_color, rect_count, &rect);
        run_title_list(list);
        with_title(|title| {
            let texture = title.texture_of(key).unwrap();
            for layer in 0..3 {
                for mip in 0..2 {
                    let w = 8 >> mip;
                    let mut data = vec![0; w * w * 4];
                    title.host.backend.read_texture(&texture, mip, layer, &mut data, w * 4, 0);
                    for (index, pixel) in data.as_chunks::<4>().0.iter().enumerate() {
                        let expected = if mip == 1 && layer >= 1 && (rect_count == 0 || index == 1) {
                            91
                        } else {
                            layer as u32 + 1
                        };
                        assert_eq!(u32::from_ne_bytes(*pixel), expected, "mip {mip}, layer {layer}, pixel {index}");
                    }
                }
            }
        }).unwrap();
    }
}

#[test]
fn unordered_clear_keeps_pixels_outside_the_requested_mip_slices_and_rect() {
    use crate::list::Rect;
    let pool = pool(9594, 16).expect("Metal device and generated texture pool");
    let mut slots = [0u64; 4];
    let handle = slots.as_mut_ptr() as u64;
    let cases = [
        (4, 1, 28), (5, 1, 28), (4, 0, 28),
        (4, 1, 42), (5, 1, 42), (4, 0, 42), (5, 0, 42),
        (4, 1, 43),
    ];
    for (flags, rect_count, format) in cases {
        // Neither the unsigned nor the signed value can survive an f32 round trip.
        let (method, color, cleared) = if matches!(format, 42 | 43) {
            let value = 0xf000_0001u32;
            (0x1a8, [value, 0, 0, 0], value.to_ne_bytes())
        } else {
            (0x1b0, [1f32, 0., 0., 1.].map(f32::to_bits), [255, 0, 0, 255])
        };
        let resource = crate::resource::test_texture_array_at(
            pool.va(0), (8, 8), 2, 3, format, Swizzle::LINEAR.0, flags,
        );
        let key = resource as usize;
        with_title(|title| {
            let texture = title.texture_of(key).unwrap();
            // Model data written by an earlier GPU operation. A new UAV-only
            // texture would still take its first upload from title memory.
            title.sync_dirty();
            title.gpu_written(key);
            for layer in 0..3 {
                for mip in 0..2 {
                    let w = 8 >> mip;
                    let initial = [17, layer as u8, mip as u8, 255].repeat(w * w);
                    title.host.backend.upload_texture(&texture, mip, layer, &initial, w * 4, 0);
                }
            }
        }).unwrap();
        let desc = [format, 5, 1, 1, 2, 0, 0, 0, 0, 0];
        crate::descriptor::create_uav(std::ptr::null(), resource, std::ptr::null(), &desc, handle);
        let list = crate::list::test_list(false, std::ptr::null());
        let clear = slot::<extern "system" fn(This, u64, u64, This, *const [u32; 4], u32, *const Rect)>(list, method);
        let mut rect = Rect { left: 1, top: 0, right: 2, bottom: 1 };
        clear(list, 0, handle, resource, &color, rect_count, &rect);
        rect.left = 0;
        std::hint::black_box(rect);
        run_title_list(list);
        with_title(|title| {
            let texture = title.texture_of(key).unwrap();
            for layer in 0..3 {
                for mip in 0..2 {
                    let w = 8 >> mip;
                    let mut data = vec![0; w * w * 4];
                    title.host.backend.read_texture(&texture, mip, layer, &mut data, w * 4, 0);
                    for (index, pixel) in data.as_chunks::<4>().0.iter().enumerate() {
                        let expected = if mip == 1 && layer >= 1 && (rect_count == 0 || index == 1) {
                            cleared
                        } else {
                            [17, layer as u8, mip as u8, 255]
                        };
                        assert_eq!(*pixel, expected, "format {format}, flags {flags}, mip {mip}, layer {layer}, pixel {index}");
                    }
                }
            }
        }).unwrap();
        slot::<extern "system" fn(This) -> u32>(list, 0x10)(list);
        slot::<extern "system" fn(This) -> u32>(resource, 0x10)(resource);
    }
}

#[test]
fn depth_clear_and_draw_binding_share_the_dsv_mip_and_slice() {
    let pool = pool(9595, 16).expect("Metal device and generated texture pool");
    let mut slots = [[0u64; 16]; 4];
    let resource = crate::resource::test_texture_array_at(
        pool.va(0), (8, 8), 2, 2, 20, Swizzle::LINEAR.0, 2,
    );
    let list = crate::list::test_list(false, std::ptr::null());
    let mut views = Vec::new();
    for (index, slot) in slots.iter_mut().enumerate() {
        let (mip, slice) = ((index / 2) as u32, (index % 2) as u32);
        let desc = [20, 4, 0, mip, slice, 1];
        let handle = slot.as_mut_ptr() as u64;
        crate::descriptor::create_dsv(std::ptr::null(), resource, &desc, handle);
        views.push((handle, (mip, slice)));
        glue::clear_dsv(list, handle, 3, 0.125 * (index + 1) as f32, index as u8, 0);
    }
    let (selected, _) = views[3];
    glue::targets(list, &[], selected);
    glue::clear_dsv(list, selected, 1, 0.875, 0, 0);
    with_list(list, |_, l| {
        assert!(l.targets_ready);
        assert_eq!(l.targets.depth, Some(Format::D32FloatS8));
        let [.., super::super::list::Cmd::Clear { depth: Some((cleared, _, _)), .. }] = l.list.cmds.as_slice() else {
            panic!("the non-base DSV needs a clear");
        };
        assert!(std::rc::Rc::ptr_eq(cleared, l.list.depth_target().unwrap()));
    }).unwrap();
    run_title_list(list);
    with_title(|title| {
        for (index, (handle, (mip, _))) in views.into_iter().enumerate() {
            let (texture, _) = title.depth_target_of(crate::descriptor::dsv_record(handle).unwrap()).unwrap();
            let w = 8 >> mip;
            let mut readback = vec![0; w * w * 4];
            assert_eq!(title.host.backend.debug_read_depth(&texture, &mut readback), Some(4));
            let expected = if index == 3 { 0.875 } else { 0.125 * (index + 1) as f32 };
            assert!(readback.as_chunks::<4>().0.iter().all(|p| f32::from_ne_bytes(*p) == expected));
        }
    }).unwrap();
}

/// Closes title list `list`, submits it and waits for the GPU to run it.
fn run_title_list(list: This) {
    let (q, f) = (crate::queue::test_queue(false), {
        let mut f = std::ptr::null();
        crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f);
        f
    });
    assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
    slot::<extern "system" fn(This, u32, *const This)>(q, 0x50)(q, 1, &list);
    slot::<extern "system" fn(This, This, u64) -> i32>(q, 0x70)(q, f, 1);
    assert_eq!(slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> i32>(f, 0x48)(f, 1, std::ptr::null_mut()), 0);
}

type CopyRegion = extern "system" fn(This, *const crate::list::CopyLocation, u32, u32, u32, *const crate::list::CopyLocation, *const [u32; 6]);

/// `CopyResource` of two title textures is a GPU copy, and the destination stays the GPU's: a
/// later sync does not fill it from its title memory.
#[test]
fn copy_resource_copies_a_texture_on_the_gpu() {
    let Some(pool) = pool(9211, 8) else { return };
    let src = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
    let dst = crate::resource::test_texture_at(pool.va(65536), (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
    tile(&pool, 0, &crate::resource::texture_info(src).unwrap().layout);
    let list = crate::list::test_list(false, std::ptr::null());
    slot::<extern "system" fn(This, This, This)>(list, 0x88)(list, dst, src);
    run_title_list(list);
    let want: Vec<u8> = (0..16).flat_map(|y| (0..16).flat_map(move |x| texel(0, x, y))).collect();
    assert!(read_mip(dst as usize, 0, 16, 16) == want, "the copy did not reach the destination");
    // Its title memory changes (it never held the copy): the host texture keeps the copy.
    pool.write(65536, &[0x11u8; 1024]);
    with_title(|t| t.sync_textures());
    assert!(read_mip(dst as usize, 0, 16, 16) == want, "the destination was filled again from title memory");
}

/// Plain texels of a compressed block's size copy into compressed blocks (a GPU encoder's
/// output), which no view joins: through a buffer, one texel a block.
#[test]
fn copy_texture_region_moves_plain_texels_into_compressed_blocks() {
    let Some(pool) = pool(9213, 8) else { return };
    // DXGI 3 (R32G32B32A32_UINT) 2x2 into DXGI 77 (BC3) 8x8.
    let src = crate::resource::test_texture_at(pool.va(0), (2, 2), 1, 3, Swizzle::LINEAR.0, 0);
    let dst = crate::resource::test_texture_at(pool.va(65536), (8, 8), 1, 77, Swizzle::LINEAR.0, 0);
    let blocks: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();
    let info = crate::resource::texture_info(src).unwrap();
    let mut tiled = vec![0u8; info.layout.size as usize];
    info.layout.tile(&mut tiled, 0, 0, &blocks, 32, 64).unwrap();
    pool.write(0, &tiled);
    let list = crate::list::test_list(false, std::ptr::null());
    slot::<CopyRegion>(list, 0x80)(list, &crate::list::CopyLocation::whole(dst), 0, 0, 0, &crate::list::CopyLocation::whole(src), std::ptr::null());
    run_title_list(list);
    let out = with_title(|t| {
        let tex = t.texture_of(dst as usize).expect("a host texture");
        let mut out = vec![0u8; 64];
        t.host.backend.read_texture(&tex, 0, 0, &mut out, 32, 64);
        out
    })
    .unwrap();
    assert_eq!(out, blocks);
}

/// `ResolveSubresource` of single-sample textures: a copy of what both subresources hold (a
/// larger source is clipped to the destination).
#[test]
fn resolve_subresource_copies_what_both_hold() {
    let Some(pool) = pool(9214, 8) else { return };
    let src = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
    let dst = crate::resource::test_texture_at(pool.va(65536), (8, 8), 1, 28, Swizzle::LINEAR.0, 0);
    tile(&pool, 0, &crate::resource::texture_info(src).unwrap().layout);
    let list = crate::list::test_list(false, std::ptr::null());
    slot::<extern "system" fn(This, This, u32, This, u32, u32)>(list, 0x98)(list, dst, 0, src, 0, 28);
    run_title_list(list);
    let want: Vec<u8> = (0..8).flat_map(|y| (0..8).flat_map(move |x| texel(0, x, y))).collect();
    assert!(read_mip(dst as usize, 0, 8, 8) == want, "the resolve did not reach the destination");
}

/// A depth and stencil texture to and from buffer rows moves its 4-byte depth plane: rows in, then
/// a region of them out again into other rows.
#[test]
fn depth_stencil_rows_go_in_and_out_as_the_depth_plane() {
    use crate::list::CopyLocation;
    use crate::resource::PlacedFootprint;
    let Some(pool) = pool(9215, 8) else { return };
    // DXGI 19 (D32_FLOAT_S8X24_UINT), a depth target; rows as DXGI 41 (R32_FLOAT).
    let depth = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 19, Swizzle::LINEAR.0, 2);
    let buf = crate::resource::test_buffer_at(pool.va(65536), 65536);
    let values: Vec<f32> = (0..16 * 16).map(|i| i as f32 / 256.0).collect();
    for y in 0..16 {
        pool.write(65536 + y * 256, &values[y * 16..y * 16 + 16]);
    }
    let list = crate::list::test_list(false, std::ptr::null());
    let copy = slot::<CopyRegion>(list, 0x80);
    let rows = CopyLocation::placed(buf, PlacedFootprint::new(0, 41, 16, 16, 256));
    copy(list, &CopyLocation::whole(depth), 0, 0, 0, &rows, std::ptr::null());
    let out = CopyLocation::placed(buf, PlacedFootprint::new(8192, 41, 4, 2, 256));
    copy(list, &out, 0, 0, 0, &CopyLocation::whole(depth), &[3, 5, 0, 7, 7, 1]);
    run_title_list(list);
    for r in 0..2 {
        let got: Vec<f32> = pool.read(65536 + 8192 + r * 256, 4);
        let at = (5 + r) * 16 + 3;
        assert_eq!(got, values[at..at + 4], "row {r}");
    }
}

/// A placed R9G9B9E5 view laid out exactly as a live R32_UINT object at its address (a texture
/// compute writes as integers and the title samples as floats) names the object's host texture;
/// one that differs in size gets its own, as before; the shared one goes with the object.
#[test]
fn a_placed_rgb9e5_view_over_an_r32_uint_object_shares_its_texture() {
    let Some(pool) = pool(9109, 4) else { return };
    // Flags 4: unordered access. DXGI 42: R32_UINT; 67: R9G9B9E5.
    let object = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 42, Swizzle::SW_64KB_S.0, 4);
    let info = crate::resource::texture_info(object).unwrap();
    with_title(|t| {
        t.texture_created(object as usize, info);
        assert!(t.realize(object as usize));
    });
    let heap = crate::descriptor::test_heap(false, 4);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let place = |size: u32| {
        let res = crate::resource::test_texture_at(pool.va(0), (size.into(), size), 1, 67, Swizzle::SW_64KB_S.0, 4);
        let words = crate::resource::texture_desc(res).unwrap();
        let mut view = [0u32; 16];
        (view[0], view[1], view[5]) = (67, 4, 1);
        (view[10], view[11]) = (pool.va(0) as u32, (pool.va(0) >> 32) as u32);
        crate::descriptor::create_placed_srv(std::ptr::null(), &words, &view, start);
        crate::native::textures::placed_key(pool.va(0), &words)
    };
    let key = place(32);
    with_title(|t| {
        let shared = t.host.texture_at(key).expect("registered");
        assert!(std::rc::Rc::ptr_eq(&shared, &t.texture_of(object as usize).unwrap()), "the object's texture");
        assert!(t.texture_of(key).is_none(), "no copy of its own");
    });
    let other = place(16);
    with_title(|t| {
        let own = t.texture_of(other).expect("a copy of its own");
        assert!(!std::rc::Rc::ptr_eq(&own, &t.texture_of(object as usize).unwrap()));
    });
    let key = place(32);
    with_title(|t| assert!(t.host.knows(key)));
    // A GPU write through the shared view makes the object's texture the GPU's: title memory
    // is not uploaded over it again.
    let uploads = with_title(|t| {
        let jobs = t.jobs(vec![object as usize]);
        t.sync(jobs);
        t.gpu_written(key);
        t.uploads_of(object as usize)
    })
    .unwrap();
    with_title(|_| pool.write(0, &[0x55u8; 32 * 32 * 4])).unwrap();
    run_title_list(crate::list::test_list(false, std::ptr::null()));
    with_title(|t| {
        let jobs = t.jobs(vec![object as usize]);
        t.sync(jobs);
        assert_eq!(t.uploads_of(object as usize), uploads, "the object is not refilled");
    });
    glue::resource_released(object);
    with_title(|t| assert!(!t.host.knows(key), "released with the object"));
}

/// Compute writes a depth texture through unordered views of its depth plane (the lighting's
/// material depth), which Metal shaders cannot write: the view shows a colour twin. A colour read
/// made before the first unordered view stays on the depth texture; one made after reads the twin.
/// The newer contents move where the use changes: into the twin before compute, into the depth
/// texture before a render pass into it, once per change.
#[test]
fn an_unordered_view_of_a_depth_texture_writes_a_colour_twin() {
    let Some(pool) = pool(9216, 8) else { return };
    // DXGI 19 (D32_FLOAT_S8X24_UINT); flags 2 | 4: a depth target compute also writes.
    let depth = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 19, Swizzle::LINEAR.0, 2 | 4);
    let heap = crate::descriptor::test_heap(false, 4);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    // R32_FLOAT, 2D, mip 0.
    let srv = [41u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    let uav = [41u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), depth, &srv, start + 64);
    with_title(|t| {
        let tex = t.texture_of(depth as usize).expect("the depth texture");
        t.host.heap(HeapKind::Resource, start, 4).unwrap();
        assert_eq!(t.host.mirror(start + 64), Ok(true));
        assert!(t.host.twin_of(&tex).is_none(), "a colour read alone makes no twin");
    });
    crate::descriptor::create_uav(std::ptr::null(), depth, std::ptr::null(), &uav, start);
    with_title(|t| {
        let tex = t.texture_of(depth as usize).unwrap();
        assert_eq!(t.host.mirror(start), Ok(true));
        let twin = t.host.twin_of(&tex).expect("an unordered view of a depth texture makes a colour twin");
        assert!(!std::rc::Rc::ptr_eq(&twin, &tex));
        assert_eq!(t.host.twin_copies_for_test(false, &tex), Vec::<bool>::new(), "the depth texture is newer");
        assert_eq!(t.host.twin_copies_for_test(true, &tex), [false], "into the twin before compute");
        assert_eq!(t.host.twin_copies_for_test(true, &tex), Vec::<bool>::new(), "the twin is newer already");
        assert_eq!(t.host.twin_copies_for_test(false, &tex), [true], "into the depth texture before it is drawn into");
        assert_eq!(t.host.twin_copies_for_test(false, &tex), Vec::<bool>::new(), "the depth texture is newer now");
    });
    // A colour read written after the twin exists reads the twin.
    crate::descriptor::create_srv(std::ptr::null(), depth, &srv, start + 32);
    with_title(|t| assert_eq!(t.host.mirror(start + 32), Ok(true)));
    glue::resource_released(depth);
}

/// The console's 16-bit depth with stencil (DXGI 118, the lighting's material depth), which the
/// host keeps as 32-bit float depth with stencil, is written through `R16_UNORM` views of its
/// depth plane: they get a 32-bit float twin. A 16-bit depth texture (the shadow maps: DXGI 53
/// as a depth target) gets a 16-bit twin. What the twin holds goes into the depth plane and back
/// unchanged, bit for bit.
#[test]
fn a_depth_twin_and_its_depth_plane_hold_the_same_texels() {
    let Some(pool) = pool(9504, 16) else { return };
    let heap = crate::descriptor::test_heap(false, 4);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    with_title(|t| {
        t.host.heap(HeapKind::Resource, start, 4).unwrap();
    });
    // (DXGI format, bytes a texel of the twin); R16_UNORM views (56), 2D, mip 0.
    for (n, (format, texel)) in [(118u32, 4usize), (53, 2)].into_iter().enumerate() {
        let depth = crate::resource::test_texture_at(pool.va(n * 65536), (16, 16), 1, format, Swizzle::LINEAR.0, 2 | 4);
        crate::descriptor::create_uav(std::ptr::null(), depth, std::ptr::null(), &[56u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], start + 32 * n as u64);
        with_title(|t| {
            let tex = t.texture_of(depth as usize).expect("the depth texture");
            assert_eq!(t.host.mirror(start + 32 * n as u64), Ok(true), "{format}");
            let twin = t.host.twin_of(&tex).expect("an R16_UNORM view of the depth plane makes the twin");
            // The twin as compute leaves it, after it took the depth texture's contents.
            assert_eq!(t.host.run_twin_copies_for_test(true, &tex), 1, "{format}: into the twin before compute");
            let written: Vec<u8> = match texel {
                4 => (0..256u32).flat_map(|i| (i as f32 / 65535.0).to_le_bytes()).collect(),
                _ => (0..256u32).flat_map(|i| (i as u16 * 251).to_le_bytes()).collect(),
            };
            t.host.backend.upload_texture(&twin, 0, 0, &written, 16 * texel, written.len());
            assert_eq!(t.host.run_twin_copies_for_test(false, &tex), 1, "{format}: into the depth plane before a draw");
            // The twin is wiped, then takes the depth plane back before the next compute.
            t.host.backend.upload_texture(&twin, 0, 0, &vec![0u8; written.len()], 16 * texel, written.len());
            assert_eq!(t.host.run_twin_copies_for_test(true, &tex), 1, "{format}: into the twin again");
            let mut out = vec![0u8; written.len()];
            t.host.backend.read_texture(&twin, 0, 0, &mut out, 16 * texel, 0);
            assert!(out == written, "{format}: the depth plane did not hold what the twin had");
        });
        glue::resource_released(depth);
    }
}

/// Multi-mip (`D32_FLOAT_S8X24_UINT`, 4 mips) and 2D-array (`D16_UNORM`, 2 layers x 3 mips) depth
/// twins keep every mip and array layer, mirror high-mip UAVs and DXGI 21/119 full-chain SRVs,
/// create twins on placed UAVs, immediately re-mirror pre-existing heap entries onto the twin, and
/// round-trip every `(slice, mip)` subresource through the depth plane bit for bit.
#[test]
fn streamed_mips_across_scattered_pool_pages_upload_each_step_without_whole_rereads() {
    use baremetal_platform::mem::{Protect, protect};

    let Some(metal) = baremetal_metal::msc::test_resource(baremetal_metal::metal::Metal::new()) else {
        return;
    };
    let mut t = Title::new(metal, Default::default());
    const TILE: usize = 64 << 10;
    const POOL_TILES: usize = 32;
    let mem = Alias::new(POOL_TILES * TILE).unwrap();
    let pool_info = PoolInfo {
        id: 9290,
        base: mem.primary as usize,
        len: mem.len,
        memory_entry: None,
    };
    t.host.memory().pool_created(&pool_info);

    // 512x512 RGBA8, 10 mips, SW_64KB_D_X: 1,441,792 bytes (22 x 64 KiB pages):
    //   [0 .. 64 KiB)       = tail mips 3..9
    //   [64 .. 128 KiB)     = mip 2 (128x128)
    //   [128 .. 384 KiB)    = mip 1 (256x256, 4 pages)
    //   [384 .. 1408 KiB)   = mip 0 (512x512, 16 pages)
    let proto = crate::resource::test_texture_at(mem.alias as u64, (512, 512), 10, 28, Swizzle::SW_64KB_D_X.0, 0);
    let mut info = crate::resource::texture_info(proto).unwrap();
    let total_tiles = info.size / TILE;
    assert_eq!(total_tiles, 22);

    let px = |mip: u32, x: u32, y: u32| [x as u8, y as u8, (mip as u8).wrapping_mul(23).wrapping_add(17), 255];
    let mut tiled_full = vec![0u8; info.size];
    for mip in 0..10u32 {
        let m = &info.layout.mips[mip as usize];
        let linear: Vec<u8> = (0..m.height)
            .flat_map(|y| (0..m.width).flat_map(move |x| px(mip, x, y)))
            .collect();
        info.layout
            .tile(&mut tiled_full, mip, 0, &linear, m.width as usize * 4, linear.len())
            .unwrap();
    }

    let mut va = 0u64;
    let task = unsafe { super::mach_task_self() };
    assert_eq!(unsafe { super::mach_vm_allocate(task, &mut va, info.size as u64, 1) }, 0);
    // SAFETY: `va..va + info.size` is our freshly allocated reservation.
    unsafe { protect(va as *mut u8, info.size, Protect::NO_ACCESS) }.unwrap();
    info.memory = va as *const u8;
    let key = 0x7E57_0179usize;

    let map_tile = |t: &Title<baremetal_metal::metal::Metal>, title_idx: usize, pool_idx: usize| {
        let pool_off = pool_idx * TILE;
        let title_off = title_idx * TILE;
        // SAFETY: `pool_off..+TILE` is inside `mem.primary` and `va + title_off..+TILE` is inside `va`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                tiled_full[title_off..title_off + TILE].as_ptr(),
                mem.primary.add(pool_off),
                TILE,
            );
            let (mut at, mut cur, mut max) = (va + title_off as u64, 0, 0);
            let r = super::mach_vm_remap(
                task,
                &mut at,
                TILE as u64,
                0,
                0x4000,
                task,
                mem.primary as u64 + pool_off as u64,
                0,
                &mut cur,
                &mut max,
                0,
            );
            assert_eq!(r, 0, "mach_vm_remap tile {title_idx} -> {pool_idx}");
        }
        t.host.memory().mapped(va as usize + title_off, TILE, &pool_info, pool_off);
    };

    let check_mip = |t: &mut Title<baremetal_metal::metal::Metal>, mip: u32, expect_zero: bool| {
        let (w, h) = ((512usize >> mip).max(1), (512usize >> mip).max(1));
        let tex = t.texture_of(key).unwrap();
        let mut out = vec![0xffu8; w * h * 4];
        t.host.backend.read_texture(&tex, mip as usize, 0, &mut out, w * 4, 0);
        if expect_zero {
            assert!(out.iter().all(|&b| b == 0), "unmapped mip {mip} must stay zero");
        } else {
            for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w / 2, h / 2)] {
                let p = (y * w + x) * 4;
                assert_eq!(&out[p..p + 4], &px(mip, x as u32, y as u32), "mip {mip} ({x},{y})");
            }
        }
    };

    // Hold the shared title lock across all steps so no parallel test drains the process-wide
    // `WATCH.dirty` set while this test's watched texture is live (`5ba3cce6`).
    with_title(|_shared| {
        // Step 0: Completely unmapped reservation (`blank` first upload).
        t.texture_created(key, info);
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 1, "initial blank upload");
        check_mip(&mut t, 0, true);
        check_mip(&mut t, 4, true);

        // Step 1: Stream tail mips 3..9 (`[0..64 KiB)`) into scattered pool page 29 while mips 0..2
        // remain `NO_ACCESS`. `probe_nonzero` must catch it on the very next submission.
        map_tile(&t, 0, 29);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 2, "tail mips uploaded on next submission");
        for mip in 3..10 {
            check_mip(&mut t, mip, false);
        }
        for mip in 0..3 {
            check_mip(&mut t, mip, true);
        }

        // Step 2: Stream mip 2 (`[64..128 KiB)`) into scattered pool page 7 while mips 0..1 stay
        // `NO_ACCESS`. Mip-aware `probe_read` must catch it immediately AND keep `sampled_sees_writes`
        // true so the next `WHOLE_EVERY - 1` idle submissions do 0 whole re-reads.
        map_tile(&t, 1, 7);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 3, "mip 2 uploaded on next submission");
        check_mip(&mut t, 2, false);
        check_mip(&mut t, 1, true);
        check_mip(&mut t, 0, true);
        for sub in 0..crate::native::textures::WHOLE_EVERY - 1 {
            let jobs = t.sync_jobs_within(None);
            assert!(
                !jobs.iter().any(|j| j.key == key),
                "unchanged partial texture re-read whole at idle submission {sub}"
            );
            t.sync(jobs);
        }

        // Step 3: Stream mip 1 (`[128..384 KiB)`) across 4 scattered out-of-order pool pages.
        for (k, &pool_idx) in [21usize, 3, 18, 11].iter().enumerate() {
            map_tile(&t, 2 + k, pool_idx);
        }
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 4, "mip 1 uploaded on next submission");
        check_mip(&mut t, 1, false);
        check_mip(&mut t, 0, true);
        for sub in 0..crate::native::textures::WHOLE_EVERY - 1 {
            let jobs = t.sync_jobs_within(None);
            assert!(!jobs.iter().any(|j| j.key == key), "idle submission {sub} after mip 1");
            t.sync(jobs);
        }

        // Step 4: Stream mip 0 (`[384..1408 KiB)`) across 16 scattered pool pages.
        let mip0_pages = [30usize, 0, 27, 4, 25, 1, 23, 6, 20, 8, 17, 9, 15, 10, 14, 12];
        for (k, &pool_idx) in mip0_pages.iter().enumerate() {
            map_tile(&t, 6 + k, pool_idx);
        }
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 5, "mip 0 uploaded on next submission");
        check_mip(&mut t, 0, false);

        t.texture_released(key);
    });
    t.host.memory().pool_released(&pool_info);
    // SAFETY: Release our test reservation before dropping `mem`.
    assert_eq!(unsafe { super::mach_vm_deallocate(task, va, (total_tiles * TILE) as u64) }, 0);
}

#[test]
#[ignore = "benchmark"]
fn bench_streamed_texture_sync_pool_reads_and_mip_probes() {
    use std::time::Instant;
    use baremetal_platform::mem::{Protect, next_region, page_size, protect};

    let Some(metal) = baremetal_metal::msc::test_resource(baremetal_metal::metal::Metal::new()) else {
        return;
    };
    let mut t = Title::new(metal, Default::default());
    const N: usize = 32;
    const TILE: usize = 64 << 10;
    const TILES_PER_TEX: usize = 22; // 512x512 RGBA8, 10 mips, SW_64KB_D_X = 1.375 MiB
    const RESIDENT_TILES: usize = 6; // mips 1..9 (384 KiB) mapped; mip 0 (1 MiB) NO_ACCESS

    let mem = Alias::new(N * RESIDENT_TILES * TILE).unwrap();
    let pool_info = PoolInfo {
        id: 9299,
        base: mem.primary as usize,
        len: mem.len,
        memory_entry: None,
    };
    t.host.memory().pool_created(&pool_info);

    let proto = crate::resource::test_texture_at(mem.alias as u64, (512, 512), 10, 28, Swizzle::SW_64KB_D_X.0, 0);
    let base_info = crate::resource::texture_info(proto).unwrap();
    assert_eq!(base_info.size, TILES_PER_TEX * TILE);

    let mut tiled_template = vec![0u8; base_info.size];
    for mip in 1..10u32 {
        let m = &base_info.layout.mips[mip as usize];
        let linear = vec![0x40u8 + mip as u8 * 9; (m.width * m.height * 4) as usize];
        base_info
            .layout
            .tile(&mut tiled_template, mip, 0, &linear, m.width as usize * 4, linear.len())
            .unwrap();
    }

    let task = unsafe { super::mach_task_self() };
    let mut va = 0u64;
    let total_va = N * TILES_PER_TEX * TILE;
    assert_eq!(unsafe { super::mach_vm_allocate(task, &mut va, total_va as u64, 1) }, 0);
    unsafe { protect(va as *mut u8, total_va, Protect::NO_ACCESS) }.unwrap();

    // Realize all 32 textures blank first.
    let keys: Vec<usize> = (0..N)
        .map(|i| {
            let key = 0xBEEF_0000 + i;
            let mut info = base_info.clone();
            info.memory = (va as usize + i * TILES_PER_TEX * TILE) as *const u8;
            t.texture_created(key, info);
            assert!(t.realize(key));
            key
        })
        .collect();

    let t_blank = Instant::now();
    t.sync_dirty();
    let blank_ms = t_blank.elapsed().as_secs_f64() * 1000.0;

    // Map 6 scattered 64 KiB physical pages per texture (reverse pool order so adjacent pages are
    // separate `vm_map_entry` regions in XNU) while leaving mip 0 (`1 MiB`) `NO_ACCESS`.
    for i in 0..N {
        let tex_va = va as usize + i * TILES_PER_TEX * TILE;
        for r in 0..RESIDENT_TILES {
            let pool_slot = (N * RESIDENT_TILES - 1) - (i * RESIDENT_TILES + r);
            let pool_off = pool_slot * TILE;
            let src_off = r * TILE;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tiled_template[src_off..src_off + TILE].as_ptr(),
                    mem.primary.add(pool_off),
                    TILE,
                );
                // Ensure each texture has a unique content hash.
                *mem.primary.add(pool_off + 0x800) ^= (i as u8).wrapping_add(1);
                let (mut at, mut cur, mut max) = ((tex_va + src_off) as u64, 0, 0);
                assert_eq!(
                    super::mach_vm_remap(
                        task,
                        &mut at,
                        TILE as u64,
                        0,
                        0x4000,
                        task,
                        mem.primary as u64 + pool_off as u64,
                        0,
                        &mut cur,
                        &mut max,
                        0,
                    ),
                    0
                );
            }
            t.host.memory().mapped(tex_va + src_off, TILE, &pool_info, pool_off);
        }
    }

    // 1. Measure old page-by-page VM region walk vs `PoolTable::read_mapped_with` across 10 rounds
    //    (320 partial texture reads = 440 MiB logical).
    let mut buf = vec![0u8; base_info.size];
    let page = page_size();
    let mut old_syscalls = 0usize;
    let t_old_read = Instant::now();
    for _ in 0..10 {
        for i in 0..N {
            let base = va as usize + i * TILES_PER_TEX * TILE;
            let end = base + base_info.size;
            let mut cur = base;
            while cur < end {
                old_syscalls += 1;
                let Some(region) = next_region(cur) else { break };
                let start = cur.max(region.base);
                let stop = end.min(region.base.saturating_add(region.len));
                if start >= stop {
                    break;
                }
                if region.protect.0 & Protect::READ.0 == 0 {
                    buf[start - base..stop - base].fill(0);
                } else {
                    old_syscalls += 1;
                    let _ = crate::native::safe_read(start as *const u8, &mut buf[start - base..stop - base]);
                }
                cur = stop;
            }
            let _ = page;
            std::hint::black_box(&buf[0]);
        }
    }
    let old_read_ms = t_old_read.elapsed().as_secs_f64() * 1000.0;

    let pools = t.host.memory();
    let mut new_syscalls = 0usize;
    let t_new_read = Instant::now();
    for _ in 0..10 {
        for i in 0..N {
            let base = va as usize + i * TILES_PER_TEX * TILE;
            let _ = pools.read_mapped_with(base, &mut buf, |span_at, dst| {
                new_syscalls += 1;
                crate::native::safe_read(span_at as *const u8, dst)
            });
            std::hint::black_box(&buf[0]);
        }
    }
    let new_read_ms = t_new_read.elapsed().as_secs_f64() * 1000.0;

    // 2. Sync all 32 partial textures (probes + prepare + upload, skipping unmapped 1 MiB mip 0),
    //    then measure whole-read volume across 30 idle submissions (~1 world frame).
    let t_stream_sync = Instant::now();
    t.sync_dirty_without_probe_deadline();
    let stream_sync_ms = t_stream_sync.elapsed().as_secs_f64() * 1000.0;
    assert!(keys.iter().all(|&k| t.uploads_of(k) == 2));

    let mut idle_whole_jobs = 0usize;
    let mut idle_whole_bytes = 0usize;
    let t_idle = Instant::now();
    for _ in 0..30 {
        let jobs = t.sync_jobs();
        idle_whole_jobs += jobs.len();
        idle_whole_bytes += jobs.iter().map(|_| base_info.size).sum::<usize>();
        t.sync(jobs);
    }
    let idle_ms = t_idle.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "BENCH #179 ({N}x 1.375 MiB partial streamed textures, 6 scattered 64K pages + 1 MiB unmapped mip 0):\n\
         - initial blank sync ({N} textures): {blank_ms:.2} ms\n\
         - 320 partial reads (440 MiB): page-by-page VM walk {old_read_ms:.2} ms ({old_syscalls} kernel calls) -> PoolTable coalesced {new_read_ms:.2} ms ({new_syscalls} kernel calls, {:.2}x speedup)\n\
         - streamed mips 1..9 sync ({N} textures, mip 0 skipped): {stream_sync_ms:.2} ms\n\
         - 30 idle submissions (~1 world frame): {idle_whole_jobs} whole checks ({:.2} MiB, {idle_ms:.2} ms total; vs ~240 MiB before mip-aware probes)",
        old_read_ms / new_read_ms.max(1e-6),
        idle_whole_bytes as f64 / (1024.0 * 1024.0),
    );

    for k in keys {
        t.texture_released(k);
    }
    t.host.memory().pool_released(&pool_info);
    assert_eq!(unsafe { super::mach_vm_deallocate(task, va, total_va as u64) }, 0);
}


/// Over the texture budget, the least recently used go first, only until the excess is freed.
#[test]
fn the_least_recently_used_textures_go_first_until_the_excess_is_freed() {
    use crate::native::textures::choose_evictions;
    // (key, bytes, last used)
    let c = vec![(1, 100, 5), (2, 100, 1), (3, 100, 3), (4, 100, 3)];
    assert_eq!(choose_evictions(c.clone(), 0), Vec::<usize>::new());
    assert_eq!(choose_evictions(c.clone(), 1), vec![2]);
    assert_eq!(choose_evictions(c.clone(), 150), vec![2, 3], "equal use: the lower key first");
    assert_eq!(choose_evictions(c.clone(), 300), vec![2, 3, 4]);
    assert_eq!(choose_evictions(c, 10_000), vec![2, 3, 4, 1]);
}

/// The budget is off unless `BAREMETAL_METAL_TEXTURE_BUDGET_MB` sets it; the figure suggested for a
/// Mac is what Metal's working set leaves after the title's memory, with a floor.
#[test]
fn the_texture_budget_is_off_unless_set() {
    use crate::native::textures::{MIN_TEXTURE_BUDGET, suggested_texture_budget, texture_budget};
    const MIB: u64 = 1 << 20;
    assert_eq!(texture_budget(None), 0, "off by default");
    assert_eq!(texture_budget(Some("2048")), 2048 * MIB);
    assert_eq!(texture_budget(Some("0")), 0, "0: no budget");
    assert_eq!(texture_budget(Some("lots")), 0, "not a number: no budget");
    // An M4 with 16 GB, Series S (#8).
    assert_eq!(suggested_texture_budget(12124 * MIB, 7776 * MIB), 4348 * MIB);
    // Series X on the same Mac: the title alone is past the working set.
    assert_eq!(suggested_texture_budget(12124 * MIB, 13824 * MIB), MIN_TEXTURE_BUDGET);
}

/// A title host of its own over a pool of its own, and a 16x16 RGBA8 texture of `flags` at `at`
/// in it, filled with `byte` and made.
fn budget_title() -> Option<(Title<baremetal_metal::metal::Metal>, Pool)> {
    with_title(|_| ())?;
    let t = Title::new(baremetal_metal::metal::Metal::new().unwrap(), Default::default());
    let mem = Alias::new((256 << 10).max(page_size())).unwrap();
    let info = PoolInfo { id: 9141, base: mem.primary as usize, len: mem.len, memory_entry: None };
    t.host.memory().pool_created(&info);
    t.host.memory().mapped(mem.alias as usize, mem.len, &info, 0);
    let pools = t.host.memory();
    Some((t, Pool { mem, release: Some((pools, info)) }))
}

fn budget_texture(t: &mut Title<baremetal_metal::metal::Metal>, pool: &Pool, at: usize, flags: u32, byte: u8) -> usize {
    let res = crate::resource::test_texture_at(pool.va(at), (16, 16), 1, 28, Swizzle::LINEAR.0, flags);
    let info = crate::resource::texture_info(res).unwrap();
    pool.write(at, &vec![byte; info.size]);
    let key = res as usize;
    t.texture_created(key, info);
    assert!(t.realize(key));
    key
}

/// Over budget, only textures no heap entry shows, no recorded or submitted work holds, and that
/// are filled only from title memory are given up; one named again is made and filled again.
#[test]
fn over_budget_only_textures_nothing_uses_are_given_up_and_come_back() {
    let Some((mut t, pool)) = budget_title() else { return };
    let idle = budget_texture(&mut t, &pool, 0, 0, 0x11);
    let idle_weak = std::rc::Rc::downgrade(&t.host.texture_at(idle).unwrap());
    let shown = budget_texture(&mut t, &pool, 0x4000, 0, 0x22);
    let held = budget_texture(&mut t, &pool, 0x8000, 0, 0x33);
    // D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ALLOW_UNORDERED_ACCESS.
    let target = budget_texture(&mut t, &pool, 0xC000, 1, 0x44);
    let unordered = budget_texture(&mut t, &pool, 0x10000, 4, 0x55);
    t.sync_textures();
    // A heap entry shows `shown`; one showed `unordered` through an unordered access view.
    let records = [0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let _heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), shown as _, &srv, start);
    assert!(t.host.mirror(start).unwrap());
    let uav = [28u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_uav(std::ptr::null(), unordered as _, std::ptr::null(), &uav, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    crate::descriptor::create_srv(std::ptr::null(), shown as _, &srv, start + 32);
    assert!(t.host.mirror(start + 32).unwrap(), "the unordered view is gone from the heap");
    // A recorded list copies from `held` (work the GPU has not run yet).
    let mut list = NativeList::<baremetal_metal::metal::Metal>::default();
    let src = t.texture_of(held).unwrap();
    let dst = t.texture_of(target).unwrap();
    list.copy_texture_region(&src, 0, 0, [0; 3], [16, 16, 1], &dst, 0, 0, [0; 3]);
    drop((src, dst));

    t.set_texture_budget(1);
    t.keep_to_budget();
    assert!(!t.host.knows(idle), "the one texture nothing uses is given up");
    assert!(idle_weak.upgrade().is_none(), "the budget releases the host copy");
    for key in [shown, held, target, unordered] {
        assert!(t.host.knows(key), "{key:#x} is in use");
    }
    drop(list);
    // Still over budget after that check, so the next one waits a while.
    t.keep_to_budget();
    assert!(t.host.knows(held), "not checked again at once");
    for _ in 0..crate::native::textures::RECHECK {
        t.keep_to_budget();
    }
    assert!(!t.host.knows(held), "once the work that held it is gone");

    // Named again (a view, a copy): made again and filled from title memory at the next sync.
    assert!(t.realize(idle));
    t.sync_textures();
    let tex = t.texture_of(idle).unwrap();
    let mut out = vec![0u8; 16 * 16 * 4];
    t.host.backend.read_texture(&tex, 0, 0, &mut out, 16 * 4, 0);
    assert!(out.iter().all(|&b| b == 0x11));
}

/// The fallback when a record naming an evicted texture is mirrored outside the scan of a
/// submission's tables ([`Title::keep_named`]): the entry asks for the texture, the next submission
/// makes it again and the entry is written then. Until then the entry shows nothing (a draw would
/// sample transparent black), not what it showed before.
#[test]
fn an_entry_copied_with_plain_stores_gets_an_evicted_texture_back() {
    let Some((mut t, pool)) = budget_title() else { return };
    let gone = budget_texture(&mut t, &pool, 0, 0, 0x66);
    let other = budget_texture(&mut t, &pool, 0x4000, 0, 0x77);
    let records = [0u32; 8];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 1).unwrap();
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), other as _, &srv, start);
    assert!(t.host.mirror(start).unwrap());
    t.set_texture_budget(1);
    t.keep_to_budget();
    assert!(!t.host.knows(gone) && t.host.knows(other));

    // The title's record now names the evicted texture.
    crate::descriptor::create_srv(std::ptr::null(), gone as _, &srv, start);
    assert!(!t.host.mirror(start).unwrap(), "not made yet");
    assert!(!heap.shows_texture(other), "the entry no longer shows the texture it showed");
    t.set_texture_budget(0);
    t.sync_dirty();
    assert!(t.host.knows(gone), "made again at the next submission");
    assert!(t.host.mirror(start).unwrap());
    assert!(heap.shows_texture(gone));
}

/// Draws a triangle covering the centre of a 16x16 target, red vertex colour times texture `key`
/// sampled through entry 0 of a heap whose record the title stored with plain stores (no device
/// call, so the host has not mirrored it), in one submission of `t`; the centre pixel.
fn draw_sampling(t: &mut Title<baremetal_metal::metal::Metal>, pool: &Pool, key: usize, queue: usize) -> [u8; 4] {
    let (l, color, records) = sampling_list(t, pool, key);
    let fence = queue + 100;
    t.ensure_queue(queue).unwrap();
    t.submit(queue, vec![(l, vec![])]);
    t.signal_queue(queue, fence, 0, 1);
    let start = std::time::Instant::now();
    while !t.try_wait(fence, 0, 1) {
        assert!(start.elapsed().as_secs() < 10, "the draw did not complete");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let mut out = vec![0u8; SAMPLED * SAMPLED * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut out, SAMPLED * 4, 0);
    drop(records);
    out[(8 * SAMPLED + 8) * 4..][..4].try_into().unwrap()
}

const SAMPLED: usize = 16;

/// The list [`draw_sampling`] submits, its target, and the heaps' records (kept while it is used).
#[allow(clippy::type_complexity)]
fn sampling_list(
    t: &mut Title<baremetal_metal::metal::Metal>,
    pool: &Pool,
    key: usize,
) -> (NativeList<baremetal_metal::metal::Metal>, std::rc::Rc<<baremetal_metal::metal::Metal as ResourceBackend>::Texture>, (Vec<u32>, Vec<u32>)) {
    const W: usize = SAMPLED;
    let v = |x: f32, y: f32| [x, y, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0];
    pool.write(0x20000, &[v(-0.5, -0.5), v(0.5, -0.5), v(0.0, 0.5)]);
    let attrs = [
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
        VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
    ];
    let pso = t
        .host
        .render_pipeline(&RenderPipelineDesc {
            vs: &super::fixture("tri_vs"),
            ps: Some(&super::fixture("tri_ps")),
            vs_layout: None,
            ps_layout: None,
            attributes: &attrs,
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
            color: &[Format::Rgba8Unorm],
            depth: None,
            depth_test: None,
            cull: Cull::None,
            ..Default::default()
        })
        .unwrap();
    let mut rt = TextureDesc::d2(Format::Rgba8Unorm, W, W);
    rt.render_target = true;
    let color = t.host.texture(&rt).unwrap();
    let (views, smp) = (vec![0u32; 8], vec![0u32; 4]);
    let (vstart, sstart) = (views.as_ptr() as u64, smp.as_ptr() as u64);
    let vheap = t.host.heap(HeapKind::Resource, vstart, 1).unwrap();
    let sheap = t.host.heap(HeapKind::Sampler, sstart, 1).unwrap();
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), key as _, &srv, vstart);
    let mut sw = [0u32; 27];
    (sw[1], sw[2], sw[6], sw[7], sw[8]) = (1, 1, 3, 3, 3);
    crate::descriptor::create_sampler_x(std::ptr::null_mut(), &sw, sstart);
    assert!(t.host.mirror(sstart).unwrap());

    let mut l = NativeList::default();
    l.set_render_targets(std::slice::from_ref(&color), None);
    l.clear_render_target(&color, [0.0, 0.0, 1.0, 1.0]);
    l.set_graphics_pipeline(&pso, Topology::Triangles);
    l.set_heaps(Some(&vheap), Some(&sheap));
    l.set_graphics_root_constants(0, &[0.5f32.to_bits(), 0, 0, 0]);
    l.set_graphics_root_table(1, &vheap, 0);
    l.set_graphics_root_table(2, &sheap, 0);
    l.set_vertex_buffer(0, pool.va(0x20000));
    l.draw_instanced(3, 1, 0, 0).unwrap();
    (l, color, (views, smp))
}

/// Over the texture budget, a draw samples a texture given up before through an entry the title
/// stored with plain stores in the table it binds: the texture is made again for that draw, in
/// that submission (it sampled transparent black, the entry cleared, until the next one).
#[test]
fn a_texture_given_up_is_back_for_the_draw_whose_table_names_it() {
    let Some((mut t, pool)) = budget_title() else { return };
    let gone = budget_texture(&mut t, &pool, 0, 0, 0x66);
    t.set_texture_budget(1);
    t.keep_to_budget();
    assert!(!t.host.knows(gone));
    assert_eq!(draw_sampling(&mut t, &pool, gone, 1), [0x66, 0, 0, 0x66]);
    assert!(t.host.knows(gone));
}

/// Over the texture budget, a texture no entry the host mirrored shows, which the table of a draw
/// in the submission names through a record the title stored with plain stores, is not given up
/// at that submission's sync, under the draw.
#[test]
fn a_texture_the_submission_names_is_not_given_up_under_its_draw() {
    let Some((mut t, pool)) = budget_title() else { return };
    let live = budget_texture(&mut t, &pool, 0, 0, 0x66);
    t.set_texture_budget(1);
    assert_eq!(draw_sampling(&mut t, &pool, live, 2), [0x66, 0, 0, 0x66]);
    assert!(t.host.knows(live));
}

/// Names a submission's tables read stay out of the budget's reach until that submission is with
/// its queue, even when another submission's sync comes in between (`glue::submit` lets the title
/// lock go between the two).
#[test]
fn a_texture_named_by_a_submission_in_flight_is_not_given_up_by_another() {
    let Some((mut t, pool)) = budget_title() else { return };
    let named = budget_texture(&mut t, &pool, 0, 0, 0x66);
    let idle = budget_texture(&mut t, &pool, 0x4000, 0, 0x77);
    t.set_texture_budget(1);
    let (a, _color, records) = sampling_list(&mut t, &pool, named);
    let first = t.keep_named(std::iter::once(&a));
    assert!(first.contains(&named));
    // Another queue's submission, with nothing bound, synced in between.
    let b = NativeList::<baremetal_metal::metal::Metal>::default();
    let second = t.keep_named(std::iter::once(&b));
    let _ = t.sync_jobs();
    assert!(!t.host.knows(idle), "over budget: the idle one goes");
    assert!(t.host.knows(named), "the first submission still names it");
    t.let_named_go(second);
    for _ in 0..crate::native::textures::RECHECK {
        t.keep_to_budget();
    }
    assert!(t.host.knows(named), "still in flight");
    t.let_named_go(first);
    for _ in 0..crate::native::textures::RECHECK {
        t.keep_to_budget();
    }
    assert!(!t.host.knows(named), "given up once nothing in flight names it");
    drop((a, records));
}

/// The budget counts a copy by its size in title memory, once per title texture: views of one
/// object, in other formats or of other mips, name the object, and share its one host texture.
#[test]
fn views_of_one_texture_share_one_copy_counted_once() {
    use crate::descriptor::View;
    let Some((mut t, pool)) = budget_title() else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 6, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    t.texture_created(key, info.clone());
    // Two views of it: RGBA8 UNORM, all mips; RGBA8 UNORM sRGB (29), mip 2 only.
    let heap = crate::descriptor::test_heap(false, 4);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[2], srv[5]) = (28, 4, 0x1688, u32::MAX);
    crate::descriptor::create_srv(std::ptr::null(), res, &srv, start);
    (srv[0], srv[4], srv[5]) = (29, 2, 1);
    crate::descriptor::create_srv(std::ptr::null(), res, &srv, start + 32);
    for handle in [start, start + 32] {
        let Some(View::Shader(r, _)) = crate::descriptor::view(handle) else { panic!("a view") };
        assert_eq!(r, key, "the view names the object");
        assert!(t.realize(r));
    }
    let a = t.texture_of(key).unwrap();
    assert!(std::rc::Rc::ptr_eq(&a, &t.texture_of(key).unwrap()), "one host texture");
    assert_eq!(t.budget.live, t.textures[&key].host_bytes, "counted once, all mips");
}

/// Views of memory the title placed itself are keyed by address and resource description, not
/// by the view's own description: views of one placed texture share one copy.
#[test]
fn placed_views_of_one_description_share_one_key() {
    use crate::native::textures::placed_key;
    let res = crate::resource::test_texture_at(0x10_0000_0000, (32, 32), 6, 28, Swizzle::SW_64KB_S.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    let key = placed_key(0x10_0000_0000, &words);
    // The key reads no view description at all; padding words do not change it either.
    let mut padded = words;
    (padded[1], padded[13]) = (0xdead, 0xbeef);
    assert_eq!(placed_key(0x10_0000_0000, &padded), key);
    let mut other = words;
    other[8] = 29; // another format
    assert_ne!(placed_key(0x10_0000_0000, &other), key, "another description: another copy");
    assert_ne!(placed_key(0x10_0001_0000, &words), key, "another address: another copy");
}

/// Copies are counted, and held, once per title texture, not once per byte of title memory: two
/// objects over the same memory (aliasing placed resources) and a placed description starting
/// inside another's memory each get a host texture of their own, so the copies add up to more
/// than the title memory under them. The trace's distinct figure counts that memory once.
#[test]
fn textures_over_one_memory_each_hold_a_copy_of_their_own() {
    use crate::native::textures::{distinct_bytes, placed_key};
    let Some((mut t, pool)) = budget_title() else { return };
    let a = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::LINEAR.0, 0);
    let b = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 71, Swizzle::LINEAR.0, 0);
    let (ia, ib) = (crate::resource::texture_info(a).unwrap(), crate::resource::texture_info(b).unwrap());
    // A description the title places at 4 KiB into the same memory (no object; a view names it).
    let c = crate::resource::test_texture_at(pool.va(0x1000), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(c).unwrap();
    let ic = crate::resource::placed_info(pool.va(0x1000), &words).unwrap();
    let kc = placed_key(pool.va(0x1000), &words);
    t.texture_placed(pool.va(0x1000), kc, 9141, 0x1000);
    for (key, info) in [(a as usize, ia.clone()), (b as usize, ib.clone()), (kc, ic.clone())] {
        t.texture_created(key, info);
        assert!(t.realize(key));
    }
    let (ta, tb, tc) = (t.texture_of(a as usize).unwrap(), t.texture_of(b as usize).unwrap(), t.texture_of(kc).unwrap());
    assert!(!std::rc::Rc::ptr_eq(&ta, &tb) && !std::rc::Rc::ptr_eq(&ta, &tc), "three host textures");
    let counted = t.textures[&(a as usize)].host_bytes
        + t.textures[&(b as usize)].host_bytes
        + t.textures[&kc].host_bytes;
    assert_eq!(t.budget.live, counted);
    let under = distinct_bytes(vec![(ia.memory as usize, ia.size), (ib.memory as usize, ib.size), (ic.memory as usize, ic.size)]);
    assert_eq!(under, ia.size as u64, "all three lie in the first one's 16 KiB");
    assert!(counted > under);
    assert_eq!(t.memory_under_copies(), (under, 0), "what the trace logs");
    // The same pool pages mapped at a second title address: an identical texture there shares
    // the first host texture (until either address is remapped), and counts once.
    let info = PoolInfo { id: 9141, base: pool.mem.primary as usize, len: pool.mem.len, memory_entry: None };
    t.host.memory().mapped(pool.mem.primary as usize, pool.mem.len, &info, 0);
    let d = crate::resource::test_texture_at(pool.mem.primary as u64, (64, 64), 1, 28, Swizzle::LINEAR.0, 0);
    let id = crate::resource::texture_info(d).unwrap();
    t.texture_created(d as usize, id.clone());
    assert!(t.realize(d as usize));
    assert_eq!(t.budget.live, counted, "VA alias over same pool offset shares one host texture");
    assert_eq!(t.memory_under_copies(), (under, 0), "one memory at two addresses");
}

/// A copy over memory in no title pool is logged as outside them.
#[test]
fn a_copy_outside_the_titles_pools_is_logged_so() {
    let Some((mut t, _pool)) = budget_title() else { return };
    let own = vec![0u8; 16 * 16 * 4];
    let res = crate::resource::test_texture_at(own.as_ptr() as u64, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    t.texture_created(res as usize, info.clone());
    assert!(t.realize(res as usize));
    assert_eq!(t.memory_under_copies(), (info.size as u64, info.size as u64));
}

/// The trace's distinct title memory under copies: each byte once, gaps not counted.
#[test]
fn distinct_bytes_counts_overlaps_once() {
    use crate::native::textures::distinct_bytes;
    assert_eq!(distinct_bytes(vec![]), 0);
    assert_eq!(distinct_bytes(vec![(0, 100), (0, 100)]), 100);
    assert_eq!(distinct_bytes(vec![(50, 100), (0, 100)]), 150);
    assert_eq!(distinct_bytes(vec![(0, 100), (10, 20), (200, 10)]), 110);
    assert_eq!(distinct_bytes(vec![(0, 100), (100, 1)]), 101);
}

/// A 16x16 (`size`) RGBA8 texture the title places at `at` in the budget pool (no object; a view
/// names it), filled with `byte` and made.
fn budget_placed(t: &mut Title<baremetal_metal::metal::Metal>, pool: &Pool, at: usize, size: u32, byte: u8) -> usize {
    let res = crate::resource::test_texture_at(pool.va(at), (size.into(), size), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    let info = crate::resource::placed_info(pool.va(at), &words).unwrap();
    pool.write(at, &vec![byte; info.size]);
    let key = crate::native::textures::placed_key(pool.va(at), &words);
    t.texture_placed(pool.va(at), key, 9141, info.size);
    t.texture_created(key, info);
    assert!(t.realize(key));
    key
}

/// A title texture laid out exactly as a live copy over the same memory (here a placed view of
/// an object's memory in the object's description) uses that copy's texture, counted once; one
/// in another host format gets its own. A GPU write through the sharing key makes the shared
/// copy the GPU's.
#[test]
fn an_identical_texture_over_the_same_memory_shares_its_copy() {
    let Some((mut t, pool)) = budget_title() else { return };
    let object = budget_texture(&mut t, &pool, 0, 0, 0x11);
    let size = t.budget.live;
    let placed = budget_placed(&mut t, &pool, 0, 16, 0x11);
    let own = t.texture_of(object).unwrap();
    assert!(std::rc::Rc::ptr_eq(&own, &t.texture_of(placed).unwrap()), "one texture");
    assert!(std::rc::Rc::ptr_eq(&own, &t.host.texture_at(placed).expect("registered")));
    assert_eq!(t.budget.live, size, "counted once");
    // B8G8R8A8 (87) over the same bytes: another host format, its own copy.
    let res = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 87, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    t.texture_created(res as usize, info);
    assert!(t.realize(res as usize));
    assert!(!std::rc::Rc::ptr_eq(&own, &t.texture_of(res as usize).unwrap()));
    assert_eq!(t.budget.live, 2 * size);
    // Uploaded once; a GPU write through the placed key keeps the object's copy from memory.
    t.sync_textures();
    assert_eq!(t.uploads_of(object), 1);
    t.gpu_written(placed);
    pool.write(0, &[0x22u8; 64]);
    t.sync_textures();
    assert_eq!(t.uploads_of(object), 1, "the GPU's now");
}

/// When the copy a texture shared goes with its title texture, the texture that shared it takes the
/// copy over: still registered, the same texture, not uploaded again, counted once; a draw reads it.
#[test]
fn a_texture_sharing_a_released_copy_takes_it_over() {
    let Some((mut t, pool)) = budget_title() else { return };
    let object = budget_texture(&mut t, &pool, 0, 0, 0x66);
    let size = t.budget.live;
    let placed = budget_placed(&mut t, &pool, 0, 16, 0x66);
    let copy = t.texture_of(object).unwrap();
    t.sync_textures();
    assert_eq!(t.uploads_of(placed), 1);
    t.host.release_resource(object);
    t.texture_released(object);
    assert!(t.host.knows(placed) && !t.host.is_evicted(placed));
    assert!(std::rc::Rc::ptr_eq(&copy, &t.texture_of(placed).unwrap()), "the same texture");
    assert_eq!(t.budget.live, size);
    t.sync_textures();
    assert_eq!(t.uploads_of(placed), 1, "not uploaded again");
    assert_eq!(draw_sampling(&mut t, &pool, placed, 3), [0x66, 0, 0, 0x66]);
}

/// A sync checks a bounded share of the covered copies, round-robin: thousands of them are not
/// all read again at every submission, and every one is checked within a sweep.
#[test]
fn a_sync_checks_covered_copies_a_share_at_a_time() {
    let Some((mut t, _pool)) = budget_title() else { return };
    // Keys with no copy any more: a check drops them from the set.
    t.covered.extend((1..=1000).map(|k| (k, 0)));
    t.give_up_covered();
    assert_eq!(t.covered.len(), 1000 - crate::native::textures::COVERED_CHECKS, "one share checked");
    t.give_up_covered();
    assert!(t.covered.is_empty(), "the rest at the next sync");
}

/// Has the one entry of a host heap over `views` show title texture `key` (a mirrored view).
fn show(t: &mut Title<baremetal_metal::metal::Metal>, views: &[u32], key: usize) {
    let at = views.as_ptr() as u64;
    if t.host.heap_at(at).is_none() {
        t.host.heap(HeapKind::Resource, at, 1).unwrap();
    }
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), key as _, &srv, at);
    assert!(t.host.mirror(at).unwrap());
}

/// A placed copy another placement covers at another start is given up at the next sync once
/// nothing uses it; one a heap entry still shows stays until the title writes another record over
/// that entry (work in flight may read it through the entry). One named again comes back for its
/// draw, with its texels. One not overlapped stays, as does one that holds what title memory does
/// not (GPU-written). A view of a copy given up, written again at its own address, is not a new
/// placement and covers nothing.
#[test]
fn a_placed_copy_another_placement_covers_is_given_up_once_unused() {
    let Some((mut t, pool)) = budget_title() else { return };
    t.covered_clear = false; // Preserve this regression's upstream wait semantics.
    let old = budget_placed(&mut t, &pool, 0, 32, 0x44);
    let shown = budget_placed(&mut t, &pool, 0x4000, 32, 0x33);
    let old_weak = std::rc::Rc::downgrade(&t.host.texture_at(old).unwrap());
    let shown_weak = std::rc::Rc::downgrade(&t.host.texture_at(shown).unwrap());
    let apart = budget_placed(&mut t, &pool, 0x8000, 16, 0x55);
    let written = budget_placed(&mut t, &pool, 0xA000, 32, 0x77);
    t.gpu_written(written);
    let views = vec![0u32; 8];
    show(&mut t, &views, shown);
    let new = budget_placed(&mut t, &pool, 0x800, 16, 0x44);
    let _ = budget_placed(&mut t, &pool, 0x4800, 16, 0x33);
    let _ = budget_placed(&mut t, &pool, 0xA800, 16, 0x77);
    assert!(t.host.knows(old), "not at the placement itself");
    let _ = t.sync_jobs();
    assert!(!t.host.knows(old) && t.host.is_evicted(old), "covered and unused: given up");
    assert!(old_weak.upgrade().is_none());
    assert!(t.host.knows(shown), "an entry still shows it");
    assert!(t.host.knows(new) && t.host.knows(apart));
    assert!(t.host.knows(written), "the GPU's copy stays");
    assert!(!t.covered.contains_key(&written), "and is not even marked");
    show(&mut t, &views, apart);
    let _ = t.sync_jobs();
    assert!(!t.host.knows(shown), "given up once its entry shows another");
    assert!(!t.host.texture_in_use(shown));
    assert!(shown_weak.upgrade().is_none(), "the covered host copy is released");
    // The old view written again: back, and the new one stays.
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    let info = crate::resource::placed_info(pool.va(0), &words).unwrap();
    t.texture_placed(pool.va(0), old, 9141, info.size);
    let _ = t.sync_jobs();
    assert!(t.host.knows(new), "a copy coming back covers nothing anew");
    assert_eq!(draw_sampling(&mut t, &pool, old, 4), [0x44, 0, 0, 0x44]);
    drop(views);
}

/// `BAREMETAL_TEXTURE_DROP_TOP_MIP` makes a large sampled texture without its top level, and a GPU
/// encoder's result copied into that level (`CopyTextureRegion` of RGBA32_UINT into BC7, the
/// title's compressors write level 0 only) went nowhere. Remake the texture with every level
/// so the copy arrives.
#[test]
fn an_encoder_copy_into_a_level_left_off_gives_the_texture_every_level() {
    use super::super::textures::force_drop_top_mip;
    let _drop = force_drop_top_mip();
    let Some(pool) = pool(9330, 192) else { return };
    // DXGI 3 (R32G32B32A32_UINT) 256x256 for unordered access; DXGI 98 (BC7) 1024x1024, two levels.
    let src = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 3, Swizzle::LINEAR.0, 4);
    let dst = crate::resource::test_texture_at(pool.va(0x10_0000), (1024, 1024), 2, 98, Swizzle::LINEAR.0, 0);
    let blocks: Vec<u8> = (0..256 * 256 * 16u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
    with_title(|t| {
        assert!(t.realize(src as usize) && t.realize(dst as usize));
        assert_eq!(t.host.dropped_count(dst as usize), 1, "made without its top level");
        t.sync_textures();
        let tex = t.texture_of(src as usize).unwrap();
        t.host.backend.upload_texture(&tex, 0, 0, &blocks, 256 * 16, 0);
        t.gpu_written(src as usize);
    });
    let list = crate::list::test_list(false, std::ptr::null());
    slot::<CopyRegion>(list, 0x80)(list, &crate::list::CopyLocation::whole(dst), 0, 0, 0, &crate::list::CopyLocation::whole(src), std::ptr::null());
    run_title_list(list);
    let copied = with_title(|t| {
        let dropped = t.host.dropped_count(dst as usize);
        let tex = t.texture_of(dst as usize).unwrap();
        let mut out = vec![0u8; 256 * 256 * 16];
        t.host.backend.read_texture(&tex, 0, 0, &mut out, 256 * 16, 0);
        (dropped, out == blocks)
    });
    glue::resource_released(src);
    glue::resource_released(dst);
    let Some((dropped, arrived)) = copied else { return };
    assert_eq!(dropped, 0, "every level now");
    assert!(arrived, "the encoder's blocks are in level 0");
}

fn setup_placed_compressed_view(
    t: &mut Title<baremetal_metal::metal::Metal>,
    pool: &Pool,
    blocks: &[u8],
) -> (This, usize, usize) {
    // DXGI 3 4x4 for unordered access, and a description of DXGI 98 (BC7) 16x16 at the same memory.
    let object = crate::resource::test_texture_at(pool.va(0), (4, 4), 1, 3, Swizzle::LINEAR.0, 4);
    let object_info = crate::resource::texture_info(object).unwrap();
    let bc7 = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 98, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(bc7).unwrap();
    let bc7_info = crate::resource::placed_info(pool.va(0), &words).unwrap();
    glue::resource_released(bc7);

    let obj_key = object as usize;
    t.texture_created(obj_key, object_info);
    assert!(t.realize(obj_key));
    t.sync_textures();
    let obj_tex = t.texture_of(obj_key).unwrap();
    t.host.backend.upload_texture(&obj_tex, 0, 0, blocks, 64, 0);
    t.gpu_written(obj_key);

    let key = crate::native::textures::placed_key(pool.va(0), &words);
    t.placed_view(pool.va(0), key, 9141, bc7_info, true);
    (object, obj_key, key)
}

fn submit_and_wait_isolated(t: &mut Title<baremetal_metal::metal::Metal>, fence_value: u64) {
    t.ensure_queue(0).unwrap();
    t.submit(0, vec![(NativeList::default(), vec![])]);
    t.signal_queue(0, 1, 0, fence_value);
    let start = std::time::Instant::now();
    while !t.try_wait(1, 0, fence_value) {
        assert!(start.elapsed().as_secs() < 10, "the alias copy submission did not complete");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// `BAREMETAL_PLACED_SHARE=1`: a placed BC7 view over the memory of an RGBA32_UINT texture the GPU
/// writes (one texel a block) cannot share its host texture (Metal views no block-compressed
/// texture in another format), so the object's texture is copied into the view's after the
/// submissions that write it, and title memory (which never gets the GPU's result) is not
/// uploaded over it again.
#[test]
fn a_placed_compressed_view_over_plain_texels_the_gpu_writes_gets_them_copied() {
    use super::super::textures::switch;
    let _share = switch::force(switch::SHARE);
    let Some((mut t, pool)) = budget_title() else { return };
    let blocks: Vec<u8> = (0..256u32).map(|i| (i * 7 + 1) as u8).collect();
    let (object, obj_key, key) = setup_placed_compressed_view(&mut t, &pool, &blocks);

    assert!(t.alias_copies.get(&obj_key).is_some_and(|(v, _)| v.contains(&key)), "a copy pair");
    assert!(!std::rc::Rc::ptr_eq(&t.texture_of(key).unwrap(), &t.texture_of(obj_key).unwrap()), "no shared texture");

    submit_and_wait_isolated(&mut t, 1);
    let read = |t: &mut Title<baremetal_metal::metal::Metal>| {
        let tex = t.texture_of(key).unwrap();
        let mut out = vec![0u8; 256];
        t.host.backend.read_texture(&tex, 0, 0, &mut out, 64, 256);
        out
    };
    assert_eq!(read(&mut t), blocks, "the GPU's texels in the view");

    // Title memory changes under the view: it holds the GPU's texels still.
    pool.write(0, &[0x5au8; 256]);
    submit_and_wait_isolated(&mut t, 2);
    assert_eq!(read(&mut t), blocks, "not filled from title memory again");

    t.host.release_resource(key);
    t.texture_released(key);
    assert!(!t.alias_copies.contains_key(&obj_key), "the pair goes with the view");
    glue::resource_released(object);
}

#[test]
fn placed_compressed_view_copy_keeps_its_own_sync_serial_and_expires_past_alias_due() {
    use super::super::textures::switch;
    let _share = switch::force(switch::SHARE);
    let blocks: Vec<u8> = (0..256u32).map(|i| (i * 7 + 1) as u8).collect();

    // (a) Advancing global `TITLE`'s `sync_serial` must not expire an isolated `Title`'s copy.
    let Some((mut t1, pool1)) = budget_title() else { return };
    let serial_before = t1.sync_serial;
    let (object1, obj_key1, key1) = setup_placed_compressed_view(&mut t1, &pool1, &blocks);
    let (_, due1) = t1.alias_copies[&obj_key1];
    assert_eq!(due1, serial_before + 3);

    with_title(|global| {
        for _ in 0..10 {
            global.sync_dirty();
        }
    });

    submit_and_wait_isolated(&mut t1, 1);
    let mut out1 = vec![0u8; 256];
    let tex1 = t1.texture_of(key1).unwrap();
    t1.host.backend.read_texture(&tex1, 0, 0, &mut out1, 64, 256);
    assert_eq!(out1, blocks, "isolated Title copy must survive global sync_serial advances");
    t1.host.release_resource(key1);
    t1.texture_released(key1);
    glue::resource_released(object1);

    // (b) Advancing the isolated `Title`'s own `sync_serial` past `ALIAS_DUE` expires `alias_copy_list`.
    let Some((mut t2, pool2)) = budget_title() else { return };
    let serial2 = t2.sync_serial;
    let (object2, obj_key2, key2) = setup_placed_compressed_view(&mut t2, &pool2, &blocks);
    let (_, due2) = t2.alias_copies[&obj_key2];
    assert_eq!(due2, serial2 + 3);

    for _ in 0..3 {
        t2.sync_dirty();
    }
    assert_eq!(t2.sync_serial, due2);
    assert!(t2.alias_copy_list().is_some(), "copy remains due up through ALIAS_DUE syncs");

    t2.sync_dirty();
    assert_eq!(t2.sync_serial, due2 + 1);
    assert!(t2.alias_copy_list().is_none(), "copy expires once sync_serial passes ALIAS_DUE");

    submit_and_wait_isolated(&mut t2, 1);
    let mut out2 = vec![0u8; 256];
    let tex2 = t2.texture_of(key2).unwrap();
    t2.host.backend.read_texture(&tex2, 0, 0, &mut out2, 64, 256);
    assert!(out2.iter().all(|&b| b == 0), "expired copy leaves placed view zeroed");
    t2.host.release_resource(key2);
    t2.texture_released(key2);
    glue::resource_released(object2);
}

/// The bindless draw-source scan asks `entry_texture` of every shader-resource view a heap-indexed
/// draw's words name, a few hundred a world frame (#345). It answers as `texture_info` does, and
/// builds a description's console layout once, not at each question (about 80 us each under
/// Rosetta, 27 ms a world frame).
#[test]
fn entry_texture_of_a_shader_view_builds_its_layout_once() {
    use crate::descriptor::View;
    let Some((t, pool)) = budget_title() else { return };
    let views = vec![0u32; 2 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 2).unwrap();
    let texture = crate::resource::test_texture_at(pool.va(0), (512, 256), 10, 28, Swizzle::SW_64KB_D.0, 0);
    let buffer = crate::resource::test_buffer_at(pool.va(0x8000), 256);
    crate::descriptor::record(at, View::Shader(texture as usize, None));
    crate::descriptor::record(at + 32, View::Shader(buffer as usize, None));
    assert_eq!(t.host.entry_texture(&heap, 0), Some((texture as usize, None)), "a texture");
    assert_eq!(t.host.entry_texture(&heap, 1), None, "a buffer");
    let built = crate::resource::LAYOUTS_BUILT.with(std::cell::Cell::get);
    for _ in 0..8 {
        assert_eq!(t.host.entry_texture(&heap, 0), Some((texture as usize, None)));
    }
    assert_eq!(crate::resource::LAYOUTS_BUILT.with(std::cell::Cell::get) - built, 0, "no layout built again");
    for res in [texture, buffer] {
        glue::resource_released(res);
    }
    drop(views);
}

/// The bindless draw-source scan reads each bound table's records, about 85k a world frame (#345).
/// It decodes a table's records under one lock of the view table, not a lock (and a copy of the
/// view) for each, and finds the same buffers and indices as the record-by-record reading it
/// replaced: constant buffers (capped at 4 KiB), small parameter buffers at the fragment stage's
/// bounded table offsets, and nothing for an empty, foreign, stale or texture record.
#[test]
fn the_bake_scan_decodes_a_tables_records_under_one_lock() {
    use crate::descriptor::View;
    use crate::native::list::{Binding, NativeList, StageHeapAccess, StageHeapElem};
    use crate::native::textures::bake::HeapDrawScan;
    use baremetal_backend::resources::{
        Cull, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream,
    };
    use std::rc::Rc;

    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();
    let word_at = |bytes: &mut [u8], off: usize, w: u32| bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
    // 0: a 256-byte constant buffer naming 40 and 41.
    let mut cb = [0u8; 256];
    word_at(&mut cb, 0x10, 40);
    word_at(&mut cb, 0x20, 41);
    pool.write(0x10000, &cb);
    crate::descriptor::record(at, View::Constant(pool.va(0x10000), 256));
    // 1: empty. 2: a texture view (not a buffer, not a parameter offset).
    let texture = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    crate::descriptor::record(at + 2 * 32, View::Shader(texture as usize, None));
    // 3: a 288-byte parameter buffer at a bounded offset, naming 50.
    let mut sb = [0u8; 288];
    word_at(&mut sb, 0x11c, 50);
    pool.write(0x12000, &sb);
    let sb_key = at as usize ^ 0x3345;
    t.host.register_buffer(sb_key, pool.va(0x12000), 288);
    crate::descriptor::record(at + 3 * 32, View::Shader(sb_key, None));
    // 4: a constant buffer of no bytes at a bounded offset: nothing.
    crate::descriptor::record(at + 4 * 32, View::Constant(pool.va(0x13000), 0));
    // 5: a stale record (its resource released since).
    let gone = at as usize ^ 0x3346;
    t.host.register_buffer(gone, pool.va(0x14000), 64);
    crate::descriptor::record(at + 5 * 32, View::Shader(gone, None));
    crate::descriptor::forget(gone);
    // 6: bytes that are not a view record.
    // SAFETY: entry 6 of `views`, which this test owns.
    unsafe { ((at + 6 * 32) as *mut [u8; 12]).write(*b"abcdefghijkl") };
    // 7: a parameter buffer too large to scan, at a bounded offset.
    let big = at as usize ^ 0x3347;
    t.host.register_buffer(big, pool.va(0x15000), 4096);
    crate::descriptor::record(at + 7 * 32, View::Shader(big, None));
    // 8: a constant buffer larger than the 4 KiB scanned, naming 42 in its first bytes.
    let mut large = vec![0u8; 8192];
    word_at(&mut large, 0x40, 42);
    word_at(&mut large, 0x1400, 43);
    pool.write(0x18000, &large);
    crate::descriptor::record(at + 8 * 32, View::Constant(pool.va(0x18000), 8192));

    let attrs = [
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
        VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
    ];
    let pso = t
        .host
        .render_pipeline(&RenderPipelineDesc {
            vs: &super::fixture("tri_vs"),
            ps: Some(&super::fixture("tri_ps")),
            attributes: &attrs,
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
            color: &[Format::Rgba8Unorm],
            cull: Cull::None,
            ..Default::default()
        })
        .unwrap();
    let bounded = [3, 4, 7].map(|offset| StageHeapElem::Table { slot: 0, offset, writes: false }).to_vec();
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_graphics_root_table(0, &heap, 0);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(Some(Rc::new(Binding {
        name: "table_records_345".into(),
        ps_heap_access: Some(StageHeapAccess {
            unbounded: true,
            unbounded_writes: false,
            unbounded_textures: true,
            unbounded_buffers: true,
            bounded,
        }),
        ..Default::default()
    })));
    list.draw_instanced(3, 1, 0, 0).unwrap();
    list.may_bake = true;

    // The reading it replaced: each record read with its mirror status, decoded on its own, and
    // a parameter buffer's record read and decoded again.
    let mut old = Vec::new();
    for e in 0..16 {
        let (rec, _) = t.host.entry_mirror_status(&heap, e, None);
        if &rec[..4] != b"vVIE" {
            continue;
        }
        if let Some(View::Constant(a, n)) = crate::descriptor::view_record(rec)
            && a != 0
            && n != 0
        {
            old.push((a, (n as usize).min(4096)));
        } else if [3, 4, 7].contains(&e)
            && let Some((a, n)) = t.host.entry_buffer(&heap, e)
            && n <= 512
        {
            old.push((a, n as usize));
        }
    }
    old.sort_unstable();

    let mut scan = HeapDrawScan::new(t.host.memory());
    let locks = crate::descriptor::VIEW_LOCKS.with(std::cell::Cell::get);
    scan.visit_native_list(&t, &list);
    let locks = crate::descriptor::VIEW_LOCKS.with(std::cell::Cell::get) - locks;
    let (indices, buffers) = scan.found();
    assert_eq!(buffers, [(pool.va(0x10000), 256), (pool.va(0x12000), 288), (pool.va(0x18000), 4096)]);
    assert_eq!(buffers, old, "the same buffers as record by record");
    assert_eq!(indices, [40, 41, 42, 50]);
    assert_eq!(locks, 1, "one lock of the view table for the table's 16 records");
    let (prepared_indices, prepared_buffers) =
        crate::native::packet_prep::bake::test_scan(&mut t, &list, 1_000);
    assert_eq!(prepared_indices, indices);
    assert_eq!(prepared_buffers, buffers);
    t.host.release_resource(sb_key);
    let (after_release, _) = crate::native::packet_prep::bake::test_scan(&mut t, &list, 1);
    assert_eq!(after_release, [40, 41, 42]);
    let refreshed = crate::native::packet_prep::bake::test_write_between_bake_capture_and_apply(
        &mut t, list, || pool.write(0x10010, &43u32.to_le_bytes()),
    );
    assert_eq!(refreshed, [41, 42, 43], "locked retry reads the new candidate");

    glue::resource_released(texture);
    for key in [sb_key, big] {
        crate::descriptor::forget(key);
    }
    drop(views);
}

/// `BAREMETAL_BAKE_SOURCES=1`: a draw that takes views from the heap at indices in its constants
/// names a placed copy covered-clear gave up (its entry null): before the draw it is made again,
/// its entry shows it, and it is kept from being given up again while such draws name it.
#[test]
fn a_heap_indexed_draw_gets_back_a_covered_texture_its_constants_name() {
    use crate::native::list::Root;
    let Some((mut t, pool)) = budget_title() else { return };
    let key = budget_placed(&mut t, &pool, 0, 32, 0x44);
    let info = t.info_of(key).unwrap().clone();
    let views = vec![0u32; 32];
    let at = views.as_ptr() as u64;
    t.host.heap(HeapKind::Resource, at, 2).unwrap();
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, at), key);
    assert!(t.host.mirror(at).unwrap());
    let (heap, _) = t.host.heap_at(at).unwrap();
    assert_eq!(heap.shows_at(0), Some(key));
    // Given up as covered-clear does: entries null, the description pending.
    t.host.cover_texture(key);
    t.texture_released(key);
    t.pending.insert(key, info);
    assert_eq!(heap.shows_at(0), None);
    // Constants name index 0 (and words that name nothing: out of the heap, an empty entry).
    let root: Vec<Option<Root<baremetal_metal::metal::Metal>>> = vec![Some(Root::Constants(vec![0, 1, 70_000, 0x3f80_0000]))];
    let indices = crate::native::textures::bake::candidates(&root, heap.count, |_, _| false);
    assert_eq!(indices, [0, 1]);
    let found = t.heap_draw_sources(&heap, &indices, "test");
    assert_eq!((found.textures, found.null, found.made, found.still_null), (1, 1, 1, 0));
    assert_eq!(heap.shows_at(0), Some(key), "shown again");
    assert!(t.host.texture_at(key).is_some() && !t.host.is_covered(key));
    assert!(t.heap_read_lately(key));
    // Marked covered again, it is not given up while such draws name it.
    t.covered.insert(key, 1);
    // Protected as heap-read, it is skipped by give_up_covered whatever the lists name, so it
    // does not need the names path (it used to send every submission down it).
    assert!(!t.covered_needs_names(), "a heap-read covered copy needs no names");
    let _ = t.sync_jobs();
    assert!(t.host.texture_at(key).is_some(), "kept");
    let again = t.heap_draw_sources(&heap, &indices, "test");
    assert_eq!((again.textures, again.null), (1, 0));
    // Once its heap-read stamp is older than HEAP_READ_KEEP submissions, it may be given up
    // again, and the names are wanted for it.
    t.sync_serial += super::super::textures::HEAP_READ_KEEP + 2;
    assert!(t.covered_needs_names(), "an unprotected covered copy needs the names");
    drop(views);
}

/// `BAREMETAL_ENSURE_MEMO=1`: an entry the full pass left shown and uploaded is answered from
/// its memo; a rewritten record, a texture registered again at its key, or 16 submissions send it
/// through the full pass again, which ends with it shown.
#[test]
fn the_ensure_memo_answers_an_unchanged_entry_and_gives_way_to_each_change() {
    let Some((mut t, pool)) = budget_title() else { return };
    let key = budget_placed(&mut t, &pool, 0, 32, 0x44);
    let views = vec![0u32; 16];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 2).unwrap();
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, at), key);
    assert!(t.host.mirror(at).unwrap());
    t.sync_textures();
    assert_eq!(t.uploads_of(key), 1);
    let hits = |t: &mut Title<baremetal_metal::metal::Metal>| t.ensure_sources_in(&heap, &[0], "test", 1, crate::native::textures::bake::Work::Draws, Some(false)).memo_hits;
    assert_eq!(hits(&mut t), 0, "the first pass is a full one");
    assert_eq!(hits(&mut t), 1, "the second is answered by the memo");
    let entry = t.host.entry_record(&heap, 0);
    // The same view of the first mip only: another record, the same texture.
    let mut view = [0u32; 16];
    (view[0], view[1], view[5], view[7]) = (words[8], 4, 1, 1);
    (view[10], view[11]) = (pool.va(0) as u32, (pool.va(0) >> 32) as u32);
    crate::descriptor::create_placed_srv(std::ptr::null(), &words, &view, at);
    assert_ne!(t.host.entry_record(&heap, 0), entry, "a new record at the entry");
    assert_eq!(hits(&mut t), 0, "a rewritten record");
    assert_eq!(heap.shows_at(0), Some(key));
    assert_eq!(hits(&mut t), 1);
    let replacement = t.host.texture(&t.info_of(key).unwrap().desc().unwrap()).unwrap();
    t.host.register_texture(key, &replacement);
    assert_eq!(hits(&mut t), 0, "the texture registered again");
    assert_eq!(heap.shows_at(0), Some(key));
    assert_eq!(t.host.entry_mirror_status(&heap, 0, Some(key)).1, "mir=ok");
    assert_eq!(hits(&mut t), 1);
    // Epoch-based invalidation: advancing sync_serial does not cause periodic refresh churn.
    t.sync_serial += 16;
    assert_eq!(hits(&mut t), 1, "unchanged across 16 submissions: no periodic churn");
    t.sync_serial += 100;
    assert_eq!(hits(&mut t), 1, "unchanged across 100 more submissions");
    // Evicting the texture bumps resources_epoch and invalidates the inline memo immediately.
    let info = t.info_of(key).unwrap().clone();
    t.host.evict_texture(key);
    t.texture_released(key);
    t.pending.insert(key, info);
    assert_eq!(hits(&mut t), 0, "evicted texture invalidates memo and is revived");
    assert_eq!(heap.shows_at(0), Some(key));
    assert!(t.heap_read_lately(key));
    drop(views);
}

/// `BAREMETAL_BAKE_HELD_ONCE=1`: a held segment already scanned is not read again, and its
/// indices are still found.
#[test]
fn a_held_segment_is_scanned_once_and_its_indices_found_again() {
    use super::super::textures::bake::{HeapDrawScan, HeldHashMode};
    use crate::native::list::{Binding, NativeList, View as ListView};
    use crate::hold::Item;
    use baremetal_backend::resources::{Cull, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream};
    use std::rc::Rc;

    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 16];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 8).unwrap();
    let mut cb = [0u8; 16];
    cb[..4].copy_from_slice(&3u32.to_le_bytes());
    pool.write(0xc000, &cb);
    let attrs = [
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
        VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
    ];
    let pso = t
        .host
        .render_pipeline(&RenderPipelineDesc {
            vs: &super::fixture("tri_vs"),
            ps: Some(&super::fixture("tri_ps")),
            attributes: &attrs,
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
            color: &[Format::Rgba8Unorm],
            cull: Cull::None,
            ..Default::default()
        })
        .unwrap();
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(Some(Rc::new(Binding {
        name: "held_once".into(),
        heap: true,
        views: vec![(0, ListView::Cbv)],
        ..Default::default()
    })));
    list.set_graphics_root_view(0, pool.va(0xc000));
    list.draw_instanced(3, 1, 0, 0).unwrap();
    t.held.push(1, Item::Segment(Rc::new(list), Vec::new()));
    let scan_once = |t: &mut Title<baremetal_metal::metal::Metal>| {
        let mut scan = HeapDrawScan::new(t.host.memory());
        t.scan_held_in(&mut scan, Some(false), None, HeldHashMode::Legacy);
        scan.found().0
    };
    let scanned_at = |t: &Title<baremetal_metal::metal::Metal>| t.held_scanned.values().map(|e| e.1).collect::<Vec<_>>();
    assert_eq!(scan_once(&mut t), [3]);
    let at_first = scanned_at(&t);
    t.sync_serial += 1;
    assert_eq!(scan_once(&mut t), [3], "the same indices");
    assert_eq!(scanned_at(&t), at_first, "not scanned again");
    t.sync_serial += 63;
    assert_eq!(scan_once(&mut t), [3]);
    assert_eq!(scanned_at(&t), at_first, "unchanged pool_gen and segment stays cached past 64 submissions");
    // An unrelated `pool_created` (empty change log) keeps the held-segment scan cached.
    let extra_info = PoolInfo { id: 9199, base: pool.mem.primary as usize, len: 4096, memory_entry: None };
    t.host.memory().pool_created(&extra_info);
    t.sync_serial += 1;
    assert_eq!(scan_once(&mut t), [3]);
    assert_eq!(scanned_at(&t), at_first, "unrelated pool_gen bump keeps held segment cached");
    // Remapping the pool range that backs the held CBV invalidates and rescans it.
    let cb_info = PoolInfo { id: 9200, base: pool.mem.primary as usize, len: 0x10000, memory_entry: None };
    t.host.memory().mapped(pool.va(0xc000) as usize, 0x10000, &cb_info, 0xc000);
    t.sync_serial += 1;
    assert_eq!(scan_once(&mut t), [3]);
    assert_ne!(scanned_at(&t), at_first, "overlapping pool remap invalidates held segment");
    // A rewrite of the constant buffer the segment reads is noticed: rescanned, new index found.
    let at_second = scanned_at(&t);
    t.sync_serial += 1;
    assert_eq!(scan_once(&mut t), [3]);
    assert_eq!(scanned_at(&t), at_second, "untouched: not scanned again");
    cb[..4].copy_from_slice(&5u32.to_le_bytes());
    pool.write(0xc000, &cb);
    t.sync_serial += 1;
    assert_eq!(scan_once(&mut t), [5], "the new index");
    assert_ne!(scanned_at(&t), at_second, "rewritten: scanned again");
    drop(views);
}

#[test]
fn held_wide_hash_revalidates_table_records_and_buffers() {
    use crate::hold::Item;
    use crate::native::host::mirror_tests::Recording;
    use crate::native::list::{Binding, View as ListView};
    use crate::native::memory::PoolTable;
    use crate::native::textures::bake::{HeapDrawScan, HeldHashMode};
    use std::{rc::Rc, sync::Arc};

    for mode in [HeldHashMode::Legacy, HeldHashMode::Wide, HeldHashMode::Verify] {
        let memory = Arc::new(PoolTable::default());
        let mut bytes = [0u32; 1024];
        bytes[1023] = 3;
        let data = bytes.as_mut_ptr();
        let va = 0x10000;
        let pool = PoolInfo { id: 1, base: data as usize, len: size_of_val(&bytes), memory_entry: None };
        memory.mapped(va, pool.len, &pool, 0);
        let mut t = Title::new(Recording::default(), memory.clone());
        let mut views = [0u32; 8 * 8];
        let records = views.as_mut_ptr();
        let heap = t.host.heap(HeapKind::Resource, records as u64, 8).unwrap();

        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_graphics_binding(Some(Rc::new(Binding {
            heap: true,
            views: vec![(1, ListView::Cbv)],
            ..Default::default()
        })));
        list.set_graphics_root_table(0, &heap, 0);
        list.set_graphics_root_view(1, va as u64);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        t.held.push(1, Item::Segment(Rc::new(list), Vec::new()));

        let scan = |t: &mut Title<Recording>| {
            t.sync_serial += 1;
            let mut scan = HeapDrawScan::new(memory.clone());
            t.scan_held_in(&mut scan, Some(false), None, mode);
            (scan.found().0, t.held_scanned.values().next().unwrap().1)
        };
        assert_eq!(scan(&mut t), (vec![3], 1));
        assert_eq!(scan(&mut t), (vec![3], 1), "unchanged: cache hit");
        // SAFETY: the array is still live, and the preceding scan has finished reading it.
        unsafe { data.add(1023).write(4) };
        assert_eq!(scan(&mut t), (vec![4], 3), "last dword changed");
        // SAFETY: the last record's generation is the third dword of its eight-dword slot.
        unsafe { records.add(7 * 8 + 2).write(1) };
        assert_eq!(scan(&mut t), (vec![4], 4), "a changed record invalidates the scan");
        assert_eq!(scan(&mut t), (vec![4], 4), "new dependencies are cached");
    }
}

/// `BAREMETAL_PLACED_SHARE=1`: a placed BC7 sRGB view over the memory of a BC7 object the GPU wrote
/// (an encoder's result copied in) shows the object's host texture, whichever came first; title
/// memory there never holds the GPU's result.
#[test]
fn a_placed_srgb_view_over_a_gpu_written_compressed_object_shares_its_texture() {
    use super::super::textures::switch;
    let _share = switch::force(switch::SHARE);
    for (n, view_first) in [(0, false), (1, true)] {
        let Some(pool) = pool(9350 + n, 4) else { return };
        // DXGI 98 (BC7) object; DXGI 99 (BC7 sRGB) described at its memory.
        let object = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 98, Swizzle::LINEAR.0, 0);
        let srgb = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 99, Swizzle::LINEAR.0, 0);
        let words = crate::resource::texture_desc(srgb).unwrap();
        glue::resource_released(srgb);
        let heap = crate::descriptor::test_heap(false, 4);
        let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
        with_title(|t| {
            assert!(t.realize(object as usize));
            t.host.heap(HeapKind::Resource, handle, 4).unwrap();
        });
        let write = || {
            with_title(|t| {
                t.sync_textures();
                t.gpu_written(object as usize);
            })
        };
        let key = if view_first {
            let key = placed_srv(pool.va(0), &words, handle);
            write();
            key
        } else {
            write();
            placed_srv(pool.va(0), &words, handle)
        };
        with_title(|t| {
            let shown = t.host.texture_at(key).expect("registered");
            assert!(std::rc::Rc::ptr_eq(&shown, &t.texture_of(object as usize).unwrap()), "view first: {view_first}");
            assert_eq!(t.host.heap_at(handle).unwrap().0.shows_at(0), Some(key));
        });
        glue::resource_released(object);
    }
}

#[test]
fn barrier_discard_marks_texture_gpu_owned_and_stops_uploads() {
    use super::super::textures::switch;
    #[repr(C)]
    struct TestBarrierGroup {
        kind: u32,
        count: u32,
        barriers: *const TestTextureBarrier,
    }
    #[repr(C)]
    struct TestTextureBarrier {
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
        layout_before: u32,
        layout_after: u32,
        resource: This,
        subresources: [u32; 6],
        flags: u32,
    }

    let _guard = switch::force(switch::BARRIER_OWNERSHIP);
    let Some(pool) = pool(9360, 16) else { return };
    // 1) rt=true, uav=true (`flags = 1 | 4`, realized before barrier);
    // 2) rt=false, uav=true (`flags = 4`, `uploads == 0`, realized before barrier);
    // 3) rt=false, uav=true (`flags = 4`, NOT realized until after barrier).
    let rt_res = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 26, Swizzle::LINEAR.0, 1 | 4);
    let uav_res = crate::resource::test_texture_at(pool.va(0x10000), (64, 64), 1, 26, Swizzle::LINEAR.0, 4);
    let late_res = crate::resource::test_texture_at(pool.va(0x20000), (64, 64), 1, 26, Swizzle::LINEAR.0, 4);
    let (rt_key, uav_key, late_key) = (rt_res as usize, uav_res as usize, late_res as usize);
    let rt_size = crate::resource::texture_info(rt_res).unwrap().size;

    let list = crate::list::test_list(true, std::ptr::null());
    let barriers = [
        // Transition from UNDEFINED (0xffffffff) without DISCARD flag.
        TestTextureBarrier {
            sync_before: 0,
            sync_after: 0x1000,
            access_before: 0x8000_0000,
            access_after: 0x10,
            layout_before: u32::MAX,
            layout_after: 3,
            resource: rt_res,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        },
        // Transition with FLAG_DISCARD (0x1) on rt=false, uploads == 0.
        TestTextureBarrier {
            sync_before: 0,
            sync_after: 0x1000,
            access_before: 0x8000_0000,
            access_after: 0x10,
            layout_before: 3,
            layout_after: 3,
            resource: uav_res,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 1,
        },
        // Transition from UNDEFINED + DISCARD before realize().
        TestTextureBarrier {
            sync_before: 0,
            sync_after: 0x1000,
            access_before: 0x8000_0000,
            access_after: 0x10,
            layout_before: u32::MAX,
            layout_after: 3,
            resource: late_res,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 1,
        },
    ];
    let group = TestBarrierGroup {
        kind: 1,
        count: barriers.len() as u32,
        barriers: barriers.as_ptr(),
    };
    with_title(|t| {
        assert!(t.realize(rt_key));
        assert!(t.realize(uav_key));
        slot::<extern "system" fn(This, u32, *const u8)>(list, 146 * 8)(
            list,
            1,
            (&raw const group).cast::<u8>(),
        );
        glue::drain_barrier_owned(t);
        assert!(t.realize(late_key));
        // Mutate title memory under all three textures; none should be uploaded.
        pool.write(0, &vec![0x5a; rt_size]);
        pool.write(0x10000, &vec![0x6b; rt_size]);
        pool.write(0x20000, &vec![0x7c; rt_size]);
        t.sync_dirty_without_probe_deadline();
        for key in [rt_key, uav_key, late_key] {
            assert_eq!(t.uploads_of(key), 0, "GPU-owned texture {key:#x} must not upload");
            assert!(t.jobs(vec![key]).is_empty(), "GPU-owned texture {key:#x} must have no sync jobs");
        }
    });

    // CPU Map + Unmap with a written range restores watching for CPU writes.
    let mut mapped = std::ptr::null_mut();
    let read_range = [0u64, 0u64];
    assert_eq!(
        slot::<extern "system" fn(This, u32, *const [u64; 2], *mut *mut u8) -> crate::object::HRESULT>(
            uav_res, 0x40
        )(uav_res, 0, &raw const read_range, &mut mapped),
        crate::object::S_OK
    );
    pool.write(0x10000, &vec![0x8d; rt_size]);
    let write_range = [0u64, rt_size as u64];
    slot::<extern "system" fn(This, u32, *const [u64; 2])>(uav_res, 0x48)(
        uav_res,
        0,
        &raw const write_range,
    );
    with_title(|t| {
        t.sync_dirty_without_probe_deadline();
        assert!(
            t.uploads_of(uav_key) >= 2,
            "CPU write after Map([0,0])/Unmap should upload (got {})",
            t.uploads_of(uav_key)
        );
        assert!(!t.jobs(vec![uav_key]).is_empty(), "CPU-written texture should stay watched");
    });

    // `Map(nullptr)` -> CPU write -> `Unmap(nullptr)` must also upload the new bytes.
    let mut late_mapped = std::ptr::null_mut();
    assert_eq!(
        slot::<extern "system" fn(This, u32, *const [u64; 2], *mut *mut u8) -> crate::object::HRESULT>(
            late_res, 0x40
        )(late_res, 0, std::ptr::null(), &mut late_mapped),
        crate::object::S_OK
    );
    pool.write(0x20000, &vec![0x9e; rt_size]);
    slot::<extern "system" fn(This, u32, *const [u64; 2])>(late_res, 0x48)(
        late_res,
        0,
        std::ptr::null(),
    );
    with_title(|t| {
        t.sync_dirty_without_probe_deadline();
        assert!(
            t.uploads_of(late_key) >= 2,
            "Map(null) -> write -> Unmap(null) must upload (got {})",
            t.uploads_of(late_key)
        );
    });

    slot::<extern "system" fn(This) -> u32>(list, 0x10)(list);
    for res in [rt_res, uav_res, late_res] {
        slot::<extern "system" fn(This) -> u32>(res, 0x10)(res);
    }
}

#[test]
fn a_texture_made_in_layout_undefined_is_gpu_owned_until_the_cpu_writes_it() {
    use super::super::textures::switch;
    let _guard = switch::force(switch::BARRIER_OWNERSHIP);
    let Some(pool) = pool(9361, 16) else { return };
    let owned = crate::resource::test_texture_at_layout(pool.va(0), (64, 64), 26, 4, u32::MAX);
    let common = crate::resource::test_texture_at_layout(pool.va(0x10000), (64, 64), 26, 4, 0);
    let size = crate::resource::texture_info(owned).unwrap().size;
    with_title(|t| {
        assert!(t.realize(owned as usize));
        assert!(t.realize(common as usize));
        pool.write(0, &vec![0x5a; size]);
        pool.write(0x10000, &vec![0x5a; size]);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(owned as usize), 0, "made UNDEFINED: never filled from title memory");
        assert!(t.jobs(vec![owned as usize]).is_empty());
        assert_eq!(t.uploads_of(common as usize), 1, "made COMMON: takes its first upload");
    });
    // `Map(nullptr)` -> CPU write -> `Unmap(nullptr)` hands it back to title memory.
    let mut mapped = std::ptr::null_mut();
    assert_eq!(
        slot::<extern "system" fn(This, u32, *const [u64; 2], *mut *mut u8) -> crate::object::HRESULT>(owned, 0x40)(
            owned,
            0,
            std::ptr::null(),
            &mut mapped
        ),
        crate::object::S_OK
    );
    pool.write(0, &vec![0x6b; size]);
    slot::<extern "system" fn(This, u32, *const [u64; 2])>(owned, 0x48)(owned, 0, std::ptr::null());
    with_title(|t| {
        t.sync_dirty_without_probe_deadline();
        assert!(
            t.uploads_of(owned as usize) >= 2,
            "the CPU write is uploaded (got {})",
            t.uploads_of(owned as usize)
        );
    });
    for res in [owned, common] {
        slot::<extern "system" fn(This) -> u32>(res, 0x10)(res);
    }
}

#[test]
fn resource_map_with_non_empty_or_null_read_range_notifies_cpu_written() {
    use super::super::textures::switch;
    let _guard = switch::force(switch::BARRIER_OWNERSHIP);
    let Some(pool) = pool(9362, 16) else { return };
    let ranged = crate::resource::test_texture_at_layout(pool.va(0), (64, 64), 26, 4, u32::MAX);
    let null_range = crate::resource::test_texture_at_layout(pool.va(0x10000), (64, 64), 26, 4, u32::MAX);
    let residency = crate::resource::test_texture_at_layout(pool.va(0x20000), (64, 64), 26, 4, u32::MAX);
    let size = crate::resource::texture_info(ranged).unwrap().size;

    with_title(|t| {
        for res in [ranged, null_range, residency] {
            assert!(t.realize(res as usize));
        }
        pool.write(0, &vec![0x11; size]);
        pool.write(0x10000, &vec![0x22; size]);
        pool.write(0x20000, &vec![0x33; size]);
        t.sync_dirty_without_probe_deadline();
        for res in [ranged, null_range, residency] {
            assert_eq!(t.uploads_of(res as usize), 0);
            assert!(t.jobs(vec![res as usize]).is_empty());
        }
    });

    // `Map` with a non-empty `pReadRange` (`begin < end`) and `Map` with `pReadRange == null`
    // both hand out a CPU pointer and must notify `texture_cpu_written` even without `Unmap`.
    // A residency-only `Map` (`out == null`) does not hand out a pointer and leaves GPU ownership intact.
    type MapFn = extern "system" fn(This, u32, *const [u64; 2], *mut *mut u8) -> crate::object::HRESULT;
    let mut ptr_a = std::ptr::null_mut();
    let mut ptr_b = std::ptr::null_mut();
    let non_empty = [0u64, 64u64];
    assert_eq!(slot::<MapFn>(ranged, 0x40)(ranged, 0, &raw const non_empty, &mut ptr_a), crate::object::S_OK);
    assert_eq!(slot::<MapFn>(null_range, 0x40)(null_range, 0, std::ptr::null(), &mut ptr_b), crate::object::S_OK);
    assert_eq!(slot::<MapFn>(residency, 0x40)(residency, 0, &raw const non_empty, std::ptr::null_mut()), crate::object::S_OK);

    let (before_ranged, before_null) = with_title(|t| {
        // Without any CPU write after `Map`, baseline hashes match and no upload is queued.
        t.sync_dirty_without_probe_deadline();
        (t.uploads_of(ranged as usize), t.uploads_of(null_range as usize))
    }).unwrap();

    // CPU writes through the mapped pointers without calling `Unmap`.
    pool.write(0, &vec![0xaa; size]);
    pool.write(0x10000, &vec![0xbb; size]);
    pool.write(0x20000, &vec![0xcc; size]);

    with_title(|t| {
        let jobs_ranged = t.jobs(vec![ranged as usize]);
        assert_eq!(jobs_ranged.len(), 1, "Map(begin < end) must restore memory watching");
        t.sync(jobs_ranged);
        assert_eq!(t.uploads_of(ranged as usize), before_ranged + 1);

        let jobs_null = t.jobs(vec![null_range as usize]);
        assert_eq!(jobs_null.len(), 1, "Map(null) must restore memory watching");
        t.sync(jobs_null);
        assert_eq!(t.uploads_of(null_range as usize), before_null + 1);

        assert!(t.jobs(vec![residency as usize]).is_empty(), "Map(out == null) must keep GPU ownership");
        assert_eq!(t.uploads_of(residency as usize), 0);
    });

    for res in [ranged, null_range, residency] {
        slot::<extern "system" fn(This) -> u32>(res, 0x10)(res);
    }
}

/// Submission sync (`keep_heap_draw_sources` + `sync_dirty`, #230) revives covered placed
/// textures, mirrors raw CPU-copied bindless descriptors, re-mirrors stale bindless descriptors,
/// and uploads their texels when a G-buffer/mesh draw (`ps_heap_access.unbounded = true`,
/// `ps = None`) names their heap indices inside a bound-table CBV (`t0.10`) or small parameter SRV
/// buffer (`sbuf0.3`).
#[test]
fn submission_sync_revives_and_uploads_bindless_textures_from_table_cbvs_and_sbufs() {
    submission_sync_prepares_table_textures(false);
}

/// A compute dispatch that indexes the heap at a word of its root constants gets the texture an
/// eviction cleared there made and shown again before it runs (#696), as a draw does.
#[test]
fn submission_sync_makes_again_the_texture_a_heap_indexing_dispatch_names() {
    use super::super::textures::bake::HeapDrawScan;
    use crate::native::list::{Binding, ComputePso, NativeList};
    use std::rc::Rc;

    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();

    // Slot 40: a placed texture the budget gave up, as `keep_to_budget` does.
    let key = budget_placed(&mut t, &pool, 0, 32, 0x5a);
    let info = t.info_of(key).unwrap().clone();
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, at + 40 * 32), key);
    assert!(t.host.mirror(at + 40 * 32).unwrap());
    t.host.evict_texture(key);
    t.texture_released(key);
    t.pending.insert(key, info);
    assert_eq!(heap.shows_at(40), None);
    assert!(t.host.is_evicted(key));

    let made = t.host.compute_pipeline(&super::fixture("heap_rw"), [64, 1, 1]).unwrap();
    let pso = Rc::new(ComputePso {
        binding: Some(Binding { name: "heap_dispatch_696".into(), heap: true, ..Default::default() }),
        ..Rc::into_inner(made).unwrap()
    });
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_compute_pipeline(&pso);
    list.set_compute_root_constants(0, &[40, 0x7fff_ffff]);
    list.dispatch(1, 1, 1).unwrap();

    let mut scan = HeapDrawScan::new(t.host.memory());
    scan.visit_native_list(&t, &list);
    assert_eq!(scan.found().0, [40], "a word past the heap is not an index");

    t.keep_heap_draw_sources(std::iter::once(&list));
    t.sync_dirty_without_probe_deadline();
    assert_eq!(heap.shows_at(40), Some(key), "the dispatch's entry shows its texture again");
    assert_eq!(t.host.entry_mirror_status(&heap, 40, Some(key)).1, "mir=ok");
    assert!(t.heap_read_lately(key), "named by a dispatch, it counts as heap-read");

    glue::resource_released(res);
    drop(views);
}

#[test]
fn submission_sync_uploads_the_texture_named_by_a_mesh_stage_raw_buffer_load() {
    submission_sync_prepares_table_textures(true);
}

fn submission_sync_prepares_table_textures(exact: bool) {
    use super::super::textures::{bake::HeapDrawScan, switch};
    use crate::descriptor::View;
    use crate::native::list::{Binding, NativeList, StageHeapAccess, StageHeapElem, StageTextureIndex};
    use baremetal_backend::resources::{
        Cull, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream,
    };
    use std::rc::Rc;

    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();

    // 1) Slot 40 (outside bound table 0..16): a placed texture cleared by `cover_texture`.
    let key_cov = budget_placed(&mut t, &pool, 0, 32, 0x44);
    let info_cov = t.info_of(key_cov).unwrap().clone();
    let res_cov = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words_cov = crate::resource::texture_desc(res_cov).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words_cov, at + 40 * 32), key_cov);
    assert!(t.host.mirror(at + 40 * 32).unwrap());
    t.host.cover_texture(key_cov);
    t.texture_released(key_cov);
    t.pending.insert(key_cov, info_cov);
    assert_eq!(heap.shows_at(40), None);
    assert_eq!(t.uploads_of(key_cov), 0);

    // 2) Slot 50 (outside bound table 0..16): a placed texture whose record was byte-copied into
    //    the heap without calling `mirror` (`mir=none`, never realized on the host yet).
    pool.write(0x4000, &[0x77; 4096]);
    let res_raw = crate::resource::test_texture_at(pool.va(0x4000), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words_raw = crate::resource::texture_desc(res_raw).unwrap();
    let key_raw = placed_srv(pool.va(0x4000), &words_raw, at + 50 * 32);
    assert_eq!(heap.shows_at(50), None);
    assert_eq!(t.host.entry_mirror_status(&heap, 50, Some(key_raw)).1, "mir=none");

    // 3) Slot 55 (outside bound table 0..16): a texture whose resource version became stale.
    let key_stale = budget_placed(&mut t, &pool, 0x8000, 32, 0x99);
    let res_stale = crate::resource::test_texture_at(pool.va(0x8000), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words_stale = crate::resource::texture_desc(res_stale).unwrap();
    assert_eq!(placed_srv(pool.va(0x8000), &words_stale, at + 55 * 32), key_stale);
    assert!(t.host.mirror(at + 55 * 32).unwrap());
    let replacement = t.host.texture(&t.info_of(key_stale).unwrap().desc().unwrap()).unwrap();
    t.host.register_texture(key_stale, &replacement);
    assert_eq!(t.host.entry_mirror_status(&heap, 55, Some(key_stale)).1, "mir=ver_stale");

    // Bound table 0:
    // - `t0.10` is a 256-byte CBV at `pool.va(0xc000)` naming indices `40` (+0x38) and `55` (+0x3c).
    // - `sbuf0.3` is a 288-byte SRV buffer at `pool.va(0xd000)` naming index `50` (+0x11c).
    let mut cb_bytes = [0u8; 256];
    cb_bytes[0x38..0x3c].copy_from_slice(&40u32.to_le_bytes());
    cb_bytes[0x3c..0x40].copy_from_slice(&55u32.to_le_bytes());
    pool.write(0xc000, &cb_bytes);
    crate::descriptor::record(at + 10 * 32, View::Constant(pool.va(0xc000), 256));

    let buffer_size = if exact { 4096 } else { 288 };
    let mut sb_bytes = vec![0u8; buffer_size];
    let off = if exact { 0x818 } else { 0x11c };
    sb_bytes[off..off + 4].copy_from_slice(&50u32.to_le_bytes());
    if exact {
        sb_bytes[off + 4..off + 8].copy_from_slice(&57u32.to_le_bytes());
    }
    pool.write(0xd000, &sb_bytes);
    let sb_key = at as usize ^ 0x3311;
    t.host.register_buffer(sb_key, pool.va(0xd000), buffer_size as u64);
    crate::descriptor::record(at + 3 * 32, View::Shader(sb_key, None));

    let attrs = [
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
        VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
    ];
    let dummy_pso = t
        .host
        .render_pipeline(&RenderPipelineDesc {
            vs: &super::fixture("tri_vs"),
            ps: Some(&super::fixture("tri_ps")),
            attributes: &attrs,
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
            color: &[Format::Rgba8Unorm],
            cull: Cull::None,
            ..Default::default()
        })
        .unwrap();

    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_graphics_root_table(0, &heap, 0);
    list.set_graphics_pipeline(&dummy_pso, Topology::Triangles);
    list.set_graphics_binding(Some(Rc::new(Binding {
        name: "gbuffer_test_230".into(),
        heap: exact,
        texture_indices: if exact {
            vec![StageTextureIndex { base_view: None, stride: 0, wide: false, table: 0, entry: 3, constants: 4, dword: 1, mask: !3, byte_offset: 24 }]
        } else {
            Vec::new()
        },
        ps_heap_access: (!exact).then_some(StageHeapAccess {
            unbounded: true,
            unbounded_writes: false,
            unbounded_textures: true,
            unbounded_buffers: true,
            bounded: vec![StageHeapElem::Table { slot: 0, offset: 3, writes: false }],
        }),
        ..Default::default()
    })));
    if exact {
        list.set_graphics_root_constants(4, &[0xaaaa, 0x801]);
    }
    list.draw_instanced(3, 1, 0, 0).unwrap();

    if exact {
        let _legacy = switch::force_off(switch::TABLE_TEXTURE_INDICES);
        t.keep_heap_draw_sources(std::iter::once(&list));
        assert_eq!(heap.shows_at(50), None, "the old scan misses the mesh stage's index");
    }
    let _exact = exact.then(|| switch::force(switch::TABLE_TEXTURE_INDICES));
    if exact {
        let mut scan = HeapDrawScan::new(t.host.memory());
        scan.visit_native_list(&t, &list);
        let (indices, _) = scan.found();
        assert!(indices.contains(&50));
        assert!(!indices.contains(&57), "an adjacent word is not a sampled texture index");
    }

    // `pool.va(...)` is an unmapped synthetic title VA backed only by `PoolInfo::base`, so this
    // also exercises `read_title_bytes`'s plain volatile loads through `with_linear_mapping`.
    t.keep_heap_draw_sources(std::iter::once(&list));
    t.sync_dirty_without_probe_deadline();

    for (slot_idx, key) in [(40, key_cov), (50, key_raw), (55, key_stale)] {
        assert!(!t.host.is_covered(key), "slot {slot_idx} should not remain covered");
        assert_eq!(heap.shows_at(slot_idx), Some(key), "slot {slot_idx} must show its texture");
        assert_eq!(
            t.host.entry_mirror_status(&heap, slot_idx, Some(key)).1,
            "mir=ok",
            "slot {slot_idx} mirror must be current"
        );
        assert!(t.heap_read_lately(key), "slot {slot_idx} must stay protected as heap-read");
    }
    assert_eq!(t.uploads_of(key_cov), 1, "revived covered texture uploaded before draw");
    assert_eq!(t.uploads_of(key_raw), 1, "unmirrored placed texture uploaded before draw");

    for res in [res_cov, res_raw, res_stale] {
        glue::resource_released(res);
    }
    crate::descriptor::forget(sb_key);
    drop(views);
}

/// What a dispatch writes into a 64×64 RGBA texture in these tests: the host texture is filled
/// directly, and the host notes the texture written as a prepared dispatch does.
fn dispatch_fills(t: &mut crate::native::glue::MetalTitle, key: usize, texel: [u8; 4]) {
    let tex = t.texture_of(key).expect("a host texture");
    let filled: Vec<u8> = (0..64 * 64).flat_map(|_| texel).collect();
    t.host.backend.upload_texture(&tex, 0, 0, &filled, 64 * 4, filled.len());
    t.host.note_written_key_for_test(key);
}

/// A texture made while a submission reads title memory off the lock (a view created on another
/// thread, drained meanwhile) and filled by that submission's dispatch keeps what the dispatch
/// wrote. Before `BAREMETAL_LOAD_BEFORE_WRITE`, its first upload came at the next sync, after the
/// dispatch, and wrote title memory (zeros: a texture only the GPU fills) over it, whichever
/// order the next submission takes the dispatch's mark in (one never uploaded still takes its
/// first upload, `Tracked::kept_from_memory`).
#[test]
fn a_texture_made_during_a_submissions_sync_keeps_what_its_dispatch_wrote() {
    use super::super::textures::switch;
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9390, 8) else { return };
    const WROTE: [u8; 4] = [200, 150, 100, 255];
    // (first upload before the work, the dispatch's mark taken before the next sync)
    for (i, (load_first, mark_first)) in [(false, false), (false, true), (true, false)].into_iter().enumerate() {
        let _on = switch::force(if load_first { switch::LOAD_BEFORE_WRITE } else { 0 });
        let _off = switch::force_off(if load_first { 0 } else { switch::LOAD_BEFORE_WRITE });
        let at = i * 0x8000;
        let res = crate::resource::test_texture_at(pool.va(at), (64, 64), 1, 28, Swizzle::LINEAR.0, 4);
        let key = res as usize;
        pool.write(at, &vec![0u8; crate::resource::texture_info(res).unwrap().size]);
        with_title(|t| {
            // Submission N reads title memory; the texture is not made yet.
            t.sync_dirty_without_probe_deadline();
            // Made meanwhile.
            assert!(t.realize(key));
            // Submission N's work goes to the GPU (`glue::submit`) and its dispatch fills it.
            if super::super::textures::load_before_write() {
                t.load_before_gpu_writes();
            }
            dispatch_fills(t, key, WROTE);
            // Submission N+1.
            if mark_first {
                for k in t.host.take_gpu_written() {
                    t.gpu_written(k);
                }
            }
            t.sync_dirty_without_probe_deadline();
            for k in t.host.take_gpu_written() {
                t.gpu_written(k);
            }
            t.sync_dirty_without_probe_deadline();
            assert_eq!(t.uploads_of(key), 1, "case {i}: one first upload");
        });
        let got = read_mip(key, 0, 64, 64);
        if load_first {
            assert!(got.chunks(4).all(|p| p == WROTE), "case {i}: what the dispatch wrote stays");
        } else {
            assert!(got.iter().all(|&b| b == 0), "case {i}: the old order uploads title memory over the dispatch");
        }
        with_title(|t| {
            t.host.release_resource(key);
            t.texture_released(key);
        });
    }
}

/// A texture the submission's own work does not write, made during its sync, is left to the next
/// sync as before: only what the GPU may write takes its first upload early.
#[test]
fn a_sampled_texture_made_during_a_submissions_sync_waits_for_the_next_one() {
    use super::super::textures::switch;
    let _on = switch::force(switch::LOAD_BEFORE_WRITE);
    let Some(pool) = pool(9391, 4) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::LINEAR.0, 0);
    let key = res as usize;
    pool.write(0, &vec![0x33u8; crate::resource::texture_info(res).unwrap().size]);
    with_title(|t| {
        assert!(t.realize(key));
        t.load_before_gpu_writes();
        assert_eq!(t.uploads_of(key), 0, "not uploaded under the submission's lock");
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 1, "uploaded at the next sync");
        t.host.release_resource(key);
        t.texture_released(key);
    });
}

/// Neon N01: a dispatch's mark reaches the title only at the next submission's hold before its
/// work, after that submission's sync read title memory. A change in the memory under a texture
/// the dispatch filled (here a blank one, probed until written) is uploaded over what the dispatch
/// wrote; with `BAREMETAL_WRITTEN_BEFORE_SYNC=1` the mark comes first (`glue::take_dispatch_writes`)
/// and the dispatch's texels stay.
#[test]
fn a_dispatch_write_against_a_memory_change_before_the_next_sync() {
    use super::super::textures::switch;
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9392, 8) else { return };
    const WROTE: [u8; 4] = [10, 20, 30, 255];
    for (i, first) in [false, true].into_iter().enumerate() {
        let _on = switch::force(if first { switch::WRITTEN_BEFORE_SYNC } else { 0 });
        let at = i * 0x8000;
        let res = crate::resource::test_texture_at(pool.va(at), (64, 64), 1, 28, Swizzle::LINEAR.0, 4);
        let key = res as usize;
        let size = crate::resource::texture_info(res).unwrap().size;
        pool.write(at, &vec![0u8; size]);
        with_title(|t| {
            assert!(t.realize(key));
            t.sync_dirty_without_probe_deadline();
            assert!(t.blank_keys.contains(&key), "uploaded blank: probed until written");
            dispatch_fills(t, key, WROTE);
        });
        pool.write(at, &vec![0x44u8; size]);
        with_title(|t| {
            glue::take_dispatch_writes(t);
            t.sync_dirty_without_probe_deadline();
            for k in t.host.take_gpu_written() {
                t.gpu_written(k);
            }
        });
        let got = read_mip(key, 0, 64, 64);
        if first {
            assert!(got.chunks(4).all(|p| p == WROTE), "the dispatch's texels stay");
        } else {
            assert!(got.iter().all(|&b| b == 0x44), "the memory change is uploaded over the dispatch");
        }
        with_title(|t| {
            t.host.release_resource(key);
            t.texture_released(key);
        });
    }
}

/// Astra A01, the title's side: once a dispatch's table scan marks a texture written (a neighbour
/// in the scanned span, `NativeHost::note_written`), what the CPU writes into it later is never
/// uploaded. A texture first uploaded blank and filled afterwards (a streamed one) stays black.
#[test]
fn a_texture_marked_by_a_neighbours_dispatch_no_longer_takes_cpu_writes() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9393, 4) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::LINEAR.0, 4);
    let key = res as usize;
    let size = crate::resource::texture_info(res).unwrap().size;
    pool.write(0, &vec![0u8; size]);
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
        // A dispatch that writes a neighbour in the same table is prepared: this one is noted.
        t.host.note_written_key_for_test(key);
        for k in t.host.take_gpu_written() {
            t.gpu_written(k);
        }
    });
    pool.write(0, &vec![0x77u8; size]);
    with_title(|t| {
        for _ in 0..4 {
            t.sync_dirty_without_probe_deadline();
        }
        assert_eq!(t.uploads_of(key), 1, "the CPU's fill is never uploaded");
        assert!(t.jobs(vec![key]).is_empty());
    });
    assert!(read_mip(key, 0, 64, 64).iter().all(|&b| b == 0), "the texture stays as first uploaded");
    with_title(|t| {
        t.host.release_resource(key);
        t.texture_released(key);
    });
}

/// Neon N01 (4): a texture that shares a GPU-written copy takes it over when its owner goes and
/// is watched again without the owner's last hash. The copy is still the GPU's: nothing is
/// uploaded over what the dispatch wrote.
#[test]
fn the_heir_of_a_gpu_written_copy_keeps_it() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9394, 4) else { return };
    const WROTE: [u8; 4] = [1, 2, 3, 255];
    let owner = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::LINEAR.0, 4) as usize;
    let heir = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::LINEAR.0, 4) as usize;
    let size = crate::resource::texture_info(owner as This).unwrap().size;
    pool.write(0, &vec![0x10u8; size]);
    with_title(|t| {
        assert!(t.realize(owner));
        assert!(t.realize(heir));
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.owner_of(heir), owner, "the second shares the first's copy");
        dispatch_fills(t, owner, WROTE);
        for k in t.host.take_gpu_written() {
            t.gpu_written(k);
        }
        t.host.release_resource(owner);
        t.texture_released(owner);
        assert_eq!(t.owner_of(heir), heir, "the heir took the copy over");
    });
    pool.write(0, &vec![0x20u8; size]);
    with_title(|t| {
        for _ in 0..4 {
            t.sync_dirty_without_probe_deadline();
        }
        assert!(t.jobs(vec![heir]).is_empty(), "still the GPU's");
    });
    assert!(read_mip(heir, 0, 64, 64).chunks(4).all(|p| p == WROTE), "what the dispatch wrote stays");
    with_title(|t| {
        t.host.release_resource(heir);
        t.texture_released(heir);
    });
}

#[test]
fn bake_scan_fast_and_ensure_fast_match_legacy() {
    use super::super::textures::bake::{FastMode, HeapDrawScan, Work};
    use crate::descriptor::View;
    use crate::native::list::{Binding, NativeList, StageHeapAccess, StageHeapElem, StageTextureIndex};
    use baremetal_backend::resources::{
        Cull, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream,
    };
    use std::rc::Rc;

    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();

    let key_tex = budget_placed(&mut t, &pool, 0, 32, 0x44);
    let res_tex = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words_tex = crate::resource::texture_desc(res_tex).unwrap();
    placed_srv(pool.va(0), &words_tex, at + 40 * 32);

    // Slot 41: a Constant buffer view (non-texture record).
    crate::descriptor::record(at + 41 * 32, View::Constant(pool.va(0xc000), 256));
    // Slot 42: a registered non-texture buffer Shader view.
    let buf_key = at as usize ^ 0x4411;
    t.host.register_buffer(buf_key, pool.va(0xd000), 256);
    crate::descriptor::record(at + 42 * 32, View::Shader(buf_key, None));

    // CBV + multi-slot StageTextureIndex naming 40, 41, 42, 43 (43 is empty/unrecorded).
    let mut cb_bytes = [0u8; 256];
    cb_bytes[0x10..0x14].copy_from_slice(&40u32.to_le_bytes());
    cb_bytes[0x14..0x18].copy_from_slice(&41u32.to_le_bytes());
    cb_bytes[0x18..0x1c].copy_from_slice(&42u32.to_le_bytes());
    cb_bytes[0x1c..0x20].copy_from_slice(&43u32.to_le_bytes());
    pool.write(0xc000, &cb_bytes);
    let mut tbl_bytes = [0u8; 256];
    tbl_bytes[0..4].copy_from_slice(&40u32.to_le_bytes());
    tbl_bytes[16..20].copy_from_slice(&42u32.to_le_bytes());
    pool.write(0xd000, &tbl_bytes);

    let attrs = [
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
        VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
    ];
    let pso = t
        .host
        .render_pipeline(&RenderPipelineDesc {
            vs: &super::fixture("tri_vs"),
            ps: Some(&super::fixture("tri_ps")),
            attributes: &attrs,
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
            color: &[Format::Rgba8Unorm],
            cull: Cull::None,
            ..Default::default()
        })
        .unwrap();

    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_graphics_root_table(0, &heap, 0);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(Some(Rc::new(Binding {
        name: "bake_fast_test".into(),
        heap: true,
        texture_indices: vec![StageTextureIndex {
            base_view: None,
            stride: 16,
            wide: false,
            table: 0,
            entry: 42,
            constants: 1,
            dword: 0,
            mask: !3,
            byte_offset: 0,
        }],
        ps_heap_access: Some(StageHeapAccess {
            unbounded: true,
            unbounded_writes: false,
            unbounded_textures: true,
            unbounded_buffers: true,
            bounded: vec![StageHeapElem::Table { slot: 0, offset: 41, writes: false }],
        }),
        ..Default::default()
    })));
    list.set_graphics_root_constants(1, &[0]);
    list.draw_instanced(3, 1, 0, 0).unwrap();

    let mut legacy = HeapDrawScan::new_fast(t.host.memory(), false);
    legacy.visit_native_list(&t, &list);
    let mut fast = HeapDrawScan::new_fast(t.host.memory(), true);
    fast.visit_native_list(&t, &list);
    assert_eq!(fast.found_sorted_by_work(), legacy.found_sorted_by_work());

    let idx_list = vec![40, 41, 42, 43];
    let s1 = t.ensure_sources_with_fast(&heap, &idx_list, "test", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s1.textures, 1);
    assert_eq!(s1.memo_hits, 0);
    // Second call hits dense positive + negative caches.
    t.unloaded.clear();
    if let Some(tr) = t.textures.get_mut(&key_tex) {
        tr.uploads = 1;
    }
    let s2 = t.ensure_sources_with_fast(&heap, &idx_list, "test", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s2.textures, 1);
    assert_eq!(s2.memo_hits, 0);
    let s3 = t.ensure_sources_with_fast(&heap, &idx_list, "test", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s3.textures, 1);
    assert_eq!(s3.memo_hits, 1);

    // Replacing slot 41 with a texture invalidates NonTextureRecord automatically because record changes.
    placed_srv(pool.va(0), &words_tex, at + 41 * 32);
    let s4 = t.ensure_sources_with_fast(&heap, &idx_list, "test", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s4.textures, 2);

    drop(views);
}

#[test]
fn guest_vsharp_decoded_in_bake_scan_and_skipped_in_ensure() {
    use super::super::textures::bake::{FastMode, HeapDrawScan, Work};
    use crate::descriptor::{View, record_with_guest};
    use crate::native::list::{Binding, NativeList, StageHeapAccess, StageHeapElem};
    use baremetal_backend::resources::{
        Cull, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream,
    };
    use std::rc::Rc;

    let Some((mut t, pool)) = budget_title() else { return };
    t.host.set_guest_mode_on_for_tests();
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();

    let key_tex = budget_placed(&mut t, &pool, 0, 32, 0x44);
    let res_tex = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words_tex = crate::resource::texture_desc(res_tex).unwrap();
    placed_srv(pool.va(0), &words_tex, at + 10 * 32);

    // Slot 11: guest-backed buffer SRV (`record_with_guest` writes valid V# check word in bytes 12..32).
    let buf_key = at as usize ^ 0x5511;
    t.host.register_buffer(buf_key, pool.va(0xe000), 256);
    record_with_guest(at + 11 * 32, View::Shader(buf_key, None), true);
    let mut param_bytes = [0u8; 256];
    param_bytes[0..4].copy_from_slice(&10u32.to_le_bytes());
    pool.write(0xe000, &param_bytes);

    let attrs = [
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
        VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
    ];
    let pso = t
        .host
        .render_pipeline(&RenderPipelineDesc {
            vs: &super::fixture("tri_vs"),
            ps: Some(&super::fixture("tri_ps")),
            attributes: &attrs,
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
            color: &[Format::Rgba8Unorm],
            cull: Cull::None,
            ..Default::default()
        })
        .unwrap();

    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_graphics_root_table(0, &heap, 0);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(Some(Rc::new(Binding {
        name: "guest_vsharp_bake_test".into(),
        heap: true,
        table_entries: vec![(0, 16)],
        ps_heap_access: Some(StageHeapAccess {
            unbounded: true,
            unbounded_writes: false,
            unbounded_textures: true,
            unbounded_buffers: true,
            bounded: vec![StageHeapElem::Table { slot: 0, offset: 11, writes: false }],
        }),
        ..Default::default()
    })));
    list.draw_instanced(3, 1, 0, 0).unwrap();

    // Guest V# parameter buffer is decoded directly during fast scan and yields texture slot 10.
    let mut fast = HeapDrawScan::new_fast(t.host.memory(), true);
    fast.visit_native_list(&t, &list);
    let found = fast.found_sorted_by_work();
    assert_eq!(found[0].len(), 1);
    assert!(found[0][0].1.contains(&10));

    // resources_named_from_tables skips the guest V# buffer and keeps the placed texture key.
    let named = t.host.resources_named(std::iter::once(&list));
    assert!(named.contains(&key_tex));
    assert!(!named.contains(&buf_key));

    // ensure_sources_with_fast ensures slot 10 and caches/skips guest slot 11 cleanly.
    let s1 = t.ensure_sources_with_fast(&heap, &[10, 11], "guest_test", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s1.textures, 1);
    let s2 = t.ensure_sources_with_fast(&heap, &[10, 11], "guest_test", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s2.textures, 1);

    // The same span bound first without and then with slot 11 as an sbuf: the second draw scans
    // only the newly set offset, and still finds index 10 through it.
    let binding = |name: &str, bounded| {
        Rc::new(Binding {
            name: name.into(),
            heap: true,
            table_entries: vec![(0, 16)],
            ps_heap_access: Some(StageHeapAccess {
                unbounded: true,
                unbounded_writes: false,
                unbounded_textures: true,
                unbounded_buffers: true,
                bounded,
            }),
            ..Default::default()
        })
    };
    let mut two = NativeList::default();
    two.set_heaps(Some(&heap), None);
    two.set_graphics_root_table(0, &heap, 0);
    two.set_graphics_pipeline(&pso, Topology::Triangles);
    two.set_graphics_binding(Some(binding("guest_no_sbuf", vec![])));
    two.draw_instanced(3, 1, 0, 0).unwrap();
    let mut only_first = HeapDrawScan::new_fast(t.host.memory(), true);
    only_first.visit_native_list(&t, &two);
    assert!(only_first.found_sorted_by_work()[0].iter().all(|(_, ix)| !ix.contains(&10)));
    two.set_graphics_binding(Some(binding(
        "guest_sbuf",
        vec![StageHeapElem::Table { slot: 0, offset: 11, writes: false }],
    )));
    two.draw_instanced(3, 1, 0, 0).unwrap();
    let mut both = HeapDrawScan::new_fast(t.host.memory(), true);
    both.visit_native_list(&t, &two);
    assert!(both.found_sorted_by_work()[0].iter().any(|(_, ix)| ix.contains(&10)));
    drop(views);
}

#[test]
fn offlock_sync_upload_applies_levels_and_clears_in_flight() {
    let Some((mut t, pool)) = budget_title() else { return };
    let k1 = budget_texture(&mut t, &pool, 0, 0, 0x33);
    let k2 = budget_texture(&mut t, &pool, 0x10000, 0, 0x44);
    let jobs = t.jobs(vec![k1, k2]);
    let prepared = crate::native::textures::prepare(&jobs);
    let pending = t.begin_sync_apply(prepared);
    assert!(pending.has_uploads());
    assert!(t.upload_in_flight);
    t.pump();
    crate::native::textures::execute_sync_uploads(&pending);
    t.finish_sync_apply(pending);
    assert!(!t.upload_in_flight);
    assert_eq!(t.uploads_of(k1), 1);
    assert_eq!(t.uploads_of(k2), 1);
}

#[test]
fn offlock_sync_apply_preserves_subresource_parts() {
    let Some((mut t, pool)) = budget_title() else { return };
    let k1 = budget_texture(&mut t, &pool, 0, 0, 0x33);
    let mut jobs = t.jobs(vec![k1]);
    assert_eq!(jobs.len(), 1);
    jobs[0].enable_subresource_parts_for_test(None);

    let prepared = crate::native::textures::prepare(&jobs);
    let pending = t.begin_sync_apply(prepared);
    assert!(pending.has_uploads());
    crate::native::textures::execute_sync_uploads(&pending);
    t.finish_sync_apply(pending);

    let (first_hash, first_skip, first_parts) = t
        .recorded_parts_for_test(k1)
        .expect("off-lock apply_uploaded_metadata must persist r.parts into t.parts");
    assert_eq!(first_skip, 0);
    assert!(!first_parts.is_empty());

    // A second off-lock write using the recorded part hashes must update t.parts to the new hash.
    pool.write(0, &[0x77u8; 64]);
    let mut jobs2 = t.jobs(vec![k1]);
    assert_eq!(jobs2.len(), 1);
    jobs2[0].enable_subresource_parts_for_test(Some(first_parts.clone()));

    let prepared2 = crate::native::textures::prepare(&jobs2);
    let pending2 = t.begin_sync_apply(prepared2);
    assert!(pending2.has_uploads());
    crate::native::textures::execute_sync_uploads(&pending2);
    t.finish_sync_apply(pending2);

    let (second_hash, second_skip, second_parts) = t
        .recorded_parts_for_test(k1)
        .expect("subsequent off-lock upload must keep t.parts updated");
    assert_eq!(second_skip, 0);
    assert_ne!(second_hash, first_hash);
    assert_eq!(second_parts.len(), first_parts.len());
    assert_ne!(second_parts, first_parts);
}

/// End-to-end differential test: bucketed `refresh_pool_aliases()` produces the exact same
/// `pool_origin`, `at_pool`, and `copies_of` alias state as a linear-scan oracle across pool
/// remaps, unmaps, and cross-VA pool-aliased sharers.
#[test]
fn bucketed_refresh_pool_aliases_matches_linear_oracle() {
    use crate::native::memory::PoolObserver;

    let Some(mut t) = baremetal_metal::metal::Metal::new().ok().map(|m| Title::new(m, Default::default())) else {
        return;
    };
    let page = page_size().max(16384);
    let mem = Alias::new(16 * page).unwrap();
    let pool_info = PoolInfo { id: 9221, base: mem.primary as usize, len: mem.len, memory_entry: None };
    let pools = t.host.memory();
    pools.pool_created(&pool_info);

    // Map two distinct VA aliases pointing to the same physical pool offset 0, plus an unrelated
    // texture in a distant bucket (24 MiB away).
    let va_a = mem.alias as usize;
    let va_b = va_a + (8 << 20);
    let va_far = va_a + (24 << 20);
    pools.mapped(va_a, 4 * page, &pool_info, 0);
    pools.mapped(va_b, 4 * page, &pool_info, 0);
    pools.mapped(va_far, 4 * page, &pool_info, 4 * page);

    let make_tex = |t: &mut Title<baremetal_metal::metal::Metal>, va: usize| -> usize {
        let res = crate::resource::test_texture_at(va as u64, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let info = crate::resource::texture_info(res).unwrap();
        let key = res as usize;
        t.texture_created(key, info);
        assert!(t.realize(key));
        key
    };

    let owner = make_tex(&mut t, va_a);
    let sharer = make_tex(&mut t, va_b);
    let far = make_tex(&mut t, va_far);
    assert!(t.copies_of.contains_key(&sharer), "cross-VA alias shares owner texture");
    assert_eq!(t.copies_of[&sharer].0, owner);
    assert!(t.textures.contains_key(&far));

    // Unmap an unrelated range far away: neither owner nor sharer should break.
    pools.mapped(va_a + (64 << 20), page, &pool_info, 8 * page);
    t.refresh_pool_aliases();
    assert!(t.copies_of.contains_key(&sharer), "unrelated remap preserves share");
    assert!(t.textures.contains_key(&far));

    // Remap `va_b` to a different physical offset (8 * page): bucketed refresh must detect that
    // `sharer` no longer aliases `owner` and realize `sharer` with its own texture.
    pools.unmapped(va_b, 4 * page);
    pools.mapped(va_b, 4 * page, &pool_info, 8 * page);
    t.refresh_pool_aliases();
    assert!(!t.copies_of.contains_key(&sharer), "remapped sharer splits from owner");
    assert!(t.textures.contains_key(&sharer), "split sharer realized on its own");
    assert_eq!(t.info_of(far).unwrap().memory as usize, va_far);

    // Re-verify invariants against a linear scan over `textures` and `at_pool`.
    for &k in t.textures.keys() {
        let info = t.info_of(k).unwrap();
        let expected_origin = pools
            .pool_ranges(info.memory as u64, info.size as u64)
            .first()
            .filter(|&&(_, _, len)| len as usize == info.size)
            .map(|&(id, off, _)| (id, off));
        assert!(
            expected_origin.is_none_or(|o| t.at_pool.get(&o).is_some_and(|v| v.contains(&k))),
            "at_pool missing live owner {k:#x}"
        );
    }
    drop(mem);
}

/// Differential test comparing `ensure_sources_with_fast(..., FastMode::On)` (inline epoch +
/// mirrored_gen memo) against `FastMode::Off` across record rewrites, replacements, evictions,
/// manual mirror removal, and advancing `sync_serial`.
#[test]
fn epoch_memo_invalidation_matches_full_ensure_across_mutations() {
    use super::super::textures::bake::{FastMode, Work};

    let Some((mut t_fast, pool_f)) = budget_title() else { return };
    let Some((mut t_ref, pool_r)) = budget_title() else { return };

    let key_f = budget_placed(&mut t_fast, &pool_f, 0, 32, 0x33);
    let key_r = budget_placed(&mut t_ref, &pool_r, 0, 32, 0x33);
    let views_f = vec![0u32; 32];
    let views_r = vec![0u32; 32];
    let at_f = views_f.as_ptr() as u64;
    let at_r = views_r.as_ptr() as u64;
    let heap_f = t_fast.host.heap(HeapKind::Resource, at_f, 4).unwrap();
    let heap_r = t_ref.host.heap(HeapKind::Resource, at_r, 4).unwrap();

    let res_f = crate::resource::test_texture_at(pool_f.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words_f = crate::resource::texture_desc(res_f).unwrap();
    assert_eq!(placed_srv(pool_f.va(0), &words_f, at_f), key_f);
    assert!(t_fast.host.mirror(at_f).unwrap());
    t_fast.sync_textures();

    let res_r = crate::resource::test_texture_at(pool_r.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words_r = crate::resource::texture_desc(res_r).unwrap();
    assert_eq!(placed_srv(pool_r.va(0), &words_r, at_r), key_r);
    assert!(t_ref.host.mirror(at_r).unwrap());
    t_ref.sync_textures();

    // 1. Prime + steady-state hits across 200 submissions (zero periodic churn).
    let s1_f = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
    let s1_r = t_ref.ensure_sources_with_fast(&heap_r, &[0], "diff", 1, Work::Draws, None, FastMode::Off);
    assert_eq!(s1_f.textures, s1_r.textures);
    assert_eq!(s1_f.memo_hits, 0);

    for _ in 0..200 {
        t_fast.sync_serial += 1;
        let sf = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
        assert_eq!(sf.textures, 1);
        assert_eq!(sf.memo_hits, 1, "stays cached without periodic refresh churn");
    }

    // 2. Replace texture at key -> resources_epoch bumps -> fast path must miss & re-mirror.
    let rep_f = t_fast.host.texture(&t_fast.info_of(key_f).unwrap().desc().unwrap()).unwrap();
    t_fast.host.register_texture(key_f, &rep_f);
    let rep_r = t_ref.host.texture(&t_ref.info_of(key_r).unwrap().desc().unwrap()).unwrap();
    t_ref.host.register_texture(key_r, &rep_r);
    let s2_f = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
    let s2_r = t_ref.ensure_sources_with_fast(&heap_r, &[0], "diff", 1, Work::Draws, None, FastMode::Off);
    assert_eq!((s2_f.textures, s2_f.made, s2_f.still_null), (s2_r.textures, s2_r.made, s2_r.still_null));
    assert_eq!(s2_f.memo_hits, 0, "replacement invalidates inline memo");

    // 3. In-place ABA overwrite T1 (R1) -> T2 (R2, mirrored) -> T1 (R1, unmirrored):
    // `images.of.len()` and `mirrored.len()` do NOT shrink and `resources_epoch` does NOT bump,
    // yet `ensure_dense` MUST detect the stale mirror and re-mirror T1.
    let key_t2 = budget_placed(&mut t_fast, &pool_f, 0x4000, 32, 0x77);
    let res_t2 = crate::resource::test_texture_at(pool_f.va(0x4000), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words_t2 = crate::resource::texture_desc(res_t2).unwrap();
    t_fast.sync_textures();
    // Re-prime slot 0 with T1 at the current resources_epoch after creating T2.
    let _ = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
    let s3_hit = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s3_hit.memo_hits, 1);
    let rec_t1 = t_fast.host.entry_record(&heap_f, 0);
    // Overwrite slot 0 in place with T2 and mirror it (lengths of images.of and mirrored stay identical).
    assert_eq!(placed_srv(pool_f.va(0x4000), &words_t2, at_f), key_t2);
    assert!(t_fast.host.mirror(at_f).unwrap());
    assert_eq!(heap_f.shows_at(0), Some(key_t2));
    // Now copy the exact original R1 bytes back into slot 0 without calling mirror().
    // SAFETY: `at_f` is the live slot 0 of `views_f`.
    unsafe { (at_f as *mut [u8; 12]).write_volatile(rec_t1) };
    assert_eq!(t_fast.host.entry_record(&heap_f, 0), rec_t1);
    let s3_aba = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s3_aba.memo_hits, 0, "ABA T1->T2(mirrored)->T1(unmirrored) must not hit stale memo");
    assert_eq!(s3_aba.made, 1, "stale GPU descriptor pointing at T2 must be re-mirrored to T1");
    assert_eq!(heap_f.shows_at(0), Some(key_f));
    assert_eq!(t_fast.host.entry_mirror_status(&heap_f, 0, Some(key_f)).1, "mir=ok");

    // 4. Clearing heap.mirrored directly also invalidates the dense slot cleanly.
    let s4_hit = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s4_hit.memo_hits, 1);
    heap_f.mirrored.borrow_mut().remove(&0);
    let s4_after = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s4_after.memo_hits, 0, "mirrored removal invalidates dense memo");
    assert_eq!(s4_after.textures, 1);
    assert_eq!(t_fast.host.entry_mirror_status(&heap_f, 0, Some(key_f)).1, "mir=ok");

    // 5. Eviction invalidates inline memo and revives the texture cleanly.
    let info_f = t_fast.info_of(key_f).unwrap().clone();
    t_fast.host.evict_texture(key_f);
    t_fast.texture_released(key_f);
    t_fast.pending.insert(key_f, info_f);
    let s5_f = t_fast.ensure_sources_with_fast(&heap_f, &[0], "diff", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s5_f.memo_hits, 0);
    assert_eq!(s5_f.made, 1);
    assert_eq!(heap_f.shows_at(0), Some(key_f));

    drop((views_f, views_r));
}

#[test]
fn keep_to_budget_evicts_lru_order_and_respects_once_per_frame_gate() {
    let Some((mut t, pool)) = budget_title() else { return };
    let k1 = budget_texture(&mut t, &pool, 0, 0, 0x11);
    let k2 = budget_texture(&mut t, &pool, 0x4000, 0, 0x22);
    let k3 = budget_texture(&mut t, &pool, 0x8000, 0, 0x33);
    t.sync_textures();
    let one_bytes = t.textures[&k1].host_bytes;
    // Touch k1 so LRU order is [k2, k3, k1].
    t.budget.serial += 1;
    let _ = t.texture_of(k1);
    // Budget allows ~2 textures so low-water eviction drops only k2 (the oldest).
    t.set_texture_budget(one_bytes * 2 + one_bytes / 2);
    t.keep_to_budget();
    assert!(!t.host.knows(k2), "oldest texture k2 evicted first");
    assert!(t.host.knows(k1), "recently touched k1 kept");
    assert!(t.host.knows(k3), "newer k3 kept");

    // Once-per-frame gate: once frames advance (`frame > frame_base`), repeated
    // `keep_to_budget_for_frame()` calls within the same frame do not run another eviction sweep,
    // even after `RECHECK` submissions, until the frame counter advances.
    let f_next = t.budget.frame_base + 1;
    t.budget.last_budget_frame = f_next;
    t.set_texture_budget(1);
    for _ in 0..=crate::native::textures::RECHECK {
        t.keep_to_budget_for_frame(f_next);
    }
    assert!(t.host.knows(k1) && t.host.knows(k3), "skipped second eviction in same frame");
    // Advancing the frame allows the next check to evict.
    t.keep_to_budget_for_frame(f_next + 1);
    assert!(!t.host.knows(k3), "oldest remaining texture k3 evicted on next frame");
}

#[test]
fn bindless_hints_discover_same_textures_as_list_walk() {
    use super::super::textures::bake::{BindlessHints, HeapDrawScan, Work};
    use crate::native::list::{Binding, NativeList, View as ListView};
    use baremetal_backend::resources::{Cull, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream};
    use std::rc::Rc;

    let Some((t, pool)) = budget_title() else { return };
    let views = vec![0u32; 16 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 16).unwrap();
    let mut cb = [0u8; 64];
    cb[..4].copy_from_slice(&5u32.to_le_bytes());
    cb[4..8].copy_from_slice(&9u32.to_le_bytes());
    pool.write(0xc000, &cb);

    let attrs = [
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
        VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
    ];
    let pso = t
        .host
        .render_pipeline(&RenderPipelineDesc {
            vs: &super::fixture("tri_vs"),
            ps: Some(&super::fixture("tri_ps")),
            attributes: &attrs,
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
            color: &[Format::Rgba8Unorm],
            cull: Cull::None,
            ..Default::default()
        })
        .unwrap();
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(Some(Rc::new(Binding {
        name: "hints_test".into(),
        heap: true,
        views: vec![(0, ListView::Cbv)],
        ..Default::default()
    })));
    list.set_graphics_root_view(0, pool.va(0xc000));
    list.set_graphics_root_constants(1, &[12]);
    list.draw_instanced(3, 1, 0, 0).unwrap();

    let mut via_list = HeapDrawScan::new_fast(t.host.memory(), true);
    via_list.visit_native_list(&t, &list);

    let mut hints = BindlessHints::default();
    hints.push_cbv(&heap, pool.va(0xc000), 64, Work::Draws);
    hints.push_cbv(&heap, pool.va(0xc000), 64, Work::Draws); // duplicate deduplicated
    hints.push_index(&heap, 12, Work::Draws);
    let mut via_hints = HeapDrawScan::new_fast(t.host.memory(), true);
    via_hints.visit_hints(&t, &hints);

    assert_eq!(via_hints.found_sorted_by_work(), via_list.found_sorted_by_work());
    drop(views);
}

#[cfg(target_os = "macos")]
#[test]
fn bake_discovers_bindless_indices_through_direct_guest_views() {
    use super::super::textures::bake::{BindlessHints, FastMode, HeapDrawScan, HeldHashMode, Work};
    use crate::descriptor::{View, is_direct_guest_record, try_record_direct_guest_in};
    use crate::native::list::{Binding, NativeList, StageHeapAccess, StageHeapElem};
    use baremetal_backend::resources::{Cull, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream};
    use std::rc::Rc;

    let Some((mut t, pool)) = budget_title() else { return };
    let mut views = vec![0u32; 16 * 8];
    let at = views.as_mut_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 16).unwrap();

    // Pick 64 KiB-aligned offsets inside the 256 KiB pool so `single_pool_guest_resident`
    // confirms full 64 KiB page residency.
    let base_va = pool.va(0);
    let align_off = (((base_va + 0xffff) & !0xffff) - base_va) as usize;
    let cb1_off = align_off;
    let sb_off = align_off + 0x4000;
    let cb2_off = align_off + 0x8000;

    // Populate a CBV at cb1_off (index 5) and a raw buffer SRV at sb_off (index 11),
    // plus an alternate CBV at cb2_off (index 14) for in-place HeldDeps invalidation.
    let mut cb1 = [0u8; 256];
    cb1[..4].copy_from_slice(&5u32.to_le_bytes());
    pool.write(cb1_off, &cb1);

    let mut sb = [0u8; 256];
    sb[..4].copy_from_slice(&11u32.to_le_bytes());
    pool.write(sb_off, &sb);

    let mut cb2 = [0u8; 256];
    cb2[..4].copy_from_slice(&14u32.to_le_bytes());
    pool.write(cb2_off, &cb2);

    let pools = t.host.memory();
    let cbv_view = View::Constant(pool.va(cb1_off), 256);
    assert!(
        try_record_direct_guest_in(at, &cbv_view, &pools),
        "single-pool CBV must take direct-guest fast path"
    );
    let mut placed_res = [0u32; 14];
    placed_res[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
    placed_res[4] = 256; // width
    let mut placed_srv = [0u32; 16];
    placed_srv[0] = 39; // DXGI_FORMAT_R32_TYPELESS (raw buffer)
    placed_srv[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
    placed_srv[6] = 64; // NumElements (64 * 4 = 256 bytes)
    placed_srv[7] = 0; // StructureByteStride
    placed_srv[8] = 1; // D3D12_BUFFER_SRV_FLAG_RAW
    let sb_va = pool.va(sb_off);
    placed_srv[10] = sb_va as u32;
    placed_srv[11] = (sb_va >> 32) as u32;
    let sbuf_view = View::Placed(false, placed_res, placed_srv);
    assert!(
        try_record_direct_guest_in(at + 32, &sbuf_view, &pools),
        "single-pool raw buffer SRV must take direct-guest fast path"
    );

    let rec0: [u8; 12] = unsafe { *(at as *const [u8; 12]) };
    let rec1: [u8; 12] = unsafe { *((at + 32) as *const [u8; 12]) };
    assert!(is_direct_guest_record(&rec0));
    assert!(is_direct_guest_record(&rec1));

    let attrs = [
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
        VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
        VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
    ];
    let pso = t
        .host
        .render_pipeline(&RenderPipelineDesc {
            vs: &super::fixture("tri_vs"),
            ps: Some(&super::fixture("tri_ps")),
            attributes: &attrs,
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false, constant: false }],
            color: &[Format::Rgba8Unorm],
            cull: Cull::None,
            ..Default::default()
        })
        .unwrap();
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(Some(Rc::new(Binding {
        name: "direct_guest_test".into(),
        heap: true,
        table_entries: vec![(0, 2)],
        ps_heap_access: Some(StageHeapAccess {
            unbounded_textures: true,
            unbounded_buffers: true,
            bounded: vec![StageHeapElem::Table { slot: 0, offset: 1, writes: false }],
            unbounded: false,
            unbounded_writes: false,
        }),
        ..Default::default()
    })));
    list.set_graphics_root_table(0, &heap, 0);
    list.draw_instanced(3, 1, 0, 0).unwrap();

    // Both fast and non-fast scans must discover both index 5 (CBV) and index 11 (sbuf).
    let mut fast_scan = HeapDrawScan::new_fast(t.host.memory(), true);
    fast_scan.visit_native_list(&t, &list);
    let mut slow_scan = HeapDrawScan::new_fast(t.host.memory(), false);
    slow_scan.visit_native_list(&t, &list);
    let expected = [vec![(at, vec![5, 11])], vec![]];
    assert_eq!(fast_scan.found_sorted_by_work(), expected, "fast scan direct-guest discovery");
    assert_eq!(slow_scan.found_sorted_by_work(), expected, "non-fast scan direct-guest discovery");

    // Pre-deduplicated BindlessHints table scan must also decode direct-guest views.
    let mut hints = BindlessHints::default();
    hints.push_table_range(&heap, &heap, 0, 2, Work::Draws);
    let mut hint_scan = HeapDrawScan::new_fast(t.host.memory(), true);
    hint_scan.visit_hints(&t, &hints);
    assert_eq!(hint_scan.found_sorted_by_work(), expected, "hints scan direct-guest discovery");

    // ensure_sources_with_fast classifies direct-guest buffer slots as non-texture cleanly.
    let s_on = t.ensure_sources_with_fast(&heap, &[0, 1], "direct_guest", 1, Work::Draws, Some(false), FastMode::On);
    assert_eq!(s_on.textures, 0);
    let s_verify = t.ensure_sources_with_fast(&heap, &[0, 1], "direct_guest", 1, Work::Draws, Some(false), FastMode::Verify);
    assert_eq!(s_verify.textures, 0);

    // HeldDeps must detect an in-place overwrite of a direct-guest slot (bytes 0..8 stay at the
    // same sentinel `[VIEW_TAG, u32::MAX]`).
    let (bufs, deps) = t.fresh_found_for_tests(&list, HeldHashMode::Fast);
    assert!(t.held_unchanged_for_tests(&bufs, &deps), "deps valid before direct-guest slot rewrite");
    let cbv2_view = View::Constant(pool.va(cb2_off), 256);
    assert!(try_record_direct_guest_in(at, &cbv2_view, &pools));
    assert!(!t.held_unchanged_for_tests(&bufs, &deps), "in-place direct-guest rewrite must invalidate HeldDeps");

    let mut after_scan = HeapDrawScan::new_fast(t.host.memory(), true);
    after_scan.visit_native_list(&t, &list);
    assert_eq!(after_scan.found_sorted_by_work(), [vec![(at, vec![11, 14])], vec![]]);

    drop(views);
}

#[test]
fn build_detile_plan_matches_layout_detile_bit_for_bit() {
    use super::super::textures::{build_detile_plan, eval_detile_offset};
    use baremetal_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

    let cases: &[(u32, u32, u32, u32, u32, u32, u32, Swizzle, PipeConfig, u32, usize)] = &[
        // (w, h, array, mips, elem_bytes, block, dxgi_fmt, swizzle, pipe_cfg, pipe_bank, skip)
        (256, 192, 1, 5, 1, 1, 61, Swizzle(25), PipeConfig::SERIES_X, 0x3A, 0),
        (130, 75, 2, 4, 2, 1, 54, Swizzle(26), PipeConfig::SERIES_S, 0x15, 0),
        (128, 96, 1, 3, 2, 1, 115, Swizzle(25), PipeConfig::SERIES_X, 0x0C, 0),
        (256, 256, 1, 6, 4, 1, 28, Swizzle(24), PipeConfig::SERIES_X, 0x7E, 0),
        (128, 128, 2, 5, 4, 1, 28, Swizzle(9), PipeConfig::SERIES_X, 0x00, 1),
        (96, 80, 2, 4, 8, 1, 16, Swizzle(25), PipeConfig::SERIES_S, 0x22, 0),
        (64, 48, 2, 4, 16, 1, 2, Swizzle(26), PipeConfig::SERIES_X, 0x4B, 0),
        // Thin skinny texture with mip tail beyond mip 0 width
        (32, 1024, 1, 8, 4, 1, 28, Swizzle(25), PipeConfig::SERIES_X, 0x19, 0),
        // 4KB XOR mode
        (128, 128, 1, 4, 4, 1, 28, Swizzle(21), PipeConfig::SERIES_X, 0x07, 0),
        // BC1 (8B), BC4 (8B), BC5 (16B), BC7 (16B) with full mip chains down to 1x1
        (256, 256, 1, 9, 8, 4, 71, Swizzle(25), PipeConfig::SERIES_X, 0x42, 0),
        (256, 128, 2, 7, 8, 4, 80, Swizzle(26), PipeConfig::SERIES_S, 0x11, 0),
        (128, 96, 1, 7, 16, 4, 83, Swizzle(25), PipeConfig::SERIES_X, 0x28, 0),
        (256, 256, 2, 9, 16, 4, 98, Swizzle(25), PipeConfig::SERIES_X, 0x5D, 1),
    ];

    for &(w, h, array, mips, elem_bytes, block, fmt, swizzle, cfg, pipe_bank, skip) in cases {
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: array,
            mips,
            element_bytes: elem_bytes,
            block,
            samples: 1,
            swizzle,
        };
        let layout = Layout::new_for(&desc, cfg)
            .expect("valid layout")
            .with_pipe_bank_xor(pipe_bank, cfg);
        let tiled_len = layout.size as usize;
        let mut tiled = vec![0u8; tiled_len];
        for (i, b) in tiled.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7) ^ 0x5A) & 0xff) as u8;
        }

        let (plan, mask) = build_detile_plan(
            &layout,
            Dimension::Tex2d,
            fmt,
            tiled_len,
            u32::MAX,
            skip,
            true,
            |s, e| tiled[s..e].iter().all(|&b| b == 0),
        )
        .unwrap_or_else(|| panic!("expected DetilePlan for {w}x{h}x{array} mips={mips} bpe={elem_bytes} swz={swizzle:?}"));

        assert_eq!(plan.rotate_b4g4r4a4, fmt == 115);
        assert_eq!(plan.mips.len(), (mips as usize - skip) * array as usize);
        for m in skip as u32..mips {
            assert_ne!(mask & (1u32 << m), 0);
        }

        // Verify plan detiles bit-exact against Layout::detile for every element of every mip/slice.
        let bpe = elem_bytes as usize;
        for dm in &plan.mips {
            let src_mip = (dm.host_mip + skip) as u32;
            let row = dm.elem_w as usize * bpe;
            let slice_pitch = row * dm.elem_h as usize;
            let mut ref_lin = vec![0u8; slice_pitch];
            layout
                .detile(&tiled, src_mip, dm.host_slice as u32, &mut ref_lin, row, slice_pitch)
                .expect("reference detile");
            if fmt == 115 {
                for chunk in ref_lin.chunks_exact_mut(2) {
                    let r = u16::from_le_bytes([chunk[0], chunk[1]]).rotate_left(4);
                    chunk.copy_from_slice(&r.to_le_bytes());
                }
            }
            let mut plan_lin = vec![0u8; slice_pitch];
            for y in 0..dm.elem_h {
                for x in 0..dm.elem_w {
                    let src_off = eval_detile_offset(&plan, dm, x, y) as usize;
                    let dst_off = y as usize * row + x as usize * bpe;
                    plan_lin[dst_off..dst_off + bpe].copy_from_slice(&tiled[src_off..src_off + bpe]);
                    if plan.rotate_b4g4r4a4 {
                        let r = u16::from_le_bytes([plan_lin[dst_off], plan_lin[dst_off + 1]]).rotate_left(4);
                        plan_lin[dst_off..dst_off + 2].copy_from_slice(&r.to_le_bytes());
                    }
                }
            }
            assert_eq!(
                plan_lin, ref_lin,
                "plan vs Layout::detile mismatch for {w}x{h} bpe={elem_bytes} swz={swizzle:?} mip={src_mip} slice={}",
                dm.host_slice
            );
        }
    }
}

#[test]
fn gpu_detile_dispatch_hook_routes_and_falls_back_cleanly() {
    use super::super::textures::eval_detile_offset;
    use baremetal_backend::backend::{ComputeBackend, RootLayout, Submission};
    use baremetal_backend::resources::{
        BufferEntry, DetilePlan, Format, GraphicsBackend, HeapKind, PassSubmission, PresentBackend,
        RenderPipelineDesc, ResourceBackend, SamplerDesc, SubmitFailure, TextureDesc, ViewDesc,
    };
    use baremetal_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    #[derive(Clone)]
    struct MockBuf {
        base: usize,
        len: usize,
    }

    struct MockDetileBackend {
        allow_detile: Cell<bool>,
        detile_calls: Cell<usize>,
        cpu_uploads: Cell<usize>,
        host_buf_allocs: Cell<usize>,
        next_tex: Cell<usize>,
        tex_data: RefCell<HashMap<(usize, usize, usize), Vec<u8>>>,
    }

    impl MockDetileBackend {
        fn new(allow_detile: bool) -> Self {
            Self {
                allow_detile: Cell::new(allow_detile),
                detile_calls: Cell::new(0),
                cpu_uploads: Cell::new(0),
                host_buf_allocs: Cell::new(0),
                next_tex: Cell::new(1),
                tex_data: RefCell::new(HashMap::new()),
            }
        }
    }

    impl ComputeBackend for MockDetileBackend {
        type Buffer = MockBuf;
        type Queue = ();
        type Heap = ();
        type Pipeline = ();
        type Fence = Cell<u64>;

        fn create_queue(&self) -> Result<(), String> { Ok(()) }
        fn create_fence(&self, v: u64) -> Result<Self::Fence, String> { Ok(Cell::new(v)) }
        fn wrap_title_memory(&self, base: *mut u8, len: usize) -> Result<Self::Buffer, String> {
            Ok(MockBuf { base: base as usize, len })
        }
        fn host_buffer(&self, len: usize) -> Result<(Self::Buffer, *mut u8), String> {
            self.host_buf_allocs.set(self.host_buf_allocs.get() + 1);
            let mut b = vec![0u8; len].into_boxed_slice();
            let ptr = b.as_mut_ptr();
            std::mem::forget(b);
            Ok((MockBuf { base: ptr as usize, len }, ptr))
        }
        fn gpu_address(&self, _: &Self::Buffer, p: *const u8) -> u64 { p as u64 }
        fn create_compute_pipeline(&self, _: &[u8]) -> Result<(), String> { Ok(()) }
        fn create_compute_pipeline_with(&self, _: &[u8], _: &RootLayout) -> Result<(), String> { Ok(()) }
        fn submit(&self, _: &(), _: &Submission<'_, Self>) -> Result<(), String> { Ok(()) }
        fn signal(&self, f: &Self::Fence, v: u64) { f.set(v); }
        fn completed(&self, f: &Self::Fence) -> u64 { f.get() }
        fn wait(&self, f: &Self::Fence, v: u64, _: u64) -> bool { f.get() >= v }
    }

    impl ResourceBackend for MockDetileBackend {
        type Texture = usize;
        type Sampler = ();

        fn create_heap(&self, _: HeapKind, _: usize) -> Result<(), String> { Ok(()) }
        fn heap_address(&self, _: &(), _: usize) -> u64 { 0 }
        fn write_buffer(&self, _: &(), _: usize, _: &Self::Buffer, _: *const u8, _: u32) {}
        fn write_texture(&self, _: &(), _: usize, _: &usize, _: f32) {}
        fn write_sampler(&self, _: &(), _: usize, _: &(), _: f32) {}
        fn clear_entry(&self, _: &(), _: usize) {}
        fn create_texture(&self, _: &TextureDesc) -> Result<usize, String> {
            let id = self.next_tex.get();
            self.next_tex.set(id + 1);
            Ok(id)
        }
        fn create_texture_view(&self, t: &usize, _: &ViewDesc) -> Result<usize, String> { Ok(*t) }
        fn create_texture_over_memory(
            &self,
            _: &Self::Buffer,
            _: *const u8,
            desc: &TextureDesc,
            _: usize,
        ) -> Result<usize, String> {
            self.create_texture(desc)
        }
        fn linear_alignment(&self, _: Format) -> usize { 256 }
        fn upload_texture(&self, tex: &usize, mip: usize, slice: usize, data: &[u8], _: usize, _: usize) {
            self.cpu_uploads.set(self.cpu_uploads.get() + 1);
            self.tex_data.borrow_mut().insert((*tex, mip, slice), data.to_vec());
        }
        const UPLOAD_TEXTURE_ROWS: bool = true;
        fn upload_texture_rows(
            &self,
            _: &usize,
            _: (usize, usize),
            _: std::ops::Range<usize>,
            _: &[u8],
            _: usize,
        ) {
            self.cpu_uploads.set(self.cpu_uploads.get() + 1);
        }
        const DETILE_FROM_POOL: bool = true;
        fn detile_from_pool(
            &self,
            buffer: &Self::Buffer,
            title: *const u8,
            tex: &usize,
            plan: &DetilePlan,
        ) -> bool {
            self.detile_calls.set(self.detile_calls.get() + 1);
            if !self.allow_detile.get() {
                return false;
            }
            let off = (title as usize).checked_sub(buffer.base).expect("title inside pool buffer");
            assert!(off + plan.tiled_size <= buffer.len);
            let src = unsafe { std::slice::from_raw_parts(title, plan.tiled_size) };
            let bpe = plan.element_bytes as usize;
            for dm in &plan.mips {
                let row = dm.elem_w as usize * bpe;
                let mut out = vec![0u8; row * dm.elem_h as usize];
                for y in 0..dm.elem_h {
                    for x in 0..dm.elem_w {
                        let s = eval_detile_offset(plan, dm, x, y) as usize;
                        let d = y as usize * row + x as usize * bpe;
                        out[d..d + bpe].copy_from_slice(&src[s..s + bpe]);
                    }
                }
                self.tex_data.borrow_mut().insert((*tex, dm.host_mip, dm.host_slice), out);
            }
            true
        }
        fn read_texture(&self, _: &usize, _: usize, _: usize, _: &mut [u8], _: usize, _: usize) {}
        fn create_sampler(&self, _: &SamplerDesc) -> Result<(), String> { Ok(()) }
        fn write_buffer_batch(&self, _: &(), _: &[BufferEntry<std::rc::Rc<Self::Buffer>>]) {}
    }

    impl GraphicsBackend for MockDetileBackend {
        type RenderPipeline = ();
        fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> { Ok(()) }
        fn submit_passes(&self, _: &(), _: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> { Ok(()) }
    }

    impl PresentBackend for MockDetileBackend {
        type Surface = ();
        fn create_surface(&self, _: *mut std::ffi::c_void) -> Result<(), String> { Ok(()) }
        fn present(&self, _: &(), _: &(), _: &[&usize]) -> Result<(), String> { Ok(()) }
    }

    impl crate::native::host::DescriptorBackend for MockDetileBackend {
        type Descriptor = ();
        type HeapWriter<'a> = crate::native::host::DirectHeapWriter<'a, Self>;
        fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
            crate::native::host::DirectHeapWriter::new(self, heap)
        }
        fn capture_descriptor(&self, _: &(), _: usize) {}
        fn write_descriptor(&self, _: &(), _: usize, _: &()) {}
    }

    let backend = MockDetileBackend::new(true);
    let mut title = Title::new(backend, Default::default());
    let pools = title.host.memory();

    // Map a 1 MiB persistent pool directly over a host allocation (va == host address so
    // CPU fallback `read_into` / `safe_read` reads the exact same bytes).
    let mut backing = vec![0u8; 1 << 20];
    let pool_base = backing.as_ptr() as usize;
    let pool_info = PoolInfo { id: 9201, base: pool_base, len: backing.len(), memory_entry: None };
    pools.pool_created(&pool_info);
    pools.mapped(pool_base, backing.len(), &pool_info, 0);

    let make_info = |offset: usize, w: u32, h: u32, swizzle: Swizzle| -> crate::native::textures::TextureInfo {
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle,
        };
        let layout = Layout::new_for(&desc, PipeConfig::SERIES_X).expect("layout");
        crate::native::textures::TextureInfo {
            memory: (pool_base + offset) as *const u8,
            size: layout.size as usize,
            width: w,
            height: h,
            depth_or_layers: 1,
            format: 28, // R8G8B8A8_UNORM
            dimension: Dimension::Tex2d,
            flags: 0,
            layout,
        }
    };

    // 1. Persistent pool texture >= 16 KiB (128x128 RGBA8 = 64 KiB, SW_64KB_S_X) -> GPU detile path.
    let big_off = 0usize;
    let big_info = make_info(big_off, 128, 128, Swizzle(25));
    assert!(big_info.size >= 16 * 1024);
    for (i, b) in backing[big_off..big_off + big_info.size].iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37) ^ (i >> 5) ^ 0xA3) & 0xff) as u8;
    }
    let big_key = 0x1001usize;
    title.texture_created(big_key, big_info.clone());
    title.realize(big_key);
    title.sync_textures();
    assert_eq!(title.host.backend.detile_calls.get(), 1, "big persistent pool texture uses GPU detile");
    assert_eq!(title.host.backend.cpu_uploads.get(), 0, "big texture skips CPU upload");
    assert_eq!(title.textures[&big_key].uploads, 1);

    // Compare GPU-detiled bytes with CPU reference `Layout::detile`.
    let big_tex_id = *title.textures[&big_key].texture;
    let gpu_pixels = title.host.backend.tex_data.borrow()[&(big_tex_id, 0, 0)].clone();
    let mut cpu_ref = vec![0u8; 128 * 128 * 4];
    big_info
        .layout
        .detile(&backing[big_off..big_off + big_info.size], 0, 0, &mut cpu_ref, 128 * 4, 128 * 128 * 4)
        .unwrap();
    assert_eq!(gpu_pixels, cpu_ref, "GPU detile hook matches CPU reference bit-for-bit");

    // Re-syncing unchanged big texture skips both GPU detile and CPU upload.
    title.sync_textures();
    assert_eq!(title.host.backend.detile_calls.get(), 1);
    assert_eq!(title.host.backend.cpu_uploads.get(), 0);

    // 2. Tiny texture < 16 KiB (16x16 RGBA8, SW_256B_S = 1 KiB) -> stays on CPU NEON path.
    let tiny_off = 128 * 1024;
    let tiny_info = make_info(tiny_off, 16, 16, Swizzle(1));
    assert!(tiny_info.size < 16 * 1024);
    backing[tiny_off..tiny_off + tiny_info.size].fill(0x5C);
    let tiny_key = 0x1002usize;
    title.texture_created(tiny_key, tiny_info);
    title.realize(tiny_key);
    title.sync_textures();
    assert_eq!(title.host.backend.detile_calls.get(), 1, "tiny <16KiB texture must stay on CPU NEON");
    assert_eq!(title.host.backend.cpu_uploads.get(), 1, "tiny texture uploaded on CPU");

    // 3. Partial-hole texture (>= 16 KiB with second half unmapped in pool) -> stays on CPU NEON path
    // and must never trigger a transient `host.span()` buffer allocation.
    let partial_off = 256 * 1024;
    let partial_info = make_info(partial_off, 128, 128, Swizzle(25));
    backing[partial_off..partial_off + partial_info.size].fill(0x33);
    let partial_key = 0x1003usize;
    title.texture_created(partial_key, partial_info);
    title.realize(partial_key);
    pools.unmapped(pool_base + partial_off + 32 * 1024, 32 * 1024);
    title.sync_textures();
    assert_eq!(title.host.backend.detile_calls.get(), 1, "partial-hole texture must stay on CPU NEON");
    assert_eq!(title.host.backend.cpu_uploads.get(), 2, "partial texture uploaded on CPU");
    assert_eq!(title.host.backend.host_buf_allocs.get(), 0, "partial-hole texture must not allocate a transient span buffer");

    // 4. Backend returning `false` from `detile_from_pool` falls back cleanly to CPU NEON upload.
    title.host.backend.allow_detile.set(false);
    let fb_off = 384 * 1024;
    let fb_info = make_info(fb_off, 128, 128, Swizzle(25));
    for (i, b) in backing[fb_off..fb_off + fb_info.size].iter_mut().enumerate() {
        *b = ((i.wrapping_mul(19) ^ 0x77) & 0xff) as u8;
    }
    let fb_key = 0x1004usize;
    title.texture_created(fb_key, fb_info.clone());
    title.realize(fb_key);
    title.sync_textures();
    assert_eq!(title.host.backend.detile_calls.get(), 2, "attempted GPU detile before fallback");
    assert_eq!(title.host.backend.cpu_uploads.get(), 3, "fell back cleanly to CPU upload");
    let fb_tex_id = *title.textures[&fb_key].texture;
    let fb_pixels = title.host.backend.tex_data.borrow()[&(fb_tex_id, 0, 0)].clone();
    let mut fb_ref = vec![0u8; 128 * 128 * 4];
    fb_info
        .layout
        .detile(&backing[fb_off..fb_off + fb_info.size], 0, 0, &mut fb_ref, 128 * 4, 128 * 128 * 4)
        .unwrap();
    assert_eq!(fb_pixels, fb_ref, "fallback CPU upload matches reference bit-for-bit");

    // 5. Under `TEXTURE_WRITE_WATCH=1`, initial full upload uses GPU detile and records the
    //    write-watch baseline so a subsequent hinted partial write uses CPU row-band upload.
    #[cfg(target_os = "macos")]
    {
        use crate::native::textures::write_watch::{Mode, with_test_mode};
        title.host.backend.allow_detile.set(true);
        with_test_mode(Mode::On, || {
            let ww_off = 512 * 1024;
            let ww_info = make_info(ww_off, 128, 128, Swizzle(25));
            for (i, b) in backing[ww_off..ww_off + ww_info.size].iter_mut().enumerate() {
                *b = ((i.wrapping_mul(13) ^ 0x5A) & 0xff) as u8;
            }
            let ww_key = 0x1005usize;
            title.texture_created(ww_key, ww_info.clone());
            title.realize(ww_key);
            let detiles_before = title.host.backend.detile_calls.get();
            let cpu_before = title.host.backend.cpu_uploads.get();
            title.sync_textures();
            assert_eq!(
                title.host.backend.detile_calls.get(),
                detiles_before + 1,
                "initial full upload under TEXTURE_WRITE_WATCH=1 must still use GPU detile"
            );
            assert_eq!(title.host.backend.cpu_uploads.get(), cpu_before);

            // Reported partial write over a single texel -> routes to CPU write_watch row-band upload.
            let texel_off = ww_info.layout.offset(0, 17, 64, 0).unwrap() as usize;
            backing[ww_off + texel_off..ww_off + texel_off + 4].copy_from_slice(&[1, 2, 3, 4]);
            crate::native::note_texture_write(pool_base + ww_off + texel_off, 4);
            title.sync_dirty();
            assert_eq!(
                title.host.backend.detile_calls.get(),
                detiles_before + 1,
                "hinted partial write with baseline must route to CPU write_watch row-band upload"
            );
            assert!(
                title.host.backend.cpu_uploads.get() > cpu_before,
                "hinted partial write uploaded dirty row band on CPU"
            );
        });
    }

    pools.pool_released(&pool_info);
    drop(backing);
}

#[cfg(target_os = "macos")]
#[test]
fn make_for_heap_read_reregisters_placed_texture_dropped_from_host() {
    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();

    let key = budget_placed(&mut t, &pool, 0, 32, 0x55);
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, at + 12 * 32), key);
    assert!(t.host.mirror(at + 12 * 32).unwrap());
    assert_eq!(heap.shows_at(12), Some(key));

    // Simulate asymmetric host release while `Title::textures` still tracks `key` (the exact
    // `placed=true covered=false evicted=false mir="mir=none" shown_now=false` state).
    t.host.release_resource(key);
    assert!(t.host.texture_at(key).is_none());
    assert!(!t.host.mirror_index(&heap, 12));
    assert_eq!(t.host.entry_mirror_status(&heap, 12, Some(key)).1, "mir=none");

    t.make_for_heap_read(key, Some((pool.va(0), words)));
    assert!(t.host.texture_at(key).is_some(), "realize must re-register owned texture in host");
    let now = t.host.mirror_index(&heap, 12) && heap.shows_at(12) == Some(key);
    assert!(now, "mirror_index must recover placed slot instead of staying shown_now=false");
    assert_eq!(t.host.entry_mirror_status(&heap, 12, Some(key)).1, "mir=ok");
}

#[cfg(target_os = "macos")]
#[test]
fn make_for_heap_read_realizes_placed_texture_with_unmapped_leading_mips() {
    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();

    // Place a 512x512 multi-mip BC7 texture at a VA whose mip 0 at `base` is NOT mapped yet,
    // while its coarse mip tail near the end IS mapped in `pool` (streamed shoreline/terrain).
    let base = pool.va(0).wrapping_sub(64 * 1024);
    let res = crate::resource::test_texture_at(base, (512, 512), 10, 98, Swizzle::SW_64KB_D.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    let info = crate::resource::placed_info(base, &words).expect("valid BC7 placed info");
    assert!(info.size > 64 * 1024, "texture must extend into mapped pool tail");
    assert!(t.host.memory().resolve(base, 1).is_none(), "leading mip 0 at base is unmapped");
    assert!(
        t.host.memory().first_pool_in(base, info.size as u64).is_some(),
        "coarse mip tail overlaps mapped pool"
    );

    let key = placed_srv(base, &words, at + 14 * 32);
    assert!(t.host.texture_at(key).is_none());
    t.make_for_heap_read(key, Some((base, words)));
    assert!(
        t.host.texture_at(key).is_some(),
        "make_for_heap_read must realize sparse placed texture via first_pool_in"
    );
    let now = t.host.mirror_index(&heap, 14) && heap.shows_at(14) == Some(key);
    assert!(now, "sparse placed texture must mirror to mir=ok instead of staying shown_now=false");
    assert_eq!(t.host.entry_mirror_status(&heap, 14, Some(key)).1, "mir=ok");
}

#[cfg(target_os = "macos")]
#[test]
fn make_for_heap_read_aliases_placed_srv_over_placed_gpu_written_and_realizes_non_pool() {
    use crate::native::textures::{placed_key, switch};
    let _share = switch::force(switch::SHARE);
    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();

    // 1. Placed GPU-written texture (UAV flag=4) at `pool.va(0)` + placed SRV (flags=0) at the
    //    exact same address -> distinct `placed_key`s. `alias_placed` must share the live placed
    //    GPU-written host texture instead of falling through to `overlaps_live_gpu_written` (`mir=none`).
    let uav_res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 4);
    let uav_words = crate::resource::texture_desc(uav_res).unwrap();
    let uav_info = crate::resource::placed_info(pool.va(0), &uav_words).unwrap();
    let uav_key = placed_key(pool.va(0), &uav_words);
    let pool_id = t.host.memory().resolve(pool.va(0), 1).expect("mapped pool").0.id;
    t.placed_view(pool.va(0), uav_key, pool_id, uav_info, true);
    t.gpu_written(uav_key);
    assert!(t.host.texture_at(uav_key).is_some());

    let srv_res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let srv_words = crate::resource::texture_desc(srv_res).unwrap();
    let srv_key = placed_srv(pool.va(0), &srv_words, at + 16 * 32);
    assert_ne!(srv_key, uav_key);

    t.make_for_heap_read(srv_key, Some((pool.va(0), srv_words)));
    assert!(
        t.host.texture_at(srv_key).is_some(),
        "placed SRV over same-address placed GPU-written texture must alias instead of staying mir=none"
    );
    let now = t.host.mirror_index(&heap, 16) && heap.shows_at(16) == Some(srv_key);
    assert!(now);
    assert_eq!(t.host.entry_mirror_status(&heap, 16, Some(srv_key)).1, "mir=ok");

    // 2. Live readable non-pool placed texture (outside PoolTable) must realize cleanly instead
    //    of returning early from `first_pool_in == None` and staying `mir=none`.
    let non_pool_mem = vec![0x7Au8; 64 * 1024];
    let np_va = non_pool_mem.as_ptr() as u64;
    assert!(t.host.memory().first_pool_in(np_va, non_pool_mem.len() as u64).is_none());
    let np_res = crate::resource::test_texture_at(np_va, (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let np_words = crate::resource::texture_desc(np_res).unwrap();
    let np_key = placed_srv(np_va, &np_words, at + 18 * 32);

    t.make_for_heap_read(np_key, Some((np_va, np_words)));
    assert!(
        t.host.texture_at(np_key).is_some(),
        "readable non-pool placed texture must realize in make_for_heap_read"
    );
    let np_now = t.host.mirror_index(&heap, 18) && heap.shows_at(18) == Some(np_key);
    assert!(np_now);
    assert_eq!(t.host.entry_mirror_status(&heap, 18, Some(np_key)).1, "mir=ok");

    drop(non_pool_mem);
}

#[cfg(target_os = "macos")]
#[test]
fn make_for_heap_read_aliases_depth_and_castable_placed_views_and_realizes_sparse_non_pool_tail() {
    use crate::native::textures::{placed_key, switch};
    let _share = switch::force(switch::SHARE);
    let Some((mut t, pool)) = budget_title() else { return };
    let views = vec![0u32; 64 * 8];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 64).unwrap();

    // 1. Placed R32_FLOAT SRV over live D32_FLOAT depth target at same address must alias cleanly
    //    instead of hitting overlaps_live_gpu_written and staying mir=none.
    let d32_va = pool.va(0);
    let d32_res = crate::resource::test_texture_at(d32_va, (32, 32), 1, 40, Swizzle::LINEAR.0, 2);
    let d32_info = crate::resource::texture_info(d32_res).unwrap();
    let d32_key = d32_res as usize;
    t.texture_created(d32_key, d32_info);
    assert!(t.realize(d32_key));
    let r32f_res = crate::resource::test_texture_at(d32_va, (32, 32), 1, 41, Swizzle::LINEAR.0, 0);
    let r32f_words = crate::resource::texture_desc(r32f_res).unwrap();
    let r32f_key = placed_srv(d32_va, &r32f_words, at + 20 * 32);
    t.make_for_heap_read(r32f_key, Some((d32_va, r32f_words)));
    assert!(t.host.texture_at(r32f_key).is_some(), "placed R32_FLOAT SRV over D32_FLOAT must alias");
    assert!(t.host.mirror_index(&heap, 20) && heap.shows_at(20) == Some(r32f_key));
    assert_eq!(t.host.entry_mirror_status(&heap, 20, Some(r32f_key)).1, "mir=ok");

    // 2. Placed R32_FLOAT SRV over live GPU-written R32_UINT UAV at same address must alias cleanly
    //    (same 32-bit uncompressed format group, Metal-view-compatible).
    let uav_va = pool.va(64 * 1024);
    let uav_res = crate::resource::test_texture_at(uav_va, (32, 32), 1, 42, Swizzle::LINEAR.0, 4);
    let uav_info = crate::resource::texture_info(uav_res).unwrap();
    let uav_key = uav_res as usize;
    t.texture_created(uav_key, uav_info);
    assert!(t.realize(uav_key));
    t.gpu_written(uav_key);
    let cast_res = crate::resource::test_texture_at(uav_va, (32, 32), 1, 41, Swizzle::LINEAR.0, 0);
    let cast_words = crate::resource::texture_desc(cast_res).unwrap();
    let cast_key = placed_srv(uav_va, &cast_words, at + 22 * 32);
    t.make_for_heap_read(cast_key, Some((uav_va, cast_words)));
    assert!(t.host.texture_at(cast_key).is_some(), "placed R32_FLOAT SRV over R32_UINT UAV must alias");
    assert!(t.host.mirror_index(&heap, 22) && heap.shows_at(22) == Some(cast_key));
    assert_eq!(t.host.entry_mirror_status(&heap, 22, Some(cast_key)).1, "mir=ok");

    // Negative control: packed 16-bit B4G4R4A4 (115) over R16_UINT (57) must NOT alias.
    let p16_va = pool.va(128 * 1024);
    let p16_res = crate::resource::test_texture_at(p16_va, (32, 32), 1, 57, Swizzle::LINEAR.0, 4);
    let p16_info = crate::resource::texture_info(p16_res).unwrap();
    let p16_key = p16_res as usize;
    t.texture_created(p16_key, p16_info);
    assert!(t.realize(p16_key));
    t.gpu_written(p16_key);
    let bad_res = crate::resource::test_texture_at(p16_va, (32, 32), 1, 115, Swizzle::LINEAR.0, 0);
    let bad_words = crate::resource::texture_desc(bad_res).unwrap();
    let bad_key = placed_key(p16_va, &bad_words);
    t.make_for_heap_read(bad_key, Some((p16_va, bad_words)));
    assert!(
        t.host.texture_at(bad_key).is_none(),
        "packed B4G4R4A4 over R16_UINT must fail closed instead of unsafe Metal format cast"
    );

    // 3. Non-pool sparse placed texture with unreadable leading mip 0 (NO_ACCESS) and readable
    //    coarse mip tail must realize via tail probe instead of staying mir=none.
    use baremetal_platform::mem::{Protect, protect};
    let page_len = 512 * 1024usize;
    let guard_len = 64 * 1024usize;
    let sparse_mem = Alias::new(page_len).expect("anonymous sparse test mapping");
    // SAFETY: `guard_len` is page-aligned and within `[sparse_mem.alias, sparse_mem.alias + page_len)`.
    unsafe { protect(sparse_mem.alias, guard_len, Protect::NO_ACCESS).unwrap() };
    let sparse_va = sparse_mem.alias as u64;
    let sp_res = crate::resource::test_texture_at(sparse_va, (512, 512), 10, 98, Swizzle::SW_64KB_D.0, 0);
    let sp_words = crate::resource::texture_desc(sp_res).unwrap();
    let sp_info = crate::resource::placed_info(sparse_va, &sp_words).unwrap();
    assert!(sp_info.size > guard_len && sp_info.size <= page_len);
    let mut b0 = [0u8; 1];
    assert!(!crate::native::safe_read(sparse_va as *const u8, &mut b0), "mip 0 at base is NO_ACCESS");
    let sp_key = placed_srv(sparse_va, &sp_words, at + 24 * 32);
    t.make_for_heap_read(sp_key, Some((sparse_va, sp_words)));
    assert!(
        t.host.texture_at(sp_key).is_some(),
        "non-pool sparse placed texture with readable coarse tail must realize"
    );
    assert!(t.host.mirror_index(&heap, 24) && heap.shows_at(24) == Some(sp_key));
    assert_eq!(t.host.entry_mirror_status(&heap, 24, Some(sp_key)).1, "mir=ok");
    // SAFETY: restore protection before `Alias` drops.
    unsafe { protect(sparse_mem.alias, guard_len, Protect::READ_WRITE).unwrap() };
    drop(sparse_mem);
}

#[cfg(target_os = "macos")]
#[test]
fn non_placed_mir_none_recovers_via_remirror_and_make_for_heap_read() {
    use crate::descriptor::View;
    use crate::native::textures::bake::{FastMode, Work};
    let Some((mut t, pool)) = budget_title() else {
        return;
    };
    let slots = vec![0u32; 8 * 32];
    let at = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 32).unwrap();

    // 1. Non-placed texture (`placed=false`) already owned in `Title` whose host mapping was
    //    released (`release_resource` -> `mir=none`): `realize(key)` must re-register AND remirror
    //    known/gone slots immediately instead of leaving them `mir=none` until draw time.
    let res1 = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let info1 = crate::resource::texture_info(res1).unwrap();
    let key1 = res1 as usize;
    t.texture_created(key1, info1);
    assert!(t.realize(key1));
    crate::descriptor::record(at + 4 * 32, View::Shader(key1, None));
    assert!(t.host.mirror_index(&heap, 4) && heap.shows_at(4) == Some(key1));
    t.host.forget_resource(key1);
    assert!(t.host.texture_at(key1).is_none());
    assert!(!t.host.mirror_index(&heap, 4));
    assert_eq!(t.host.entry_mirror_status(&heap, 4, Some(key1)).1, "mir=none");

    assert!(t.realize(key1));
    assert!(t.host.texture_at(key1).is_some());
    assert_eq!(
        t.host.entry_mirror_status(&heap, 4, Some(key1)).1,
        "mir=ok",
        "realize() re-registration must remirror non-placed texture slots out of mir=none"
    );
    assert_eq!(heap.shows_at(4), Some(key1));

    // 2. Non-placed texture (`placed=false`) written into a bindless slot without a prior
    //    `texture_created`/`pending` entry (`mir=none`): `ensure_sources_with_fast` must recover
    //    its `TextureInfo` via `make_for_heap_read`, realize it, mirror it, and cache the hit.
    let res2 = crate::resource::test_texture_at(pool.va(64 * 1024), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let key2 = res2 as usize;
    crate::descriptor::record(at + 6 * 32, View::Shader(key2, None));
    assert_eq!(t.host.entry_mirror_status(&heap, 6, Some(key2)).1, "mir=none");
    let first = t.ensure_sources_with_fast(&heap, &[6], "non_placed_none", 1, Work::Draws, None, FastMode::On);
    assert_eq!(first.made, 1);
    assert_eq!(first.still_null, 0);
    assert_eq!(heap.shows_at(6), Some(key2));
    assert_eq!(t.host.entry_mirror_status(&heap, 6, Some(key2)).1, "mir=ok");
    let second = t.ensure_sources_with_fast(&heap, &[6], "non_placed_none", 1, Work::Draws, None, FastMode::On);
    assert_eq!(second.null, 0, "subsequent bindless draw must hit dense cache with zero mir=none");
    drop(slots);
}

#[cfg(target_os = "macos")]
#[test]
fn bindless_rec_stale_remirrors_placed_and_non_placed_textures_to_shown_now_true() {
    use crate::descriptor::View;
    use crate::native::textures::bake::{FastMode, Work};
    let Some((mut t, pool)) = budget_title() else {
        return;
    };
    let slots = vec![0u32; 8 * 32];
    let at = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 32).unwrap();

    // Seed bindless slot 10 with non-placed texture A.
    let res_a = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let key_a = res_a as usize;
    t.texture_created(key_a, crate::resource::texture_info(res_a).unwrap());
    assert!(t.realize(key_a));
    crate::descriptor::record(at + 10 * 32, View::Shader(key_a, None));
    assert!(t.host.mirror_index(&heap, 10) && heap.shows_at(10) == Some(key_a));

    // 1. Overwrite slot 10 with non-placed texture B (`placed=false, mir=rec_stale`).
    let res_b = crate::resource::test_texture_at(pool.va(32 * 1024), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let key_b = res_b as usize;
    t.texture_created(key_b, crate::resource::texture_info(res_b).unwrap());
    assert!(t.realize(key_b));
    crate::descriptor::record(at + 10 * 32, View::Shader(key_b, None));
    assert_eq!(t.host.entry_mirror_status(&heap, 10, Some(key_b)).1, "mir=rec_stale");
    let got_b = t.ensure_sources_with_fast(&heap, &[10], "rec_stale_np", 1, Work::Dispatches, None, FastMode::On);
    assert_eq!(got_b.made, 1);
    assert_eq!(got_b.still_null, 0);
    assert_eq!(heap.shows_at(10), Some(key_b));
    assert_eq!(t.host.entry_mirror_status(&heap, 10, Some(key_b)).1, "mir=ok");

    // 2. Overwrite slot 10 with an unrealized placed texture C (`placed=true, mir=rec_stale`):
    //    `ensure_sources_with_fast` must realize C and re-mirror slot 10 (`shown_now=true`),
    //    preventing repeat `mir=rec_stale` storms (`null_sources=8193`).
    let pl_va = pool.va(64 * 1024);
    let pl_res = crate::resource::test_texture_at(pl_va, (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let pl_words = crate::resource::texture_desc(pl_res).unwrap();
    let pl_key = placed_srv(pl_va, &pl_words, at + 10 * 32);
    assert_eq!(t.host.entry_mirror_status(&heap, 10, Some(pl_key)).1, "mir=rec_stale");
    let got_c = t.ensure_sources_with_fast(&heap, &[10], "rec_stale_pl", 1, Work::Draws, None, FastMode::On);
    assert_eq!(got_c.made, 1);
    assert_eq!(got_c.still_null, 0);
    assert_eq!(heap.shows_at(10), Some(pl_key));
    assert_eq!(t.host.entry_mirror_status(&heap, 10, Some(pl_key)).1, "mir=ok");
    let repeat_c = t.ensure_sources_with_fast(&heap, &[10], "rec_stale_pl", 1, Work::Draws, None, FastMode::On);
    assert_eq!(repeat_c.null, 0, "re-mirrored placed rec_stale slot must not re-warn on next draw");
    drop(slots);
}

#[cfg(target_os = "macos")]
#[test]
fn bindless_placed_and_non_placed_none_and_rec_stale_mirror_cleanly_across_modes_and_works() {
    use crate::descriptor::View;
    use crate::native::textures::bake::{FastMode, Work};
    let Some((mut t, pool)) = budget_title() else {
        return;
    };
    let slots = vec![0u32; 8 * 48];
    let at = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 48).unwrap();
    let mut next_off = 0usize;
    let mut alloc_va = || {
        let va = pool.va(next_off);
        next_off += 4096;
        va
    };

    // 1. Full matrix: {placed=false, placed=true} x {mir=none, mir=rec_stale}
    //    x {Work::Draws, Work::Dispatches} x {FastMode::On, FastMode::Off}.
    let mut slot = 0usize;
    for placed in [false, true] {
        for rec_stale in [false, true] {
            for work in [Work::Draws, Work::Dispatches] {
                for mode in [FastMode::On, FastMode::Off] {
                    let handle = at + (slot as u64) * 32;
                    if rec_stale {
                        // Seed the bindless slot with an earlier mirrored texture so overwriting
                        // it leaves the slot in `mir=rec_stale`.
                        let seed_res = crate::resource::test_texture_at(
                            alloc_va(),
                            (16, 16),
                            1,
                            28,
                            Swizzle::LINEAR.0,
                            0,
                        );
                        let seed_key = seed_res as usize;
                        t.texture_created(seed_key, crate::resource::texture_info(seed_res).unwrap());
                        assert!(t.realize(seed_key));
                        crate::descriptor::record(handle, View::Shader(seed_key, None));
                        assert!(t.host.mirror_index(&heap, slot) && heap.shows_at(slot) == Some(seed_key));
                    }

                    let va = alloc_va();
                    let res = crate::resource::test_texture_at(va, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
                    let key = if placed {
                        let words = crate::resource::texture_desc(res).unwrap();
                        placed_srv(va, &words, handle)
                    } else {
                        let k = res as usize;
                        crate::descriptor::record(handle, View::Shader(k, None));
                        k
                    };

                    let want_mir = if rec_stale { "mir=rec_stale" } else { "mir=none" };
                    assert_eq!(
                        t.host.entry_mirror_status(&heap, slot, Some(key)).1,
                        want_mir,
                        "precondition mismatch (placed={placed}, rec_stale={rec_stale}, work={work:?}, mode={mode:?})"
                    );

                    let first = t.ensure_sources_with_fast(&heap, &[slot], "matrix", 1, work, None, mode);
                    assert_eq!(
                        (first.textures, first.made, first.still_null),
                        (1, 1, 0),
                        "ensure_sources must realize & mirror cleanly (placed={placed}, rec_stale={rec_stale}, work={work:?}, mode={mode:?})"
                    );
                    assert_eq!(heap.shows_at(slot), Some(key));
                    assert_eq!(t.host.entry_mirror_status(&heap, slot, Some(key)).1, "mir=ok");

                    // Immediate follow-up draw/dispatch must stay `mir=ok` with zero misses.
                    let second = t.ensure_sources_with_fast(&heap, &[slot], "matrix", 1, work, None, mode);
                    assert_eq!((second.textures, second.null, second.still_null), (1, 0, 0));
                    assert_eq!(heap.shows_at(slot), Some(key));
                    slot += 1;
                }
            }
        }
    }

    // 2. Streamed terrain-tile bindless slot reuse: repeatedly overwriting the same previously
    //    mirrored slot across placed and non-placed textures updates the Metal descriptor
    //    immediately in both FastMode::On and FastMode::Off without leaving the old texture bound.
    for (i, mode) in [FastMode::On, FastMode::Off].into_iter().enumerate() {
        let tile_slot = 40 + i;
        let tile_handle = at + (tile_slot as u64) * 32;
        let mut prev_key: Option<usize> = None;
        for (step, is_placed) in [(0, true), (1, true), (2, false), (3, true)] {
            let va = alloc_va();
            let res = crate::resource::test_texture_at(va, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
            let key = if is_placed {
                let words = crate::resource::texture_desc(res).unwrap();
                placed_srv(va, &words, tile_handle)
            } else {
                let k = res as usize;
                crate::descriptor::record(tile_handle, View::Shader(k, None));
                k
            };
            if let Some(old) = prev_key {
                assert_ne!(old, key);
                assert_eq!(t.host.entry_mirror_status(&heap, tile_slot, Some(key)).1, "mir=rec_stale");
                assert_eq!(heap.shows_at(tile_slot), Some(old));
            }
            let work = if step % 2 == 0 { Work::Draws } else { Work::Dispatches };
            let got = t.ensure_sources_with_fast(&heap, &[tile_slot], "terrain_reuse", 1, work, None, mode);
            assert_eq!((got.textures, got.made, got.still_null), (1, 1, 0));
            assert_eq!(
                heap.shows_at(tile_slot),
                Some(key),
                "overwritten bindless terrain slot must immediately show new texture (mode={mode:?}, step={step})"
            );
            assert_eq!(t.host.entry_mirror_status(&heap, tile_slot, Some(key)).1, "mir=ok");
            let steady = t.ensure_sources_with_fast(&heap, &[tile_slot], "terrain_reuse", 1, work, None, mode);
            assert_eq!((steady.textures, steady.null, steady.still_null), (1, 0, 0));
            prev_key = Some(key);
        }
    }
    drop(slots);
}
