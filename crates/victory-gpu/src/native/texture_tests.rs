//! Title textures on the native host: textures laid out in the console's tiled layouts in title
//! memory, detiled into host textures; textures the title places in memory itself; render targets
//! cleared through the title's views. Our own synthetic texels. Skipped without Metal.

use super::Pool;
use crate::native::glue::{self, with_list, with_title};
use crate::native::list::NativeList;
use crate::native::title::Title;
use crate::native::memory::{PoolInfo, PoolObserver};
use crate::object::{This, slot};
use victory_backend::resources::*;
use victory_formats::texture::Swizzle;
use victory_metal::mem::{Alias, page_size};

fn pool(id: usize, pages: usize) -> Option<Pool> {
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
    Some(Pool { mem })
}

/// What `x`, `y` hold in mip `mip` of the test texture.
fn texel(mip: u32, x: u32, y: u32) -> [u8; 4] {
    [x as u8, y as u8, mip as u8 * 40, 255]
}

/// Tiles a texture's mips into `pool` memory at `at`, texel by `texel`.
fn tile(pool: &Pool, at: usize, layout: &victory_formats::texture::Layout) {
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

fn read_mip(key: usize, mip: usize, w: usize, h: usize) -> Vec<u8> {
    with_title(|t| {
        let tex = t.texture_of(key).or_else(|| t.host.texture_at(key)).expect("a host texture");
        let mut out = vec![0u8; w * h * 4];
        t.host.backend.read_texture(&tex, mip, 0, &mut out, w * 4, 0);
        out
    })
    .unwrap()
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

/// `VICTORY_TEXTURE_DROP_TOP_MIP`: a host texture made without the top level receives the title's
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

/// `VICTORY_TEXTURE_DROP_TOP_MIP=2`: a host texture made without two levels receives the title's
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

/// A plane realized after the decoder already wrote it (deferred host textures) is hot from its
/// first contentful upload, so the next whole rewrite is re-read at the next submission instead of
/// waiting for the scanner (green flicker on the boot movie).
#[test]
fn a_plane_first_uploaded_with_content_is_hot_for_the_next_rewrite() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9133, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![0xABu8; info.size]);
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 1, "first upload already has content");
        assert!(
            t.hot_keys.contains(&key),
            "first contentful upload must be hot (no blank phase)"
        );
        assert!(!t.blank_keys.contains(&key));
        pool.write(0, &vec![0xCDu8; info.size]);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 2, "whole rewrite re-read at the next submission");
    });
}

/// A first contentful upload is probed inside `HOT_FIRST` submissions (the short window that keeps
/// the world hot set below `MIN_SYNC_HOT` without undoing the deferred-plane flicker fix).
#[test]
fn a_first_contentful_upload_is_probed_inside_hot_first() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9135, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![0xABu8; info.size]);
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 1);
        assert!(t.hot_keys.contains(&key));
        pool.write(0, &vec![0xCDu8; info.size]);
        // Within HOT_FIRST: the rewrite must be seen (same guarantee as the flicker fix).
        let seen = (0..crate::native::textures::HOT_FIRST).find(|_| {
            t.sync_dirty_without_probe_deadline();
            t.uploads_of(key) == 2
        });
        assert!(seen.is_some(), "rewrite must be probed inside HOT_FIRST");
    });
}

/// A texture uploaded once with content and never rewritten leaves the hot set after `HOT_FIRST`
/// (world streaming must not keep thousands hot for the full `HOT` window).
#[test]
fn a_first_contentful_upload_never_rewritten_leaves_the_hot_set() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9136, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![0xABu8; info.size]);
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 1);
        assert!(t.hot_keys.contains(&key), "hot after first contentful upload");
        for _ in 0..crate::native::textures::HOT_FIRST {
            t.sync_dirty_without_probe_deadline();
        }
        // One more submission sweeps the expired entry (hot_until == sync_serial cools on probe).
        t.sync_dirty_without_probe_deadline();
        assert!(
            !t.hot_keys.contains(&key),
            "unchanged first-contentful texture must leave after HOT_FIRST"
        );
        assert_eq!(t.uploads_of(key), 1, "never rewritten");
    });
}

/// A rewrite inside the short first-contentful window takes the full `HOT` window (movie planes
/// and any texture that keeps being rewritten stay hot).
#[test]
fn a_rewrite_inside_hot_first_takes_the_full_hot_window() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9137, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![0xABu8; info.size]);
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 1);
        pool.write(0, &vec![0xCDu8; info.size]);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 2, "rewrite inside HOT_FIRST");
        assert!(t.hot_keys.contains(&key));
        // Past HOT_FIRST but inside HOT: must still be hot (full window from the rewrite).
        for _ in 0..crate::native::textures::HOT_FIRST + 2 {
            t.sync_dirty_without_probe_deadline();
        }
        assert!(
            t.hot_keys.contains(&key),
            "rewrite must extend hot_until by HOT, not HOT_FIRST"
        );
    });
}

/// A blank plane whose probe sees a write stays on `blank_keys` until that write is uploaded, so a
/// whole read that still hashes empty does not leave it neither blank nor hot.
#[test]
fn a_blank_plane_stays_probed_until_content_uploads() {
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9134, (256 << 10) / page_size() + 1) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 1, "the blank first upload");
        assert!(t.blank_keys.contains(&key));
        pool.write(0, &vec![0xABu8; info.size]);
        // Probe only: must still be blank until sync_apply confirms non-zero content.
        let jobs = t.sync_jobs_within(None);
        assert!(
            t.blank_keys.contains(&key),
            "probe must not drop blank_keys before the upload"
        );
        assert!(jobs.iter().any(|j| j.key == key), "queued for the contentful read");
        t.sync(jobs);
        assert_eq!(t.uploads_of(key), 2, "content uploaded at the next submission");
        assert!(!t.blank_keys.contains(&key), "left blank_keys only once content uploaded");
        assert!(t.hot_keys.contains(&key), "and hot for the next rewrites");
        pool.write(0, &vec![0xCDu8; info.size]);
        t.sync_dirty_without_probe_deadline();
        assert_eq!(t.uploads_of(key), 3, "next whole rewrite at the next submission");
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

/// Bookkeep under TITLE, uploads outside with pump blocked: texels land, uploads counted.
#[test]
fn sync_apply_bookkeep_then_offlock_upload_fills_texture() {
    let Some(pool) = pool(9130, 8) else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![9u8; info.size]);
    let (pending, backend) = with_title(|t| {
        assert!(t.realize(key));
        let jobs = t.sync_jobs();
        assert!(jobs.iter().any(|j| j.key == key));
        let prepared = crate::native::textures::prepare(&jobs);
        let pending = t.sync_apply_bookkeep(prepared);
        assert_eq!(t.uploads_of(key), 1, "bookkeep stamps uploads before offlock write");
        (pending, &raw const t.host.backend)
    })
    .expect("title");
    assert!(!pending.is_empty(), "changed texels need a Metal write");
    crate::native::BLOCK_TITLE_PUMP.store(true, std::sync::atomic::Ordering::Release);
    // SAFETY: title Metal lives for the process; test holds no concurrent TITLE use here.
    let backend = unsafe { &*backend };
    pending.run_offlock(backend);
    backend.finish_texture_uploads();
    crate::native::BLOCK_TITLE_PUMP.store(false, std::sync::atomic::Ordering::Release);
    assert!(read_mip(key, 0, 64, 64).iter().all(|&b| b == 9), "offlock upload wrote title bytes");
}

/// GPU-detile plan queued under TITLE, blit encoded offlock: same stamp-then-write shape.
#[test]
fn sync_apply_bookkeep_then_offlock_gpu_plan_fills_texture() {
    let Some(pool) = pool(9131, 8) else { return };
    // Tiled swizzle so prepare takes the GPU-runs path (default VICTORY_GPU_DETILE on).
    let res = crate::resource::test_texture_at(pool.va(0), (64, 64), 1, 28, Swizzle::SW_64KB_S.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    pool.write(0, &vec![7u8; info.size]);
    let (pending, backend) = with_title(|t| {
        assert!(t.realize(key));
        let jobs = t.sync_jobs();
        assert!(jobs.iter().any(|j| j.key == key));
        let prepared = crate::native::textures::prepare(&jobs);
        let pending = t.sync_apply_bookkeep(prepared);
        assert_eq!(t.uploads_of(key), 1, "bookkeep stamps before offlock GPU blit");
        (pending, &raw const t.host.backend)
    })
    .expect("title");
    assert!(!pending.is_empty(), "GPU plan must leave TITLE for encode");
    crate::native::BLOCK_TITLE_PUMP.store(true, std::sync::atomic::Ordering::Release);
    let backend = unsafe { &*backend };
    pending.run_offlock(backend);
    backend.finish_texture_uploads();
    crate::native::BLOCK_TITLE_PUMP.store(false, std::sync::atomic::Ordering::Release);
    let got = read_mip(key, 0, 64, 64);
    assert!(got.iter().any(|&b| b != 0), "offlock GPU upload wrote texels");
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
    use victory_platform::mem::{Protect, protect};
    let _aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
    let page = page_size().max(16384);
    let Some(pool) = pool(9131, 8) else { return };
    // 128x128 RGBA8, linear: 64 KiB, its rows 32 at a time a 16 KiB page.
    let res = crate::resource::test_texture_at(pool.va(0), (128, 128), 1, 28, Swizzle::LINEAR.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let key = res as usize;
    with_title(|_| pool.write(0, &vec![0xABu8; info.size])).unwrap();
    let hole = pool.va(page) as *mut u8;
    // SAFETY: a page of this test's pool; protected and opened again only here.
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
    // The view leaves the texture pending; a bound table (or an explicit realize) makes it.
    let key = crate::native::textures::placed_key(pool.va(0), &words);
    with_title(|t| {
        assert!(!t.host.knows(key), "not made at the view; deferred until named");
        assert!(t.realize(key), "pending from the placed view");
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
        let key = crate::native::textures::placed_key(pool.va(0), &words);
        with_title(|t| assert!(t.realize(key)));
        key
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
    let Some(pool) = pool(9257, 4) else { return };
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
    let Some(pool) = pool(9105, 4) else { return };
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

/// `VICTORY_EXEC=split`: a held Present with no drawable stays on the FIFO after COMMIT and can retry.
#[test]
fn split_keeps_held_present_without_drawable_for_retry() {
    use crate::hold::Item;
    use crate::native::exec::{self, Effect};
    use victory_metal::metal::Metal;

    let _present = PRESENT_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool(9184, 8) else { return };
    let rt = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::SW_64KB_S.0, 1);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    let layer = glue::create_layer(32, 32).expect("a layer");
    glue::set_layer(layer.as_ptr()).expect("a surface");
    let q = crate::queue::test_queue(false);
    let list = crate::list::test_list(false, std::ptr::null());
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(
        list,
        1,
        &handle,
        0,
        std::ptr::null(),
    );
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
    let present = slot::<extern "system" fn(This, u32, *const Plane, *const u8) -> i32>(q, 0xf0);
    assert_eq!(present(q, 1, &plane, std::ptr::null()), 0);
    exec::with_mode(exec::Mode::Split, || {
        with_title(|t| {
            if !t.holds() {
                return; // drawable already arrived — keep-on-failure path not exercised
            }
            let qid = q as usize;
            let mut fifo = t.take_queue_fifo(qid);
            let snap = t.bake_translate_snap(&[&fifo]);
            let effects = Title::<Metal>::translate_with_snap(qid, &mut fifo, &snap);
            assert!(
                effects.iter().any(|e| matches!(e, Effect::Signal { .. })),
                "held Present must become Effect::Signal under split TRANSLATE"
            );
            t.commit_effects(&effects, &mut fifo);
            assert!(
                fifo.front()
                    .is_some_and(|(item, ..)| matches!(item, Item::Signal(..))),
                "split COMMIT must re-queue Present when try_present has no drawable"
            );
            t.put_queue_fifo(qid, fifo);
            assert!(t.holds() || t.pending_len(qid) > 0);
        })
        .unwrap();
    });
}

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
    use victory_backend::backend::ComputeBackend;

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
            format: Format::Rgba8Unorm, mips: (0, 1), slices: (0, 1), swizzle: ViewDesc::IDENTITY, }).unwrap());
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
            use victory_backend::backend::ComputeBackend;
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
    // 12 (R16G16B16A16_UINT) has no host texture; 28 is R8G8B8A8_UNORM.
    let gone = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 12, Swizzle::SW_64KB_R_X.0, 1);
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
    use victory_platform::mem::{Protect, protect};
    // Skips without the Shader Converter.
    if super::host().is_none() {
        return;
    }
    let dxil = include_bytes!("../../../victory-metal/tests/fixtures/tex_fill.dxil");
    const W: u32 = 64;
    let mut t = Title::new(victory_metal::metal::Metal::new().unwrap(), Default::default());
    let mem = Alias::new((64 << 10).max(page_size())).unwrap();
    let info = PoolInfo { id: 9133, base: mem.primary as usize, len: mem.len, memory_entry: None };
    t.host.memory().pool_created(&info);
    t.host.memory().mapped(mem.alias as usize, mem.len, &info, 0);
    let pool = Pool { mem };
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
    let dxil = include_bytes!("../../../victory-metal/tests/fixtures/tex_fill.dxil");
    const W: u32 = 64;
    // A title host of its own: no timer thread, and a pool no other test shares.
    let mut t = Title::new(victory_metal::metal::Metal::new().unwrap(), Default::default());
    let mem = Alias::new((64 << 10).max(page_size())).unwrap();
    let info = PoolInfo { id: 9131, base: mem.primary as usize, len: mem.len, memory_entry: None };
    t.host.memory().pool_created(&info);
    t.host.memory().mapped(mem.alias as usize, mem.len, &info, 0);
    let pool = Pool { mem };
    t.set_texture_back(true);
    for (n, swizzle) in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_D_X].into_iter().enumerate() {
        // Flags 4: unordered access. DXGI 28: RGBA8.
        let res = crate::resource::test_texture_at(pool.va(0), (u64::from(W), W), 1, 28, swizzle.0, 4);
        let info = crate::resource::texture_info(res).unwrap();
        let key = res as usize;
        pool.write(0, &vec![0u8; info.size]);
        // The title's descriptor memory: one UAV (format, 2D, mip 0).
        let slots = vec![0u32; 8 * 8];
        let handle = slots.as_ptr() as u64;
        let uav = [28u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        crate::descriptor::create_uav(std::ptr::null(), res, std::ptr::null(), &uav, handle);
        let (queue, fence) = (1 + n, 11 + n);
        t.texture_created(key, info.clone());
        assert!(t.realize(key), "{swizzle:?}");
        let heap = t.host.heap(HeapKind::Resource, handle, 8).unwrap();
        let pso = t.host.compute_pipeline(dxil, [8, 8, 1]).unwrap();
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(W / 8, W / 8, 1).unwrap();
        t.ensure_queue(queue).unwrap();
        t.submit(queue, vec![(l, vec![])]);
        t.signal_queue(queue, fence, 0, 1);
        let start = std::time::Instant::now();
        while !t.try_wait(fence, 0, 1) {
            assert!(start.elapsed().as_secs() < 10, "the dispatch did not complete");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // The value shows, so the memory is there already.
        let mut out = vec![0u8; info.size];
        assert!(crate::native::safe_read(pool.va(0) as *const u8, &mut out));
        let linear: Vec<u8> = (0..W)
            .flat_map(|y| (0..W).flat_map(move |x| [x as u8, y as u8, 64, 255]))
            .collect();
        let mut want = vec![0u8; info.size];
        info.layout
            .tile(&mut want, 0, 0, &linear, W as usize * 4, linear.len())
            .unwrap();
        assert!(out == want, "{swizzle:?}: title memory is not the retiled texels");
        // Our own write is not mistaken for the title's: nothing is uploaded again.
        let uploads = t.uploads_of(key);
        t.sync_textures();
        assert_eq!(t.uploads_of(key), uploads, "{swizzle:?}");
        // The title writes the memory while the same work runs: its bytes stay.
        let mut l = NativeList::default();
        let heap = t.host.heap_at(handle).unwrap().0;
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(W / 8, W / 8, 1).unwrap();
        t.submit(queue, vec![(l, vec![])]);
        t.signal_queue(queue, fence, 0, 2);
        pool.write(0, &vec![0x5Au8; info.size]);
        let start = std::time::Instant::now();
        while !t.try_wait(fence, 0, 2) {
            assert!(start.elapsed().as_secs() < 10, "the dispatch did not complete");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(crate::native::safe_read(pool.va(0) as *const u8, &mut out));
        assert!(out.iter().all(|&b| b == 0x5A), "{swizzle:?}: the title's own write was overwritten");
        t.host.drop_heap(handle);
        t.host.forget_resource(key);
        t.texture_released(key);
    }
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
    use victory_backend::backend::ComputeBackend;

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
                [28, 5, 0, 0, 3, 0], // Layer count past the resource.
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

/// Described streams select an output-expansion variant for topology 17 and keep argument
/// counts in console units until the Metal backend expands them. Topology changes cannot
/// accidentally reuse the rectangle variant for an ordinary draw.
#[test]
fn described_rectangle_lists_select_the_expanded_pipeline_direct_and_indirect() {
    use std::rc::Rc;
    mod program { include!("../../../victory-shader/tests/programs/rect.rs"); }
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
    use victory_shader::native::synthetic;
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

/// `DispatchMeshX` with an argument address, called through the list's method table: it records a
/// mesh draw whose group counts are the record at that address, read on the GPU. A record of one
/// group colours the target; a record of zero groups draws nothing.
#[test]
fn an_indirect_dispatch_mesh_x_draws_the_groups_its_record_holds() {
    use super::mesh_tests::{RED, TRIANGLE, translate};
    use victory_backend::backend::ComputeBackend;
    use victory_shader::native::HwStage;
    let Some(pool) = pool(9205, 4) else { return };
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
    pool.write(records, &[1u32, 1, 1, 0, 0, 0]);
    for (i, want) in [(0usize, [255u8, 128, 128, 255]), (1, [0; 4])] {
        let rt = crate::resource::test_texture_at(pool.va(0x2000 * i), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
        let list = crate::list::test_list(false, std::ptr::null());
        glue::set_pipeline(list, pipe_key as This);
        slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(list, 1, &handle, 0, std::ptr::null());
        let record = pool.va(records + 12 * i);
        // DispatchMeshX(x, flags, indirect arguments, payload): x is unused with an address.
        slot::<extern "system" fn(This, u32, u64, u64, u64)>(list, 0x310)(list, 7, 0, record, 0);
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
    use victory_shader::native::HwStage;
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
    use victory_backend::backend::ComputeBackend;
    use victory_shader::native::HwStage;
    let Some(pool) = pool(9206, 4) else { return };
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
    let records = 0x8000;
    pool.write(records, &[1u32, 1, 1]);
    let rt = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    let list = crate::list::test_list(false, std::ptr::null());
    glue::set_pipeline(list, pipe_key as This);
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(list, 1, &handle, 0, std::ptr::null());
    slot::<extern "system" fn(This, u32, u64, u64, u64)>(list, 0x310)(list, 7, 0, pool.va(records), 0);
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
    for (storage_format, view_format, color, pixel) in [
        (28, 28, [1.0, 0.0, 0.0, 1.0], [255, 0, 0, 255]),
        (28, 29, [0.5, 0.5, 0.5, 1.0], [188, 188, 188, 255]),
        (30, 30, [17.0, 65.0, 201.0, 255.0], [17, 65, 201, 255]),
    ] {
        check_rectangular_color_clear(storage_format, view_format, color, pixel);
    }
}

fn check_rectangular_color_clear(
    storage_format: u32,
    view_format: u32,
    color: [f32; 4],
    cleared_pixel: [u8; 4],
) {
    use crate::list::Rect;
    use victory_backend::backend::ComputeBackend;

    let pool = pool(9139, 16).expect("Metal device and generated texture pool");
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

/// UAV clears honour the view's mip, array slices, and optional rectangles; pixels outside stay.
#[test]
fn unordered_clear_keeps_pixels_outside_the_requested_mip_slices_and_rect() {
    use crate::list::Rect;
    let Some(pool) = pool(9594, 16) else { return };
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
            assert!(title.host.backend.debug_read_depth(&texture, &mut readback));
            let expected = if index == 3 { 0.875 } else { 0.125 * (index + 1) as f32 };
            assert!(readback.as_chunks::<4>().0.iter().all(|p| f32::from_ne_bytes(*p) == expected));
        }
    }).unwrap();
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
    let Some(pool) = pool(9218, 16) else { return };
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
fn multi_mip_array_and_placed_depth_twins_preserve_all_subresources_and_remirror_immediately() {
    let Some(pool) = pool(9219, 32) else { return };
    let heap = crate::descriptor::test_heap(false, 32);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    with_title(|t| {
        t.host.heap(HeapKind::Resource, start, 32).unwrap();
    });

    // 1. 16x16 DXGI 19 (D32_FLOAT_S8X24_UINT) with 4 mips: mirror a DXGI 21 full-chain SRV at
    //    bindless entry 24 *before* any UAV exists, then mirror UAVs at mips 0..4.
    let depth4 = crate::resource::test_texture_at(pool.va(0), (16, 16), 4, 19, Swizzle::LINEAR.0, 2 | 4);
    let srv_all = [21u32, 4, 5768, 0, 0, 4, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), depth4, &srv_all, start + 24 * 32);
    for mip in 0..4u32 {
        let uav = [41u32, 4, mip, 0, 0, 0, 0, 0, 0, 0];
        crate::descriptor::create_uav(std::ptr::null(), depth4, std::ptr::null(), &uav, start + u64::from(mip) * 32);
    }
    with_title(|t| {
        assert_eq!(t.host.mirror(start + 24 * 32), Ok(true));
        for mip in 0..4u64 {
            assert_eq!(t.host.mirror(start + mip * 32), Ok(true), "mip {mip}");
        }
        let tex = t.texture_of(depth4 as usize).unwrap();
        let twin = t.host.twin_of(&tex).expect("multi-mip depth twin");
        // Entry 24 (outside any 16-entry bound table) must be re-mirrored immediately onto the twin.
        assert!(t.host.is_mirrored(start + 24 * 32), "bindless SRV at index 24 was immediately re-mirrored");
        assert_eq!(t.host.run_twin_copies_for_test(true, &tex), 1);
        let mut expected = Vec::new();
        for mip in 0..4usize {
            let w = (16 >> mip).max(1);
            let bytes: Vec<u8> = (0..(w * w))
                .flat_map(|i| (((mip * 64 + i + 1) as f32) / 512.0).to_le_bytes())
                .collect();
            t.host.backend.upload_texture(&twin, mip, 0, &bytes, w * 4, bytes.len());
            expected.push(bytes);
        }
        assert_eq!(t.host.run_twin_copies_for_test(false, &tex), 1, "all 4 mips into depth plane");
        for mip in 0..4usize {
            let w = (16 >> mip).max(1);
            t.host.backend.upload_texture(&twin, mip, 0, &vec![0u8; w * w * 4], w * 4, w * w * 4);
        }
        assert_eq!(t.host.run_twin_copies_for_test(true, &tex), 1, "all 4 mips back into twin");
        for (mip, want) in expected.iter().enumerate() {
            let w = (16 >> mip).max(1);
            let mut got = vec![0u8; want.len()];
            t.host.backend.read_texture(&twin, mip, 0, &mut got, w * 4, 0);
            assert!(got == *want, "mip {mip} mismatch");
        }
    });
    glue::resource_released(depth4);

    // 2. 16x16 DXGI 53 (D16_UNORM) 2D array with 2 layers x 3 mips.
    let arr = crate::resource::test_texture_array_at(pool.va(65536), (16, 16), 3, 2, 53, Swizzle::LINEAR.0, 2 | 4);
    let uav_arr = [56u32, 5, 1, 0, 2, 0, 0, 0, 0, 0]; // R16_UNORM, Texture2DArray, mip 1, slices 0..2
    crate::descriptor::create_uav(std::ptr::null(), arr, std::ptr::null(), &uav_arr, start + 8 * 32);
    with_title(|t| {
        let tex = t.texture_of(arr as usize).unwrap();
        assert_eq!(t.host.mirror(start + 8 * 32), Ok(true));
        let twin = t.host.twin_of(&tex).expect("array depth twin");
        assert_eq!(t.host.run_twin_copies_for_test(true, &tex), 1);
        for slice in 0..2usize {
            for mip in 0..3usize {
                let w = (16 >> mip).max(1);
                let bytes: Vec<u8> = (0..(w * w))
                    .flat_map(|i| (((slice * 1000 + mip * 100 + i + 3) as u16) * 17).to_le_bytes())
                    .collect();
                t.host.backend.upload_texture(&twin, mip, slice, &bytes, w * 2, bytes.len());
            }
        }
        assert_eq!(t.host.run_twin_copies_for_test(false, &tex), 1);
        for slice in 0..2usize {
            for mip in 0..3usize {
                let w = (16 >> mip).max(1);
                t.host.backend.upload_texture(&twin, mip, slice, &vec![0u8; w * w * 2], w * 2, w * w * 2);
            }
        }
        assert_eq!(t.host.run_twin_copies_for_test(true, &tex), 1);
        for slice in 0..2usize {
            for mip in 0..3usize {
                let w = (16 >> mip).max(1);
                let want: Vec<u8> = (0..(w * w))
                    .flat_map(|i| (((slice * 1000 + mip * 100 + i + 3) as u16) * 17).to_le_bytes())
                    .collect();
                let mut got = vec![0u8; want.len()];
                t.host.backend.read_texture(&twin, mip, slice, &mut got, w * 2, 0);
                assert!(got == want, "slice {slice} mip {mip} mismatch");
            }
        }
    });
    glue::resource_released(arr);

    // 3. Placed UAV (`View::Placed(true, ..)`) creates a depth twin and immediately re-mirrors a
    //    pre-existing placed SRV of the same depth texture.
    let placed_va = pool.va(131072);
    let res_words = [
        3u32,
        0,
        0,
        0,
        16,
        0,
        16,
        1 | (1 << 16),
        40,
        1,
        0,
        0x100 | Swizzle::LINEAR.0,
        2 | 4,
        0,
    ];
    let mut placed_srv = [0u32; 16];
    (placed_srv[0], placed_srv[1], placed_srv[2], placed_srv[5]) = (41, 4, 5768, 1);
    placed_srv[10] = placed_va as u32;
    placed_srv[11] = (placed_va >> 32) as u32;
    crate::descriptor::record(start + 28 * 32, crate::descriptor::View::Placed(false, res_words, placed_srv));
    glue::mirror(start + 28 * 32, false);
    let mut placed_uav = [0u32; 16];
    placed_uav[0] = 41; // R32_FLOAT
    placed_uav[1] = 4; // Texture2D
    placed_uav[10] = placed_va as u32;
    placed_uav[11] = (placed_va >> 32) as u32;
    crate::descriptor::record(start + 29 * 32, crate::descriptor::View::Placed(true, res_words, placed_uav));
    glue::mirror(start + 29 * 32, false);
    let pkey = crate::native::textures::placed_key(placed_va, &res_words);
    with_title(|t| {
        let tex = t.texture_of(pkey).unwrap();
        assert!(t.host.twin_of(&tex).is_some(), "placed UAV created a depth twin");
        assert!(t.host.is_mirrored(start + 28 * 32), "placed SRV was immediately re-mirrored");
    });
}


/// A mip-streamed 64 KiB XOR-tiled texture placed in an unmapped reservation (`NO_ACCESS`) and
/// populated step by step across scattered 64 KiB physical pages (tail mips first, then mid mips,
/// then mip 0): each residency step is caught on the next submission by the mip-aware probes
/// without forcing immediate unchanged whole-texture re-reads while fine mips remain unmapped.
#[test]
fn streamed_mips_across_scattered_pool_pages_upload_each_step_without_whole_rereads() {
    use victory_platform::mem::{Protect, protect};

    let Ok(metal) = victory_metal::metal::Metal::new() else { return };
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

    let map_tile = |t: &Title<victory_metal::metal::Metal>, title_idx: usize, pool_idx: usize| {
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

    let check_mip = |t: &mut Title<victory_metal::metal::Metal>, mip: u32, expect_zero: bool| {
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
    use victory_platform::mem::{Protect, next_region, page_size, protect};

    let Ok(metal) = victory_metal::metal::Metal::new() else { return };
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

/// Unset/`auto` picks a GiB cap from physical RAM; explicit MiB overrides; `0` turns it off.
/// The suggested figure for a Mac is what Metal's working set leaves after the title's memory.
#[test]
fn the_texture_budget_follows_physical_ram_unless_overridden() {
    use crate::native::textures::{MIN_TEXTURE_BUDGET, suggested_texture_budget, texture_budget};
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    assert_eq!(texture_budget(None, 16 * GIB), 2 * GIB, "16 GB → 2 GiB");
    assert_eq!(texture_budget(Some("auto"), 24 * GIB), 3 * GIB, "24 GB → 3 GiB");
    assert_eq!(texture_budget(None, 32 * GIB), 4 * GIB, "32 GB → 4 GiB");
    assert_eq!(texture_budget(None, 36 * GIB), 6 * GIB, "36 GB → 6 GiB");
    assert_eq!(texture_budget(None, 48 * GIB), 6 * GIB, "48 GB → 6 GiB");
    assert_eq!(texture_budget(None, 64 * GIB), 8 * GIB, "64 GB → 8 GiB");
    assert_eq!(texture_budget(Some("2048"), 16 * GIB), 2048 * MIB);
    assert_eq!(texture_budget(Some("0"), 16 * GIB), 0, "0: no budget");
    assert_eq!(texture_budget(Some("lots"), 16 * GIB), 2 * GIB, "invalid → auto");
    // An M4 with 16 GB, Series S (#8).
    assert_eq!(suggested_texture_budget(12124 * MIB, 7776 * MIB), 4348 * MIB);
    // Series X on the same Mac: the title alone is past the working set.
    assert_eq!(suggested_texture_budget(12124 * MIB, 13824 * MIB), MIN_TEXTURE_BUDGET);
}

/// A title host of its own over a pool of its own, and a 16x16 RGBA8 texture of `flags` at `at`
/// in it, filled with `byte` and made.
fn budget_title() -> Option<(Title<victory_metal::metal::Metal>, Pool)> {
    with_title(|_| ())?;
    let t = Title::new(victory_metal::metal::Metal::new().unwrap(), Default::default());
    let mem = Alias::new((256 << 10).max(page_size())).unwrap();
    let info = PoolInfo { id: 9141, base: mem.primary as usize, len: mem.len, memory_entry: None };
    t.host.memory().pool_created(&info);
    t.host.memory().mapped(mem.alias as usize, mem.len, &info, 0);
    Some((t, Pool { mem }))
}

fn budget_texture(t: &mut Title<victory_metal::metal::Metal>, pool: &Pool, at: usize, flags: u32, byte: u8) -> usize {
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
    let mut list = NativeList::<victory_metal::metal::Metal>::default();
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
fn draw_sampling(t: &mut Title<victory_metal::metal::Metal>, pool: &Pool, key: usize, queue: usize) -> [u8; 4] {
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
    t: &mut Title<victory_metal::metal::Metal>,
    pool: &Pool,
    key: usize,
) -> (NativeList<victory_metal::metal::Metal>, std::rc::Rc<<victory_metal::metal::Metal as ResourceBackend>::Texture>, (Vec<u32>, Vec<u32>)) {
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
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false }],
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
    let b = NativeList::<victory_metal::metal::Metal>::default();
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

/// `resources_named` (guest reads) then `keep_named_keys` matches in-lock `keep_named`.
#[test]
fn keep_named_offlock_scan_matches_locked_keep_named() {
    let Some((mut t, pool)) = budget_title() else { return };
    let named = budget_texture(&mut t, &pool, 0, 0, 0x66);
    t.set_texture_budget(1);
    let (a, _color, records) = sampling_list(&mut t, &pool, named);
    assert!(t.names_wanted());
    let held = t.held_named_lists();
    let mut lists: Vec<&NativeList<victory_metal::metal::Metal>> = vec![&a];
    lists.extend(held.iter().map(|l| &**l));
    let keys = crate::native::host::NativeHost::<victory_metal::metal::Metal>::resources_named(lists.into_iter());
    let offlock = t.keep_named_keys(keys);
    t.let_named_go(offlock.clone());
    let locked = t.keep_named(std::iter::once(&a));
    assert_eq!(offlock, locked);
    assert!(locked.contains(&named));
    t.let_named_go(locked);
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
    assert_eq!(t.budget.live, info.size as u64, "counted once, all mips");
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
    let counted = (ia.size + ib.size + ic.size) as u64;
    assert_eq!(t.budget.live, counted);
    let under = distinct_bytes(vec![(ia.memory as usize, ia.size), (ib.memory as usize, ib.size), (ic.memory as usize, ic.size)]);
    assert_eq!(under, ia.size as u64, "all three lie in the first one's 16 KiB");
    assert!(counted > under);
    assert_eq!(t.memory_under_copies(), (under, 0), "what the trace logs");
    // The same pool pages mapped at a second title address: a texture there is over the same
    // bytes, and counts once too.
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
fn budget_placed(t: &mut Title<victory_metal::metal::Metal>, pool: &Pool, at: usize, size: u32, byte: u8) -> usize {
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
fn show(t: &mut Title<victory_metal::metal::Metal>, views: &[u32], key: usize) {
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

/// `VICTORY_TEXTURE_DROP_TOP_MIP` makes a large sampled texture without its top level, and a GPU
/// encoder's result copied into that level (`CopyTextureRegion` of RGBA32_UINT into BC7, the
/// title's compressors write level 0 only) went nowhere. With `VICTORY_COPY_FULL` (the default) the
/// texture is made again with every level and the copy arrives; with `=0` the copy is skipped.
#[test]
fn an_encoder_copy_into_a_level_left_off_gives_the_texture_every_level() {
    use super::super::textures::{force_drop_top_mip, switch};
    let _drop = force_drop_top_mip();
    let run = |full: bool, at: usize| {
        let _full = if full { switch::force(switch::COPY_FULL) } else { switch::force_off(switch::COPY_FULL) };
        let pool = pool(9330 + at, 192)?;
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
        let out = with_title(|t| {
            let dropped = t.host.dropped_count(dst as usize);
            let tex = t.texture_of(dst as usize).unwrap();
            let mut out = vec![0u8; 256 * 256 * 16];
            t.host.backend.read_texture(&tex, 0, 0, &mut out, 256 * 16, 0);
            (dropped, out == blocks)
        });
        glue::resource_released(src);
        glue::resource_released(dst);
        out
    };
    let Some((dropped, arrived)) = run(true, 0) else { return };
    assert_eq!(dropped, 0, "every level now");
    assert!(arrived, "the encoder's blocks are in level 0");
    let (dropped, arrived) = run(false, 1).unwrap();
    assert_eq!(dropped, 1);
    assert!(!arrived, "skipped without the switch");
}

/// `VICTORY_PLACED_SHARE=1`: a placed BC7 view over the memory of an RGBA32_UINT texture the GPU
/// writes (one texel a block) cannot share its host texture (Metal views no block-compressed
/// texture in another format), so the object's texture is copied into the view's after the
/// submissions that write it, and title memory (which never gets the GPU's result) is not
/// uploaded over it again.
#[test]
fn a_placed_compressed_view_over_plain_texels_the_gpu_writes_gets_them_copied() {
    use super::super::textures::switch;
    let _share = switch::force(switch::SHARE);
    let Some(pool) = pool(9340, 4) else { return };
    // DXGI 3 4x4 for unordered access, and a description of DXGI 98 (BC7) 16x16 at the same memory.
    let object = crate::resource::test_texture_at(pool.va(0), (4, 4), 1, 3, Swizzle::LINEAR.0, 4);
    let bc7 = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 98, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(bc7).unwrap();
    glue::resource_released(bc7);
    let blocks: Vec<u8> = (0..256u32).map(|i| (i * 7 + 1) as u8).collect();
    with_title(|t| {
        assert!(t.realize(object as usize));
        t.sync_textures();
        let tex = t.texture_of(object as usize).unwrap();
        t.host.backend.upload_texture(&tex, 0, 0, &blocks, 64, 0);
        t.gpu_written(object as usize);
    });
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    with_title(|t| {
        t.host.heap(HeapKind::Resource, handle, 4).unwrap();
    });
    let key = placed_srv(pool.va(0), &words, handle);
    with_title(|t| {
        assert!(t.alias_copies.get(&(object as usize)).is_some_and(|(v, _)| v.contains(&key)), "a copy pair");
        assert!(!std::rc::Rc::ptr_eq(&t.texture_of(key).unwrap(), &t.texture_of(object as usize).unwrap()), "no shared texture");
    });
    run_title_list(crate::list::test_list(false, std::ptr::null()));
    let read = || {
        with_title(|t| {
            let tex = t.texture_of(key).unwrap();
            let mut out = vec![0u8; 256];
            t.host.backend.read_texture(&tex, 0, 0, &mut out, 64, 256);
            out
        })
        .unwrap()
    };
    assert_eq!(read(), blocks, "the GPU's texels in the view");
    // Title memory changes under the view: it holds the GPU's texels still.
    pool.write(0, &[0x5au8; 256]);
    run_title_list(crate::list::test_list(false, std::ptr::null()));
    assert_eq!(read(), blocks, "not filled from title memory again");
    with_title(|t| {
        t.host.release_resource(key);
        t.texture_released(key);
        assert!(!t.alias_copies.contains_key(&(object as usize)), "the pair goes with the view");
    });
    glue::resource_released(object);
}

/// `VICTORY_BAKE_SOURCES=1`: a draw that takes views from the heap at indices in its constants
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
    let root: Vec<Option<Root<victory_metal::metal::Metal>>> = vec![Some(Root::Constants(vec![0, 1, 70_000, 0x3f80_0000]))];
    let indices = crate::native::textures::bake::candidates(&root, heap.count, |_, _| false);
    assert_eq!(indices, [0, 1]);
    let found = t.heap_draw_sources(&heap, &indices, "test");
    assert_eq!((found.textures, found.null, found.made, found.still_null), (1, 1, 1, 0));
    assert_eq!(heap.shows_at(0), Some(key), "shown again");
    assert!(t.host.texture_at(key).is_some() && !t.host.is_covered(key));
    assert!(t.heap_read_lately(key));
    // Marked covered again, it is not given up while such draws name it.
    t.covered.insert(key, 1);
    let _ = t.sync_jobs();
    assert!(t.host.texture_at(key).is_some(), "kept");
    let again = t.heap_draw_sources(&heap, &indices, "test");
    assert_eq!((again.textures, again.null), (1, 0));
    drop(views);
}

/// `VICTORY_ENSURE_MEMO=1`: an entry the full pass left shown and uploaded is answered from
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
    let hits = |t: &mut Title<victory_metal::metal::Metal>| t.ensure_sources_in(&heap, &[0], "test", Some(false)).memo_hits;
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
    assert!(t.host.mirror_carries(&heap, 0, &t.host.entry_record(&heap, 0), key, t.host.resource_version(key)));
    assert_eq!(hits(&mut t), 1);
    t.sync_serial += 16;
    assert_eq!(hits(&mut t), 0, "16 submissions on");
    assert!(t.heap_read_lately(key));
    assert_eq!(hits(&mut t), 1);
    drop(views);
}

/// Heap release drops ensure memos for that start so a reused descriptor VA cannot skip ensure.
#[test]
fn ensure_memo_cleared_when_heap_released() {
    let Some((mut t, pool)) = budget_title() else { return };
    let key = budget_placed(&mut t, &pool, 0, 32, 0x55);
    let views = vec![0u32; 16];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 2).unwrap();
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, at), key);
    assert!(t.host.mirror(at).unwrap());
    t.sync_textures();
    assert_eq!(t.ensure_sources_in(&heap, &[0], "test", Some(false)).memo_hits, 0);
    assert_eq!(t.ensure_sources_in(&heap, &[0], "test", Some(false)).memo_hits, 1);
    assert!(t.ensure_memo.contains_key(&(at, 0)));
    t.forget_ensure_memo(at);
    t.host.drop_heap(at);
    assert!(!t.ensure_memo.contains_key(&(at, 0)), "memo cleared on heap release");
    let heap = t.host.heap(HeapKind::Resource, at, 2).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, at), key);
    assert!(t.host.mirror(at).unwrap());
    assert_eq!(t.ensure_sources_in(&heap, &[0], "test", Some(false)).memo_hits, 0, "no stale skip after reuse");
    drop(views);
}

/// `VICTORY_ENSURE_MEMO=check`: the on-path skip runs, and agrees with flag-off when the entry is settled.
#[test]
fn ensure_memo_check_skips_when_flag_off_agrees() {
    let Some((mut t, pool)) = budget_title() else { return };
    let key = budget_placed(&mut t, &pool, 0, 32, 0x66);
    let views = vec![0u32; 16];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 2).unwrap();
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, at), key);
    assert!(t.host.mirror(at).unwrap());
    t.sync_textures();
    assert_eq!(t.ensure_sources_in(&heap, &[0], "test", Some(true)).memo_hits, 0, "first is full");
    let check = t.ensure_sources_in(&heap, &[0], "test", Some(true));
    assert_eq!(check.memo_hits, 1, "check executes the on-path skip");
    assert_eq!(check.null, 0);
    // Flag-off still does the full pass (no memo read) and leaves the entry shown.
    let off = t.ensure_sources_in(&heap, &[0], "test", None);
    assert_eq!(off.memo_hits, 0);
    assert_eq!(heap.shows_at(0), Some(key));
    drop(views);
}

/// `VICTORY_ENSURE_MEMO=check` panics when the on-path skip would miss work a full ensure does.
#[test]
#[should_panic(expected = "VICTORY_ENSURE_MEMO=check")]
fn ensure_memo_check_panics_when_skip_differs() {
    let Some((mut t, pool)) = budget_title() else {
        panic!("VICTORY_ENSURE_MEMO=check: no Metal in test host");
    };
    let key = budget_placed(&mut t, &pool, 0, 32, 0x77);
    let views = vec![0u32; 16];
    let at = views.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, at, 2).unwrap();
    let res = crate::resource::test_texture_at(pool.va(0), (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    assert_eq!(placed_srv(pool.va(0), &words, at), key);
    assert!(t.host.mirror(at).unwrap());
    t.sync_textures();
    assert_eq!(t.ensure_sources_in(&heap, &[0], "test", Some(false)).memo_hits, 0);
    assert_eq!(t.ensure_sources_in(&heap, &[0], "test", Some(false)).memo_hits, 1);
    // Memo hit predicates still pass (shown + stamp), but on-path would queue an upload again.
    t.textures.get_mut(&key).expect("tracked").uploads = 0;
    let _ = t.ensure_sources_in(&heap, &[0], "test", Some(true));
    drop(views);
}

/// `VICTORY_PLACED_SHARE=1`: a placed BC7 sRGB view over the memory of a BC7 object the GPU wrote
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


/// Over the texture budget, a covered placed copy whose stale heap entry was never overwritten
/// stays while GPU work queued before it was covered is still in flight, and is evicted once that
/// work finishes (clearing the stale heap entry). If a later draw's table names it, it comes back.
#[test]
fn covered_placed_copy_shown_by_heap_is_evicted_over_budget_after_gpu_retires() {
    use std::rc::Rc;
    use victory_backend::backend::ComputeBackend;
    let Some((mut t, pool)) = budget_title() else { return };
    t.set_texture_budget(1);
    let shown = budget_placed(&mut t, &pool, 0x4000, 32, 0x33);
    let views = vec![0u32; 8];
    show(&mut t, &views, shown);
    t.sync_textures();

    // Simulate an in-flight GPU submission before `shown` is covered.
    let fence = Rc::new(t.host.backend.create_fence(0).unwrap());
    t.gpu_epoch = 1;
    t.queue_fences.insert(1, (fence.clone(), 1));

    let _ = budget_placed(&mut t, &pool, 0x4800, 16, 0x33);
    let _ = t.sync_jobs();
    assert!(t.host.knows(shown), "kept while prior GPU work is still in flight");

    // Once that epoch finishes on the GPU, the stale heap entry is cleared and the copy goes.
    t.host.backend.signal(&fence, 1);
    let _ = t.sync_jobs();
    assert!(!t.host.knows(shown) && t.host.is_evicted(shown), "evicted once prior GPU work retires");
    assert!(t.host.cleared() > 0, "stale heap entry was cleared");
    assert_eq!(draw_sampling(&mut t, &pool, shown, 4), [0x33, 0, 0, 0x33]);
    drop(views);
}

/// A placed copy covered by another placement at a different title virtual address mapped to the
/// same physical pool pages is marked covered and evicted once unused (or retired under budget).
#[test]
fn a_placed_copy_covered_at_another_va_in_same_pool_is_evicted() {
    let Some((mut t, pool)) = budget_title() else { return };
    let info = PoolInfo {
        id: 9141,
        base: pool.mem.primary as usize,
        len: pool.mem.len,
        memory_entry: None,
    };
    let alias2 = pool.mem.primary as u64;
    t.host.memory().mapped(alias2 as usize, pool.mem.len, &info, 0);

    let old = budget_placed(&mut t, &pool, 0, 32, 0x44);
    assert!(t.host.knows(old));

    let res = crate::resource::test_texture_at(alias2 + 0x800, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
    let words = crate::resource::texture_desc(res).unwrap();
    let tex_info = crate::resource::placed_info(alias2 + 0x800, &words).unwrap();
    let new = crate::native::textures::placed_key(alias2 + 0x800, &words);
    t.texture_placed(alias2 + 0x800, new, 9141, tex_info.size);
    t.texture_created(new, tex_info);
    assert!(t.realize(new));

    let _ = t.sync_jobs();
    assert!(
        !t.host.knows(old) && (t.host.is_evicted(old) || t.host.is_covered(old)),
        "covered across VAs in the same pool: given up"
    );
    assert!(t.host.knows(new));
}

/// If a covered placed copy that was evicted is re-realized later (for example via a descriptor
/// mirror) while an overlapping placement is still live, it is marked covered again and evicted
/// once its epoch retires rather than staying resident alongside the replacement.
#[test]
fn revived_covered_placed_copy_is_re_covered_and_evicted() {
    let Some((mut t, pool)) = budget_title() else { return };
    t.set_texture_budget(1);
    let old = budget_placed(&mut t, &pool, 0, 32, 0x44);
    let new = budget_placed(&mut t, &pool, 0x800, 16, 0x44);
    let views = vec![0u32; 8];
    show(&mut t, &views, new);
    let _ = t.sync_jobs();
    assert!(!t.host.knows(old) && t.host.is_evicted(old), "initially covered and evicted");
    assert!(t.host.knows(new));

    // Re-realize `old` (simulating a stale descriptor mirror or table naming it again).
    assert!(t.realize(old));
    assert!(t.host.knows(old));
    assert!(t.covered.contains_key(&old), "marked covered again while `new` is live");

    let _ = t.sync_jobs();
    assert!(!t.host.knows(old) && t.host.is_evicted(old), "evicted again after epoch");
    assert!(t.host.knows(new));
    drop(views);
}

/// Sampled 2D textures whose leading fine mips are unmapped in the pool table omit those unmapped
/// levels from the host texture, and upgrade in place once those mips become mapped.
#[test]
fn unmapped_leading_mips_are_trimmed_until_mapped() {
    let Some((mut t, pool)) = budget_title() else { return };
    let res = crate::resource::test_texture_at(pool.va(0), (256, 256), 9, 28, Swizzle::SW_64KB_D.0, 0);
    let info = crate::resource::texture_info(res).unwrap();
    let mip0_off = info.layout.mips[0].offset as usize;
    let slice_size = info.layout.slice_size as usize;
    assert!(mip0_off < slice_size && mip0_off > 0);
    let page = page_size().max(4096);
    let tail_va = pool.va(0) as usize;
    let pool_info = PoolInfo {
        id: 9141,
        base: pool.mem.primary as usize,
        len: pool.mem.len,
        memory_entry: None,
    };
    // Keep only the coarse tail mapped (`[0..mip0_off)` rounded down to a page), leaving mip 0 unmapped.
    let mapped_tail = (mip0_off / page).max(1) * page;
    assert!(mapped_tail <= mip0_off, "need coarse tail to fit before mip 0");
    t.host.memory().unmapped(tail_va, pool.mem.len);
    t.host.memory().mapped(tail_va, mapped_tail, &pool_info, 0);

    let key = res as usize;
    t.texture_created(key, info.clone());
    assert!(t.realize(key));
    assert!(t.trimmed.contains(&key), "trimmed while fine mip pages are unmapped");
    let small = t.texture_of(key).unwrap();
    assert!(t.host.dropped_count(key) >= 1, "host texture drops unmapped leading mip(s)");

    // Map the whole texture range into the pool: the next sync upgrades the host texture in place.
    t.host.memory().mapped(tail_va, slice_size.max(pool.mem.len), &pool_info, 0);
    let _ = t.sync_jobs();
    let full = t.texture_of(key).unwrap();
    assert!(!std::rc::Rc::ptr_eq(&small, &full), "texture upgraded after fine mips mapped");
    assert_eq!(t.host.dropped_count(key), info.dropped_levels());
    assert!(!t.trimmed.contains(&key));
    let expected_live = if info.dropped_levels() > 0 {
        crate::native::textures::host_texture_bytes(&info.host_desc().unwrap())
    } else {
        info.size as u64
    };
    assert_eq!(t.budget.live, expected_live);
}

#[test]
fn identical_textures_across_va_aliases_share_one_host_texture() {
    let Some((mut t, pool)) = budget_title() else { return };
    let key1 = budget_texture(&mut t, &pool, 0, 0, 0x31);
    let info1 = t.textures[&key1].info.clone();
    let va1 = pool.va(0) as usize;
    let (pool_info, _) = t.host.memory().resolve(va1 as u64, 1).unwrap();
    let va2 = 0x2_0000_0000usize;
    t.host.memory().mapped(va2, pool.mem.len, &pool_info, 0);

    let mut info2 = info1.clone();
    info2.memory = va2 as *const u8;
    let key2 = 0xDEAD_BEEFusize;
    t.texture_created(key2, info2);
    assert!(t.realize(key2));

    let tex1 = t.texture_of(key1).unwrap();
    let tex2 = t.texture_of(key2).unwrap();
    assert!(std::rc::Rc::ptr_eq(&tex1, &tex2), "VA alias over same pool offset shares host texture");
    assert_eq!(t.copies_of.len(), 1);
    assert_eq!(t.budget.live, t.textures[&key1].host_bytes);
}

#[test]
fn cold_retired_heap_shown_texture_is_evicted_under_budget_and_realized_again() {
    let Some((mut t, pool)) = budget_title() else { return };
    let cold = budget_texture(&mut t, &pool, 0, 0, 0x11);
    let active = budget_texture(&mut t, &pool, 0x4000, 0, 0x22);
    t.sync_textures();

    let records = [0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let _heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), cold as _, &srv, start);
    assert!(t.host.mirror(start).unwrap());
    crate::descriptor::create_srv(std::ptr::null(), active as _, &srv, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());

    // Advance retired_epoch past `cold`, while `active` is stamped at the newer epoch.
    t.gpu_epoch = 2;
    t.retired_epoch = 2;
    t.textures.get_mut(&active).unwrap().last_named_epoch = 2;
    t.textures.get_mut(&cold).unwrap().last_named_epoch = 1;

    t.set_texture_budget(t.textures[&active].host_bytes);
    t.keep_to_budget();
    assert!(!t.host.knows(cold), "cold retired heap-shown texture is evicted");
    assert!(t.host.knows(active), "active heap-shown texture stays resident");

    assert!(t.realize(cold), "evicted cold texture can be realized again");
}
