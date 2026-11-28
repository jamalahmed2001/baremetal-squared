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
        let tex = t.texture_of(key).expect("a host texture");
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

/// Held by the tests that count on a texture staying hot: the many submissions of
/// `a_texture_blank_for_thousands_of_submissions_is_still_probed` cool every other test's textures.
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
    with_title(|t| {
        assert!(t.realize(key));
        t.sync_dirty();
        assert_eq!(t.uploads_of(key), 1, "the blank first upload");
    });
    pool.write(0, &vec![0xABu8; info.size]);
    with_title(|t| {
        t.sync_dirty();
        assert_eq!(t.uploads_of(key), 2, "uploaded again at the next submission");
    });
    // A glyph's worth of bytes in page 3 (a page a sampling probe would skip).
    pool.write(3 * 4096 + 100, &[1u8; 16]);
    with_title(|t| {
        t.sync_dirty();
        assert_eq!(t.uploads_of(key), 3, "a small write is seen at the next submission too");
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
    with_title(|t| {
        assert!(t.realize(key));
        for _ in 0..2000 {
            t.sync_dirty();
        }
        assert_eq!(t.uploads_of(key), 1, "the blank first upload");
    });
    pool.write(0, &vec![0xABu8; info.size]);
    // Within a few submissions: other tests' blank textures share the probe's time budget.
    with_title(|t| {
        let n = (1..=4).find(|_| {
            t.sync_dirty();
            t.uploads_of(key) == 2
        });
        assert!(n.is_some(), "the first frame is uploaded within a few submissions");
    });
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
    let sync = || with_title(|t| { t.sync_dirty(); t.uploads_of(key) }).unwrap();
    with_title(|t| assert!(t.realize(key)));
    assert_eq!(sync(), 1, "the blank first upload");
    for (i, n) in [(1u8, 2), (2, 3), (3, 4)] {
        pool.write(0, &vec![i; info.size]);
        assert_eq!(sync(), n, "a whole rewrite is seen by the samples at once");
        sync();
    }
    // A glyph's worth of bytes in page 3 (a page the samples skip).
    pool.write(3 * 4096 + 100, &[9u8; 16]);
    let n = (1..=crate::native::textures::WHOLE_EVERY + 1).find(|_| sync() == 5);
    assert!(n.is_some(), "a write the samples miss is seen within a whole-read period");
    pool.write(5 * 4096 + 100, &[9u8; 16]);
    assert_eq!(sync(), 6, "and the next one at the next submission");
}

/// A movie plane uploaded blank among hundreds of other hot textures (a title streaming) is still
/// probed at the next submission: a count limit on the probes left its first frames green.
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
    });
    for i in 0..N {
        pool.write(i * STRIDE, &vec![0xABu8; size]);
    }
    with_title(|t| {
        t.sync_dirty();
        let seen = keys.iter().filter(|&&k| t.uploads_of(k) == 2).count();
        assert_eq!(seen, N, "all {N} hot textures written, seen at the next submission");
    });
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
/// console's `CreateShaderResourceViewPlaced`): left pending at the view, made at the next sync.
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

/// `PresentX`: the first resource of the largest plane is drawn over the app's layer (scaled,
/// whatever its channel order), after the queue's earlier work. Offscreen: the layer is not in a
/// window; its last drawable is read back.
#[test]
fn present_draws_the_back_buffer_over_the_apps_layer() {
    check_present_order(false);
    check_present_order(true);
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

/// An unordered view of a depth plane makes a colour twin; copies move newer contents once per
/// change; a colour read after the twin exists reads the twin.
#[test]
fn an_unordered_view_of_a_depth_texture_writes_a_colour_twin() {
    let Some(pool) = pool(9216, 8) else { return };
    let depth = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 19, Swizzle::LINEAR.0, 2 | 4);
    let heap = crate::descriptor::test_heap(false, 4);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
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
    crate::descriptor::create_srv(std::ptr::null(), depth, &srv, start + 32);
    with_title(|t| assert_eq!(t.host.mirror(start + 32), Ok(true)));
    glue::resource_released(depth);
}

/// Multi-mip and 2D-array depth twins keep every mip and array layer, remirror bindless SRVs
/// immediately, create twins on placed UAVs, and round-trip every (slice, mip) subresource.
#[test]
fn multi_mip_array_and_placed_depth_twins_preserve_all_subresources_and_remirror_immediately() {
    let Some(pool) = pool(9219, 32) else { return };
    let heap = crate::descriptor::test_heap(false, 32);
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    with_title(|t| {
        t.host.heap(HeapKind::Resource, start, 32).unwrap();
    });

    let depth4 = crate::resource::test_texture_at(pool.va(0), (16, 16), 4, 19, Swizzle::LINEAR.0, 2 | 4);
    let srv_all = [21u32, 4, 5768, 0, 0, 4, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), depth4, &srv_all, start + 24 * 32);
    for mip in 0..4u32 {
        let uav = [41u32, 4, mip, 0, 0, 0, 0, 0, 0, 0];
        crate::descriptor::create_uav(std::ptr::null(), depth4, std::ptr::null(), &uav, start + u64::from(mip) * 32);
    }
    with_title(|t| {
        t.sync_dirty();
        assert_eq!(t.host.mirror(start + 24 * 32), Ok(true));
        for mip in 0..4u64 {
            assert_eq!(t.host.mirror(start + mip * 32), Ok(true), "mip {mip}");
        }
        let tex = t.texture_of(depth4 as usize).unwrap();
        let twin = t.host.twin_of(&tex).expect("multi-mip depth twin");
        assert!(t.host.is_mirrored(start + 24 * 32), "bindless SRV re-mirrored onto twin");
        assert_eq!(t.host.run_twin_copies_for_test(true, &tex), 1);
        for mip in 0..4usize {
            let w = (16 >> mip).max(1);
            let bytes: Vec<u8> = (0..(w * w)).flat_map(|i| ((mip * 100 + i + 1) as f32).to_le_bytes()).collect();
            t.host.backend.upload_texture(&twin, mip, 0, &bytes, w * 4, bytes.len());
        }
        assert_eq!(t.host.run_twin_copies_for_test(false, &tex), 1, "all 4 mips into depth plane");
        for mip in 0..4usize {
            let w = (16 >> mip).max(1);
            t.host.backend.upload_texture(&twin, mip, 0, &vec![0u8; w * w * 4], w * 4, w * w * 4);
        }
        assert_eq!(t.host.run_twin_copies_for_test(true, &tex), 1, "all 4 mips back into twin");
        for mip in 0..4usize {
            let w = (16 >> mip).max(1);
            let want: Vec<u8> = (0..(w * w)).flat_map(|i| ((mip * 100 + i + 1) as f32).to_le_bytes()).collect();
            let mut got = vec![0u8; want.len()];
            t.host.backend.read_texture(&twin, mip, 0, &mut got, w * 4, 0);
            assert!(got == want, "mip {mip} mismatch");
        }
    });
    glue::resource_released(depth4);

    let arr = crate::resource::test_texture_array_at(pool.va(65536), (16, 16), 3, 2, 53, Swizzle::LINEAR.0, 2 | 4);
    let uav_arr = [56u32, 5, 1, 0, 2, 0, 0, 0, 0, 0];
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
                t.host
                    .backend
                    .upload_texture(&twin, mip, slice, &vec![0u8; w * w * 2], w * 2, w * w * 2);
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
    glue::mirror(start + 28 * 32);
    let mut placed_uav = [0u32; 16];
    placed_uav[0] = 41;
    placed_uav[1] = 4;
    placed_uav[10] = placed_va as u32;
    placed_uav[11] = (placed_va >> 32) as u32;
    crate::descriptor::record(start + 29 * 32, crate::descriptor::View::Placed(true, res_words, placed_uav));
    glue::mirror(start + 29 * 32);
    let pkey = crate::native::textures::placed_key(placed_va, &res_words);
    with_title(|t| {
        let tex = t.texture_of(pkey).unwrap();
        assert_eq!(t.host.mirror(start + 29 * 32), Ok(true));
        assert_eq!(t.host.mirror(start + 28 * 32), Ok(true));
        assert!(t.host.twin_of(&tex).is_some(), "placed UAV created a depth twin");
        assert!(t.host.is_mirrored(start + 28 * 32), "placed SRV was immediately re-mirrored");
    });
}
