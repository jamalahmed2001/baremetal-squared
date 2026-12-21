//! The shader path of the native host: translation settings, the library cache, pipelines from
//! translated shaders and graphics state, and refusals that are counted instead of failing a
//! submission. Our own HLSL (`baremetal-metal/tests/fixtures`) stands in for translator output: a
//! `HostShader` is plain data. Skipped without the Metal Shader Converter.

use crate::native::memory::PoolTable;
use crate::native::shaders::{self, ShaderStats};
use crate::native::state::{self, Graphics};
use crate::native::title::{Pipe, Title};
use std::sync::Arc;
use baremetal_metal::metal::Metal;
use baremetal_shader::HwStage;
use baremetal_shader::emit::HostShader;

fn read(path: &str) -> Vec<u8> {
    let p = format!("{}/../baremetal-metal/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

fn title() -> Option<Title<Metal>> {
    if !std::path::Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists()
        && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
    {
        baremetal_metal::msc::skip_or_fail("Metal Shader Converter not installed");
        return None;
    }
    Some(Title::new(Metal::for_shader_test()?, Arc::new(PoolTable::default())))
}

/// A translated shader as plain data: our own DXIL, no title arguments.
fn host_shader(stage: HwStage, dxil: Vec<u8>) -> HostShader {
    HostShader {
        stage,
        dxil,
        user_data: vec![],
        samplers: vec![],
        static_samplers: vec![],
        root_cbvs: vec![],
        root_srvs: vec![],
        root_uavs: vec![],
        memory: false,
        memory_writes: false,
        view_addresses: false,
        sampler_words: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        splits: vec![],
        table_entries: vec![],
        uses_hw_rt: false,
    }
}

#[test]
fn the_host_translates_for_32_lane_waves() {
    let o = shaders::options();
    assert!(o.wave32_host);
    // Everything else is what D3D12 gets by default, except the workarounds `wave32_host` implies,
    // and locks for 64-bit image atomics on a GPU without them (#117).
    assert!(!o.view_marks && !o.bias_as_gradients);
    if std::env::var_os("BAREMETAL_ATOMIC_LOCKS").is_none() {
        assert_eq!(o.atomic_locks, !baremetal_metal::metal::image_atomics_64());
    }
    assert!(shaders::translate(b"not a container").is_err());
}

/// 64-bit image atomics take locks where the GPU has no such atomics (Apple7, #117), unless
/// `BAREMETAL_ATOMIC_LOCKS` says otherwise.
#[test]
fn image_atomics_take_locks_on_a_gpu_without_them() {
    assert!(shaders::locks_wanted(None, false));
    assert!(!shaders::locks_wanted(None, true));
    assert!(shaders::locks_wanted(Some("1"), true));
    assert!(shaders::locks_wanted(Some(" 1 "), true));
    assert!(!shaders::locks_wanted(Some("0"), false));
    // Any other value leaves it to the GPU.
    assert!(shaders::locks_wanted(Some("yes"), false));
    assert!(!shaders::locks_wanted(Some("yes"), true));
}

/// A shader whose 64-bit image atomics take lock words (`view_marks` on the native host, which
/// translates without write marks) gets their buffer as its last root parameter: `u1` of the
/// memory space, after the view addresses (#117). Without it, the converter's layout has no slot
/// for the buffer and the pipeline was refused ("needs write marks").
#[test]
fn a_shader_with_lock_words_binds_them_after_its_view_addresses() {
    use baremetal_backend::backend::RootParam;
    use baremetal_shader::emit::{MEMORY_SPACE, VIEW_WRITES};
    let mut s = host_shader(HwStage::Ps, read("tests/affine.dxil"));
    s.view_addresses = true;
    let plain = crate::native::list::Binding::of(&s);
    assert!(!plain.atomic_locks);
    s.view_marks = true;
    let b = crate::native::list::Binding::of(&s);
    assert!(b.atomic_locks);
    let params = b.layout().expect("a layout").params;
    assert_eq!(params.len(), plain.layout().expect("a layout").params.len() + 1);
    assert_eq!(params.last(), Some(&RootParam::Uav { register: VIEW_WRITES, space: MEMORY_SPACE }));
    assert_eq!(params[params.len() - 2], RootParam::Srv { register: 1, space: MEMORY_SPACE });
}

#[test]
fn unsupported_atomic64_error_matches_msc_refusal_and_retry_allows_lock_words() {
    assert!(shaders::is_unsupported_atomic64_error(
        "conversion: IRError code 7: IR contains unsupported instruction: \"dx.op.atomicBinOp.i64\"."
    ));
    assert!(shaders::is_unsupported_atomic64_error(
        "conversion: IRError code 7: IR contains unsupported instruction: \"dx.op.atomicCompareExchange.i64\"."
    ));
    assert!(!shaders::is_unsupported_atomic64_error(
        "conversion: IRError code 7: IR contains unsupported instruction: \"dx.op.atomicBinOp.i32\"."
    ));

    let mut s = host_shader(HwStage::Ps, read("tests/affine.dxil"));
    s.view_marks = true;
    // Inside converter-aware fallback, `view_marks` (lock words) is permitted even when global
    // `options().atomic_locks` is off; outside, the default guard is restored.
    assert!(shaders::with_atomic_locks_retry(|| shaders::unsupported(&s, true)).is_none());
    if !shaders::options().atomic_locks {
        assert_eq!(shaders::unsupported(&s, true), Some("needs write marks"));
    }
}

#[test]
fn atomic64_sfi0_triggers_proactive_locks_only_for_graphics_stages() {
    use baremetal_shader::{FourCC, dxbc};

    let atomic64_flags = 0x40_0000u64.to_le_bytes();
    let plain_flags = 0u64.to_le_bytes();
    let dxil_a64 = dxbc::build(&[(FourCC::SFI0, &atomic64_flags[..])]);
    let dxil_plain = dxbc::build(&[(FourCC::SFI0, &plain_flags[..])]);

    assert!(shaders::dxil_uses_atomic64_typed(&dxil_a64));
    assert!(!shaders::dxil_uses_atomic64_typed(&dxil_plain));
    assert!(!shaders::dxil_uses_atomic64_typed(b"not-a-dxbc"));

    let ps_a64 = host_shader(HwStage::Ps, dxil_a64.clone());
    let vs_a64 = host_shader(HwStage::Vs, dxil_a64.clone());
    let ms_a64 = host_shader(HwStage::Ms, dxil_a64.clone());
    let cs_a64 = host_shader(HwStage::Cs, dxil_a64);
    let ps_plain = host_shader(HwStage::Ps, dxil_plain);

    assert!(!shaders::needs_atomic_locks_for_msc(&cs_a64));
    assert!(!shaders::needs_atomic_locks_for_msc(&ps_plain));
    if !shaders::options().atomic_locks {
        assert!(shaders::needs_atomic_locks_for_msc(&ps_a64));
        assert!(shaders::needs_atomic_locks_for_msc(&vs_a64));
        assert!(shaders::needs_atomic_locks_for_msc(&ms_a64));
    }
}

#[test]
fn atomic64_retry_preserves_put_off_and_never_caches_transient_or_retriable_refusal() {
    use crate::native::glue::resolve_atomic64_retry;
    use crate::native::title::why;

    // Pending off-lock or put-off compile on the atomic64 fallback must stay PUT_OFF_COMPILE,
    // never fall back to why::CONVERSION (which miscounted pending retries as refused draws
    // and triggered the f16_packed fallback synchronously under TITLE).
    let (resolved, ok) = resolve_atomic64_retry::<Metal>(
        Pipe::Refused(why::CONVERSION),
        Pipe::Refused(why::PUT_OFF_COMPILE),
    );
    assert!(!ok);
    assert!(matches!(resolved, Pipe::Refused(why::PUT_OFF_COMPILE)));

    let (resolved_tr, ok_tr) = resolve_atomic64_retry::<Metal>(
        Pipe::Refused(why::CONVERSION),
        Pipe::Refused(why::PUT_OFF_TRANSLATION),
    );
    assert!(!ok_tr);
    assert!(matches!(resolved_tr, Pipe::Refused(why::PUT_OFF_TRANSLATION)));

    let (resolved_err, ok_err) = resolve_atomic64_retry::<Metal>(
        Pipe::Refused(why::CONVERSION),
        Pipe::Refused(why::STATE),
    );
    assert!(!ok_err);
    assert!(matches!(resolved_err, Pipe::Refused(why::CONVERSION)));

    // Libraries must never cache put-off work or retriable atomic64 conversion refusals.
    assert!(!shaders::should_cache_pipe::<Metal>(&Pipe::Refused(why::PUT_OFF_COMPILE), false, false));
    assert!(!shaders::should_cache_pipe::<Metal>(&Pipe::Refused(why::PUT_OFF_TRANSLATION), false, false));
    assert!(!shaders::should_cache_pipe::<Metal>(&Pipe::Refused(why::CONVERSION), false, true));
    assert!(!shaders::should_cache_pipe::<Metal>(&Pipe::Refused(why::CONVERSION), true, false));
    assert!(shaders::should_cache_pipe::<Metal>(&Pipe::Refused(why::CONVERSION), false, false));
}

#[test]
fn group_sizes_come_from_the_converted_container() {
    assert_eq!(shaders::threads_of(&read("tests/affine.dxil")), Some([64, 1, 1]));
    assert_eq!(shaders::threads_of(b"junk"), None);
}

/// One conversion per distinct DXIL: a second pipeline of the same shader (another title pipeline
/// object with the same container) is served from the library cache.
#[test]
fn compute_pipelines_are_cached_by_the_content_of_their_dxil() {
    let Some(mut t) = title() else { return };
    let cs = host_shader(HwStage::Cs, read("tests/affine.dxil"));
    let first = t.compute_pipe(&cs, "a");
    let again = t.compute_pipe(&cs.clone(), "b");
    let (Pipe::Compute(a), Pipe::Compute(b)) = (first, again) else {
        panic!("not made: {:?}", t.shaders)
    };
    assert!(std::rc::Rc::ptr_eq(&a, &b));
    assert_eq!((t.shaders.pipelines, t.shaders.cached), (1, 1));
    assert_eq!(a.threads, [64, 1, 1]);
    let other = host_shader(HwStage::Cs, read("tests/fixtures/heap_rw.dxil"));
    assert!(matches!(t.compute_pipe(&other, "c"), Pipe::Compute(_)));
    assert_eq!(t.shaders.pipelines, 2);
}

/// One program in two title pipelines whose root constants sit in other root slots translates to
/// the same DXIL with other user data: each gets a pipeline with its own binding, as the second
/// would otherwise fill its arguments from the first's slots (#18).
#[test]
fn compute_pipelines_of_one_dxil_keep_each_binding() {
    let code = [
        0x7E04_0200, // v_mov_b32 v2, s0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xDC70_8000,
        0x0002_0201, // global_store_dword v1, v2, s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    // Four dwords of root constants (user data 0) in root slot `slot`.
    let translate = |slot: u8| {
        let mut constants = [0u8; 32];
        constants[0] = 0x41;
        constants[4..6].copy_from_slice(&[2, 0]);
        constants[16] = 1;
        constants[20..23].copy_from_slice(&[4, 0, slot]);
        constants[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        shaders::translate(&crate::pipeline::test_compute_container(&code, &[constants], 4)).expect("translates")
    };
    let (zero, one) = (translate(0), translate(1));
    assert_eq!(zero.dxil, one.dxil);
    assert_ne!(zero.user_data, one.user_data);
    let Some(mut t) = title() else { return };
    let (Pipe::Compute(a), Pipe::Compute(b)) = (t.compute_pipe(&zero, "a"), t.compute_pipe(&one, "b")) else {
        panic!("not made: {:?}", t.shaders)
    };
    assert!(!std::rc::Rc::ptr_eq(&a, &b));
    assert_eq!(a.binding.as_ref().unwrap().user_data, zero.user_data);
    assert_eq!(b.binding.as_ref().unwrap().user_data, one.user_data);
    assert_eq!((t.shaders.pipelines, t.shaders.cached), (2, 0));
}

/// A compute pipeline Metal has not compiled within the frame's wait is put off, not refused: a
/// later use picks it up, and each miss is counted.
#[test]
fn a_compute_pipeline_put_off_is_made_by_a_later_use() {
    let Some(mut t) = title() else { return };
    let cs = host_shader(HwStage::Cs, read("tests/affine.dxil"));
    t.compile_wait = std::time::Duration::ZERO;
    let mut asks = 0;
    while !matches!(t.compute_pipe(&cs, "a"), Pipe::Compute(_)) {
        asks += 1;
        assert!(asks < 3000, "never made: {:?}", t.shaders);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!((t.shaders.put_off, t.shaders.pipelines, t.shaders.refusals()), (asks, 1, 0));
}

/// Compute pipelines made before the title runs (`prepare_compute_round`) are the ones its first
/// dispatch finds: nothing compiled or put off then. Making them counts nothing as the title's own
/// work, and a shader the host refuses is left for the title's use to refuse.
#[test]
fn compute_pipelines_made_before_the_title_serve_its_first_dispatch() {
    let Some(mut t) = title() else { return };
    let cs = ("compute a".to_owned(), host_shader(HwStage::Cs, read("tests/affine.dxil")));
    let mut paged = ("compute b".to_owned(), host_shader(HwStage::Cs, read("tests/affine.dxil")));
    paged.1.memory_writes = true;
    let (mut left, mut rounds, mut made) = (vec![&cs, &paged], 0, 0);
    while !left.is_empty() {
        let (still, m, failed) = t.prepare_compute_round(left);
        (left, made) = (still, made + m);
        assert_eq!(failed, 0);
        rounds += 1;
        assert!(rounds < 3000, "never made");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(made, 1, "the refused shader is skipped");
    assert_eq!((t.shaders.pipelines, t.shaders.put_off, t.shaders.refusals()), (0, 0, 0));
    t.compile_wait = std::time::Duration::ZERO;
    assert!(matches!(t.compute_pipe(&cs.1, "compute a"), Pipe::Compute(_)), "made at once, with no wait");
    assert_eq!((t.shaders.cached, t.shaders.put_off), (1, 0));
    assert!(t.prepare_compute_round(vec![&cs]).0.is_empty(), "made once");
}

/// What the host cannot give a shader is refused, counted by reason, and logged once; nothing
/// fails.
#[test]
fn shaders_the_host_cannot_run_are_refused_and_counted() {
    let Some(mut t) = title() else { return };
    let dxil = read("tests/affine.dxil");
    let mut paged = host_shader(HwStage::Cs, dxil.clone());
    paged.memory_writes = true;
    let garbage = host_shader(HwStage::Cs, b"DXBC but not really".to_vec());
    for s in [&paged, &paged, &garbage] {
        // The same refusal twice is two refusals of one reason.
        assert!(matches!(t.compute_pipe(s, "x"), Pipe::Refused(_)));
    }
    let ShaderStats { refused, pipelines, .. } = t.shaders.clone();
    assert_eq!(pipelines, 0);
    assert_eq!(refused.len(), 2, "{refused:?}");
    assert!(refused.iter().any(|(why, _)| why.contains("marks the pages")));
    assert!(refused.iter().any(|(why, _)| why.contains("thread group") || why.contains("conversion")));
    // Compute shaders get the page table, and so does a graphics pipeline unless
    // `BAREMETAL_GFX_PAGE_TABLE=0` asks for the old refusal (the reason `unsupported` gives
    // without the table). This one is refused for its layout, which has none of its inputs.
    let mut vs = host_shader(HwStage::Vs, read("tests/fixtures/tri_vs.dxil"));
    vs.memory = true;
    assert!(crate::native::shaders::unsupported(&vs, false).is_some_and(|why| why.contains("graphics pipeline")));
    assert!(crate::native::shaders::unsupported(&vs, true).is_none());
    let g = Graphics::default();
    assert!(matches!(t.render_pipe(&vs, None, &g, "vs"), Pipe::Refused(_)));
    let paged = crate::native::shaders::gfx_page_table();
    assert_eq!(t.shaders.refused.iter().any(|(why, _)| why.contains("graphics pipeline")), !paged);
    assert_eq!(t.shaders.refused.iter().any(|(why, _)| why.contains("the layout lacks")), paged);
    t.refused_translation("y", "no DXIL part".into());
    assert_eq!(t.shaders.refusals(), 5, "{:?}", t.shaders.refused);
}

/// A graphics pipeline from a vertex and pixel shader and a pipeline-state stream's state:
/// the input layout in the shader's signature order, formats, blend, depth, stencil and raster.
#[test]
fn render_pipelines_come_from_the_translated_shaders_and_the_streams_state() {
    let Some(mut t) = title() else { return };
    let vs = host_shader(HwStage::Vs, read("tests/fixtures/tri_vs.dxil"));
    let ps = host_shader(HwStage::Ps, read("tests/fixtures/tri_ps.dxil"));
    // The vertex shader reads POSITION, TEXCOORD, COLOR, in the signature's order.
    let reads = state::vertex_inputs(&vs.dxil).unwrap();
    assert_eq!(
        reads,
        [("POSITION".to_owned(), 0), ("TEXCOORD".to_owned(), 0), ("COLOR".to_owned(), 0)]
    );

    // A stream with the layout, a target and blending on.
    let names = [c"POSITION", c"TEXCOORD", c"COLOR"];
    let formats = [16u32, 16, 2];
    let mut elements = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let mut e = [0u8; 32];
        e[..8].copy_from_slice(&(n.as_ptr() as u64).to_le_bytes());
        for (k, w) in [0, formats[i], 0, u32::MAX, 0, 0].into_iter().enumerate() {
            e[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        elements.extend(e);
    }
    let mut layout = 12u32.to_le_bytes().to_vec();
    layout.extend([0; 4]);
    layout.extend((elements.as_ptr() as u64).to_le_bytes());
    layout.extend(3u32.to_le_bytes());
    layout.extend([0; 4]);
    let mut rts = 15u32.to_le_bytes().to_vec();
    for f in [28u32, 0, 0, 0, 0, 0, 0, 0, 1] {
        rts.extend(f.to_le_bytes());
    }
    rts.extend([0; 4]);
    let mut g = Graphics::default();
    for (kind, s) in [(12u32, &layout), (15, &rts)] {
        // SAFETY: whole subobjects over live elements and names.
        unsafe { g.read(kind, s.as_ptr()) };
    }
    // With no time to wait it is put off while Metal compiles it, not refused: nothing is cached
    // and a later use picks it up.
    t.compile_wait = std::time::Duration::ZERO;
    let mut asks = 0;
    let pipe = loop {
        let pipe = t.render_pipe(&vs, Some(&ps), &g, "tri");
        if matches!(pipe, Pipe::Render(..)) {
            break pipe;
        }
        asks += 1;
        assert!(asks < 3000, "never made: {:?}", t.shaders);
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    assert!(asks > 0);
    assert_eq!((t.shaders.put_off, t.shaders.refusals()), (asks, 0));
    t.compile_wait = std::time::Duration::MAX;
    assert!(matches!(t.render_pipe(&vs, Some(&ps), &g, "tri again"), Pipe::Render(..)));
    assert_eq!((t.shaders.pipelines, t.shaders.cached), (1, 1));

    // A different state is a different pipeline; a layout the shader's input is missing from is
    // refused, not drawn wrong.
    let mut no_layout = Graphics::default();
    // SAFETY: as above, only the formats.
    unsafe { no_layout.read(15, rts.as_ptr()) };
    assert!(matches!(t.render_pipe(&vs, Some(&ps), &no_layout, "bare"), Pipe::Refused(_)));
    // A pixel stage with arguments of its own is converted with the host's layout of them: this
    // fixture (plain HLSL with a texture at t0, not translator output) is then refused, as its
    // texture is in no host layout.
    let mut args = ps.clone();
    args.user_data.push(baremetal_shader::emit::UserData {
        index: 0,
        slot: 0,
        root: baremetal_shader::RootType::Constants,
        dword: 0,
    });
    assert!(matches!(t.render_pipe(&vs, Some(&args), &g, "args"), Pipe::Refused(_)));
    assert!(t.shaders.refused.iter().any(|(why, _)| why.starts_with("args") && why.contains("root signature")));
    assert!(t.shaders.refused.iter().any(|(why, _)| why.contains("layout lacks")));
}

#[test]
fn known_16bit_halves_draw_across_mix_pack_joins_and_odd_compressed_exports() {
    use crate::native::list::NativeList;
    use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc, Topology};

    let mut ms_words = super::mesh_tests::TRIANGLE.to_vec();
    let at = ms_words.iter().position(|&w| w == 0xF800_08CF).unwrap();
    // Two f16 1.0 halves in `v8` so `packed_params` exports `HALF0` for the pixel f16 interp.
    ms_words.splice(at..at, [0x7E10_02FF, 0x3C00_3C00, 0xF800_0201, 0x0000_0008]);
    let ms = super::mesh_tests::translate(HwStage::Vs, &ms_words);

    // Pixel program: `v2` holds a first interpolation half, `s0` picks 1.0 or 0.5 for `v2`'s low
    // half across a branch join, `v0` gets 0.5 in its high half over a barycentric, `v_pack_b32_f16`
    // and `v_pk_mul_f16` read those halves, and `v1` gets only `v_fma_mixlo_f16` (1.0) for a
    // 3-channel compressed export (`en = 0xf`).
    let ps_words: &[u32] = &[
        0xD742_0002, 0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
        0xD75A_0003, 0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0003, // s_cbranch_scc1 else (+3 dwords)
        0xCC21_0002, 0x0A01_E503, // v_fma_mixlo_f16 v2, sel_lo(v3), 1.0, 0
        0xBF82_0002, // s_branch join (+2 dwords)
        0xCC21_0002, 0x0A01_E103, // else: v_fma_mixlo_f16 v2, sel_lo(v3), 0.5, 0
        0xCC22_0000, 0x0A01_E103, // join: v_fma_mixhi_f16 v0, sel_lo(v3), 0.5, 0
        0xD711_1004, 0x0202_0102, // v_pack_b32_f16 v4, v2, v0 op_sel:[0,1,0]
        0xCC10_4004, 0x0A02_0504, // v_pk_mul_f16 v4, v4, v2 op_sel_hi:[1,0]
        0xCC21_0001, 0x0201_E4F2, // v_fma_mixlo_f16 v1, 1.0, 1.0, 0
        0xF800_1C0F, 0x0000_0104, // exp mrt0 v4, v4, v1, v1 done compr vm
        0xBF81_0000, // s_endpgm
    ];
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2;
    let ps_bytes: Vec<_> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_c = baremetal_shader::emit::graphics::container(HwStage::Ps, &ps_bytes, &meta).unwrap();
    let ps = shaders::translate(&ps_c).unwrap();

    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "half16") else {
        panic!("{:?}", t.shaders);
    };
    for (s0, want) in [(1u32, [255u8, 128, 255, 0]), (0, [64, 64, 255, 0])] {
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&color), None);
        list.clear_render_target(&color, [0.0; 4]);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding.clone());
        list.set_graphics_root_constants(0, &[s0]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let mut raw = [0u8; 8 * 8 * 4];
        t.host.backend.read_texture(&color, 0, 0, &mut raw, 8 * 4, 0);
        for px in raw.chunks_exact(4) {
            assert_eq!(px, want, "s0={s0}");
        }
    }
}

#[test]
fn a_2d_compute_sample_selects_the_mip_from_both_quad_gradients() {
    check_compute_gradient_mips([4, 4, 2], false);
    check_compute_gradient_mips([8, 4, 1], false);
    check_compute_gradient_mips([8, 8, 1], true);
}

fn check_compute_gradient_mips(threads: [u32; 3], wave64: bool) {
    use super::addr_tests::{Fixture, VA_A, halves};
    use crate::native::list::NativeList;
    use baremetal_backend::resources::{HeapKind, ResourceBackend};
    use baremetal_shader::native::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use baremetal_shader::{Container, io, ir, resource, structure};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const OUTPUT: usize = 0x6_0000; // Fixture's CPU offset for VA_A + 0x4_0000.
    let vop1 = |op: u32, dst: u32, src: u32| 0x7e00_0000 | dst << 17 | op << 9 | src;
    let vop2 = |op: u32, dst: u32, src0: u32, src1: u32| op << 25 | dst << 17 | src1 << 9 | src0;
    let object = crate::resource::test_texture_at(
        VA_A,
        (64, 64),
        3,
        41,
        baremetal_formats::texture::Swizzle::LINEAR.0,
        0,
    );
    let key = object as usize;
    t.texture_created(key, crate::resource::texture_info(object).unwrap());
    let tex = t.texture_of(key).unwrap();
    let mip_values = [0.25f32, 0.5, 0.75];
    for (level, value) in mip_values.into_iter().enumerate() {
        let width = 64 >> level;
        t.host.backend.upload_texture(
            &tex,
            level,
            0,
            &value.to_le_bytes().repeat(width * width),
            width * 4,
            0,
        );
    }

    let code = [
        0xbe8a_0304, 0xbe8b_0380, // resource table at s[10:11]
        0xf408_0405, 0xfa00_0000, // output buffer descriptor at s[16:19]
        0xf40c_0605, 0xfa00_0020, // input texture descriptor at s[24:31]
        0xbe8c_0305, 0xbe8d_0380, // sampler table at s[12:13]
        0xf408_0806, 0xfa00_0000, // sampler at s[32:35]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        vop2(0x1a, 8, 0x82, 2),  // v8 = z * 4 (z is zero for the 2D groups)
        vop2(0x25, 8, 0x101, 8), // v8 = z * 4 + y
        vop2(0x1a, 8, 0x80 + threads[0].ilog2(), 8),
        vop2(0x25, 8, 0x100, 8), // v8 = (z * 4 + y) * width + x
        vop2(0x1a, 8, 0x84, 8),  // byte offset for float4
        vop1(6, 9, 0x100),       // float(x)
        vop1(6, 10, 0x101),      // float(y)
        vop2(8, 9, 0, 9),        // x * s0
        vop2(8, 10, 1, 10),      // y * s1
        0xf080_0108, 0x0106_0409, // image_sample v4, v[9:10], s[24:31], s[32:35]
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
        0xe070_1000, 0x8004_0408, // buffer_store_dword v4, v8, s[16:19], 0 offen
        0xbf81_0000,
    ];
    let param = |root, user_data, sgprs, slot| RootParam {
        root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot,
    };
    let used = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
        kind, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0,
        dwords, user_data, slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            param(RootType::Constants, 0, 4, 0),
            param(RootType::Table, 4, 1, 1),
            param(RootType::Table, 5, 1, 2),
        ],
        used: vec![
            used(ResourceType::Uav, 0, 4, 4, 1),
            used(ResourceType::Srv, 8, 8, 4, 1),
            used(ResourceType::Sampler, 0, 4, 5, 2),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1 | 2 << 11, threads }),
        code: code.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let ir = ir::build(&native.code, wave64, native.vgprs).unwrap();
    let structured = structure::structure(&ir).unwrap();
    let resources = resource::track(&ir, &native.layout, native.stage, Some(&structured)).unwrap();
    let io = io::raise(&ir, &native).unwrap();
    let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
    let shader = baremetal_shader::emit::emit_with(
        &container, &native, &ir, &structured, &io, &resources, shaders::options(),
    ).unwrap();

    let slots = [0u32; 16];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 2).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 64 * 4, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    let srv = [41, 4, 5768, 0, 0, 3, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), object, &srv, handle + 32);
    assert!(t.host.mirror(handle).unwrap());
    assert!(t.host.mirror(handle + 32).unwrap());

    let samplers = [0u32; 4];
    let sampler_handle = samplers.as_ptr() as u64;
    let sampler_heap = t.host.heap(HeapKind::Sampler, sampler_handle, 1).unwrap();
    let mut sampler = [0u32; 27];
    sampler[3] = 1; // point mip filter
    sampler[6..9].fill(3); // clamp xyz
    sampler[10] = 2.0f32.to_bits();
    crate::descriptor::create_sampler_x(std::ptr::null(), &sampler, sampler_handle);
    assert!(t.host.mirror(sampler_handle).unwrap());

    let Pipe::Compute(pso) = t.compute_pipe(&shader, "compute gradient mips") else {
        panic!("{:?}", t.shaders)
    };
    let lanes = threads.into_iter().product::<u32>() as usize;
    for (x, y, mip) in [(1.0f32, 1.0f32, 0), (1.0, 2.0, 1), (4.0, 1.0, 2), (1.0, 4.0, 2)] {
        f.put(OUTPUT, &[0u32; 64 * 4]);
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), Some(&sampler_heap));
        list.set_compute_pipeline(&pso);
        list.set_compute_root_constants(0, &[x / 64.0, y / 64.0, 0.0, 0.0].map(f32::to_bits));
        list.set_compute_root_table(1, &heap, 0);
        list.set_compute_root_table(2, &sampler_heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let want = mip_values[mip];
        for (lane, bits) in f.get(OUTPUT, lanes * 4).into_iter().step_by(4).enumerate() {
            assert_eq!(f32::from_bits(bits), want, "lane {lane}, scales {x}, {y}");
        }
    }
}

/// Across a translator change, containers are re-translated into the new build's `translated`
/// folder, while any shader whose translated DXIL is byte-identical hits the shared `metal`
/// library and crash cache instead of re-converting (#19).
#[test]
fn byte_identical_dxil_across_translator_builds_reuses_metal_library_and_crash_cache() {
    let Some(msc) = baremetal_metal::msc::converter_for_test() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let (build_a, build_b) = ([0xAA; 32], [0xBB; 32]);
    let (_, trans_a, metal_a) = crate::shader_cache::native_cache_paths(dir.path(), &build_a);
    let (_, trans_b, metal_b) = crate::shader_cache::native_cache_paths(dir.path(), &build_b);
    assert_ne!(trans_a, trans_b);
    assert_eq!(metal_a, metal_b);
    std::fs::create_dir_all(&metal_a).unwrap();

    let unchanged_dxil = read("tests/affine.dxil");
    let changed_v1_dxil = read("tests/fixtures/tri_ps.dxil");
    let changed_v2_dxil = read("tests/fixtures/heap_rw.dxil");

    // Build A converts `unchanged` and `changed_v1` into the shared `metal` directory, and records
    // a compiler crash on an unchanged crashing stage.
    let (stage, lib) = msc.convert(&unchanged_dxil, None).unwrap();
    let unchanged_key = baremetal_metal::disk::key(&[b"unchanged", &unchanged_dxil]);
    baremetal_metal::disk::write(
        &metal_a,
        &unchanged_key,
        &[&stage.to_le_bytes()[..], &lib].concat(),
    );
    let changed_v1_key = baremetal_metal::disk::key(&[b"changed", &changed_v1_dxil]);
    baremetal_metal::disk::write(&metal_a, &changed_v1_key, b"v1");
    baremetal_metal::disk::remember_crash_in(&metal_a, &unchanged_dxil);

    // Build B produces byte-identical DXIL for `unchanged`, and new DXIL for `changed`:
    // `unchanged` hits the cached Metal library and crash record, while `changed_v2` misses both.
    let hit = baremetal_metal::disk::read(&metal_b, &unchanged_key)
        .expect("unchanged DXIL hits shared metal cache");
    assert_eq!(&hit[4..], &lib[..]);
    assert!(baremetal_metal::disk::crashed_in(&metal_b, &unchanged_dxil));

    let changed_v2_key = baremetal_metal::disk::key(&[b"changed", &changed_v2_dxil]);
    assert_eq!(baremetal_metal::disk::read(&metal_b, &changed_v2_key), None);
    assert!(!baremetal_metal::disk::crashed_in(&metal_b, &changed_v2_dxil));
}
