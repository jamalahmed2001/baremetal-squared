//! End-to-end Metal GPU verification for cube, 3D mip-ranged, and 1D shader-resource views,
//! 13-dword `D3D12_SAMPLER_DESC` (`View::Sampler`), and shadow comparison samplers.

use super::addr_tests::{Fixture, VA_A, halves, title};
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::title::Pipe;
use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc};
use baremetal_shader::emit::emit_with;
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use baremetal_shader::{Container, io, ir, resource, structure};

fn compile_cs(
    t: &mut crate::native::title::Title<baremetal_metal::metal::Metal>,
    words: &[u32],
    threads: [u32; 3],
    name: &str,
) -> std::rc::Rc<crate::native::list::ComputePso<baremetal_metal::metal::Metal>> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 1,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 3,
                slot: 2,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 2,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Sampler,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 3,
                slot: 2,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1,
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let opts = shaders::options();
    p.thread_counts = opts.thread_counts;
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let c = Container::parse(&empty).expect("container");
    let cs = emit_with(&c, &native, &p, &st, &io, &res, opts).expect("emit");
    let Pipe::Compute(pso) = t.compute_pipe(&cs, name) else {
        panic!("{name} pipeline not made: {:?}", t.shaders);
    };
    pso
}

/// Six compute lanes (`v0 = 0..5`) sample the centre `(s = 1.5, t = 1.5)` of cube face `v0`
/// through `s[8:15]` (table slot 0 in `s2`) and sampler `s[16:19]` (table slot 0 in `s3`),
/// storing the RGBA floats to `s[0:1] + 16 * v0`.
const SAMPLE_CUBE_FACES: &[u32] = &[
    0xBE84_0302, // s_mov_b32 s4, s2
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0303, // s_mov_b32 s6, s3
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0202,
    0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
    0xF408_0403,
    0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0x0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E02_02FF,
    0x3FC0_0000, // v_mov_b32 v1, 1.5
    0x7E04_02FF,
    0x3FC0_0000, // v_mov_b32 v2, 1.5
    0x7E06_0D00, // v_cvt_f32_u32 v3, v0
    0xF09C_0F18,
    0x0082_0401, // image_sample_lz v[4:7], v[1:3], s[8:15], s[16:19] dmask:0xf dim:CUBE
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x3410_0084, // v_lshlrev_b32 v8, 4, v0
    0xDC70_8000,
    0x0000_0408, // global_store_dword v8, v4, s[0:1]
    0xDC70_8004,
    0x0000_0508, // global_store_dword v8, v5, s[0:1] offset:4
    0xDC70_8008,
    0x0000_0608, // global_store_dword v8, v6, s[0:1] offset:8
    0xDC70_800C,
    0x0000_0708, // global_store_dword v8, v7, s[0:1] offset:12
    0xBF81_0000, // s_endpgm
];

#[test]
fn cube_srv_and_d3d12_sampler_sample_all_six_faces_on_metal() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
    desc.dim = TexDim::D2Array;
    desc.depth_or_layers = 6;
    let cube = t.host.texture(&desc).expect("6-slice cubemap backing texture");
    let faces: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 255],
        [0, 255, 255, 255],
    ];
    for (slice, rgba) in faces.iter().enumerate() {
        t.host
            .backend
            .upload_texture(&cube, 0, slice, &rgba.repeat(16), 16, 0);
    }
    let key = std::rc::Rc::as_ptr(&cube) as usize;
    t.host.register_texture(key, &cube);

    let vslots = vec![0u32; 8 * 4];
    let vbase = vslots.as_ptr() as u64;
    let vheap = t.host.heap(HeapKind::Resource, vbase, 4).unwrap();
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[2], srv[5]) = (28, 9, 5768, 1); // RGBA8_UNORM, TEXTURECUBE, 1 mip
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, vbase);
    assert!(t.host.mirror(vbase).unwrap());

    let sslots = vec![0u32; 8 * 4];
    let sbase = sslots.as_ptr() as u64;
    let sheap = t.host.heap(HeapKind::Sampler, sbase, 4).unwrap();
    let smp = [0u32, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0x7F7F_FFFF]; // MIN_MAG_MIP_POINT, CLAMP
    crate::descriptor::create_sampler(std::ptr::null_mut(), &smp, sbase);
    assert!(t.host.mirror(sbase).unwrap());

    let pso = compile_cs(&mut t, SAMPLE_CUBE_FACES, [6, 1, 1], "cube");

    let dst_va = VA_A + 0x4_0000;
    let mut l = NativeList::default();
    l.set_heaps(Some(&vheap), Some(&sheap));
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &halves(dst_va));
    l.set_compute_root_table(1, &vheap, 0);
    l.set_compute_root_table(2, &sheap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);

    let words = f.get(0x6_0000, 24);
    for (face, rgba) in faces.iter().enumerate() {
        let got: [f32; 4] = std::array::from_fn(|c| f32::from_bits(words[face * 4 + c]));
        let want = rgba.map(|b| f32::from(b) / 255.0);
        assert_eq!(got, want, "cube face {face}");
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    crate::descriptor::forget(key);
}

/// [`SAMPLE_CUBE_FACES`], also storing dwords 2 and 3 of the cube's descriptor read as data
/// (the tiled-lighting programs size their cube probes so) to `s[0:1] + 96` and `+ 100`.
fn cube_size_words() -> Vec<u32> {
    let mut w = SAMPLE_CUBE_FACES[..SAMPLE_CUBE_FACES.len() - 1].to_vec();
    w.extend([
        0x7E12_020A, // v_mov_b32 v9, s10 (dword 2)
        0x7E14_020B, // v_mov_b32 v10, s11 (dword 3)
        0x7E16_0280, // v_mov_b32 v11, 0
        0xDC70_8060,
        0x0000_090B, // global_store_dword v11, v9, s[0:1] offset:96
        0xDC70_8064,
        0x0000_0A0B, // global_store_dword v11, v10, s[0:1] offset:100
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// A cube's descriptor read as data holds its view's size and the cube type: dword 2 the
/// height less one at bit 14 (and the width's high bits, 0 for 4), dword 3 the identity
/// swizzle, one level and type 11 (`SQ_RSRC_IMG_CUBE`). Refused before as "an image dimension
/// (cube or MSAA)".
#[test]
fn a_cube_descriptor_read_as_data_gives_its_size_and_type_on_metal() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
    desc.dim = TexDim::D2Array;
    desc.depth_or_layers = 6;
    let cube = t.host.texture(&desc).expect("6-slice cubemap backing texture");
    let key = std::rc::Rc::as_ptr(&cube) as usize;
    t.host.register_texture(key, &cube);
    let vslots = vec![0u32; 8 * 4];
    let vbase = vslots.as_ptr() as u64;
    let vheap = t.host.heap(HeapKind::Resource, vbase, 4).unwrap();
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[2], srv[5]) = (28, 9, 5768, 1); // RGBA8_UNORM, TEXTURECUBE, 1 mip
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, vbase);
    assert!(t.host.mirror(vbase).unwrap());
    let sslots = vec![0u32; 8 * 4];
    let sbase = sslots.as_ptr() as u64;
    let sheap = t.host.heap(HeapKind::Sampler, sbase, 4).unwrap();
    let smp = [0u32, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0x7F7F_FFFF];
    crate::descriptor::create_sampler(std::ptr::null_mut(), &smp, sbase);
    assert!(t.host.mirror(sbase).unwrap());
    let pso = compile_cs(&mut t, &cube_size_words(), [6, 1, 1], "cube size");
    let dst_va = VA_A + 0x4_0000;
    let mut l = NativeList::default();
    l.set_heaps(Some(&vheap), Some(&sheap));
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &halves(dst_va));
    l.set_compute_root_table(1, &vheap, 0);
    l.set_compute_root_table(2, &sheap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    assert_eq!(f.get(0x6_0000 + 96, 2), [3 << 14, 0xB000_0FAC], "dwords 2 and 3");
    crate::descriptor::forget(key);
}

/// Eight compute lanes (`v0 = 0..7`) sample the 8 octants `((b * 2 + 1) * 0.25)` of a 3D volume
/// with `image_sample_lz ... dim:3D`, storing red to `s[0:1] + 4 * v0`.
const SAMPLE_3D_OCTANTS: &[u32] = &[
    0xBE84_0302, // s_mov_b32 s4, s2
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0303, // s_mov_b32 s6, s3
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0202,
    0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
    0xF408_0403,
    0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0x0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    // v1 = ((v0 & 1) * 2 + 1) * 0.25
    0x3602_0081, // v_and_b32 v1, 1, v0
    0x3402_0281, // v_lshlrev_b32 v1, 1, v1
    0x4A02_0281, // v_add_nc_u32 v1, 1, v1
    0x7E02_0D01, // v_cvt_f32_u32 v1, v1
    0x1002_02FF,
    0x3E80_0000, // v_mul_f32 v1, 0.25, v1
    // v2 = (((v0 >> 1) & 1) * 2 + 1) * 0.25
    0x3004_0081, // v_lshrrev_b32 v2, 1, v0
    0x3604_0481, // v_and_b32 v2, 1, v2
    0x3404_0481, // v_lshlrev_b32 v2, 1, v2
    0x4A04_0481, // v_add_nc_u32 v2, 1, v2
    0x7E04_0D02, // v_cvt_f32_u32 v2, v2
    0x1004_04FF,
    0x3E80_0000, // v_mul_f32 v2, 0.25, v2
    // v3 = (((v0 >> 2) & 1) * 2 + 1) * 0.25
    0x3006_0082, // v_lshrrev_b32 v3, 2, v0
    0x3606_0681, // v_and_b32 v3, 1, v3
    0x3406_0681, // v_lshlrev_b32 v3, 1, v3
    0x4A06_0681, // v_add_nc_u32 v3, 1, v3
    0x7E06_0D03, // v_cvt_f32_u32 v3, v3
    0x1006_06FF,
    0x3E80_0000, // v_mul_f32 v3, 0.25, v3
    0xF09C_0110,
    0x0082_0401, // image_sample_lz v4, v[1:3], s[8:15], s[16:19] dmask:0x1 dim:3D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x3410_0082, // v_lshlrev_b32 v8, 2, v0
    0xDC70_8000,
    0x0000_0408, // global_store_dword v8, v4, s[0:1]
    0xBF81_0000, // s_endpgm
];

/// Four compute lanes (`v0 = 0..3`) sample `(2 * v0 + 1) * 0.125` of a 4-texel 1D texture with
/// `image_sample_lz ... dim:1D`, storing red to `s[0:1] + 4 * v0`.
const SAMPLE_1D_TEXELS: &[u32] = &[
    0xBE84_0302, // s_mov_b32 s4, s2
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0303, // s_mov_b32 s6, s3
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0202,
    0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
    0xF408_0403,
    0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0x0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x3402_0081, // v_lshlrev_b32 v1, 1, v0
    0x4A02_0281, // v_add_nc_u32 v1, 1, v1
    0x7E02_0D01, // v_cvt_f32_u32 v1, v1
    0x1002_02FF,
    0x3E00_0000, // v_mul_f32 v1, 0.125, v1
    0xF09C_0100,
    0x0082_0401, // image_sample_lz v4, v1, s[8:15], s[16:19] dmask:0x1 dim:1D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x3410_0082, // v_lshlrev_b32 v8, 2, v0
    0xDC70_8000,
    0x0000_0408, // global_store_dword v8, v4, s[0:1]
    0xBF81_0000, // s_endpgm
];

#[test]
fn volume_3d_mip_ranged_srv_and_1d_srv_read_expected_texels_on_metal() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    // 4x4x4 3D volume with 2 mips: mip 0 holds 3, mip 1 (2x2x2) holds 10 * (1 + i) in red.
    let mut d3_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
    d3_desc.dim = TexDim::D3;
    d3_desc.depth_or_layers = 4;
    d3_desc.mips = 2;
    let vol = t.host.texture(&d3_desc).expect("4x4x4 2-mip 3D texture");
    t.host
        .backend
        .upload_texture(&vol, 0, 0, &[3u8, 0, 0, 255].repeat(64), 16, 64);
    let mip1: Vec<u8> = (0..8u8)
        .flat_map(|i| [10 * (i + 1), 0, 0, 255])
        .collect();
    t.host.backend.upload_texture(&vol, 1, 0, &mip1, 8, 16);
    let key_3d = std::rc::Rc::as_ptr(&vol) as usize;
    t.host.register_texture(key_3d, &vol);

    // 8x1 2-mip 1D texture (height-1 2D backing, as MSC lowers `Texture1D`): mip 0 holds 7,
    // mip 1 (4x1) holds 50 * (1 + i) in red.
    let mut d1_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 1);
    d1_desc.mips = 2;
    let tex1d = t.host.texture(&d1_desc).expect("8-texel 2-mip 1D backing texture");
    t.host
        .backend
        .upload_texture(&tex1d, 0, 0, &[7u8, 0, 0, 255].repeat(8), 32, 0);
    let row1d: Vec<u8> = (0..4u8)
        .flat_map(|i| [50 * (i + 1), 0, 0, 255])
        .collect();
    t.host.backend.upload_texture(&tex1d, 1, 0, &row1d, 16, 0);
    let key_1d = std::rc::Rc::as_ptr(&tex1d) as usize;
    t.host.register_texture(key_1d, &tex1d);

    let vslots = vec![0u32; 8 * 4];
    let vbase = vslots.as_ptr() as u64;
    let vheap = t.host.heap(HeapKind::Resource, vbase, 4).unwrap();
    // Slot 0: TEXTURE3D SRV narrowed to mip 1 (`MostDetailedMip = 1, MipLevels = 1`).
    let mut srv3d = [0u32; 10];
    (srv3d[0], srv3d[1], srv3d[2], srv3d[4], srv3d[5]) = (28, 8, 5768, 1, 1);
    crate::descriptor::create_srv(std::ptr::null_mut(), key_3d as _, &srv3d, vbase);
    // Slot 1: TEXTURE1D SRV narrowed to mip 1 (`MostDetailedMip = 1, MipLevels = 1`).
    let mut srv1d = [0u32; 10];
    (srv1d[0], srv1d[1], srv1d[2], srv1d[4], srv1d[5]) = (28, 2, 5768, 1, 1);
    crate::descriptor::create_srv(std::ptr::null_mut(), key_1d as _, &srv1d, vbase + 32);
    assert!(t.host.mirror(vbase).unwrap() && t.host.mirror(vbase + 32).unwrap());

    let sslots = vec![0u32; 8 * 2];
    let sbase = sslots.as_ptr() as u64;
    let sheap = t.host.heap(HeapKind::Sampler, sbase, 2).unwrap();
    let smp = [0u32, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0x7F7F_FFFF];
    crate::descriptor::create_sampler(std::ptr::null_mut(), &smp, sbase);
    assert!(t.host.mirror(sbase).unwrap());

    let pso_3d = compile_cs(&mut t, SAMPLE_3D_OCTANTS, [8, 1, 1], "vol3d_mip1");
    let pso_1d = compile_cs(&mut t, SAMPLE_1D_TEXELS, [4, 1, 1], "tex1d");

    let mut l3 = NativeList::default();
    l3.set_heaps(Some(&vheap), Some(&sheap));
    l3.set_compute_pipeline(&pso_3d);
    l3.set_compute_root_constants(0, &halves(VA_A + 0x4_2000));
    l3.set_compute_root_table(1, &vheap, 0);
    l3.set_compute_root_table(2, &sheap, 0);
    l3.dispatch(1, 1, 1).unwrap();

    let mut l1 = NativeList::default();
    l1.set_heaps(Some(&vheap), Some(&sheap));
    l1.set_compute_pipeline(&pso_1d);
    l1.set_compute_root_constants(0, &halves(VA_A + 0x4_2100));
    l1.set_compute_root_table(1, &vheap, 1);
    l1.set_compute_root_table(2, &sheap, 0);
    l1.dispatch(1, 1, 1).unwrap();

    super::run(&t.host, &[&l3, &l1]);

    let w3 = f.get(0x6_2000, 8);
    for (i, &bits) in w3.iter().enumerate() {
        let want = f32::from(10 * (i as u8 + 1)) / 255.0;
        assert_eq!(f32::from_bits(bits), want, "3D mip 1 octant {i}");
    }
    let w1 = f.get(0x6_2100, 4);
    for (i, &bits) in w1.iter().enumerate() {
        let want = f32::from(50 * (i as u8 + 1)) / 255.0;
        assert_eq!(f32::from_bits(bits), want, "1D texel {i}");
    }
    crate::descriptor::forget(key_3d);
    crate::descriptor::forget(key_1d);
}

/// Two compute lanes (`v0 = 0..1`) run `image_sample_c_lz` (`v1` = reference `0.5`,
/// `v2 = (2 * v0 + 1) * 0.25`, `v3 = 0.5`) against a `2x1` `D32Float` shadow map (`[0.75, 0.25]`).
const SAMPLE_SHADOW_CMP: &[u32] = &[
    0xBE84_0302, // s_mov_b32 s4, s2
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0303, // s_mov_b32 s6, s3
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0202,
    0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
    0xF408_0403,
    0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0x0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E02_02F0, // v_mov_b32 v1, 0.5 (z-compare reference)
    0x3404_0081, // v_lshlrev_b32 v2, 1, v0
    0x4A04_0481, // v_add_nc_u32 v2, 1, v2
    0x7E04_0D02, // v_cvt_f32_u32 v2, v2
    0x1004_04FF,
    0x3E80_0000, // v_mul_f32 v2, 0.25, v2
    0x7E06_02F0, // v_mov_b32 v3, 0.5
    0xF0BC_0108,
    0x0082_0401, // image_sample_c_lz v4, v[1:3], s[8:15], s[16:19] dmask:0x1 dim:2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x3410_0082, // v_lshlrev_b32 v8, 2, v0
    0xDC70_8000,
    0x0000_0408, // global_store_dword v8, v4, s[0:1]
    0xBF81_0000, // s_endpgm
];

#[test]
fn shadow_comparison_samplers_evaluate_depth_comparisons_on_metal() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    let mut desc = TextureDesc::d2(Format::D32Float, 2, 1);
    desc.render_target = true;
    let shadow = t.host.texture(&desc).expect("2x1 D32Float shadow map");
    let depths: [u8; 8] = [0.75f32.to_le_bytes(), 0.25f32.to_le_bytes()]
        .concat()
        .try_into()
        .unwrap();
    t.host.backend.upload_texture(&shadow, 0, 0, &depths, 8, 0);
    let key = std::rc::Rc::as_ptr(&shadow) as usize;
    t.host.register_texture(key, &shadow);

    let vslots = vec![0u32; 8 * 2];
    let vbase = vslots.as_ptr() as u64;
    let vheap = t.host.heap(HeapKind::Resource, vbase, 2).unwrap();
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[2], srv[5]) = (41, 4, 5768, 1); // R32_FLOAT over D32_FLOAT, TEXTURE2D
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, vbase);
    assert!(t.host.mirror(vbase).unwrap());

    let sslots = vec![0u32; 8 * 2];
    let sbase = sslots.as_ptr() as u64;
    let sheap = t.host.heap(HeapKind::Sampler, sbase, 2).unwrap();
    // Slot 0: console shadow sampler (`CreateSamplerX`, LESS_EQUAL = 4).
    let mut console_smp = [0u32; 27];
    (console_smp[6], console_smp[7], console_smp[8], console_smp[16]) = (3, 3, 3, 4);
    crate::descriptor::create_sampler_x(std::ptr::null_mut(), &console_smp, sbase);
    // Slot 1: D3D12 comparison sampler (`CreateSampler`, COMPARISON_MIN_MAG_MIP_POINT = 0x80, LESS_EQUAL = 4).
    let d3d_smp = [0x80u32, 3, 3, 3, 0, 1, 4, 0, 0, 0, 0, 0, 0x7F7F_FFFF];
    crate::descriptor::create_sampler(std::ptr::null_mut(), &d3d_smp, sbase + 16);
    assert!(t.host.mirror(sbase).unwrap() && t.host.mirror(sbase + 16).unwrap());

    let pso = compile_cs(&mut t, SAMPLE_SHADOW_CMP, [2, 1, 1], "shadow_cmp");

    for (slot, label) in [(0usize, "ConsoleSampler"), (1usize, "D3D12 Sampler")] {
        let dst_va = VA_A + 0x4_1000 + (slot as u64) * 64;
        let mut l = NativeList::default();
        l.set_heaps(Some(&vheap), Some(&sheap));
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &halves(dst_va));
        l.set_compute_root_table(1, &vheap, 0);
        l.set_compute_root_table(2, &sheap, slot);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);

        let words = f.get(0x6_1000 + slot * 64, 2);
        let got = [f32::from_bits(words[0]), f32::from_bits(words[1])];
        assert_eq!(got, [1.0, 0.0], "{label} shadow comparison failed");
    }
    crate::descriptor::forget(key);
}
