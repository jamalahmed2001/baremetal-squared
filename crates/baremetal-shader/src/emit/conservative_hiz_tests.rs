//! `Options::min_gather_samples` (`BAREMETAL_CONSERVATIVE_HIZ=1`, port of zverdvd `497a18deb`):
//! single-channel 2D `image_sample_lz` (32-bit coords and data) lowers to one `textureGather.f32`
//! plus three `FMin`s so `CS_InitDepthPyramid3x3` covers every pixel of its footprint.

use super::lower::{self, Lowered, Parts};
use super::{Options, TRANSLATION_SWITCHES, switches_from};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{Container, io, range, resource};

/// Build a wave32 compute shader with one sampled image instruction `[mimg_w0, mimg_w1]` reading
/// SRV `s[8:15]` (table `s0`), immediate sampler `s[20:23]`, coordinates in `v[0..3]`, writing
/// `v4` to raw UAV `s[16:19]` (table `s2`).
fn lower_sample_cs(mimg: [u32; 2], options: Options) -> Lowered {
    let words: Vec<u32> = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0202,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
        0xBE86_0302, // s_mov_b32 s6, s2
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0403,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0x0
        0xBE94_03FF,
        0x0000_0092, // s_mov_b32 s20, 0x92 (clamp)
        0xBE95_0380, // s_mov_b32 s21, 0
        0xBE96_0380, // s_mov_b32 s22, 0
        0xBE97_0380, // s_mov_b32 s23, 0
        0x7E00_02FF,
        0x3F00_0000, // v_mov_b32 v0, 0.5
        0x7E02_02FF,
        0x3F00_0000, // v_mov_b32 v1, 0.5
        0x7E04_02FF,
        0x3F00_0000, // v_mov_b32 v2, 0.5
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        mimg[0],
        mimg[1],
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E06_0280, // v_mov_b32 v3, 0
        0xE070_1000,
        0x8004_0403, // buffer_store_dword v4, v3, s[16:19], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 1,
                slot: 1,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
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
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 2,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [32, 1, 1],
        }),
        code,
    };

    let (p, st) = range::build(&native.code, native.wave64, native.vgprs).expect("range");
    let st = st.expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
    let io = io::raise(&p, &native).expect("io");
    lower::lower_graphics_pruned(
        &Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            mesh_fit: Default::default(),
            atomic_locks: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host: false,
            zero_copy_memory: false,
            volume_uav_range: false,
            rect_list: false,
            copy_params: [0; 32],
            bvh_no_hit: false,
            builder_fenced: false,
            view_marks: false,
        },
        false,
        None,
        options,
    )
    .expect("lower sample compute")
}

#[test]
fn conservative_hiz_is_keyed_in_translation_switches_and_options() {
    assert!(TRANSLATION_SWITCHES.contains(&"BAREMETAL_CONSERVATIVE_HIZ"));
    assert!(!switches_from(|_| None).contains("BAREMETAL_CONSERVATIVE_HIZ"));
    assert_eq!(
        switches_from(|n| (n == "BAREMETAL_CONSERVATIVE_HIZ").then(|| "1".into())),
        "BAREMETAL_CONSERVATIVE_HIZ=1\n"
    );

    let off = Options::default();
    assert!(!off.min_gather_samples);
    let on = Options { min_gather_samples: true, ..off };
    assert_ne!(format!("{off:?}"), format!("{on:?}"));
}

#[test]
fn min_gather_samples_rewrites_only_one_channel_2d_sample_lz_f32() {
    let off = Options::default();
    let on = Options { min_gather_samples: true, ..off };

    // Single-channel 2D image_sample_lz (dmask 0x1 = R, dmask 0x2 = G) must rewrite to
    // textureGather.f32 + 3 FMin ops.
    for (label, dmask) in [("red", 0x1u32), ("green", 0x2u32)] {
        let mimg = [0xF09C_0008 | (dmask << 8), 0x00A2_0400];
        let baseline = lower_sample_cs(mimg, off);
        let gathered = lower_sample_cs(mimg, on);
        assert_ne!(
            baseline.dxil, gathered.dxil,
            "{label} 2D image_sample_lz must change under min_gather_samples"
        );
        Container::parse(&gathered.dxil).expect("valid DXIL container");
    }

    // Multi-channel (dmask 0xf), explicit LOD (image_sample_l, op 0x24), 3D (dim 2), d16 (bit 31),
    // and a16 (bit 30) must stay identical.
    for (label, mimg) in [
        ("dmask 0xf", [0xF09C_0F08, 0x00A2_0400]),
        ("image_sample_l", [0xF090_0108, 0x00A2_0400]),
        ("dim 3D", [0xF09C_0110, 0x00A2_0400]),
        ("d16", [0xF09C_0108, 0x80A2_0400]),
        ("a16", [0xF09C_0108, 0x40A2_0400]),
    ] {
        let baseline = lower_sample_cs(mimg, off);
        let gathered = lower_sample_cs(mimg, on);
        assert_eq!(
            baseline.dxil, gathered.dxil,
            "{label} must remain unchanged under min_gather_samples"
        );
    }
}
