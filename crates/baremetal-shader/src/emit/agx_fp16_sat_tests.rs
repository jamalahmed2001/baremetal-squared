//! `BAREMETAL_AGX_FP16_SAT`: Apple AGX native `half` source modifiers (`fp16`)
//! and known-bits `mul24` shift elision (`sat`). Off by default; cache-keyed via
//! [`TRANSLATION_SWITCHES`].

use super::lower::{self, Lowered, Parts};
use super::{AgxFp16SatOpt, Options, TRANSLATION_SWITCHES, switches_from, with_agx_fp16_sat_opt};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{Container, io, range, resource};

const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop3_mods(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    abs: u8,
    neg: u8,
) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | ((abs as u32 & 7) << 8) | vdst as u32,
        ((neg as u32 & 7) << 29)
            | (src0 as u32 & 0x1FF)
            | (src1 as u32 & 0x1FF) << 9
            | (src2 as u32 & 0x1FF) << 18,
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn vg(n: u8) -> u16 {
    256 + n as u16
}

fn lower_cs(body: &[u32], options: Options) -> Lowered {
    let mut words = Vec::new();
    words.push(s_mov_b32(5, 0x80));
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for i in 0..3u8 {
        words.push(vop1(0x001, i + 1, i as u16)); // v_mov_b32 v{1..3}, s{0..2}
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [64, 1, 1],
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
    .expect("lower compute")
}

#[test]
fn agx_fp16_sat_is_keyed_in_translation_switches() {
    assert!(TRANSLATION_SWITCHES.contains(&"BAREMETAL_AGX_FP16_SAT"));
    assert!(!switches_from(|_| None).contains("BAREMETAL_AGX_FP16_SAT"));
    assert_eq!(
        switches_from(|n| (n == "BAREMETAL_AGX_FP16_SAT").then(|| "all".into())),
        "BAREMETAL_AGX_FP16_SAT=all\n"
    );
}

#[test]
fn agx_fp16_sat_parses_modes() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("bogus")] {
        let m = AgxFp16SatOpt::parse(off);
        assert_eq!(m, AgxFp16SatOpt::Off, "{off:?}");
        assert!(!m.sat() && !m.fp16());
    }
    for all in ["1", "on", "ON", "all", " ALL "] {
        let m = AgxFp16SatOpt::parse(Some(all));
        assert_eq!(m, AgxFp16SatOpt::All, "{all:?}");
        assert!(m.sat() && m.fp16());
    }
    let sat = AgxFp16SatOpt::parse(Some("sat"));
    assert_eq!(sat, AgxFp16SatOpt::Sat);
    assert!(sat.sat() && !sat.fp16());

    let fp16 = AgxFp16SatOpt::parse(Some("fp16"));
    assert_eq!(fp16, AgxFp16SatOpt::Fp16);
    assert!(!fp16.sat() && fp16.fp16());
}

#[test]
fn agx_fp16_sat_elides_mul24_shifts_at_lowering_for_known_24bit_factors() {
    // v_mul_u32_u24 v0, 12, v0 (v0 is tid.x < 64, 12 < 2^24: both known_u24)
    // v_mul_i32_i24 v0, 12, v0 (both known_i24)
    for word in [0x1600_008Cu32, 0x1200_008Cu32] {
        let off = with_agx_fp16_sat_opt(AgxFp16SatOpt::Off, || {
            lower_cs(&[word], Options::default())
        });
        let fp16 = with_agx_fp16_sat_opt(AgxFp16SatOpt::Fp16, || {
            lower_cs(&[word], Options::default())
        });
        let sat = with_agx_fp16_sat_opt(AgxFp16SatOpt::Sat, || {
            lower_cs(&[word], Options::default())
        });
        assert_eq!(off.dxil, fp16.dxil, "fp16-only must not alter mul24 lowering");
        assert_ne!(off.dxil, sat.dxil, "sat must elide known-24 shift pairs");
        assert!(
            sat.dxil.len() < off.dxil.len(),
            "eliding 4 shift instructions should shrink DXIL: {} -> {}",
            off.dxil.len(),
            sat.dxil.len()
        );
        Container::parse(&sat.dxil).expect("valid DXIL container");
    }
}

#[test]
fn agx_fp16_sat_fp16_uses_native_half_abs_and_neg_modifiers() {
    // v_fma_f16 v0, |v1|, -v2, v3 (VOP3 0x34b, abs=bit0, neg=bit1)
    let body = vop3_mods(0x34b, 0, vg(1), vg(2), vg(3), 0b001, 0b010);
    let opts = Options {
        native_f16: true,
        ..Options::default()
    };
    let off = with_agx_fp16_sat_opt(AgxFp16SatOpt::Off, || lower_cs(&body, opts));
    let sat = with_agx_fp16_sat_opt(AgxFp16SatOpt::Sat, || lower_cs(&body, opts));
    let fp16 = with_agx_fp16_sat_opt(AgxFp16SatOpt::Fp16, || lower_cs(&body, opts));
    let all = with_agx_fp16_sat_opt(AgxFp16SatOpt::All, || lower_cs(&body, opts));
    assert_eq!(off.dxil, sat.dxil, "sat-only must not alter fma16 modifiers");
    assert_ne!(off.dxil, fp16.dxil, "fp16 must emit native half FAbs / fsub -0.0h");
    assert_eq!(fp16.dxil, all.dxil);
    Container::parse(&fp16.dxil).expect("valid DXIL container");
}
