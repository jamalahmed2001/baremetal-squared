//! `BAREMETAL_RCP_FAST` / `Options::rcp_fast`: Cs/Ps reciprocals as `arcp` fdiv.

use super::bitcode::{Bin, Module, Term, Attr};
use super::container::SigElement;
use super::lower::{self, Lowered, Parts};
use super::{Options, TRANSLATION_SWITCHES, switches_from};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, range, resource};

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

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn vg(n: u8) -> u16 {
    256 + n as u16
}

fn element(name: &str, index: u32, kind: u8, row: u32, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols,
        usage: 0,
        half: false,
    }
}

fn parts_base<'a>(
    native: &'a NativeProgram,
    p: &'a crate::ir::Program,
    st: &'a crate::structure::Structured,
    io: &'a crate::io::Io,
    res: &'a crate::resource::Resources,
    outputs: Vec<SigElement>,
) -> Parts<'a> {
    Parts {
        native,
        p,
        st,
        io,
        res,
        inputs: Vec::new(),
        outputs,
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
    }
}

fn lower_rcp_cs(rcp_fast: bool) -> Lowered {
    // v_rcp_f32 v0, v1; v_rcp_iflag_f32 v0, v1 (after root constants → v1..v4).
    let body = [
        vop1(0x02a, 0, vg(1)), // v_rcp_f32
        vop1(0x02b, 0, vg(1)), // v_rcp_iflag_f32
    ];
    let mut words = Vec::new();
    words.push(s_mov_b32(5, 0x80));
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, i as u16));
    }
    words.extend_from_slice(&body);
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
            threads: [1, 1, 1],
        }),
        code,
    };
    let (p, st) = range::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = st.unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = parts_base(&native, &p, &st, &io, &res, Vec::new());
    lower::lower_graphics_pruned(
        &parts,
        false,
        None,
        Options { rcp_fast, ..Options::default() },
    )
    .expect("lower cs")
}

fn lower_rcp_graphics(stage: HwStage, rcp_fast: bool) -> Lowered {
    let (exp0, exp1) = match stage {
        HwStage::Ps => (0xF800_180Fu32, 0x0101_0101), // exp mrt0 v1..
        HwStage::Vs => (0xF800_08CF, 0x0101_0101),     // exp pos0 v1..
        _ => unreachable!(),
    };
    let words = [
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_5500, // v_rcp_f32 v1, v0
        0x7E04_5700, // v_rcp_iflag_f32 v2, v0
        exp0,
        exp1,
        0xBF81_0000,
    ];
    let (stage_io, outputs) = match stage {
        HwStage::Ps => (
            StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            vec![element("SV_Target", 0, 16, 0, 4)],
        ),
        HwStage::Vs => (
            StageIo::Vs {
                inputs: vec![],
                outputs: vec![],
            },
            vec![element("SV_Position", 0, 3, 0, 4)],
        ),
        _ => unreachable!(),
    };
    let native = NativeProgram {
        stage,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: stage_io,
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = parts_base(&native, &p, &st, &io, &res, outputs);
    lower::lower_graphics_pruned(
        &parts,
        false,
        None,
        Options { rcp_fast, ..Options::default() },
    )
    .unwrap_or_else(|e| panic!("lower {stage:?}: {e}"))
}

#[test]
fn rcp_fast_is_a_translation_switch() {
    assert!(TRANSLATION_SWITCHES.contains(&"BAREMETAL_RCP_FAST"));
    assert_eq!(
        switches_from(|n| (n == "BAREMETAL_RCP_FAST").then(|| "1".into())),
        "BAREMETAL_RCP_FAST=1\n"
    );
    assert!(!switches_from(|_| None).contains("BAREMETAL_RCP_FAST"));
}

#[test]
fn rcp_fast_defaults_off_and_matches_explicit_false() {
    assert!(!Options::default().rcp_fast);
    let a = lower_rcp_cs(false);
    let b = lower_rcp_cs(false);
    assert_eq!(a.dxil, b.dxil);
    let off = lower_rcp_graphics(HwStage::Ps, false);
    assert_eq!(off.dxil, lower_rcp_graphics(HwStage::Ps, false).dxil);
}

#[test]
fn rcp_fast_emits_arcp_on_cs_and_ps_only() {
    let cs_off = lower_rcp_cs(false);
    let cs_on = lower_rcp_cs(true);
    assert_ne!(cs_on.dxil, cs_off.dxil, "Cs must emit arcp fdiv when rcp_fast");

    let ps_off = lower_rcp_graphics(HwStage::Ps, false);
    let ps_on = lower_rcp_graphics(HwStage::Ps, true);
    assert_ne!(ps_on.dxil, ps_off.dxil, "Ps must emit arcp fdiv when rcp_fast");

    let vs_off = lower_rcp_graphics(HwStage::Vs, false);
    let vs_on = lower_rcp_graphics(HwStage::Vs, true);
    // Vs/Ms keep exact fdiv (same stage gate: only Cs|Ps take arcp).
    assert_eq!(vs_on.dxil, vs_off.dxil, "Vs/Ms must keep exact fdiv");
}

fn write_rcp_module(arcp: bool) -> (Vec<u8>, usize, usize) {
    let mut m = Module::default();
    let void = m.void();
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let _ = m.new_block();
    let f32t = m.float();
    let (one, x) = (m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
    let sink_ty = m.func_ty(void, vec![f32t]);
    let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
    let op = if arcp { Bin::DivArcp } else { Bin::SDiv };
    let div = m.bin(0, op, one, x);
    let _ = m.call(0, sink, vec![div]);
    m.terminate(0, Term::Ret);
    (
        m.write(),
        m.written_bin_ops(f32t, Bin::SDiv),
        m.written_bin_ops(f32t, Bin::DivArcp),
    )
}

#[test]
fn div_arcp_writes_sdiv_with_arcp_fast_math_flag() {
    let (exact, sdiv_e, arcp_e) = write_rcp_module(false);
    let (fast, sdiv_a, arcp_a) = write_rcp_module(true);
    assert_eq!((sdiv_e, arcp_e), (1, 0));
    assert_eq!((sdiv_a, arcp_a), (0, 1));
    assert_ne!(exact, fast, "arcp flag must change the written binop record");
}
