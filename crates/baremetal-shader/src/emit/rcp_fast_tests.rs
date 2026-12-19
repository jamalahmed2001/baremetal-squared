//! `Options::rcp_fast` (`BAREMETAL_RCP_FAST=1`, port of zverdvd `68f0d31ad`):
//! emit `fdiv arcp` for `v_rcp_f32` and `v_rcp_iflag_f32` in compute and pixel
//! shaders only, leaving vertex/mesh position shaders exact.

use super::bitcode::{Attr, Bin, Module, Term, opt};
use super::container::SigElement;
use super::lower::{self, Lowered, Parts};
use super::{Options, translate_with};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{Container, io, ir, range, resource, structure};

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

fn sig(name: &str, index: u32, kind: u8, row: u32, cols: u8) -> SigElement {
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

fn lower_cs_rcp(op: u16, rcp_fast: bool) -> Lowered {
    let mut words = Vec::new();
    words.push(s_mov_b32(5, 0x80));
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.push(vop1(0x001, 1, 0)); // v_mov_b32 v1, s0
    words.push(vop1(op, 0, vg(1))); // v_rcp_f32 / v_rcp_iflag_f32 v0, v1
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
        Options { rcp_fast, ..Options::default() },
    )
    .expect("lower compute")
}

fn lower_ps_rcp(op: u16, rcp_fast: bool) -> Lowered {
    let words = [
        0x7E02_02F0u32,   // v_mov_b32 v1, 0.5
        vop1(op, 0, vg(1)), // v_rcp_f32 / v_rcp_iflag_f32 v0, v1
        0xF800_180F,
        0x0000_0000, // exp mrt0 v0, v0, v0, v0 done vm
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
    let io = io::raise(&p, &native).expect("io");
    lower::lower_graphics_pruned(
        &Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![sig("SV_Target", 0, 16, 0, 4)],
            prims: vec![],
            mesh_stride: 0,
            mesh_fit: Default::default(),
            atomic_locks: false,
            bvh_no_hit: false,
            builder_fenced: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host: false,
            zero_copy_memory: false,
            volume_uav_range: false,
            view_marks: false,
            rect_list: false,
            copy_params: [0; 32],
        },
        false,
        None,
        Options { rcp_fast, ..Options::default() },
    )
    .expect("lower pixel")
}

#[test]
fn rcp_fast_defaults_off_and_changes_options_key() {
    let off = Options::default();
    assert!(!off.rcp_fast);
    let on = Options { rcp_fast: true, ..off };
    assert_ne!(format!("{off:?}"), format!("{on:?}"));
}

#[test]
fn rcp_fast_changes_compute_and_pixel_for_both_rcp_opcodes() {
    for op in [0x02a, 0x02b] {
        let cs_off = lower_cs_rcp(op, false);
        let cs_on = lower_cs_rcp(op, true);
        assert_ne!(cs_off.dxil, cs_on.dxil, "CS op {op:#x} must emit arcp");
        Container::parse(&cs_on.dxil).expect("valid CS DXIL container");

        let ps_off = lower_ps_rcp(op, false);
        let ps_on = lower_ps_rcp(op, true);
        assert_ne!(ps_off.dxil, ps_on.dxil, "PS op {op:#x} must emit arcp");
        Container::parse(&ps_on.dxil).expect("valid PS DXIL container");
    }
}

#[test]
fn rcp_fast_leaves_vertex_position_shaders_exact() {
    let words: [u32; 8] = [
        0x7E04_02F0,        // v_mov_b32 v2, 0.5
        vop1(0x02a, 3, vg(2)), // v_rcp_f32 v3, v2
        vop1(0x02b, 4, vg(2)), // v_rcp_iflag_f32 v4, v2
        0x7E0C_02F2,        // v_mov_b32 v6, 1.0
        0xF800_08CF,
        0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        S_ENDPGM,
        0,
    ];
    let bytes: Vec<u8> = words[..7].iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut meta = [0u8; 0x10];
    meta[12] = 0x40;
    let raw = super::graphics::container(HwStage::Vs, &bytes, &meta).expect("vs container");
    let exact = translate_with(&raw, Options { rcp_fast: false, ..Options::default() }).expect("vs exact");
    let fast = translate_with(&raw, Options { rcp_fast: true, ..Options::default() }).expect("vs fast");
    assert_eq!(
        exact.dxil, fast.dxil,
        "vertex shaders must keep exact division so depth and colour passes agree"
    );
}

#[test]
fn div_arcp_writes_distinct_bitcode_and_does_not_cse_with_exact_sdiv() {
    let build = |div_op: Bin| {
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let void = m.void();
        let read_ty = m.func_ty(f32t, vec![i32t]);
        let write_ty = m.func_ty(void, vec![f32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(read_ty);
        m.ptr(write_ty);
        m.ptr(main_ty);
        let read = m.function("dx.op.loadInput.f32", read_ty, Some(Attr::ReadNone), false);
        let write = m.function("dx.op.storeOutput.f32", write_ty, Some(Attr::NoUnwind), false);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let zero = m.i32(0);
        let x = m.call(b, read, vec![zero]);
        let one = m.f32(1.0f32.to_bits());
        let r = m.bin(b, div_op, one, x);
        m.call(b, write, vec![r]);
        m.terminate(b, Term::Ret);
        m.write()
    };
    assert_ne!(build(Bin::SDiv), build(Bin::DivArcp));

    // REUSE must keep an exact SDiv and a DivArcp of the same operands distinct.
    let mut m = Module::default();
    let f32t = m.float();
    let i32t = m.int(32);
    let void = m.void();
    let read_ty = m.func_ty(f32t, vec![i32t]);
    let write_ty = m.func_ty(void, vec![f32t, f32t]);
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(read_ty);
    m.ptr(write_ty);
    m.ptr(main_ty);
    let read = m.function("dx.op.loadInput.f32", read_ty, Some(Attr::ReadNone), false);
    let write = m.function("dx.op.storeOutput.f32", write_ty, Some(Attr::NoUnwind), false);
    m.function("main", main_ty, None, true);
    let b = m.new_block();
    let zero = m.i32(0);
    let x = m.call(b, read, vec![zero]);
    let one = m.f32(1.0f32.to_bits());
    let exact = m.bin(b, Bin::SDiv, one, x);
    let fast = m.bin(b, Bin::DivArcp, one, x);
    m.call(b, write, vec![exact, fast]);
    m.terminate(b, Term::Ret);
    m.optimise(opt::FOLD | opt::REUSE | opt::DEAD);
    assert_eq!(m.written_bin_ops(f32t, Bin::SDiv), 1, "exact SDiv survives");
    assert_eq!(
        m.written_bin_ops(f32t, Bin::DivArcp),
        1,
        "REUSE must not merge exact SDiv with DivArcp"
    );
}
