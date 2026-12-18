//! `BAREMETAL_F16_RNE=1`: RNE `v_cvt_f16_f32` uses DXIL `fptrunc`; RTZ
//! `v_cvt_pkrtz_f16_f32` keeps `legacyF32ToF16`.

use super::lower;
use super::{F16_RNE_OVERRIDE, f16_rne_enabled};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

const S_ENDPGM: u32 = 0xBF81_0000;

fn with_f16_rne<T>(on: bool, f: impl FnOnce() -> T) -> T {
    F16_RNE_OVERRIDE.with(|c| {
        let prev = c.replace(Some(on));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        c.set(prev);
        out.unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop3_pkrtz(vdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    [
        0x35 << 26 | 0x02F << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9,
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

fn lower_body(body: &[u32]) -> lower::Lowered {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, i as u16));
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8));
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
            rsrc2: 2 << 1 | 1 << 7,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = crate::structure::structure(&p).expect("structure");
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = crate::io::raise(&p, &native).expect("io");
    lower::lower(&lower::Parts {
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
    })
    .expect("lower")
}

/// Read the DXBC `SFI0` feature flags word (uncompressed `u64` inside the DXBC container).
fn sfi0_flags(dxil: &[u8]) -> u64 {
    let count = u32::from_le_bytes(dxil[28..32].try_into().unwrap()) as usize;
    for i in 0..count {
        let off = u32::from_le_bytes(dxil[32 + i * 4..36 + i * 4].try_into().unwrap()) as usize;
        if &dxil[off..off + 4] == b"SFI0" {
            return u64::from_le_bytes(dxil[off + 8..off + 16].try_into().unwrap());
        }
    }
    0
}

const NATIVE_16BIT_OPS: u64 = 0x4_0000;

#[test]
fn f16_rne_switch_defaults_off() {
    with_f16_rne(false, || assert!(!f16_rne_enabled()));
    with_f16_rne(true, || assert!(f16_rne_enabled()));
}

#[test]
fn v_cvt_f16_f32_emits_fptrunc_under_f16_rne() {
    // v_cvt_f16_f32 v0, v1 (VOP1 opcode 0x00a)
    let body = [vop1(0x00a, 0, 256 + 1)];
    let off = with_f16_rne(false, || lower_body(&body));
    let on = with_f16_rne(true, || lower_body(&body));
    assert_eq!(
        sfi0_flags(&off.dxil) & NATIVE_16BIT_OPS,
        0,
        "default RNE path is software bits, not native half"
    );
    assert_ne!(
        sfi0_flags(&on.dxil) & NATIVE_16BIT_OPS,
        0,
        "F16_RNE must emit native half (fptrunc path)"
    );
    assert!(
        on.dxil.len() < off.dxil.len(),
        "fptrunc path must be smaller than the software RNE bit sequence ({} vs {})",
        on.dxil.len(),
        off.dxil.len()
    );
    assert_ne!(off.dxil, on.dxil);
}

#[test]
fn v_cvt_pkrtz_f16_f32_keeps_rtz_under_f16_rne() {
    let body = vop3_pkrtz(0, 256 + 1, 256 + 2);
    let off = with_f16_rne(false, || lower_body(&body));
    let on = with_f16_rne(true, || lower_body(&body));
    assert_eq!(
        sfi0_flags(&on.dxil) & NATIVE_16BIT_OPS,
        0,
        "pkrtz must not take the native half fptrunc path"
    );
    assert_eq!(
        off.dxil, on.dxil,
        "pkrtz must remain bit-identical (RTZ) under F16_RNE=1"
    );
}
