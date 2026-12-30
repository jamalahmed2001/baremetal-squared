//! Apple9 fast-shader transforms: `F16_LEAN`, `FAST_MINMAX`, `FAST_LEGACY_MUL`, `SHADER_CLEAN`.

use super::lower::{self, Lowered, Parts};
use super::shader::{CleanScope, Shader};
use super::{Options, TRANSLATION_SWITCHES, clean, shader_clean_passes, switches_from};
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

const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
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
        words.push(vop1(0x001, i + 1, i as u16));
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
        options,
    )
    .expect("lower compute")
}

#[test]
fn apple9_f16_lean_defaults_off_and_shrinks_cvt_f16() {
    let off = Options::default();
    assert!(!off.f16_lean);
    // v_cvt_f16_f32 v0, v1 (VOP1 0x00a)
    let body = [vop1(0x00A, 0, vg(1))];
    let base = lower_cs(&body, off);
    let lean = lower_cs(&body, Options { f16_lean: true, ..off });
    assert_ne!(base.dxil, lean.dxil, "F16_LEAN must change RNE narrowing");
    assert!(
        lean.dxil.len() < base.dxil.len(),
        "F16_LEAN should shrink v_cvt_f16_f32: {} -> {}",
        base.dxil.len(),
        lean.dxil.len()
    );
    Container::parse(&lean.dxil).expect("valid lean DXIL");
}

#[test]
fn apple9_fast_minmax_defaults_off_and_shrinks_min_max_med3() {
    let off = Options::default();
    assert!(!off.fast_minmax);
    // GFX10 VOP2: v_min_f32=0x0f, v_max_f32=0x10; VOP3 v_med3_f32=0x157
    let max_body = [vop2(0x10, 0, 2, vg(1))];
    let min_body = [vop2(0x0F, 0, 2, vg(1))];
    let med_body = vop3(0x157, 0, vg(1), vg(2), vg(3));
    for (what, body) in [("max", &max_body[..]), ("min", &min_body[..]), ("med3", &med_body[..])] {
        let base = lower_cs(body, off);
        let fast = lower_cs(body, Options { fast_minmax: true, ..off });
        assert_ne!(base.dxil, fast.dxil, "{what}: FAST_MINMAX must change lowering");
        assert!(
            fast.dxil.len() + 8 < base.dxil.len(),
            "{what}: expected large op reduction, {} -> {}",
            base.dxil.len(),
            fast.dxil.len()
        );
        Container::parse(&fast.dxil).expect("valid fast_minmax DXIL");
    }
}

#[test]
fn apple9_fast_legacy_mul_defaults_off_and_shrinks_mul_and_fma() {
    let off = Options::default();
    assert!(!off.fast_legacy_mul);
    // v_mul_legacy_f32 v0, v1, v2 (VOP2 0x07)
    let mul = [vop2(0x07, 0, 2, vg(1))];
    let base_m = lower_cs(&mul, off);
    let fast_m = lower_cs(&mul, Options { fast_legacy_mul: true, ..off });
    assert_ne!(base_m.dxil, fast_m.dxil, "FAST_LEGACY_MUL must change v_mul_legacy_f32");
    assert!(
        fast_m.dxil.len() < base_m.dxil.len(),
        "FAST_LEGACY_MUL should shrink mul: {} -> {}",
        base_m.dxil.len(),
        fast_m.dxil.len()
    );
    // v_fma_legacy_f32 v0, v1, v2, v3 (VOP3 0x140)
    let fma = vop3(0x140, 0, vg(1), vg(2), vg(3));
    let base_f = lower_cs(&fma, off);
    let fast_f = lower_cs(&fma, Options { fast_legacy_mul: true, ..off });
    assert_ne!(base_f.dxil, fast_f.dxil, "FAST_LEGACY_MUL must change v_fma_legacy_f32");
    assert!(
        fast_f.dxil.len() < base_f.dxil.len(),
        "FAST_LEGACY_MUL should shrink fma: {} -> {}",
        base_f.dxil.len(),
        fast_f.dxil.len()
    );
}

#[test]
fn apple9_shader_clean_defaults_off_and_applies_passes() {
    let off = Options::default();
    assert_eq!(off.shader_clean, 0);
    assert_eq!(shader_clean_passes(None, None), 0);
    assert_eq!(shader_clean_passes(Some("0"), Some("31")), 0);
    assert_eq!(shader_clean_passes(Some("1"), None), clean::ALL);
    assert_eq!(shader_clean_passes(Some("1"), Some("6")), 6);
    assert_eq!(shader_clean_passes(Some("1"), Some("0x1")), 1);
    assert_eq!(shader_clean_passes(Some("1"), Some("0xffff")), clean::ALL);

    assert_eq!(Shader::new(false).clean, 0);
    {
        let _scope = CleanScope::new(clean::ALL);
        assert_eq!(Shader::new(true).clean, clean::ALL);
    }
    assert_eq!(Shader::new(false).clean, 0);

    // CleanScope reaches finish via Options::shader_clean on a real translation.
    let body = [
        vop2(0x10, 0, 2, vg(1)),
        vop2(0x10, 0, 2, vg(1)), // duplicate max: REUSE/DEAD material when clean runs
    ];
    let base = lower_cs(&body, off);
    let on = lower_cs(
        &body,
        Options {
            shader_clean: clean::ALL,
            ..off
        },
    );
    assert_ne!(
        base.dxil, on.dxil,
        "SHADER_CLEAN must change finished DXIL when clean passes run"
    );
    assert!(
        on.dxil.len() <= base.dxil.len(),
        "SHADER_CLEAN should not grow the module: {} -> {}",
        base.dxil.len(),
        on.dxil.len()
    );
    Container::parse(&on.dxil).expect("valid clean DXIL");

    assert!(TRANSLATION_SWITCHES.contains(&"BAREMETAL_SHADER_CLEAN"));
    assert!(TRANSLATION_SWITCHES.contains(&"BAREMETAL_F16_LEAN"));
    assert!(TRANSLATION_SWITCHES.contains(&"BAREMETAL_FAST_MINMAX"));
    assert!(TRANSLATION_SWITCHES.contains(&"BAREMETAL_FAST_LEGACY_MUL"));
    assert!(
        switches_from(|n| (n == "BAREMETAL_SHADER_CLEAN").then(|| "1".into()))
            .contains("BAREMETAL_SHADER_CLEAN=1")
    );
}

#[test]
fn apple9_flags_are_independent_when_unset() {
    let off = Options::default();
    let body = [vop2(0x10, 0, 2, vg(1))];
    let a = lower_cs(&body, off);
    let b = lower_cs(
        &body,
        Options {
            f16_lean: false,
            fast_minmax: false,
            fast_legacy_mul: false,
            shader_clean: 0,
            ..off
        },
    );
    assert_eq!(a.dxil, b.dxil, "unset flags must be inert");
}
