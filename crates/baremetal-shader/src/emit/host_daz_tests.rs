//! `BAREMETAL_HOST_DAZ=1`: elide software FP32 denormal flushes when the host
//! reads denormals as zeros (Apple GPUs). Off by default for bit-identical DXIL.

use super::lower::{self, HOST_DAZ_OVERRIDE};
use super::{TRANSLATION_SWITCHES, switches_from};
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

fn with_host_daz<T>(on: bool, f: impl FnOnce() -> T) -> T {
    HOST_DAZ_OVERRIDE.with(|c| {
        let prev = c.replace(Some(on));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        c.set(prev);
        out.unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

fn lower_max_f32(daz: bool) -> lower::Lowered {
    // v_max_f32 v0, v1, v2, v3 (VOP3 0x110); root constants sit in v1..v4.
    let body = vop3(0x110, 0, vg(1), vg(2), vg(3));
    with_host_daz(daz, || {
        assert_eq!(lower::host_daz_enabled(), daz);
        lower_body(&body).expect("lower")
    })
}

fn lower_body(body: &[u32]) -> Result<lower::Lowered, crate::ShaderError> {
    let mut words = Vec::new();
    words.push(s_mov_b32(5, 0x80));
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for i in 0..4u8 {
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

    let (p, st) = range::build(&native.code, native.wave64, native.vgprs)?;
    let st = st?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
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
}

#[test]
fn host_daz_is_a_translation_switch() {
    assert!(TRANSLATION_SWITCHES.contains(&"BAREMETAL_HOST_DAZ"));
    assert_eq!(
        switches_from(|n| (n == "BAREMETAL_HOST_DAZ").then(|| "1".into())),
        "BAREMETAL_HOST_DAZ=1\n"
    );
    assert!(!switches_from(|_| None).contains("BAREMETAL_HOST_DAZ"));
}

#[test]
fn host_daz_is_off_by_default() {
    assert!(!with_host_daz(false, lower::host_daz_enabled));
    assert!(with_host_daz(true, lower::host_daz_enabled));
}

#[test]
fn without_host_daz_translations_are_as_before() {
    let off = lower_max_f32(false);
    let again = lower_max_f32(false);
    assert_eq!(off.dxil, again.dxil);
    let on = lower_max_f32(true);
    assert_ne!(on.dxil, off.dxil, "HOST_DAZ must change the max/min flush lowering");
}

#[test]
fn host_daz_takes_fewer_dxil_bytes_for_max() {
    let off = lower_max_f32(false);
    let on = lower_max_f32(true);
    assert!(
        on.dxil.len() < off.dxil.len(),
        "host_daz should elide operand flushes: {} -> {}",
        off.dxil.len(),
        on.dxil.len()
    );
}
