//! The structure builder's fences and coherent title memory (`lower::builder`,
//! `Options::builder_fenced` / `Options::builder_coherent`): a coherent load and
//! an atomic at a computed title address get their fences with either option,
//! and with `builder_coherent` every title-memory access also takes the
//! globally coherent UAV of its view pair (#920 / #227).

use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
/// VOP1 `v_mov_b32 v1, 0`.
const V_MOV_V1_ZERO: u32 = 0x7E00_0000 | 1 << 17 | 0x01 << 9 | 128;

/// GLOBAL `op` with address `s[0:1] + v1 + offset`, data `v2`, `glc` as given.
const fn global(op: u32, glc: bool, offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (glc as u32) << 16 | offset,
        1 | 2 << 8 | 2 << 24,
    ]
}

/// A load with `glc` (a builder's poll), an atomic and a store, all at the title address the
/// root constants s[0:1] hold, lowered for the native host.
fn lowered(builder_fenced: bool, builder_coherent: bool) -> lower::Lowered {
    let mut w = vec![V_MOV_V1_ZERO];
    w.extend(global(12, true, 0)); // global_load_dword v2, v1, s[0:1] glc
    w.push(S_WAITCNT_ALL);
    w.extend(global(50, false, 4)); // global_atomic_add v1, v2, s[0:1] offset:4
    w.extend(global(28, false, 8)); // global_store_dword v1, v2, s[0:1] offset:8
    w.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = crate::structure::structure(&p).expect("structure");
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = crate::io::raise(&p, &native).expect("io::raise");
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
        zero_copy_memory: true,
        volume_uav_range: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced,
        builder_coherent,
        view_marks: false,
    })
    .expect("lower")
}

#[test]
fn a_builder_programs_coherent_load_and_atomic_are_fenced() {
    let plain = lowered(false, false);
    assert!(plain.memory, "the accesses are title memory");
    assert_eq!(plain.barriers, 0, "no fences without the option");
    #[cfg(test)]
    assert_eq!(plain.coherent_handles, 0);

    let fenced = lowered(true, false);
    // One fence before the glc load, one each side of the atomic.
    assert_eq!(fenced.barriers, 3);
    assert_eq!(fenced.barrier_modes, vec![10, 10, 10]);
    // The fences-only slice: title memory is bound as without the option.
    assert_eq!(fenced.memory, plain.memory);
    #[cfg(test)]
    assert_eq!(fenced.coherent_handles, 0);

    let coherent = lowered(false, true);
    assert_eq!(coherent.barriers, 3);
    assert_eq!(coherent.barrier_modes, vec![10, 10, 10]);
    #[cfg(test)]
    assert!(coherent.coherent_handles > 0, "title memory uses the coherent UAV");
}
