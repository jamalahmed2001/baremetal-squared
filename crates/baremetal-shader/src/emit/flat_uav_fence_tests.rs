//! Non-LDS `Fields::Flat` global stores must set `writes_uavs` so `s_barrier`
//! gets a device/UAV fence (Playbook / WinMac #46 Flat UAV fence).

use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const V_MOV_V1_ZERO: u32 = 0x7E00_0000 | 1 << 17 | 0x01 << 9 | 128;
const V_MOV_V2_ONE: u32 = 0x7E00_0000 | 2 << 17 | 0x01 << 9 | 129;

const fn global_store_dword(offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | 28 << 18 | 2 << 14 | offset,
        1 | 2 << 8 | 2 << 24,
    ]
}

fn lowered_flat_store_barrier() -> lower::Lowered {
    let mut w = vec![V_MOV_V1_ZERO, V_MOV_V2_ONE];
    w.extend(global_store_dword(0));
    w.push(S_BARRIER);
    w.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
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
            // One console wave: not the multi-wave synchronized schedule.
            threads: [64, 1, 1],
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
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
        zero_copy_memory: true,
        volume_uav_range: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
        view_marks: false,
    })
    .expect("lower")
}

#[test]
fn flat_global_store_gives_s_barrier_a_uav_fence() {
    let l = lowered_flat_store_barrier();
    assert!(l.barriers >= 1, "title s_barrier must lower");
    assert!(
        l.uav_fences >= 1,
        "non-LDS Flat store must set writes_uavs so barriers fence UAVs; got modes {:?}",
        l.barrier_modes
    );
    assert!(
        l.barrier_modes.iter().any(|&m| m & 2 != 0),
        "expected UAV fence bit (2) in {:?}",
        l.barrier_modes
    );
}
