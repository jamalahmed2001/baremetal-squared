//! A title `s_barrier` in a program that writes UAVs orders both LDS and UAV memory across the
//! group (#323). Apple's Metal Shader Converter lowers a combined `dx.op.barrier` (mode `1|2|8`)
//! to an execution-only rendezvous after an atomic fence, so the rendezvous no longer carries the
//! thread-group memory flag. Synthetic GFX10 of our own (assembled with `llvm-mc -arch=amdgcn
//! -mcpu=gfx1030 -mattr=+wavefrontsize32`), translated and run on Metal. No instructions or data
//! come from a title. Skipped without the converter.

use super::addr_tests::{Fixture, VA_A, halves, title};
use crate::native::{list::NativeList, shaders, title::Pipe};
use baremetal_backend::resources::HeapKind;
use baremetal_shader::emit::{BarrierFence, HostShader, Options, emit_with};
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use baremetal_shader::{Container, io, ir, resource, structure};

/// Pool offset of the UAV (`VA_A + 0x4_0000`).
const OUTPUT: usize = 0x6_0000;
/// Groups a dispatch: thread `t` of group `g` keeps a UAV word at byte `64 + 4 * (256 g + t)`, so
/// all of them fit in the 256 KiB the fixture maps there.
const GROUPS: u32 = 128;

/// Groups of 256 threads (eight 32-lane waves). `s0` is a run number, `s[4:5]` the UAV's table
/// (one raw buffer), `s6` the group id. Wave `w` spins `200 w + 1` scalar trips first, so the
/// waves arrive in turn. Each thread puts `256 g + t + s0` in its LDS word and in its UAV word,
/// waits for both (`s_waitcnt lgkmcnt(0)`, `s_waitcnt_vscnt null, 0`) and meets the group at an
/// `s_barrier`. Then it reads thread `(t + 32) & 255`'s LDS word and UAV word (`glc dlc`: past this
/// wave's caches), the next wave's, and counts each that is not that thread's value with
/// `buffer_atomic_add`: LDS at byte 0, UAV at byte 4. Thread 0 adds 1 at byte 8, so the count of
/// groups says that every group ran.
const FENCED_EXCHANGE: [u32; 58] = [
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0402, 0xFA00_0000, // s_load_dwordx4 s[16:19], s[4:5], 0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x8F07_8806, // s_lshl_b32 s7, s6, 8
    0x4A04_0007, // v_add_nc_u32 v2, s7, v0
    0x4A04_0400, // v_add_nc_u32 v2, s0, v2
    0x7E10_0500, // v_readfirstlane_b32 s8, v0
    0x9008_8508, // s_lshr_b32 s8, s8, 5 (the wave)
    0x9309_FF08, 0x0000_00C8, // s_mul_i32 s9, s8, 200
    0x8009_8109, // s_add_u32 s9, s9, 1
    0x8089_8109, // DELAY: s_sub_u32 s9, s9, 1
    0xBF07_8009, // s_cmp_lg_u32 s9, 0
    0xBF85_FFFD, // s_cbranch_scc1 DELAY
    0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
    0x8F0A_8207, // s_lshl_b32 s10, s7, 2
    0x4A06_020A, // v_add_nc_u32 v3, s10, v1
    0x4A06_06C0, // v_add_nc_u32 v3, 64, v3
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE070_1000, 0x8004_0203, // buffer_store_dword v2, v3, s[16:19], 0 offen
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBBFD_0000, // s_waitcnt_vscnt null, 0
    0xBF8A_0000, // s_barrier
    0x4A08_00A0, // v_add_nc_u32 v4, 32, v0
    0x3608_08FF, 0x0000_00FF, // v_and_b32 v4, 0xff, v4
    0x340A_0882, // v_lshlrev_b32 v5, 2, v4
    0xD8D8_0000, 0x0600_0005, // ds_read_b32 v6, v5
    0x4A0E_0A0A, // v_add_nc_u32 v7, s10, v5
    0x4A0E_0EC0, // v_add_nc_u32 v7, 64, v7
    0xE030_D000, 0x8004_0807, // buffer_load_dword v8, v7, s[16:19], 0 offen glc dlc
    0x4A12_0807, // v_add_nc_u32 v9, s7, v4
    0x4A12_1200, // v_add_nc_u32 v9, s0, v9
    0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
    0x7E14_0281, // v_mov_b32 v10, 1
    0x7E16_0280, // v_mov_b32 v11, 0
    0x7D8A_1306, // v_cmp_ne_u32 vcc_lo, v6, v9
    0xBE8B_3C6A, // s_and_saveexec_b32 s11, vcc_lo
    0xE0C8_1000, 0x8004_0A0B, // buffer_atomic_add v10, v11, s[16:19], 0 offen
    0xBEFE_030B, // s_mov_b32 exec_lo, s11
    0x7E16_0284, // v_mov_b32 v11, 4
    0x7D8A_1308, // v_cmp_ne_u32 vcc_lo, v8, v9
    0xBE8B_3C6A, // s_and_saveexec_b32 s11, vcc_lo
    0xE0C8_1000, 0x8004_0A0B, // buffer_atomic_add v10, v11, s[16:19], 0 offen
    0xBEFE_030B, // s_mov_b32 exec_lo, s11
    0x7E16_0288, // v_mov_b32 v11, 8
    0x7D84_0080, // v_cmp_eq_u32 vcc_lo, 0, v0
    0xBE8B_3C6A, // s_and_saveexec_b32 s11, vcc_lo
    0xE0C8_1000, 0x8004_0A0B, // buffer_atomic_add v10, v11, s[16:19], 0 offen
    0xBF81_0000, // s_endpgm
];

/// [`FENCED_EXCHANGE`]'s groups in 16 phases (a scalar loop): in each, wave `w` spins `40 w + 1`
/// trips, every thread puts its value (one more each phase) in its LDS word, the group meets at an
/// `s_barrier`, each thread reads the next wave's word for this phase, and the group meets again
/// before the next phase's write, as the console schedule's barriers alternate (#318). Each thread
/// counts its misses and adds them at byte 0; thread 0 counts the group at byte 8. The UAV word a
/// thread stores first makes it a program that writes UAVs.
const PHASES: [u32; 57] = [
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0402, 0xFA00_0000, // s_load_dwordx4 s[16:19], s[4:5], 0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x8F07_8806, // s_lshl_b32 s7, s6, 8
    0x4A04_0007, // v_add_nc_u32 v2, s7, v0
    0x4A04_0400, // v_add_nc_u32 v2, s0, v2 (this thread's value)
    0x4A08_00A0, // v_add_nc_u32 v4, 32, v0
    0x3608_08FF, 0x0000_00FF, // v_and_b32 v4, 0xff, v4 (the thread read)
    0x340A_0882, // v_lshlrev_b32 v5, 2, v4
    0x4A12_0807, // v_add_nc_u32 v9, s7, v4
    0x4A12_1200, // v_add_nc_u32 v9, s0, v9 (its value)
    0x8F0A_8207, // s_lshl_b32 s10, s7, 2
    0x4A06_020A, // v_add_nc_u32 v3, s10, v1
    0x4A06_06C0, // v_add_nc_u32 v3, 64, v3
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE070_1000, 0x8004_0203, // buffer_store_dword v2, v3, s[16:19], 0 offen
    0x7E10_0500, // v_readfirstlane_b32 s8, v0
    0x9008_8508, // s_lshr_b32 s8, s8, 5 (the wave)
    0x7E18_0280, // v_mov_b32 v12, 0 (misses)
    0xBE8C_0390, // s_mov_b32 s12, 16
    0x9309_A808, // PHASE: s_mul_i32 s9, s8, 40
    0x8009_8109, // s_add_u32 s9, s9, 1
    0x8089_8109, // DELAY: s_sub_u32 s9, s9, 1
    0xBF07_8009, // s_cmp_lg_u32 s9, 0
    0xBF85_FFFD, // s_cbranch_scc1 DELAY
    0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBBFD_0000, // s_waitcnt_vscnt null, 0
    0xBF8A_0000, // s_barrier
    0xD8D8_0000, 0x0600_0005, // ds_read_b32 v6, v5
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7D8A_1306, // v_cmp_ne_u32 vcc_lo, v6, v9
    0x5018_1880, // v_add_co_ci_u32 v12, vcc_lo, 0, v12, vcc_lo
    0xBF8A_0000, // s_barrier
    0x4A04_0481, // v_add_nc_u32 v2, 1, v2
    0x4A12_1281, // v_add_nc_u32 v9, 1, v9
    0x808C_810C, // s_sub_u32 s12, s12, 1
    0xBF07_800C, // s_cmp_lg_u32 s12, 0
    0xBF85_FFEB, // s_cbranch_scc1 PHASE
    0x7E16_0280, // v_mov_b32 v11, 0
    0x7D8A_1880, // v_cmp_ne_u32 vcc_lo, 0, v12
    0xBE8B_3C6A, // s_and_saveexec_b32 s11, vcc_lo
    0xE0C8_1000, 0x8004_0C0B, // buffer_atomic_add v12, v11, s[16:19], 0 offen
    0xBEFE_030B, // s_mov_b32 exec_lo, s11
    0x7E14_0281, // v_mov_b32 v10, 1
    0x7E16_0288, // v_mov_b32 v11, 8
    0x7D84_0080, // v_cmp_eq_u32 vcc_lo, 0, v0
    0xBE8B_3C6A, // s_and_saveexec_b32 s11, vcc_lo
    0xE0C8_1000, 0x8004_0A0B, // buffer_atomic_add v10, v11, s[16:19], 0 offen
    0xBF81_0000, // s_endpgm
];

fn program(code: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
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
        // Six user SGPRs, the group id (TGID_X) after them, 1 KiB of LDS.
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1 | 1 << 7 | 2 << 15, threads: [256, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

pub(super) fn translate(code: &[u32], form: BarrierFence) -> HostShader {
    let native = program(code);
    let mut p = ir::build(&native.code, false, native.vgprs).expect("IR");
    let options = Options { barrier_fence: form, ..shaders::options() };
    p.thread_counts = options.thread_counts;
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    emit_with(&Container::parse(&empty).unwrap(), &native, &p, &st, &io, &res, options).expect("DXIL")
}

/// `runs` dispatches of [`GROUPS`] groups of [`FENCED_EXCHANGE`], each with its own run number so
/// a stale word never holds the value read for: the LDS misses, the UAV misses and the groups.
fn fenced_exchange(code: &[u32], runs: u32, form: BarrierFence) -> Option<[u32; 3]> {
    let mut t = title()?;
    let f = Fixture::new(&t);
    let cs = translate(code, form);
    let slots = [0u32; 8];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 1).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    // A raw buffer view of the words the threads keep, after 16 for the counts.
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 16 + GROUPS * 256, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    assert!(t.host.mirror(handle).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "fenced exchange") else {
        panic!("not made: {:?}", t.shaders)
    };
    let mut total = [0u32; 3];
    for run in 0..runs {
        f.put(OUTPUT, &[0u32; 3]);
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[(run + 1) << 20, 0, 0, 0]);
        l.set_compute_root_table(1, &heap, 0);
        l.dispatch(GROUPS, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        for (sum, got) in total.iter_mut().zip(f.get(OUTPUT, 3)) {
            *sum += got;
        }
    }
    t.host.drop_heap(handle);
    Some(total)
}

/// Every form of `BarrierFence` (#323).
const FORMS: [BarrierFence; 4] = [BarrierFence::Translator, BarrierFence::Combined, BarrierFence::LdsOnly, BarrierFence::Split];

#[test]
fn a_title_barrier_orders_lds_and_uav_writes_across_the_waves_of_a_group() {
    let runs = 128;
    for form in FORMS {
        let Some([lds, uav, groups]) = fenced_exchange(&FENCED_EXCHANGE, runs, form) else { return };
        assert_eq!(groups, runs * GROUPS, "{form:?}: every group ran");
        assert_eq!(lds, 0, "{form:?}: LDS words read before the barrier's writes landed");
        // The LDS-only form has no UAV fence, so it promises nothing for the UAV words (it read
        // them all on an M5 Max).
        if form != BarrierFence::LdsOnly {
            assert_eq!(uav, 0, "{form:?}: UAV words read before the barrier's writes landed");
        }
    }
}

#[test]
fn title_barriers_between_phases_order_lds_reads_and_the_next_writes() {
    let runs = 64;
    for form in FORMS {
        let Some([lds, _, groups]) = fenced_exchange(&PHASES, runs, form) else { return };
        assert_eq!(groups, runs * GROUPS, "{form:?}: every group ran");
        assert_eq!(lds, 0, "{form:?}: LDS words of another phase read");
    }
}

/// The tests above can fail: [`FENCED_EXCHANGE`] with its `s_barrier` made an `s_nop` misses LDS
/// and UAV words (237,600 and 124,864 in 16 runs on an M5 Max). A race, so not run by default.
#[test]
#[ignore = "a race: checks that the barrier tests can fail"]
fn without_the_barrier_the_exchange_misses_words() {
    let mut w = FENCED_EXCHANGE;
    let at = w.iter().position(|&x| x == 0xBF8A_0000).unwrap();
    w[at] = 0xBF80_0000; // s_nop 0
    let Some([lds, uav, groups]) = fenced_exchange(&w, 16, BarrierFence::Translator) else { return };
    assert_eq!(groups, 16 * GROUPS);
    assert!(lds > 0 && uav > 0, "LDS misses {lds}, UAV misses {uav}");
}
