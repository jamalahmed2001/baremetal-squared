//! Wave64 programs on a 32-lane host (`Options::wave32_host`,
//! `lower/halves.rs`): synthetic GFX10 programs, written for these tests
//! (assembled with LLVM's `llvm-mc -mcpu=gfx1030 -mattr=+wavefrontsize64`),
//! lowered with and without the option. What each lowering must contain is
//! checked in the DXIL it gives: the wave size, the group barriers and the
//! group-shared exchange array; `a_wave64_program_matches_a_reference_on_metal`
//! in `baremetal-metal` runs the output.

use super::lower::{self, Lowered, Parts};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

#[test]
fn masked_thread_zero_still_initializes_lds_with_the_experiment() {
    let words = [
        0x7DAA_0080, // v_cmpx_ne_u32 exec, 0, v0 (thread zero leaves EXEC)
        0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0 (no lane is selected)
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0287, // v_mov_b32 v2, 7
        0xD834_0008, 0x0000_0201, // ds_write_b32 v1, v2 offset:8
        S_ENDPGM,
    ];
    let before = lowered(&words, 8, true, true).unwrap();
    let options = super::Options { lds_first_init: true, ..Default::default() };
    let after = lowered_with(&words, 8, true, true, options).unwrap();
    assert_ne!(before.dxil, after.dxil);
    assert_eq!(after.values.unwrap().run(8, &[], false).lds_writes, [(0, 2)]);

    let mut invalid = words;
    invalid[4] = 0xD834_0200; // first byte beyond declared LDS
    let out = lowered_with(&invalid, 8, true, true, options).unwrap();
    assert!(out.values.unwrap().run(8, &[], false).lds_writes.is_empty());
}

#[test]
fn split_wave_loop_exit_is_voted_on_only_with_the_experiment() {
    let words = [
        0x7E02_0300, // v_mov_b32 v1, v0
        0x7DAA_0280, // loop: v_cmpx_ne_u32 exec, 0, v1
        0x4A02_02C1, // v_add_nc_u32 v1, -1, v1
        0xBF89_FFFD, // s_cbranch_execnz loop
        0xD8D4_041F, 0x0300_0001, // ds_swizzle_b32 v3, v1 offset:0x41f
        S_ENDPGM,
    ];
    let before = lowered(&words, 64, false, true).unwrap();
    let options = super::Options { wide_loop_exits: true, ..Default::default() };
    let after = lowered_with(&words, 64, false, true, options).unwrap();
    assert_eq!(before.host_loop_votes, 0);
    assert_eq!(after.host_loop_votes, 1);
    assert_eq!(after.wave_size, Some(32));
    assert_eq!(lowered_with(&words, 64, false, false, options).unwrap().host_loop_votes, 0);
}

/// `s_cbranch_execz` and `s_cbranch_scc1` over the next `words` words.
const fn skip_execz(words: u32) -> u32 {
    0xBF88_0000 | words
}
const fn skip_scc1(words: u32) -> u32 {
    0xBF85_0000 | words
}

/// `v_cmp_lt_u32 vcc, 5, v0; s_bcnt1_i32_b64 s2, vcc`: the population count
/// of a ballot.
const BALLOT: &[u32] = &[
    0x7D82_0085, // v_cmp_lt_u32_e32 vcc, 5, v0
    0xBE82_106A, // s_bcnt1_i32_b64 s2, vcc
    S_ENDPGM,
];

/// `v_readlane_b32 s4, v1, 40`: lane 40, a lane of the upper half.
const READLANE: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xD760_0004,
    0x0001_5101, // v_readlane_b32 s4, v1, 40
    S_ENDPGM,
];

/// Adding 32 to the dword index wraps back to this lane in its half.
const BPERMUTE: &[u32] = &[
    0x4A02_00A0, // v_add_nc_u32_e32 v1, 32, v0
    0x3402_0282, // v_lshlrev_b32_e32 v1, 2, v1
    0xDACC_0000,
    0x0200_0001, // ds_bpermute_b32 v2, v1, v0
    S_ENDPGM,
];

/// What stays inside a host wave: a DPP row shift, lane numbers, a lane
/// write, a swizzle.
const IN_HALF: &[u32] = &[
    0x7E02_0300, // v_mov_b32_e32 v1, v0
    0x4A02_02FA,
    0xFF09_1101, // v_add_nc_u32_dpp v1, v1, v1 row_shr:1 bound_ctrl
    0xD765_0002,
    0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
    0xD766_0002,
    0x0002_04C1, // v_mbcnt_hi_u32_b32 v2, -1, v2
    0xD761_0001,
    0x0001_5003, // v_writelane_b32 v1, s3, 40
    0xD8D4_041F,
    0x0300_0001, // ds_swizzle_b32 v3, v1 offset:0x041F (lane ^ 1)
    S_ENDPGM,
];

/// A readlane in the lanes below 10 only.
const DIVERGENT_READLANE: &[u32] = &[
    0x7D88_008A, // v_cmp_gt_u32_e32 vcc, 10, v0
    0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
    skip_execz(2),
    0xD760_0004,
    0x0001_5101, // v_readlane_b32 s4, v1, 40
    0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
    0x7E0A_0204, // v_mov_b32_e32 v5, s4 (the result is used)
    S_ENDPGM,
];

/// A readlane behind a branch on a scalar (the same in every lane).
const UNIFORM_BRANCH_READLANE: &[u32] = &[
    0x7D82_0085, // v_cmp_lt_u32_e32 vcc, 5, v0
    0xBE82_106A, // s_bcnt1_i32_b64 s2, vcc (SCC: some lane)
    skip_scc1(3),
    0xD760_0004,
    0x0001_5101, // v_readlane_b32 s4, v1, 40
    0x7E0A_0204, // v_mov_b32_e32 v5, s4
    S_ENDPGM,
];

/// A ballot in the lanes below 10 only.
const DIVERGENT_BALLOT: &[u32] = &[
    0x7D88_008A, // v_cmp_gt_u32_e32 vcc, 10, v0
    0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
    skip_execz(2),
    0x7D82_0085, // v_cmp_lt_u32_e32 vcc, 5, v0
    0xBE84_106A, // s_bcnt1_i32_b64 s4, vcc
    0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
    0x7E0A_0204, // v_mov_b32_e32 v5, s4 (the result is used)
    S_ENDPGM,
];

/// Lowers `words` as a wave64 compute program of `lanes` threads (512 bytes
/// of LDS if `lds`).
fn lowered(
    words: &[u32],
    lanes: u32,
    lds: bool,
    wave32_host: bool,
) -> Result<Lowered, crate::ShaderError> {
    lowered_with(words, lanes, lds, wave32_host, super::Options::default())
}

fn lowered_with(
    words: &[u32],
    lanes: u32,
    lds: bool,
    wave32_host: bool,
    options: super::Options,
) -> Result<Lowered, crate::ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: u32::from(lds) << 15 | 2 << 1,
            threads: [lanes, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, true, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let l = lower::lower_graphics_pruned(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0, mesh_fit: Default::default(),
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host,
        zero_copy_memory: false,
        volume_uav_range: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
        builder_coherent: false,
        view_marks: false,
    }, false, None, options)?;
    // BAREMETAL_DUMP_DXIL=<dir>: keep the containers, to run Apple's converter on.
    if let (Some(dir), true) = (std::env::var_os("BAREMETAL_DUMP_DXIL"), wave32_host) {
        let hash = words.iter().fold(0u32, |h, w| h.rotate_left(5) ^ w);
        let name = format!("{hash:08x}_{lanes}.dxil");
        std::fs::write(std::path::Path::new(&dir).join(name), &l.dxil).unwrap();
    }
    Ok(l)
}

/// Lowers `p` (structured as `st`) as a wave64 compute program of `lanes` threads on a 32-lane
/// host.
fn lowered_ir(p: &ir::Program, st: &structure::Structured, lanes: u32) -> Result<Lowered, crate::ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [lanes, 1, 1],
        }),
        code: vec![],
    };
    let res = resource::track(p, &native.layout, native.stage, Some(st))?;
    let io = io::raise(p, &native)?;
    lower::lower(&Parts {
        native: &native,
        p,
        st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0, mesh_fit: Default::default(),
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: true,
        zero_copy_memory: false,
        volume_uav_range: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
        builder_coherent: false,
        view_marks: false,
    })
}

/// `words` as lockstep runs them (`lockstep.rs`): the program with its EXEC and VCC branches made
/// SCC tests, and its lockstep structure.
fn in_lockstep(words: &[u32]) -> (ir::Program, structure::Structured) {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let q = super::lockstep::branches(&ir::build(&code, true, 256).unwrap());
    let st = structure::lockstep(&q).expect("lockstep");
    (q, st)
}

fn host32(words: &[u32], lanes: u32) -> Lowered {
    lowered(words, lanes, false, true).expect("lowers")
}

#[test]
fn without_the_option_wave64_programs_still_ask_for_64_lanes() {
    for words in [BALLOT, READLANE, BPERMUTE] {
        let l = lowered(words, 64, false, false).unwrap();
        assert_eq!(l.wave_size, Some(64));
        assert_eq!(l.barriers, 0);
        assert!(!l.exchanges);
    }
}

#[test]
fn a_ballot_of_64_lanes_is_two_host_waves_joined() {
    let l = host32(BALLOT, 64);
    assert_eq!(l.wave_size, Some(32));
    // Write, barrier, read, barrier.
    assert_eq!(l.barriers, 2);
    assert!(l.exchanges);
}

#[test]
fn a_lane_read_across_the_halves_goes_through_group_shared_memory() {
    let l = host32(READLANE, 64);
    assert_eq!(l.wave_size, Some(32));
    assert!(l.exchanges);
    assert_eq!(l.barriers, 2);
    // BPERMUTE is local to each half even when address bit 7 is set.
    let l = host32(BPERMUTE, 64);
    assert_eq!(l.wave_size, Some(32));
    assert_eq!(l.barriers, 0);
    assert!(!l.exchanges);
}

#[test]
fn bpermute_reads_within_each_host_wave() {
    // Each host wave must read its own lane 0 at byte address 124 + 4.
    // Store the result so the lane read is live in the emitted DXIL.
    let words = [
        0x7E02_02FF, 124, // v_mov_b32 v1, 124
        0xDACC_0004, 0x0200_0001, // ds_bpermute_b32 v2, v1, v0 offset:4
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xD834_0000, 0x0000_0203, // ds_write_b32 v3, v2
        S_ENDPGM,
    ];
    let l = lowered(&words, 64, true, true).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert_eq!(l.barriers, 0);
    assert!(!l.exchanges);
    assert_eq!(
        l.wave_read_lane_calls,
        [("dx.op.waveReadLaneAt.i32".into(), vec![Some(117), None, Some(0)])]
    );
}

#[test]
fn operations_inside_32_lanes_stay_native() {
    let l = host32(IN_HALF, 64);
    assert_eq!(l.wave_size, Some(32));
    assert_eq!(l.barriers, 0);
    assert!(!l.exchanges);
}

#[test]
fn a_group_of_32_lanes_or_fewer_needs_no_exchange() {
    for words in [BALLOT, READLANE, BPERMUTE, IN_HALF] {
        let l = host32(words, 32);
        assert_eq!(l.wave_size, Some(32));
        assert_eq!(l.barriers, 0);
        assert!(!l.exchanges);
    }
}

#[test]
fn exchanges_wait_for_every_thread_to_arrive() {
    // Both halves now run the console branch, so a named lane access can
    // exchange even if only the lower half has active vector lanes.
    let l = host32(DIVERGENT_READLANE, 64);
    assert!(l.console_flow && l.exchanges);
    assert_eq!(l.barriers, 4);
    // This unused numeric ballot has no effects and still disappears.
    let l = host32(DIVERGENT_BALLOT, 64);
    assert_eq!((l.barriers, l.exchanges), (0, false));
    // Behind a scalar branch every lane takes the same way, both halves.
    assert_eq!(host32(UNIFORM_BRANCH_READLANE, 64).barriers, 4);
    // Not in a group of several waves: the scalar may differ between them.
    assert_eq!(host32(UNIFORM_BRANCH_READLANE, 128).barriers, 2);
}

#[test]
fn lds_a_wave_shares_in_divergent_code_takes_console_flow() {
    // Write and read both under the branch: no barrier can go there.
    const WRITE_READ_DIVERGENT: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
        skip_execz(4),
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0004,
        0x0200_0001, // ds_read_b32 v2, v1 offset:4
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        S_ENDPGM,
    ];
    let l = lowered(WRITE_READ_DIVERGENT, 64, true, true).unwrap();
    assert!(l.console_flow && l.exchanges);
    assert!(l.barriers >= 4);
    assert_eq!(l.wave_size, Some(32));
    // Where a barrier fits it is added, and no 64-lane wave is asked for.
    const WRITE_THEN_READ: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0004,
        0x0200_0001, // ds_read_b32 v2, v1 offset:4
        S_ENDPGM,
    ];
    let l = lowered(WRITE_THEN_READ, 64, true, true).unwrap();
    assert_eq!(l.wave_size, None);
    assert_eq!(l.barriers, 1);
}

#[test]
fn a_branch_on_a_first_lane_read_stays_one_wave_wide_through_console_flow() {
    // Per lane, `v_readfirstlane` would need an exchange to be the console wave's first lane (#5;
    // each host wave read its own, 0 and 32 here), and the branch could go each way per host wave:
    // the console flow (lower/console.rs) runs both halves down both ways under EXEC, and the lane
    // read at 40 exchanges through group-shared memory.
    const FIRST: [u32; 3] = [
        0x7E04_0500, // v_readfirstlane_b32 s2, v0
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        0xBF84_0003, // s_cbranch_scc0 3
    ];
    let mut readlane = FIRST.to_vec();
    readlane.extend([
        0xD760_0004,
        0x0001_5101, // v_readlane_b32 s4, v1, 40
        0x7E0A_0204, // v_mov_b32_e32 v5, s4
        S_ENDPGM,
    ]);
    let l = host32(&readlane, 64);
    assert!(l.console_flow && l.exchanges);
    assert_eq!(l.wave_size, Some(32));
    assert_eq!(l.barriers, 6);
    // The same with LDS written and read behind the branch: the barriers go outside it, where
    // both halves arrive.
    let mut lds = FIRST.to_vec();
    lds[2] = 0xBF84_0006; // s_cbranch_scc0 6
    lds.extend([
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0004,
        0x0200_0001, // ds_read_b32 v2, v1 offset:4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        S_ENDPGM,
    ]);
    let l = lowered(&lds, 64, true, true).unwrap();
    assert!(l.console_flow && l.exchanges);
    assert_eq!(l.barriers, 6);
}

#[test]
fn a_barrier_block_behind_a_first_lane_branch_is_no_exchange_site() {
    // Two console waves (no lockstep): a branch on SCC skips a block holding the title's
    // `s_barrier` and a lane read across the halves (an exchange).
    let program = |scc: u32| {
        vec![
            0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
            0x7E10_0280, // v_mov_b32_e32 v8, 0
            0x7E12_0280, // v_mov_b32_e32 v9, 0
            scc,         // s2: a first lane read, or a constant
            0xBF06_8002, // s_cmp_eq_u32 s2, 0
            0xBF84_0006, // s_cbranch_scc0 6
            0xBF8A_0000, // s_barrier
            0xD760_0004,
            0x0001_5101, // v_readlane_b32 s4, v1, 40
            0x7E0A_0204, // v_mov_b32_e32 v5, s4
            0xDC70_8000,
            0x007D_0508, // global_store_dword v[8:9], v5, off (a dead read is not made)
            S_ENDPGM,
        ]
    };
    // A constant SCC: every half takes the branch alike, the block is an exchange site.
    let l = host32(&program(0xBE82_0380), 128); // s_mov_b32 s2, 0
    assert!(l.exchanges);
    // `v_readfirstlane_b32 s2, v0`: 0 in the lower half, 32 in the upper, which would skip the
    // block while the lower half waits at the exchange's barrier.
    let r = lowered(&program(0x7E04_0500), 128, false, true);
    // The schedule now gives the precise reason: different console waves may
    // bypass the title barrier, so it cannot establish one common phase.
    assert!(
        matches!(r, Err(crate::ShaderError::Unsupported { what, .. }) if what == lower::UNPROVED_TITLE_BARRIER)
    );
}

#[test]
fn a_barrier_block_behind_a_branch_on_an_lds_word_read_after_a_barrier() {
    // Two console waves (no lockstep). After a barrier, every lane reads LDS word 0 and branches
    // on its first lane; the branch skips a block holding a barrier and a lane read across the
    // halves. Both halves read that word after the same group barrier: an exchange site, unless
    // a write that can touch the word may run in the same barrier phase, in any wave.
    const WORD_0: [u32; 2] = [0xD834_0000, 0x0000_1614]; // ds_write_b32 v20, v22
    const WORD_1: [u32; 2] = [0xD834_0000, 0x0000_1617]; // ds_write_b32 v23, v22
    const OR_WORD_0: [u32; 2] = [0xD828_0000, 0x0000_1614]; // ds_or_b32 v20, v22
    const APPEND: [u32; 2] = [0xD8F8_0000, 0x1800_0000]; // ds_append v24
    const BARRIER: u32 = 0xBF8A_0000;
    // `sibling`: a branch (on a scalar) to a path that runs it and ends, right after the barrier,
    // or (`own_barrier`) right before it, the path then passing a barrier of its own first.
    let words = |after_barrier: &[u32], in_block: &[u32], sibling: &[u32], own_barrier: bool| {
        let mut w = vec![
            0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
            0x7E10_0280, // v_mov_b32_e32 v8, 0
            0x7E12_0280, // v_mov_b32_e32 v9, 0
            0x7E28_0280, // v_mov_b32_e32 v20, 0
            0x7E2A_0285, // v_mov_b32_e32 v21, 5
            0x7E2C_0287, // v_mov_b32_e32 v22, 7
            0x7E2E_0284, // v_mov_b32_e32 v23, 4
            0xD834_0000,
            0x0000_1514, // ds_write_b32 v20, v21
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ];
        let mut main = vec![BARRIER];
        main.extend(after_barrier);
        // s_cbranch_scc0 over the block, to the s_endpgm.
        let skip = 0xBF84_0006 + in_block.len() as u32;
        main.extend([
            0xD8D8_0000,
            0x0C00_0014, // ds_read_b32 v12, v20
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E04_050C, // v_readfirstlane_b32 s2, v12
            0xBF06_8002, // s_cmp_eq_u32 s2, 0
            skip,
        ]);
        main.extend(in_block);
        main.extend([
            BARRIER,
            0xD760_0004,
            0x0001_5101, // v_readlane_b32 s4, v1, 40
            0x7E0A_0204, // v_mov_b32_e32 v5, s4
            0xDC70_8000,
            0x007D_0508, // global_store_dword v[8:9], v5, off
            S_ENDPGM,
        ]);
        let at = if own_barrier {
            0
        } else {
            1 + after_barrier.len()
        };
        if !sibling.is_empty() {
            // s_cbranch_scc1 to the sibling path.
            let to_sibling = 0xBF85_0000 + (main.len() - at) as u32;
            let branch = [
                0xBE83_0380, // s_mov_b32 s3, 0
                0xBF06_8103, // s_cmp_eq_u32 s3, 1
                to_sibling,
            ];
            main.splice(at..at, branch);
        }
        w.extend(main);
        if !sibling.is_empty() {
            if own_barrier {
                w.push(BARRIER);
            }
            w.extend(sibling);
            w.push(S_ENDPGM);
        }
        w
    };
    let program = |after_barrier: &[u32], in_block: &[u32], sibling: &[u32], own_barrier: bool| {
        lowered(&words(after_barrier, in_block, sibling, own_barrier), 128, true, true)
    };
    let refused = |r: Result<Lowered, crate::ShaderError>| match r {
        Err(crate::ShaderError::Unsupported { what, .. }) => what == lower::UNPROVED_TITLE_BARRIER,
        _ => false,
    };
    let accepted = |r: Result<Lowered, crate::ShaderError>| r.expect("lowers").exchanges;
    assert!(accepted(program(&[], &[], &[], false)));
    // A write to another word in the same phase changes nothing.
    assert!(accepted(program(&[], &WORD_1, &[], false)));
    // The LDS proof can distinguish sibling writes even when the scheduler refuses both
    // programs because the sibling exit bypasses the second title barrier.
    for (sibling, stable) in [(WORD_0, false), (WORD_1, true)] {
        let code: Vec<_> = words(&[], &[], &sibling, false)
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let p = ir::build(&code, true, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let cs = ComputeIo { rsrc2: 1 << 15 | 2 << 1, threads: [128, 1, 1] };
        assert_eq!(!lower::barrier_reads(&p, &st, &cs).is_empty(), stable);
        assert!(refused(program(&[], &[], &sibling, false)));
    }
    // A write to the word in an earlier phase (the cullers' flag, ORed in before the barrier).
    let earlier = [OR_WORD_0[0], OR_WORD_0[1], 0xBF8C_C07F, BARRIER];
    assert!(accepted(program(&earlier, &[], &[], false)));
    // In the read's phase, a write to the word between the barrier and the read, after the
    // read, as an atomic, or via `ds_append` (its address is M0's, so it counts as a write to
    // any word): the halves may read apart.
    for in_block in [WORD_0, OR_WORD_0, APPEND] {
        assert!(refused(program(&in_block, &[], &[], false)));
        assert!(refused(program(&[], &in_block, &[], false)));
    }
    // Another wave that passes a barrier instruction of its own writes the word and ends early.
    assert!(refused(program(&[], &[], &WORD_0, true)));
    assert!(accepted(program(&[], &[], &WORD_1, true)));
}

/// A sum over the 64 lanes the way a compiler expands `WaveActiveSum`: all
/// lanes on, butterflies inside each row of 16, then the rows' sums by lane.
const REDUCE: &[u32] = &[
    0xBE82_25C1, // s_or_saveexec_b64 s[2:3], -1
    0xD501_0001,
    0x000A_0080, // v_cndmask_b32_e64 v1, 0, v0, s[2:3]
    0x4A02_02FA,
    0xFF00_B101, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
    0x4A02_02FA,
    0xFF00_4E01, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
    0x4A02_02FA,
    0xFF01_4101, // v_add_nc_u32_dpp v1, v1, v1 row_half_mirror
    0x4A02_02FA,
    0xFF01_4001, // v_add_nc_u32_dpp v1, v1, v1 row_mirror
    0xD778_0002,
    0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
    0x4A02_0501, // v_add_nc_u32_e32 v1, v1, v2
    0xD760_0004,
    0x0001_0101, // v_readlane_b32 s4, v1, 0
    0xD760_0005,
    0x0001_4101, // v_readlane_b32 s5, v1, 32
    0xD525_0003,
    0x0000_0A04, // v_add_nc_u32_e64 v3, s4, s5
    0xBEFE_0402, // s_mov_b64 exec, s[2:3]
    0x7E0A_0303, // v_mov_b32_e32 v5, v3
    S_ENDPGM,
];

#[test]
fn a_whole_wave_sum_combines_the_two_halves() {
    let l = host32(REDUCE, 64);
    assert_eq!(l.wave_size, Some(32));
    // Whatever the section leaves is one reduction: write, barrier, read, barrier.
    assert_eq!(l.barriers, 2);
}

#[test]
fn a_local_light_mask_union_has_no_cross_half_exchange() {
    let mut words = REDUCE.to_vec();
    for word in &mut words {
        *word = match *word {
            0x4A02_02FA => 0x3802_02FA, // v_or_b32_dpp
            0x4A02_0501 => 0x3802_0501, // v_or_b32_e32
            0xD525_0003 => 0xD51C_0003, // v_or_b32_e64
            _ => *word,
        };
    }
    let full = lowered(&words, 64, false, true).unwrap();
    let local = lowered_with(
        &words,
        64,
        false,
        true,
        super::Options {
            particle_local_waves: true,
            ..Default::default()
        },
    ).unwrap();

    assert_eq!(local.wave_size, Some(32));
    assert!(full.exchanges);
    assert_eq!(full.barriers, 2);
    assert!(!local.exchanges);
    assert_eq!(local.barriers, 0);
}

/// [`REDUCE`] with `v_mul_f32` and 1.0 in the lanes off: a product, which the
/// two host waves of a console wave exchange as they do a sum.
#[test]
fn a_whole_wave_product_combines_the_two_halves() {
    let mut words = REDUCE.to_vec();
    words[2] = 0x000A_00F2; // v_cndmask_b32_e64 v1, 1.0, v0, s[2:3]
    for w in &mut words {
        match *w {
            0x4A02_02FA => *w = 0x1002_02FA, // v_mul_f32_dpp v1, v1, v1
            0x4A02_0501 => *w = 0x1002_0501, // v_mul_f32_e32 v1, v1, v2
            0xD525_0003 => *w = 0xD508_0003, // v_mul_f32_e64 v3, s4, s5
            _ => {}
        }
    }
    let l = host32(&words, 64);
    assert_eq!(l.wave_size, Some(32));
    assert_eq!(l.barriers, 2);
}

#[test]
fn whole_wave_float_prefix_products() {
    for inclusive in [false, true] {
        // Form an inclusive scan within each 16-lane row in v1.
        let mut words = vec![
            0xBE82_25C1, // s_or_saveexec_b64 s[2:3], -1
            0xD501_0001,
            0x000A_00F2, // v_cndmask_b32 v1, 1.0, v0, s[2:3]
        ];
        for shift in [1, 2, 4, 8] {
            words.extend([0x1002_02FA, 0xFF01_1001 | (shift << 8)]); // v_mul_f32 row_shr
        }
        if inclusive {
            words.push(0x7E04_0301); // v_mov_b32 v2, v1
        } else {
            // Shift the row prefix one lane, leaving 1.0 in its first lane.
            words.extend([0x7E04_02F2, 0x7E04_02FA, 0xFF01_1101]);
        }
        // Multiply each completed row's product into all subsequent rows.
        for lane in [15, 31, 47] {
            let mask = u64::MAX << (lane + 1);
            words.extend([
                0xD760_0004,
                ((128 + lane) << 9) | 257, // v_readlane_b32 s4, v1, lane
                0xBEFE_03FF,
                mask as u32, // s_mov_b32 exec_lo, mask.lo
                0xBEFF_03FF,
                (mask >> 32) as u32, // s_mov_b32 exec_hi, mask.hi
                0x1004_0404,         // v_mul_f32 v2, s4, v2
                0xBEFE_04C1,         // s_mov_b64 exec, -1
            ]);
        }
        words.extend([
            0xBEFE_0402, // s_mov_b64 exec, s[2:3]
            0x3406_0082, // v_lshlrev_b32 v3, 2, v0
            0xD834_0000,
            0x0000_0203, // ds_write_b32 v3, v2
            S_ENDPGM,
        ]);

        for host32 in [false, true] {
            let l = lowered(&words, 64, true, host32).unwrap();
            assert_eq!(
                l.wave_prefix_calls,
                [(
                    "dx.op.wavePrefixOp.f32".into(),
                    vec![Some(121), None, Some(1), Some(0)]
                )]
            );
            if host32 {
                assert_eq!(
                    l.wave_active_calls,
                    [(
                        "dx.op.waveActiveOp.f32".into(),
                        vec![Some(119), None, Some(1), Some(0)]
                    )]
                );
            } else {
                assert!(l.wave_active_calls.is_empty());
            }
            // Inclusive folds in this lane; the split wave folds in the lower half.
            assert_eq!(
                l.float_multiplies,
                usize::from(inclusive) + usize::from(host32)
            );
            assert_eq!(l.barriers, if host32 { 2 } else { 0 });
        }
    }
}

#[test]
fn permlane16_and_permlanex16_lower_within_host32_half() {
    // v_permlane16_b32 v2, v0, 0, 0 fi:1 (op 0x377, opsel=1 -> 0xD777_0802)
    // v_permlanex16_b32 v3, v2, -1, -1 fi:1 (op 0x378, opsel=1 -> 0xD778_0803)
    const PROG: &[u32] = &[
        0xD777_0802,
        0x0201_0100, // v_permlane16_b32 v2, v0, 0, 0 fi:1
        0xD778_0803,
        0x0305_8302, // v_permlanex16_b32 v3, v2, -1, -1 fi:1
        0x7E0A_0303, // v_mov_b32_e32 v5, v3
        S_ENDPGM,
    ];
    let l = host32(PROG, 64);
    assert_eq!(l.wave_size, Some(32));
    // Both stay within the 32-lane half, so no cross-half LDS exchange barriers are needed.
    assert_eq!(l.barriers, 0);
}

/// Lanes below 40, then three whole-wave sections as the volumetrics make them
/// (`CS_TransmissionVolumetrics_Tiled`, 5dc3b25986622949): a float sum of 1.0 (s10), then two
/// sums of a double, 1.0 and 2.0 (`WaveActiveSum` of doubles: DPP8, a row mirror,
/// `v_permlanex16_b32`, lane 32's sum, after a MODE write of nearest even for doubles), each
/// starting with writes to the scratch registers the one before left (v2, v3, v6, v7). The two
/// doubles go to floats (`v_cvt_f32_f64`) and every lane stores 40 + 40 + 80. Assembled with
/// `llvm-mc -mcpu=gfx1030 -mattr=+wavefrontsize64`; the GPU runs it in `baremetal-gpu`
/// (`split_wave_tests::whole_wave_double_sums_in_divergent_code_match_the_console_in_lockstep`).
pub(crate) const DOUBLE_SUMS: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
    0xBF88_0083, // s_cbranch_execz END (+131)
    0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
    0xD501_0002, 0x0021_E480, // v_cndmask_b32_e64 v2, 0, 1.0, s[8:9]
    0x0604_04E9, 0xDE54_C102, // v_add_f32_dpp v2, v2, v2 dpp8:[1,0,3,2,5,4,7,6]
    0x0604_04E9, 0x9360_1202, // v_add_f32_dpp v2, v2, v2 dpp8:[2,2,0,0,6,6,4,4]
    0x0604_04E9, 0x0009_2402, // v_add_f32_dpp v2, v2, v2 dpp8:[4,4,4,4,0,0,0,0]
    0x0604_04FA, 0xFF09_4002, // v_add_f32_dpp v2, v2, v2 row_mirror bound_ctrl:1
    0xD778_0003, 0x0201_0102, // v_permlanex16_b32 v3, v2, 0, 0
    0x0604_0503, // v_add_f32 v2, v3, v2
    0xD760_000A, 0x0201_4102, // v_readlane_b32 s10, v2, 32
    0x0604_040A, // v_add_f32 v2, s10, v2
    0xD760_000A, 0x0201_0102, // v_readlane_b32 s10, v2, 0
    0xBEFE_0408, // s_mov_b64 exec, s[8:9]
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0A_02FF, 0x3FF0_0000, // v_mov_b32 v5, 0x3ff00000
    0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7E06_0280, // v_mov_b32 v3, 0
    0xD501_0002, 0x0022_0902, // v_cndmask_b32_e64 v2, v2, v4, s[8:9]
    0xD501_0003, 0x0022_0B03, // v_cndmask_b32_e64 v3, v3, v5, s[8:9]
    0x7E0C_02E9, 0xDE54_C102, // v_mov_b32_dpp v6, v2 dpp8:[1,0,3,2,5,4,7,6]
    0x7E0E_02E9, 0xDE54_C103, // v_mov_b32_dpp v7, v3 dpp8:[1,0,3,2,5,4,7,6]
    0xBA80_0881, 0x0000_0000, // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 0
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02E9, 0x9360_1202, // v_mov_b32_dpp v6, v2 dpp8:[2,2,0,0,6,6,4,4]
    0x7E0E_02E9, 0x9360_1203, // v_mov_b32_dpp v7, v3 dpp8:[2,2,0,0,6,6,4,4]
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02E9, 0x0009_2402, // v_mov_b32_dpp v6, v2 dpp8:[4,4,4,4,0,0,0,0]
    0x7E0E_02E9, 0x0009_2403, // v_mov_b32_dpp v7, v3 dpp8:[4,4,4,4,0,0,0,0]
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02FA, 0xFF09_4002, // v_mov_b32_dpp v6, v2 row_mirror bound_ctrl:1
    0x7E0E_02FA, 0xFF09_4003, // v_mov_b32_dpp v7, v3 row_mirror bound_ctrl:1
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0xD778_0006, 0x0201_0102, // v_permlanex16_b32 v6, v2, 0, 0
    0xD778_0007, 0x0201_0103, // v_permlanex16_b32 v7, v3, 0, 0
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0xD760_000C, 0x0201_4102, // v_readlane_b32 s12, v2, 32
    0xD760_000D, 0x0201_4103, // v_readlane_b32 s13, v3, 32
    0xD564_0002, 0x0202_040C, // v_add_f64 v[2:3], s[12:13], v[2:3]
    0xD760_000C, 0x0201_0102, // v_readlane_b32 s12, v2, 0
    0xD760_000D, 0x0201_0103, // v_readlane_b32 s13, v3, 0
    0xBEFE_0408, // s_mov_b64 exec, s[8:9]
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0A_02F4, // v_mov_b32 v5, 0x40000000
    0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7E06_0280, // v_mov_b32 v3, 0
    0xD501_0002, 0x0022_0902, // v_cndmask_b32_e64 v2, v2, v4, s[8:9]
    0xD501_0003, 0x0022_0B03, // v_cndmask_b32_e64 v3, v3, v5, s[8:9]
    0x7E0C_02E9, 0xDE54_C102, // v_mov_b32_dpp v6, v2 dpp8:[1,0,3,2,5,4,7,6]
    0x7E0E_02E9, 0xDE54_C103, // v_mov_b32_dpp v7, v3 dpp8:[1,0,3,2,5,4,7,6]
    0xBA80_0881, 0x0000_0000, // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 0
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02E9, 0x9360_1202, // v_mov_b32_dpp v6, v2 dpp8:[2,2,0,0,6,6,4,4]
    0x7E0E_02E9, 0x9360_1203, // v_mov_b32_dpp v7, v3 dpp8:[2,2,0,0,6,6,4,4]
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02E9, 0x0009_2402, // v_mov_b32_dpp v6, v2 dpp8:[4,4,4,4,0,0,0,0]
    0x7E0E_02E9, 0x0009_2403, // v_mov_b32_dpp v7, v3 dpp8:[4,4,4,4,0,0,0,0]
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02FA, 0xFF09_4002, // v_mov_b32_dpp v6, v2 row_mirror bound_ctrl:1
    0x7E0E_02FA, 0xFF09_4003, // v_mov_b32_dpp v7, v3 row_mirror bound_ctrl:1
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0xD778_0006, 0x0201_0102, // v_permlanex16_b32 v6, v2, 0, 0
    0xD778_0007, 0x0201_0103, // v_permlanex16_b32 v7, v3, 0, 0
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0xD760_0010, 0x0201_4102, // v_readlane_b32 s16, v2, 32
    0xD760_0011, 0x0201_4103, // v_readlane_b32 s17, v3, 32
    0xD564_0002, 0x0202_0410, // v_add_f64 v[2:3], s[16:17], v[2:3]
    0xD760_0010, 0x0201_0102, // v_readlane_b32 s16, v2, 0
    0xD760_0011, 0x0201_0103, // v_readlane_b32 s17, v3, 0
    0xBEFE_0408, // s_mov_b64 exec, s[8:9]
    0x7E10_1E0C, // v_cvt_f32_f64 v8, s[12:13]
    0x7E12_1E10, // v_cvt_f32_f64 v9, s[16:17]
    0x0610_1109, // v_add_f32 v8, v9, v8
    0x0610_100A, // v_add_f32 v8, s10, v8
    0xDC70_8000, 0x0002_0801, // global_store_dword v1, v8, s[2:3]
    0xBF81_0000, // END: s_endpgm
];

#[test]
fn whole_wave_double_sums_in_divergent_code_lower_in_lockstep() {
    // Lockstep runs the sections as written, the console's own order of sums (DPP8, the row
    // mirror, the permlane and lane 32), so each `v_add_f64` lowers on the doubles' bits.
    // Refused before: "v_add_f64 is not supported".
    let (q, st) = in_lockstep(DOUBLE_SUMS);
    let l = lowered_ir(&q, &st, 64);
    assert!(l.is_ok(), "{:?}", l.err().map(|e| e.to_string()));
}

/// Lanes below 40, then twice round a uniform loop: a whole-wave sum of the double 1.0 (as in
/// [`DOUBLE_SUMS`]), each pass adding it as a float to v8. The loop's header joins the
/// section's scratch registers (v2..v7), which nothing reads: each pass writes them first.
/// Every lane below 40 stores 80.
pub(crate) const DOUBLE_SUM_LOOP: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
    0xBF88_003E, // s_cbranch_execz END (+62)
    0x7E10_0280, // v_mov_b32 v8, 0
    0xBE94_0380, // s_mov_b32 s20, 0
    0x7E08_0280, // LOOP: v_mov_b32 v4, 0
    0x7E0A_02FF, 0x3FF0_0000, // v_mov_b32 v5, 0x3ff00000
    0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7E06_0280, // v_mov_b32 v3, 0
    0xD501_0002, 0x0022_0902, // v_cndmask_b32_e64 v2, v2, v4, s[8:9]
    0xD501_0003, 0x0022_0B03, // v_cndmask_b32_e64 v3, v3, v5, s[8:9]
    0x7E0C_02E9, 0xDE54_C102, // v_mov_b32_dpp v6, v2 dpp8:[1,0,3,2,5,4,7,6]
    0x7E0E_02E9, 0xDE54_C103, // v_mov_b32_dpp v7, v3 dpp8:[1,0,3,2,5,4,7,6]
    0xBA80_0881, 0x0000_0000, // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 0
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02E9, 0x9360_1202, // v_mov_b32_dpp v6, v2 dpp8:[2,2,0,0,6,6,4,4]
    0x7E0E_02E9, 0x9360_1203, // v_mov_b32_dpp v7, v3 dpp8:[2,2,0,0,6,6,4,4]
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02E9, 0x0009_2402, // v_mov_b32_dpp v6, v2 dpp8:[4,4,4,4,0,0,0,0]
    0x7E0E_02E9, 0x0009_2403, // v_mov_b32_dpp v7, v3 dpp8:[4,4,4,4,0,0,0,0]
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0x7E0C_02FA, 0xFF09_4002, // v_mov_b32_dpp v6, v2 row_mirror bound_ctrl:1
    0x7E0E_02FA, 0xFF09_4003, // v_mov_b32_dpp v7, v3 row_mirror bound_ctrl:1
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0xD778_0006, 0x0201_0102, // v_permlanex16_b32 v6, v2, 0, 0
    0xD778_0007, 0x0201_0103, // v_permlanex16_b32 v7, v3, 0, 0
    0xD564_0002, 0x0202_0506, // v_add_f64 v[2:3], v[6:7], v[2:3]
    0xD760_000C, 0x0201_4102, // v_readlane_b32 s12, v2, 32
    0xD760_000D, 0x0201_4103, // v_readlane_b32 s13, v3, 32
    0xD564_0002, 0x0202_040C, // v_add_f64 v[2:3], s[12:13], v[2:3]
    0xD760_000C, 0x0201_0102, // v_readlane_b32 s12, v2, 0
    0xD760_000D, 0x0201_0103, // v_readlane_b32 s13, v3, 0
    0xBEFE_0408, // s_mov_b64 exec, s[8:9]
    0x7E12_1E0C, // v_cvt_f32_f64 v9, s[12:13]
    0x0610_1109, // v_add_f32 v8, v9, v8
    0x8014_8114, // s_add_u32 s20, s20, 1
    0xBF0A_8214, // s_cmp_lt_u32 s20, 2
    0xBF85_FFC6, // s_cbranch_scc1 LOOP (-58)
    0xDC70_8000, 0x0002_0801, // global_store_dword v1, v8, s[2:3]
    0xBF81_0000, // END: s_endpgm
];

#[test]
fn a_loop_of_whole_wave_double_sums_lowers_in_lockstep() {
    // Refused before: "v_add_f64 is not supported".
    let (q, st) = in_lockstep(DOUBLE_SUM_LOOP);
    let l = lowered_ir(&q, &st, 64);
    assert!(l.is_ok(), "{:?}", l.err().map(|e| e.to_string()));
}
