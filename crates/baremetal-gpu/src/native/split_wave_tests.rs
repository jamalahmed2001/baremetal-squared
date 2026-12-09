//! A console wave of 64 lanes split into two 32-lane host waves (`lower/halves.rs` in
//! `baremetal_shader`), run on the GPU: synthetic GFX10 programs of our own (assembled with
//! `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`) whose lanes exchange values across
//! the halves after part of the wave has left. `s[2:3]` is `dst`, `s4` a flag. Skipped without the
//! Metal Shader Converter.

use super::addr_tests::{
    CANARY, Fixture, VA_A, dispatch, halves, title, translate_io, translate_wave, try_translate_wave,
};
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::title::Pipe;

const S_ENDPGM: u32 = 0xBF81_0000;
/// `v_cmp_gt_u32 vcc, 40, v0; s_and_saveexec_b64 s[4:5], vcc`: lanes 40 and up leave.
const LANES_BELOW_40: [u32; 2] = [0x7D88_00A8, 0xBE84_246A];
const fn skip_execz(words: u32) -> u32 {
    0xBF88_0000 | words
}
const V_LSHLREV_V1_2_V0: u32 = 0x3402_0082;
const GLOBAL_STORE_V2_AT_V1: [u32; 2] = [0xDC70_8000, 0x0002_0201];
const DS_WRITE_V0_AT_V1: [u32; 2] = [0xD834_0000, 0x0000_0001];
const DS_READ_V2_AT_V3: [u32; 2] = [0xD8D8_0000, 0x0200_0003];
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// What the fast path refuses `words` for (five user SGPRs, two wave64 waves a group, which
/// lockstep does not take).
fn refusal(words: &[u32]) -> Option<String> {
    try_translate_wave(words, 5, 0, 128, true, fast_path()).err().map(|e| e.to_string())
}

/// [`refusal`] of a program of 32-lane waves, one a group.
fn refusal32(words: &[u32]) -> Option<String> {
    try_translate_wave(words, 5, 0, 32, false, shaders::options()).err().map(|e| e.to_string())
}

/// [`run`] of a program of 32-lane waves, one a group.
fn run32(words: &[u32], flag: u32) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_wave(words, 5, 0, 32, false, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, flag], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, 32)
}

fn run(words: &[u32], lds: u32, flag: u32) -> Vec<u32> {
    run_io(words, lds << 15, 64, flag)
}

/// [`run`] of `threads` in a group, with `rsrc2` bits of system SGPRs and LDS.
fn run_io(words: &[u32], rsrc2: u32, threads: u32, flag: u32) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_io(words, 5, rsrc2, threads, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, flag], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, threads as usize)
}

#[test]
fn bpermute_reads_an_active_source_in_the_same_half() {
    // Only lanes 0..39 run. Byte address 124 + offset 4 wraps to local lane 0
    // (console lanes 0 and 32). Offset 36 picks local lane 8 (8 on, 40 off).
    for (offset, lo, hi) in [(4, 1, 33), (36, 9, 0)] {
        let mut w = vec![
            0x7E06_02FF, 124, // v_mov_b32 v3, 124
            0x4A08_0081, // v_add_nc_u32 v4, 1, v0 (distinct nonzero data)
            V_LSHLREV_V1_2_V0,
        ];
        w.extend(LANES_BELOW_40);
        w.extend([0xDACC_0000 | offset, 0x0200_0403, S_WAITCNT_LGKM]); // ds_bpermute_b32 v2, v3, v4
        w.extend(GLOBAL_STORE_V2_AT_V1);
        w.push(S_ENDPGM);
        let got = run(&w, 0, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got[..32], [lo; 32]);
        assert_eq!(got[32..40], [hi; 8]);
        assert_eq!(got[40..], [CANARY; 24]);
    }
}

#[test]
fn a_ballot_across_the_halves_after_lanes_left_for_the_end() {
    // Lanes 0..39 stay; each stores the count of lanes above 5 among them (34: 26 in the
    // lower half, 8 in the upper). The lanes that left store nothing and count as off.
    let mut w = LANES_BELOW_40.to_vec();
    w.extend([
        skip_execz(6),
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        V_LSHLREV_V1_2_V0,
        0x7E04_0206, // v_mov_b32 v2, s6
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [34; 40]);
    assert_eq!(got[40..], [CANARY; 24]);
}

#[test]
fn lds_shared_across_the_halves_after_lanes_left_for_the_end() {
    // Lanes 0..39 write their index to LDS and read lane 39 - i's, with no barrier (the console
    // runs the wave in lockstep).
    let mut w = LANES_BELOW_40.to_vec();
    w.extend([skip_execz(11), V_LSHLREV_V1_2_V0]);
    w.extend(DS_WRITE_V0_AT_V1);
    w.extend([
        0x4C06_00A7, // v_sub_nc_u32 v3, 39, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        S_WAITCNT_LGKM,
    ]);
    w.extend(DS_READ_V2_AT_V3);
    w.push(S_WAITCNT_LGKM);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run(&w, 1, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], (0..40).rev().collect::<Vec<u32>>());
    assert_eq!(got[40..], [CANARY; 24]);
}

#[test]
fn lds_shared_across_the_halves_behind_a_uniform_branch() {
    // Every lane writes its index to LDS; when `s4` is not 0, each reads lane 63 - i's, with no
    // barrier. The branch is on SCC, so both host waves take it or skip it together.
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V0_AT_V1);
    w.extend([
        0x4C06_00BF, // v_sub_nc_u32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        0xBF07_8004, // s_cmp_lg_u32 s4, 0
        0xBF84_0006, // s_cbranch_scc0 6
        S_WAITCNT_LGKM,
    ]);
    w.extend(DS_READ_V2_AT_V3);
    w.push(S_WAITCNT_LGKM);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run(&w, 1, 1);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, (0..64).rev().collect::<Vec<u32>>());
    assert_eq!(run(&w, 1, 0), [CANARY; 64]);
}

#[test]
#[test]
fn adjacent_lds_reads_keep_the_cross_half_data() {
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V0_AT_V1);
    w.extend([
        0x4C06_00BF, // v_sub_nc_u32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        0xBF07_8004, // s_cmp_lg_u32 s4, 0
        0xBF84_0009, // s_cbranch_scc0 end
        S_WAITCNT_LGKM,
    ]);
    w.extend(DS_READ_V2_AT_V3);
    w.extend([0xD8D8_0000, 0x0400_0001]); // ds_read_b32 v4, v1
    w.push(S_WAITCNT_LGKM);
    w.push(0x4A04_0902); // v_add_nc_u32 v2, v2, v4
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run(&w, 1, 1);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [63; 64]);
    assert_eq!(run(&w, 1, 0), [CANARY; 64]);
}

fn the_thread_group_info_sgpr_numbers_the_console_waves() {
    // Two console waves of 64, four host waves. `s5`, the info SGPR (bit 10), holds the wave's
    // index in bits 6-11 and 20-24 and the group's wave count in bits 0-5; `(s5 & 0xfc0)` is
    // `index * 64`, plus the lane's count of lanes below it is the thread's index, so each slot is
    // written once.
    let w = [
        0x8706_FF05,
        0x0000_0FC0, // s_and_b32 s6, s5, 0xfc0
        0xD765_0001,
        0x0200_0CC1, // v_mbcnt_lo_u32_b32 v1, -1, s6
        0xD766_0001,
        0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x3404_0282, // v_lshlrev_b32 v2, 2, v1
        0x7E06_0205, // v_mov_b32 v3, s5
        0xDC70_8000,
        0x0002_0302, // global_store_dword v2, v3, s[2:3]
        S_ENDPGM,
    ];
    let got = run_io(&w, 1 << 10, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(
        got,
        (0..128)
            .map(|i| {
                let w = i / 64;
                w << 20 | w << 6 | 2
            })
            .collect::<Vec<u32>>()
    );
}

/// `v_ldexp_f32` (a pixel shader of the title's world was refused for it): `s0` scaled by two to
/// the power `s1`, a signed integer, in range or past it.
#[test]
fn ldexp_scales_by_an_integer_power_of_two() {
    let cases: &[(f32, i32, f32)] = &[
        (1.5, 3, 12.0),
        (3.0, -2, 0.75),
        (1.0, 127, 2f32.powi(127)),
        (2f32.powi(-126), 200, 2f32.powi(74)),
        (2f32.powi(100), -200, 2f32.powi(-100)),
        (1.0, 1000, f32::INFINITY),
        (-1.0, 1000, f32::NEG_INFINITY),
        (1.0, -1000, 0.0),
    ];
    for &(a, e, want) in cases {
        let Some(mut t) = title() else { return };
        let f = Fixture::new(&t);
        let mut w = vec![
            0x7E04_0201, // v_mov_b32 v2, s1
            0xD762_0002, // v_ldexp_f32 v2, s0, v2
            0x0002_0400,
            V_LSHLREV_V1_2_V0,
        ];
        w.extend(GLOBAL_STORE_V2_AT_V1);
        w.push(S_ENDPGM);
        let cs = translate_io(&w, 5, 0, 64, shaders::options());
        let [c, d] = halves(VA_A + 0x4_0000);
        dispatch(&mut t, &cs, &[a.to_bits(), e as u32, c, d, 0], false);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let got = f.get(DST, 1)[0];
        assert_eq!(got, want.to_bits(), "ldexp({a}, {e}) = {}, want {want}", f32::from_bits(got));
    }
}

/// `v_mov_b32 v1, -1; v_readlane_b32 s7, v1, 0`: a lane read, which fills every thread's exchange
/// slot with -1.
const FILL_XCHG: [u32; 3] = [0x7E02_02C1, 0xD760_0007, 0x0201_0101];

#[test]
fn a_group_of_96_lanes_exchanges_nothing_with_the_lanes_it_lacks() {
    // Two console waves, the second of 32 lanes: one host wave, no upper half to exchange with.
    // Each lane stores the count of lanes above 5 in its wave's ballot, plus the -1 of the fill:
    // the second wave's high dword is no lane's, 0, not the slot the fill left.
    let mut w = FILL_XCHG.to_vec();
    w.extend([
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0x8006_0706, // s_add_u32 s6, s6, s7
        V_LSHLREV_V1_2_V0,
        0x7E04_0206, // v_mov_b32 v2, s6
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run_io(&w, 0, 96, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [57; 64]);
    assert_eq!(got[64..], [31; 32]);

    // A whole-wave sum of the lanes' indices (the lanes the wave lacks add the 0 of the
    // v_cndmask), plus the fill's -1: the missing upper half adds nothing.
    let mut w = FILL_XCHG.to_vec();
    w.extend([
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001, 0x0022_0080, // v_cndmask_b32_e64 v1, 0, v0, s[8:9]
        0x4A02_02FA, 0xFF00_B101, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
        0x4A02_02FA, 0xFF00_4E01, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
        0x4A02_02FA, 0xFF01_4101, // v_add_nc_u32_dpp v1, v1, v1 row_half_mirror
        0x4A02_02FA, 0xFF01_4001, // v_add_nc_u32_dpp v1, v1, v1 row_mirror
        0xD778_0002, 0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x4A02_0501, // v_add_nc_u32_e32 v1, v1, v2
        0xD760_0004, 0x0201_0101, // v_readlane_b32 s4, v1, 0
        0xD760_0005, 0x0201_4101, // v_readlane_b32 s5, v1, 32
        0xD525_0003, 0x0200_0A04, // v_add_nc_u32_e64 v3, s4, s5
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x4A06_0607, // v_add_nc_u32_e32 v3, s7, v3
        V_LSHLREV_V1_2_V0,
        0xDC70_8000, 0x0002_0301, // global_store_dword v1, v3, s[2:3]
        S_ENDPGM,
    ]);
    let got = run_io(&w, 0, 96, 0);
    assert_eq!(got[..64], [(0..64).sum::<u32>() - 1; 64]);
    assert_eq!(got[64..], [(64..96).sum::<u32>() - 1; 32]);
}

/// The shape of the G-buffer culling shaders' group flag (#182), as a synthetic program written
/// for this test, in groups of two console waves (128 lanes, `s5` the info SGPR, LDS on): LDS
/// word 0 cleared and a barrier, then (with `end_wave_1`) the second console wave ends, as a
/// culled one does. Each wave ORs its lanes' flags in a whole-wave section (row rotations, then
/// `v_permlanex16_b32`, then lanes 31 and 32 into every lane), lane 0 alone ORs lane 63's total
/// into LDS word 0, and after the barrier every lane stores that word. Thread 5 (the lower host
/// half) flags 2 and thread 40 (the upper) 4, so the total needs both halves; thread 70 flags 8.
fn group_flag(end_wave_1: bool) -> Vec<u32> {
    let mut w = vec![
        0x7E12_0280, // v_mov_b32 v9, 0
        0xD834_0000, 0x0000_0909, // ds_write_b32 v9, v9
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
    ];
    if end_wave_1 {
        w.extend([
            0x9010_8605, // s_lshr_b32 s16, s5, 6
            0x8710_BF10, // s_and_b32 s16, s16, 63 (the wave's number in the group)
            0xBF07_8010, // s_cmp_lg_u32 s16, 0
            0xBF85_0031, // s_cbranch_scc1 (the s_endpgm)
        ]);
    }
    w.extend([
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7D84_0085, // v_cmp_eq_u32 vcc, 5, v0
        0xD501_0004, 0x01A9_0504, // v_cndmask_b32_e64 v4, v4, 2, vcc
        0x7D84_00A8, // v_cmp_eq_u32 vcc, 40, v0
        0xD501_0004, 0x01A9_0904, // v_cndmask_b32_e64 v4, v4, 4, vcc
        0x7D84_00FF, 70, // v_cmp_eq_u32 vcc, 70, v0
        0xD501_0004, 0x01A9_1104, // v_cndmask_b32_e64 v4, v4, 8, vcc
        // The whole-wave OR.
        0xBE98_25C1, // s_or_saveexec_b64 s[24:25], -1
        0xD501_000C, 0x0062_0880, // v_cndmask_b32_e64 v12, 0, v4, s[24:25]
        0x3818_18FA, 0xFF01_210C, // v_or_b32_dpp v12, v12, v12 row_ror:1
        0x3818_18FA, 0xFF01_220C, // v_or_b32_dpp v12, v12, v12 row_ror:2
        0x3818_18FA, 0xFF01_240C, // v_or_b32_dpp v12, v12, v12 row_ror:4
        0x3818_18FA, 0xFF01_280C, // v_or_b32_dpp v12, v12, v12 row_ror:8
        0xD778_000D, 0x0305_830C, // v_permlanex16_b32 v13, v12, -1, -1
        0x3818_190D, // v_or_b32_e32 v12, v13, v12
        0xD760_0009, 0x0201_3F0C, // v_readlane_b32 s9, v12, 31
        0x3818_1809, // v_or_b32_e32 v12, s9, v12
        0xD760_000B, 0x0201_410C, // v_readlane_b32 s11, v12, 32
        0x3818_180B, // v_or_b32_e32 v12, s11, v12
        0xBEFE_0418, // s_mov_b64 exec, s[24:25]
        // Lane 0 alone puts lane 63's total in LDS word 0.
        0xBEFE_0481, // s_mov_b64 exec, 1
        0xD760_000A, 0x0201_7F0C, // v_readlane_b32 s10, v12, 63
        0x7E1C_0280, // v_mov_b32 v14, 0
        0x7E1E_020A, // v_mov_b32 v15, s10
        0xD828_0000, 0x0000_0F0E, // ds_or_b32 v14, v15
        0xBEFE_0418, // s_mov_b64 exec, s[24:25]
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        // Every lane stores LDS word 0.
        0x7E20_0280, // v_mov_b32 v16, 0
        0xD8D8_0000, 0x1000_0010, // ds_read_b32 v16, v16
        S_WAITCNT_LGKM,
        V_LSHLREV_V1_2_V0,
        0xDC70_8000, 0x0002_1001, // global_store_dword v1, v16, s[2:3]
        S_ENDPGM,
    ]);
    run_io(&w, 1 << 10 | 1 << 15, 128, 0)
}

#[test]
fn a_whole_wave_or_one_lane_puts_in_lds_reaches_the_group_at_its_barrier() {
    // Without the barrier in the block, the exchanges were refused there: the block is reached
    // by uniform branches, and a culled wave may already have ended.
    let got = group_flag(true);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [6; 64]);
    assert_eq!(got[64..], [CANARY; 64]);
    // Both console waves there: each ORs its own flags in.
    assert_eq!(group_flag(false), [14; 128]);
}

/// A whole-wave product (`WaveActiveProduct`): lanes 0..34 hold 2.0, the rest 1.0, so both
/// halves contribute and every lane must see 2^35.
#[test]
fn a_whole_wave_product_multiplies_both_halves() {
    let mut w = vec![
        0x7D88_00A3, // v_cmp_gt_u32 vcc, 35, v0
        0xD501_0004,
        0x01A9_E8F2, // v_cndmask_b32_e64 v4, 1.0, 2.0, vcc
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001,
        0x0022_08F2, // v_cndmask_b32_e64 v1, 1.0, v4, s[8:9]
        0x1002_02FA,
        0xFF00_B101, // v_mul_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
        0x1002_02FA,
        0xFF00_4E01, // v_mul_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
        0x1002_02FA,
        0xFF01_4101, // v_mul_f32_dpp v1, v1, v1 row_half_mirror
        0x1002_02FA,
        0xFF01_4001, // v_mul_f32_dpp v1, v1, v1 row_mirror
        0xD778_0002,
        0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x1002_0501, // v_mul_f32_e32 v1, v1, v2
        0xD760_0004,
        0x0201_0101, // v_readlane_b32 s4, v1, 0
        0xD760_0005,
        0x0201_4101, // v_readlane_b32 s5, v1, 32
        0xD508_0003,
        0x0200_0A04, // v_mul_f32_e64 v3, s4, s5
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        V_LSHLREV_V1_2_V0,
        0xDC70_8000,
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
    ];
    w.push(S_ENDPGM);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [2f32.powi(35).to_bits(); 64]);
}

/// A dispatch of thread counts (`DispatchX` with thread dimensions, `Options::thread_counts`) of
/// `count` threads in x, in groups of `per` lanes of 64-lane waves (`wave64`) or 32: the first
/// `slots` dwords of `dst`. `s5` is the group id.
fn run_threads(words: &[u32], wave64: bool, per: u32, count: u32, slots: usize) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let options = baremetal_shader::emit::Options { thread_counts: true, ..shaders::options() };
    let cs = translate_wave(words, 5, 1 << 7, per, wave64, options);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "threads") else {
        panic!("not made: {:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    let [c, d] = halves(VA_A + 0x4_0000);
    l.set_compute_root_constants(0, &[0, 0, c, d, 0]);
    l.dispatch_threads([count, 1, 1]).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, slots)
}

/// Each lane EXEC has on stores the count of EXEC's lanes at `dst[group * lanes + lane]`:
/// `s_bcnt1_i32_b64 s6, exec` (`_b32`, `exec_lo` in 32-lane waves), `s_lshl_b32 s7, s5, 6` (5).
fn count_of_exec(wave64: bool) -> Vec<u32> {
    let (count, shift) = if wave64 { (0xBE86_107E, 0x8F07_8605) } else { (0xBE86_0F7E, 0x8F07_8505) };
    let mut w = vec![
        count,
        0x7E04_0206, // v_mov_b32 v2, s6
        shift,
        0x4A02_0007, // v_add_nc_u32 v1, s7, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

#[test]
fn a_dispatch_of_thread_counts_starts_the_lanes_past_them_off() {
    // 100 threads in groups of 64: the second group's lanes from 36 on are not launched. They
    // store nothing and the group's count of EXEC is 36 (the ray-tracing node writers of the
    // title count their nodes so; run as 100 groups they wrote 6,400).
    let w = count_of_exec(true);
    let got = run_threads(&w, true, 64, 100, 192);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [64; 64]);
    assert_eq!(got[64..100], [36; 36]);
    assert_eq!(got[100..], [CANARY; 92]);
    // One host wave's worth: the upper half of the console wave has no lane on.
    let got = run_threads(&w, true, 64, 21, 64);
    assert_eq!(got[..21], [21; 21]);
    assert_eq!(got[21..], [CANARY; 43]);
    // A count that fills its groups leaves every lane on.
    let got = run_threads(&w, true, 64, 128, 192);
    assert_eq!(got[..128], [64; 128]);
    assert_eq!(got[128..], [CANARY; 64]);
}

#[test]
fn a_dispatch_of_thread_counts_in_32_lane_waves() {
    // The title's third such shader runs 32-lane waves, one thread of one group.
    let w = count_of_exec(false);
    let got = run_threads(&w, false, 32, 1, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[0], 1);
    assert_eq!(got[1..], [CANARY; 63]);
    let got = run_threads(&w, false, 32, 40, 64);
    assert_eq!(got[..32], [32; 32]);
    assert_eq!(got[32..40], [8; 8]);
    assert_eq!(got[40..], [CANARY; 24]);
}

#[test]
fn a_whole_wave_sum_under_thread_counts_leaves_out_the_lanes_past_them() {
    // The sum of the lanes' indices with every lane forced on, the lanes EXEC had off adding the
    // 0 of the v_cndmask: the lanes past the count are such lanes, as on the console, where they
    // run the section too.
    let w = [
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001, 0x0022_0080, // v_cndmask_b32_e64 v1, 0, v0, s[8:9]
        0x4A02_02FA, 0xFF00_B101, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
        0x4A02_02FA, 0xFF00_4E01, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
        0x4A02_02FA, 0xFF01_4101, // v_add_nc_u32_dpp v1, v1, v1 row_half_mirror
        0x4A02_02FA, 0xFF01_4001, // v_add_nc_u32_dpp v1, v1, v1 row_mirror
        0xD778_0002, 0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x4A02_0501, // v_add_nc_u32_e32 v1, v1, v2
        0xD760_0004, 0x0201_0101, // v_readlane_b32 s4, v1, 0
        0xD760_0005, 0x0201_4101, // v_readlane_b32 s5, v1, 32
        0xD525_0003, 0x0200_0A04, // v_add_nc_u32_e64 v3, s4, s5
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        V_LSHLREV_V1_2_V0,
        0xDC70_8000, 0x0002_0301, // global_store_dword v1, v3, s[2:3]
        S_ENDPGM,
    ];
    let got = run_threads(&w, true, 64, 45, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..45], [(0..45).sum::<u32>(); 45]);
    assert_eq!(got[45..], [CANARY; 19]);
}

#[test]
fn a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes() {
    // A join of a lane mask where lanes arrive from two places (per lane, as the translation
    // follows the console's EXEC regions): lanes 0..39 set `s[8:9]` to -1 and branch to it, lanes
    // 40..63 skip that region and compare themselves against 50. Each reads its own path's bit:
    // 1 below 50, 0 from 50 (was refused: "data, at a join of several edges").
    let w = [
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0x8A86_7E04, // s_andn2_b64 s[6:7], s[4:5], exec
        skip_execz(2),
        0xBE88_04C1, // s_mov_b64 s[8:9], -1
        0xBF82_0003, // s_branch to the join
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD4C4_0008, 0x0202_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0xBEFE_0404, // join: s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..50], [1; 50]);
    assert_eq!(got[50..], [0; 14]);
}

#[test]
fn a_mask_anded_with_an_exec_its_skipping_lanes_are_not_in_is_theirs_at_zero() {
    // `s[8:9]` holds an address (data) until lanes 0..39 make it the lanes below 10 or outside
    // EXEC (`s_orn2`, which sets lanes 40..63); lanes 40..63 skip that and join holding the
    // address, but the join's only read is an AND with an EXEC they are not in, so each reads a 0
    // there (was refused: "data, ...").
    let w = [
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(2),
        0x7D88_008A, // v_cmp_gt_u32 vcc, 10, v0
        0x8B88_7E6A, // s_orn2_b64 s[8:9], vcc, exec: lanes 40..63 set too
        0x8788_7E08, // join: s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..10], [1; 10]);
    assert_eq!(got[10..], [0; 54]);
}

#[test]
fn data_joined_into_a_mask_seen_only_anded_off_at_a_later_join_is_not_needed() {
    // `s[8:9]` holds a mask (the lanes below 50) that lanes 0..39 replace with loaded data; the
    // first join (data for lanes 0..39) is read only by a second join, where lanes 20..63 skip in holding it and
    // the only read is an AND with an EXEC they are not in. No lane sees the first join's bits
    // (the title's 1280x720 compute pass; was refused: "data, ...").
    let w = [
        0xD4C4_0008, 0x0202_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(3),
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], 0
        S_WAITCNT_LGKM,
        0xBEFE_0404, // first join: s_mov_b64 exec, s[4:5]
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        skip_execz(2),
        0xD4C4_0008, 0x0202_0085, // v_cmp_gt_u32 s[8:9], 5, v0
        0x8788_7E08, // second join: s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..5], [1; 5]);
    assert_eq!(got[5..], [0; 59]);
}

#[test]
fn data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed() {
    // `s[8:9]` holds the lanes below 50, then loaded data for lanes 0..59 (a first join of data
    // and a mask). An if/else on the lanes below 40 follows: the then part makes a new mask, and
    // the lanes that skip it (40..63, holding the first join) run the else part, which writes
    // the register again before any read. They never take the edge that brings the first join
    // to the end, so no lane sees it (the title's 1280x720 compute pass; was refused: "data,
    // ...").
    let w = [
        0xD4C4_0008, 0x0202_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00BC, // v_cmp_gt_u32 vcc, 60, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(3),
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], 0
        S_WAITCNT_LGKM,
        0xBEFE_0404, // first join: s_mov_b64 exec, s[4:5]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        skip_execz(2),
        0xD4C4_0008, 0x0202_008A, // then: v_cmp_gt_u32 s[8:9], 10, v0
        0x8AFE_7E06, // s_andn2_b64 exec, s[6:7], exec
        skip_execz(2),
        0xD4C4_0008, 0x0202_00B2, // else: v_cmp_gt_u32 s[8:9], 50, v0
        0xBEFE_0406, // end: s_mov_b64 exec, s[6:7]
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..10], [1; 10]);
    assert_eq!(got[10..40], [0; 30]);
    assert_eq!(got[40..50], [1; 10]);
    assert_eq!(got[50..], [0; 14]);
}

#[test]
fn a_mask_selected_by_scc_joined_with_data_nanded_with_exec_is_each_lanes_bit() {
    // `s[8:9]` holds loaded data; lanes 0..39 make it -1 or 0 by SCC (here -1). At the join
    // the only read is an `s_nand` with EXEC: lanes 40..63 skipped in with the data and are not
    // in that EXEC, so their bits are 1 whatever it holds; lanes 0..39 read SCC's bit, giving
    // 0 (a small compute pass of the title's that holds the HDR scene colour; was refused:
    // "data, ...").
    let w = [
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], 0
        S_WAITCNT_LGKM,
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(2),
        0xBF07_8004, // s_cmp_lg_u32 s4, 0
        0x8588_80C1, // s_cselect_b64 s[8:9], -1, 0
        0x8C88_7E08, // join: s_nand_b64 s[8:9], s[8:9], exec
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..], [1; 24]);
}

/// A whole-wave sum of 16-bit floats (`WaveActiveSum` of `min16float`: `v_add_f16` steps, which
/// keep the high half of their destination), the words of a title's deformation kernel: lanes
/// 0..39 of each console wave stay and hold 1.0 in the low half and the thread's number plus one
/// in the high half; the rest leave for the end. The sum is 40.0 (32 lanes of the lower host
/// wave and 8 of the upper), and the high half is lane 0's.
fn half_sum() -> Vec<u32> {
    let mut w = vec![
        0x360A_00BF, // v_and_b32 v5, 63, v0
        0x7D88_0AA8, // v_cmp_gt_u32 vcc, 40, v5
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(28),
        0x4A0E_0081, // v_add_nc_u32 v7, 1, v0
        0x340E_0E90, // v_lshlrev_b32 v7, 16, v7
        0x380E_0EFF, 0x0000_3C00, // v_or_b32 v7, 0x3c00, v7
        0xBE84_25C1, // s_or_saveexec_b64 s[4:5], -1
        0xD501_0001, 0x0012_0E80, // v_cndmask_b32 v1, 0, v7, s[4:5]
        0x6402_02E9, 0xDE54_C101, // v_add_f16 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
        0x6402_02E9, 0x9360_1201, // v_add_f16 v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
        0x6402_02E9, 0x0009_2401, // v_add_f16 v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
        0x6402_02FA, 0xFF09_4001, // v_add_f16 v1, v1, v1 row_mirror bound_ctrl:1
        0xD778_0002, 0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x6402_0302, // v_add_f16 v1, v2, v1
        0xD760_0007, 0x0001_4101, // v_readlane_b32 s7, v1, 32
        0x6402_0207, // v_add_f16 v1, s7, v1
        0xD760_0007, 0x0001_0101, // v_readlane_b32 s7, v1, 0
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0x7E04_0207, // v_mov_b32 v2, s7
        V_LSHLREV_V1_2_V0,
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

/// 40.0 as a 16-bit float.
const F16_40: u32 = 0x5100;

#[test]
fn a_whole_wave_sum_of_16_bit_floats_adds_both_halves() {
    let got = run_io(&half_sum(), 0, 64, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [1 << 16 | F16_40; 40]);
    assert_eq!(got[40..], [CANARY; 24]);
}

/// The same in a group of two console waves (four host waves), where the lanes that left are
/// kept on to the end so that both halves of each wave reach the exchange: each wave sums its own
/// lanes and keeps its own lane 0's high half (threads 0 and 64).
#[test]
fn a_whole_wave_sum_of_16_bit_floats_in_each_wave_of_a_group() {
    let got = run_io(&half_sum(), 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [1 << 16 | F16_40; 40]);
    assert_eq!(got[40..64], [CANARY; 24]);
    assert_eq!(got[64..104], [65 << 16 | F16_40; 40]);
    assert_eq!(got[104..], [CANARY; 24]);
}

/// One lane clears a word of LDS, every lane ORs a bit into it atomically, and that lane reads
/// the word back: the title's tiled lighting gathers a tile's material mask this way (its
/// `tiled_lighting` compute shaders), with no barrier, since the console runs the wave in
/// lockstep. Lane `i` gives bit `2 * (i / 4)`, so the word is every even bit, from both halves,
/// and an odd bit is something no lane put there. (This program stores by address and has LDS,
/// so it runs upstream's lowering; `tile_wave_tests` has the same gather under the console flow.)
#[test]
fn a_word_of_lds_one_lane_clears_gathers_every_lanes_bits() {
    let w = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0x7E08_0280, // v_mov_b32 v4, 0
        0xD834_0000, // ds_write_b32 v4, v4
        0x0000_0404,
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x2C0A_0082, // v_lshrrev_b32 v5, 2, v0
        0x340A_0A81, // v_lshlrev_b32 v5, 1, v5
        0x7E0C_0281, // v_mov_b32 v6, 1
        0x340A_0D05, // v_lshlrev_b32 v5, v5, v6
        0x7E08_0280, // v_mov_b32 v4, 0
        0xD828_0000, // ds_or_b32 v4, v5
        0x0000_0504,
        S_WAITCNT_LGKM,
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        skip_execz(7),
        0x7E06_0280, // v_mov_b32 v3, 0
        DS_READ_V2_AT_V3[0],
        DS_READ_V2_AT_V3[1],
        S_WAITCNT_LGKM,
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    for round in 0..4 {
        let got = run(&w, 1, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got[0], 0x5555_5555, "round {round}: {:#010x}", got[0]);
        assert_eq!(got[1..], [CANARY; 63]);
    }
}

#[test]
fn a_mask_join_read_by_two_ands_with_execs_its_skipping_lanes_are_not_in_is_theirs_at_zero() {
    // `s[8:9]` holds the lanes below 50, then loaded data for lanes 0..39 (a join of data and a
    // mask). Two ifs follow, on the lanes below 20 and below 30, each making a new mask; the
    // lanes that skip each join holding the older value, read there only ANDed with the EXEC
    // of the lanes that ran the if: no lane sees the data.
    let w = [
        0xD4C4_0008, 0x0002_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0003, // s_cbranch_execz j1
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // j1:
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j2
        0xD4C4_0008, 0x0002_0085, // v_cmp_gt_u32 s[8:9], 5, v0
        // j2:
        0x878A_7E08, // s_and_b64 s[10:11], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x7D88_009E, // v_cmp_gt_u32 vcc, 30, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j3
        0xD4C4_0008, 0x0002_0083, // v_cmp_gt_u32 s[8:9], 3, v0
        // j3:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0029_0280, // v_cndmask_b32 v2, 0, 1, s[10:11]
        0xD501_0003, 0x0021_0480, // v_cndmask_b32 v3, 0, 2, s[8:9]
        0x3804_0702, // v_or_b32 v2, v2, v3
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..3], [3; 3]);
    assert_eq!(got[3..5], [1; 2]);
    assert_eq!(got[5..], [0; 59]);
}

#[test]
fn a_mask_a_uniform_loop_carries_round_anded_off_is_not_needed() {
    // A uniform loop of three: the lanes below 40 run an if on the lanes below 20 that makes
    // the lanes below 10, read ANDed with the if's EXEC, then load data into the register,
    // which the loop carries round to the next if's join. The lanes that skip the inner if
    // read it ANDed off, so no lane sees the data: the lanes below 10 count 3, the rest 0.
    let w = [
        0xD4C4_0008, 0x0002_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE8E_0380, // s_mov_b32 s14, 0
        // loop:
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_000D, // s_cbranch_execz latch
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002, // s_cbranch_execz ij
        0xD4C4_0008, 0x0002_008A, // v_cmp_gt_u32 s[8:9], 10, v0
        // ij:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD501_0003, 0x0021_0280, // v_cndmask_b32 v3, 0, 1, s[8:9]
        0x4A04_0702, // v_add_nc_u32 v2, v2, v3
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // latch:
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0x800E_810E, // s_add_u32 s14, s14, 1
        0xBF0A_830E, // s_cmp_lt_u32 s14, 3
        0xBF85_FFEC, // s_cbranch_scc1 loop
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..10], [3; 10]);
    assert_eq!(got[10..], [0; 54]);
}

#[test]
fn data_joined_with_a_mask_nanded_with_exec_is_set_for_lanes_outside_it() {
    // `s[8:9]` holds an address; lanes 0..39 make it the lanes below 50. The join's only read
    // is an `s_nand` with EXEC (lanes 0..39): lanes 40..63 hold the address there but are not in
    // that EXEC, so their bits are 1 whatever it holds; lanes 0..39 get NOT of their bit, 0.
    let w = [
        0xD4C4_000C, 0x0002_00B2, // v_cmp_gt_u32 s[12:13], 50, v0
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0001, // s_cbranch_execz j
        0xBE88_040C, // s_mov_b64 s[8:9], s[12:13]
        // j:
        0x8C88_7E08, // s_nand_b64 s[8:9], s[8:9], exec
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..], [1; 24]);
}

#[test]
fn a_mask_selected_by_scc_is_scc_for_every_lane() {
    // `s[8:9]` holds an address; lanes 0..39 make it -1 or 0 by SCC (`s4` is 0: -1). The join
    // ANDs it with their EXEC: lanes 0..39 read SCC, 1; the others are not in that EXEC.
    let w = [
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0x8588_80C1, // s_cselect_b64 s[8:9], -1, 0
        // j:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [1; 40]);
    assert_eq!(got[40..], [0; 24]);
}

#[test]
fn a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them() {
    // A loop whose lanes leave as `v3` (`v0` plus 16 a time) reaches 64, ORing each leaver into
    // `s[8:9]` (moved to 0 before it), and that the wave leaves early when `s14` reaches `s4`
    // (2): at the uniform exit the mask holds the lanes from 32 (the title's shadow pass; was
    // refused: "data, at a join of several edges").
    let w = [
        0xBE88_0480, // s_mov_b64 s[8:9], 0
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0xBE8E_0380, // s_mov_b32 s14, 0
        0x7E06_0300, // v_mov_b32 v3, v0
        // loop:
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xBF06_040E, // s_cmp_eq_u32 s14, s4
        0xBF85_0006, // s_cbranch_scc1 out
        0x800E_810E, // s_add_u32 s14, s14, 1
        0x4A06_0690, // v_add_nc_u32 v3, 16, v3
        0x7DA6_06C0, // v_cmpx_le_u32 64, v3
        0x8888_7E08, // s_or_b64 s[8:9], s[8:9], exec
        0xBE8C_3A0C, // s_andn2_wrexec_b64 s[12:13], s[12:13]
        0xBF85_FFF7, // s_cbranch_scc1 loop
        // out:
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 2);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..32], [0; 32]);
    assert_eq!(got[32..], [1; 32]);
}

#[test]
fn a_mask_join_read_by_an_or_with_exec_is_not_taken_as_anded_off() {
    // As the two-AND case, but the first read is an `s_or` with EXEC, whose bits for lanes
    // outside EXEC are the data's own: still refused.
    let w = [
        0xD4C4_0008, 0x0002_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0003, // s_cbranch_execz j1
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // j1:
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j2
        0xD4C4_0008, 0x0002_0085, // v_cmp_gt_u32 s[8:9], 5, v0
        // j2:
        0x888A_7E08, // s_or_b64 s[10:11], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x7D88_009E, // v_cmp_gt_u32 vcc, 30, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j3
        0xD4C4_0008, 0x0002_0083, // v_cmp_gt_u32 s[8:9], 3, v0
        // j3:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0029_0280, // v_cndmask_b32 v2, 0, 1, s[10:11]
        0xD501_0003, 0x0021_0480, // v_cndmask_b32 v3, 0, 2, s[8:9]
        0x3804_0702, // v_or_b32 v2, v2, v3
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let why = refusal(&w).expect("refused");
    assert!(why.contains("a lane-mask join"), "{why}");
}

#[test]
fn a_mask_join_read_by_an_xor_with_exec_is_not_taken_as_anded_off() {
    // As the NAND case, but an `s_xor` with EXEC: lanes outside EXEC keep the address's bits,
    // so it is still refused.
    let w = [
        0xD4C4_000C, 0x0002_00B2, // v_cmp_gt_u32 s[12:13], 50, v0
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0001, // s_cbranch_execz j
        0xBE88_040C, // s_mov_b64 s[8:9], s[12:13]
        // j:
        0x8988_7E08, // s_xor_b64 s[8:9], s[8:9], exec
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let why = refusal(&w).expect("refused");
    assert!(why.contains("a lane-mask join"), "{why}");
}

#[test]
fn a_loop_carried_mask_read_by_an_or_with_exec_is_not_taken_as_anded_off() {
    // As the uniform loop case, but the inner join's read is an `s_or` with EXEC: still refused.
    let w = [
        0xD4C4_0008, 0x0002_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE8E_0380, // s_mov_b32 s14, 0
        // loop:
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_000D, // s_cbranch_execz latch
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002, // s_cbranch_execz ij
        0xD4C4_0008, 0x0002_008A, // v_cmp_gt_u32 s[8:9], 10, v0
        // ij:
        0x8888_7E08, // s_or_b64 s[8:9], s[8:9], exec
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD501_0003, 0x0021_0280, // v_cndmask_b32 v3, 0, 1, s[8:9]
        0x4A04_0702, // v_add_nc_u32 v2, v2, v3
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // latch:
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0x800E_810E, // s_add_u32 s14, s14, 1
        0xBF0A_830E, // s_cmp_lt_u32 s14, 3
        0xBF85_FFEC, // s_cbranch_scc1 loop
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let why = refusal(&w).expect("refused");
    assert!(why.contains("a lane-mask join"), "{why}");
}

#[test]
fn a_select_of_an_address_by_scc_is_not_taken_as_a_mask() {
    // As the SCC case, but the select is of the address or 0, not -1 or 0: still refused.
    let w = [
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0x8588_8002, // s_cselect_b64 s[8:9], s[2:3], 0
        // j:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let why = refusal(&w).expect("refused");
    assert!(why.contains("a lane-mask join"), "{why}");
}

/// [`run_io`] of a wave64 group of 64, `dwords` read back from `dst`.
fn run_lockstep(words: &[u32], lds: u32, dwords: usize) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_io(words, 5, lds << 15, 64, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, dwords)
}

#[test]
fn a_lane_read_behind_an_exec_branch_runs_in_lockstep() {
    // Lanes 0..39 read lane 35's `v3` (1035) and `exec_hi` as data (lanes 32..39: 0xff) behind
    // `s_cbranch_execz`: refused on the fast path (the halves split), run in lockstep.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF,
        0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
        LANES_BELOW_40[0],
        LANES_BELOW_40[1],
        skip_execz(8),
        0xD760_0006,
        0x0001_4703, // v_readlane_b32 s6, v3, 35
        0x7E04_0206, // v_mov_b32 v2, s6
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x7E04_027F, // v_mov_b32 v2, exec_hi
        0xDC70_8100,
        0x0002_0201, // global_store_dword v1, v2, s[2:3] offset:256
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 0, 128);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [1035; 40]);
    assert_eq!(got[40..64], [CANARY; 24]);
    assert_eq!(got[64..104], [0xff; 40]);
    assert_eq!(got[104..], [CANARY; 24]);
}

/// `gfx_refusal_tests::SPILLED_JOIN_32` of `baremetal_shader`: a 32-lane program whose inner if
/// rewrites a mask register (`s8`: lanes below 5, then below 2) for the lanes that run it; the
/// join is spilled to lane 2 of `v10` and read back where the outer if's skip joins, to take its
/// lanes out of EXEC. The lanes that stay store the number read back.
const SPILLED_JOIN_32: &[u32] = &[
    V_LSHLREV_V1_2_V0,
    0x7E14_0280, // v_mov_b32 v10, 0
    0xD4C4_0006,
    0x0202_0094, // v_cmp_gt_u32 s6, 20, v0
    0xBE87_3C06, // s_and_saveexec_b32 s7, s6
    0xBF88_0009, // s_cbranch_execz JOIN
    0xD4C4_0008,
    0x0202_0085, // v_cmp_gt_u32 s8, 5, v0
    0xBE8A_3C08, // s_and_saveexec_b32 s10, s8
    0xBF88_0002, // s_cbranch_execz SKIP
    0xD4C4_0008,
    0x0202_0082, // v_cmp_gt_u32 s8, 2, v0
    0xBEFE_030A, // SKIP: s_mov_b32 exec_lo, s10
    0xD761_000A,
    0x0201_0408, // v_writelane_b32 v10, s8, 2
    0xD760_0009,
    0x0201_050A, // JOIN: v_readlane_b32 s9, v10, 2
    0xBE8B_0309, // s_mov_b32 s11, s9
    0x8C09_7E09, // s_nand_b32 s9, s9, exec_lo
    0xBEFE_0307, // s_mov_b32 exec_lo, s7
    0x877E_7E09, // s_and_b32 exec_lo, s9, exec_lo
    0xBF88_0003, // s_cbranch_execz END
    0x7E04_020B, // v_mov_b32 v2, s11
    GLOBAL_STORE_V2_AT_V1[0],
    GLOBAL_STORE_V2_AT_V1[1],
    S_ENDPGM, // END
];

/// A group of `threads` running 32-lane waves, `threads` dwords read back from `dst`.
fn run_waves32(words: &[u32], threads: u32) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_wave(words, 5, 0, threads, false, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, threads as usize)
}

#[test]
fn a_joined_mask_spilled_to_a_lane_is_the_waves_number_in_a_32_lane_lockstep() {
    // `SPILLED_JOIN_32`: the inner if rewrites the mask for the lanes below 5 (to the lanes
    // below 2) and the join is spilled and read back. The wave ran the inner if, so its mask is
    // the number, 3, for every lane: lanes 0 and 1 leave, lanes 2 to 31 store 3 (on their own
    // way, lanes 2 to 4 would keep the first compare's bit and leave too).
    assert!(refusal32(SPILLED_JOIN_32).is_none(), "{:?}", refusal32(SPILLED_JOIN_32));
    let got = run_waves32(SPILLED_JOIN_32, 32);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..2], [CANARY; 2]);
    assert_eq!(got[2..], [3; 30]);
}

#[test]
fn a_mask_of_replicated_or_packed_constants_takes_the_lanes_in_both_halves() {
    // Every lane puts its id in LDS; then EXEC is `s_bitreplicate_b64_b32` of 0x00010001 (lanes
    // 0, 1, 32 and 33), or `s_pack_ll_b32_b16` of 1 and 1 in each dword (lanes 0, 16, 32 and 48),
    // and those lanes read the id of the lane 32 away, in the other host wave, and store it
    // (the tiled lighting's reductions, issue #1).
    let exec: &[&[u32]] = &[
        &[0xBEFE_3BFF, 0x0001_0001], // s_bitreplicate_b64_b32 exec, 0x00010001
        &[0x997E_8181, 0x997F_8181], // s_pack_ll_b32_b16 exec_lo, 1, 1; exec_hi, 1, 1
    ];
    let lanes: [&[u32]; 2] = [&[0, 1, 32, 33], &[0, 16, 32, 48]];
    for (exec, lanes) in exec.iter().zip(lanes) {
        let mut w = vec![V_LSHLREV_V1_2_V0, DS_WRITE_V0_AT_V1[0], DS_WRITE_V0_AT_V1[1]];
        w.extend(*exec);
        w.extend([
            0x3A06_02FF,
            0x0000_0080, // v_xor_b32 v3, 0x80, v1
            DS_READ_V2_AT_V3[0],
            DS_READ_V2_AT_V3[1],
            S_WAITCNT_LGKM,
            GLOBAL_STORE_V2_AT_V1[0],
            GLOBAL_STORE_V2_AT_V1[1],
            S_ENDPGM,
        ]);
        let got = run(&w, 1, 0);
        if got.is_empty() {
            return;
        }
        let want: Vec<u32> = (0..64).map(|i| if lanes.contains(&i) { i ^ 32 } else { CANARY }).collect();
        assert_eq!(got, want, "{exec:x?}");
    }
}

#[test]
fn each_32_lane_wave_of_a_group_follows_its_own_way_in_lockstep() {
    // The same program in a group of two waves: the first as above; the second (threads 32 to
    // 63) skips the outer if whole, reads back the lane as it was first set (0) and keeps every
    // lane, which stores that 0.
    let got = run_waves32(SPILLED_JOIN_32, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..2], [CANARY; 2]);
    assert_eq!(got[2..32], [3; 30]);
    assert_eq!(got[32..], [0; 32]);
}

#[test]
fn a_32_lane_wave_that_ends_early_leaves_the_others_at_their_barrier_in_lockstep() {
    // `SPILLED_JOIN_32` (which the fast path refuses), then with EXEC whole again the lanes
    // below 32 write their thread id to LDS, meet at a barrier and read their neighbour's
    // (thread id XOR 1), stored 64 dwords on. The second wave has no lane below 32 and ends
    // before the barrier: the console's barrier does not wait for it, nor does the host's group
    // barrier (issue #1, the tiled lighting's exit of waves with no lane on screen).
    let mut w = SPILLED_JOIN_32[..SPILLED_JOIN_32.len() - 1].to_vec();
    w.extend([
        0xBEFE_03C1, // END: s_mov_b32 exec_lo, -1
        0x7D88_00A0, // v_cmp_gt_u32 vcc_lo, 32, v0
        0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
        skip_execz(9),
        DS_WRITE_V0_AT_V1[0],
        DS_WRITE_V0_AT_V1[1],
        0xBF8A_0000, // s_barrier
        0x3A06_0284, // v_xor_b32 v3, 4, v1
        DS_READ_V2_AT_V3[0],
        DS_READ_V2_AT_V3[1],
        S_WAITCNT_LGKM,
        0xDC70_8100,
        0x0002_0201, // global_store_dword v1, v2, s[2:3] offset:256
        S_ENDPGM,
    ]);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = translate_wave(&w, 5, 1 << 15, 64, false, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(DST + 256, 64);
    let neighbours: Vec<u32> = (0..32).map(|i| i ^ 1).collect();
    assert_eq!(got[..32], neighbours[..]);
    assert_eq!(got[32..], [CANARY; 32]);
}

#[test]
fn a_register_two_ways_leave_differently_holds_what_the_wave_ran_last_in_a_32_lane_lockstep() {
    // `s21` is 8 before an if of the lanes below `k`, whose body leaves 7 in it through two swaps
    // of three XORs with a mask's register (`gfx_refusal_tests::SWAPPED_COPIES` of
    // `baremetal_shader`, with 8 for the first copy). Every lane stores `s21` after the join: 7
    // where the wave ran the body, for the lanes that skipped it too; 8 where no lane ran it.
    for (k, stored) in [(20, 7), (0, 8)] {
        let w = [
            0xD4C4_000A,
            0x0002_0090, // v_cmp_gt_u32 s10, 16, v0
            V_LSHLREV_V1_2_V0,
            0xBE94_0387, // s_mov_b32 s20, 7
            0xBE95_0388, // s_mov_b32 s21, 8
            0x7D88_0080 | k, // v_cmp_gt_u32 vcc_lo, k, v0
            0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
            skip_execz(6),
            0x890A_140A, // s_xor_b32 s10, s10, s20
            0x8914_140A, // s_xor_b32 s20, s10, s20
            0x890A_140A, // s_xor_b32 s10, s10, s20 (s10: 7)
            0x8915_0A15, // s_xor_b32 s21, s21, s10
            0x890A_0A15, // s_xor_b32 s10, s21, s10
            0x8915_0A15, // s_xor_b32 s21, s21, s10 (s21: what s10 held, 7)
            0x887E_067E, // s_or_b32 exec_lo, exec_lo, s6
            0x7E04_0215, // v_mov_b32 v2, s21
            GLOBAL_STORE_V2_AT_V1[0],
            GLOBAL_STORE_V2_AT_V1[1],
            S_ENDPGM,
        ];
        let got = run_waves32(&w, 32);
        if got.is_empty() {
            return;
        }
        assert_eq!(got, [stored; 32], "{k}");
    }
}

#[test]
fn a_first_lane_read_in_lockstep_is_the_console_waves_first_lane() {
    // Lanes 10..63 read the first lane EXEC leaves on (10: `v3` 1010), not each host wave's own
    // (32 in the upper one); with the lane read behind the branch the program runs in lockstep.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF,
        0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
        0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
        LANES_BELOW_40[1],
        skip_execz(9),
        0x7E0C_0503, // v_readfirstlane_b32 s6, v3
        0xD760_0007,
        0x0001_4703, // v_readlane_b32 s7, v3, 35
        0x7E04_0206, // v_mov_b32 v2, s6
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x7E04_0207, // v_mov_b32 v2, s7
        0xDC70_8100,
        0x0002_0201, // global_store_dword v1, v2, s[2:3] offset:256
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 0, 128);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..10], [CANARY; 10]);
    assert_eq!(got[10..64], [1010; 54]);
    assert_eq!(got[74..], [1035; 54]);
}

#[test]
fn a_per_lane_loop_shares_lds_across_the_halves_in_lockstep() {
    // Lane i loops `i & 3` times; each trip it adds the value lane `i ^ 32` last wrote to LDS to
    // its own and writes that back, with no barrier (the console runs the wave in lockstep).
    let w = [
        V_LSHLREV_V1_2_V0,
        0x3A06_02FF,
        0x0000_0080, // v_xor_b32 v3, 0x80, v1: lane i ^ 32's slot
        0x3608_0083, // v_and_b32 v4, 3, v0
        0x7E0A_0300, // v_mov_b32 v5, v0
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7D8A_0880, // loop: v_cmp_ne_u32 vcc, 0, v4
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        skip_execz(8),
        DS_READ_V2_AT_V3[0],
        DS_READ_V2_AT_V3[1],
        S_WAITCNT_LGKM,
        0x4A0A_0505, // v_add_nc_u32 v5, v5, v2
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0xBF82_FFF5, // s_branch loop
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xDC70_8000,
        0x0002_0501, // global_store_dword v1, v5, s[2:3]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 1, 64);
    if got.is_empty() {
        return;
    }
    // The console: each trip, every lane still looping reads, then each writes.
    let (mut acc, mut lds): (Vec<u32>, Vec<u32>) = ((0..64).collect(), (0..64).collect());
    for trip in 0..3 {
        let on: Vec<usize> = (0..64).filter(|&i| i & 3 > trip).collect();
        let read: Vec<u32> = on.iter().map(|&i| lds[i ^ 32]).collect();
        for (&i, r) in on.iter().zip(read) {
            acc[i] += r;
            lds[i] = acc[i];
        }
    }
    assert_eq!(got, acc);
}

#[test]
fn a_whole_wave_prefix_sum_behind_an_exec_branch_runs_in_lockstep() {
    // In lanes 0..49, an inclusive prefix sum of the lane indices over the whole wave (lanes off
    // give 0): DPP row shifts, the other row's lane 15, then lane 31 added in the upper half.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x7D88_00B2, // v_cmp_gt_u32 vcc, 50, v0
        LANES_BELOW_40[1],
        skip_execz(23),
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0003,
        0x0022_0080, // v_cndmask_b32_e64 v3, 0, v0, s[8:9]
        0x4A06_06FA,
        0xFF09_1103, // v_add_nc_u32_dpp v3, v3, v3 row_shr:1 bound_ctrl:1
        0x4A06_06FA,
        0xFF09_1203, // v_add_nc_u32_dpp v3, v3, v3 row_shr:2 bound_ctrl:1
        0x4A06_06FA,
        0xFF09_1403, // v_add_nc_u32_dpp v3, v3, v3 row_shr:4 bound_ctrl:1
        0x4A06_06FA,
        0xFF09_1803, // v_add_nc_u32_dpp v3, v3, v3 row_shr:8 bound_ctrl:1
        0xD778_0002,
        0x0305_8303, // v_permlanex16_b32 v2, v3, -1, -1
        0x4A06_06FA,
        0xAF00_E402, // v_add_nc_u32_dpp v3, v2, v3 row_mask:0xa
        0xD760_000A,
        0x0201_3F03, // v_readlane_b32 s10, v3, 31
        0x7E04_020A, // v_mov_b32 v2, s10
        0x4A06_06FA,
        0xCF00_E402, // v_add_nc_u32_dpp v3, v2, v3 row_mask:0xc
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xDC70_8000,
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 0, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..50], (0..50).map(|i| i * (i + 1) / 2).collect::<Vec<u32>>());
    assert_eq!(got[50..], [CANARY; 14]);
}

#[test]
fn whole_wave_code_that_is_no_reduction_runs_literally_in_lockstep() {
    // Behind an EXEC branch, with every lane on: a DPP row shift (lane i takes lane i - 1 of its
    // row of 16, 0 at a row's start) and lane 33's result read back, which no reduction or prefix
    // describes. Lockstep runs the instructions as they are.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x7D88_00B2, // v_cmp_gt_u32 vcc, 50, v0
        LANES_BELOW_40[1],
        skip_execz(9),
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0x7E06_02FA,
        0xFF09_1100, // v_mov_b32_dpp v3, v0 row_shr:1 bound_ctrl:1
        0xD760_000A,
        0x0201_4303, // v_readlane_b32 s10, v3, 33
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x4A06_060A, // v_add_nc_u32 v3, s10, v3
        0xDC70_8000,
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 0, 64);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..50).map(|i| if i % 16 == 0 { 32 } else { i - 1 + 32 }).collect();
    assert_eq!(got[..50], want);
    assert_eq!(got[50..], [CANARY; 14]);
}

#[test]
fn a_mask_a_32_lane_wave_starts_as_a_pairs_constant_holds_the_lanes_ored_in() {
    // The loop above in 32-lane waves, its mask made 0 by `s_mov_b64 s[8:9], 0` or
    // `s_bfm_b64 s[8:9], 32, 32` (as the G-buffer's 32-lane compute programs do): lanes leave
    // as `v0` plus 8 a time reaches 32, and the wave when `s14` reaches `s4` (2), so the mask
    // holds the lanes from 16 (was refused as data at a lane-mask join).
    // s_mov_b64 s[8:9], 0; s_bfm_b64 s[8:9], 32, 32
    for zero in [0xBE88_0480, 0x9288_A0A0] {
        let w = [
            zero,
            0xBE8A_037E, // s_mov_b32 s10, exec_lo
            0xBE8E_0380, // s_mov_b32 s14, 0
            0x7E06_0300, // v_mov_b32 v3, v0
            // loop:
            0xBE8C_037E, // s_mov_b32 s12, exec_lo
            0xBF06_040E, // s_cmp_eq_u32 s14, s4
            0xBF85_0006, // s_cbranch_scc1 out
            0x800E_810E, // s_add_u32 s14, s14, 1
            0x4A06_0688, // v_add_nc_u32 v3, 8, v3
            0x7DA6_06A0, // v_cmpx_le_u32 32, v3
            0x8808_7E08, // s_or_b32 s8, s8, exec_lo
            0xBE8C_470C, // s_andn2_wrexec_b32 s12, s12
            0xBF85_FFF7, // s_cbranch_scc1 loop
            // out:
            0xBEFE_030A, // s_mov_b32 exec_lo, s10
            0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s8
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
            S_ENDPGM,
        ];
        assert_eq!(refusal32(&w), None, "{zero:#x}");
        let got = run32(&w, 2);
        if got.is_empty() {
            return;
        }
        assert_eq!(got[..16], [0; 16]);
        assert_eq!(got[16..], [1; 16]);
    }
}

#[test]
fn a_mask_a_divergent_loop_copies_away_and_back_is_the_mask_it_entered_with() {
    // VCC holds the lanes below 20 into a loop the lanes leave as `v0` plus 8 a time reaches 32;
    // inside, the lanes of VCC count their passes and copy VCC to `s20` and back (the G-buffer's
    // 32-lane compute programs spill so). Every edge brings VCC or a copy of it, so it is the
    // mask it entered with (was refused as data at a lane-mask join).
    let w = [
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE8A_037E, // s_mov_b32 s10, exec_lo
        0x7E06_0300, // v_mov_b32 v3, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        // loop:
        0xBE90_3C6A, // s_and_saveexec_b32 s16, vcc_lo
        0xBF88_0003, // s_cbranch_execz skip
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0xBEEA_0314, // s_mov_b32 vcc_lo, s20
        // skip:
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0x4A06_0688, // v_add_nc_u32 v3, 8, v3
        0x7DA8_06A0, // v_cmpx_gt_u32 32, v3
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_030A, // s_mov_b32 exec_lo, s10
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..8], [4; 8]);
    assert_eq!(got[8..16], [3; 8]);
    assert_eq!(got[16..20], [2; 4]);
    assert_eq!(got[20..], [0; 12]);
}

#[test]
fn a_mask_a_divergent_loop_replaces_is_not_taken_as_the_one_it_entered_with() {
    // As the copy case, but the copy back is of another mask (the lanes below 10): after the
    // first pass VCC holds those, so lanes 10 to 19 count one pass. Refused, or that.
    let w = [
        0xD4C4_0015, 0x0002_008A, // v_cmp_gt_u32 s21, 10, v0
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE8A_037E, // s_mov_b32 s10, exec_lo
        0x7E06_0300, // v_mov_b32 v3, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        // loop:
        0xBE90_3C6A, // s_and_saveexec_b32 s16, vcc_lo
        0xBF88_0003, // s_cbranch_execz skip
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0xBEEA_0315, // s_mov_b32 vcc_lo, s21
        // skip:
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0x4A06_0688, // v_add_nc_u32 v3, 8, v3
        0x7DA8_06A0, // v_cmpx_gt_u32 32, v3
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_030A, // s_mov_b32 exec_lo, s10
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    if refusal32(&w).is_some() {
        return;
    }
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..8], [4; 8]);
    assert_eq!(got[8..10], [3; 2]);
    assert_eq!(got[10..20], [1; 10]);
    assert_eq!(got[20..], [0; 12]);
}

#[test]
fn a_mask_a_divergent_loop_swaps_away_and_back_by_xors_is_the_mask_it_entered_with() {
    // As the copy case, but VCC is swapped with data (`s4`) by three XORs and back by three
    // more (the NGG vertex programs swap SGPRs so): the swap's last XOR is a copy, so VCC at
    // the loop head is still the mask it entered with.
    let w = [
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE8A_037E, // s_mov_b32 s10, exec_lo
        0x7E06_0300, // v_mov_b32 v3, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        // loop:
        0xBE90_3C6A, // s_and_saveexec_b32 s16, vcc_lo
        0xBF88_0008, // s_cbranch_execz skip
        0xBE94_0304, // s_mov_b32 s20, s4
        0x8914_6A14, // s_xor_b32 s20, s20, vcc_lo
        0x896A_6A14, // s_xor_b32 vcc_lo, s20, vcc_lo
        0x8914_6A14, // s_xor_b32 s20, s20, vcc_lo
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0x896A_146A, // s_xor_b32 vcc_lo, vcc_lo, s20
        0x8914_146A, // s_xor_b32 s20, vcc_lo, s20
        0x896A_146A, // s_xor_b32 vcc_lo, vcc_lo, s20
        // skip:
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0x4A06_0688, // v_add_nc_u32 v3, 8, v3
        0x7DA8_06A0, // v_cmpx_gt_u32 32, v3
        0xBF89_FFF2, // s_cbranch_execnz loop
        0xBEFE_030A, // s_mov_b32 exec_lo, s10
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..8], [4; 8]);
    assert_eq!(got[8..16], [3; 8]);
    assert_eq!(got[16..20], [2; 4]);
    assert_eq!(got[20..], [0; 12]);
}

/// A 32-lane program that swaps a mask into `s8` by three `s_xor_b64` of SGPR pairs (the tile
/// classifiers swap their loop masks out of a waterfall loop so) on lanes 0..19, and joins it
/// with the address the lanes that skip bring in `s8`; the join is ANDed with EXEC before EXEC
/// is restored, so only the swapped edge's lanes need a bit. `last` is the third XOR.
fn swapped_mask(last: u32) -> [u32; 17] {
    [
        0xBE88_0302, // s_mov_b32 s8, s2
        0xBE89_0303, // s_mov_b32 s9, s3
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE84_3C6A, // s_and_saveexec_b32 s4, vcc_lo
        skip_execz(5),
        0xD4C4_0000, 0x0002_008A, // v_cmp_gt_u32 s0, 10, v0
        0x8988_0008, // s_xor_b64 s[8:9], s[8:9], s[0:1]
        0x8980_0008, // s_xor_b64 s[0:1], s[8:9], s[0:1]
        last,
        0x8708_7E08, // join: s_and_b32 s8, s8, exec_lo
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s8
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1],
    ]
}

#[test]
fn a_mask_swapped_into_a_pair_by_64_bit_xors_in_a_32_lane_wave_is_that_mask_at_a_join() {
    // The swap's last XOR gives the mask back bit for bit, so the join holds lanes 0..9 on the
    // edge that swapped it (was refused: "data, at a join of several edges").
    let mut w = swapped_mask(0x8988_0008).to_vec(); // s_xor_b64 s[8:9], s[8:9], s[0:1]
    w.push(S_ENDPGM);
    assert_eq!(refusal32(&w), None);
    // Look-alike: a third XOR with another pair is no swap the fast path recognises (it refused
    // it, "data, at a join of several edges"). Since #57 a 32-lane wave runs in lockstep, where
    // `s8` is a number: after the second XOR `s[0:1]` holds `s[2:3]`, so `s8` is the mask again.
    let mut other = swapped_mask(0x8988_0208).to_vec(); // s_xor_b64 s[8:9], s[8:9], s[2:3]
    other.push(S_ENDPGM);
    assert_eq!(refusal32(&other), None);
    for words in [&w, &other] {
        let got = run32(words, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got[..10], [1; 10]);
        assert_eq!(got[10..], [0; 22]);
    }
}

#[test]
fn mask_number_bfm_brev_bitset_wqm_saveexec_and_wrexec_run_on_the_gpu() {
    // 1. `s_bfm_b64` with a dynamic width/offset (`((1 << 10) - 1) << 30 = 0xFF_C000_0000`,
    //    lanes `30..39` across both 32-bit halves) written to `EXEC` and read back as data.
    let bfm = [
        0xBE86_047Eu32, // s_mov_b64 s[6:7], exec
        0x7E10_028A,    // v_mov_b32 v8, 10
        0x7E10_0508,    // v_readfirstlane_b32 s8, v8 (width = 10, dynamic)
        0x92FE_9E08,    // s_bfm_b64 exec, s8, 30 (offset = 30 -> lanes 30..39)
        0xBE8A_047E,    // s_mov_b64 s[10:11], exec
        0x7E04_0287,    // v_mov_b32 v2, 7
        V_LSHLREV_V1_2_V0,
        0xDC70_8000,
        0x0002_0201, // global_store_dword v1, v2, s[2:3]
        0xBEFE_0481, // s_mov_b64 exec, 1
        0x7E06_020A, // v_mov_b32 v3, s10
        0x7E08_020B, // v_mov_b32 v4, s11
        0xDC74_8100,
        0x0002_0301, // global_store_dwordx2 v1, v[3:4], s[2:3] offset:256
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        S_ENDPGM,
    ];
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs_bfm = translate_io(&bfm, 5, 0, 64, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs_bfm, &[0, 0, c, d, 0], false);
    let got_bfm = f.get(DST, 66);
    for (i, &v) in got_bfm[..64].iter().enumerate() {
        assert_eq!(v, if (30..40).contains(&i) { 7 } else { CANARY }, "bfm lane {i}");
    }
    assert_eq!(&got_bfm[64..66], &[0xC000_0000, 0x0000_00FF], "bfm mask words");

    // 2. `s_brev_b64`: `v_cmp_gt_u32 vcc, 5, v0` sets bits `0..4` (`0x1F`), so `s_brev_b64` under a
    //    narrowed `EXEC` (forcing `mask_number`) reverses into bits `59..63` (`lo = 0, hi = 0xF800_0000`).
    let brev = [
        0x7D88_0085u32, // v_cmp_gt_u32 vcc, 5, v0 (bits 0..4)
        0xBE86_047E,    // s_mov_b64 s[6:7], exec
        0xBEFE_0481,    // s_mov_b64 exec, 1 (narrow EXEC so vcc holds lanes outside EXEC)
        0xBE88_0C6A,    // s_brev_b64 s[8:9], vcc
        0x7E06_0208,    // v_mov_b32 v3, s8
        0x7E08_0209,    // v_mov_b32 v4, s9
        V_LSHLREV_V1_2_V0,
        0xDC74_8000,
        0x0002_0301, // global_store_dwordx2 v1, v[3:4], s[2:3]
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        S_ENDPGM,
    ];
    let cs_brev = translate_io(&brev, 5, 0, 64, shaders::options());
    dispatch(&mut t, &cs_brev, &[0, 0, c, d, 0], false);
    assert_eq!(f.get(DST, 2), [0x0000_0000, 0xF800_0000], "s_brev_b64 words");

    // 3. `s_bitset1_b64` and `s_bitset0_b64`: start with lanes `0..2` (`0x7`), clear bit 1 (`0x5`),
    //    and set bit 35 (`hi = 0x8`).
    let bitset = [
        0x7D88_0083u32, // v_cmp_gt_u32 vcc, 3, v0 (bits 0..2 = 0x7)
        0xBE86_047E,    // s_mov_b64 s[6:7], exec
        0xBE88_046A,    // s_mov_b64 s[8:9], vcc
        0xBEFE_0481,    // s_mov_b64 exec, 1
        0xBE88_1C81,    // s_bitset0_b64 s[8:9], 1
        0xBE88_1EA3,    // s_bitset1_b64 s[8:9], 35
        0x7E06_0208,    // v_mov_b32 v3, s8
        0x7E08_0209,    // v_mov_b32 v4, s9
        V_LSHLREV_V1_2_V0,
        0xDC74_8000,
        0x0002_0301, // global_store_dwordx2 v1, v[3:4], s[2:3]
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        S_ENDPGM,
    ];
    let cs_bitset = translate_io(&bitset, 5, 0, 64, shaders::options());
    dispatch(&mut t, &cs_bitset, &[0, 0, c, d, 0], false);
    assert_eq!(f.get(DST, 2), [0x0000_0005, 0x0000_0008], "s_bitset0/1_b64 words");

    // 4. `s_wqm_b64`: only lane 37 (`quad 9`, lanes `36..39`, `hi = 0x0000_00F0`) is set in `vcc`.
    //    Verifies `mask_dword` routes `Atom::Quad` through `mask_number` instead of returning all-1s.
    let wqm = [
        0x7D84_00A5u32, // v_cmp_eq_u32 vcc, 37, v0
        0xBE88_0A6A,    // s_wqm_b64 s[8:9], vcc
        0xBE86_047E,    // s_mov_b64 s[6:7], exec
        0xBEFE_0481,    // s_mov_b64 exec, 1
        0x7E06_0208,    // v_mov_b32 v3, s8
        0x7E08_0209,    // v_mov_b32 v4, s9
        V_LSHLREV_V1_2_V0,
        0xDC74_8000,
        0x0002_0301, // global_store_dwordx2 v1, v[3:4], s[2:3]
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        S_ENDPGM,
    ];
    let cs_wqm = translate_io(&wqm, 5, 0, 64, shaders::options());
    dispatch(&mut t, &cs_wqm, &[0, 0, c, d, 0], false);
    assert_eq!(f.get(DST, 2), [0x0000_0000, 0x0000_00F0], "s_wqm_b64 quad 9 words");

    // 5. `s_orn1_saveexec_b64` and `s_andn1_wrexec_b64`:
    //    - Start with `EXEC = 0x0000_FF00` (lanes `8..15`), `vcc = v0 >= 12` (`lo = 0xFFFF_F000, hi = u32::MAX`).
    //    - `s_orn1_saveexec_b64 s[8:9], vcc`: `s[8:9]` saves old `EXEC = (0x0000_FF00, 0)`, and new
    //      `EXEC = !vcc | old_exec = 0x0000_0FFF | 0x0000_FF00 = (0x0000_FFFF, 0)` (lanes `0..15`).
    //    - Next set `s[10:11] = v0 < 4` (`(0x0000_000F, 0)`) and run `s_andn1_wrexec_b64 s[12:13], s[10:11]`:
    //      both `s[12:13]` and `EXEC` become `!s[10:11] & EXEC = (0x0000_FFF0, 0)` (lanes `4..15`).
    let save_wrexec = [
        0xBE86_047Eu32, // s_mov_b64 s[6:7], exec
        0x7D86_008C,    // v_cmp_le_u32 vcc, 12, v0 (v0 >= 12 -> lo = 0xffff_f000, hi = 0xffff_ffff)
        0xD4C4_000A,
        0x0002_0084, // v_cmp_gt_u32 s[10:11], 4, v0 (v0 < 4 -> lo = 0x0000_000f, hi = 0)
        0x92FE_8888, // s_bfm_b64 exec, 8, 8 (EXEC = 0x0000_ff00)
        0xBE88_386A, // s_orn1_saveexec_b64 s[8:9], vcc
        0xBE8C_390A, // s_andn1_wrexec_b64 s[12:13], s[10:11]
        0x7E04_0299, // v_mov_b32 v2, 25 (active lanes 4..15 store 25)
        V_LSHLREV_V1_2_V0,
        0xDC70_8000,
        0x0002_0201, // global_store_dword v1, v2, s[2:3]
        0xBEFE_0481, // s_mov_b64 exec, 1
        0x7E06_0208, // v_mov_b32 v3, s8
        0x7E08_0209, // v_mov_b32 v4, s9
        0x7E0A_020C, // v_mov_b32 v5, s12
        0x7E0C_020D, // v_mov_b32 v6, s13
        0xDC78_8100,
        0x0002_0301, // global_store_dwordx4 v1, v[3:6], s[2:3] offset:256
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        S_ENDPGM,
    ];
    f.put(DST, &[CANARY; 68]);
    let cs_sw = translate_io(&save_wrexec, 5, 0, 64, shaders::options());
    dispatch(&mut t, &cs_sw, &[0, 0, c, d, 0], false);
    let got_sw = f.get(DST, 68);
    for (i, &v) in got_sw[..64].iter().enumerate() {
        assert_eq!(v, if (4..16).contains(&i) { 25 } else { CANARY }, "save/wrexec lane {i}");
    }
    assert_eq!(
        &got_sw[64..68],
        &[0x0000_FF00, 0, 0x0000_FFF0, 0],
        "saved s[8:9] and wrexec s[12:13]"
    );
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

#[test]
fn wave64_lane63_writelane_and_salu_or_reductions_run_on_the_gpu() {
    // 1. Sum `v0 + 1` across each 64-lane console wave with lower-half `v_readlane_b32 s6, v1, 0`
    //    written into lane 63 only (`v_writelane_b32 v2, s6, 63; v_add_nc_u32 v1, v2, v1`), then
    //    narrow `EXEC` to lane 0 (`s_mov_b64 exec, 1`) and read lane 63 (`v_readlane_b32 s7, v1, 63`).
    //    Tested for 1-wave (64-lane) and 2-wave (128-lane) groups.
    let lane63_sum = [
        0x4A08_0081u32, // v_add_nc_u32 v4, 1, v0
        0xBE88_25C1,    // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001,
        0x0022_0880, // v_cndmask_b32_e64 v1, 0, v4, s[8:9]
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
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD760_0006,
        0x0001_0101, // v_readlane_b32 s6, v1, 0
        0xD761_0002,
        0x0001_7E06, // v_writelane_b32 v2, s6, 63
        0x4A02_0302, // v_add_nc_u32_e32 v1, v2, v1
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xBEFE_0481, // s_mov_b64 exec, 1
        0xD760_0007,
        0x0001_7F01, // v_readlane_b32 s7, v1, 63
        0x7E04_0207, // v_mov_b32 v2, s7
        V_LSHLREV_V1_2_V0,
        0xDC70_8000,
        0x0002_0201, // global_store_dword v1, v2, s[2:3]
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        S_ENDPGM,
    ];
    let got64 = run_io(&lane63_sum, 0, 64, 0);
    if got64.is_empty() {
        return;
    }
    assert_eq!(got64[0], 2080, "sum(1..=64)");
    assert_eq!(&got64[1..64], &[CANARY; 63]);

    let got128 = run_io(&lane63_sum, 0, 128, 0);
    assert_eq!(got128[0], 2080, "wave 0 sum(1..=64)");
    assert_eq!(&got128[1..64], &[CANARY; 63]);
    assert_eq!(got128[64], 6176, "wave 1 sum(65..=128)");
    assert_eq!(&got128[65..128], &[CANARY; 63]);

    // 2. Divergent `EXEC` (`v0 % 4 == 0` active) bitwise-OR reduction combining `v_readlane_b32` of
    //    lanes 0 and 32 via `s_or_b32 s6, s4, s5` inside the whole-wave section:
    //    Active lanes in wave 0 (`0, 4, ..., 60`) set bits `0..7` in the lower half and `8..15` in
    //    the upper half (`0x0000_FFFF`), while wave 1 (`64, 68, ..., 124`) sets bits `16..23` and
    //    `24..31` (`0xFFFF_0000`).
    let salu_or = [
        0x360A_0083u32, // v_and_b32 v5, 3, v0
        0x7DA4_0A80,    // v_cmpx_eq_u32 0, v5 (only lanes `v0 % 4 == 0` stay active)
        0x2C08_0082,    // v_lshrrev_b32 v4, 2, v0 (`0..15` in wave 0, `16..31` in wave 1)
        0x7E0A_0281,    // v_mov_b32 v5, 1
        0x3408_0B04,    // v_lshlrev_b32 v4, v4, v5 (`1 << (v0 / 4)`)
        0xBE88_25C1,    // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001,
        0x0022_0880, // v_cndmask_b32_e64 v1, 0, v4, s[8:9]
        0x3802_02FA,
        0xFF00_B101, // v_or_b32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
        0x3802_02FA,
        0xFF00_4E01, // v_or_b32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
        0x3802_02FA,
        0xFF01_4101, // v_or_b32_dpp v1, v1, v1 row_half_mirror
        0x3802_02FA,
        0xFF01_4001, // v_or_b32_dpp v1, v1, v1 row_mirror
        0xD778_0002,
        0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x3802_0501, // v_or_b32_e32 v1, v1, v2
        0xD760_0006,
        0x0001_0101, // v_readlane_b32 s6, v1, 0
        0xD760_0007,
        0x0001_4101, // v_readlane_b32 s7, v1, 32
        0x880A_0706, // s_or_b32 s10, s6, s7
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x7E04_020A, // v_mov_b32 v2, s10
        V_LSHLREV_V1_2_V0,
        0xDC70_8000,
        0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let or64 = run_io(&salu_or, 0, 64, 0);
    for (i, &got) in or64.iter().enumerate() {
        let want = if i % 4 == 0 { 0x0000_FFFF } else { CANARY };
        assert_eq!(got, want, "64-lane salu_or lane {i}");
    }
    let or128 = run_io(&salu_or, 0, 128, 0);
    for (i, &got) in or128.iter().enumerate() {
        let want = if i % 4 != 0 {
            CANARY
        } else if i < 64 {
            0x0000_FFFF
        } else {
            0xFFFF_0000
        };
        assert_eq!(got, want, "128-lane salu_or lane {i}");
    }

    // 3. Single-wave (64-lane) compute programs that previously failed `emit_fast` fell back to
    //    `lockstep::retry`; verify `emit_fast` produces the exact same GPU output as `lockstep`
    //    (forced by appending a `v_readlane_b32` behind an `EXEC` branch that `emit_fast` refuses).
    for (fast_out, src) in [(&got64, &lane63_sum[..]), (&or64, &salu_or[..])] {
        let mut lockstep_words = src[..src.len() - 1].to_vec();
        lockstep_words.extend([
            0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
            0xBE90_246A, // s_and_saveexec_b64 s[16:17], vcc
            0xBF88_0005, // s_cbranch_execz +5
            0xD760_0012,
            0x0001_4700, // v_readlane_b32 s18, v0, 35 (behind EXEC branch -> forces lockstep)
            0x7E0C_0212, // v_mov_b32 v6, s18
            0xDC70_8200,
            0x0002_0601, // global_store_dword v1, v6, s[2:3] offset:512
            0x88FE_107E, // s_or_b64 exec, exec, s[16:17]
            S_ENDPGM,
        ]);
        assert_eq!(&run_io(&lockstep_words, 0, 64, 0), fast_out);
    }
}

#[test]
fn a_mask_joined_with_data_on_an_exec_skips_edge_is_its_lanes_in_lockstep() {
    // Lanes below the flag enter a region that `s_cbranch_execz` skips when none do; `s[10:11]` is
    // a mask in it (the lanes below 8) and data on the skip's edge (5, and a mask's high dword),
    // read at the join only ANDed with EXEC. A lane read makes it run in lockstep, where the skip
    // is `s_cmp_eq_u64 exec, 0; s_cbranch_scc1` and its edge brings an empty EXEC: the data is not
    // needed (was refused: "data whose high dword is not known").
    let w = [
        0xD4C4_000A, 0x0202_0090, // v_cmp_gt_u32 s[10:11], 16, v0
        0xBE8A_0385, // s_mov_b32 s10, 5
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF, 0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_0004, // v_cmp_gt_u32 vcc, s4, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        skip_execz(5),
        0xD760_0008, 0x0201_4703, // v_readlane_b32 s8, v3, 35
        0x7E04_0208, // v_mov_b32 v2, s8
        0xD4C4_000A, 0x0202_0088, // v_cmp_gt_u32 s[10:11], 8, v0
        0x878C_7E0A, // join: s_and_b64 s[12:13], s[10:11], exec
        0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
        0x87FE_7E0C, // s_and_b64 exec, s[12:13], exec
        0x4A04_0487, // v_add_nc_u32 v2, 7, v2
        0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
        GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run(&w, 0, 40);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..8], [1042; 8]);
    assert_eq!(got[8..40], [1035; 32]);
    assert_eq!(got[40..], [0; 24]);
    // No lane enters: the skip's edge is the one taken.
    assert_eq!(run(&w, 0, 0), [0; 64]);
}

#[test]
fn a_mask_relayed_by_a_jump_and_read_only_with_exec_is_its_lanes_in_lockstep() {
    // As above, with a second EXEC skip (on the flag, in s4) inside the region: the join of
    // `s[10:11]` after it is only relayed by the fall-through into the block where it is ANDed
    // with EXEC. Lanes below 40 pass the outer skip, those below the flag the inner one (and read
    // lane 35); of those, the lanes below 8 are in the mask.
    let w = [
        0xD4C4_000A, 0x0202_0090, // v_cmp_gt_u32 s[10:11], 16, v0
        0xBE8A_0385, // s_mov_b32 s10, 5
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF, 0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        skip_execz(8), // the outer skip, to the AND
        0x7DA8_0004, // v_cmpx_gt_u32 s4, v0
        skip_execz(5), // the inner skip, to the relay block
        0xD760_0008, 0x0201_4703, // v_readlane_b32 s8, v3, 35
        0x7E04_0208, // v_mov_b32 v2, s8
        0xD4C4_000A, 0x0202_0088, // v_cmp_gt_u32 s[10:11], 8, v0
        0xBE89_0380, // relay block: s_mov_b32 s9, 0
        0x878C_7E0A, // s_and_b64 s[12:13], s[10:11], exec
        0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
        0x87FE_7E0C, // s_and_b64 exec, s[12:13], exec
        0x4A04_0487, // v_add_nc_u32 v2, 7, v2
        0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
        GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run(&w, 0, 40);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..8], [1042; 8]);
    assert_eq!(got[8..40], [1035; 32]);
    assert_eq!(got[40..], [0; 24]);
    // Only lanes below 4 stay in EXEC past the `v_cmpx`; the others add nothing at the join.
    let got = run(&w, 0, 4);
    assert_eq!(got[..4], [1042; 4]);
    assert_eq!(got[4..], [0; 60]);
    // No lane enters at all.
    assert_eq!(run(&w, 0, 0), [0; 64]);
}

#[test]
fn a_loop_register_that_is_exec_on_every_edge_counts_the_lanes_still_looping() {
    // Two nested loops keeping the lanes still looping in an SGPR beside EXEC (a copy of EXEC
    // before the loop, `s_andn2_b64 s, s, exec` at the head, `s_andn2_wrexec_b64 s, s` at the back
    // edge). At the inner head `s[4:5]` is EXEC: each lane adds its bit count there to v6. Lanes
    // 1..39 run the inner loop once (39 looping), lane 6 twice (then alone), lane 10 runs the
    // outer loop twice (alone the second time); lane 0 and lanes 40 and up never get there.
    // Stored: v6 << 16 | v1 (inner iterations) << 8 | v2 (7 per inner loop left).
    let w = [
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E0C_0280, // v_mov_b32 v6, 0
        0x7DA8_00A8, // v_cmpx_gt_u32 40, v0
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0xBE8E_0480, // s_mov_b64 s[14:15], 0
        0x7E08_0300, // v_mov_b32 v4, v0
        0x7DA4_0880, // O: v_cmpx_eq_u32 0, v4
        0x8A8A_7E0A, // s_andn2_b64 s[10:11], s[10:11], exec
        0xBF84_0020, // s_cbranch_scc0 OEND
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0xBE88_0480, // s_mov_b64 s[8:9], 0
        0x7E06_0304, // v_mov_b32 v3, v4
        0xBE92_1004, // L: s_bcnt1_i32_b64 s18, s[4:5]
        0x4A0C_0C12, // v_add_nc_u32 v6, s18, v6
        0x7DA4_0680, // v_cmpx_eq_u32 0, v3
        0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec
        0xBF84_000A, // s_cbranch_scc0 END
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0x4A06_06C1, // v_add_nc_u32 v3, -1, v3
        0xD4C2_000C, 0x0202_0685, // v_cmp_eq_u32 s[12:13], 5, v3
        0xBE8C_080C, // s_not_b64 s[12:13], s[12:13]
        0x87FE_7E0C, // s_and_b64 exec, s[12:13], exec
        0x8888_7E08, // s_or_b64 s[8:9], s[8:9], exec
        0xBE84_3A04, // s_andn2_wrexec_b64 s[4:5], s[4:5]
        0xBF85_FFF1, // s_cbranch_scc1 L
        0xBEFE_0406, // END: s_mov_b64 exec, s[6:7]
        0x87FE_7E08, // s_and_b64 exec, s[8:9], exec
        0x4A04_0487, // v_add_nc_u32 v2, 7, v2
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0xD4C2_0010, 0x0202_0889, // v_cmp_eq_u32 s[16:17], 9, v4
        0xBE90_0810, // s_not_b64 s[16:17], s[16:17]
        0x87FE_7E10, // s_and_b64 exec, s[16:17], exec
        0x888E_7E0E, // s_or_b64 s[14:15], s[14:15], exec
        0xBE8A_3A0A, // s_andn2_wrexec_b64 s[10:11], s[10:11]
        0xBF85_FFDD, // s_cbranch_scc1 O
        0xBEFE_04C1, // OEND: s_mov_b64 exec, -1
        0x3402_0288, // v_lshlrev_b32 v1, 8, v1
        0x340C_0C90, // v_lshlrev_b32 v6, 16, v6
        0x4A04_0501, // v_add_nc_u32 v2, v1, v2
        0x4A04_0506, // v_add_nc_u32 v2, v6, v2
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    let lane = |n: u32| match n {
        0 | 40.. => 0,
        6 => 40 << 16 | 2 << 8 | 7,
        10 => 40 << 16 | 2 << 8 | 14,
        _ => 39 << 16 | 1 << 8 | 7,
    };
    assert_eq!(got, (0..64).map(lane).collect::<Vec<_>>());
}

/// A wave maximum the compiler finishes only in the upper half (lanes 32..63 take lane 0's half
/// maximum), read at lane 63 by a later whole-wave section that shifts it with a scalar step
/// inside the section, and again after it. Lanes 0..39 are on: every read is 39, the shift 19.
fn max_read_at_lane(lane_after: u32) -> Vec<u32> {
    vec![
        0x7D88_00A8, // v_cmp_gt_u32_e32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001, 0x0022_0080, // v_cndmask_b32_e64 v1, 0, v0, s[8:9]
        0x2802_02FA, 0xFF04_B101, // v_max_u32_dpp v1, v1, v1 quad_perm:[1,0,3,2] fi:1
        0x2802_02FA, 0xFF04_4E01, // v_max_u32_dpp v1, v1, v1 quad_perm:[2,3,0,1] fi:1
        0x2802_02FA, 0xFF05_4101, // v_max_u32_dpp v1, v1, v1 row_half_mirror fi:1
        0x2802_02FA, 0xFF05_4001, // v_max_u32_dpp v1, v1, v1 row_mirror fi:1
        0xD778_0002, 0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x2802_0501, // v_max_u32_e32 v1, v1, v2
        0xD760_000A, 0x0201_0101, // v_readlane_b32 s10, v1, 0
        0x2802_020A, // v_max_u32_e32 v1, s10, v1
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD760_000E, 0x0201_7F01, // v_readlane_b32 s14, v1, 63
        0x900F_810E, // s_lshr_b32 s15, s14, 1
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD760_0010, 0x0200_0101 | (128 + lane_after) << 9, // v_readlane_b32 s16, v1, lane_after
        0x8F10_8810, // s_lshl_b32 s16, s16, 8
        0x880F_100F, // s_or_b32 s15, s15, s16
        0x7E06_020F, // v_mov_b32_e32 v3, s15
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
        S_ENDPGM,
    ]
}

#[test]
fn a_wave_maximum_read_at_its_last_lane_after_its_section_is_the_maximum() {
    let w = max_read_at_lane(63);
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [19 | 39 << 8; 40]);
    assert_eq!(got[40..64], [CANARY; 24]);
}

/// Lane 0 holds only the lower half's maximum: no wave operation gives it, so it stays refused.
#[test]
fn a_lane_holding_half_a_wave_maximum_is_refused() {
    let why = refusal(&max_read_at_lane(0));
    assert!(why.as_deref().is_some_and(|w| w.contains("no reduction or prefix")), "{why:?}");
}

/// A wave32 prefix sum as the title's compute programs end it: an inclusive sum in each row of 16
/// lanes (`row_shr` 1, 2, 4, 8), then the upper row alone, under `s_bfm_b32 exec_lo, 16, 16`,
/// adds lane 15 through `v_permlanex16_b32`. The `s_bfm` is a constant lane set, as an `s_mov` of
/// 0xffff0000 is; it was refused as "s_bfm_b32 is not supported". Lane `i` stores the sum of
/// `1..=i + 1` over the lanes that were on before the section, the others nothing.
#[test]
fn a_wave32_prefix_sum_whose_upper_row_s_bfm_selects_runs() {
    let section = [
        0x4A08_0081u32, // v_add_nc_u32 v4, 1, v0
        0xBE88_3DC1,    // s_or_saveexec_b32 s8, -1
        0xD501_0001,
        0x0022_0880, // v_cndmask_b32_e64 v1, 0, v4, s8
        0x4A02_02FA,
        0xFF01_1101, // v_add_nc_u32_dpp v1, v1, v1 row_shr:1
        0x4A02_02FA,
        0xFF01_1201, // v_add_nc_u32_dpp v1, v1, v1 row_shr:2
        0x4A02_02FA,
        0xFF01_1401, // v_add_nc_u32_dpp v1, v1, v1 row_shr:4
        0x4A02_02FA,
        0xFF01_1801, // v_add_nc_u32_dpp v1, v1, v1 row_shr:8
        0x927E_9090, // s_bfm_b32 exec_lo, 16, 16
        0xD778_0002,
        0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x4A02_0501, // v_add_nc_u32_e32 v1, v1, v2
        0xBEFE_0308, // s_mov_b32 exec_lo, s8
        0x7E04_0301, // v_mov_b32 v2, v1
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let sum = |i: u32| (i + 1) * (i + 2) / 2;
    let got = run32(&section, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, (0..32).map(sum).collect::<Vec<_>>());
    // Lanes 20 and up off before the section: their terms are the identity and they store nothing.
    let mut below_20 = vec![
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE8A_3C6A, // s_and_saveexec_b32 s10, vcc_lo
    ];
    below_20.extend(section);
    let got = run32(&below_20, 0);
    let want: Vec<u32> = (0..32).map(|i| if i < 20 { sum(i) } else { CANARY }).collect();
    assert_eq!(got, want);
}

/// The irradiance cache's counter add (compute `3a3c2b3f2364d207`, #54): in a wave32 program,
/// the first lane on alone (`s_ff1` of EXEC, `v_cmpx_eq` with its `v_mbcnt`) holds the count of
/// the lanes on, turns every lane on (`s_or_saveexec_b32 -1`) and sums that one value over the
/// wave (`dpp8`, `row_mirror`, `v_permlanex16_b32`), then reads lane 0. Lanes 0 to 4 are off, so
/// the lane holding the count is not lane 0: every lane must take part in the sum as 0, and lane 0
/// reads 27. The title adds that to counter 20, the group count of `IntegrateIrradianceSH`.
#[test]
fn a_wave32_sum_of_one_lanes_count_over_the_whole_wave_reads_it_at_lane_0() {
    let words = [
        0x7D86_0085u32, // v_cmp_le_u32 vcc_lo, 5, v0
        0xBE8A_3C6A,    // s_and_saveexec_b32 s10, vcc_lo
        0xD765_0008,
        0x0201_00C1, // v_mbcnt_lo_u32_b32 v8, -1, 0
        0x7E0E_0280, // v_mov_b32 v7, 0
        0xBE84_037E, // s_mov_b32 s4, exec_lo
        0xBE86_137E, // s_ff1_i32_b32 s6, exec_lo
        0xBE85_037E, // s_mov_b32 s5, exec_lo
        0x7D24_1006, // v_cmpx_eq_i32 s6, v8
        skip_execz(19),
        0xBE84_0F04, // s_bcnt1_i32_b32 s4, s4
        0x7E0E_0204, // v_mov_b32 v7, s4
        0xBE86_3DC1, // s_or_saveexec_b32 s6, -1
        0xD501_0001,
        0x001A_0E80, // v_cndmask_b32_e64 v1, 0, v7, s6
        0x4A02_02E9,
        0xDE54_C101, // v_add_nc_u32_dpp v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
        0x4A02_02E9,
        0x9360_1201, // v_add_nc_u32_dpp v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
        0x4A02_02E9,
        0x0009_2401, // v_add_nc_u32_dpp v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
        0x4A02_02FA,
        0xFF09_4001, // v_add_nc_u32_dpp v1, v1, v1 row_mirror bound_ctrl:1
        0xD778_0002,
        0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x4A02_0302, // v_add_nc_u32 v1, v2, v1
        0xD760_0007,
        0x0201_0101, // v_readlane_b32 s7, v1, 0
        0xBEFE_0306, // s_mov_b32 exec_lo, s6
        0xBEFE_0305, // s_mov_b32 exec_lo, s5
        0x7E04_0207, // v_mov_b32 v2, s7
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run32(&words, 0);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..32).map(|i| if i < 5 { CANARY } else { 27 }).collect();
    assert_eq!(got, want);
}

/// The wave64 form of the title's prefix sums: an inclusive sum in each row of 16 lanes, then the
/// upper row of each half (`s_bitreplicate_b64_b32 exec, 0xff00ff00`) adds lane 15 of its half
/// through `v_permlanex16_b32`, then the upper half (`s_bfm_b64 exec, 32, 32`) adds lane 31. Lane
/// `i` stores the sum of `1..=i + 1`, across the two host waves of the console wave. Lane 31 is
/// read into `s10`: read into `s9`, it would overwrite the high dword of the saved EXEC, so the
/// restore would keep lanes 32-63 only where the sum (528) has a bit; that form is refused.
#[test]
fn a_wave64_prefix_sum_whose_rows_s_bitreplicate_and_s_bfm_select_runs() {
    let words = [
        0x4A08_0081u32, // v_add_nc_u32 v4, 1, v0
        0xBE88_25C1,    // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001,
        0x0022_0880, // v_cndmask_b32_e64 v1, 0, v4, s[8:9]
        0x4A02_02FA,
        0xFF01_1101, // v_add_nc_u32_dpp v1, v1, v1 row_shr:1
        0x4A02_02FA,
        0xFF01_1201, // v_add_nc_u32_dpp v1, v1, v1 row_shr:2
        0x4A02_02FA,
        0xFF01_1401, // v_add_nc_u32_dpp v1, v1, v1 row_shr:4
        0x4A02_02FA,
        0xFF01_1801, // v_add_nc_u32_dpp v1, v1, v1 row_shr:8
        0xBEFE_3BFF,
        0xFF00_FF00, // s_bitreplicate_b64_b32 exec, 0xff00ff00
        0xD778_0002,
        0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x4A02_0501, // v_add_nc_u32_e32 v1, v1, v2
        0x92FE_A0A0, // s_bfm_b64 exec, 32, 32
        0xD760_000A,
        0x0001_3F01, // v_readlane_b32 s10, v1, 31
        0x4A02_020A, // v_add_nc_u32_e32 v1, s10, v1
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x7E04_0301, // v_mov_b32 v2, v1
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    // Reading lane 31 into s9 overwrites the saved EXEC's high dword: the restore then keeps
    // only lanes 36 and 41 of the upper half on the console, a mask the host cannot follow, so
    // the translation is refused (translation only: runs without Metal too).
    let into_s9: Vec<u32> = words
        .iter()
        .map(|&w| match w {
            0xD760_000A => 0xD760_0009,
            0x4A02_020A => 0x4A02_0209,
            w => w,
        })
        .collect();
    assert!(try_translate_wave(&into_s9, 5, 0, 64, true, shaders::options()).is_err());
    let got = run_io(&words, 0, 64, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, (0..64u32).map(|i| (i + 1) * (i + 2) / 2).collect::<Vec<_>>());
}

/// `v_sub_nc_u32` and `v_add_nc_u32` with the clamp bit saturate as unsigned numbers (`usubsat`
/// and `uaddsat` in LLVM's AMDGPU backend): lane `i` stores `i - 5` clamped at 0, and
/// `0xfffffff0 + i` clamped at 0xffffffff. They were refused as "integer output modifiers".
#[test]
fn clamped_unsigned_sums_and_differences_saturate() {
    let program = |op: [u32; 2], v3: [u32; 2]| {
        vec![
            v3[0],
            v3[1], // v_mov_b32 v3, <constant>
            op[0],
            op[1], // v_sub_nc_u32 / v_add_nc_u32 v2, v0, v3 clamp
            V_LSHLREV_V1_2_V0,
            GLOBAL_STORE_V2_AT_V1[0],
            GLOBAL_STORE_V2_AT_V1[1],
            S_ENDPGM,
        ]
    };
    const V_NOP: u32 = 0x7E00_0000;
    let sub = program([0xD526_8002, 0x0002_0700], [0x7E06_0285, V_NOP]); // v3 = 5
    let got = run32(&sub, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, (0..32u32).map(|i| i.saturating_sub(5)).collect::<Vec<_>>());
    let add = program([0xD525_8002, 0x0002_0700], [0x7E06_02FF, 0xFFFF_FFF0]); // v3 = 0xfffffff0
    let got = run32(&add, 0);
    assert_eq!(got, (0..32u32).map(|i| 0xFFFF_FFF0u32.saturating_add(i)).collect::<Vec<_>>());
}

/// A whole-wave f16 sum of the title's shape (`v_add_f16` steps keeping the high half: row
/// butterflies, `v_permlanex16_b32` of lane 0, then lane 0 added into every lane), read at lane
/// 63, in groups of two console waves, so the fast path splits each into two host waves. Each
/// lane's term is `i & 3` as an f16 with 0x1234 in its high half. Lane 63 of each wave holds the
/// wave's total in its low half (96.0; 60.0 for the first wave with lanes 40 and up off before the
/// section, where the second has none on) and lane 63's high half (0x1234, or the identity's 0
/// when lane 63 is off). It was refused as "a 16-bit wave reduction across the host's waves".
#[test]
fn a_whole_wave_half_sum_reads_across_the_host_waves() {
    let section = [
        0x3608_0083u32, // v_and_b32 v4, 3, v0
        0x7E08_A104,    // v_cvt_f16_u16 v4, v4
        0x3808_08FF,
        0x1234_0000, // v_or_b32 v4, 0x12340000, v4
        0xBE96_25C1, // s_or_saveexec_b64 s[22:23], -1
        0xD501_000C,
        0x005A_0880, // v_cndmask_b32_e64 v12, 0, v4, s[22:23]
        0x6418_18FA,
        0xFF00_B10C, // v_add_f16_dpp v12, v12, v12 quad_perm:[1,0,3,2]
        0x6418_18FA,
        0xFF00_4E0C, // v_add_f16_dpp v12, v12, v12 quad_perm:[2,3,0,1]
        0x6418_18FA,
        0xFF01_410C, // v_add_f16_dpp v12, v12, v12 row_half_mirror
        0x6418_18FA,
        0xFF01_400C, // v_add_f16_dpp v12, v12, v12 row_mirror
        0xD778_000D,
        0x0201_010C, // v_permlanex16_b32 v13, v12, 0, 0
        0x6418_1B0C, // v_add_f16 v12, v12, v13
        0xD760_000D,
        0x0001_010C, // v_readlane_b32 s13, v12, 0
        0x6418_180D, // v_add_f16 v12, s13, v12
        0xBEFE_0416, // s_mov_b64 exec, s[22:23]
        0xD760_000D,
        0x0001_7F0C, // v_readlane_b32 s13, v12, 63
        0x7E04_020D, // v_mov_b32 v2, s13
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&section), None);
    let got = run_io(&section, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![0x1234_5600; 128], "96.0 under lane 63's high half, in each wave");
    let mut below_40 = LANES_BELOW_40.to_vec();
    below_40.extend(section);
    let got = run_io(&below_40, 0, 128, 0);
    let want: Vec<u32> = (0..128).map(|i| if i < 40 { 0x0000_5380 } else { CANARY }).collect();
    assert_eq!(got, want, "60.0, and lane 63 (off) holds the identity");
}

/// `v_cvt_pk_u16_u32` and `v_cvt_pk_i16_i32` saturate each source to 16 bits, src0 in the low
/// half and src1 in the high one. Lane `i` packs `i << 12` (from lane 16 past 0xffff) and
/// `0x10002 - i` (past 0xffff in lanes 0 to 2) unsigned; and `(i << 12) - 0x10000` (below -32768
/// in lanes 0 to 7, above 32767 from lane 24) and `0x10002 - i` signed. They were refused by name.
#[test]
fn integer_pairs_pack_to_16_bits_with_saturation() {
    let program = |signed: bool| {
        let mut w = vec![
            0x3406_008C, // v_lshlrev_b32 v3, 12, v0
            0x4C08_00FF,
            0x0001_0002, // v_sub_nc_u32 v4, 0x10002, v0
        ];
        if signed {
            w.extend([0x4A06_06FF, 0xFFFF_0000]); // v_add_nc_u32 v3, 0xffff0000, v3
        }
        w.extend([
            if signed { 0xD76B_0002 } else { 0xD76A_0002 },
            0x0002_0903, // v_cvt_pk_{u16_u32,i16_i32} v2, v3, v4
            V_LSHLREV_V1_2_V0,
            GLOBAL_STORE_V2_AT_V1[0],
            GLOBAL_STORE_V2_AT_V1[1],
            S_ENDPGM,
        ]);
        w
    };
    let got = run32(&program(false), 0);
    if got.is_empty() {
        return;
    }
    let u = |x: u32| x.min(0xFFFF);
    let want: Vec<u32> = (0..32u32).map(|i| u(i << 12) | u(0x10002 - i) << 16).collect();
    assert_eq!(got, want, "unsigned");
    let got = run32(&program(true), 0);
    let s = |x: i32| x.clamp(-32768, 32767) as u32 & 0xFFFF;
    let want: Vec<u32> =
        (0..32i32).map(|i| s((i << 12) - 0x10000) | s(0x10002 - i) << 16).collect();
    assert_eq!(got, want, "signed");
}
include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../baremetal-shader/tests/fixtures/predicated_gpu.rs"));
include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../baremetal-shader/tests/fixtures/synchronized_gpu.rs"));
include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../baremetal-shader/tests/fixtures/communicating_gpu.rs"));

#[test]
fn a_branch_on_a_first_lane_read_takes_the_whole_console_wave() {
    // `v_readfirstlane` of the lane number is console lane 0's (0) for all 64 lanes, so every
    // lane takes the branch and reads lane 40's address there. Were each host wave to read its own
    // first lane (0 and 32), the upper half would skip the branch: its lanes would keep -1, and the
    // lower half would wait for it at the lane read's exchange.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x7E04_02C1, // v_mov_b32 v2, -1
        0x7E0C_0500, // v_readfirstlane_b32 s6, v0
        0xBF06_8006, // s_cmp_eq_u32 s6, 0
        0xBF84_0003, // s_cbranch_scc0 3
        0xD760_0007,
        0x0001_5101, // v_readlane_b32 s7, v1, 40
        0x7E04_0207, // v_mov_b32 v2, s7
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![160; 64]);
}

// Groups of several console waves whose waves branch differently (#376), in lockstep's paired form
// (`BAREMETAL_PAIRED_WAVES=1`): one host wave per console wave, two console lanes a thread.

/// `v_cmp_gt_u32 vcc, 100, v0; s_and_saveexec_b64 s[4:5], vcc`: in a group of 128, console wave 0
/// stays whole and wave 1 keeps its lanes 0..35 (threads 64..99).
const THREADS_BELOW_100: [u32; 3] = [0x7D88_00FF, 100, 0xBE84_246A];

/// [`run_io`] of a wave64 group of `threads` with `lds` units of LDS, translated with lockstep for
/// groups of several console waves, `dwords` read back from `dst`.
fn run_group(words: &[u32], lds: u32, threads: u32, dwords: usize) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_io(words, 5, lds << 15, threads, several_waves());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, dwords)
}

/// The native host's options with lockstep's paired form for groups of several console waves.
fn several_waves() -> baremetal_shader::emit::Options {
    without_other_forms(baremetal_shader::emit::Options { paired_waves: true, ..shaders::options() })
}

/// Each wave of a group of two reads its own lane 35 behind `s_cbranch_execz`, with a different
/// EXEC in each wave: wave 0 whole, wave 1 only its lanes 0..35.
fn lane_read_with_a_different_exec_per_wave() -> Vec<u32> {
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF,
        0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
    ];
    w.extend(THREADS_BELOW_100);
    w.extend([
        skip_execz(5),
        0xD760_0006,
        0x0001_4703, // v_readlane_b32 s6, v3, 35
        0x7E04_0206, // v_mov_b32 v2, s6
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ]);
    w
}

/// Only wave 0 of a group of two enters the block (lanes 0..39) and counts its lanes above 5 there
/// with a ballot read as a number (34); wave 1 skips it whole.
fn ballot_in_a_block_one_wave_skips() -> Vec<u32> {
    let mut w = LANES_BELOW_40.to_vec();
    w.extend([
        skip_execz(6),
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        V_LSHLREV_V1_2_V0,
        0x7E04_0206, // v_mov_b32 v2, s6
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

#[test]
fn several_waves_branching_differently_are_refused_today() {
    let why = refusal_of(&lane_read_with_a_different_exec_per_wave(), 128).expect("refused");
    assert!(why.contains("between host waves"), "{why}");
}

#[test]
fn a_lane_read_in_a_group_of_two_waves_reads_each_waves_own_lane() {
    let got = run_group(&lane_read_with_a_different_exec_per_wave(), 0, 128, 128);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [1035; 64], "wave 0: its lane 35");
    assert_eq!(got[64..100], [1099; 36], "wave 1: its lane 35 (thread 99)");
    assert_eq!(got[100..], [CANARY; 28]);
}

/// A guard, not a gap: the fast path already takes a ballot whose block only skipping lanes leave
/// (`exchange_site`), so this must keep its output when lockstep takes groups of several waves.
#[test]
fn a_ballot_in_a_block_one_wave_of_the_group_skips_counts_only_its_wave() {
    let got = run_group(&ballot_in_a_block_one_wave_skips(), 0, 128, 128);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [34; 40]);
    assert_eq!(got[40..], [CANARY; 88]);
}

/// [`lane_read_with_a_different_exec_per_wave`] in a group of four waves: threads below 200, so
/// waves 0 to 2 whole and wave 3 only its lanes 0..7. Each reads its own lane 35, which in wave 3
/// is off (a lane read ignores EXEC).
fn lane_read_in_four_waves() -> Vec<u32> {
    let mut w = lane_read_with_a_different_exec_per_wave();
    w.splice(3..5, [0x7D88_00FF, 200]); // v_cmp_gt_u32 vcc, 200, v0
    w
}

#[test]
fn a_lane_read_in_a_group_of_four_waves_reads_each_waves_own_lane() {
    assert!(refusal_of(&lane_read_in_four_waves(), 256).is_some(), "refused on the fast path");
    let got = run_group(&lane_read_in_four_waves(), 0, 256, 256);
    if got.is_empty() {
        return;
    }
    for wave in 0..3 {
        let at = wave * 64;
        assert_eq!(got[at..at + 64], [1035 + at as u32; 64], "wave {wave}");
    }
    assert_eq!(got[192..200], [1227; 8], "wave 3: its lane 35 (thread 227, off)");
    assert_eq!(got[200..], [CANARY; 56]);
}

/// What the fast path refuses `words` for in a wave64 group of `threads`.
fn refusal_of(words: &[u32], threads: u32) -> Option<String> {
    refusal_with_lds(words, 0, threads)
}

/// [`refusal_of`] with `lds` units of LDS allocated.
fn refusal_with_lds(words: &[u32], lds: u32, threads: u32) -> Option<String> {
    try_translate_wave(words, 5, lds << 15, threads, true, without_other_forms(fast_path()))
        .err()
        .map(|e| e.to_string())
}

/// The native host's options without lockstep's paired retry, for the refusals of the paths before
/// it (the host retries with it by default, `shaders::paired_waves`).
fn fast_path() -> baremetal_shader::emit::Options {
    baremetal_shader::emit::Options { paired_waves: false, ..shaders::options() }
}

/// `options` with the other forms for groups of several console waves off (if-conversion,
/// synchronized loops, communicating waves), which take some of these programs first: the
/// paired form is then what runs them.
fn without_other_forms(options: baremetal_shader::emit::Options) -> baremetal_shader::emit::Options {
    baremetal_shader::emit::Options { no_if_convert: true, no_sync_loops: true, no_comm_waves: true, ..options }
}

/// `ds_append` in a block each wave of a group of two enters differently (threads below 100): each
/// lane stores the counter's value before its wave's add plus its rank among its wave's lanes
/// (`v_mbcnt`), so the 100 lanes take slots 0..99 once each, a wave's lanes in order.
#[test]
fn ds_append_in_a_block_each_wave_enters_differently_gives_each_lane_its_own_slot() {
    let mut w = vec![
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD834_0000,
        0x0000_0505, // ds_write_b32 v5, v5: the counter at 0 is 0
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0xBEFC_0380, // s_mov_b32 m0, 0
        V_LSHLREV_V1_2_V0,
    ];
    w.extend(THREADS_BELOW_100);
    w.extend([
        skip_execz(10),
        0xD8F8_0000,
        0x0200_0000, // ds_append v2
        S_WAITCNT_LGKM,
        0xD765_0004,
        0x0001_007E, // v_mbcnt_lo_u32_b32 v4, exec_lo, 0
        0xD766_0004,
        0x0002_087F, // v_mbcnt_hi_u32_b32 v4, exec_hi, v4
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ]);
    let got = run_group(&w, 1, 128, 128);
    if got.is_empty() {
        return;
    }
    // Either wave may append first.
    let (a, b) = (got[0], got[64]);
    assert!((a, b) == (0, 64) || (a, b) == (36, 0), "wave bases {a} {b}");
    assert_eq!(got[..64], (a..a + 64).collect::<Vec<_>>(), "wave 0");
    assert_eq!(got[64..100], (b..b + 36).collect::<Vec<_>>(), "wave 1");
    assert_eq!(got[100..], [CANARY; 28]);
}

#[test]
fn a_per_lane_loop_sharing_lds_in_each_wave_of_a_group_runs_each_waves_trips() {
    // The single-wave loop above (lane i adds what lane `i ^ 32` last wrote to LDS) in a group of
    // two waves whose trip counts differ: `(i & 1) + (i >> 6)`, so wave 0 loops at most once and
    // wave 1 twice. Each wave runs its own trips; neither waits for the other.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x3A06_02FF,
        0x0000_0080, // v_xor_b32 v3, 0x80, v1: lane i ^ 32's slot
        0x2C0C_0086, // v_lshrrev_b32 v6, 6, v0
        0x3608_0081, // v_and_b32 v4, 1, v0
        0x4A08_0D04, // v_add_nc_u32 v4, v4, v6
        0x7E0A_0300, // v_mov_b32 v5, v0
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7D8A_0880, // loop: v_cmp_ne_u32 vcc, 0, v4
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        skip_execz(8),
        DS_READ_V2_AT_V3[0],
        DS_READ_V2_AT_V3[1],
        S_WAITCNT_LGKM,
        0x4A0A_0505, // v_add_nc_u32 v5, v5, v2
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0xBF82_FFF5, // s_branch loop
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xDC70_8000,
        0x0002_0501, // global_store_dword v1, v5, s[2:3]
        S_ENDPGM,
    ];
    let why = refusal_with_lds(&w, 1, 128).expect("refused on the fast path");
    assert!(why.contains("LDS shared in a wave the host splits"), "{why}");
    let got = run_group(&w, 1, 128, 128);
    if got.is_empty() {
        return;
    }
    let trips = |i: usize| (i & 1) + (i >> 6);
    let (mut acc, mut lds): (Vec<u32>, Vec<u32>) = ((0..128).collect(), (0..128).collect());
    for trip in 0..2 {
        let on: Vec<usize> = (0..128).filter(|&i| trips(i) > trip).collect();
        let read: Vec<u32> = on.iter().map(|&i| lds[i ^ 32]).collect();
        for (&i, r) in on.iter().zip(read) {
            acc[i] += r;
            lds[i] = acc[i];
        }
    }
    assert_eq!(got, acc);
}

/// A group of four console waves that shares LDS across a title barrier, then reads its first
/// lane behind an EXEC branch (threads below 200: waves 0 to 2 whole, wave 3 its lanes 0..7). Lane
/// `i` stores what lane `i ^ 32` wrote plus what its wave's first lane read: `(i ^ 32) + 64w + 32`.
fn first_lane_after_lds_in_four_waves() -> Vec<u32> {
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x3A06_02FF,
        0x0000_0080, // v_xor_b32 v3, 0x80, v1: lane i ^ 32's slot
        DS_WRITE_V0_AT_V1[0],
        DS_WRITE_V0_AT_V1[1],
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x7D88_00FF,
        200, // v_cmp_gt_u32 vcc, 200, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(7),
        DS_READ_V2_AT_V3[0],
        DS_READ_V2_AT_V3[1],
        S_WAITCNT_LGKM,
        0x7E0C_0502, // v_readfirstlane_b32 s6, v2
        0x4A04_0406, // v_add_nc_u32 v2, s6, v2
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.extend([0x88FE_047E, S_ENDPGM]); // s_or_b64 exec, exec, s[4:5]
    w
}

/// The communicating schedule and lockstep's paired form both take
/// [`first_lane_after_lds_in_four_waves`]. The host takes the paired form (`emit::paired_first`):
/// the schedule makes each first-lane read a group rendezvous, which made a world reduction of
/// this shape cost 10.86 ms a dispatch (#334). The values are the console's either way.
#[test]
fn a_group_sharing_lds_takes_the_paired_form_before_the_communicating_schedule() {
    let w = first_lane_after_lds_in_four_waves();
    let lds = 2 << 15; // 1 KiB: a word for each of the 256 lanes
    let schedule = baremetal_shader::emit::Options { paired_waves: false, ..shaders::options() };
    let scheduled = try_translate_wave(&w, 5, lds, 256, true, schedule).expect("the communicating schedule takes it");
    let host = translate_io(&w, 5, lds, 256, shaders::options());
    let paired = translate_io(&w, 5, lds, 256, several_waves());
    assert_ne!(scheduled.dxil, paired.dxil, "two different forms");
    assert!(host.dxil == paired.dxil, "the host takes the paired form, not the communicating schedule");
    let want: Vec<u32> = (0..256u32)
        .map(|i| if i < 200 { (i ^ 32) + i / 64 * 64 + 32 } else { CANARY })
        .collect();
    let got = run_io(&w, lds, 256, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, want, "the host's form");
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &scheduled, &[0, 0, c, d, 0], false);
    assert_eq!(f.get(DST, 256), want, "the communicating schedule");
}

/// [`first_lane_after_lds_in_four_waves`] with an atomic before its store: a program with an
/// atomic keeps the communicating schedule (`emit::paired_first`), whose atomics the Metal tests
/// cover in groups of several waves. Both forms take each program, so the choice is the gate's.
#[test]
fn a_group_sharing_lds_with_an_atomic_keeps_the_communicating_schedule() {
    let atomics: [(&str, [u32; 4]); 2] = [
        // s_mov_b32 m0, 0; ds_append v4
        ("ds_append", [0xBEFC_0380, 0xD8F8_0000, 0x0400_0000, S_WAITCNT_LGKM]),
        // ds_add_u32 v1, v0 (an LDS atomic whose name says nothing of it); s_nop 0
        ("ds_add_u32", [0xD800_0000, 0x0000_0001, S_WAITCNT_LGKM, 0xBF80_0000]),
    ];
    for (name, words) in atomics {
        let mut w = first_lane_after_lds_in_four_waves();
        let store = w.len() - 4;
        w.splice(store..store, words);
        let skip = w.iter().position(|&x| x == skip_execz(7)).expect("the EXEC branch");
        w[skip] = skip_execz(11);
        let lds = 2 << 15;
        let schedule = baremetal_shader::emit::Options { paired_waves: false, ..shaders::options() };
        let scheduled = try_translate_wave(&w, 5, lds, 256, true, schedule).expect("the communicating schedule takes it");
        let paired = translate_io(&w, 5, lds, 256, several_waves());
        assert!(scheduled.dxil != paired.dxil, "{name}: two different forms");
        let host = translate_io(&w, 5, lds, 256, shaders::options());
        assert!(host.dxil == scheduled.dxil, "{name}: the host keeps the communicating schedule");
    }
}

#[test]
fn paired_lanes_of_one_thread_read_each_others_lds_after_one_lane_loops() {
    // Two console lanes of each host thread (`i` and `i ^ 32`) read each other's LDS word inside a
    // divergent block after the lower half (`(i & 32) == 0`) runs a 256-trip delay loop and the
    // upper half runs 0 trips. Were the fast path to emit four independent 32-lane host waves
    // instead of the paired form, the upper host waves would reach `ds_read_b32` while the lower
    // ones were still spinning in the delay loop and read 0 instead of `1000 + (i ^ 32)`.
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x3A06_02FF,
        0x0000_0080, // v_xor_b32 v3, 0x80, v1: lane i ^ 32's slot
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x2C08_0085, // v_lshrrev_b32 v4, 5, v0
        0x3608_0881, // v_and_b32 v4, 1, v4
        0x3A08_0881, // v_xor_b32 v4, 1, v4: 1 in lower lanes, 0 in upper lanes
        0x3408_0888, // v_lshlrev_b32 v4, 8, v4: 256 trips in lower lanes, 0 in upper
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7D8A_0880, // delay: v_cmp_ne_u32 vcc, 0, v4
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        skip_execz(2),
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0xBF82_FFFB, // s_branch delay
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x4A0A_00FF,
        0x0000_03E8, // v_add_nc_u32 v5, 1000, v0
    ];
    w.extend(THREADS_BELOW_100);
    w.extend([
        skip_execz(8),
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        S_WAITCNT_LGKM,
        DS_READ_V2_AT_V3[0],
        DS_READ_V2_AT_V3[1],
        S_WAITCNT_LGKM,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ]);
    let why = refusal_with_lds(&w, 1, 128).expect("refused on the fast path");
    assert!(why.contains("LDS shared in a wave the host splits"), "{why}");
    let got = run_group(&w, 1, 128, 128);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..32], (1032..1064).collect::<Vec<_>>(), "wave 0 lower reads upper");
    assert_eq!(got[32..64], (1000..1032).collect::<Vec<_>>(), "wave 0 upper reads lower");
    assert_eq!(got[64..68], (1096..1100).collect::<Vec<_>>(), "wave 1 lanes 64..67 read 96..99");
    assert_eq!(got[68..96], [0; 28], "wave 1 lanes 68..95 read off partners 100..127");
    assert_eq!(got[96..100], (1064..1068).collect::<Vec<_>>(), "wave 1 lanes 96..99 read 64..67");
    assert_eq!(got[100..], [CANARY; 28]);
}

#[test]
fn a_whole_wave_prefix_sum_behind_a_branch_each_wave_takes_differently() {
    // The single-wave prefix sum above, in a group of two waves, behind threads below 100: wave 0
    // sums all its lanes, wave 1 its lanes 0..35 (threads 64..99; the others give 0).
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x7D88_00FF,
        100, // v_cmp_gt_u32 vcc, 100, v0
        LANES_BELOW_40[1],
        skip_execz(23),
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0003,
        0x0022_0080, // v_cndmask_b32_e64 v3, 0, v0, s[8:9]
    ];
    for shr in [0xFF09_1103, 0xFF09_1203, 0xFF09_1403, 0xFF09_1803] {
        w.extend([0x4A06_06FA, shr]); // v_add_nc_u32_dpp v3, v3, v3 row_shr:1, 2, 4, 8
    }
    w.extend([
        0xD778_0002,
        0x0305_8303, // v_permlanex16_b32 v2, v3, -1, -1
        0x4A06_06FA,
        0xAF00_E402, // v_add_nc_u32_dpp v3, v2, v3 row_mask:0xa
        0xD760_000A,
        0x0201_3F03, // v_readlane_b32 s10, v3, 31
        0x7E04_020A, // v_mov_b32 v2, s10
        0x4A06_06FA,
        0xCF00_E402, // v_add_nc_u32_dpp v3, v2, v3 row_mask:0xc
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xDC70_8000,
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ]);
    let got = run_group(&w, 0, 128, 128);
    if got.is_empty() {
        return;
    }
    let want0: Vec<u32> = (0..64).map(|l| l * (l + 1) / 2).collect();
    let want1: Vec<u32> = (0..36).map(|l| (l + 1) * 64 + l * (l + 1) / 2).collect();
    assert_eq!(got[..64], want0);
    assert_eq!(got[64..100], want1);
    assert_eq!(got[100..], [CANARY; 28]);
}

#[test]
fn a_title_barrier_in_a_loop_the_waves_of_a_group_run_differently_is_refused() {
    // The per-wave loop above with an `s_barrier` in its body: wave 0 reaches it once at most,
    // wave 1 twice, so a group barrier there would wait for a wave that left the loop. The fast
    // path refuses the lane read in the loop, and lockstep must not take it either.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x3A06_02FF,
        0x0000_0080, // v_xor_b32 v3, 0x80, v1
        0x2C0C_0086, // v_lshrrev_b32 v6, 6, v0
        0x3608_0081, // v_and_b32 v4, 1, v0
        0x4A08_0D04, // v_add_nc_u32 v4, v4, v6
        0x7E0A_0300, // v_mov_b32 v5, v0
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7D8A_0880, // loop: v_cmp_ne_u32 vcc, 0, v4
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        skip_execz(11),
        0xBF8A_0000, // s_barrier
        0xD760_0006,
        0x0001_4703, // v_readlane_b32 s6, v3, 35: an exchange in the loop
        DS_READ_V2_AT_V3[0],
        DS_READ_V2_AT_V3[1],
        S_WAITCNT_LGKM,
        0x4A0A_0505, // v_add_nc_u32 v5, v5, v2
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0xBF82_FFF2, // s_branch loop
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xDC70_8000,
        0x0002_0501, // global_store_dword v1, v5, s[2:3]
        S_ENDPGM,
    ];
    let fast = try_translate_wave(&w, 5, 1 << 15, 128, true, shaders::options()).err();
    assert!(fast.is_some(), "refused on the fast path");
    let why = try_translate_wave(&w, 5, 1 << 15, 128, true, several_waves())
        .err()
        .map(|e| e.to_string())
        .expect("refused");
    // The unpaired lockstep fallback (#775) gets past the uneven barrier; the group's lane-mask
    // join is what refuses now.
    assert!(why.contains("lane-mask join of an untracked mask"), "{why}");
}

#[test]
fn a_whole_wave_prefix_sum_behind_a_branch_on_a_mask_anded_with_exec_in_four_waves() {
    // The shape of `eee76bf6` (#258): `s_and_b64 s[16:17], vcc, exec` and a branch on its SCC, so a
    // console wave enters with every lane when any of its lanes is in the mask, and a whole-wave
    // section there needs all 64. Threads below 100 of a group of four: wave 0 has all its lanes in
    // the mask, wave 1 its lanes 0..35, waves 2 and 3 none (they skip). Each wave sums its masked
    // lanes' flat ids as a prefix over the whole wave, lanes outside the mask giving 0.
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x7D88_00FF,
        100,         // v_cmp_gt_u32 vcc, 100, v0
        0x8790_7E6A, // s_and_b64 s[16:17], vcc, exec
        0xBF84_0017, // s_cbranch_scc0 23
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0003,
        0x0042_0080, // v_cndmask_b32_e64 v3, 0, v0, s[16:17]
    ];
    for shr in [0xFF09_1103, 0xFF09_1203, 0xFF09_1403, 0xFF09_1803] {
        w.extend([0x4A06_06FA, shr]); // v_add_nc_u32_dpp v3, v3, v3 row_shr:1, 2, 4, 8
    }
    w.extend([
        0xD778_0002,
        0x0305_8303, // v_permlanex16_b32 v2, v3, -1, -1
        0x4A06_06FA,
        0xAF00_E402, // v_add_nc_u32_dpp v3, v2, v3 row_mask:0xa
        0xD760_000A,
        0x0201_3F03, // v_readlane_b32 s10, v3, 31
        0x7E04_020A, // v_mov_b32 v2, s10
        0x4A06_06FA,
        0xCF00_E402, // v_add_nc_u32_dpp v3, v2, v3 row_mask:0xc
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xDC70_8000,
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
        S_ENDPGM,
    ]);
    assert!(refusal_of(&w, 256).is_some(), "refused on the fast path");
    let got = run_group(&w, 0, 256, 256);
    if got.is_empty() {
        return;
    }
    let prefix = |base: u32, on: u32| -> Vec<u32> {
        (0..64u32).map(|l| (0..=l).filter(|&j| j < on).map(|j| base + j).sum()).collect()
    };
    assert_eq!(got[..64], prefix(0, 64), "wave 0");
    assert_eq!(got[64..128], prefix(64, 36), "wave 1");
    assert_eq!(got[128..], [CANARY; 128], "waves 2 and 3 skip");
}


/// A per-wave loop of 16 or 17 trips (by console wave), each reading lane 35: across the two host
/// waves of a console wave in a group of one (two group barriers a trip), within one host wave in
/// the paired form (assembled with llvm-mc; branch distances filled in).
const STRESS: [u32; 20] = [
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x4A06_00FF,
    0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
    0x2C0C_0086, // v_lshrrev_b32 v6, 6, v0
    0x360C_0C81, // v_and_b32 v6, 1, v6
    0x4A08_0C90, // v_add_nc_u32 v4, 16, v6
    0x7E0A_0280, // v_mov_b32 v5, 0
    0xBE86_047E, // s_mov_b64 s[6:7], exec
    0x7D8A_0880, // loop: v_cmp_ne_u32 vcc, 0, v4
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF88_0005, // s_cbranch_execz end
    0xD760_0008,
    0x0201_4703, // v_readlane_b32 s8, v3, 35
    0x4A0A_0A08, // v_add_nc_u32 v5, s8, v5
    0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
    0xBF82_FFF8, // s_branch loop
    0xBEFE_0406, // end: s_mov_b64 exec, s[6:7]
    0xDC70_8000,
    0x0002_0501, // global_store_dword v1, v5, s[2:3]
    S_ENDPGM,
];

/// The GPU time of `groups` groups of `threads` running [`STRESS`], and what they stored.
fn stress(threads: u32, groups: u32) -> Option<(std::time::Duration, Vec<u32>)> {
    let mut t = title()?;
    let f = Fixture::new(&t);
    let cs = translate_io(&STRESS, 5, 0, threads, several_waves());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "stress") else { panic!("not made: {:?}", t.shaders) };
    let [c, d] = halves(VA_A + 0x4_0000);
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[0, 0, c, d, 0]);
    l.dispatch(groups, 1, 1).unwrap();
    let start = std::time::Instant::now();
    super::run(&t.host, &[&l]);
    let took = start.elapsed();
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    Some((took, f.get(DST, threads as usize)))
}

/// The paired form at the scale of a world dispatch, where a barrier of two host waves waited for by
/// spinning (#438) hung the GPU: the same loop of lane reads in 16,384 groups of one console wave
/// and in 4,096 groups of four (paired), the same threads in all. Both must be right, and the
/// paired form no slower than four times the other (it ran 5.5 ms against 5.1 here; the spinning
/// barrier took 518 ms and stored wrong values).
///
/// The times are GPU wall-clock, so other GPU work on the machine can inflate either one (#148: 93 ms
/// against 16.7 ms in a full run). A busy GPU slows a try by a random amount, a waiting barrier slows
/// every try by about 100 times. So the ratio is checked on up to `TRIES` tries and the test passes
/// on the first try that holds it; the values are checked on every try.
#[test]
fn paired_lanes_at_the_scale_of_a_world_dispatch() {
    const TRIES: usize = 5;
    // Each lane adds its wave's lane 35 (1000 + 64w + 35) once a trip: 16 trips, 17 in odd waves.
    let want = |w: u32| (1035 + 64 * w) * (16 + (w & 1));
    let mut times = Vec::new();
    for _ in 0..TRIES {
        let Some((one, got1)) = stress(64, 16_384) else { return };
        let (four, got4) = stress(256, 4_096).unwrap();
        eprintln!("one console wave a group: {one:?}; four a group (paired form): {four:?}");
        assert!(got1.iter().all(|&v| v == want(0)), "one wave: {:?}", &got1[..4]);
        for w in 0..4 {
            let at = (w * 64) as usize;
            assert!(got4[at..at + 64].iter().all(|&v| v == want(w)), "wave {w}: {:?}", &got4[at..at + 4]);
        }
        if four < one * 4 {
            return;
        }
        times.push((four, one));
    }
    panic!("the paired form waits on nothing: (paired, one) in {TRIES} tries: {times:?}");
}

/// Waves 2 and 3 of a group of four end before a title barrier (an early exit, as the tiled
/// lighting's waves with no lane on screen), while the threads below 100 (wave 0 whole, wave 1 its
/// lanes 0..35) meet at it, each reads the LDS word thread 99 - t wrote (across the two waves), then
/// its wave's lane 35 (`v_readlane_b32` under wave 1's partial EXEC, which the fast path refuses).
/// In the paired form a console wave is one host wave, so two host waves of each group end and the
/// other two wait at the group barrier: `lockstep::group_blocks`' guess that Metal's barrier does
/// not wait for a simdgroup that ended, at the scale of a world dispatch (the tiled lighting ran
/// 754,883 such groups in one run). A wrong guess hangs the GPU here, not in the game.
/// (llvm-mc's encodings for gfx1030, wave64.)
const EARLY_EXIT_BEFORE_BARRIER: [u32; 21] = [
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x7D88_00FF,
    0x0000_0064, // v_cmp_gt_u32 vcc, 100, v0
    0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
    skip_execz(15), // waves 2 and 3: to the end
    0xD834_0000,
    0x0000_0001, // ds_write_b32 v1, v0
    S_WAITCNT_LGKM,
    0xBF8A_0000, // s_barrier
    0x4C06_00FF,
    0x0000_0063, // v_sub_nc_u32 v3, 99, v0
    0x3406_0682, // v_lshlrev_b32 v3, 2, v3
    0xD8D8_0000,
    0x0200_0003, // ds_read_b32 v2, v3
    S_WAITCNT_LGKM,
    0xD760_0006,
    0x0001_4702, // v_readlane_b32 s6, v2, 35
    0x4A04_0406, // v_add_nc_u32 v2, s6, v2
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    S_ENDPGM,
];

#[test]
fn waves_that_end_before_a_barrier_leave_the_others_at_it_in_the_paired_form_at_world_scale() {
    let w = &EARLY_EXIT_BEFORE_BARRIER;
    assert!(refusal_of(w, 256).is_some(), "refused on the fast path");
    // Thread t below 100 stores 99 - t plus its wave's lane 35 of that: 64 in wave 0, 0 in wave 1
    // (thread 99). The rest store nothing.
    let want: Vec<u32> = (0..256u32)
        .map(|t| match t {
            0..64 => 99 - t + 64,
            64..100 => 99 - t,
            _ => CANARY,
        })
        .collect();
    for groups in [1u32, 4_096] {
        let Some(mut t) = title() else { return };
        let f = Fixture::new(&t);
        let cs = translate_io(w, 5, 1 << 15, 256, several_waves());
        let Pipe::Compute(pso) = t.compute_pipe(&cs, "early exit") else { panic!("not made: {:?}", t.shaders) };
        let [c, d] = halves(VA_A + 0x4_0000);
        let mut l = NativeList::default();
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[0, 0, c, d, 0]);
        l.dispatch(groups, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        assert_eq!(f.get(DST, 256), want, "{groups} groups");
    }
}

/// The paired form by group count (a measurement): groups of four console waves, more and more of
/// them, timed, and whether every wave stored the right sums. The spinning barrier of #438 was
/// right up to 64 groups and hung the GPU at 128.
#[test]
#[ignore = "measurement"]
fn paired_lanes_by_group_count() {
    let want = |w: u32| (1035 + 64 * w) * (16 + (w & 1));
    for groups in [1u32, 8, 32, 64, 128, 256, 512, 1024] {
        let Some((took, got)) = stress(256, groups) else { return };
        let right = (0..4).all(|w| got[(w * 64) as usize..][..64].iter().all(|&v| v == want(w)));
        eprintln!("groups {groups:5}: {took:?} right={right}");
    }
}

// The two vote shapes #527 names in the screen-lighting computes (groups of 128 or 256 threads): a
// vote over the whole console wave used as a branch. Threads below 100 of a group of four: wave 0
// has all 64 lanes in the vote, wave 1 its lanes 0..35, waves 2 and 3 none, so the halves of
// wave 1 vote differently (32 and 4) and only the whole wave's count is right.

/// Shape (a), under an EXEC skip (threads below 200 enter; wave 3 only its lanes 0..7):
/// `v_cmp_gt_u32 vcc, 100, v0; s_bcnt1_i32_b64 s6, vcc; s_cbranch_scc0 end`; store s6.
fn lane_count_of_vcc_branched_on_by_scc() -> Vec<u32> {
    vec![
        V_LSHLREV_V1_2_V0,
        0x7D88_00FF,
        200,         // v_cmp_gt_u32 vcc, 200, v0
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        skip_execz(7),
        0x7D88_00FF,
        100,         // v_cmp_gt_u32 vcc, 100, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0xBF84_0003, // s_cbranch_scc0 end
        0x7E04_0206, // v_mov_b32 v2, s6
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x88FE_087E, // end: s_or_b64 exec, exec, s[8:9]
        S_ENDPGM,
    ]
}

/// Shape (b), under an EXEC skip, as in the lighting computes: threads below 200 enter (wave 3
/// only its lanes 0..7), then `s_and_b64 vcc, exec, s[4:5]; s_cbranch_vccz` on the threads below
/// 100, and each wave that has a lane there reads its own lane 35 (in wave 1 outside the mask; the
/// read ignores EXEC).
fn mask_anded_with_exec_branched_on_by_vccz() -> Vec<u32> {
    vec![
        V_LSHLREV_V1_2_V0,
        0x7D88_00FF,
        200,         // v_cmp_gt_u32 vcc, 200, v0
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        skip_execz(10),
        0x7D88_00FF,
        100,         // v_cmp_gt_u32 vcc, 100, v0
        0xBE84_046A, // s_mov_b64 s[4:5], vcc
        0x87EA_047E, // s_and_b64 vcc, exec, s[4:5]
        0xBF86_0005, // s_cbranch_vccz end
        0xD760_0006,
        0x0201_4700, // v_readlane_b32 s6, v0, 35
        0x7E04_0206, // v_mov_b32 v2, s6
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x88FE_087E, // end: s_or_b64 exec, exec, s[8:9]
        S_ENDPGM,
    ]
}

/// What [`lane_count_of_vcc_branched_on_by_scc`] stores in a group of `threads` (128 or 256).
fn check_lane_count(got: &[u32], threads: usize) {
    assert_eq!(got[..64], [64; 64], "wave 0");
    assert_eq!(got[64..128], [36; 64], "wave 1: both halves see 36, not 32 and 4");
    assert_eq!(got[128..threads], vec![CANARY; threads - 128], "waves 2 and 3 have no lane in the vote and skip");
}

/// What [`mask_anded_with_exec_branched_on_by_vccz`] stores in a group of `threads` (128 or 256).
fn check_mask_anded(got: &[u32], threads: usize) {
    assert_eq!(got[..64], [35; 64], "wave 0: its lane 35");
    assert_eq!(got[64..128], [99; 64], "wave 1: its lane 35 (thread 99)");
    assert_eq!(got[128..threads], vec![CANARY; threads - 128], "waves 2 and 3 skip");
}

#[test]
fn a_lane_count_of_vcc_under_an_exec_skip_branched_on_by_scc_counts_each_console_wave_whole() {
    let w = lane_count_of_vcc_branched_on_by_scc();
    let why = refusal_of(&w, 256).expect("refused on the fast path");
    assert!(why.contains("between host waves"), "{why}");
    let got = run_group(&w, 0, 256, 256);
    if got.is_empty() {
        return;
    }
    check_lane_count(&got, 256);
}

#[test]
fn a_mask_anded_with_exec_into_vcc_under_an_exec_skip_skips_only_waves_without_a_lane() {
    let w = mask_anded_with_exec_branched_on_by_vccz();
    let why = refusal_of(&w, 256).expect("refused on the fast path");
    assert!(why.contains("between host waves"), "{why}");
    let got = run_group(&w, 0, 256, 256);
    if got.is_empty() {
        return;
    }
    check_mask_anded(&got, 256);
}

// The same two vote shapes on the native host's default path (#2): the paired form off, so what
// takes them after the fast path's refusal is if-conversion (`emit/lower/predicate.rs`). These
// pin the values on Metal and that a world-scale dispatch of them does not hang the GPU.

/// The native host's options as they are by default, whatever the environment: the paired form off,
/// if-conversion, synchronized loops and communicating waves on.
fn default_forms() -> baremetal_shader::emit::Options {
    baremetal_shader::emit::Options {
        paired_waves: false,
        no_if_convert: false,
        no_sync_loops: false,
        no_comm_waves: false,
        ..shaders::options()
    }
}

/// `words` in `groups` wave64 groups of `threads` on the default path, timed; the first group's
/// `threads` dwords read back (every group stores the same values to the same place). `None`
/// without a Metal device or converter.
fn run_default(words: &[u32], threads: u32, groups: u32) -> Option<(std::time::Duration, Vec<u32>)> {
    run_default_with(words, 0, threads, groups)
}

/// [`run_default`] with `rsrc2`'s LDS field and the rest of it.
fn run_default_with(
    words: &[u32],
    rsrc2: u32,
    threads: u32,
    groups: u32,
) -> Option<(std::time::Duration, Vec<u32>)> {
    let mut t = title()?;
    let f = Fixture::new(&t);
    let cs = try_translate_wave(words, 5, rsrc2, threads, true, default_forms())
        .unwrap_or_else(|e| panic!("the default path refuses it: {e}"));
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "vote") else { panic!("not made: {:?}", t.shaders) };
    let [c, d] = halves(VA_A + 0x4_0000);
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[0, 0, c, d, 0]);
    l.dispatch(groups, 1, 1).unwrap();
    let start = std::time::Instant::now();
    super::run(&t.host, &[&l]);
    let took = start.elapsed();
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    Some((took, f.get(DST, threads as usize)))
}

/// Shape (a) where one console wave's lanes are all in its upper host half: threads 96 and up
/// enter (wave 0 none, wave 1 its lanes 32..63, waves 2 and 3 whole), then the lanes below 100
/// vote (wave 1: lanes 32..35, a count of 4, of which its lower half sees none). Taken, wave 1
/// reads lane 3 of `v3 = 1000 + v0` (in its lower half, off) and stores count + 1067. A per-half
/// vote would skip the branch in the lower half, and the read crosses the halves inside it.
fn lane_count_with_an_empty_lower_half() -> Vec<u32> {
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF,
        1000,        // v_add_nc_u32 v3, 1000, v0
        0x7D82_00FF,
        95,          // v_cmp_lt_u32 vcc, 95, v0
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        skip_execz(10),
        0x7D88_00FF,
        100,         // v_cmp_gt_u32 vcc, 100, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0xBF84_0006, // s_cbranch_scc0 end
        0xD760_0007,
        0x0001_0703, // v_readlane_b32 s7, v3, 3
        0x7E04_0206, // v_mov_b32 v2, s6
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.extend([0x88FE_087E, S_ENDPGM]); // end: s_or_b64 exec, exec, s[8:9]
    w
}

/// Shape (b) with the same EXEC as [`lane_count_with_an_empty_lower_half`]: `s_and_b64 vcc, exec,
/// s[4:5]; s_cbranch_vccz` on the lanes below 100, taken only by wave 1 (its lanes 32..35), which
/// reads lane 3 of `v3` (1067) from its lower half.
fn mask_anded_with_an_empty_lower_half() -> Vec<u32> {
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF,
        1000,        // v_add_nc_u32 v3, 1000, v0
        0x7D82_00FF,
        95,          // v_cmp_lt_u32 vcc, 95, v0
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        skip_execz(10),
        0x7D88_00FF,
        100,         // v_cmp_gt_u32 vcc, 100, v0
        0xBE84_046A, // s_mov_b64 s[4:5], vcc
        0x87EA_047E, // s_and_b64 vcc, exec, s[4:5]
        0xBF86_0005, // s_cbranch_vccz end
        0xD760_0006,
        0x0001_0703, // v_readlane_b32 s6, v3, 3
        0x7E04_0206, // v_mov_b32 v2, s6
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.extend([0x88FE_087E, S_ENDPGM]); // end: s_or_b64 exec, exec, s[8:9]
    w
}

/// What the two shapes with an empty lower half store: only wave 1's upper half (threads 96..127).
fn check_upper_half_only(got: &[u32], threads: usize, want: u32) {
    assert_eq!(got[..96], [CANARY; 96], "wave 0 and wave 1's lower half have no lane");
    assert_eq!(got[96..128], [want; 32], "wave 1's upper half: the whole wave's vote and lane 3");
    assert_eq!(got[128..threads], vec![CANARY; threads - 128], "waves 2 and 3 vote nothing and skip");
}

#[test]
fn the_vote_shapes_are_refused_on_the_fast_path_and_translated_by_default() {
    for (name, w) in [
        ("count", lane_count_of_vcc_branched_on_by_scc()),
        ("and-exec", mask_anded_with_exec_branched_on_by_vccz()),
        ("count, empty half", lane_count_with_an_empty_lower_half()),
        ("and-exec, empty half", mask_anded_with_an_empty_lower_half()),
    ] {
        for threads in [128, 256] {
            let why = refusal_of(&w, threads).unwrap_or_else(|| panic!("{name} at {threads}: not refused"));
            assert!(why.contains("between host waves"), "{name} at {threads}: {why}");
            if let Err(e) = try_translate_wave(&w, 5, 0, threads, true, default_forms()) {
                panic!("{name} at {threads}: the default path refuses it: {e}");
            }
        }
    }
}

#[test]
fn a_lane_count_branched_on_by_scc_on_the_default_path_counts_each_console_wave_whole() {
    for threads in [128, 256] {
        let Some((_, got)) = run_default(&lane_count_of_vcc_branched_on_by_scc(), threads, 1) else { return };
        check_lane_count(&got, threads as usize);
    }
}

#[test]
fn a_mask_anded_with_exec_branched_on_by_vccz_on_the_default_path_skips_only_waves_without_a_lane() {
    for threads in [128, 256] {
        let Some((_, got)) = run_default(&mask_anded_with_exec_branched_on_by_vccz(), threads, 1) else { return };
        check_mask_anded(&got, threads as usize);
    }
}

#[test]
fn the_vote_shapes_with_an_empty_lower_half_take_the_whole_waves_branch_on_the_default_path() {
    for threads in [128, 256] {
        let Some((_, got)) = run_default(&lane_count_with_an_empty_lower_half(), threads, 1) else { return };
        check_upper_half_only(&got, threads as usize, 4 + 1067);
        let (_, got) = run_default(&mask_anded_with_an_empty_lower_half(), threads, 1).unwrap();
        check_upper_half_only(&got, threads as usize, 1067);
    }
}

/// The four vote programs on the default path in more and more groups, up to a world-scale
/// dispatch: every count must finish (#438's spinning barrier hung the GPU at 128 groups) and
/// store the same values as one group.
#[test]
fn the_vote_shapes_on_the_default_path_run_at_world_scale() {
    for groups in [1u32, 8, 64, 128, 256, 1024, 4096] {
        for threads in [128u32, 256] {
            let n = threads as usize;
            let Some((a, got)) = run_default(&lane_count_of_vcc_branched_on_by_scc(), threads, groups) else { return };
            check_lane_count(&got, n);
            let (b, got) = run_default(&mask_anded_with_exec_branched_on_by_vccz(), threads, groups).unwrap();
            check_mask_anded(&got, n);
            let (c, got) = run_default(&lane_count_with_an_empty_lower_half(), threads, groups).unwrap();
            check_upper_half_only(&got, n, 4 + 1067);
            let (d, got) = run_default(&mask_anded_with_an_empty_lower_half(), threads, groups).unwrap();
            check_upper_half_only(&got, n, 1067);
            eprintln!("{groups:5} groups of {threads}: {a:?} {b:?} {c:?} {d:?}");
        }
    }
}

// A `ds_append` in code some console waves skip (#2: two programs of the title's are still refused
// this way). Each console wave that has lanes there adds its 64-lane count to the counter once and
// gets the old value in every lane it has there. The fast path refuses it (both halves meet at an
// exchange inside the branch). The communicating schedule runs the exchanges outside the lane
// guard (`emit/lower/predicate.rs`).

/// 512 bytes of LDS, as `rsrc2` holds it.
const LDS_512: u32 = 1 << 15;

/// The counter at LDS 0 set to [`counter_start`] and `v2 = 0xDEAD`. Then threads 96 and up (wave 0
/// none, wave 1 its upper host half, later waves whole) `ds_append v2` (`ds_consume v2`), and every
/// thread stores `v2` after the join.
fn append_some_waves_skip(consume: bool) -> Vec<u32> {
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x7E04_02FF,
        0xDEAD,      // v_mov_b32 v2, 0xDEAD
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_02FF,
        counter_start(consume), // v_mov_b32 v5, start
        0xBEFC_0380, // s_mov_b32 m0, 0
        0xD834_0000,
        0x0000_0504, // ds_write_b32 v4, v5
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x7D82_00FF,
        95,          // v_cmp_lt_u32 vcc, 95, v0
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        skip_execz(2),
        if consume { 0xD8F4_0000 } else { 0xD8F8_0000 },
        0x0200_0000, // ds_append v2 (ds_consume v2)
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        S_WAITCNT_LGKM,
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

fn counter_start(consume: bool) -> u32 {
    if consume { 4096 } else { 0 }
}

/// One group's values of [`append_some_waves_skip`]: lanes outside keep 0xDEAD. Each wave with
/// lanes there has one old value in all of them. Their counts (wave 1: its lanes from 96; later
/// waves: all their lanes), taken in the order of the old values, step the counter from its start
/// without a gap (the waves may add in any order).
fn check_append(got: &[u32], threads: usize, consume: bool) {
    assert_eq!(got[..96], [0xDEAD; 96], "wave 0 and wave 1's lower half do not append");
    let mut steps = Vec::new();
    for wave in 1..threads.div_ceil(64) {
        let lanes = (wave * 64).max(96)..(wave * 64 + 64).min(threads);
        let old = got[lanes.start];
        assert!(got[lanes.clone()].iter().all(|&x| x == old), "wave {wave}: one old value: {:x?}", &got[lanes.clone()]);
        steps.push((old, lanes.len() as u32));
    }
    steps.sort();
    if consume {
        steps.reverse();
    }
    let mut next = counter_start(consume);
    for (old, count) in steps {
        assert_eq!(old, next, "the counter as each wave found it: {got:x?}");
        next = if consume { next - count } else { next + count };
    }
}

#[test]
fn a_ds_append_some_console_waves_skip_counts_each_wave_once_on_the_default_path() {
    for consume in [false, true] {
        let w = append_some_waves_skip(consume);
        // 112: a last console wave of 48 lanes, 16 of them here.
        for threads in [112u32, 128, 256, 512, 1024] {
            let fast = baremetal_shader::emit::Options { no_comm_waves: true, ..default_forms() };
            let why = try_translate_wave(&w, 5, LDS_512, threads, true, fast).err().map(|e| e.to_string());
            assert!(why.as_deref().is_some_and(|w| w.contains("between host waves")), "{threads}: {why:?}");
            // Every group writes the same place, so only one group's values are checked; the
            // others show it does not hang at world scale.
            for groups in [1u32, 64, 1024, 4096] {
                let Some((took, got)) = run_default_with(&w, LDS_512, threads, groups) else { return };
                if groups == 1 {
                    check_append(&got, threads as usize, consume);
                }
                eprintln!("consume {consume}: {groups:5} groups of {threads}: {took:?}");
            }
        }
    }
}

/// The counter at LDS 0 cleared, then a loop each console wave runs as many times as its index
/// (wave 0 not at all): each pass, every lane of the wave appends, and ORs `1 << (old / 64)` into
/// `v9`, which every thread stores after the loop.
fn append_in_a_loop_of_one_trip_per_wave_index() -> Vec<u32> {
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x2C0E_0086, // v_lshrrev_b32 v7, 6, v0: the wave's index, its trips
        0x7E10_0280, // v_mov_b32 v8, 0: the pass
        0x7E12_0280, // v_mov_b32 v9, 0
        0x7E16_0281, // v_mov_b32 v11, 1
        0x7E08_0280, // v_mov_b32 v4, 0
        0xBEFC_0380, // s_mov_b32 m0, 0
        0xD834_0000,
        0x0000_0404, // ds_write_b32 v4, v4
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0x7D88_1107, // loop: v_cmp_gt_u32 vcc, v7, v8
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        skip_execz(8),
        0xD8F8_0000,
        0x0200_0000, // ds_append v2
        S_WAITCNT_LGKM,
        0x2C14_0486, // v_lshrrev_b32 v10, 6, v2
        0x3414_170A, // v_lshlrev_b32 v10, v10, v11
        0x3812_1509, // v_or_b32 v9, v9, v10
        0x4A10_1081, // v_add_nc_u32 v8, 1, v8
        0xBF82_FFF5, // s_branch loop
        0xBEFE_040A, // done: s_mov_b64 exec, s[10:11]
        0x7E04_0309, // v_mov_b32 v2, v9
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

#[test]
fn a_ds_append_in_a_loop_of_different_trips_per_wave_counts_each_pass_once_on_the_default_path() {
    let w = append_in_a_loop_of_one_trip_per_wave_index();
    for threads in [128u32, 256, 384] {
        for groups in [1u32, 64, 1024, 4096] {
            let Some((took, got)) = run_default_with(&w, LDS_512, threads, groups) else { return };
            eprintln!("{groups:5} groups of {threads}: {took:?}");
            if groups != 1 {
                continue;
            }
            // Each pass of each wave found its own multiple of 64: wave w holds w bits, no two
            // waves share one, and together they are every pass of the group.
            let waves = threads as usize / 64;
            let mut all = 0u32;
            for wave in 0..waves {
                let lanes = &got[wave * 64..wave * 64 + 64];
                assert!(lanes.iter().all(|&x| x == lanes[0]), "wave {wave}: {lanes:x?}");
                assert_eq!(lanes[0].count_ones() as usize, wave, "wave {wave}'s passes: {got:x?}");
                assert_eq!(all & lanes[0], 0, "wave {wave} shares a pass: {got:x?}");
                all |= lanes[0];
            }
            let passes = waves * (waves - 1) / 2;
            assert_eq!(all, (1u32 << passes) - 1, "{threads}: {got:x?}");
        }
    }
}

/// A dispatch of thread counts divides each dimension by the group the DXIL declares, which the
/// paired form makes `[lanes / 2, 1, 1]`: a two-row console group is refused in that form, a
/// one-row group of the same program is not.
#[test]
fn the_paired_form_refuses_thread_counts_over_a_group_of_several_rows() {
    // Root constants (root type 0, user data 0) to the four user SGPRs, as the host builds them.
    let mut constants = [0u8; 32];
    constants[0] = 0x41;
    constants[4..6].copy_from_slice(&[2, 0]);
    constants[16] = 1;
    constants[20..23].copy_from_slice(&[4, 0, 0]);
    constants[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    let words = lane_read_with_a_different_exec_per_wave();
    let why = |threads: u32, thread_counts: bool| {
        let bytes = crate::pipeline::test_compute_container_of(&words, &[constants], 4, threads, true);
        let options = baremetal_shader::emit::Options { thread_counts, ..several_waves() };
        baremetal_shader::emit::translate_with(&bytes, options).err().map(|e| e.to_string())
    };
    let refused = |w: &Option<String>| w.as_deref().is_some_and(|w| w.contains("dispatch of thread counts"));
    // `threads | 1 << 16`: 64 x 3 (192 threads, three console waves) and 128 x 1.
    let rows = 64 | 2 << 16;
    assert!(refused(&why(rows, true)), "{:?}", why(rows, true));
    assert!(!refused(&why(rows, false)), "{:?}", why(rows, false));
    assert_eq!(why(128, true), None, "one row translates in the paired form");
}

#[test]
fn ds_append_and_consume_across_split_host_waves() {
    // 1. Single 64-lane console wave with divergent `if (v0 < 40)` (32 active lanes in lower half
    // + 8 in upper half): `ds_append` increments `LDS[8]` from 100 to 140 once, returning 100 to
    // all 40 active lanes across both host halves while lanes 40..63 keep 777.
    let one_wave = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0x7E04_02FF, 100, // v_mov_b32 v2, 100
        0x7E08_0288, // v_mov_b32 v4, 8
        0xD834_0000, 0x0000_0204, // ds_write_b32 v4, v2
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x7E04_02FF, 777, // v_mov_b32 v2, 777
        0x7E08_0288, // v_mov_b32 v4, 8
        0xBEFC_0388, // s_mov_b32 m0, 8
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(3),
        0xD8F8_0000, 0x0200_0000, // ds_append v2
        S_WAITCNT_LGKM,
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xBF8A_0000, // s_barrier
        0xD8D8_0000, 0x0300_0004, // ds_read_b32 v3, v4
        S_WAITCNT_LGKM,
        0x3406_0690, // v_lshlrev_b32 v3, 16, v3
        0x3804_0503, // v_or_b32 v2, v3, v2
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run_io(&one_wave, 1 << 15, 64, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [(140 << 16) | 100; 40]);
    assert_eq!(got[40..], [(140 << 16) | 777; 24]);

    // 2. Two 64-lane console waves (128 threads = four 32-lane host waves) with odd lanes active
    // (`(v0 & 1) == 1`, so console lane 0 is inactive in both waves; 32 active lanes per console
    // wave): `ds_append` at `LDS[0]` (initially 10) and `ds_consume` at `LDS[4]` (initially 200).
    let two_waves = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0x7E04_028A, // v_mov_b32 v2, 10
        0x7E06_02FF, 200, // v_mov_b32 v3, 200
        0x7E08_0280, // v_mov_b32 v4, 0
        0xD834_0000, 0x0000_0204, // ds_write_b32 v4, v2
        0xD834_0004, 0x0000_0304, // ds_write_b32 v4, v3 offset:4
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x7E04_02FF, 555, // v_mov_b32 v2, 555
        0x7E0A_02FF, 666, // v_mov_b32 v5, 666
        0xBEFC_0380, // s_mov_b32 m0, 0
        0x360C_0081, // v_and_b32 v6, 1, v0
        0x7D84_0C81, // v_cmp_eq_u32 vcc, 1, v6
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xD8F8_0000, 0x0200_0000, // ds_append v2
        0xD8F4_0004, 0x0500_0000, // ds_consume v5 offset:4
        S_WAITCNT_LGKM,
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0x340A_0A90, // v_lshlrev_b32 v5, 16, v5
        0x3804_0505, // v_or_b32 v2, v5, v2
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    try_translate_wave(&two_waves, 5, 1 << 15, 128, true, shaders::options()).unwrap();
    let got = run_io(&two_waves, 1 << 15, 128, 0);
    for (i, &w) in got.iter().enumerate() {
        if i % 2 == 0 {
            assert_eq!(w, (666 << 16) | 555, "even lane {i} must stay untouched");
        }
    }
    let w0_app = got[1] & 0xFFFF;
    let w1_app = got[65] & 0xFFFF;
    let w0_con = got[1] >> 16;
    let w1_con = got[65] >> 16;
    for k in (1..64).step_by(2) {
        assert_eq!(got[k], (w0_con << 16) | w0_app, "wave 0 lane {k} across both host halves");
        assert_eq!(got[64 + k], (w1_con << 16) | w1_app, "wave 1 lane {} across both host halves", 64 + k);
    }
    let mut apps = [w0_app, w1_app];
    apps.sort_unstable();
    assert_eq!(apps, [10, 42]);
    let mut cons = [w0_con, w1_con];
    cons.sort_unstable();
    assert_eq!(cons, [168, 200]);
}

/// Uniform/constant `v_cndmask_b32` prefix scans masked via constant SGPRs (with lane 63 of the
/// inclusive prefix also read for the wave total) and integer `WaveActiveProduct` reductions built
/// from `v_mul_lo_u32`, `v_readfirstlane_b32`, and `s_mul_i32` run across split wave64 halves.
#[test]
fn whole_wave_const_uniform_prefixes_integer_products_and_readfirstlane_run_across_halves() {
    // Program 1: active lanes are even `i < 40` (20 lanes in wave 0, 0 in wave 1). Each active
    // lane contributes uniform `s18 = 3` (copied from `s4` before `LANES_BELOW_40` clobbers
    // `s[4:5]`) via `v_cndmask_b32_e64 v4, 0, s18, s[22:23]`; rows and halves are masked via
    // constant SGPR pairs in `v_cndmask_b32` without changing `EXEC`, and lane 63 of the inclusive
    // prefix is read outside the section even though lane 63 is inactive.
    let mut prefix_uni = vec![0xBE92_0304]; // s_mov_b32 s18, s4
    prefix_uni.extend_from_slice(&LANES_BELOW_40);
    prefix_uni.extend([
        0x360A_0081, // v_and_b32 v5, 1, v0
        0x7D84_0A80, // v_cmp_eq_u32 vcc, 0, v5
        0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc
        0xBE96_25C1, // s_or_saveexec_b64 s[22:23], -1
        0xD501_0004,
        0x0058_2480, // v_cndmask_b32_e64 v4, 0, s18, s[22:23]
        0x7E18_0304, // v_mov_b32 v12, v4
        0x4A18_18FA,
        0xFF01_110C, // v_add_nc_u32_dpp v12, v12, v12 row_shr:1
        0x4A18_18FA,
        0xFF01_120C, // v_add_nc_u32_dpp v12, v12, v12 row_shr:2
        0x4A18_18FA,
        0xFF01_140C, // v_add_nc_u32_dpp v12, v12, v12 row_shr:4
        0x4A18_18FA,
        0xFF01_180C, // v_add_nc_u32_dpp v12, v12, v12 row_shr:8
        0xD760_000E,
        0x0201_1F0C, // v_readlane_b32 s14, v12, 15
        0xBE90_03FF,
        0xFFFF_0000, // s_mov_b32 s16, 0xffff0000
        0xBE91_0380, // s_mov_b32 s17, 0
        0xD501_000D,
        0x0040_1C80, // v_cndmask_b32_e64 v13, 0, s14, s[16:17]
        0x4A18_1B0C, // v_add_nc_u32 v12, v12, v13
        0xD760_000E,
        0x0201_3F0C, // v_readlane_b32 s14, v12, 31
        0xBE90_0380, // s_mov_b32 s16, 0
        0xBE91_03FF,
        0x0000_FFFF, // s_mov_b32 s17, 0x0000ffff
        0xD501_000D,
        0x0040_1C80, // v_cndmask_b32_e64 v13, 0, s14, s[16:17]
        0x4A18_1B0C, // v_add_nc_u32 v12, v12, v13
        0xD760_000E,
        0x0201_5F0C, // v_readlane_b32 s14, v12, 47
        0xBE90_0380, // s_mov_b32 s16, 0
        0xBE91_03FF,
        0xFFFF_0000, // s_mov_b32 s17, 0xffff0000
        0xD501_000D,
        0x0040_1C80, // v_cndmask_b32_e64 v13, 0, s14, s[16:17]
        0x4A18_1B0C, // v_add_nc_u32 v12, v12, v13
        0x4E0A_1904, // v_subrev_nc_u32 v5, v4, v12
        0xBEFE_0416, // s_mov_b64 exec, s[22:23]
        0xD760_000E,
        0x0201_7F0C, // v_readlane_b32 s14, v12, 63
        0x8F0E_900E, // s_lshl_b32 s14, s14, 16
        0x3804_0A0E, // v_or_b32 v2, s14, v5
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ]);
    assert_eq!(refusal(&prefix_uni), None);
    let got = run_io(&prefix_uni, 0, 128, 3);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..128)
        .map(|i| {
            if i < 40 && i % 2 == 0 {
                (60 << 16) | ((i / 2) * 3)
            } else {
                CANARY
            }
        })
        .collect();
    assert_eq!(got, want);

    // Program 2: active lanes are `i < 40 && i % 8 == 0` (`[0, 8, 16, 24, 32]`), contributing
    // factors `2, 3, 4, 5, 6` whose product across the two host waves is `720`.
    let mut prod = LANES_BELOW_40.to_vec();
    prod.extend([
        0x360A_0087, // v_and_b32 v5, 7, v0
        0x7D84_0A80, // v_cmp_eq_u32 vcc, 0, v5
        0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc
        0x2C08_0083, // v_lshrrev_b32 v4, 3, v0
        0x4A08_0882, // v_add_nc_u32 v4, 2, v4
        0xBE96_25C1, // s_or_saveexec_b64 s[22:23], -1
        0xD501_000C,
        0x005A_0881, // v_cndmask_b32_e64 v12, 1, v4, s[22:23]
        0x7E1A_02FA,
        0xFF00_B10C, // v_mov_b32_dpp v13, v12 quad_perm:[1,0,3,2]
        0xD569_000C,
        0x0202_1B0C, // v_mul_lo_u32 v12, v12, v13
        0x7E1A_02FA,
        0xFF00_4E0C, // v_mov_b32_dpp v13, v12 quad_perm:[2,3,0,1]
        0xD569_000C,
        0x0202_1B0C, // v_mul_lo_u32 v12, v12, v13
        0x7E1A_02FA,
        0xFF01_410C, // v_mov_b32_dpp v13, v12 row_half_mirror
        0xD569_000C,
        0x0202_1B0C, // v_mul_lo_u32 v12, v12, v13
        0x7E1A_02FA,
        0xFF01_400C, // v_mov_b32_dpp v13, v12 row_mirror
        0xD569_000C,
        0x0202_1B0C, // v_mul_lo_u32 v12, v12, v13
        0xD778_000D,
        0x0305_830C, // v_permlanex16_b32 v13, v12, -1, -1
        0xD569_000C,
        0x0202_1B0C, // v_mul_lo_u32 v12, v12, v13
        0x7E1C_050C, // v_readfirstlane_b32 s14, v12
        0xD760_000F,
        0x0201_410C, // v_readlane_b32 s15, v12, 32
        0x930E_0F0E, // s_mul_i32 s14, s14, s15
        0xBEFE_0416, // s_mov_b64 exec, s[22:23]
        0x7E04_020E, // v_mov_b32 v2, s14
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ]);
    assert_eq!(refusal(&prod), None);
    let got = run_io(&prod, 0, 128, 0);
    let want: Vec<u32> = (0..128)
        .map(|i| if i < 40 && i % 8 == 0 { 720 } else { CANARY })
        .collect();
    assert_eq!(got, want);
}

// `v_readfirstlane_b32` of a wave64 program split into two host waves reads the first lane of
// the console's 64-lane EXEC in both halves, as the console does (#5). Groups of two console
// waves (128 threads): a group of one console wave runs console flow, which read it exactly
// already. Assembled with llvm-mc (gfx1030, wavefrontsize64).
const V_READFIRSTLANE_S12_V0: u32 = 0x7E18_0500;
const V_MOV_V2_S12: u32 = 0x7E04_020C;
const S_MOV_EXEC_LANES_8_9: [u32; 2] = [0xBEFE_04FF, 0x0000_0300];
const S_MOV_EXEC_ALL: u32 = 0xBEFE_04C1;
const S_MOV_EXEC_NONE: u32 = 0xBEFE_0480;

/// `prefix`, then `v_readfirstlane_b32 s12, v0` (the thread's index in the group), EXEC back to
/// every lane, and `s12` stored by every thread.
fn first_lane_of_v0(prefix: &[u32]) -> Vec<u32> {
    let mut w = prefix.to_vec();
    w.extend([V_READFIRSTLANE_S12_V0, S_MOV_EXEC_ALL, V_MOV_V2_S12, V_LSHLREV_V1_2_V0]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

/// Every lane on: each console wave's lane 0, in its upper half too (each half read its own
/// first lane, so lanes 32-63 read 32).
#[test]
fn a_first_lane_read_with_every_lane_on_reads_lane_0_in_both_halves() {
    let w = first_lane_of_v0(&[]);
    assert_eq!(refusal(&w), None, "a group of two console waves translates it exactly");
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [0; 64]);
    assert_eq!(got[64..], [64; 64]);
}

/// EXEC set to lanes 8 and 9 (the repro of #5): every lane reads lane 8's value (Metal gave 0 in
/// lanes 0-31 and 32 in lanes 32-63). An EXEC a scalar move sets leaves every thread running, so
/// the halves meet.
#[test]
fn a_first_lane_read_under_a_narrowed_exec_reads_the_first_lane_on() {
    let w = first_lane_of_v0(&S_MOV_EXEC_LANES_8_9);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [8; 64]);
    assert_eq!(got[64..], [72; 64]);
}

/// With EXEC empty the console's first lane read reads lane 0 (RDNA 2 ISA, `v_readfirstlane_b32`).
/// The lowest set bit of an empty EXEC must not come out as lane 31 (`FirstbitLo(0)` is all ones,
/// plus 32; found by evan-kolberg).
#[test]
fn a_first_lane_read_with_exec_empty_reads_lane_0() {
    let w = first_lane_of_v0(&[S_MOV_EXEC_NONE]);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [0; 64]);
    assert_eq!(got[64..], [64; 64]);
}

/// A value every lane of the console wave holds (a user SGPR moved to a VGPR) needs no exchange:
/// each half reads its own first lane, which holds it, under any EXEC.
#[test]
fn a_first_lane_read_of_a_wave_uniform_value_stays_in_its_half() {
    let mut w = vec![0x7E06_0204]; // v_mov_b32 v3, s4
    w.extend(S_MOV_EXEC_LANES_8_9);
    w.extend([0x7E1A_0503, S_MOV_EXEC_ALL, 0x7E04_020D, V_LSHLREV_V1_2_V0]); // v_readfirstlane_b32 s13, v3; ..; v_mov_b32 v2, s13
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 77);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![77; 128]);
}

/// Inside a branch that lanes 40 and up skip, the halves of a group of two console waves do not
/// meet on the per-lane path: the read is refused there (a cross-lane operation in divergent
/// code) rather than read each half's first lane (lanes 32-39 read 32), and the program, acyclic,
/// is retried with predication, where every thread reaches the read. A group of one console wave
/// takes console flow. Both read lane 0's value.
#[test]
fn a_first_lane_read_in_a_branch_some_lanes_skip_is_the_console_waves() {
    let body = [
        V_READFIRSTLANE_S12_V0,
        V_MOV_V2_S12,
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
    ];
    let mut w = LANES_BELOW_40.to_vec();
    w.push(skip_execz(body.len() as u32));
    w.extend(body);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..], [CANARY; 88]);
    let got = run(&w, 0, 0);
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..], [CANARY; 24]);
}

/// A guarded write (`v_cmpx` leaves lane 0 on) whose other lanes keep a join of a per-lane branch:
/// `v1` is 7 in lanes below 16 and 5 above, and lane 0 writes 2. Read after EXEC is restored,
/// the lanes outside the guard read the join (#5). A 32-lane wave, one a group.
fn guarded_write_keeping_a_join(above_16: &[u32]) -> Vec<u32> {
    let mut w = above_16.to_vec();
    w.extend([
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
        0xBF88_0001, // s_cbranch_execz 1
        0x7E02_0287, // v_mov_b32 v1, 7
        0x887E_067E, // s_or_b32 exec_lo, exec_lo, s6
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0
        0x7E02_0282, // v_mov_b32 v1, 2
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        0x0002_0103, // global_store_dword v3, v1, s[2:3]
        S_ENDPGM,
    ]);
    w
}

/// What the lanes outside a guarded write keep is the value they held, through a join: 7 and 5,
/// not 0.
#[test]
fn a_guarded_write_keeps_a_join_in_the_lanes_outside_it() {
    let w = guarded_write_keeping_a_join(&[0x7E02_0285]); // v_mov_b32 v1, 5
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[0], 2);
    assert_eq!(got[1..16], [7; 15]);
    assert_eq!(got[16..], [5; 16]);
}

/// The same with lanes 16 and up holding a timestamp, which has no DXIL form: they store 0 for it
/// (a guess, docs/native-host-2.md "A guarded write that keeps a value with no DXIL form"; #5
/// refused the program), and the other lanes still what they held.
#[test]
fn a_guarded_write_keeping_a_value_with_no_form_reads_0_outside_it() {
    let w = guarded_write_keeping_a_join(&[
        0xF490_0200,
        0x0000_0000, // s_memtime s[8:9]
        0x7E02_0208, // v_mov_b32 v1, s8
    ]);
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[0], 2);
    assert_eq!(got[1..16], [7; 15]);
    assert_eq!(got[16..], [0; 16]);
}

/// The same guarded write read only through a second, uniform join (`P2 = phi(W, 4)`, `s4` 0 so
/// the 4 is skipped) before the store: the kept value is reached only through the join's
/// argument, not by a read of the write. Lanes 1-15 still store the 7 they kept, 16 and up 0
/// (#153's review: they stored 0, the join was given up in every lane).
#[test]
fn a_guarded_write_kept_through_a_second_join_keeps_its_lanes_values() {
    let w = vec![
        0xF490_0200,
        0x0000_0000, // s_memtime s[8:9]
        0x7E02_0208, // v_mov_b32 v1, s8
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
        0xBF88_0001, // s_cbranch_execz 1
        0x7E02_0287, // v_mov_b32 v1, 7 (P1 = phi(timestamp, 7))
        0x887E_067E, // s_or_b32 exec_lo, exec_lo, s6
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0
        0x7E02_0282, // v_mov_b32 v1, 2 (W keeps P1 in lanes 1-31)
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0xBF85_0001, // s_cbranch_scc1 1
        0x7E02_0284, // v_mov_b32 v1, 4 (P2 = phi(W, 4))
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        0x0002_0103, // global_store_dword v3, v1, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[0], 2);
    assert_eq!(got[1..16], [7; 15]);
    assert_eq!(got[16..], [0; 16]);
}

/// A loop lane `l` leaves after `max(1, l & 7)` passes (#5). In it `s8` gathers the lanes that
/// left (`s_or` of VCC each pass) and `s9` is `~EXEC`, both rewritten each pass; `read` takes
/// one of them after the loop, which every lane reaches. The console holds what the wave's last
/// pass left: `s8` all lanes, `s9` every lane but those of the last pass (`l & 7 == 7`). A lane
/// that left early has its own last pass's: a ballot of fewer lanes, and its bit of `~EXEC` 0.
/// A 32-lane wave.
fn loop_lanes_leave_apart32(read: &[u32]) -> Vec<u32> {
    let mut w = vec![
        0xBE88_0380, // s_mov_b32 s8, 0
        0x3608_0087, // v_and_b32 v4, 7, v0
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x4A0A_0A81, // loop: v_add_nc_u32 v5, 1, v5
        0x7D8C_0905, // v_cmp_ge_u32 vcc_lo, v5, v4
        0x8808_6A08, // s_or_b32 s8, s8, vcc_lo
        0xBE89_077E, // s_not_b32 s9, exec_lo
        0x8A7E_6A7E, // s_andn2_b32 exec_lo, exec_lo, vcc_lo
        0xBF89_FFFA, // s_cbranch_execnz loop
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
    ];
    w.extend(read);
    w.extend([0x3406_0082, 0xDC70_8000, 0x0002_0103, S_ENDPGM]); // v_lshlrev_b32 v3, 2, v0; global_store_dword v3, v1, s[2:3]
    w
}

/// [`loop_lanes_leave_apart32`] in a wave64 group of one console wave: `s[8:9]`, `s[10:11]`.
fn loop_lanes_leave_apart64(read: &[u32]) -> Vec<u32> {
    let mut w = vec![
        0xBE88_0480, // s_mov_b64 s[8:9], 0
        0x3608_0087, // v_and_b32 v4, 7, v0
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x4A0A_0A81, // loop: v_add_nc_u32 v5, 1, v5
        0x7D8C_0905, // v_cmp_ge_u32 vcc, v5, v4
        0x8888_6A08, // s_or_b64 s[8:9], s[8:9], vcc
        0xBE8A_087E, // s_not_b64 s[10:11], exec
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0xBF89_FFFA, // s_cbranch_execnz loop
        0xBEFE_04C1, // s_mov_b64 exec, -1
    ];
    w.extend(read);
    w.extend([0x3406_0082, 0xDC70_8000, 0x0002_0103, S_ENDPGM]);
    w
}

const V_MOV_V1_S8: u32 = 0x7E02_0208;

/// The mask read as data (the lanes that left) and a lane's own bit of `~EXEC` after the loop, in
/// a 32-lane wave. The fast path refuses both (it gave a ballot of the lanes still looping at
/// each lane's last pass, and 0 for every lane's bit of `~EXEC`: lane 0 read 0 where the console
/// has 1), and the wave32 lockstep retry, which leaves the loop wave-wide, gives the console's
/// values. A lane's own bit of the gathered exits is the one its last pass set, which later
/// passes keep: the fast path translates it, and every lane reads 1.
#[test]
fn a_mask_a_loop_lanes_leave_apart_writes_read_after_it_is_the_waves() {
    let console_bit: Vec<u32> = (0..32).map(|l| u32::from(l & 7 != 7)).collect();
    for (read, want) in [
        (vec![V_MOV_V1_S8], vec![u32::MAX; 32]),
        (vec![0xD501_0001, 0x0025_0280], console_bit), // v_cndmask_b32 v1, 0, 1, s9
        (vec![0xD501_0001, 0x0021_0280], vec![1; 32]), // v_cndmask_b32 v1, 0, 1, s8
    ] {
        let w = loop_lanes_leave_apart32(&read);
        assert_eq!(refusal32(&w), None);
        let got = run32(&w, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got, want);
    }
}

/// A mask spilled to lane 0 of v7 and read back with `v_readlane_b32` in that loop (#147). A lane
/// read's result is the same in every lane, also in a lane that has left. `~EXEC` read back and
/// gathered in s8 each pass gives the console's s8: every lane that left before the last pass. The
/// fast path took the read back as 0 in a lane that had left and gave 0 in every lane; it now
/// refuses, and the wave32 lockstep retry gives the console's bits. The gathered exits spilled and
/// read back are the mask itself: the fast path translates it, and every lane reads 1.
#[test]
fn a_mask_read_back_from_a_spill_in_a_loop_lanes_leave_apart_is_the_waves() {
    let program = |spill: [u32; 6]| {
        let mut w = vec![
            0xBE88_0380, // s_mov_b32 s8, 0
            0x3608_0087, // v_and_b32 v4, 7, v0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x4A0A_0A81, // loop: v_add_nc_u32 v5, 1, v5
            0x7D8C_0905, // v_cmp_ge_u32 vcc_lo, v5, v4
        ];
        w.extend(spill);
        w.extend([
            0x8A7E_6A7E, // s_andn2_b32 exec_lo, exec_lo, vcc_lo
            0xBF89_FFF6, // s_cbranch_execnz loop
            0xBEFE_03C1, // s_mov_b32 exec_lo, -1
            0xD501_0001, 0x0021_0280, // v_cndmask_b32 v1, 0, 1, s8
            0x3406_0082, 0xDC70_8000, 0x0002_0103, // v_lshlrev_b32 v3, 2, v0; global_store_dword v3, v1, s[2:3]
            S_ENDPGM,
        ]);
        w
    };
    let not_exec = program([
        0xBE89_077E, // s_not_b32 s9, exec_lo
        0xD761_0007, 0x0001_0009, // v_writelane_b32 v7, s9, 0
        0xD760_000A, 0x0001_0107, // v_readlane_b32 s10, v7, 0
        0x8808_0A08, // s_or_b32 s8, s8, s10
    ]);
    let gathered = program([
        0x8809_6A08, // s_or_b32 s9, s8, vcc_lo
        0xD761_0007, 0x0001_0009, // v_writelane_b32 v7, s9, 0
        0xD760_0008, 0x0001_0107, // v_readlane_b32 s8, v7, 0
        0xBF80_0000, // s_nop 0
    ]);
    let console_bit: Vec<u32> = (0..32).map(|l| u32::from(l & 7 != 7)).collect();
    for (w, want) in [(not_exec, console_bit), (gathered, vec![1; 32])] {
        assert_eq!(refusal32(&w), None);
        let got = run32(&w, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got, want);
    }
}

/// The same in a wave64 group of one console wave: retried with console flow, which leaves the
/// loop wave-wide, so every lane reads the console's register.
#[test]
fn a_mask_a_loop_lanes_leave_apart_writes_is_the_waves_after_it_in_console_flow() {
    let data = loop_lanes_leave_apart64(&[V_MOV_V1_S8]);
    let got = run(&data, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![u32::MAX; 64]);
    let bit = loop_lanes_leave_apart64(&[0xD501_0001, 0x0029_0280]); // v_cndmask_b32 v1, 0, 1, s[10:11]
    let got = run(&bit, 0, 0);
    let want: Vec<u32> = (0..64).map(|l| u32::from(l & 7 != 7)).collect();
    assert_eq!(got, want);
}

/// Lanes below 40, then three whole-wave sections as the volumetrics make them
/// (`CS_TransmissionVolumetrics_Tiled`, 5dc3b25986622949; `baremetal_shader`'s
/// `wave32_tests::DOUBLE_SUMS`): a float sum of 1.0, then the sums of the doubles 1.0 and 2.0
/// (`v_add_f64` with DPP8, a row mirror, `v_permlanex16_b32` and lane 32's sum, after the
/// compiler's MODE write), each section starting with writes to the scratch registers the one
/// before left. The doubles go to floats (`v_cvt_f32_f64`).
const DOUBLE_SUMS: &[u32] = &[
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
fn whole_wave_double_sums_in_divergent_code_match_the_console_in_lockstep() {
    // On the console the 40 lanes count themselves three times: 40, 40 and twice 40, so every
    // lane below 40 stores 160.0; the others store nothing. Refused before ("v_add_f64 is not
    // supported").
    let got = run_lockstep(DOUBLE_SUMS, 0, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [160f32.to_bits(); 40]);
    assert_eq!(got[40..], [CANARY; 24]);
}

/// Lanes below 40, then twice round a uniform loop a whole-wave sum of the double 1.0, each
/// pass adding it as a float (`baremetal_shader`'s `wave32_tests::DOUBLE_SUM_LOOP`). The loop's
/// header joins the section's scratch registers, which nothing reads.
const DOUBLE_SUM_LOOP: &[u32] = &[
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
fn a_loop_of_whole_wave_double_sums_matches_the_console_in_lockstep() {
    // Each lane below 40 adds 40.0 twice. Refused before ("v_add_f64 is not supported").
    let got = run_lockstep(DOUBLE_SUM_LOOP, 0, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [80f32.to_bits(); 40]);
    assert_eq!(got[40..], [CANARY; 24]);
}

#[test]
fn a_barrier_loop_of_two_trips_unrolled_sums_its_vote_twice_on_the_gpu() {
    // Two console waves. Twice (`s33` from 0 to 2), the lanes below 40 add a whole-wave vote
    // (the 34 of them above 5) to LDS word 0, then the group meets at a barrier. The vote in
    // divergent code takes the scheduled form, which refused the barrier in the loop; the loop
    // is now unrolled (`unroll.rs`). Wave 0 adds 40 * 34 a trip, wave 1 nothing: 2,720.
    let w = [
        0xBEA1_0380, // s_mov_b32 s33, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000,
        0x0000_0101, // ds_write_b32 v1, v1
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        // loop:
        0xBE9C_047E, // s_mov_b64 s[28:29], exec
        0x7DA8_00A8, // v_cmpx_gt_u32 exec, 40, v0
        0xBF88_0005, // s_cbranch_execz over the add
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0x7E04_0206, // v_mov_b32 v2, s6
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0xBEFE_041C, // s_mov_b64 exec, s[28:29]
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x8121_8121, // s_add_i32 s33, s33, 1
        0xBF06_8221, // s_cmp_eq_u32 s33, 2
        0xBF84_FFF2, // s_cbranch_scc0 loop
        0xD8D8_0000,
        0x0200_0001, // ds_read_b32 v2, v1
        S_WAITCNT_LGKM,
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run_io(&w, 1 << 15, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [2720; 128]);
}

#[test]
fn a_barrier_loop_counted_to_a_user_sgpr_runs_as_a_loop_and_sums_its_vote_on_the_gpu() {
    // The loop above with its bound in user SGPR `s4` (#273): not a constant, so `unroll.rs`
    // cannot unroll it, and the retry takes the barrier in the loop as it is, every wave making
    // the same trips. With `s4` 2 it gives the unrolled form's 2,720; with 3, 40 * 34 * 3.
    let w = [
        0xBEA1_0380, // s_mov_b32 s33, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000,
        0x0000_0101, // ds_write_b32 v1, v1
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        // loop:
        0xBE9C_047E, // s_mov_b64 s[28:29], exec
        0x7DA8_00A8, // v_cmpx_gt_u32 exec, 40, v0
        0xBF88_0005, // s_cbranch_execz over the add
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0x7E04_0206, // v_mov_b32 v2, s6
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0xBEFE_041C, // s_mov_b64 exec, s[28:29]
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x8121_8121, // s_add_i32 s33, s33, 1
        0xBF06_0421, // s_cmp_eq_u32 s33, s4
        0xBF84_FFF2, // s_cbranch_scc0 loop
        0xD8D8_0000,
        0x0200_0001, // ds_read_b32 v2, v1
        S_WAITCNT_LGKM,
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    for (trips, want) in [(2, 2720), (3, 4080)] {
        let got = run_io(&w, 1 << 15, 128, trips);
        if got.is_empty() {
            return;
        }
        assert_eq!(got, [want; 128], "{trips} trips");
    }
}

#[test]
fn a_loop_can_overwrite_its_shared_trip_count_after_the_first_barrier() {
    // Lane 0 initializes the bound to three. On the first trip it stores the vote
    // at byte 8; only after that barrier does the address change to byte 0.
    // Each group reports the last vote (34) plus its completed trip count.
    let words = [
        0xBEA1_0380, // s_mov_b32 s33, 0
        0xBEA2_0388, // s_mov_b32 s34, 8
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0283, // v_mov_b32 v2, 3
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0
        0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xBF8A_0000, // s_barrier
        0xD8D8_0000, 0x0300_0001, // ds_read_b32 v3, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E46_0503, // v_readfirstlane_b32 s35, v3
        0x7E0A_0222, // v_mov_b32 v5, s34
        0xBE9C_047E, // s_mov_b64 s[28:29], exec
        0x7DA8_00A8, // v_cmpx_gt_u32 40, v0
        0xBF88_0006, // s_cbranch_execz skip write
        0x7D82_0085, // v_cmp_lt_u32 vcc_lo, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0x7E04_0206, // v_mov_b32 v2, s6
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0
        0xD834_0000, 0x0000_0205, // ds_write_b32 v5, v2
        0xBEFE_041C, // s_mov_b64 exec, s[28:29]
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xBEA2_0380, // s_mov_b32 s34, 0
        0x8121_8121, // s_add_i32 s33, s33, 1
        0xBF06_2321, // s_cmp_eq_u32 s33, s35
        0xBF84_FFEF, // s_cbranch_scc0 loop
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0
        0xD8D8_0000, 0x0200_0001, // ds_read_b32 v2, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0421, // v_add_nc_u32 v2, s33, v2
        0x7E02_0205, // v_mov_b32 v1, s5
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    let options = shaders::options();
    let rsrc2 = 1 << 15 | 1 << 7; // LDS and group id x in s5.
    let mut overlaps = words;
    overlaps[1] = 0xBEA2_0380; // s_mov_b32 s34, 0: the first write may race the bound read.
    // A wave64 group refused for an uneven barrier runs in lockstep unpaired (#775): each console
    // wave reaches the barrier as on the console, so the racing first trip translates.
    try_translate_wave(&overlaps, 5, rsrc2, 128, true, options).expect("overlapping first trip, unpaired");
    let cs = try_translate_wave(&words, 5, rsrc2, 128, true, options).expect("phase-separated writes");
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "shared loop bound") else { panic!("pipeline: {:?}", t.shaders) };
    let [lo, hi] = halves(VA_A + 0x4_0000);
    let mut list = NativeList::default();
    list.set_compute_pipeline(&pso);
    list.set_compute_root_constants(0, &[0, 0, lo, hi, 0]);
    list.dispatch(4096, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    assert_eq!(t.shaders.refusals(), 0);
    for (group, result) in f.get(DST, 4096).into_iter().enumerate() {
        assert_eq!(result, 37, "group {group}");
    }
}

#[test]
fn a_barrier_behind_a_mask_branch_on_a_user_sgpr_runs_as_the_group_takes_it_on_the_gpu() {
    // Two console waves (#308, from #335). The vote above runs once, then the group meets at a barrier;
    // then a branch on user SGPR `s4` in the console compiler's mask form (`s_cselect_b64
    // s[6:7], exec, 0`, `s_and_b64 vcc, exec, s[6:7]`, `s_cbranch_vccz`) skips a second vote and
    // its barrier when `s4` is not 0. EXEC there is each wave's whole EXEC again, so both waves
    // take the branch alike: 2 x 40 x 34 = 2,720 with `s4` 0, 1,360 with 1. Refused before
    // ("unevenly"): the zero test of a mask read through EXEC counted as each wave's own.
    let vote = [
        0xBE9C_047E, // s_mov_b64 s[28:29], exec
        0x7DA8_00A8, // v_cmpx_gt_u32 exec, 40, v0
        0xBF88_0005, // s_cbranch_execz over the add
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0x7E04_0206, // v_mov_b32 v2, s6
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0xBEFE_041C, // s_mov_b64 exec, s[28:29]
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
    ];
    let mut w = vec![
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000,
        0x0000_0101, // ds_write_b32 v1, v1
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
    ];
    w.extend(vote);
    w.extend([
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0x8586_807E, // s_cselect_b64 s[6:7], exec, 0
        0x87EA_067E, // s_and_b64 vcc, exec, s[6:7]
        0xBF86_0000 | vote.len() as u32, // s_cbranch_vccz past the second vote
    ]);
    w.extend(vote);
    w.extend([
        0xD8D8_0000,
        0x0200_0001, // ds_read_b32 v2, v1
        S_WAITCNT_LGKM,
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ]);
    for (s4, want) in [(0, 2720), (1, 1360)] {
        let got = run_io(&w, 1 << 15, 128, s4);
        if got.is_empty() {
            return;
        }
        assert_eq!(got, [want; 128], "s4 = {s4}");
    }
}

/// LDS word 0 set to 0 (`v1` is 0), then a barrier.
const ZERO_WORD_0: [u32; 5] = [0x7E02_0280, 0xD834_0000, 0x0000_0101, S_WAITCNT_LGKM, 0xBF8A_0000];
/// The vote above, once, and a barrier. In a group of two console waves, wave 0's lanes below 40
/// enter. The 34 of them above 5 (6..=39) are the vote, and each of the 40 lanes adds 34 to LDS
/// word 0: 40 * 34 = 1,360. Wave 1 (threads 64 to 127) has no lane below 40: it adds nothing and
/// goes to the barrier.
const VOTE: [u32; 11] = [
    0xBE9C_047E, // s_mov_b64 s[28:29], exec
    0x7DA8_00A8, // v_cmpx_gt_u32 exec, 40, v0
    0xBF88_0005, // s_cbranch_execz over the add
    0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
    0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
    0x7E04_0206, // v_mov_b32 v2, s6
    0xD800_0000,
    0x0000_0201, // ds_add_u32 v1, v2
    0xBEFE_041C, // s_mov_b64 exec, s[28:29]
    S_WAITCNT_LGKM,
    0xBF8A_0000, // s_barrier
];
/// Thread 64, wave 1's first, stores LDS word 0 to the group's dword: `dst[s5]`.
const STORE_WORD_0: [u32; 9] = [
    0x7DA4_00C0, // v_cmpx_eq_u32 exec, 64, v0
    0xD8D8_0000,
    0x0200_0001, // ds_read_b32 v2, v1
    S_WAITCNT_LGKM,
    0x7E02_0205, // v_mov_b32 v1, s5
    0x3402_0282, // v_lshlrev_b32 v1, 2, v1
    GLOBAL_STORE_V2_AT_V1[0],
    GLOBAL_STORE_V2_AT_V1[1],
    S_ENDPGM,
];

/// One pipeline of `words` in the paired form, the only one that takes them here, in groups of two
/// console waves (`s5` the group id): 1 group, then 4,096 (a world dispatch's scale, as #288 asks of
/// a barrier taken for even), with each `s4` of `cases`. Every group stores that case's total.
fn check_group_totals(words: &[u32], cases: [(u32, u32); 2]) {
    let rsrc2 = 1 << 15 | 1 << 7; // LDS and the group id in s5.
    let fast = try_translate_wave(words, 5, rsrc2, 128, true, without_other_forms(fast_path()));
    assert!(fast.is_err(), "refused on the fast path");
    let cs = translate_io(words, 5, rsrc2, 128, several_waves());
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "group totals") else { panic!("not made: {:?}", t.shaders) };
    let [c, d] = halves(VA_A + 0x4_0000);
    for groups in [1, 4_096] {
        for (s4, total) in cases {
            f.put(DST, &[CANARY; 4_097]);
            let mut l = NativeList::default();
            l.set_compute_pipeline(&pso);
            l.set_compute_root_constants(0, &[0, 0, c, d, s4]);
            l.dispatch(groups, 1, 1).unwrap();
            super::run(&t.host, &[&l]);
            assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
            let mut want = vec![CANARY; 4_097];
            want[..groups as usize].fill(total);
            assert_eq!(f.get(DST, 4_097), want, "s4 = {s4}, {groups} groups");
        }
    }
}

/// #308: the vote once a trip of a loop counted to the first lane of a VGPR every lane computes
/// from `s4`: 2 and 3 converted to float, rounded up and back are 2 and 3. Two trips add
/// 2 * 1,360 = 2,720, three 3 * 1,360 = 4,080. One pipeline makes both counts, so the barrier is
/// in a loop, not unrolled. Refused without `lanes_alike`: each wave's first lane read is its own.
#[test]
fn a_barrier_loop_counted_to_a_first_lane_every_lane_holds_sums_its_votes_at_world_scale() {
    let mut w = vec![
        0xBEA1_0380, // s_mov_b32 s33, 0
        0x7E04_0C04, // v_cvt_f32_u32 v2, s4
        0x7E04_4502, // v_ceil_f32 v2, v2
        0x7E04_0F02, // v_cvt_u32_f32 v2, v2
        0x7E46_0502, // v_readfirstlane_b32 s35, v2
    ];
    w.extend(ZERO_WORD_0);
    w.extend(VOTE); // loop:
    w.extend([
        0x8121_8121, // s_add_i32 s33, s33, 1
        0xBF06_2321, // s_cmp_eq_u32 s33, s35
        0xBF84_FFF2, // s_cbranch_scc0 loop
    ]);
    w.extend(STORE_WORD_0);
    check_group_totals(&w, [(2, 2_720), (3, 4_080)]);
}

/// #308: the mask branch of
/// `a_barrier_behind_a_mask_branch_on_a_user_sgpr_runs_as_the_group_takes_it_on_the_gpu`. With `s4` 0
/// the mask is each wave's EXEC, so both waves vote twice: 2 * 1,360 = 2,720. With 1 it is 0, so
/// both skip the second vote and its barrier: 1,360.
#[test]
fn a_mask_branch_on_a_user_sgpr_over_a_barrier_sums_its_votes_at_world_scale() {
    let mut w = ZERO_WORD_0.to_vec();
    w.extend(VOTE);
    w.extend([
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0x8586_807E, // s_cselect_b64 s[6:7], exec, 0
        0x87EA_067E, // s_and_b64 vcc, exec, s[6:7]
        0xBF86_0000 | VOTE.len() as u32, // s_cbranch_vccz past the second vote
    ]);
    w.extend(VOTE);
    w.extend(STORE_WORD_0);
    check_group_totals(&w, [(0, 2_720), (1, 1_360)]);
}

#[test]
fn barrier_loops_that_halve_their_counter_are_unrolled_and_sum_their_vote_each_trip_on_the_gpu() {
    // The loop above with a counter halved each trip, as group reductions do (#288): from 512 by
    // `s_lshr_b32` until it is 0 (10 trips, more than the 8 the unroller took before), and from 48
    // by `s_ashr_i32` while it is not below 6 (4 trips; the unroller did not evaluate the
    // arithmetic shift). Each trip wave 0 adds 40 * 34 = 1,360, wave 1 nothing.
    for (start, step, limit, trips) in [
        (0xB021_0200, 0x9021_8121, 0xBF06_8021, 10), // s_movk_i32 s33, 0x200; s_lshr_b32 s33, s33, 1; s_cmp_eq_u32 s33, 0
        (0xBEA1_03B0, 0x9121_8121, 0xBF04_8621, 4),  // s_mov_b32 s33, 48; s_ashr_i32 s33, s33, 1; s_cmp_lt_i32 s33, 6
    ] {
        let w = [
            start,
            0x7E02_0280, // v_mov_b32 v1, 0
            0xD834_0000,
            0x0000_0101, // ds_write_b32 v1, v1
            S_WAITCNT_LGKM,
            0xBF8A_0000, // s_barrier
            // loop:
            0xBE9C_047E, // s_mov_b64 s[28:29], exec
            0x7DA8_00A8, // v_cmpx_gt_u32 exec, 40, v0
            0xBF88_0005, // s_cbranch_execz over the add
            0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
            0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
            0x7E04_0206, // v_mov_b32 v2, s6
            0xD800_0000,
            0x0000_0201, // ds_add_u32 v1, v2
            0xBEFE_041C, // s_mov_b64 exec, s[28:29]
            S_WAITCNT_LGKM,
            0xBF8A_0000, // s_barrier
            step,
            limit,
            0xBF84_FFF2, // s_cbranch_scc0 loop
            0xD8D8_0000,
            0x0200_0001, // ds_read_b32 v2, v1
            S_WAITCNT_LGKM,
            V_LSHLREV_V1_2_V0,
            GLOBAL_STORE_V2_AT_V1[0],
            GLOBAL_STORE_V2_AT_V1[1],
            S_ENDPGM,
        ];
        let got = run_io(&w, 1 << 15, 128, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got, [1360 * trips; 128], "{trips} trips");
    }
}

/// An accumulator reads its destination as a source: `v_fmac_f32 v3, 0, 0` keeps each lane's own
/// `v3` (the lane's index as a float), which is not the same in every lane, so the first lane
/// read after it is the console wave's lane 0 in both halves. It was taken as uniform (the
/// destination's old value read as what only lanes outside EXEC keep): lanes 32-63 read 32.0.
#[test]
fn a_first_lane_read_of_an_accumulator_reads_lane_0_in_both_halves() {
    let mut w = vec![0x7E06_0D00, 0xD52B_0003, 0x0001_0080]; // v_cvt_f32_u32 v3, v0; v_fmac_f32 v3, 0, 0
    w.extend([0x7E1A_0503, 0x7E04_020D, V_LSHLREV_V1_2_V0]); // v_readfirstlane_b32 s13, v3; v_mov_b32 v2, s13
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [0f32.to_bits(); 64]);
    assert_eq!(got[64..], [64f32.to_bits(); 64]);
}

/// A uniform value (user SGPR `s4`) written under an EXEC a scalar move narrowed to lanes 8 and
/// 9, with no branch around it: every thread runs the write, and those outside EXEC keep their
/// old `v3` (their index). The first lane read is lane 8's, the uniform value. It was taken as
/// uniform because it was made under the read's own EXEC, and each half read its first thread:
/// lanes 0-31 read 0 and lanes 32-63 read 32.
#[test]
fn a_first_lane_read_of_a_uniform_value_written_under_a_narrowed_exec_is_the_first_lane_ons() {
    let mut w = vec![0x7E06_0300]; // v_mov_b32 v3, v0
    w.extend(S_MOV_EXEC_LANES_8_9);
    w.extend([0x7E06_0204, 0x7E1A_0503, S_MOV_EXEC_ALL, 0x7E04_020D, V_LSHLREV_V1_2_V0]); // v_mov_b32 v3, s4; v_readfirstlane_b32 s13, v3; ..; v_mov_b32 v2, s13
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 77);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [77; 128]);
}

/// [`a_first_lane_read_of_a_uniform_value_written_under_a_narrowed_exec_is_the_first_lane_ons`]
/// in a 32-lane wave, one host wave: the plain read takes the first host thread, which is
/// outside EXEC.
#[test]
fn a_first_lane_read_under_a_narrowed_exec_in_a_32_lane_wave_is_the_first_lane_ons() {
    let w = [
        0x7E06_0300, // v_mov_b32 v3, v0
        0xBEFE_03FF, 0x0000_0300, // s_mov_b32 exec_lo, 0x300
        0x7E06_0204, // v_mov_b32 v3, s4
        0x7E1A_0503, // v_readfirstlane_b32 s13, v3
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0x7E02_020D, // v_mov_b32 v1, s13
        0x3406_0082, 0xDC70_8000, 0x0002_0103, // v_lshlrev_b32 v3, 2, v0; global_store_dword v3, v1, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 77);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [77; 32]);
}

/// The lanes the loop of [`loop_lanes_leave_apart32`] leaves `~EXEC` set in, made EXEC after
/// it: on the console every lane but those of the last pass (`l & 7 == 7`) writes 1. A lane's
/// own bit of `s9` is 0 on the host (its last pass had it on), so no lane wrote. Refused on the
/// fast path, and lockstep gives the console's value.
#[test]
fn a_mask_a_loop_lanes_leave_apart_writes_made_exec_after_it_is_the_waves() {
    let w = loop_lanes_leave_apart32(&[
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBEFE_0309, // s_mov_b32 exec_lo, s9
        0x7E02_0281, // v_mov_b32 v1, 1
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
    ]);
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..32).map(|l| u32::from(l & 7 != 7)).collect();
    assert_eq!(got, want);
}

/// A 32-lane program's 64-bit scalar ops on a pair whose low dword is a mask and high dword data
/// (issue #12, a-sheff's review of #339): `s_mov_b64` moves an empty compare mask beside the
/// flag, then `s_and_b64` of that pair, and `s_not_b64` of an all-lanes mask beside 0, each have
/// a low dword of 0 and a high one that is not: SCC is of both dwords, 1 on the console. 7 per
/// SCC, the second shifted by 4: 0x77 in every lane.
#[test]
fn a_32_lane_scc_of_a_64_bit_op_on_a_mask_and_data_is_of_both_dwords() {
    let words = [
        0xD4C4_0006, 0x0002_0080, // v_cmp_gt_u32_e64 s6, 0, v0 (no lane)
        0xBE87_0304, // s_mov_b32 s7, s4 (the flag)
        0xBE88_0406, // s_mov_b64 s[8:9], s[6:7]
        0x878A_0808, // s_and_b64 s[10:11], s[8:9], s[8:9]
        0x850C_8987, // s_cselect_b32 s12, 7, 9
        0xD4C3_0010, 0x0002_0080, // v_cmp_le_u32_e64 s16, 0, v0 (every lane)
        0xBE91_0380, // s_mov_b32 s17, 0
        0xBE8E_0810, // s_not_b64 s[14:15], s[16:17]
        0x850D_8987, // s_cselect_b32 s13, 7, 9
        0x8F0D_840D, // s_lshl_b32 s13, s13, 4
        0x880C_0D0C, // s_or_b32 s12, s12, s13
        0x7E04_020C, // v_mov_b32_e32 v2, s12
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run32(&words, 5);
    if got.is_empty() {
        return;
    }
    assert!(got.iter().all(|&x| x == 0x77), "{got:x?}");
}

/// The shape of world program `1f55cd2d`, which #339's first form refused (issue #12): a
/// 32-lane program moves two compares' masks as a pair with `s_mov_b64`, swaps that pair with VCC
/// (a third mask beside data) by three `s_xor_b64`, then reads VCC's low dword as a mask (lanes
/// below 16) and its high one only as a number: the mask of lanes below 8, 0xff, a ballot on the
/// console's lanes (that mask is read as one too, before the swap: 4 below lane 8). Each dword is
/// its own register: 0xff + 1 below lane 16 + 4 below lane 8.
#[test]
fn a_32_lane_pair_of_masks_swapped_with_vcc_keeps_each_dword() {
    let words = [
        0xD4C4_0004, 0x0002_0090, // v_cmp_gt_u32_e64 s4, 16, v0
        0xD4C4_0005, 0x0002_0088, // v_cmp_gt_u32_e64 s5, 8, v0
        0xBE86_0404, // s_mov_b64 s[6:7], s[4:5]
        0xD501_0004, 0x001D_0880, // v_cndmask_b32_e64 v4, 0, 4, s7 (s7 read as a mask)
        0xD4C4_006A, 0x0002_0098, // v_cmp_gt_u32_e64 vcc_lo, 24, v0
        0xBEEB_03AA, // s_mov_b32 vcc_hi, 42
        0x8986_6A06, // s_xor_b64 s[6:7], s[6:7], vcc
        0x89EA_6A06, // s_xor_b64 vcc, s[6:7], vcc
        0x8986_6A06, // s_xor_b64 s[6:7], s[6:7], vcc
        0xD501_0003, 0x01A9_0280, // v_cndmask_b32_e64 v3, 0, 1, vcc_lo
        0x7E04_026B, // v_mov_b32_e32 v2, vcc_hi (s7's mask, read only as a number)
        0x4A04_0702, // v_add_nc_u32_e32 v2, v2, v3
        0x4A04_0902, // v_add_nc_u32_e32 v2, v2, v4
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run32(&words, 0);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..32).map(|lane| 0xff + u32::from(lane < 16) + 4 * u32::from(lane < 8)).collect();
    assert_eq!(got, want);
}

/// Wave64 selects and carry-ins resolve exact `(lo, hi)` pairs via `Structured::mask_or_other`
/// even when the low dword is later re-paired with another high dword:
/// 1. Two constant masks sharing `s10 = -4` (`s11 = 0`, then `s11 = -1`) give `0` in lanes 0..2,
///    `2` in lanes 2..32, and `1` in lanes 32..64 (not confused for each other).
/// 2. A `v_cmp_gt_u32 s[10:11], 40, v0` pair used in both `v_cndmask_b32` and `v_add_co_ci_u32`
///    gives `11` in lanes 0..40 and `0` in lanes 40..64 even when `s11` is overwritten afterwards.
#[test]
fn wave64_paired_masks_sharing_a_low_dword_select_and_carry_accurately_on_metal() {
    let const_pairs = [
        0xBE8A_03C4u32, // s_mov_b32 s10, -4
        0xBE8B_0380,    // s_mov_b32 s11, 0
        0xD501_0001,
        0x0029_0280, // v_cndmask_b32 v1, 0, 1, s[10:11]
        0xBE8B_03C1, // s_mov_b32 s11, -1
        0xD501_0002,
        0x0029_0280, // v_cndmask_b32 v2, 0, 1, s[10:11]
        0x4A04_0501, // v_add_nc_u32 v2, v1, v2
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run_io(&const_pairs, 0, 64, 0);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..64u32)
        .map(|l| u32::from((2..32).contains(&l)) + u32::from(l >= 2))
        .collect();
    assert_eq!(got, want);

    let cmp_select_and_carry = [
        0xD4C4_000Au32,
        0x0002_00A8, // v_cmp_gt_u32_e64 s[10:11], 40, v0
        0xD501_0001,
        0x0029_1480, // v_cndmask_b32_e64 v1, 0, 10, s[10:11]
        0xD528_0C02,
        0x002A_0280, // v_add_co_ci_u32 v2, s[12:13], 0, v1, s[10:11]
        0xBE8B_0380, // s_mov_b32 s11, 0
        0x870E_7E0A, // s_and_b64 s[14:15], s[10:11], exec
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run_io(&cmp_select_and_carry, 0, 64, 0);
    let want: Vec<u32> = (0..64u32).map(|l| if l < 40 { 11 } else { 0 }).collect();
    assert_eq!(got, want);
}

/// Wave64 `s_not_b32 vcc_hi, vcc_hi` (and `s_not_b32 vcc_lo, vcc_lo`) before `s_andn2_b64 exec,
/// s[8:9], vcc` (the `0044833ae66f6413` cross-half permute idiom): flipping one half of a 64-bit
/// compare mask XORs the mask with `0xFFFF_FFFF_0000_0000` (or `0x0000_0000_FFFF_FFFF`). Runs all
/// 64 console lanes (2 host waves) on Metal and checks every lane's exact result.
#[test]
fn wave64_single_half_not_flips_only_that_half_on_metal() {
    let mut w = vec![
        0x7E04_0280, // v_mov_b32 v2, 0
        0x3606_008F, // v_and_b32 v3, 15, v0 (v3 = lane & 15)
        0x7D88_0688, // v_cmp_gt_u32 vcc, 8, v3 (vcc[l] = (l & 15) < 8)
        0xBE88_047E, // s_mov_b64 s[8:9], exec
        0xBEEB_076B, // s_not_b32 vcc_hi, vcc_hi (flip lanes 32..63 only)
        0x8AFE_6A08, // s_andn2_b64 exec, s[8:9], vcc
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x7D88_0688, // v_cmp_gt_u32 vcc, 8, v3
        0xBEEA_076A, // s_not_b32 vcc_lo, vcc_lo (flip lanes 0..31 only)
        0x8AFE_6A08, // s_andn2_b64 exec, s[8:9], vcc
        0x7E04_0282, // v_mov_b32 v2, 2
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        V_LSHLREV_V1_2_V0,
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 64, 0);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..64)
        .map(|l| {
            let lt8 = (l & 15) < 8;
            // First write (`not hi`): active iff !(lt8 ^ (l >= 32)) -> writes 1.
            // Second write (`not lo`): active iff !(lt8 ^ (l < 32)) -> writes 2.
            // These two sets are exact complements across all 64 lanes.
            if (l < 32 && lt8) || (l >= 32 && !lt8) { 2 } else { 1 }
        })
        .collect();
    assert_eq!(got, want);
}

/// Wave32 `s_and_saveexec_b32` + `s_cbranch_execz` joining with `s_cmp_eq_u32` into `PHI Scc`
/// (`s_cbranch_scc1`) alongside a scalar write `s8` in the body: runs in exact console lockstep
/// instead of failing on `mask_scc` (or falling back to `PER_LANE_SCALAR_JOINS`):
/// - `flag = 0` (`limit = 0`, no lane enters body): `s_and_saveexec_b32` sets `SCC = false`,
///   body is skipped (`s8 = 7`), fallthrough adds 50 -> all 32 lanes get `57`.
/// - `flag = 10` (`limit = 10`, `cmp = 0`): body sets `s8 = 11` wave-wide and `SCC = true`,
///   skipping `+50` -> lanes `0..10` get `21`, lanes `10..32` get `11`.
/// - `flag = 0x10A` (`limit = 10`, `cmp = 1`): body sets `s8 = 11` wave-wide and `SCC = false`,
///   falling through to `+50` -> lanes `0..10` get `71`, lanes `10..32` get `61`.
#[test]
fn wave32_scc_phi_joining_saveexec_and_compare_runs_in_lockstep_on_metal() {
    let w = [
        0x8705_BF04u32, // s_and_b32 s5, s4, 63 (limit)
        0x9006_8804,    // s_lshr_b32 s6, s4, 8 (compare value)
        0xBE88_0387,    // s_mov_b32 s8, 7
        0x7E04_0280,    // v_mov_b32 v2, 0
        0x7D88_0005,    // v_cmp_gt_u32 vcc_lo, s5, v0
        0xBE87_3C6A,    // s_and_saveexec_b32 s7, vcc_lo (lazy mask_scc)
        0xBF88_0003,    // s_cbranch_execz join (+3 dwords)
        0x7E04_028A,    // v_mov_b32 v2, 10
        0xBE88_038B,    // s_mov_b32 s8, 11 (wave-wide scalar update)
        0xBF06_8006,    // s_cmp_eq_u32 s6, 0 (plain Val::Bit SCC)
        // join:
        0xBEFE_0307,    // s_mov_b32 exec_lo, s7
        0xBF85_0001,    // s_cbranch_scc1 after (+1 dword; reads PHI Scc)
        0x4A04_04B2,    // v_add_nc_u32 v2, 50, v2
        // after:
        0x4A04_0408,    // v_add_nc_u32 v2, s8, v2
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    for (flag, want_lo, want_hi) in [(0u32, 57u32, 57u32), (10, 21, 11), (0x10A, 71, 61)] {
        let got = run32(&w, flag);
        if got.is_empty() {
            return;
        }
        let want: Vec<u32> = (0..32u32)
            .map(|l| if l < 10 { want_lo } else { want_hi })
            .collect();
        assert_eq!(got, want, "flag={flag:#x}");
    }
}

/// Wave32 `WaveIsFirstLane` prologue (`s74 = exec_lo; exec_lo = wqm(exec_lo); s10 = s74 & exec_lo;
/// s11 = s_ff1_i32_b32(s10); v_cmpx_eq_i32 exec_lo, s11, lane_id; s_cbranch_execz B2`) writing an
/// otherwise-uninitialized hardware SGPR (`vcc_lo`) in `B1` and reading it in `B2`. Lockstep proves
/// `B0 -> B2` never taken (`Bool::FALSE`), pruning the `INPUT S(106)` phi edge (which otherwise
/// fails as `"a hardware SGPR input"`), and produces exact results across all 32 lanes on Metal.
#[test]
fn wave32_first_lane_branch_eliminates_uninitialized_sgpr_edge_on_metal() {
    let w = [
        0xBECA_037Eu32, // s_mov_b32 s74, exec_lo
        0xBEFE_097E,    // s_wqm_b32 exec_lo, exec_lo
        0xD765_0006,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
        0x870A_7E4A, // s_and_b32 s10, s74, exec_lo
        0xBE8B_130A, // s_ff1_i32_b32 s11, s10
        0xBE8C_037E, // s_mov_b32 s12, exec_lo
        0x7D24_0C0B, // v_cmpx_eq_i32 exec_lo, s11, v6
        0xBF88_0003, // s_cbranch_execz +3 (skip B1)
        // B1 (first lane only; writes vcc_lo, an uninitialized hardware SGPR on entry):
        0x4A0E_0004, // v_add_nc_u32 v7, s4, v0
        0x7E1E_0507, // v_readfirstlane_b32 s15, v7
        0x806A_870F, // s_add_u32 vcc_lo, s15, 7
        // B2:
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
        0x4A04_006A, // v_add_nc_u32 v2, vcc_lo, v0
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    for flag in [0u32, 100, 0x1234_5600] {
        let got = run32(&w, flag);
        if got.is_empty() {
            return;
        }
        let want: Vec<u32> = (0..32u32).map(|l| flag.wrapping_add(7).wrapping_add(l)).collect();
        assert_eq!(got, want, "flag={flag:#x}");
    }
}

/// Wave64 loop whose lanes leave at different passes (`(lane & 7) + 1`), gathering `v5 == 3` into
/// `s[8:9]` while swapping `s[8:9]` with unknown scalars `(flag, ~flag)` via three `s_xor_b64`
/// inside the loop, then reading `s[8:9]` after the loop with `v_cndmask_b32`. Runs `128` threads
/// (two Wave64 waves) on the fast path (`fast_path()`, where lockstep does not take the program,
/// so `Lower::left_bit` must unwrap `xored_back`), and verifies all 128 lanes' exact mask bit and
/// recovered `flag` on Metal.
#[test]
fn wave64_xor_swapped_loop_mask_read_after_exit_runs_on_metal() {
    let w = [
        0xBE88_0480u32, // s_mov_b64 s[8:9], 0
        0xBE8C_0380,    // s_mov_b32 s12, 0
        0x3608_0087,    // v_and_b32 v4, 7, v0
        0x7E0A_0280,    // v_mov_b32 v5, 0
        // loop:
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0xD4C2_000E,
        0x0002_0A83, // v_cmp_eq_u32_e64 s[14:15], 3, v5
        0x7D88_0905, // v_cmp_gt_u32 vcc, v5, v4
        0xBE8A_0304, // s_mov_b32 s10, s4 (dynamic flag)
        0xBE8B_0704, // s_not_b32 s11, s4
        0x8988_0A08, // s_xor_b64 s[8:9], s[8:9], s[10:11]
        0x898A_0A08, // s_xor_b64 s[10:11], s[8:9], s[10:11] (`xored_back` -> old s[8:9])
        0x8988_0A08, // s_xor_b64 s[8:9], s[8:9], s[10:11] (`xored_back` -> (flag, ~flag))
        0xBE8C_0308, // s_mov_b32 s12, s8
        0x8888_0E0A, // s_or_b64 s[8:9], s[10:11], s[14:15]
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0xBF89_FFF3, // s_cbranch_execnz loop
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xD501_0002,
        0x0021_0280, // v_cndmask_b32_e64 v2, 0, 1, s[8:9]
        0x4A04_040C, // v_add_nc_u32 v2, s12, v2
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = translate_wave(&w, 5, 0, 128, true, fast_path());
    let [c, d] = halves(VA_A + 0x4_0000);
    for flag in [0u32, 0xA5A5_5A50, 0xFFFF_FFF0] {
        dispatch(&mut t, &cs, &[0, 0, c, d, flag], false);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let got = f.get(DST, 128);
        // Lanes with `(lane & 7) >= 2` are still active on pass 3 (`v5 == 3`), so `s[8:9][lane]`
        // becomes 1 (including `(lane & 7) == 2`, which leaves on pass 3 while passes 4..8 keep
        // swapping `s[8:9]` with `(flag, ~flag)`). Lanes with `(lane & 7) < 2` leave before pass 3.
        let want: Vec<u32> =
            (0..128u32).map(|l| flag.wrapping_add(u32::from((l & 7) >= 2))).collect();
        assert_eq!(got, want, "flag={flag:#x}");
    }
}

/// Wave32 three-XOR `s_xor_b64` swap of `(data_lo, mask_hi)` (`s[10:11]`) with `(5, 9)`
/// (`s[20:21]`): verifies that `s20` receives the low-dword data directly, `s21` receives the
/// high-dword compare mask, `s[10:11]` receives `(5, 9)`, and `SCC` of the second `s_xor_b64`
/// reflects `(s20 | s21) != 0` across all four `(data == 0 / != 0) x (mask == 0 / != 0)` cases.
#[test]
fn wave32_xor_swap_with_mask_in_high_dword_preserves_data_mask_and_scc_on_metal() {
    let w = [
        0x8705_BF04u32, // s_and_b32 s5, s4, 63 (limit)
        0x900A_8804,    // s_lshr_b32 s10, s4, 8 (low dword data)
        0xD4C4_000B,
        0x0002_0005,    // v_cmp_gt_u32_e64 s11, s5, v0 (high dword mask: v0 < limit)
        0xBE94_0385,    // s_mov_b32 s20, 5
        0xBE95_0389,    // s_mov_b32 s21, 9
        0x898A_140A,    // s_xor_b64 s[10:11], s[10:11], s[20:21]
        0x8994_140A,    // s_xor_b64 s[20:21], s[10:11], s[20:21] (s20: data, s21: mask, SCC: (s20|s21)!=0)
        0x850C_80FF,
        100,            // s_cselect_b32 s12, 100, 0 (reads SCC)
        0x898A_140A,    // s_xor_b64 s[10:11], s[10:11], s[20:21] (s10: 5, s11: 9)
        0xD501_0002,
        0x0055_1480,    // v_cndmask_b32_e64 v2, 0, 10, s21
        0x4A04_0414,    // v_add_nc_u32 v2, s20, v2
        0x4A04_040C,    // v_add_nc_u32 v2, s12, v2
        0x4A04_040A,    // v_add_nc_u32 v2, s10, v2
        0x4A04_040B,    // v_add_nc_u32 v2, s11, v2
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    for (data, limit) in [(0u32, 0u32), (0, 10), (7, 0), (7, 10)] {
        let flag = (data << 8) | limit;
        let got = run32(&w, flag);
        if got.is_empty() {
            return;
        }
        let scc_bonus = if data != 0 || limit != 0 { 100 } else { 0 };
        let want: Vec<u32> = (0..32u32)
            .map(|l| data + if l < limit { 10 } else { 0 } + scc_bonus + 5 + 9)
            .collect();
        assert_eq!(got, want, "data={data} limit={limit}");
    }
}
