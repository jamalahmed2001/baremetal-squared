//! A register holding a stale value (here one made from SCC on entry, which the host has no value for) joined with data at a block
//! entry, where the path that brings the stale value also sets a flag mask to 0 that the reading
//! branch ANDs in (`lower.rs`, `dead_on_edge`): the console compiler's form behind most pixel
//! refusals "a descriptor read only as data" and "a descriptor's address or format read as data".
//! Synthetic GFX10 programs of our own (`llvm-mc -arch=amdgcn -mcpu=gfx1030
//! -mattr=+wavefrontsize64`), run on the GPU. `s[2:3]` is `dst`, `s4` a flag. Skipped without
//! the Metal Shader Converter.

use super::addr_tests::{
    CANARY, Fixture, VA_A, dispatch, halves, title, translate_io, try_translate_wave,
};
use crate::native::shaders;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// `s20` first holds a value made from SCC on entry. When `s4` is not 0, `s20 = 7` and the flag
/// mask `s[6:7]` is every lane; else `s20` still holds that value and the flag is 0. Then
/// `s20 == 7`, ANDed with the flag, decides whether every lane stores `s20`.
fn program(and_flag: bool) -> Vec<u32> {
    let mut w = vec![
        0x8514_8081, // s_cselect_b32 s20, 1, 0 (SCC on entry: no value the host has)
        0xBF07_8004, // s_cmp_lg_u32 s4, 0
        0xBF84_0003, // s_cbranch_scc0 ELSE
        0xB014_0007, // s_movk_i32 s20, 7
        0x8586_80C1, // s_cselect_b64 s[6:7], -1, 0
        0xBF82_0001, // s_branch JOIN
        0xBE86_0480, // ELSE: s_mov_b64 s[6:7], 0
        0xD4C2_006A, // JOIN: v_cmp_eq_u32_e64 vcc, s20, 7
        0x0201_0E14,
    ];
    if and_flag {
        w.push(0x87EA_066A); // s_and_b64 vcc, vcc, s[6:7]
    }
    w.extend([
        0x8788_7E6A, // s_and_b64 s[8:9], vcc, exec
        0xBF84_0004, // s_cbranch_scc0 END
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E04_0214, // v_mov_b32 v2, s20
        0xDC70_8000, // global_store_dword v1, v2, s[2:3]
        0x0002_0201,
        0xBF81_0000, // END: s_endpgm
    ]);
    w
}

fn run(words: &[u32], flag: u32) -> Vec<u32> {
    let Some(mut t) = title() else {
        return Vec::new();
    };
    let f = Fixture::new(&t);
    let cs = translate_io(words, 5, 0, 64, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, flag], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, 64)
}

fn run_wave32(words: &[u32], flag: u32) -> Vec<u32> {
    let Some(mut t) = title() else {
        return Vec::new();
    };
    let f = Fixture::new(&t);
    let cs = try_translate_wave(words, 5, 0, 32, false, shaders::options()).unwrap();
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, flag], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, 32)
}

#[test]
fn a_stale_register_behind_a_flag_mask_of_0_is_never_read() {
    let w = program(true);
    let got = run(&w, 1);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [7; 64]);
    assert_eq!(run(&w, 0), [CANARY; 64]);
}

/// Without the flag in the branch, the stale value decides it: still refused, naming it.
#[test]
fn a_stale_register_that_decides_a_branch_stays_refused() {
    let why = try_translate_wave(&program(false), 5, 0, 64, true, shaders::options())
        .err()
        .map(|e| e.to_string());
    assert!(
        why.as_deref().is_some_and(|w| w.contains("SCC on entry")),
        "{why:?}"
    );
}

/// Per-lane `v_cndmask_b32` operand split and guarded full 32-bit overwrite (`v_cvt_f32_f16`):
/// lanes `0..16` write a stale timestamp into `v1`, select `v0` (not `v1`) with `v_cndmask_b32`,
/// then overwrite `v1` under the same guard with `v_cvt_f32_f16` (1.0f = `0x3F80_0000`); lanes
/// `16..32` keep `v1 = 10`. Verifies exact values on Metal GPU.
#[test]
fn dead_edge_cndmask_and_guarded_full_overwrite_produce_exact_values_on_metal() {
    let words: [u32; 20] = [
        0x7E02_028A, // v_mov_b32 v1, 10
        0x7E08_02FF,
        0x0000_3C00, // v_mov_b32 v4, 0x3C00 (fp16 1.0)
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
        0xBF88_0003, // s_cbranch_execz +3
        0xF490_0180,
        0,           // s_memtime s[8:9]
        0x7E02_0208, // v_mov_b32 v1, s8 (stale value in lanes 0..16)
        0x887E_067E, // s_or_b32 exec_lo, exec_lo, s6
        0x0204_0101, // v_cndmask_b32 v2, v1, v0, vcc_lo (lanes < 16: v0; lanes >= 16: v1=10)
        0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
        0x7E02_1704, // v_cvt_f32_f16 v1, v4 (guarded full 32-bit overwrite: 0x3F80_0000)
        0xBEFE_0306, // s_mov_b32 exec_lo, s6
        0x4A06_0302, // v_add_nc_u32 v3, v2, v1
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        0xDC70_8000,
        0x0002_0305, // global_store_dword v5, v3, s[2:3]
        0xBF81_0000, // s_endpgm
        0xBF81_0000, // padding / endpgm
    ];
    let got = run_wave32(&words[..19], 0);
    if got.is_empty() {
        return;
    }
    let expected: Vec<u32> = (0..32u32)
        .map(|l| if l < 16 { 0x3F80_0000 + l } else { 20 })
        .collect();
    assert_eq!(got, expected);
}

/// `branch_known_scc`: `s_mov_b32 s5, src_scc` on single-predecessor arms of a uniform
/// `s_cbranch_scc0` proves the stale `s_memtime` arm skips reading `v1` when `flag == 0`, while
/// the clean arm (`flag == 1`) reads `v1 = 42` and stores `42 + lane`.
#[test]
fn dead_edge_branch_known_scc_selects_clean_arm_on_metal() {
    let words: [u32; 19] = [
        0x7E04_02FF,
        99,          // v_mov_b32 v2, 99
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0xBF84_0005, // s_cbranch_scc0 ELSE (skip 5 dwords)
        0xF490_0180,
        0,           // s_memtime s[8:9]
        0x7E02_0208, // v_mov_b32 v1, s8
        0xBE85_03FD, // s_mov_b32 s5, src_scc (= 1)
        0xBF82_0002, // s_branch JOIN (skip 2 dwords)
        0x7E02_02AA, // ELSE: v_mov_b32 v1, 42
        0xBE85_03FD, // s_mov_b32 s5, src_scc (= 0)
        0xBF01_8005, // JOIN: s_cmp_lg_i32 s5, 0
        0xBF85_0001, // s_cbranch_scc1 SKIP
        0x4A04_0101, // v_add_nc_u32 v2, v1, v0
        0x7E02_0287, // SKIP: v_mov_b32 v1, 7
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        0xDC70_8000,
        0x0002_0205, // global_store_dword v5, v2, s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    let got0 = run_wave32(&words, 0);
    if got0.is_empty() {
        return;
    }
    assert_eq!(got0, vec![99u32; 32]);
    let got1 = run_wave32(&words, 1);
    let expected1: Vec<u32> = (0..32u32).map(|l| 42 + l).collect();
    assert_eq!(got1, expected1);
}

/// Wave32 scalar written on a divergent `then` arm (`v0 < 16`) by `v_readfirstlane_b32` must
/// still reach the `else` arm (`v0 >= 16`) via lockstep (`SCALAR_LANE_JOIN`), NOT be pruned as
/// a per-lane dead edge: lanes `16..32` must store `100` (from lane 0), not the pre-branch `7`.
#[test]
fn scalar_written_in_divergent_then_reaches_else_lanes_on_metal() {
    let words: [u32; 16] = [
        0x4A02_00FF,
        100,         // v_add_nc_u32 v1, 100, v0 (lane 0 holds 100)
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE85_0387, // s_mov_b32 s5, 7
        0xBE84_3C6A, // s_and_saveexec_b32 s4, vcc_lo
        0xBF88_0001, // s_cbranch_execz ELSE
        0x7E0A_0501, // THEN: v_readfirstlane_b32 s5, v1 (= 100)
        0x897E_047E, // ELSE: s_xor_b32 exec_lo, exec_lo, s4
        0xBF88_0001, // s_cbranch_execz END
        0x7E04_0205, // E: v_mov_b32 v2, s5 (must be 100, not 7!)
        0xBEFE_03C1, // END: s_mov_b32 exec_lo, -1
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        0x0002_0203, // global_store_dword v3, v2, s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    let got = run_wave32(&words, 0);
    if got.is_empty() {
        return;
    }
    let expected: Vec<u32> = (0..32u32).map(|l| if l < 16 { 1 } else { 100 }).collect();
    assert_eq!(got, expected);
}
