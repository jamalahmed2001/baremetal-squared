//! Wave64 compute proven not to need 64-lane waves, run as 32-lane host waves
//! (`lower/native32.rs` in `baremetal_shader`, #745 C3.1). Synthetic GFX10 programs of our own
//! (assembled with `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`), one console
//! wave a group: `s[2:3]` is `dst`, `s4` a flag. Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;
use baremetal_shader::emit::HostShader;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
const FLAG: u32 = 7;

/// `first` (one instruction writing `s6` from a first-lane read), then: lanes 40 and up leave,
/// and each lane left stores `s6 + lane`.
fn program(first: u32) -> Vec<u32> {
    vec![
        0x7E0A_0204, // v_mov_b32 v5, s4
        first,
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0004, // s_cbranch_execz 4
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A04_0006, // v_add_nc_u32 v2, s6, v0
        // global_store_dword v1, v2, s[2:3]
        0xDC70_8000,
        0x0002_0201,
        0xBF81_0000, // s_endpgm
    ]
}

fn translate(words: &[u32], native_wave32: bool) -> HostShader {
    translate_io(
        words,
        5,
        0,
        64,
        baremetal_shader::emit::Options {
            native_wave32,
            ..shaders::options()
        },
    )
}

fn run(s: &HostShader) -> Vec<u32> {
    let Some(mut t) = title() else {
        return Vec::new();
    };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, s, &[0, 0, c, d, FLAG], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, 64)
}

#[test]
fn a_first_lane_read_of_a_value_both_halves_hold_runs_as_two_32_lane_waves() {
    // `v_readfirstlane_b32 s6, v5`: the flag, the same in every lane. The usual lowering takes the
    // console flow for it (a group vote with barriers at the branch); the proven one does not.
    let words = program(0x7E0C_0505);
    let (usual, native) = (translate(&words, false), translate(&words, true));
    assert_ne!(
        usual.dxil, native.dxil,
        "the proven program lowers its own way"
    );
    let want: Vec<u32> = (0..64)
        .map(|i| if i < 40 { FLAG + i } else { CANARY })
        .collect();
    for s in [&usual, &native] {
        let got = run(s);
        if got.is_empty() {
            return;
        }
        assert_eq!(got, want);
    }
}

#[test]
fn a_first_lane_read_of_each_lanes_own_value_keeps_the_console_wave() {
    // `v_readfirstlane_b32 s6, v0`: lane 0's id, also in lanes 32 to 39. As two 32-lane waves the
    // upper one would read lane 32's, so the option leaves this program on the usual path.
    let words = program(0x7E0C_0500);
    let native = translate(&words, true);
    assert_eq!(
        native.dxil,
        translate(&words, false).dxil,
        "not proven: the usual lowering"
    );
    let got = run(&native);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..64).map(|i| if i < 40 { i } else { CANARY }).collect();
    assert_eq!(got, want);
}
