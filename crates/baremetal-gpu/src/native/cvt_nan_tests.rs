//! #679 on Metal: the float-to-integer conversions of a constant NaN, infinity
//! or out-of-range value. `v_cvt_u32_f32`, `v_cvt_i32_f32`, `v_cvt_flr_i32_f32`
//! and `v_cvt_rpi_i32_f32` saturate and give 0 for a NaN, and the floor forms
//! saturate a NaN by its sign, as the console does (RDNA2 in the console's
//! float mode, the models `semantics_tests` checks on Windows adapters).
//! `fptoui`/`fptosi` of such an operand is poison in LLVM, and the Metal
//! Shader Converter folds a constant operand through the cast to poison and
//! drops the store its result feeds: the destination keeps the canary it was
//! filled with. Each operand is used once as a constant baked into the program
//! and once loaded from a buffer, so the folded and the run-time paths are
//! both checked. Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`: eight rows of 64 results, one
/// row per instruction of each operand kind; the 64 operands at `dst - 256`.
const DST: usize = 0x6_0000;
const A: usize = DST - 256;

/// Each lane loads its operand, converts it with the four instructions, once
/// of the loaded value and once of a constant baked into the program (the
/// literal `lit`), and stores the eight results a row each; assembled with
/// llvm-mc (gfx1030, wave64).
fn program(lit: u32) -> Vec<u32> {
    vec![
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xDC30_8F00,
        0x0202_0001, // global_load_dword v2, v1, s[2:3] offset:-256
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E08_0F02, // v_cvt_u32_f32_e32 v4, v2
        0x7E0A_1102, // v_cvt_i32_f32_e32 v5, v2
        0x7E0C_1B02, // v_cvt_flr_i32_f32_e32 v6, v2
        0x7E0E_1902, // v_cvt_rpi_i32_f32_e32 v7, v2
        0x7E10_0EFF,
        lit, // v_cvt_u32_f32_e32 v8, lit
        0x7E12_10FF,
        lit, // v_cvt_i32_f32_e32 v9, lit
        0x7E14_1AFF,
        lit, // v_cvt_flr_i32_f32_e32 v10, lit
        0x7E16_18FF,
        lit, // v_cvt_rpi_i32_f32_e32 v11, lit
        0xDC70_8000,
        0x0002_0401, // global_store_dword v1, v4, s[2:3]
        0xDC70_8100,
        0x0002_0501, // global_store_dword v1, v5, s[2:3] offset:256
        0xDC70_8200,
        0x0002_0601, // global_store_dword v1, v6, s[2:3] offset:512
        0xDC70_8300,
        0x0002_0701, // global_store_dword v1, v7, s[2:3] offset:768
        0xDC70_8400,
        0x0002_0801, // global_store_dword v1, v8, s[2:3] offset:1024
        0xDC70_8500,
        0x0002_0901, // global_store_dword v1, v9, s[2:3] offset:1280
        0xDC70_8600,
        0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:1536
        0xDC70_8700,
        0x0002_0B01, // global_store_dword v1, v11, s[2:3] offset:1792
        0xBF81_0000, // s_endpgm
        0xBF81_0000, // (padding)
    ]
}

fn nan(x: u32) -> bool {
    x & 0x7FFF_FFFF > 0x7F80_0000
}

/// A 32-bit denormal read as a zero of its sign, as the console's float mode
/// reads operands.
fn ftz(x: u32) -> u32 {
    if x & 0x7F80_0000 == 0 {
        x & 0x8000_0000
    } else {
        x
    }
}

/// `v_cvt_u32_f32` on the console: toward zero, saturating, NaN 0 (the model
/// `semantics_tests::to_u32`).
fn to_u32(x: u32) -> u32 {
    let x = ftz(x);
    if nan(x) {
        return 0;
    }
    f64::from(f32::from_bits(x))
        .trunc()
        .clamp(0.0, f64::from(u32::MAX)) as u32
}

/// `v_cvt_i32_f32` on the console: toward zero, saturating, NaN 0 (the model
/// `semantics_tests::to_i32`).
fn to_i32(x: u32) -> u32 {
    let x = ftz(x);
    if nan(x) {
        return 0;
    }
    f64::from(f32::from_bits(x))
        .trunc()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32 as u32
}

/// `v_cvt_flr_i32_f32` (`half` false) and `v_cvt_rpi_i32_f32` (true) on the
/// console: floor of x, of x + 0.5 taken exactly, saturating, a NaN by its
/// sign (the model `semantics_tests::to_i32_floor`).
fn to_i32_floor(x: u32, half: bool) -> u32 {
    let x = ftz(x);
    if nan(x) {
        return if x >> 31 != 0 {
            0x8000_0000
        } else {
            0x7FFF_FFFF
        };
    }
    let f = (f64::from(f32::from_bits(x)) + if half { 0.5 } else { 0.0 }).floor();
    f.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32 as u32
}

/// The operands of the four instructions: ±NaN, ±inf, ±2^32, 2^31, -1.5, 2.5
/// and 1.0, each used once as a constant and once loaded from a buffer.
const OPERANDS: [u32; 10] = [
    0x7FC0_0000, // NaN
    0xFFC0_0000, // -NaN
    0x7F80_0000, // inf
    0xFF80_0000, // -inf
    0x4F80_0000, // 2^32
    0xCF80_0000, // -2^32
    0x4F00_0000, // 2^31
    0xBFC0_0000, // -1.5
    0x4020_0000, // 2.5
    0x3F80_0000, // 1.0
];

#[test]
fn constant_and_loaded_nan_infinity_and_out_of_range_conversions_keep_their_store() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    let mut wrong = Vec::new();
    for x in OPERANDS {
        let cs = translate_io(&program(x), 5, 0, 64, shaders::options());
        f.put(A, &[x; 64]);
        // The canary again before every dispatch: a store the converter folds
        // away leaves it in the destination (#679).
        f.put(DST, &[CANARY; 8 * 64]);
        dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let got = f.get(DST, 8 * 64);
        let rows = [
            ("v_cvt_u32_f32 of the loaded operand", to_u32(x)),
            ("v_cvt_i32_f32 of the loaded operand", to_i32(x)),
            (
                "v_cvt_flr_i32_f32 of the loaded operand",
                to_i32_floor(x, false),
            ),
            (
                "v_cvt_rpi_i32_f32 of the loaded operand",
                to_i32_floor(x, true),
            ),
            ("v_cvt_u32_f32 of a constant", to_u32(x)),
            ("v_cvt_i32_f32 of a constant", to_i32(x)),
            ("v_cvt_flr_i32_f32 of a constant", to_i32_floor(x, false)),
            ("v_cvt_rpi_i32_f32 of a constant", to_i32_floor(x, true)),
        ];
        for (row, (name, want)) in rows.iter().enumerate() {
            for lane in 0..64 {
                let g = got[row * 64 + lane];
                if g != *want {
                    wrong.push(format!(
                        "{name} of {x:#010x} on lane {lane}: got {g:#010x}, want {want:#010x}"
                    ));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
