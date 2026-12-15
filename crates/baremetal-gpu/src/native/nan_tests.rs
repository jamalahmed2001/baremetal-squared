//! #133 on Metal: NaN through the float maximums, minimums, medians and the clamp. Titles scrub
//! NaN with them (`max(x, 0)`, `saturate`), and the console drops a NaN operand: of a NaN and a
//! number, `v_max_f32` and `v_min_f32` give the number, and the clamp gives 0 (RDNA2 in the
//! console's float mode, the model `semantics_tests` checks on Windows adapters). These check the
//! same through the Metal Shader Converter, where a pass that kept a NaN would keep it in every
//! history target it feeds. Skipped without the Metal Shader Converter.

use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`: seven rows of 64 results; the 64 `a` operands at
/// byte 1792 and the 64 `b` operands 256 bytes before `dst`.
const DST: usize = 0x6_0000;
const A: usize = DST + 1792;
const B: usize = DST - 256;

/// Each lane reads its `a` and `b`, then writes `max(a, b)`, `min(a, b)`, `max(0, a)`,
/// `med3(a, 0, 1)`, `a + 0` clamped, `min(1, a)` and `max3(a, b, 0)`, a row each; assembled with
/// llvm-mc (gfx1030, wave64).
const PROGRAM: [u32; 32] = [
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8700,
    0x0202_0001, // global_load_dword v2, v1, s[2:3] offset:1792
    0xDC30_8F00,
    0x0302_0001, // global_load_dword v3, v1, s[2:3] offset:-256
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x2008_0702, // v_max_f32_e32 v4, v2, v3
    0x1E0A_0702, // v_min_f32_e32 v5, v2, v3
    0x200C_0480, // v_max_f32_e32 v6, 0, v2
    0xD557_0007,
    0x03C9_0102, // v_med3_f32 v7, v2, 0, 1.0
    0xD503_8008,
    0x0201_0102, // v_add_f32_e64 v8, v2, 0 clamp
    0x1E12_04F2, // v_min_f32_e32 v9, 1.0, v2
    0xD554_000A,
    0x0202_0702, // v_max3_f32 v10, v2, v3, 0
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
    0xBF81_0000, // s_endpgm
    0xBF81_0000, // (padding)
];

fn nan(x: u32) -> bool {
    x & 0x7FFF_FFFF > 0x7F80_0000
}

/// A 32-bit denormal read as a zero of its sign, as the console's float mode reads operands.
fn ftz(x: u32) -> u32 {
    if x & 0x7F80_0000 == 0 {
        x & 0x8000_0000
    } else {
        x
    }
}

/// `v_max_f32` / `v_min_f32` on the console: one NaN operand gives the other, two give the first;
/// -0 orders below +0 (the model of `semantics_tests::min_max`).
fn min_max(max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (ftz(a), ftz(b));
    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
    match (nan(a), nan(b)) {
        (true, _) if nan(b) => a,
        (false, true) => a,
        (true, false) => b,
        _ if fa == fb => {
            if max {
                a & b
            } else {
                a | b
            }
        }
        _ if (fa > fb) == max => a,
        _ => b,
    }
}

/// `v_med3_f32`: with a NaN among the operands their minimum (`semantics_tests::med3`).
fn med3(a: u32, b: u32, c: u32) -> u32 {
    if nan(a) || nan(b) || nan(c) {
        return min_max(false, min_max(false, a, b), c);
    }
    let lo = min_max(false, a, b);
    let hi = min_max(true, a, b);
    min_max(true, lo, min_max(false, hi, c))
}

/// `a + 0` with the clamp: NaN, -0 and anything at or below 0 give +0, above 1 gives 1.
fn add_zero_clamped(a: u32) -> u32 {
    let f = f32::from_bits(ftz(a)) + 0.0;
    if f.is_nan() || f <= 0.0 {
        0
    } else {
        f.min(1.0).to_bits()
    }
}

const ONE: u32 = 0x3F80_0000;

/// Operand pairs: quiet and signalling NaNs of both signs against numbers, zeros, infinities and
/// denormals, on either side, and both NaN.
fn pairs() -> Vec<(u32, u32)> {
    let nans = [
        0x7FC0_0000,
        0xFFC0_0000,
        0x7F80_0001,
        0x7FA0_0000,
        0xFFFF_FFFF,
    ];
    let others = [
        0,
        0x8000_0000,
        ONE,
        0xBF80_0000,
        0x4120_0000,
        0x7F80_0000,
        0xFF80_0000,
        1,
        0x477F_E000,
    ];
    let mut v = Vec::new();
    for &n in &nans {
        for &o in &others {
            v.push((n, o));
            v.push((o, n));
        }
        for &m in &nans {
            v.push((n, m));
        }
    }
    v.extend([
        (ONE, 0x4000_0000),
        (0x8000_0000, 0),
        (0x3F00_0000, 0xBF00_0000),
    ]);
    v
}

#[test]
fn nan_operands_give_the_other_number_and_clamp_to_zero_as_on_the_console() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = translate_io(&PROGRAM, 5, 0, 64, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    let mut wrong = Vec::new();
    for batch in pairs().chunks(64) {
        let mut ab = batch.to_vec();
        ab.resize(64, (0, 0));
        f.put(A, &ab.iter().map(|p| p.0).collect::<Vec<_>>());
        f.put(B, &ab.iter().map(|p| p.1).collect::<Vec<_>>());
        dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let got = f.get(DST, 7 * 64);
        for (i, &(a, b)) in batch.iter().enumerate() {
            let rows = [
                ("max(a, b)", min_max(true, a, b)),
                ("min(a, b)", min_max(false, a, b)),
                ("max(0, a)", min_max(true, 0, a)),
                ("med3(a, 0, 1)", med3(a, 0, ONE)),
                ("a + 0 clamp", add_zero_clamped(a)),
                ("min(1, a)", min_max(false, ONE, a)),
                ("max3(a, b, 0)", min_max(true, min_max(true, a, b), 0)),
            ];
            for (row, (name, want)) in rows.iter().enumerate() {
                let g = got[row * 64 + i];
                // Two NaNs agree in kind: the console's payload of a NaN result is not checked.
                if g != *want && !(nan(g) && nan(*want)) {
                    wrong.push(format!(
                        "{name} of a={a:#010x} b={b:#010x}: got {g:#010x}, want {want:#010x}"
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
