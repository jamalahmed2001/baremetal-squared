//! #708 on Metal: 16-bit float multiply-adds as native halves (`Options::native_f16`). Every lane
//! runs `v_fma_f16` (both halves of the destination), `v_fmac_f16`, `v_fma_f16` with `abs` and
//! `neg` modifiers, and `v_fma_f16` with `clamp`, on halves loaded from title memory; the results
//! must be the console's fused multiply-add: the exact `a * b + c` rounded once to nearest even,
//! with denormal halves kept. Assembled with `llvm-mc -arch=amdgcn -mcpu=gfx1030
//! -mattr=+wavefrontsize64`. Skipped without the Metal Shader Converter.

use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;
use baremetal_shader::emit::{HostShader, Options};

/// Pool offset of `src`, at `VA_A`.
const SRC: usize = 0x2_0000;
/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// Every lane: `v2 = src[tid]` (`a` low, `b` high) and `v3 = src[64 + tid]` (`c` low, `d` high);
/// `dst[tid] = (a*b + c) | (a*b + d) << 16`, `dst[64 + tid] = (a*a + c) | d << 16`,
/// `dst[128 + tid] = -|a|*b - c` and `dst[192 + tid] = clamp(a*b + c)`. `s[0:1]` is `src`,
/// `s[2:3]` is `dst`.
const FMA16: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8000,
    0x0200_0001, // global_load_dword v2, v1, s[0:1]
    0xDC30_8100,
    0x0300_0001, // global_load_dword v3, v1, s[0:1] offset:256
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7E08_0280, // v_mov_b32_e32 v4, 0
    0xD74B_1004,
    0x040E_0502, // v_fma_f16 v4, v2, v2, v3 op_sel:[0,1,0,0]
    0xD74B_7004,
    0x040E_0502, // v_fma_f16 v4, v2, v2, v3 op_sel:[0,1,1,1]
    0x7E0A_0303, // v_mov_b32_e32 v5, v3
    0x6C0A_0502, // v_fmac_f16_e32 v5, v2, v2
    0x7E0C_0280, // v_mov_b32_e32 v6, 0
    0xD74B_1106,
    0xA40E_0502, // v_fma_f16 v6, -|v2|, v2, -v3 op_sel:[0,1,0,0]
    0x7E0E_0280, // v_mov_b32_e32 v7, 0
    0xD74B_9007,
    0x040E_0502, // v_fma_f16 v7, v2, v2, v3 op_sel:[0,1,0,0] clamp
    0xDC70_8000,
    0x0002_0401, // global_store_dword v1, v4, s[2:3]
    0xDC70_8100,
    0x0002_0501, // global_store_dword v1, v5, s[2:3] offset:256
    0xDC70_8200,
    0x0002_0601, // global_store_dword v1, v6, s[2:3] offset:512
    0xDC70_8300,
    0x0002_0701, // global_store_dword v1, v7, s[2:3] offset:768
    0xBF81_0000, // s_endpgm
];

fn is_nan(h: u16) -> bool {
    h & 0x7C00 == 0x7C00 && h & 0x3FF != 0
}

fn f16_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, f) = (i32::from(h >> 10 & 0x1F), f64::from(h & 0x3FF));
    sign * match e {
        0 => f * 2f64.powi(-24),
        31 if f == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + f) * 2f64.powi(e - 25),
    }
}

/// `x` (positive) shifted right by `n`, rounded to nearest even.
fn round_shift(x: u128, n: u32) -> u128 {
    let (q, rest, half) = (x >> n, x & ((1 << n) - 1), 1 << (n - 1));
    if rest > half || rest == half && q & 1 == 1 {
        q + 1
    } else {
        q
    }
}

/// The console's `v_fma_f16`: the exact `a * b + c` rounded once to the nearest half, ties to
/// even, denormal halves kept; computed exactly in units of 2^-48 (a half is a multiple of 2^-24,
/// the product of two of 2^-48). NaNs are 0x7E00 (compared as NaNs).
fn fma16(a: u16, b: u16, c: u16) -> u16 {
    if [a, b, c].iter().any(|h| h & 0x7C00 == 0x7C00) {
        let r = f16_to_f64(a) * f16_to_f64(b) + f16_to_f64(c);
        return if r.is_nan() {
            0x7E00
        } else if r > 0.0 {
            0x7C00
        } else {
            0xFC00
        };
    }
    // In units of 2^-24.
    let units = |h: u16| -> i128 {
        let (e, f) = (h >> 10 & 0x1F, i128::from(h & 0x3FF));
        let m = if e == 0 { f } else { (f | 0x400) << (e - 1) };
        if h & 0x8000 != 0 { -m } else { m }
    };
    let sum = units(a) * units(b) + (units(c) << 24);
    if sum == 0 {
        // An exact zero: the sign both addends share, else +0.
        let (product, addend) = ((a ^ b) & 0x8000, c & 0x8000);
        return if product == addend { product } else { 0 };
    }
    let sign = if sum < 0 { 0x8000 } else { 0 };
    let mag = sum.unsigned_abs();
    let log2 = 127 - mag.leading_zeros();
    let bits = if log2 < 34 {
        // Below the smallest normal half (2^-14 = 2^34 units): a denormal, or that normal.
        round_shift(mag, 24) as u16
    } else {
        let (mut e, mut q) = (log2 - 33, round_shift(mag, log2 - 10));
        if q == 2048 {
            (e, q) = (e + 1, 1024);
        }
        if e >= 31 {
            0x7C00
        } else {
            (e << 10) as u16 | (q - 1024) as u16
        }
    };
    bits | sign
}

/// `n` halves, a fixed pseudo-random mix: a quarter special ones (zeros, denormals, the normal
/// limits, infinities, NaNs), a quarter of moderate size (2^-3 to 2^3, where products and sums
/// round), the rest any bits.
fn inputs(n: usize) -> Vec<u16> {
    const SPECIAL: &[u16] = &[
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400, 0x3C00, 0xBC00, 0x3BFF,
        0x3C01, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0x3800, 0x0200, 0x1000, 0x5640,
    ];
    let mut x = 0x2545_F491u32;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let bits = (x >> 8) as u16;
            match x & 3 {
                0 => SPECIAL[(x >> 24) as usize % SPECIAL.len()],
                // Exponent field 12 to 18, any sign and mantissa.
                1 => bits & 0x83FF | (12 + (x >> 26) as u16 % 7) << 10,
                _ => bits,
            }
        })
        .collect()
}

/// The four results of [`FMA16`] for every set of halves in `cases` (`[a, b, c, d]`), 64 lanes a
/// dispatch.
fn run(cs: &HostShader, cases: &[[u16; 4]]) -> Vec<[u32; 4]> {
    let Some(mut t) = title() else {
        return Vec::new();
    };
    let f = Fixture::new(&t);
    let ([s0, s1], [s2, s3]) = (halves(VA_A), halves(VA_A + 0x4_0000));
    let mut out = Vec::with_capacity(cases.len());
    for group in cases.chunks(64) {
        let pack = |lo: u16, hi: u16| u32::from(lo) | u32::from(hi) << 16;
        let mut src = [0u32; 128];
        for (i, &[a, b, c, d]) in group.iter().enumerate() {
            (src[i], src[64 + i]) = (pack(a, b), pack(c, d));
        }
        f.put(SRC, &src);
        dispatch(&mut t, cs, &[s0, s1, s2, s3], false);
        let got = f.get(DST, 256);
        out.extend((0..group.len()).map(|i| [got[i], got[64 + i], got[128 + i], got[192 + i]]));
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    out
}

/// The results of [`FMA16`] that differ from the console's for `cases`, as `(case, operation,
/// got, wanted)`.
fn mismatches(cases: &[[u16; 4]], got: &[[u32; 4]]) -> Vec<([u16; 4], &'static str, u16, u16)> {
    let same = |g: u16, w: u16| g == w || is_nan(g) && is_nan(w);
    let mut bad = Vec::new();
    for (&[a, b, c, d], &[r0, r1, r2, r3]) in cases.iter().zip(got) {
        let mut check = |what, g: u32, w: u16| {
            if !same(g as u16, w) {
                bad.push(([a, b, c, d], what, g as u16, w));
            }
        };
        check("a*b + c", r0, fma16(a, b, c));
        check("a*b + d (high half)", r0 >> 16, fma16(a, b, d));
        check("v_fmac_f16 a*a + c", r1, fma16(a, a, c));
        check("v_fmac_f16 keeps the high half", r1 >> 16, d);
        check("-|a|*b - c", r2, fma16(a & 0x7FFF | 0x8000, b, c ^ 0x8000));
        // clamp: [0, 1]; a NaN clamps to 0 (DX10 clamp; DXIL's saturate) and is not checked.
        let w = fma16(a, b, c);
        if !is_nan(w) {
            let v = f16_to_f64(w);
            let clamped = if v >= 1.0 {
                0x3C00
            } else if v > 0.0 {
                w
            } else {
                0
            };
            let g = r3 as u16 & 0x7FFF; // +0 and -0 are both 0
            if g != clamped || r3 >> 16 != 0 {
                bad.push(([a, b, c, d], "clamp(a*b + c)", r3 as u16, clamped));
            }
        }
    }
    bad
}

/// One rounding tells the fused multiply-add from an f32 one narrowed to a half:
/// `(2^-11 + 2^-21) * -(1 - 2^-10) + (1 + 2^-10)` is `1 + 2^-11 + 2^-31`, just above the halfway
/// point between 1 and its next half, so 0x3C01; in f32 it is that halfway point, which narrows to
/// 0x3C00 (to even). A product rounded to a half first gives 0x3C00 too.
const TIE: [u16; 4] = [0x1001, 0xBBFE, 0x3C01, 0x3C01];

#[test]
fn the_reference_rounds_once() {
    assert_eq!(fma16(TIE[0], TIE[1], TIE[2]), 0x3C01);
    assert_eq!(fma16(0x3C00, 0x3C00, 0x3C00), 0x4000, "1*1 + 1");
    assert_eq!(
        fma16(0x0001, 0x3800, 0x0000),
        0x0000,
        "2^-24 * 0.5 ties to even 0"
    );
    assert_eq!(
        fma16(0x0001, 0x3E00, 0x0000),
        0x0002,
        "2^-24 * 1.5 rounds to 2^-23"
    );
    assert_eq!(
        fma16(0x7BFF, 0x3C00, 0x7BFF),
        0x7C00,
        "65504 + 65504 overflows"
    );
    assert_eq!(fma16(0x3C00, 0x8000, 0x8000), 0x8000, "-0 + -0");
    assert_eq!(fma16(0x3C00, 0x3C00, 0xBC00), 0x0000, "1 - 1 is +0");
    assert!(is_nan(fma16(0x7C00, 0x0000, 0x3C00)), "inf * 0");
    assert_eq!(
        fma16(0x03FF, 0x3C00, 0x0001),
        0x0400,
        "denormals sum to the smallest normal"
    );
}

#[test]
fn native_half_multiply_adds_round_once_on_the_gpu() {
    let n = 64 * 64;
    let v = inputs(4 * n);
    let mut cases: Vec<[u16; 4]> = v.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
    cases[0] = TIE;
    let native = translate_io(
        FMA16,
        4,
        0,
        64,
        Options {
            native_f16: true,
            ..shaders::options()
        },
    );
    let got = run(&native, &cases);
    if got.is_empty() {
        return; // no converter
    }
    let bad = mismatches(&cases, &got);
    assert!(
        bad.is_empty(),
        "{} of {} differ, first: {:x?}",
        bad.len(),
        5 * n,
        &bad[..bad.len().min(8)]
    );
}

#[test]
fn the_f32_path_double_rounds_where_native_halves_do_not() {
    // Without `native_f16`, the multiply-add is an f32 one narrowed to a half: TIE lands on the
    // halfway point and goes to even.
    let cs = translate_io(
        FMA16,
        4,
        0,
        64,
        Options {
            native_f16: false,
            ..shaders::options()
        },
    );
    let got = run(&cs, &[TIE]);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[0][0] as u16, 0x3C00, "the f32 path rounds twice");
}

#[test]
fn native_halves_declare_native_16_bit_types() {
    let sfi0 = |cs: &HostShader| {
        let c = baremetal_shader::Container::parse(&cs.dxil).expect("container");
        let data = c.part(baremetal_shader::FourCC::SFI0).expect("SFI0").data;
        u64::from_le_bytes(data[..8].try_into().unwrap())
    };
    let native = translate_io(
        FMA16,
        4,
        0,
        64,
        Options {
            native_f16: true,
            ..shaders::options()
        },
    );
    let f32_path = translate_io(
        FMA16,
        4,
        0,
        64,
        Options {
            native_f16: false,
            ..shaders::options()
        },
    );
    // D3D_SHADER_FEATURE_NATIVE_16BIT_SHADER_OPS, and only with native halves.
    assert_ne!(sfi0(&native) & 0x4_0000, 0);
    assert_eq!(sfi0(&f32_path) & 0x4_0000, 0);
}
