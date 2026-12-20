//! Wave-1B synthetic oracle: 8x8 Wave64 reverse-Z shadow-tile min/max
//! reduction, cascade classification, and divergent console_cf masking.
//! Pure-Rust scalar oracle vs GFX10→DXIL on the test executor (no game dumps).
//! Instruction words are from `llvm-mc -mcpu=gfx1030 -mattr=+wavefrontsize64`.

use super::console_tests::{lower_body, lower_body_options};
use super::lower::Lowered;
use super::wave::{self, Op, Shape};
use crate::ir;

const POS_INF: u32 = 0x7F80_0000;
const NEG_INF: u32 = 0xFF80_0000;
const NEAR: u32 = 0x3F733333; // ~0.95 reverse-Z
const FAR: u32 = 0x3E4CCCCD; // ~0.20 reverse-Z
const FAR_HI: u32 = 0x3EAAAAAB; // ~0.333
const NEAR_LO: u32 = 0x3F666666; // ~0.90
const ZERO: u32 = 0;
const ONE: u32 = 0x3F80_0000;
const SUBNORMAL: u32 = 0x0000_0001;
const NEG_ZERO: u32 = 0x8000_0000;

fn ftz(bits: u32) -> u32 {
    if bits & 0x7F80_0000 == 0 {
        bits & 0x8000_0000
    } else {
        bits
    }
}

fn is_nan(bits: u32) -> bool {
    bits & 0x7FFF_FFFF > 0x7F80_0000
}

fn rdna2_min_max(max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (ftz(a), ftz(b));
    match (is_nan(a), is_nan(b)) {
        (true, true) | (false, true) => a,
        (true, false) => b,
        _ if f32::from_bits(a) == f32::from_bits(b) => {
            if max {
                a & b
            } else {
                a | b
            }
        }
        _ => {
            if (f32::from_bits(a) > f32::from_bits(b)) == max {
                a
            } else {
                b
            }
        }
    }
}

fn reduce_min_max(depths: &[u32]) -> (u32, u32) {
    let mut lo = POS_INF;
    let mut hi = NEG_INF;
    for &d in depths {
        lo = rdna2_min_max(false, lo, d);
        hi = rdna2_min_max(true, hi, d);
    }
    (lo, hi)
}

fn cascade0_mixed(min_d: u32, max_d: u32) -> bool {
    min_d <= FAR_HI && max_d >= NEAR_LO
}

#[derive(Clone, Copy, Debug)]
enum Pattern {
    Flat(u32),
    SplitHalf { lo: u32, hi: u32 },
    Checker { a: u32, b: u32 },
    HalfRow { even_row: u32, odd_row: u32 },
    Empty,
    Boundary(u32),
}

impl Pattern {
    fn depth(self, lane: usize) -> u32 {
        match self {
            Pattern::Flat(d) | Pattern::Boundary(d) => d,
            Pattern::Empty => ZERO,
            Pattern::SplitHalf { lo, hi } => {
                if lane < 32 {
                    lo
                } else {
                    hi
                }
            }
            Pattern::Checker { a, b } => {
                if lane % 2 == 0 {
                    a
                } else {
                    b
                }
            }
            Pattern::HalfRow { even_row, odd_row } => {
                if (lane / 8) % 2 == 0 {
                    even_row
                } else {
                    odd_row
                }
            }
        }
    }

    fn fill(self, n: usize) -> Vec<u32> {
        (0..n).map(|i| self.depth(i)).collect()
    }
}

/// WaveActive min/max of `v1` over 64 lanes → `v2`. Uses s[10:13] only (keeps lower_body's s[4:8]).
fn wave_minmax_body(max: bool) -> Vec<u32> {
    let ident = if max { NEG_INF } else { POS_INF };
    let dpp0 = if max { 0x2002_02FA } else { 0x1E02_02FA };
    let e32 = if max { 0x2002_0501 } else { 0x1E02_0501 };
    let e64 = if max { 0xD510_0003 } else { 0xD50F_0003 };
    let mut w = vec![
        0xBE8A_25C1, // s_or_saveexec_b64 s[10:11], -1
        0xD501_0001,
        0x002A_02FF,
        ident, // v_cndmask_b32 v1, ±Inf, v1, s[10:11]
    ];
    for ctrl in [0x00B1u32, 0x004E, 0x0141, 0x0140] {
        w.push(dpp0);
        w.push(0xFF00_0001 | (ctrl << 8));
    }
    w.extend([
        0xD778_0002,
        0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        e32,         // v_min/max_f32 v1, v1, v2
        0xD760_000C,
        0x0201_0101, // v_readlane_b32 s12, v1, 0
        0xD760_000D,
        0x0201_4101, // v_readlane_b32 s13, v1, 32
        e64,
        0x0200_1A0C, // v_min/max_f32_e64 v3, s12, s13
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0x7E04_0303, // v_mov_b32 v2, v3
    ]);
    w
}

fn with_depth_pattern(pattern: Pattern, tail: &[u32]) -> Vec<u32> {
    let mut w = match pattern {
        Pattern::Flat(d) | Pattern::Boundary(d) => vec![0x7E02_02FF, d],
        Pattern::Empty => vec![0x7E02_02FF, ZERO],
        Pattern::SplitHalf { lo, hi } => vec![
            0x7E02_02FF,
            lo,
            0x7D88_00A0, // v_cmp_gt_u32 vcc, 32, v0
            0x0202_02FF,
            hi, // v_cndmask_b32 v1, hi, v1, vcc
        ],
        Pattern::Checker { a, b } => vec![
            0x7E02_02FF,
            a,
            0x3604_0081, // v_and_b32 v2, 1, v0
            0x7D84_0480, // v_cmp_eq_u32 vcc, 0, v2
            0x0202_02FF,
            b,
        ],
        Pattern::HalfRow { even_row, odd_row } => vec![
            0x7E02_02FF,
            even_row,
            0x2C04_0083, // v_lshrrev_b32 v2, 3, v0
            0x3604_0481, // v_and_b32 v2, 1, v2
            0x7D84_0480,
            0x0202_02FF,
            odd_row,
        ],
    };
    w.extend_from_slice(tail);
    w
}

fn minmax_cascade_flag_body() -> Vec<u32> {
    let mut w = vec![0x7E08_0301]; // v4 = depth
    w.push(0x7E02_0304); // v1 = v4
    w.extend(wave_minmax_body(false));
    w.extend([0x7E0C_0302, 0x7E02_0304]); // v6 = min; reload depth
    w.extend(wave_minmax_body(true));
    w.extend([
        0x7E0E_0302, // v7 = max
        0x7D8C_0CFF,
        FAR_HI, // v_cmp_ge_u32 vcc, FAR_HI, v6
        0xBE8E_046A, // s[14:15] = vcc
        0x7D86_0EFF,
        NEAR_LO, // v_cmp_le_u32 vcc, NEAR_LO, v7
        0x878A_0E6A, // s[10:11] = vcc & s[14:15]
        0xBE8C_100A, // s12 = popcount
        0xBF07_800C, // s_cmp_lg_u32 s12, 0
        0x7E04_0280, // v2 = 0
        0xBF84_0001, // s_cbranch_scc0 +1
        0x7E04_0281, // v2 = 1
    ]);
    w
}

fn oracle_flag(pattern: Pattern, lanes: usize) -> u32 {
    let (lo, hi) = reduce_min_max(&pattern.fill(lanes));
    u32::from(cascade0_mixed(lo, hi))
}

fn oracle_minmax(pattern: Pattern, lanes: usize) -> (u32, u32) {
    reduce_min_max(&pattern.fill(lanes))
}

fn run_body(body: &[u32], threads: u32) -> (Lowered, Vec<u32>) {
    let l = lower_body(body, threads, false).expect("lower shadow tile body");
    assert_eq!(l.wave_size, Some(32));
    let out = l.values.as_ref().unwrap().run(threads as usize, &[], false).output;
    (l, out)
}

fn run_minmax(pattern: Pattern, max: bool, threads: u32) -> Vec<u32> {
    run_body(&with_depth_pattern(pattern, &wave_minmax_body(max)), threads).1
}

#[test]
fn scalar_oracle_marks_only_mixed_silhouette_tiles() {
    assert!(!cascade0_mixed(NEAR, NEAR));
    assert!(!cascade0_mixed(FAR, FAR));
    assert!(cascade0_mixed(FAR, NEAR));
    assert!(!cascade0_mixed(ZERO, ZERO));
    assert_eq!(oracle_minmax(Pattern::SplitHalf { lo: NEAR, hi: FAR }, 64), (FAR, NEAR));
    assert_eq!(oracle_flag(Pattern::SplitHalf { lo: NEAR, hi: FAR }, 64), 1);
    assert_eq!(oracle_flag(Pattern::Flat(NEAR), 64), 0);
    assert_eq!(oracle_flag(Pattern::Empty, 64), 0);
}

#[test]
fn wave64_float_minmax_sections_are_recognized() {
    for max in [false, true] {
        let mut words = with_depth_pattern(Pattern::Flat(NEAR), &wave_minmax_body(max));
        words.push(0xBF81_0000);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 256).expect("ir");
        let secs = wave::sections(&p, 0);
        assert!(!secs.is_empty(), "max={max}");
        let sec = secs.values().next().unwrap();
        assert!(sec.why.is_none(), "max={max}: {:?}", sec.why);
        let want = if max { Op::MaxF } else { Op::MinF };
        assert!(
            sec.shapes.values().any(|s| matches!(s, Shape::Active(op, ..) if *op == want)),
            "max={max}: {:?}",
            sec.shapes.values().collect::<Vec<_>>()
        );
    }
}

#[test]
fn flat_tile_minmax_matches_scalar_oracle() {
    for (label, pat) in [
        ("flat near", Pattern::Flat(NEAR)),
        ("flat far", Pattern::Flat(FAR)),
        ("empty", Pattern::Empty),
        ("one", Pattern::Boundary(ONE)),
        ("zero", Pattern::Boundary(ZERO)),
    ] {
        let (want_lo, want_hi) = oracle_minmax(pat, 64);
        let got_lo = run_minmax(pat, false, 64);
        let got_hi = run_minmax(pat, true, 64);
        assert!(got_lo.iter().all(|&x| x == want_lo), "{label} min {got_lo:x?} want {want_lo:x}");
        assert!(got_hi.iter().all(|&x| x == want_hi), "{label} max {got_hi:x?} want {want_hi:x}");
    }
}

/// Repro (class a): wave MinF/MaxF skips VALU `ftz`, so subnormals are not flushed to 0.
#[test]
fn repro_wave_minmax_skips_rdna2_ftz_on_subnormals() {
    let pat = Pattern::Boundary(SUBNORMAL);
    let (ftz_lo, ftz_hi) = oracle_minmax(pat, 64);
    assert_eq!((ftz_lo, ftz_hi), (ZERO, ZERO));
    let got_lo = run_minmax(pat, false, 64);
    let got_hi = run_minmax(pat, true, 64);
    assert!(
        got_lo.iter().all(|&x| x == SUBNORMAL),
        "min keeps subnormal (not FTZ): {got_lo:x?}"
    );
    assert!(
        got_hi.iter().all(|&x| x == SUBNORMAL),
        "max keeps subnormal (not FTZ): {got_hi:x?}"
    );
}

#[test]
fn split_tile_minmax_matches_scalar_oracle() {
    for (label, pat) in [
        ("half near/far", Pattern::SplitHalf { lo: NEAR, hi: FAR }),
        ("half far/near", Pattern::SplitHalf { lo: FAR, hi: NEAR }),
        ("checker", Pattern::Checker { a: NEAR, b: FAR }),
        ("half-row", Pattern::HalfRow { even_row: NEAR, odd_row: FAR }),
    ] {
        let (want_lo, want_hi) = oracle_minmax(pat, 64);
        assert_eq!((want_lo, want_hi), (FAR, NEAR), "{label}");
        let got_lo = run_minmax(pat, false, 64);
        let got_hi = run_minmax(pat, true, 64);
        assert!(got_lo.iter().all(|&x| x == want_lo), "{label} min {got_lo:x?}");
        assert!(got_hi.iter().all(|&x| x == want_hi), "{label} max {got_hi:x?}");
    }
}

#[test]
fn reverse_z_signed_zero_boundary_in_reduction() {
    let pat = Pattern::SplitHalf {
        lo: ZERO,
        hi: NEG_ZERO,
    };
    let (want_lo, want_hi) = oracle_minmax(pat, 64);
    assert_eq!((want_lo, want_hi), (NEG_ZERO, ZERO));
    let got_lo = run_minmax(pat, false, 64);
    let got_hi = run_minmax(pat, true, 64);
    assert!(got_lo.iter().all(|&x| x == want_lo), "min {got_lo:x?}");
    assert!(got_hi.iter().all(|&x| x == want_hi), "max {got_hi:x?}");
}

#[test]
fn partial_group_48_lanes_minmax_matches_oracle() {
    let pat = Pattern::SplitHalf { lo: NEAR, hi: FAR };
    let (want_lo, want_hi) = reduce_min_max(&pat.fill(48));
    assert_eq!((want_lo, want_hi), (FAR, NEAR));
    let got_lo = run_minmax(pat, false, 48);
    let got_hi = run_minmax(pat, true, 48);
    assert_eq!(got_lo.len(), 48);
    assert!(got_lo.iter().all(|&x| x == want_lo), "min {got_lo:x?}");
    assert!(got_hi.iter().all(|&x| x == want_hi), "max {got_hi:x?}");
}

#[test]
fn cascade_flag_from_minmax_matches_oracle_on_tile_patterns() {
    for pat in [
        Pattern::Flat(NEAR),
        Pattern::Flat(FAR),
        Pattern::Empty,
        Pattern::SplitHalf { lo: NEAR, hi: FAR },
        Pattern::SplitHalf { lo: FAR, hi: NEAR },
        Pattern::Checker { a: NEAR, b: FAR },
        Pattern::HalfRow {
            even_row: NEAR,
            odd_row: FAR,
        },
        Pattern::Boundary(ONE),
        Pattern::Boundary(SUBNORMAL),
    ] {
        let want = oracle_flag(pat, 64);
        let (_, got) = run_body(&with_depth_pattern(pat, &minmax_cascade_flag_body()), 64);
        assert!(
            got.iter().all(|&x| x == want),
            "{pat:?}: got {got:?} want {want}"
        );
    }
}

#[test]
fn divergent_near_lanes_ballot_reconverges_under_console_cf() {
    let body = [
        0x7E02_02FF,
        NEAR,
        0x7D88_00A0, // vcc = (32 > v0)
        0x0202_02FF,
        FAR, // v1 = lane<32 ? NEAR : FAR
        0x7E04_0280, // v2 = 0
        0x7D86_02FF,
        NEAR_LO, // v_cmp_le_u32 vcc, NEAR_LO, v1
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_0002, // s_cbranch_execz +2
        0xBE8C_107E, // s12 = popcount(exec)
        0x7E04_020C, // v2 = s12
        0x88FE_0A7E, // restore EXEC
        0xD760_0009,
        0x0201_0102, // s9 = readlane(v2, 0)
        0xD760_000C,
        0x0201_4102, // s12 = readlane(v2, 32)
        0x8009_0C09, // s9 += s12
        0x7E04_0209, // v2 = s9
    ];
    let (l, got) = run_body(&body, 64);
    assert!(l.console_flow || l.exchanges);
    assert!(got.iter().all(|&x| x == 32), "reconverged count {got:?}");
}

#[test]
fn paired_multiwave_divergent_cascade_arm_matches_oracle() {
    let body = [
        0x3608_00BF, // v4 = v0 & 63
        0x7E02_02FF,
        FAR,
        0x7D88_08A0, // vcc = (32 > v4)
        0x0202_02FF,
        NEAR,
        0x2C0A_0086, // v5 = wave id
        0x7D84_0A80, // vcc = (v5 == 0)
        0x0202_02FF,
        FAR,
        0x7E04_0280,
        0x7D86_02FF,
        NEAR_LO,
        0xBE8A_246A,
        0xBF88_0002,
        0xBE8C_107E,
        0x7E04_020C,
        0x88FE_0A7E,
        0xD760_0009,
        0x0201_0102,
        0xD760_000C,
        0x0201_4102,
        0x8009_0C09,
        0x7E04_0209,
    ];
    let options = super::Options {
        wave32_host: true,
        paired_waves: true,
        ..Default::default()
    };
    let l = lower_body_options(&body, 128, 0, options).expect("paired divergent");
    for reverse in [false, true] {
        let got = l.values.as_ref().unwrap().run_paired(64, reverse);
        for (lane, &x) in got.output.iter().enumerate() {
            let want = if lane < 64 { 32 } else { 0 };
            assert_eq!(x, want, "lane {lane} reverse={reverse}");
        }
    }
}

#[test]
fn halves_path_emits_wave_active_float_minmax() {
    let body = with_depth_pattern(
        Pattern::SplitHalf { lo: NEAR, hi: FAR },
        &wave_minmax_body(false),
    );
    let l: Lowered = lower_body(&body, 64, false).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert!(
        l.wave_active_calls.iter().any(|(n, args)| {
            n == "dx.op.waveActiveOp.f32" && args.get(2) == Some(&Some(2))
        }),
        "expected waveActiveOp.f32 min: {:?}",
        l.wave_active_calls
    );
    assert!(l.barriers >= 2, "cross-half exchange barriers");
}

/// Wave64 loop carries `s[70:71]` from `s_mov_b64 …, 0`, ORs EXEC behind
/// `s_cbranch_execz`, then loops. Structure puts the header phi in `st.other`
/// (forward edges only); a dead Val::I32 data phi must not `lane_bit` the skip
/// edge to false and wipe the accumulated mask.
fn loop_or_exec_mask_body() -> Vec<u32> {
    vec![
        // Preferred readlane so default lowering takes Flow::Console.
        0xD760_0009,
        0x0201_0100, // v_readlane_b32 s9, v0, 0
        0xBE9D_0380, // s_mov_b32 s29, 0
        0xBEC6_0480, // s_mov_b64 s[70:71], 0
        // LOOP:
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0xBF06_801D, // s_cmp_eq_u32 s29, 0
        0xBF84_0003, // s_cbranch_scc0 +3 → ITER1
        0x7D88_00A0, // v_cmp_gt_u32 vcc, 32, v0
        0x87FE_7E6A, // s_and_b64 exec, vcc, exec
        0xBF82_0001, // s_branch +1 → DO_OR
        // ITER1:
        0xBEFE_0480, // s_mov_b64 exec, 0
        // DO_OR:
        0xBF88_0001, // s_cbranch_execz +1 → SKIP
        0x88C6_7E46, // s_or_b64 s[70:71], s[70:71], exec
        // SKIP:
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0x801D_811D, // s_add_u32 s29, s29, 1
        0xBF06_821D, // s_cmp_eq_u32 s29, 2
        0xBF84_FFF3, // s_cbranch_scc0 LOOP (-13)
        0x87C6_7E46, // s_and_b64 s[70:71], s[70:71], exec
        0xD501_0002, // v_cndmask_b32 v2, 0, 1, s[70:71]
        0x0119_0280,
    ]
}

fn expect_lo32_mask(got: &[u32], label: &str) {
    assert_eq!(got.len(), 64, "{label}: lane count");
    for (lane, &x) in got.iter().enumerate() {
        let want = u32::from(lane < 32);
        assert_eq!(x, want, "{label}: lane {lane}");
    }
}

#[test]
fn loop_or_exec_mask_survives_execz_skip_console_and_host() {
    let body = loop_or_exec_mask_body();
    let console = lower_body(&body, 64, false).expect("console lower");
    assert!(console.console_flow, "default preferred path is Flow::Console");
    let got = console.values.as_ref().unwrap().run(64, &[], false).output;
    expect_lo32_mask(&got, "console");

    let host = lower_body_options(
        &body,
        64,
        0,
        super::Options {
            no_console_flow: true,
            ..Default::default()
        },
    )
    .expect("host lower");
    assert!(!host.console_flow, "no_console_flow forces Flow::Host");
    let got = host.values.as_ref().unwrap().run(64, &[], false).output;
    expect_lo32_mask(&got, "host");
}

/// Negative control: `v_readfirstlane_b32` pair is scalar data (`Atom::Opaque` /
/// Val::I32), so pending_masks must still `lane_bit` — not treat `st.other` as a
/// live tracked mask.
#[test]
fn readfirstlane_scalar_mask_pair_still_uses_lane_bit() {
    let body = [
        0x7E0A_02C1, // v_mov_b32 v5, -1
        0x7E0C_0280, // v_mov_b32 v6, 0
        0x7E8C_0505, // v_readfirstlane_b32 s70, v5
        0x7E8E_0506, // v_readfirstlane_b32 s71, v6
        // Uniform join with an execz skip of a nop so pending_masks wires edges.
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0x7D88_00A0, // v_cmp_gt_u32 vcc, 32, v0
        0x87FE_7E6A, // s_and_b64 exec, vcc, exec
        0xBF88_0001, // s_cbranch_execz +1
        0xBF80_0000, // s_nop 0
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0xD501_0002, // v_cndmask_b32 v2, 0, 1, s[70:71]
        0x0119_0280,
    ];
    for (label, options) in [
        ("console", super::Options::default()),
        (
            "host",
            super::Options {
                no_console_flow: true,
                ..Default::default()
            },
        ),
    ] {
        let l = lower_body_options(&body, 64, 0, options).unwrap_or_else(|e| panic!("{label}: {e}"));
        let got = l.values.as_ref().unwrap().run(64, &[], false).output;
        expect_lo32_mask(&got, label);
    }
}
