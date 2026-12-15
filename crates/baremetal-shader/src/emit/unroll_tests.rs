//! Pins for `unroll.rs`: a title barrier in a loop of a constant trip count, unrolled, on
//! hand-assembled programs.

use super::unroll::barrier_loops;
use super::{Options, lower};
use crate::ShaderError;
use crate::dxbc::Container;
use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_NOP: u32 = 0xBF80_0000;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A wave64 program of `threads` lanes with LDS, as the native host translates it.
fn emit(words: &[u32], threads: u32) -> Result<super::HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 5,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | 5 << 1, threads: [threads, 1, 1] }),
        code: bytes(words),
    };
    let p = ir::build(&native.code, true, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let c = Container::parse(&empty)?;
    super::emit_with(&c, &native, &p, &st, &io, &res, Options { wave32_host: true, ..Options::default() })
}

/// `s33` counts from `start` to 2 around a barrier and, in the lanes below 40, an LDS add of a
/// whole-wave vote (a cross-lane operation in divergent code: the scheduled form, which puts a
/// group barrier only where every thread arrives once).
fn counted(start: u32, limit_word: u32) -> Vec<u32> {
    vec![
        0xBEA1_0300 | start, // s_mov_b32 s33, start
        0x7E02_0280,         // v_mov_b32 v1, 0
        0x7E04_0281,         // v_mov_b32 v2, 1
        // loop (byte 12):
        0xBE9C_047E, // s_mov_b64 s[28:29], exec
        0x7DA8_00A8, // v_cmpx_gt_u32 exec, 40, v0
        0xBF88_0005, // s_cbranch_execz over the add
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE82_106A, // s_bcnt1_i32_b64 s2, vcc
        0x7E04_0202, // v_mov_b32 v2, s2
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0xBEFE_041C, // s_mov_b64 exec, s[28:29]
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x8121_8121, // s_add_i32 s33, s33, 1
        limit_word,  // s_cmp_eq_u32 s33, 2 (or another compare)
        0xBF84_FFF2, // s_cbranch_scc0 loop
        S_ENDPGM,
    ]
}

const CMP_EQ_2: u32 = 0xBF06_8221; // s_cmp_eq_u32 s33, 2

#[test]
fn a_counted_loop_with_a_barrier_is_copied_once_a_trip() {
    let w = counted(0x80, CMP_EQ_2); // s33 = 0: two trips
    let got = barrier_loops(&bytes(&w), true, 16).expect("unrolled");
    let mut want = w[..3].to_vec();
    for _ in 0..2 {
        want.extend(&w[3..17]);
        *want.last_mut().unwrap() = S_NOP;
    }
    want.push(S_ENDPGM);
    assert_eq!(got, bytes(&want));
    // s33 = 1: one trip, the back branch dropped.
    let one = barrier_loops(&bytes(&counted(0x81, CMP_EQ_2)), true, 16).expect("unrolled");
    assert_eq!(one.len(), w.len() * 4);
}

/// [`counted`] with `start` in place of its first word and `step` in place of its `s_add_i32`.
fn stepped(start: u32, step: u32, limit_word: u32) -> Vec<u32> {
    let mut w = counted(0x80, limit_word);
    w[0] = start;
    w[14] = step;
    w
}

#[test]
fn a_loop_halving_its_counter_is_copied_once_a_trip() {
    // From 512 by `s_lshr_b32` until 0: 10 trips (more than 8, the limit before #288).
    let lshr = stepped(0xB021_0200, 0x9021_8121, 0xBF06_8021);
    // From 48 by `s_ashr_i32` while not below 6: 4 trips.
    let ashr = stepped(0xBEA1_03B0, 0x9121_8121, 0xBF04_8621);
    for (w, trips) in [(lshr, 10), (ashr, 4)] {
        let got = barrier_loops(&bytes(&w), true, 16).expect("unrolled");
        let mut want = w[..3].to_vec();
        for _ in 0..trips {
            want.extend(&w[3..17]);
            *want.last_mut().unwrap() = S_NOP;
        }
        want.push(S_ENDPGM);
        assert_eq!(got, bytes(&want), "{trips} trips");
    }
    // An arithmetic shift of a negative counter keeps its sign: -16 >> 1 is below 6 at once (one
    // trip), where a logical shift would make it huge.
    let negative = stepped(0xBEA1_03D0, 0x9121_8121, 0xBF04_8621); // s_mov_b32 s33, -16
    let one = barrier_loops(&bytes(&negative), true, 16).expect("unrolled");
    assert_eq!(one.len(), negative.len() * 4);
}

/// Whether the IR made copies of a block (they share its offset): a loop with two entries.
fn ir_copies(words: &[u32]) -> bool {
    let p = ir::build(&bytes(words), true, 16).expect("built");
    let mut offsets: Vec<usize> = p.blocks.iter().map(|b| b.offset).collect();
    offsets.sort_unstable();
    offsets.windows(2).any(|w| w[0] == w[1])
}

#[test]
fn a_two_entry_loop_before_a_barrier_loop_leaves_it_unrolled() {
    // A loop entered both at its top and in its middle (`s_cbranch_scc1` on a user SGPR into it),
    // which the IR gives one entry by copying blocks, then [`counted`]'s barrier loop of two trips.
    // Before #288 any such copy in the program stopped all unrolling.
    let mut w = vec![
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1 b
        0x8122_8122, // a: s_add_i32 s34, s34, 1
        0x8123_8123, // b: s_add_i32 s35, s35, 1
        0xBF0A_8423, // s_cmp_lt_u32 s35, 4
        0xBF85_FFFC, // s_cbranch_scc1 a
    ];
    let barrier = counted(0x80, CMP_EQ_2);
    w.extend(&barrier);
    assert!(ir_copies(&w), "the first loop has two entries");
    let got = barrier_loops(&bytes(&w), true, 16).expect("the barrier loop is unrolled");
    assert_eq!(got.len(), (w.len() + 14) * 4, "two trips: one more copy of the 14-word body");
}

#[test]
fn a_barrier_loop_entered_in_its_middle_is_kept() {
    // [`counted`]'s barrier loop, with the counter set before a branch that enters the loop at its
    // `s_mov_b64 exec, s[28:29]` as well as at its top: the IR copies the loop's own blocks, whose
    // counters it would then read from either entry. Such a loop is not unrolled. (Today `trips`
    // refuses this one too, so the test pins the outcome, not `unroll_one`'s check alone.)
    let c = counted(0x80, CMP_EQ_2);
    let mut w = vec![
        c[0],        // s_mov_b32 s33, 0
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_000A, // s_cbranch_scc1 into the loop (its `s_mov_b64 exec, s[28:29]`)
    ];
    w.extend(&c[1..]);
    assert_eq!(w[13], 0xBEFE_041C, "the branch target");
    assert!(ir_copies(&w), "the barrier loop has two entries");
    assert_eq!(barrier_loops(&bytes(&w), true, 16), None);
}

#[test]
fn a_loop_whose_trips_are_not_constant_is_kept() {
    // s33 starts at the user SGPR s4 (`s_mov_b32 s33, s4`): each group may differ.
    let mut w = counted(0, CMP_EQ_2);
    w[0] = 0xBEA1_0304;
    assert_eq!(barrier_loops(&bytes(&w), true, 16), None);
    // `s_cmp_eq_u32 s33, 64` from 0: more trips than are copied.
    assert_eq!(barrier_loops(&bytes(&counted(0x80, 0xBF06_C021)), true, 16), None);
}

#[test]
fn a_counted_barrier_loop_in_a_group_of_two_console_waves_translates() {
    let w = counted(0x80, CMP_EQ_2);
    // Refused as before when the loop is not unrolled (its trip count is the user SGPR s4).
    let mut open = w.clone();
    open[0] = 0xBEA1_0304;
    let refused = emit(&open, 128).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(refused.contains(lower::UNPROVED_TITLE_BARRIER), "{refused}");
    emit(&w, 128).expect("translates unrolled");
}

