//! `BAREMETAL_RT_FIRST_HIT`'s lane walk ([`super::first_hit`]) on small
//! traversals in the title's forms: the 64-bit loop with a lane-mask latch,
//! the 32-bit pair whose top-level loop takes ended lanes out of its mask,
//! and the forms it must refuse.

use std::collections::HashMap;

use crate::ir::Program;
use crate::rays::flags::{self, Analysis};
use crate::rays::taint::Prep;
use crate::rays::taint::asm::{Asm, Src::*, site};
use crate::resource::{BvhNodes, Resources};

const EXEC: u8 = 126;
const VCC: u8 = 106;

fn build(a: &Asm) -> Program {
    crate::ir::build(&a.bytes(), false, 64).unwrap()
}

/// [`flags::analyze`] of the node test at `at` with every node test of `p`
/// on title memory, the lever on (or off).
fn run(p: &Program, at: usize, on: bool) -> Analysis {
    let mut res = Resources::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name().starts_with("image_bvh") {
                res.bvh.push((
                    (b, i),
                    BvhNodes::Memory {
                        word1: 0x8000_0000,
                        word3: 0x8900_03ff,
                    },
                ));
            }
        }
    }
    crate::emit::TEST_RT_M2_PROVE_V2.set(Some(true));
    crate::emit::TEST_RT_FIRST_HIT.set(Some(on));
    let lanes = crate::structure::structure(p).ok();
    let prep = Prep::new(p, lanes.as_ref());
    let a = flags::analyze(p, &res, &prep, site(p, at)).unwrap();
    crate::emit::TEST_RT_FIRST_HIT.set(None);
    crate::emit::TEST_RT_M2_PROVE_V2.set(None);
    a
}

/// A program laid out twice: once to find its labels, once with them.
fn layout(
    mut f: impl FnMut(&mut Asm, &HashMap<&'static str, usize>, &mut HashMap<&'static str, usize>),
) -> Asm {
    let mut labels = HashMap::new();
    let mut a = Asm::default();
    f(&mut a, &HashMap::new(), &mut labels);
    let mut b = Asm::default();
    let mut again = HashMap::new();
    f(&mut b, &labels, &mut again);
    assert_eq!(labels, again);
    b
}

fn at(l: &HashMap<&'static str, usize>, name: &str) -> usize {
    l.get(name).copied().unwrap_or(0)
}

/// How the 64-bit loop's judge leaves the state after a hit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum After {
    /// `v_cndmask_b32 v29, 0, 3, vcc`: the hit ends the lane's search.
    Ends,
    /// No state: the loop goes on while there are nodes (closest hit).
    NoState,
    /// The state set back to "go on" after the hit: the lane reads the
    /// next candidate's distance.
    GoesOn,
    /// The search ends by another compare than the one that narrows.
    OtherEnd,
}

/// The title's 64-bit form (`f607780a`): a loop around one node test, the
/// judge narrowing the extent `v42` to the candidate's distance `v32` where
/// it accepts (VCC clear), and a lane-mask latch: lanes whose state is no
/// longer 3 leave `s20`, the rest go round under `s0 & s20`.
fn loop64(after: After) -> (Program, usize) {
    let mut test = 0;
    let a = layout(|a, l, out| {
        a.sop1("s_mov_b32", 20, S(EXEC));
        a.branch("s_branch", at(l, "top"));
        out.insert("back", a.at());
        a.sop2("s_and_b32", EXEC, S(0), S(20));
        out.insert("top", a.at());
        a.vop1("v_mov_b32", 29, K(3));
        test = a.bvh64(30, 40, 0);
        a.vopc("v_cmp_gt_i32", K(0), 31);
        match after {
            After::Ends => {
                a.vop3("v_cndmask_b32", 29, &[K(0), K(3), Vcc]);
            }
            After::GoesOn => {
                a.vop3("v_cndmask_b32", 29, &[K(0), K(3), Vcc]);
                a.vop1("v_mov_b32", 29, K(3));
                // The loop still goes on while it has nodes.
                a.vopc("v_cmp_ne_u32", K(0), 30);
                a.vop3("v_cndmask_b32", 29, &[K(0), K(3), Vcc]);
                a.vopc("v_cmp_gt_i32", K(0), 31);
            }
            After::OtherEnd => {
                a.vop3("v_cndmask_b32", 42, &[V(32), V(42), Vcc]);
                a.vopc("v_cmp_ne_u32", K(0), 30);
                a.vop3("v_cndmask_b32", 29, &[K(0), K(3), Vcc]);
            }
            After::NoState => {}
        }
        if after != After::OtherEnd {
            a.vop3("v_cndmask_b32", 42, &[V(32), V(42), Vcc]);
        }
        a.vop1("v_mov_b32", 40, V(30));
        a.sop1("s_mov_b32", 0, S(EXEC));
        if after == After::NoState {
            a.vopc("v_cmpx_eq_u32", K(0), 30);
        } else {
            a.vopc("v_cmpx_ne_u32", K(3), 29);
        }
        a.sop2("s_andn2_b32", 20, S(20), S(EXEC));
        a.branch("s_cbranch_scc1", at(l, "back"));
        a.end();
    });
    (build(&a), test)
}

#[test]
fn the_lane_mask_latch_ends_the_search_at_the_accepted_hit() {
    let (p, test) = loop64(After::Ends);
    let a = run(&p, test, true);
    assert!(a.first_hit, "{:?}", a.first_hit_why);
    assert_eq!(a.first_hit_why, None);
    // Off: the shipped check alone, which takes no lane-mask latch.
    let a = run(&p, test, false);
    assert!(!a.first_hit);
    assert_eq!(a.first_hit_why, None);
}

#[test]
fn a_closest_hit_loop_has_no_end_select() {
    // `32ed072b` (LaserLightShadow): the extent narrows, nothing ends the search.
    let (p, test) = loop64(After::NoState);
    let a = run(&p, test, true);
    assert!(!a.first_hit);
    assert_eq!(a.first_hit_why, Some("P0: no end select in the judge loop"));
}

#[test]
fn a_lane_that_reads_on_after_its_hit_is_refused() {
    for after in [After::GoesOn, After::OtherEnd] {
        let (p, test) = loop64(after);
        let a = run(&p, test, true);
        assert!(!a.first_hit, "{after:?}");
        assert_eq!(
            a.first_hit_why,
            Some("P1/P2: a lane that narrowed its extent tests another node of the judge loop"),
            "{after:?}"
        );
    }
}

/// How the pair's top-level loop picks its lanes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Top {
    /// `s20` loses every lane whose state is 0 after the judge loop.
    Clears,
    /// Every lane goes round the top-level loop again (a counter ends it).
    Keeps,
    /// The cleared mask goes round through a VGPR every lane writes
    /// (`v_readfirstlane_b32` of it).
    Broadcast,
    /// The same, but only the lanes that ended write the cleared mask: the
    /// first active lane may be one that holds the old one.
    Stale,
}

/// The title's 32-bit pair (`17829ac7`, reduced): a top-level loop under
/// `exec = s20` around the top test (extent `v41`), a judge loop with a
/// lane-mask latch around the judge test (extent `v45`, narrowed to the
/// candidate's `v52`), the narrowed extent handed back to the top test.
fn pair(top: Top) -> (Program, usize, usize) {
    let (mut t, mut j) = (0, 0);
    let a = layout(|a, l, out| {
        a.sop1("s_mov_b32", 20, S(EXEC));
        a.sop1("s_mov_b32", 25, K(0));
        out.insert("outer", a.at());
        a.sop1("s_mov_b32", EXEC, S(20));
        a.branch("s_cbranch_execz", at(l, "done"));
        t = a.bvh(34, 40, 0);
        a.vop1("v_mov_b32", 45, V(41));
        a.vop1("v_mov_b32", 44, V(34));
        a.vop1("v_mov_b32", 29, K(3));
        a.sop1("s_mov_b32", 24, S(EXEC));
        a.sop1("s_mov_b32", 23, S(EXEC));
        a.branch("s_branch", at(l, "inner"));
        out.insert("inner_back", a.at());
        a.sop2("s_and_b32", EXEC, S(0), S(23));
        out.insert("inner", a.at());
        j = a.bvh(50, 44, 0);
        a.vopc("v_cmp_gt_i32", K(0), 51);
        a.vop3("v_cndmask_b32", 29, &[K(0), K(3), Vcc]);
        a.vop3("v_cndmask_b32", 45, &[V(52), V(45), Vcc]);
        a.vop1("v_mov_b32", 44, V(50));
        a.sop1("s_mov_b32", 0, S(EXEC));
        a.vopc("v_cmpx_ne_u32", K(3), 29);
        a.sop2("s_andn2_b32", 23, S(23), S(EXEC));
        a.branch("s_cbranch_scc1", at(l, "inner_back"));
        a.sop1("s_mov_b32", EXEC, S(24));
        a.vop1("v_mov_b32", 41, V(45));
        match top {
            Top::Clears => {
                a.vopc("v_cmp_eq_u32", K(0), 29);
                a.sop2("s_andn2_b32", 20, S(20), S(VCC));
                a.branch("s_cbranch_scc1", at(l, "outer"));
            }
            Top::Keeps => {
                a.sop2("s_add_u32", 25, S(25), K(1));
                a.sopc("s_cmp_lt_u32", S(25), K(8));
                a.branch("s_cbranch_scc1", at(l, "outer"));
            }
            Top::Broadcast | Top::Stale => {
                a.vop1("v_mov_b32", 31, S(20));
                a.vopc("v_cmp_eq_u32", K(0), 29);
                a.sop2("s_andn2_b32", 26, S(20), S(VCC));
                if top == Top::Stale {
                    // Only the lanes that ended (`L` among them) write it.
                    a.sop1("s_and_saveexec_b32", 27, S(VCC));
                    a.branch("s_cbranch_execz", at(l, "stale"));
                }
                a.vop1("v_mov_b32", 31, S(26));
                if top == Top::Stale {
                    out.insert("stale", a.at());
                    a.sop1("s_mov_b32", EXEC, S(27));
                }
                a.vop1("v_readfirstlane_b32", 20, V(31));
                a.sopc("s_cmp_lg_u32", S(20), K(0));
                a.branch("s_cbranch_scc1", at(l, "outer"));
            }
        }
        out.insert("done", a.at());
        a.end();
    });
    (build(&a), t, j)
}

#[test]
fn the_pairs_top_loop_takes_ended_lanes_out_of_its_mask() {
    let (p, top, judge) = pair(Top::Clears);
    for test in [top, judge] {
        let a = run(&p, test, true);
        assert!(a.first_hit, "{test:#x}: {:?}", a.first_hit_why);
    }
}

#[test]
fn a_mask_every_active_lane_broadcasts_is_followed() {
    let (p, top, judge) = pair(Top::Broadcast);
    for test in [top, judge] {
        let a = run(&p, test, true);
        assert!(a.first_hit, "{test:#x}: {:?}", a.first_hit_why);
    }
}

#[test]
fn a_top_loop_that_keeps_ended_lanes_is_refused() {
    for form in [Top::Keeps, Top::Stale] {
        let (p, top, judge) = pair(form);
        for test in [top, judge] {
            let a = run(&p, test, true);
            assert!(!a.first_hit, "{form:?} {test:#x}");
            assert_eq!(
                a.first_hit_why,
                Some("P3: a lane that narrowed its extent tests a node after the judge loop"),
                "{form:?} {test:#x}"
            );
        }
    }
}

/// How the pair's top-level mask goes round through lane 5 of a VGPR
/// (`v_writelane_b32` / `v_readlane_b32`, the title's shared stack; the lane
/// read is a register's, as the title's stack index is: a VGPR used with
/// constant lanes alone is a parked scalar, `ir.rs` `unspill`, and no lane
/// read is left of it).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Slot {
    /// The cleared mask written and read where every lane runs.
    Whole,
    /// The lanes that go on write the old mask back in a block the ended
    /// lanes skip: the wave runs that block while one lane goes on.
    Rewritten,
    /// The cleared mask read from a `v_mov_b32` copy, which only the lanes
    /// of EXEC take: lane 5 holds all ones where it is not one of them.
    Copied,
}

/// [`pair`] with its top-level mask kept in a lane ([`Slot`]).
fn pair_slot(slot: Slot) -> (Program, usize, usize) {
    let (mut t, mut j) = (0, 0);
    let a = layout(|a, l, out| {
        a.sop1("s_mov_b32", 20, S(EXEC));
        a.sop1("s_mov_b32", 28, K(5));
        a.vop3("v_writelane_b32", 32, &[K(-1), K(5)]);
        out.insert("outer", a.at());
        a.sop1("s_mov_b32", EXEC, S(20));
        a.branch("s_cbranch_execz", at(l, "done"));
        t = a.bvh(34, 40, 0);
        a.vop1("v_mov_b32", 45, V(41));
        a.vop1("v_mov_b32", 44, V(34));
        a.vop1("v_mov_b32", 29, K(3));
        a.sop1("s_mov_b32", 24, S(EXEC));
        a.sop1("s_mov_b32", 23, S(EXEC));
        a.branch("s_branch", at(l, "inner"));
        out.insert("inner_back", a.at());
        a.sop2("s_and_b32", EXEC, S(0), S(23));
        out.insert("inner", a.at());
        j = a.bvh(50, 44, 0);
        a.vopc("v_cmp_gt_i32", K(0), 51);
        a.vop3("v_cndmask_b32", 29, &[K(0), K(3), Vcc]);
        a.vop3("v_cndmask_b32", 45, &[V(52), V(45), Vcc]);
        a.vop1("v_mov_b32", 44, V(50));
        a.sop1("s_mov_b32", 0, S(EXEC));
        a.vopc("v_cmpx_ne_u32", K(3), 29);
        a.sop2("s_andn2_b32", 23, S(23), S(EXEC));
        a.branch("s_cbranch_scc1", at(l, "inner_back"));
        a.sop1("s_mov_b32", EXEC, S(24));
        a.vop1("v_mov_b32", 41, V(45));
        a.vopc("v_cmp_eq_u32", K(0), 29);
        a.sop2("s_andn2_b32", 26, S(20), S(VCC));
        a.vop3("v_writelane_b32", 31, &[S(26), K(5)]);
        let from = match slot {
            Slot::Whole => 31,
            Slot::Rewritten => {
                a.vopc("v_cmp_ne_u32", K(0), 29);
                a.sop1("s_and_saveexec_b32", 27, S(VCC));
                a.branch("s_cbranch_execz", at(l, "skip"));
                a.vop3("v_writelane_b32", 31, &[S(20), K(5)]);
                out.insert("skip", a.at());
                a.sop1("s_mov_b32", EXEC, S(27));
                31
            }
            Slot::Copied => {
                a.vop1("v_mov_b32", 32, V(31));
                32
            }
        };
        a.vop3("v_readlane_b32", 20, &[V(from), S(28)]);
        a.sopc("s_cmp_lg_u32", S(20), K(0));
        a.branch("s_cbranch_scc1", at(l, "outer"));
        out.insert("done", a.at());
        a.end();
    });
    let p = build(&a);
    // (the lane read is there: the VGPR is no parked scalar)
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_readlane_b32"));
    (p, t, j)
}

#[test]
fn a_mask_through_a_lane_every_lane_writes_is_followed() {
    let (p, top, judge) = pair_slot(Slot::Whole);
    for test in [top, judge] {
        let a = run(&p, test, true);
        assert!(a.first_hit, "{test:#x}: {:?}", a.first_hit_why);
    }
}

#[test]
fn a_lane_written_where_the_ended_lane_is_not_or_copied_under_exec_is_not_followed() {
    for form in [Slot::Rewritten, Slot::Copied] {
        let (p, top, judge) = pair_slot(form);
        for test in [top, judge] {
            let a = run(&p, test, true);
            assert!(!a.first_hit, "{form:?} {test:#x}");
            assert_eq!(
                a.first_hit_why,
                Some("P3: a lane that narrowed its extent tests a node after the judge loop"),
                "{form:?} {test:#x}"
            );
        }
    }
}

/// The shipped form (a `vccnz` latch on state == 3, which `Cx::end_of_search`
/// reads): the state ends where the judge accepts, or only where no node is
/// left (`v30 == 0`) while the judge narrows and goes on (a closest hit).
fn latch64(ends_on_the_hit: bool) -> (Program, usize) {
    let mut test = 0;
    let a = layout(|a, l, out| {
        a.branch("s_branch", at(l, "top"));
        out.insert("top", a.at());
        a.vop1("v_mov_b32", 29, K(3));
        test = a.bvh64(30, 40, 0);
        a.vopc("v_cmp_gt_i32", K(0), 31);
        if ends_on_the_hit {
            a.vop3("v_cndmask_b32", 29, &[K(0), K(3), Vcc]);
        }
        a.vop3("v_cndmask_b32", 42, &[V(32), V(42), Vcc]);
        a.vop1("v_mov_b32", 40, V(30));
        if !ends_on_the_hit {
            a.vopc("v_cmp_ne_u32", K(0), 30);
            a.vop3("v_cndmask_b32", 29, &[K(0), K(3), Vcc]);
        }
        a.vopc("v_cmp_eq_u32", K(3), 29);
        a.branch("s_cbranch_vccnz", at(l, "top"));
        a.end();
    });
    (build(&a), test)
}

#[test]
fn the_walk_is_asked_where_the_shipped_check_reads_an_end_too() {
    // The end is the accepted hit's: both agree.
    let (p, test) = latch64(true);
    assert!(run(&p, test, false).first_hit);
    let a = run(&p, test, true);
    assert!(a.first_hit, "{:?}", a.first_hit_why);
    // The end is "no node left": the shipped check reads the same form (a
    // first hit without the lever, as before it), the walk refuses it.
    let (p, test) = latch64(false);
    assert!(run(&p, test, false).first_hit);
    let a = run(&p, test, true);
    assert!(!a.first_hit);
    assert_eq!(
        a.first_hit_why,
        Some("P1/P2: a lane that narrowed its extent tests another node of the judge loop")
    );
}

#[test]
fn the_lever_reads_one_and_nothing_else() {
    use crate::emit::rt_first_hit_for;
    assert!(rt_first_hit_for(Some("1")));
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("on"),
        Some("true"),
        Some(" 1"),
        Some("1 "),
    ] {
        assert!(!rt_first_hit_for(off), "{off:?}");
    }
}
