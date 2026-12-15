//! `BAREMETAL_RT_M2_PROVE_V2`'s proofs on small traversal loops in the
//! title's forms: the pointer a loop-carried phi (the sentinel before the
//! loop, the node test's result after), the flags dword loaded under the
//! title's node kind test.

use crate::ir::{Program, Reg, Value};
use crate::rays::flags::{self, Analysis, Cull, Opacity, SiteFlags};
use crate::rays::taint::Prep;
use crate::rays::taint::asm::{Asm, Src::*, site};
use crate::resource::{BvhNodes, Resources};

/// `s_mov_b32 exec_lo, …` / `exec_lo` as an operand (wave32).
const EXEC: u8 = 126;
/// VCC's low dword.
const VCC: u8 = 106;
/// Why the fold refuses a flags dword it does not prove.
const NOT_FLAGS: &str = "a flag word from a dword that is not the instance's flags";

fn build(a: &Asm) -> Program {
    crate::ir::build(&a.bytes(), false, 64).unwrap()
}

fn title_memory(p: &Program, at: usize) -> Resources {
    let mut res = Resources::default();
    res.bvh.push((
        site(p, at),
        BvhNodes::Memory {
            word1: 0x8000_0000,
            word3: 0x8900_03ff,
        },
    ));
    res
}

/// [`flags::analyze`] and [`flags::site_flags`] of the node test at `at`,
/// with the V2 proofs on or off.
fn run(p: &Program, at: usize, v2: bool) -> (Analysis, Option<SiteFlags>) {
    crate::emit::TEST_RT_M2_PROVE_V2.set(Some(v2));
    let res = title_memory(p, at);
    let lanes = crate::structure::structure(p).ok();
    let prep = Prep::new(p, lanes.as_ref());
    let a = flags::analyze(p, &res, &prep, site(p, at)).unwrap();
    let f = flags::site_flags(p, &res, &prep, site(p, at));
    crate::emit::TEST_RT_M2_PROVE_V2.set(None);
    (a, f)
}

/// `body`, skipped by `branch` (`s_cbranch_execz`, `vccnz`) to its end.
fn skip(a: &mut Asm, branch: &str, body: impl FnOnce(&mut Asm)) {
    let start = a.at() + 4;
    let mut b = Asm::default();
    body(&mut b);
    a.branch(branch, start + b.at());
    a.words.extend(&b.words);
}

/// `s_mov_b32 s[save], exec_lo; v_cmpx_<cmp> exec, k, v[x]`, `body` under
/// it (`s_cbranch_execz` past it), `s_mov_b32 exec_lo, s[save]`.
fn guarded(a: &mut Asm, save: u8, cmp: &str, k: i32, x: u8, body: impl FnOnce(&mut Asm)) {
    a.sop1("s_mov_b32", save, S(EXEC));
    a.vopc(cmp, K(k), x);
    skip(a, "s_cbranch_execz", body);
    a.sop1("s_mov_b32", EXEC, S(save));
}

/// The title's flag word from the instance flags dword `v[flags]`, as the
/// shadow programs make it (back faces culled, the instance's opacity),
/// inserted into `v7`.
fn flag_word(a: &mut Asm, flags: u8) {
    a.vop2("v_lshrrev_b32", 2, K(24), flags);
    a.vop2("v_xor_b32", 3, K(1), 2);
    a.vop3("v_bfe_i32", 3, &[V(3), K(0), K(2)]);
    a.vop2("v_and_b32", 4, K(1), 3);
    a.vop2("v_mul_i32_i24", 5, V(3), 4);
    a.vop2("v_mul_i32_i24", 5, K(1), 5);
    a.vop2("v_and_b32", 5, K(3), 5);
    a.vop2("v_and_b32", 6, K(12), 2);
    a.vop2("v_or_b32", 5, V(6), 5);
    a.vop2("v_lshlrev_b32", 5, K(2), 5);
    a.vop3("v_bfi_b32", 7, &[K(60), V(5), V(8)]);
}

/// `v[dst] = ((v[p] >> 3) << 6) | 48`: the instance node's metadata address
/// of pointer `v[p]` (the high dword `v[dst + 1]` an input).
fn node_address(a: &mut Asm, dst: u8, p: u8) {
    a.vop2("v_lshrrev_b32", dst, K(3), p);
    a.vop2("v_lshlrev_b32", dst, K(6), dst);
    a.vop2("v_or_b32", dst, K(48), dst);
}

/// Where the mixed loop's flags dword comes from and what guards it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Case {
    /// `(P & 7) == 6` by `v_cmpx_eq_u32`, the load and the word under it.
    Eq,
    /// The title's form: `(P & 6) == 6`, then `(P & 7) != 7` nested.
    Split,
    /// No kind test: a pointer of any kind (a forged one, the sentinel).
    NoGuard,
    /// `(P & 6) == 6` only: kind 7 (the sentinel's) passes it.
    HalfSplit,
    /// `(P & 7) == 5`.
    WrongKind,
    /// `(P & 7) != 6`.
    Inverted,
    /// The kind of `v28`, an input, not of the pointer.
    OtherReg,
    /// The guard's block is empty; the load and word come after it.
    OtherPath,
    /// The word made first, the kind tested after it.
    After,
    /// Under the guard, the pointer moves on (`v29 = min(v30, v28)`) before
    /// the load.
    StaleP,
    /// The load's address is `v20 | 48`, `v20` an input.
    UnrelatedBase,
    /// The load's address `v21 != 0 ? node : v25`.
    SelectBase,
    /// The dword loaded at the end of the round by the round's pointer; the
    /// word made at the top of the next under its pointer's kind test.
    EarlierRound,
}

/// The pointer register: `-1` before the loop, the node test's `v30` at its
/// end.
const P: u8 = 29;

/// A per-lane traversal loop around a 64-bit node test in case `c`: the
/// literal mask `0xd5` (a load the V1 rule proves), the flag word into `v7`,
/// DXR's short circuit, the search ending where the judge accepts. The node
/// test's byte.
fn mixed(c: Case) -> (Program, usize) {
    let mut a = Asm::default();
    a.vop1("v_mov_b32", 60, K(3));
    a.vop1("v_mov_b32", P, K(-1));
    let top = a.at();
    let test = a.bvh64(30, 40, 0);
    a.global("global_load_dword", 9, 22, 0, 48);
    a.vop2("v_and_b32", 10, Lit(0xd500_0000), 9);
    a.vopc("v_cmp_ne_u32", K(0), 10);
    let kind_of = if c == Case::OtherReg { 28 } else { P };
    a.vop2("v_and_b32", 36, K(7), kind_of);
    a.vop2("v_and_b32", 37, K(6), kind_of);
    let load_and_word = |a: &mut Asm| {
        if c == Case::StaleP {
            // Another pointer, one M1's rule does not prove either.
            a.vop2("v_min_u32", P, V(30), 28);
        }
        match c {
            Case::UnrelatedBase => {
                a.vop2("v_or_b32", 20, K(48), 20);
            }
            Case::SelectBase => {
                node_address(a, 20, P);
                a.vopc("v_cmp_ne_u32", K(0), 21);
                a.vop3("v_cndmask_b32", 20, &[V(25), V(20), Vcc]);
            }
            _ => node_address(a, 20, P),
        }
        a.global("global_load_dwordx2", 1, 20, 0, 0);
        flag_word(a, 2);
    };
    let nothing = |a: &mut Asm| {
        a.vop1("v_mov_b32", 11, K(0));
    };
    match c {
        Case::Eq | Case::OtherReg | Case::StaleP | Case::UnrelatedBase | Case::SelectBase => {
            guarded(&mut a, 0, "v_cmpx_eq_u32", 6, 36, load_and_word)
        }
        Case::WrongKind => guarded(&mut a, 0, "v_cmpx_eq_u32", 5, 36, load_and_word),
        Case::Inverted => guarded(&mut a, 0, "v_cmpx_ne_u32", 6, 36, load_and_word),
        Case::Split => guarded(&mut a, 0, "v_cmpx_eq_u32", 6, 37, |a| {
            guarded(a, 1, "v_cmpx_ne_u32", 7, 36, load_and_word)
        }),
        Case::HalfSplit => guarded(&mut a, 0, "v_cmpx_eq_u32", 6, 37, load_and_word),
        Case::NoGuard => load_and_word(&mut a),
        Case::OtherPath => {
            guarded(&mut a, 0, "v_cmpx_eq_u32", 6, 36, nothing);
            load_and_word(&mut a);
        }
        Case::After => {
            load_and_word(&mut a);
            guarded(&mut a, 0, "v_cmpx_eq_u32", 6, 36, nothing);
        }
        Case::EarlierRound => guarded(&mut a, 0, "v_cmpx_eq_u32", 6, 36, |a| flag_word(a, 2)),
    }
    // The judge: face culling, DXR's opaque short circuit, the end of search.
    a.vop3("v_bfe_i32", 12, &[V(7), K(2), K(2)]);
    a.vop2("v_mul_i32_i24", 12, V(31), 12);
    a.vopc("v_cmp_gt_i32", K(0), 12);
    a.global("global_load_dword", 13, 24, 0, 48);
    a.vop3("v_bfe_u32", 11, &[V(7), K(4), K(2)]);
    a.vop3("v_and_or_b32", 14, &[V(13), K(1), V(11)]);
    a.vopc("v_cmp_ne_u32", K(1), 14);
    a.vop3("v_cndmask_b32", 60, &[K(0), K(3), Vcc]);
    if c == Case::EarlierRound {
        node_address(&mut a, 20, P);
        a.global("global_load_dwordx2", 1, 20, 0, 0);
    }
    a.vop1("v_mov_b32", P, V(30));
    a.vopc("v_cmp_eq_u32", K(3), 60);
    a.branch("s_cbranch_vccnz", top);
    a.end();
    (build(&a), test)
}

/// The flags dword proven, the word folded to DXR's rows: back faces culled,
/// the instance's opacity, the mask, the opaque path.
fn assert_proven(c: Case) {
    let (p, test) = mixed(c);
    let (a, f) = run(&p, test, true);
    assert!(!a.why.contains(&NOT_FLAGS), "{c:?}: {:?}", a.why);
    assert_eq!(
        (a.cull, a.opacity, a.mask),
        (Some(Cull::Back), Some(Opacity::None), Some(0xd5)),
        "{c:?}: {:?}",
        a.why
    );
    let f = f.unwrap();
    assert!(f.opaque_path, "{c:?}");
    assert_eq!(f.ray_flags & flags::ray::FORCE_NON_OPAQUE, 0, "{c:?}");
}

/// The flags dword not proven: M1's query.
fn assert_refused(c: Case) {
    let (p, test) = mixed(c);
    let (a, f) = run(&p, test, true);
    assert!(a.why.contains(&NOT_FLAGS), "{c:?}: {:?}", a.why);
    assert_eq!(a.cull, None, "{c:?}");
    assert!(f.is_none_or(|f| !f.opaque_path), "{c:?}: {f:?}");
}

#[test]
fn the_titles_kind_test_proves_the_flags_dword_of_a_loop_carried_pointer() {
    for c in [Case::Eq, Case::Split] {
        // M1's rule never holds for a pointer that is the sentinel before
        // the loop.
        let (p, test) = mixed(c);
        let (a, f) = run(&p, test, false);
        assert!(a.why.contains(&NOT_FLAGS), "{c:?}: {:?}", a.why);
        assert!(f.is_none_or(|f| !f.opaque_path));
        assert_proven(c);
    }
}

#[test]
fn a_pointer_of_any_kind_is_no_instance() {
    // No test at all, half of the title's test (kind 7 passes), another
    // kind, the other polarity.
    for c in [Case::NoGuard, Case::HalfSplit, Case::WrongKind, Case::Inverted] {
        assert_refused(c);
    }
}

#[test]
fn the_kind_test_must_guard_the_insert_of_the_loaded_pointer() {
    // Another register's kind; a guard on another path; a guard after the
    // word; the pointer moved on between the test and the load.
    for c in [Case::OtherReg, Case::OtherPath, Case::After, Case::StaleP] {
        assert_refused(c);
    }
}

#[test]
fn the_address_must_be_the_tested_pointers_node_alone() {
    // An unrelated base; a select of another address in some lanes; the
    // last round's dword (a loop header's phi: its pointer is another).
    for c in [Case::UnrelatedBase, Case::SelectBase, Case::EarlierRound] {
        assert_refused(c);
    }
}

/// How the 32-bit loop's pointer and address are made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shared {
    /// The title's form: a scalar pointer, `v_cndmask_b32 node, node | 48`
    /// on its kind, the broadcast, a scalar load; the word where the wave
    /// skipped no lane of another kind.
    Title,
    /// The pointer a VGPR: the broadcast is the first lane's node.
    VectorPointer,
    /// A VGPR base under the broadcast.
    VectorBase,
    /// The select on an input's mask, not on the kind.
    OtherSelect,
    /// The broadcast under an EXEC an unrelated lane test narrowed (to no
    /// lane, maybe: it then reads lane 0), restored before the word.
    NarrowBroadcast,
}

/// A wave-coherent loop: pointer `s40` (`-1` before, the node test's first
/// lane after), its kind in `s10`, the flags dword `s5` of a scalar load.
fn shared(c: Shared) -> (Program, usize) {
    let mut a = Asm::default();
    a.vop1("v_mov_b32", 60, K(3));
    a.sop1("s_mov_b32", 40, K(-1));
    a.vop1("v_mov_b32", P, K(-1));
    let top = a.at();
    let test = a.bvh64(30, 40, 0);
    a.global("global_load_dword", 9, 22, 0, 48);
    a.vop2("v_and_b32", 10, Lit(0xd500_0000), 9);
    a.vopc("v_cmp_ne_u32", K(0), 10);
    a.sop2("s_and_b32", 10, S(40), K(7));
    if c == Shared::VectorPointer {
        a.vop2("v_lshrrev_b32", 44, K(3), P);
        a.vop2("v_lshlrev_b32", 44, K(6), 44);
        a.vop2("v_or_b32", 44, K(48), 44);
        a.vop1("v_readfirstlane_b32", 4, V(44));
    } else {
        a.sop2("s_lshr_b32", 4, S(40), K(3));
        a.sop1("s_mov_b32", 5, K(0));
        a.sop2("s_lshl_b64", 4, S(4), K(6));
        if c == Shared::VectorBase {
            a.vop2("v_add_nc_u32", 45, S(4), 46);
            a.vop1("v_mov_b32", 46, V(45));
            a.vop1("v_readfirstlane_b32", 2, V(46));
        } else {
            a.sop2("s_add_u32", 2, S(4), S(50));
        }
        a.sop2("s_addc_u32", 3, S(5), S(51));
        a.sop2("s_or_b32", 4, S(2), K(48));
        a.sopc("s_cmp_eq_u32", S(10), K(6));
        a.vop1("v_mov_b32", 36, S(4));
        a.sop2("s_cselect_b32", 9, S(EXEC), K(0));
        if c == Shared::OtherSelect {
            a.vopc("v_cmp_ne_u32", K(0), 21);
            a.sop1("s_mov_b32", 9, S(VCC));
        }
        a.sop1("s_mov_b32", 5, S(3));
        a.vop3("v_cndmask_b32", 36, &[S(2), V(36), S(9)]);
        if c == Shared::NarrowBroadcast {
            a.sop1("s_mov_b32", 11, S(EXEC));
            a.vopc("v_cmpx_ne_u32", K(0), 21);
        }
        a.vop1("v_readfirstlane_b32", 4, V(36));
        if c == Shared::NarrowBroadcast {
            a.sop1("s_mov_b32", EXEC, S(11));
        }
    }
    a.smem("s_load_dwordx4", 4, 4, 0);
    // The wave goes on to the word only where no lane skipped the kind test.
    a.sop2("s_andn2_b32", VCC, S(EXEC), S(9));
    if c == Shared::VectorPointer {
        a.sopc("s_cmp_eq_u32", S(10), K(6));
        a.sop2("s_cselect_b32", 9, S(EXEC), K(0));
        a.sop2("s_andn2_b32", VCC, S(EXEC), S(9));
    }
    skip(&mut a, "s_cbranch_vccnz", |a| {
        a.vop1("v_mov_b32", 2, S(5));
        flag_word(a, 2);
    });
    a.vop3("v_bfe_i32", 12, &[V(7), K(2), K(2)]);
    a.vop2("v_mul_i32_i24", 12, V(31), 12);
    a.vopc("v_cmp_gt_i32", K(0), 12);
    a.global("global_load_dword", 13, 24, 0, 48);
    a.vop3("v_bfe_u32", 11, &[V(7), K(4), K(2)]);
    a.vop3("v_and_or_b32", 14, &[V(13), K(1), V(11)]);
    a.vopc("v_cmp_ne_u32", K(1), 14);
    a.vop3("v_cndmask_b32", 60, &[K(0), K(3), Vcc]);
    a.vop1("v_readfirstlane_b32", 40, V(30));
    a.vop1("v_mov_b32", P, V(30));
    a.vopc("v_cmp_eq_u32", K(3), 60);
    a.branch("s_cbranch_vccnz", top);
    a.end();
    (build(&a), test)
}

#[test]
fn the_wave_coherent_forms_scalar_load_is_proven_by_its_pointers_kind() {
    let (p, test) = shared(Shared::Title);
    let (a, f) = run(&p, test, false);
    assert!(a.why.contains(&NOT_FLAGS), "{:?}", a.why);
    assert!(f.is_none_or(|f| !f.opaque_path));
    let (a, f) = run(&p, test, true);
    assert_eq!((a.cull, a.opacity), (Some(Cull::Back), Some(Opacity::None)), "{:?}", a.why);
    assert!(f.unwrap().opaque_path);
}

#[test]
fn a_broadcast_address_needs_the_waves_one_pointer_and_base() {
    for c in [Shared::VectorPointer, Shared::VectorBase, Shared::OtherSelect, Shared::NarrowBroadcast] {
        let (p, test) = shared(c);
        let (a, _) = run(&p, test, true);
        assert!(a.why.contains(&NOT_FLAGS), "{c:?}: {:?}", a.why);
        assert_eq!(a.cull, None, "{c:?}");
    }
}

/// The mixed loop under `(P & 7) == 6` with the instance mask tested by
/// `mask` on the dword at byte 48 of the pointer's node (`v1`); no literal
/// mask beside it.
fn masked(mask: impl Fn(&mut Asm)) -> (Program, usize) {
    let mut a = Asm::default();
    a.vop1("v_mov_b32", 60, K(3));
    a.vop1("v_mov_b32", P, K(-1));
    // The ray's mask, made before the traversal.
    a.vop1("v_readfirstlane_b32", 52, V(19));
    let top = a.at();
    let test = a.bvh64(30, 40, 0);
    a.vop2("v_and_b32", 36, K(7), P);
    guarded(&mut a, 0, "v_cmpx_eq_u32", 6, 36, |a| {
        node_address(a, 20, P);
        a.global("global_load_dwordx2", 1, 20, 0, 0);
        mask(a);
        flag_word(a, 2);
    });
    a.vop3("v_bfe_i32", 12, &[V(7), K(2), K(2)]);
    a.vop2("v_mul_i32_i24", 12, V(31), 12);
    a.vopc("v_cmp_gt_i32", K(0), 12);
    a.global("global_load_dword", 13, 24, 0, 48);
    a.vop3("v_bfe_u32", 11, &[V(7), K(4), K(2)]);
    a.vop3("v_and_or_b32", 14, &[V(13), K(1), V(11)]);
    a.vopc("v_cmp_ne_u32", K(1), 14);
    a.vop3("v_cndmask_b32", 60, &[K(0), K(3), Vcc]);
    a.vop1("v_mov_b32", P, V(30));
    a.vopc("v_cmp_eq_u32", K(3), 60);
    a.branch("s_cbranch_vccnz", top);
    a.end();
    (build(&a), test)
}

/// The value the broadcast before the loop writes to `s52`.
fn s52(p: &Program) -> Option<Value> {
    p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find_map(|i| i.write(Reg::S(52)))
}

#[test]
fn a_run_time_mask_made_before_the_traversal_is_the_querys() {
    let (p, test) = masked(|a| {
        a.sop2("s_lshl_b32", 3, S(52), K(24));
        a.vop2("v_and_b32", 10, S(3), 1);
        a.vopc("v_cmp_ne_u32", K(0), 10);
    });
    let (a, f) = run(&p, test, false);
    assert!(a.why.contains(&"no instance mask test found"), "{:?}", a.why);
    assert!(f.is_none_or(|f| !f.opaque_path));
    let (a, f) = run(&p, test, true);
    assert_eq!((a.mask, a.mask_value), (None, s52(&p)), "{:?}", a.why);
    let f = f.unwrap();
    assert!(f.opaque_path);
    assert_eq!((f.mask, f.mask_value), (0xff, s52(&p)));
}

#[test]
fn a_mask_made_in_the_traversal_is_none() {
    let (p, test) = masked(|a| {
        a.vop1("v_readfirstlane_b32", 53, V(19));
        a.sop2("s_lshl_b32", 3, S(53), K(24));
        a.vop2("v_and_b32", 10, S(3), 1);
        a.vopc("v_cmp_ne_u32", K(0), 10);
    });
    let (a, f) = run(&p, test, true);
    assert_eq!((a.mask, a.mask_value), (None, None), "{:?}", a.why);
    assert!(!f.unwrap().opaque_path);
}

#[test]
fn a_compare_of_the_mask_dword_with_a_low_ones_literal_is_a_top_bits_mask() {
    for (lit, want) in [(0x3fff_ffffu32, Some(0xc0)), (0x7fff_ffff, Some(0x80)), (0x00ff_ffff, Some(0xff))] {
        let (p, test) = masked(|a| {
            a.sop1("s_mov_b32", 9, Lit(lit));
            a.vopc("v_cmp_lt_u32", S(9), 1);
        });
        let (a, f) = run(&p, test, true);
        assert_eq!(a.mask, want, "{lit:#x}: {:?}", a.why);
        assert!(f.unwrap().opaque_path);
    }
    // The title's form: `s_brev_b32 s9, -4` is 0x3fffffff.
    let (p, test) = masked(|a| {
        a.sop1("s_brev_b32", 9, K(-4));
        a.vopc("v_cmp_lt_u32", S(9), 1);
    });
    assert_eq!(run(&p, test, true).0.mask, Some(0xc0));
    // Not a run of low ones from bit 24 up, or of another dword: no mask.
    for lit in [0x3fff_fffe_u32, 0x0000_ffff, 0x0001_ffff] {
        let (p, test) = masked(|a| {
            a.sop1("s_mov_b32", 9, Lit(lit));
            a.vopc("v_cmp_lt_u32", S(9), 1);
        });
        let (a, _) = run(&p, test, true);
        assert_eq!((a.mask, a.mask_value), (None, None), "{lit:#x}");
    }
    let (p, test) = masked(|a| {
        a.sop1("s_mov_b32", 9, Lit(0x3fff_ffff));
        a.vopc("v_cmp_lt_u32", S(9), 2);
    });
    assert_eq!(run(&p, test, true).0.mask, None);
}

/// `Asm::global` with a scalar base `s[saddr]`: a load whose byte no rule proves.
fn global_scalar_base(a: &mut Asm, name: &str, vdst: u8, addr: u8, saddr: u8, offset: i16) {
    let at = a.words.len();
    a.global(name, vdst, addr, 0, offset);
    a.words[at + 1] = (a.words[at + 1] & !(0x7f << 16)) | u32::from(saddr) << 16;
}

#[test]
fn a_literal_mask_test_of_an_unproven_load_proves_no_mask_beside_a_v2_form() {
    const UNPROVEN: &str = "an instance mask test of a load whose byte is not proven";
    let unproven = |a: &mut Asm| {
        global_scalar_base(a, "global_load_dword", 15, 26, 50, 48);
        a.vop2("v_and_b32", 16, Lit(0x0500_0000), 15);
        a.vopc("v_cmp_ne_u32", K(0), 16);
    };
    let compare = |a: &mut Asm| {
        a.sop1("s_mov_b32", 9, Lit(0x3fff_ffff));
        a.vopc("v_cmp_lt_u32", S(9), 1);
    };
    let run_time = |a: &mut Asm| {
        a.sop2("s_lshl_b32", 3, S(52), K(24));
        a.vop2("v_and_b32", 10, S(3), 1);
        a.vopc("v_cmp_ne_u32", K(0), 10);
    };
    for form in [&compare as &dyn Fn(&mut Asm), &run_time] {
        let (p, test) = masked(|a| {
            unproven(a);
            form(a);
        });
        let (a, f) = run(&p, test, true);
        assert!(a.why.contains(&UNPROVEN), "{:?}", a.why);
        assert_eq!((a.mask, a.mask_value), (None, None), "{:?}", a.why);
        assert!(f.is_none_or(|f| !f.opaque_path && f.mask == 0xff && f.mask_value.is_none()), "{f:?}");
    }
}

#[test]
fn the_switches_read_one_and_opaque_exactly() {
    use crate::emit::{rt_m2_force_for, rt_m2_prove_v2_for};
    assert!(rt_m2_prove_v2_for(Some("1")));
    for off in [None, Some(""), Some("0"), Some(" 1"), Some("1 "), Some("on"), Some("true")] {
        assert!(!rt_m2_prove_v2_for(off), "{off:?}");
    }
    assert!(rt_m2_force_for(Some("opaque")));
    for off in [None, Some(""), Some("1"), Some("Opaque"), Some(" opaque"), Some("opaque ")] {
        assert!(!rt_m2_force_for(off), "{off:?}");
    }
}

#[test]
fn the_forced_opaque_path_is_only_where_the_switch_asks_and_nothing_is_proven() {
    let flags_of = |c: Case, force: bool| {
        let (p, test) = mixed(c);
        crate::emit::TEST_RT_M2_FORCE.set(Some(force));
        let f = run(&p, test, true).1;
        crate::emit::TEST_RT_M2_FORCE.set(None);
        f
    };
    assert!(flags_of(Case::NoGuard, false).is_none_or(|f| !f.opaque_path));
    assert_eq!(flags_of(Case::NoGuard, true), Some(flags::FORCED_OPAQUE));
    assert_eq!(flags::FORCED_OPAQUE.ray_flags, flags::ray::SKIP_PROCEDURAL_PRIMITIVES);
    assert_eq!((flags::FORCED_OPAQUE.mask, flags::FORCED_OPAQUE.first_hit), (0xff, false));
    // A proven site keeps its own flags.
    let proven = flags_of(Case::Eq, false);
    assert!(proven.is_some_and(|f| f.opaque_path));
    assert_eq!(flags_of(Case::Eq, true), proven);
}
