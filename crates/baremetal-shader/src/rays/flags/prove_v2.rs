//! `BAREMETAL_RT_M2_PROVE_V2` ([`crate::emit::rt_m2_prove_v2`]): the
//! instance's flags dword proven by the title's own node kind test.
//!
//! [`Cx::instance_flags_dword`]'s rule needs the flags load's address made
//! from a node test's result in every lane and on every path
//! ([`Taint::must_node`]). A real traversal's node pointer also takes the
//! sentinel `-1`, the level roots and values from its stack, so that never
//! holds. The title reads an instance's flags only where the pointer's kind
//! is 6 (an instance node); this proof takes that test instead:
//!
//! - the address ([`Cx::node_of`]): the load's address is, operation by
//!   operation, `((P >> 3) << 6) + base | c` of one pointer value `P` the
//!   may-analysis sees made of the node tests' results (not [`Abs::Clean`]), untainted
//!   bases and constants added, `c < 64`; no select or phi of another
//!   address on the way, and each VGPR write on it seen by its reader in
//!   every lane ([`Taint::fresh_for`]); the dword is byte 52 of that node;
//! - the kind ([`Cx::only_kind6`]): every lane that runs the flag word's
//!   insert has `P & 7 == 6`. Those lanes are the structure's
//!   ([`Structured::reach`] of the insert's block and its guard); for each
//!   kind `k` other than 6, the compares and SCC tests the title made of `P`
//!   are fixed to what they give for `k` ([`Kind`]) and the lanes must be
//!   unsatisfiable ([`crate::structure::Bools::meet`]);
//! - the same `P` at the load and at the insert ([`Cx::flags_from`]): `P` is
//!   defined in a block that dominates both and in no loop the others are
//!   out of; the loaded dword reaches the insert through no phi of a loop
//!   header within `P`'s loops, a phi of another block keeps only the arms a
//!   lane of kind 6 may come by, and every VGPR write between them that a
//!   lane may skip is run by every lane of kind 6 that reaches it.
//!
//! The 32-bit ("Shared") form loads the dword with `s_load_dword*`, its
//! address through `v_readfirstlane_b32` (only where `P` is a scalar, the
//! wave's one pointer, and every base under the broadcast is too) and
//! `v_cndmask_b32 node, node | 48, c` (the arm every running lane of kind 6
//! takes).
//!
//! The instance mask ([`Cx::v2_masks`]): besides [`Cx::masks`]' literal
//! forms, a run-time mask (`(m << 24) & [node + 48]`, `m` made before the
//! traversal: the query's mask is `m`'s low byte) and a compare
//! (`2^k - 1 < [node + 48]`, `24 <= k`: mask `0xff << (k - 24)`), each of a
//! dword [`Cx::node_of`] proves byte 48.

use std::cell::RefCell;
use crate::rays::{FxHashMap, FxHashSet};

use super::{Arg, Cx, INSTANCE_FLAGS_BYTE, arg, constant, plain_src};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Reg, Value};
use crate::rays::taint::Abs;
use crate::resource::Site;
use crate::structure::{Atom, Bool, Structured};

/// The byte of an instance node its mask dword is at (`InstanceID:24 |
/// InstanceMask:8`).
const INSTANCE_MASK_BYTE: i64 = 48;

/// How deep [`Kind::known`] and [`Cx::address`] follow definitions.
const DEPTH: u32 = 16;

/// Nodes [`Kind::eval`] visits for one condition.
const EVAL_BUDGET: usize = 4096;

/// Known bits of a 32-bit value: the bits of `mask` are `bits`' there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Known {
    mask: u32,
    bits: u32,
}

impl Known {
    pub(super) const NONE: Known = Known { mask: 0, bits: 0 };

    pub(super) fn exact(x: u32) -> Known {
        Known { mask: u32::MAX, bits: x }
    }

    pub(super) fn of(ones: u32, zeros: u32) -> Known {
        Known {
            mask: ones | zeros,
            bits: ones,
        }
    }

    pub(super) fn ones(self) -> u32 {
        self.mask & self.bits
    }

    pub(super) fn zeros(self) -> u32 {
        self.mask & !self.bits
    }

    pub(super) fn value(self) -> Option<u32> {
        (self.mask == u32::MAX).then_some(self.bits)
    }

    pub(super) fn and(self, o: Known) -> Known {
        Known::of(self.ones() & o.ones(), self.zeros() | o.zeros())
    }

    pub(super) fn or(self, o: Known) -> Known {
        Known::of(self.ones() | o.ones(), self.zeros() & o.zeros())
    }

    pub(super) fn shr(self, s: u32) -> Known {
        let s = s & 31;
        Known::of(self.ones() >> s, self.zeros() >> s | !(u32::MAX >> s))
    }

    pub(super) fn shl(self, s: u32) -> Known {
        let s = s & 31;
        Known::of(self.ones() << s, self.zeros() << s | ((1u32 << s) - 1))
    }

    /// What both may be.
    pub(super) fn join(self, o: Known) -> Known {
        Known::of(self.ones() & o.ones(), self.zeros() & o.zeros())
    }
}

/// A 32-bit integer compare's operation and type from its name
/// (`v_cmp_eq_u32`, `v_cmpx_lt_i32`, `s_cmp_lg_u32`).
pub(super) fn compare_op(name: &str) -> Option<(&str, bool)> {
    let rest = name
        .strip_prefix("v_cmpx_")
        .or_else(|| name.strip_prefix("v_cmp_"))
        .or_else(|| name.strip_prefix("s_cmp_"))?;
    let (op, ty) = rest.split_once('_')?;
    let signed = match ty {
        "u32" | "u32_e32" | "u32_e64" => false,
        "i32" | "i32_e32" | "i32_e64" => true,
        _ => return None,
    };
    Some((op, signed))
}

/// `a op b` where the known bits decide it.
pub(super) fn compare(op: &str, signed: bool, a: Known, b: Known) -> Option<bool> {
    let eq = if a.mask & b.mask & (a.bits ^ b.bits) != 0 {
        Some(false)
    } else {
        a.value().zip(b.value()).map(|(x, y)| x == y)
    };
    let lt = |a: Known, b: Known| -> Option<bool> {
        if signed {
            return a.value().zip(b.value()).map(|(x, y)| (x as i32) < (y as i32));
        }
        let (a_min, a_max, b_min, b_max) = (a.ones(), !a.zeros(), b.ones(), !b.zeros());
        if a_max < b_min {
            Some(true)
        } else if a_min >= b_max {
            Some(false)
        } else {
            None
        }
    };
    match op {
        "eq" => eq,
        "ne" | "lg" => eq.map(|e| !e),
        "lt" => lt(a, b),
        "gt" => lt(b, a),
        "le" => lt(b, a).map(|x| !x),
        "ge" => lt(a, b).map(|x| !x),
        _ => None,
    }
}

/// What a lane knows where node pointer `p` has kind `k` (`p & 7`): the
/// values the title makes of `p` by the operations [`Self::known`] follows,
/// and the compares and SCC tests of them ([`Self::atom`]).
pub(super) struct Kind<'c, 'a> {
    cx: &'c Cx<'a>,
    st: &'a Structured,
    p: Value,
    k: u32,
    atoms: RefCell<FxHashMap<Atom, Option<bool>>>,
}

impl<'c, 'a> Kind<'c, 'a> {
    fn new(cx: &'c Cx<'a>, st: &'a Structured, p: Value, k: u32) -> Self {
        Kind {
            cx,
            st,
            p,
            k,
            atoms: RefCell::default(),
        }
    }

    /// Whether some lane can satisfy every `(b, holds)` of `conds` with `p`
    /// of kind `k` (yes where that is not decided).
    fn holds(&self, conds: &[(Bool, bool)]) -> bool {
        let mut all = conds.to_vec();
        let mut seen = FxHashSet::default();
        for &(b, _) in conds {
            for a in self.st.bools.support(b) {
                if seen.insert(a)
                    && let Some(x) = self.atom(a)
                    && let Some(n) = self.st.bools.atom_node(a)
                {
                    all.push((n, x));
                }
            }
        }
        self.st.bools.meet(&all)
    }

    /// The lane's bit of `a` where `p` has kind `k`, where that decides it.
    fn atom(&self, a: Atom) -> Option<bool> {
        if let Some(&x) = self.atoms.borrow().get(&a) {
            return x;
        }
        // (a cycle through phis is cut by them: no recursion into the same atom)
        self.atoms.borrow_mut().insert(a, None);
        let x = match a {
            Atom::Lane(c) | Atom::Uniform(c) => self.test(c, DEPTH),
            _ => None,
        };
        self.atoms.borrow_mut().insert(a, x);
        x
    }

    /// The result of the integer compare that wrote `c` (a VALU compare's
    /// lane bit before EXEC, or SCC).
    fn test(&self, c: Value, depth: u32) -> Option<bool> {
        let &s = self.cx.defs.get(&c)?;
        let inst = self.cx.inst(s);
        if inst.name().starts_with("s_cmpk") {
            return None;
        }
        let (op, signed) = compare_op(inst.name())?;
        let src = plain_src(inst)?;
        let [a, b] = src else { return None };
        let a = self.operand(inst, a, depth);
        let b = self.operand(inst, b, depth);
        compare(op, signed, a, b)
    }

    fn operand(&self, inst: &crate::ir::Inst, op: &Operand, depth: u32) -> Known {
        match arg(inst, op) {
            Some(Arg::Const(c)) => Known::exact(c),
            Some(Arg::Value(w)) => self.known(w, depth),
            None => Known::NONE,
        }
    }

    /// The bits of `v` known where `p` has kind `k`.
    fn known(&self, v: Value, depth: u32) -> Known {
        if v == self.p {
            return Known {
                mask: 7,
                bits: self.k,
            };
        }
        if depth == 0 {
            return Known::NONE;
        }
        let Some(&s) = self.cx.defs.get(&v) else {
            return Known::NONE;
        };
        let inst = self.cx.inst(s);
        // A guarded VGPR write keeps an older value in the lanes it skips.
        if inst.writes.first().map(|w| w.1) != Some(v) || self.cx.kept_old(s, v).is_some() {
            return Known::NONE;
        }
        let Some(src) = plain_src(inst) else {
            return Known::NONE;
        };
        let x = |i: usize| self.operand(inst, &src[i], depth - 1);
        let shift = |i: usize| constant(&src[i]);
        match (inst.name(), src.len()) {
            ("v_mov_b32" | "s_mov_b32", 1) => x(0),
            ("v_and_b32" | "s_and_b32", 2) => x(0).and(x(1)),
            ("v_or_b32" | "s_or_b32", 2) => x(0).or(x(1)),
            ("v_lshrrev_b32", 2) => shift(0).map_or(Known::NONE, |s| x(1).shr(s)),
            ("s_lshr_b32", 2) => shift(1).map_or(Known::NONE, |s| x(0).shr(s)),
            ("v_lshlrev_b32", 2) => shift(0).map_or(Known::NONE, |s| x(1).shl(s)),
            ("s_lshl_b32", 2) => shift(1).map_or(Known::NONE, |s| x(0).shl(s)),
            // `c ? src1 : src0`, `c` a lane mask.
            ("v_cndmask_b32", 3) => match self.mask_bit(inst, &src[2]) {
                Some(true) => x(1),
                Some(false) => x(0),
                None => x(0).join(x(1)),
            },
            // `scc ? src0 : src1`.
            ("s_cselect_b32", 2) => match inst.read(Reg::Scc).and_then(|c| self.test(c, depth - 1)) {
                Some(true) => x(0),
                Some(false) => x(1),
                None => x(0).join(x(1)),
            },
            _ => Known::NONE,
        }
    }

    /// A lane's bit of the mask operand `op` of `inst`, where decided.
    fn mask_bit(&self, inst: &crate::ir::Inst, op: &Operand) -> Option<bool> {
        let Operand::Scalar { code, .. } = *op else {
            return None;
        };
        let low = inst.read(Reg::S(code))?;
        let b = self.st.mask_bits(low, None)?;
        self.eval(b, &mut FxHashMap::default(), &mut { EVAL_BUDGET })
    }

    /// `b` where `p` has kind `k`, where that decides it.
    fn eval(&self, b: Bool, memo: &mut FxHashMap<Bool, Option<bool>>, budget: &mut usize) -> Option<bool> {
        if b == Bool::TRUE {
            return Some(true);
        }
        if b == Bool::FALSE {
            return Some(false);
        }
        if let Some(&x) = memo.get(&b) {
            return x;
        }
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
        let (atom, lo, hi) = self.st.bools.node(b)?;
        let x = match self.atom(atom) {
            Some(true) => self.eval(hi, memo, budget),
            Some(false) => self.eval(lo, memo, budget),
            None => {
                let (l, h) = (self.eval(lo, memo, budget), self.eval(hi, memo, budget));
                if l == h { l } else { None }
            }
        };
        memo.insert(b, x);
        x
    }
}

impl<'a> Cx<'a> {
    /// The structure V2's proofs read.
    fn st(&self) -> Option<&'a Structured> {
        self.nodes.lanes()
    }

    /// What holds in a lane that runs the instruction at `s`.
    fn lanes_of(&self, st: &Structured, s: Site) -> Vec<(Bool, bool)> {
        let mut out = vec![(st.reach[s.0], true)];
        if let Some(g) = self.nodes.guard(s) {
            out.push((g, true));
        }
        out
    }

    /// What holds in a lane that takes the edge `from` → `to`.
    fn edge_lanes(&self, st: &Structured, from: usize, to: usize) -> Vec<(Bool, bool)> {
        let mut out = vec![(st.reach[from], true)];
        if let Some(e) = st.edge_condition(from, to) {
            out.push(e);
        }
        out
    }

    /// Whether every lane that satisfies `conds` has `p & 7 == 6`.
    pub(super) fn only_kind6(&self, p: Value, conds: &[(Bool, bool)]) -> bool {
        let Some(st) = self.st() else { return false };
        (0..8)
            .filter(|&k| k != 6)
            .all(|k| !Kind::new(self, st, p, k).holds(conds))
    }

    /// Whether some lane that satisfies `conds` may have `p & 7 == 6`.
    fn may_kind6(&self, p: Value, conds: &[(Bool, bool)]) -> bool {
        match self.st() {
            Some(st) => Kind::new(self, st, p, 6).holds(conds),
            None => true,
        }
    }

    /// The block value `v` is defined in (its phi's, or the entry block for
    /// an input).
    fn def_block(&self, v: Value) -> usize {
        match self.defs.get(&v) {
            Some(&(b, _)) => b,
            None => self.any_phi(v).map_or(0, |(b, _)| b),
        }
    }

    /// Whether `v` lives in a scalar register.
    fn scalar(&self, v: Value) -> bool {
        let reg = match self.defs.get(&v) {
            Some(&s) => self.inst(s).writes.iter().find(|w| w.1 == v).map(|w| w.0),
            None => match self.any_phi(v) {
                Some((_, phi)) => Some(phi.reg),
                None => self.p.inputs.iter().find(|i| i.1 == v).map(|i| i.0),
            },
        };
        matches!(reg, Some(Reg::S(_)))
    }

    /// Whether `p`'s value in block `b` is the one it had where it was
    /// defined, this round of every loop around that definition: its block
    /// dominates `b`, and every loop it is in holds `b` too.
    fn same_p(&self, p: Value, b: usize) -> bool {
        let Some(g) = self.graph else { return false };
        let pb = self.def_block(p);
        g.dominates(pb, b) && g.loops.iter().all(|l| !l.1.contains(&pb) || l.1.contains(&b))
    }

    /// For dword `v` a `global_load_dword*` or `s_load_dword*` wrote:
    /// `(P, byte)` where its address is made of node pointer `P` alone
    /// ([`Self::address`]) and `byte` is the byte of `P`'s node it is.
    pub(super) fn node_of(&self, v: Value) -> Option<(Value, i64)> {
        let &s = self.defs.get(&v)?;
        let inst = self.inst(s);
        let name = inst.name();
        let dwords = name
            .strip_prefix("global_load_dword")
            .or_else(|| name.strip_prefix("s_load_dword"))?;
        if !matches!(dwords, "" | "x2" | "x3" | "x4" | "x8" | "x16") {
            return None;
        }
        let k = inst.writes.iter().position(|w| w.1 == v)? as i64;
        let (addr, offset) = match &inst.fields {
            Fields::Flat {
                addr: Some(Operand::Vector { reg, .. }),
                saddr,
                offset,
                ..
            } => {
                if saddr.as_ref().is_some_and(|s| constant(s) != Some(0)) {
                    return None;
                }
                (inst.read(Reg::V(*reg))?, i64::from(*offset))
            }
            Fields::Smem {
                base: Operand::Scalar { code, .. },
                offset,
                soffset,
                ..
            } => {
                let o = match constant(soffset) {
                    Some(o) => o,
                    None => match arg(inst, soffset)? {
                        Arg::Const(o) => o,
                        Arg::Value(r) => self.known_constant(r)?,
                    },
                };
                (inst.read(Reg::S(*code))?, i64::from(*offset) + i64::from(o))
            }
            _ => return None,
        };
        let (p, c) = self.address(addr, s, false, DEPTH)?;
        Some((p, c + offset + 4 * k))
    }

    /// `(P, c)`: `v`, as the instruction at `reader` reads it, is the low
    /// dword of the address of byte `c` of the node `P` names, made of `P`
    /// and untainted bases and constants only ([module](self)). `uniform`:
    /// under a lane broadcast, `P` and every base must be scalars.
    fn address(&self, v: Value, reader: Site, uniform: bool, depth: u32) -> Option<(Value, i64)> {
        if depth == 0 {
            return None;
        }
        let &d = self.defs.get(&v)?;
        let inst = self.inst(d);
        if inst.writes.first().map(|w| w.1) != Some(v) {
            return None;
        }
        if matches!(inst.writes[0].0, Reg::V(_)) && !self.nodes.fresh_for(d, reader) {
            return None;
        }
        let src = plain_src(inst)?;
        let value = |op: &Operand| match arg(inst, op) {
            Some(Arg::Value(w)) => Some(w),
            _ => None,
        };
        match (inst.name(), src) {
            ("v_mov_b32" | "s_mov_b32", [x]) => self.address(value(x)?, d, uniform, depth - 1),
            // The broadcast reads the first lane that runs it, lane 0 where none
            // does: every lane that gets to it must run it.
            ("v_readfirstlane_b32", [x]) if self.nodes.whole(d) => self.address(value(x)?, d, true, depth - 1),
            ("v_or_b32" | "s_or_b32", [a, b]) => {
                let (c, x) = match (constant(a), constant(b)) {
                    (Some(c), None) => (c, b),
                    (None, Some(c)) => (c, a),
                    _ => return None,
                };
                let (p, k) = self.address(value(x)?, d, uniform, depth - 1)?;
                (c < 64 && k >= 0 && (k as u32) & c == 0).then_some((p, k + i64::from(c)))
            }
            ("v_add_nc_u32" | "v_add_u32" | "v_add_co_u32" | "s_add_u32" | "s_add_i32", [a, b]) => {
                let mut node = None;
                let mut add = 0i64;
                for op in [a, b] {
                    match arg(inst, op)? {
                        Arg::Const(c) => add += i64::from(c as i32),
                        Arg::Value(w) => match self.address(w, d, uniform, depth - 1) {
                            Some(n) if node.is_none() => node = Some(n),
                            Some(_) => return None,
                            // A base: nothing a node test returned, or `base << 8` matching the
                            // traversal's own `image_bvh64_intersect_ray` (`base << 5`), and the
                            // wave's one where broadcast.
                            None => {
                                let clean = self.nodes.abs_at(w, d) == Abs::Clean
                                    || (!uniform && self.is_bvh64_base_shifted8(w, d));
                                if !clean || uniform && !matches!(op, Operand::Scalar { .. }) {
                                    return None;
                                }
                            }
                        },
                    }
                }
                let (p, k) = node?;
                let k = k + add;
                (-4096..4096).contains(&k).then_some((p, k))
            }
            ("v_lshlrev_b32" | "v_lshlrev_b64", [s, x]) | ("s_lshl_b32" | "s_lshl_b64", [x, s])
                if constant(s) == Some(6) =>
            {
                Some((self.index(value(x)?, d, uniform, depth - 1)?, 0))
            }
            // `c ? b : a`: the arm every running lane of kind 6 takes.
            ("v_cndmask_b32", [a, b, c]) => {
                let st = self.st()?;
                let side = |op: &Operand| value(op).and_then(|w| self.address(w, d, uniform, depth - 1));
                let (x, y) = (side(a), side(b));
                if x.is_some() && x == y {
                    return x;
                }
                let Operand::Scalar { code, .. } = *c else { return None };
                let m = st.mask_bits(inst.read(Reg::S(code))?, None)?;
                [(y, true), (x, false)].into_iter().find_map(|(arm, holds)| {
                    let (p, k) = arm?;
                    let mut lanes = self.lanes_of(st, d);
                    lanes.push((m, !holds));
                    (!self.may_kind6(p, &lanes)).then_some((p, k))
                })
            }
            _ => None,
        }
    }

    /// True when `w` is `v_lshlrev_b64(_, 8, base)` (256-byte-aligned BVH base in bytes) and
    /// `base` is the exact same low-dword SSA value fed via `v_lshlrev_b64(_, 5, base)` into
    /// an `image_bvh64_intersect_ray` node address inside `self.region`.
    fn is_bvh64_base_shifted8(&self, w: Value, reader: Site) -> bool {
        let Some(&d) = self.defs.get(&w) else { return false };
        let inst = self.inst(d);
        if inst.name() != "v_lshlrev_b64" || inst.writes.first().map(|x| x.1) != Some(w) {
            return false;
        }
        if !self.nodes.fresh_for(d, reader) {
            return false;
        }
        let Some([s, x]) = plain_src(inst) else { return false };
        if constant(s) != Some(8) {
            return false;
        }
        let Some(Arg::Value(base_lo)) = arg(inst, x) else { return false };
        self.region_insts().any(|(_, bi)| {
            if bi.name() != "image_bvh64_intersect_ray" {
                return false;
            }
            let Fields::Image { addr, .. } = &bi.fields else { return false };
            let Some(&Operand::Vector { reg, .. }) = addr.first() else { return false };
            let Some(addr_lo) = bi.read(Reg::V(reg)) else { return false };
            let Some(&add_site) = self.defs.get(&addr_lo) else { return false };
            let add_inst = self.inst(add_site);
            if !matches!(add_inst.name(), "v_add_co_u32" | "v_add_nc_u32" | "v_add_u32") {
                return false;
            }
            let Some([a, b]) = plain_src(add_inst) else { return false };
            [a, b].into_iter().any(|op| {
                let Some(Arg::Value(sh5)) = arg(add_inst, op) else { return false };
                let Some(&sh5_site) = self.defs.get(&sh5) else { return false };
                let sh5_inst = self.inst(sh5_site);
                if sh5_inst.name() != "v_lshlrev_b64"
                    || sh5_inst.writes.first().map(|x| x.1) != Some(sh5)
                {
                    return false;
                }
                let Some([s5, x5]) = plain_src(sh5_inst) else { return false };
                constant(s5) == Some(5)
                    && matches!(arg(sh5_inst, x5), Some(Arg::Value(v)) if v == base_lo)
            })
        })
    }

    /// `P` where `v`, as the instruction at `reader` reads it, is node
    /// pointer `P`'s index (`P >> 3`) and `P` may be made of the node tests'
    /// results (not [`Abs::Clean`]).
    fn index(&self, v: Value, reader: Site, uniform: bool, depth: u32) -> Option<Value> {
        if depth == 0 {
            return None;
        }
        let &d = self.defs.get(&v)?;
        let inst = self.inst(d);
        if inst.writes.first().map(|w| w.1) != Some(v) {
            return None;
        }
        if matches!(inst.writes[0].0, Reg::V(_)) && !self.nodes.fresh_for(d, reader) {
            return None;
        }
        let src = plain_src(inst)?;
        match (inst.name(), src) {
            ("v_mov_b32" | "s_mov_b32", [x]) => match arg(inst, x)? {
                Arg::Value(x) => self.index(x, d, uniform, depth - 1),
                Arg::Const(_) => None,
            },
            ("v_lshrrev_b32", [s, x]) | ("s_lshr_b32", [x, s]) if constant(s) == Some(3) => {
                let Arg::Value(p) = arg(inst, x)? else { return None };
                // Made from the node tests' results, as the may-analysis
                // sees it (a pointer, or one it lost track of: the 32-bit
                // form's pointer is a broadcast of a sorted one).
                let tainted = self.nodes.abs_at(p, d) != Abs::Clean;
                (tainted && (!uniform || self.scalar(p))).then_some(p)
            }
            _ => None,
        }
    }

    /// The node pointers a load `v` is, through phis, may have been made of
    /// ([`Self::node_of`]).
    fn pointers(&self, v: Value) -> Vec<Value> {
        let mut out = Vec::new();
        let mut seen = FxHashSet::default();
        let mut todo = vec![v];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) || seen.len() > 64 {
                continue;
            }
            if let Some((_, phi)) = self.any_phi(v) {
                todo.extend(phi.args.iter().copied());
            } else if let Some((p, _)) = self.node_of(v)
                && !out.contains(&p)
            {
                out.push(p);
            }
        }
        out
    }

    /// Whether `v`, read by the flag word insert at `at` (through `y`, the
    /// insert's operand), is the instance's flags dword in every lane that
    /// runs it ([module](self)).
    pub(super) fn v2_flags_dword(&self, v: Value, at: Site, y: Value) -> bool {
        let Some(st) = self.st() else { return false };
        self.pointers(v).into_iter().any(|p| {
            self.same_p(p, at.0)
                && self.only_kind6(p, &self.lanes_of(st, at))
                && self.loaded_from(v, p, INSTANCE_FLAGS_BYTE)
                && self.fresh_between(y, p)
        })
    }

    /// Whether `v`, read in a block where [`Self::same_p`] holds for `p`, is
    /// in every lane of kind 6 (of `p`) the dword at `byte` of `p`'s node a
    /// load in the traversal wrote this round ([module](self)).
    fn loaded_from(&self, v: Value, p: Value, byte: i64) -> bool {
        let (Some(st), Some(g)) = (self.st(), self.graph) else {
            return false;
        };
        let pb = self.def_block(p);
        let mut seen = FxHashSet::default();
        let mut todo = vec![v];
        let mut found = false;
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 64 {
                return false;
            }
            if let Some((b, phi)) = self.any_phi(v) {
                // A loop header within `P`'s loops: an earlier round's dword.
                if g.loops.iter().any(|l| l.0 == b && l.1.contains(&pb)) || !self.same_p(p, b) {
                    return false;
                }
                let preds = &self.p.blocks[b].preds;
                for (&q, &a) in preds.iter().zip(&phi.args) {
                    // Arms no lane of kind 6 comes by are not its dword.
                    if !self.same_p(p, q) || self.may_kind6(p, &self.edge_lanes(st, q, b)) {
                        todo.push(a);
                    }
                }
                continue;
            }
            let Some(&s) = self.defs.get(&v) else {
                return false;
            };
            if !self.in_region(s) || !self.same_p(p, s.0) || self.node_of(v) != Some((p, byte)) {
                return false;
            }
            // Lanes of kind 6 that get to the load and skip it keep an older dword.
            if self.kept_old(s, v).is_some() {
                let mut skip = vec![(st.reach[s.0], true)];
                skip.extend(self.nodes.guard(s).map(|g| (g, false)));
                if self.may_kind6(p, &skip) {
                    return false;
                }
            }
            found = true;
        }
        found
    }

    /// Whether every VGPR write on the way from the loaded dwords to insert
    /// operand `y` (the operations [`Cx::eval`] follows) that a lane may skip
    /// is run by every lane of kind 6 (of `p`) that reaches it.
    fn fresh_between(&self, y: Value, p: Value) -> bool {
        let Some(st) = self.st() else { return false };
        let mut seen = FxHashSet::default();
        let mut todo = vec![y];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 256 {
                return false;
            }
            let Some(&s) = self.defs.get(&v) else { continue };
            let inst = self.inst(s);
            if super::is_load(inst.name()) {
                continue;
            }
            if self.kept_old(s, v).is_some() {
                let mut skip = vec![(st.reach[s.0], true)];
                skip.extend(self.nodes.guard(s).map(|g| (g, false)));
                if self.may_kind6(p, &skip) {
                    return false;
                }
            }
            let src: &[Operand] = match &inst.fields {
                Fields::Valu(u) => &u.src[..],
                Fields::Sop { src, .. } => &src[..],
                _ => &[],
            };
            for op in src {
                if let Some(Arg::Value(w)) = arg(inst, op) {
                    todo.push(w);
                }
            }
        }
        true
    }

    /// The constant `v` is through copies and `s_brev_b32` of one, if any.
    fn v2_constant(&self, op: &Operand, inst: &crate::ir::Inst) -> Option<u32> {
        let mut v = match arg(inst, op)? {
            Arg::Const(c) => return Some(c),
            Arg::Value(v) => v,
        };
        for _ in 0..16 {
            let &s = self.defs.get(&v)?;
            let def = self.inst(s);
            let Some([x]) = plain_src(def) else { return None };
            let brev = match def.name() {
                "v_mov_b32" | "s_mov_b32" => false,
                "s_brev_b32" => true,
                _ => return None,
            };
            match arg(def, x)? {
                Arg::Const(c) if brev => return Some(c.reverse_bits()),
                Arg::Const(c) => return Some(c),
                Arg::Value(_) if brev => return None,
                Arg::Value(w) => v = w,
            }
        }
        None
    }

    /// Whether `v` is made before the traversal: no instruction or phi of it
    /// makes it.
    fn made_before(&self, v: Value) -> bool {
        match self.defs.get(&v) {
            Some(&s) => !self.in_region(s),
            None => self.any_phi(v).is_none_or(|(b, _)| !self.region.contains(&b)),
        }
    }

    /// The instance mask tests of `region` V2 adds to [`Cx::masks`]: the
    /// literal masks of compares, and the values of run-time masks
    /// ([module](self)).
    pub(super) fn v2_masks(&self, region: &FxHashSet<usize>) -> (Vec<u8>, Vec<Value>) {
        let (mut lits, mut values) = (Vec::new(), Vec::new());
        let mask_dword = |inst: &crate::ir::Inst, op: &Operand, b: usize| match arg(inst, op) {
            Some(Arg::Value(v)) => self.v2_mask_dword(v, b),
            _ => false,
        };
        let mut blocks: Vec<usize> = region.iter().copied().collect();
        blocks.sort_unstable();
        for b in blocks {
            for inst in &self.p.blocks[b].insts {
                let Some(src) = plain_src(inst) else { continue };
                let name = inst.name();
                if let Some((op, false)) = compare_op(name)
                    && !name.starts_with("s_cmpk")
                    && let [a, c] = src
                {
                    // `x > 2^k - 1`, `x >= 2^k`: a mask of the top `32 - k` bits.
                    let (lit, x) = match op {
                        "lt" => (self.v2_constant(a, inst), c),
                        "gt" => (self.v2_constant(c, inst), a),
                        "ge" => (self.v2_constant(c, inst).and_then(|t| t.checked_sub(1)), a),
                        "le" => (self.v2_constant(a, inst).and_then(|t| t.checked_sub(1)), c),
                        _ => (None, a),
                    };
                    if let Some(lit) = lit
                        && let Some(top) = lit.checked_add(1)
                        && top.is_power_of_two()
                        && top.trailing_zeros() >= 24
                        && mask_dword(inst, x, b)
                    {
                        let m = (0xffu32 << (top.trailing_zeros() - 24)) as u8;
                        if !lits.contains(&m) {
                            lits.push(m);
                        }
                    }
                    continue;
                }
                if let ("v_and_b32" | "s_and_b32", [a, c]) = (name, src) {
                    for (sh, x) in [(a, c), (c, a)] {
                        let Some(Arg::Value(sh)) = arg(inst, sh) else { continue };
                        if let Some(m) = self.shifted_mask(sh)
                            && mask_dword(inst, x, b)
                            && !values.contains(&m)
                        {
                            values.push(m);
                        }
                    }
                }
            }
        }
        lits.sort_unstable();
        (lits, values)
    }

    /// Whether `v`, read in block `b`, is the instance's mask dword (byte 48
    /// of a node pointer's node, [`Self::loaded_from`]) in every lane of kind 6.
    pub(super) fn v2_mask_dword(&self, v: Value, b: usize) -> bool {
        self.pointers(v)
            .into_iter()
            .any(|p| self.same_p(p, b) && self.loaded_from(v, p, INSTANCE_MASK_BYTE))
    }

    /// `m` where `v` is `m << 24` and `m` is made before the traversal.
    fn shifted_mask(&self, v: Value) -> Option<Value> {
        let &s = self.defs.get(&v)?;
        let inst = self.inst(s);
        let src = plain_src(inst)?;
        let (m, by) = match (inst.name(), src) {
            ("s_lshl_b32", [m, by]) | ("v_lshlrev_b32", [by, m]) => (m, by),
            _ => return None,
        };
        if constant(by) != Some(24) || self.kept_old(s, v).is_some() {
            return None;
        }
        let Some(Arg::Value(m)) = arg(inst, m) else { return None };
        self.made_before(m).then_some(m)
    }
}

#[path = "prove_v2_tests.rs"]
#[cfg(test)]
mod prove_v2_tests;
