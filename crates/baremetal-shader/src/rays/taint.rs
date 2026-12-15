//! Which global loads of a lifted program may read the candidate's triangle
//! node (contract C5; Native Metal RT M2 Track B, design §5.1).
//!
//! The lifted node test gives the title's loop a triangle node that does not
//! exist ([`abi::TRIANGLE`], 64 bytes into an image's root box), and the
//! lowering answers a load of its bytes from the query
//! (`emit/rayquery.rs`, `rt_triangle_loads`). M1 checks every global load of
//! the program for that node: four phis and a branch on each, most of the
//! growth of a lifted program. Only a load whose address is made from a
//! pointer a lifted node test returned can read the node:
//!
//! - nothing in memory points at it: the host's images hold real nodes'
//!   pointers only, and the given node exists only as a node test result;
//! - the title addresses a structure's memory as nodes from their pointers:
//!   bytes 48..63 of a node (its metadata), and bytes 64..127 only of an
//!   instance node (its transforms); it reads a box node, whose second half
//!   is where the given triangle lies, through the node test alone.
//!
//! So the check stays on the loads whose address depends on a lifted node
//! test's result, except where the address is known to be bytes 64..127 of
//! the node such a pointer names (an instance's transform: the second half of
//! a 128-byte node is never the 64-byte triangle node), or any byte of a node
//! the pointer of which the title chose on its kind being 6 (an instance
//! node, never the triangle).
//!
//! The analysis is a forward data-flow over the SSA form ([`Abs`]), an
//! over-approximation wherever it is not exact:
//!
//! - a lifted node test's result dwords are node pointers;
//! - copies, selects (`v_cndmask`, `s_cselect`), minimum, maximum and median,
//!   lane reads and writes, and phis join their data operands (a selecting
//!   condition chooses among them, it makes no value);
//! - a sort key or a tag or-ed in outside the index bits (bits 3..29), a bit
//!   field that keeps them, `ptr >> 3`, `index << 6`, an untainted base or a
//!   constant added, or a constant below 64 or-ed into a node's address,
//!   keep track of the node; `v_cndmask_b32` on `(ptr & 7) == 6` marks the
//!   pointer it chooses an instance's;
//! - any other instruction that reads a tainted value writes values of
//!   unknown origin, every one it writes (carries, SCC, a second dword);
//! - EXEC that a vector instruction reads only as its lane mask is no data;
//!   EXEC named as an operand is;
//! - a VGPR write keeps the old value in the lanes it does not run in
//!   (joined), unless every lane that gets to it runs it
//!   ([`crate::structure::Structured::guards`]); an instruction whose guard
//!   implies the writer's sees the written value alone;
//! - memory: a store (or atomic) of tainted data makes its space (LDS, or
//!   any other: global, scratch, buffer, scalar, image) hold the join of what
//!   such stores wrote, at every point the control flow reaches from it,
//!   loop back edges included; a load there gives that, a load elsewhere
//!   gives untainted memory whatever its address. A load another thread's
//!   store feeds is ordered after it by a barrier on such a path, so the
//!   title's stacks in LDS and its spills are covered.
//!
//! Control dependence is not followed: a branch on a tainted condition
//! chooses among values, it makes none.
//!
//! [`abi::TRIANGLE`]: super::abi::TRIANGLE

use std::cell::RefCell;
use crate::rays::{FxHashMap, FxHashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::resource::{Resources, Site};
use crate::structure::{Bool, Structured};

/// The global loads of `p` whose address may be made from the result of a
/// node test in `lifted`: those that need the C5 check. `None` (every load
/// keeps it) when `lifted` names an instruction that is not a node test.
/// `prep` is `p`'s ([`Prep::new`]).
pub fn c5_loads(
    p: &Program,
    res: &Resources,
    prep: &Prep,
    lifted: &FxHashSet<Site>,
) -> Option<FxHashSet<Site>> {
    let _ = res;
    let mut sources: Vec<Site> = lifted.iter().copied().collect();
    sources.sort_unstable();
    for &(b, i) in &sources {
        let inst = p.blocks.get(b)?.insts.get(i)?;
        if !inst.name().starts_with("image_bvh") {
            return None;
        }
    }
    let taint = Taint::of(prep, &sources);
    let mut out = FxHashSet::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name().starts_with("global_load") && taint.may_read_triangle(inst, (b, i)) {
                out.insert((b, i));
            }
        }
    }
    Some(out)
}

/// Every global load of `p`: what [`c5_loads`] chooses from.
pub fn global_loads(p: &Program) -> Vec<Site> {
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name().starts_with("global_load") {
                out.push((b, i));
            }
        }
    }
    out
}

/// What a value may be made from ([module](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Abs {
    /// Nothing a lifted node test returned.
    Clean,
    /// A node pointer a lifted node test returned (or one of several), its
    /// node index in bits 3..29; `true`: known to name an instance node
    /// (kind 6, chosen on that kind).
    Ptr(bool),
    /// Such a pointer's node index, `ptr >> 3`.
    Index(bool),
    /// The low dword of the address of such a pointer's node, plus `k` bytes.
    Node(i32, bool),
    /// Anything else made from one.
    Top,
}

impl Abs {
    fn join(self, other: Abs) -> Abs {
        match (self, other) {
            (a, b) if a == b => a,
            (Abs::Clean, x) | (x, Abs::Clean) => x,
            (Abs::Ptr(a), Abs::Ptr(b)) => Abs::Ptr(a && b),
            (Abs::Index(a), Abs::Index(b)) => Abs::Index(a && b),
            (Abs::Node(j, a), Abs::Node(k, b)) if j == k => Abs::Node(k, a && b),
            _ => Abs::Top,
        }
    }

    /// Whether this is a pointer of either kind.
    fn ptr(self) -> Option<bool> {
        match self {
            Abs::Ptr(i) => Some(i),
            _ => None,
        }
    }

    fn tainted(self) -> bool {
        self != Abs::Clean
    }
}

/// The values of a program that may be made from the result of some node
/// tests ([module](self)).
pub(crate) struct Taint<'a> {
    abs: Vec<Abs>,
    /// For a value a guarded vector instruction wrote: its guard, and what
    /// the lanes that ran it hold (without the old value the others keep).
    fresh: Vec<Option<(Bool, Abs)>>,
    prep: &'a Prep<'a>,
    implied: RefCell<FxHashMap<(Bool, Bool), bool>>,
    /// The node tests whose results are the pointers (sorted).
    sources: Vec<Site>,
}

/// What every [`Taint`] of one program shares, whatever its node tests:
/// made once for all of the program's analyses ([`crate::rays::flags`],
/// [`c5_loads`]).
pub struct Prep<'a> {
    p: &'a Program,
    /// `p`'s [`crate::structure::structure`] (`None` where it failed).
    lanes: Option<&'a Structured>,
    reach: Reach,
    /// [`crate::ir::operand_reads`] of each instruction, by block.
    operands: Vec<Vec<Vec<Reg>>>,
    /// [`access`] of each instruction, by block.
    access: Vec<Vec<Access>>,
    /// [`Reads::values`] of each instruction, by block.
    values: Vec<Vec<Vec<Value>>>,
    /// [`stored`] of each instruction that stores, by block (empty otherwise).
    stored: Vec<Vec<Vec<Value>>>,
    /// The instruction that writes each value.
    defs: Vec<Option<Site>>,
    /// The arguments of each phi.
    phis: FxHashMap<Value, Vec<Value>>,
    /// `BAREMETAL_RT_FIRST_HIT`'s per-program part of its lane walk
    /// (`rays/flags/first_hit.rs`), made by the first site that asks.
    pub(crate) first_hit: std::cell::OnceCell<crate::rays::flags::FirstHitPrep>,
    /// Whether the lowering emits `p` in the form of [`Self::lanes`] (set by
    /// `emit/rayquery.rs` `rt_setup`; true until told otherwise): the lane
    /// walk of `rays/flags/first_hit.rs` follows that form, and a lowering
    /// that takes branches wave-wide (`structure::structure_wide`) runs another.
    pub(crate) lowered_as_lanes: std::cell::Cell<bool>,
    /// [`Taint::of`]'s solutions by node tests (sorted): a program's sites
    /// ask for the same pairs again ([`crate::rays::flags`]' `analyze` and
    /// `site_dynamic_flags` for each site).
    solved: RefCell<FxHashMap<Vec<Site>, Solved>>,
}

/// What [`Taint::of`] solves for some node tests: [`Taint`]'s `abs` and
/// `fresh`.
type Solved = (Vec<Abs>, Vec<Option<(Bool, Abs)>>);

impl<'a> Prep<'a> {
    /// `lanes`: `p`'s [`crate::structure::structure`] (`None` where it failed).
    pub fn new(p: &'a Program, lanes: Option<&'a Structured>) -> Prep<'a> {
        let mut defs = vec![None; value_count(p)];
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for w in &inst.writes {
                    defs[w.1.0 as usize] = Some((b, i));
                }
            }
        }
        fn by_inst<T>(p: &Program, f: impl Fn(&Inst) -> T) -> Vec<Vec<T>> {
            p.blocks
                .iter()
                .map(|block| block.insts.iter().map(&f).collect())
                .collect()
        }
        let operands = by_inst(p, |inst| crate::ir::operand_reads(p, inst));
        let values = p
            .blocks
            .iter()
            .zip(&operands)
            .map(|(block, ops)| {
                block
                    .insts
                    .iter()
                    .zip(ops)
                    .map(|(inst, operands)| Reads { inst, operands }.values().collect())
                    .collect()
            })
            .collect();
        let access = by_inst(p, access);
        let stored = p
            .blocks
            .iter()
            .zip(&access)
            .map(|(block, acc)| {
                block
                    .insts
                    .iter()
                    .zip(acc)
                    .map(|(inst, a)| if a.store.is_some() { stored(inst) } else { Vec::new() })
                    .collect()
            })
            .collect();
        Prep {
            p,
            lanes,
            reach: Reach::new(p),
            operands,
            access,
            values,
            stored,
            defs,
            phis: p
                .blocks
                .iter()
                .flat_map(|block| &block.phis)
                .map(|phi| (phi.value, phi.args.clone()))
                .collect(),
            first_hit: std::cell::OnceCell::new(),
            lowered_as_lanes: std::cell::Cell::new(true),
            solved: RefCell::default(),
        }
    }

    /// The instruction that writes each value (`None` for none).
    pub(crate) fn defs(&self) -> &[Option<Site>] {
        &self.defs
    }
}

/// Memory an instruction reads or writes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Space {
    Lds,
    /// Anything else: global, scratch, buffer, scalar, image, GDS.
    Other,
}

impl Space {
    fn index(self) -> usize {
        match self {
            Space::Lds => 0,
            Space::Other => 1,
        }
    }
}

/// What an instruction does to memory: the space it loads from, the space
/// it stores to.
#[derive(Clone, Copy, Default)]
struct Access {
    load: Option<Space>,
    store: Option<Space>,
}

impl<'a> Taint<'a> {
    /// The taint of `p`'s values from the results of the node tests at
    /// `sources` (sorted), in the program of `prep`.
    pub(crate) fn of(prep: &'a Prep<'a>, sources: &[Site]) -> Taint<'a> {
        if let Some((abs, fresh)) = prep.solved.borrow().get(sources) {
            return Taint {
                abs: abs.clone(),
                fresh: fresh.clone(),
                prep,
                implied: RefCell::default(),
                sources: sources.to_vec(),
            };
        }
        let t = Self::solve(prep, sources);
        prep.solved
            .borrow_mut()
            .insert(sources.to_vec(), (t.abs.clone(), t.fresh.clone()));
        t
    }

    /// [`Self::of`] without [`Prep`]'s solutions.
    fn solve(prep: &'a Prep<'a>, sources: &[Site]) -> Taint<'a> {
        let p = prep.p;
        let n = prep.defs.len();
        let mut t = Taint {
            abs: vec![Abs::Clean; n],
            fresh: vec![None; n],
            prep,
            implied: RefCell::default(),
            sources: sources.to_vec(),
        };
        let (reach, operands, defs) = (&prep.reach, &prep.operands, &prep.defs);
        let high = |v: Value| high_only(p, defs, v);
        let kind = |v: Value| instance_test(p, defs, v);
        let mut dirty = [Dirty::new(p.blocks.len()), Dirty::new(p.blocks.len())];
        let mut memory = [Abs::Clean; 2];
        // (kept across instructions: no allocation for each)
        let (mut outs, mut olds): (Vec<(Value, Abs)>, Vec<Abs>) = (Vec::new(), Vec::new());
        loop {
            let mut changed = false;
            for (b, block) in p.blocks.iter().enumerate() {
                for phi in &block.phis {
                    let x = phi
                        .args
                        .iter()
                        .fold(Abs::Clean, |x, a| x.join(t.abs[a.0 as usize]));
                    changed |= join_into(&mut t.abs[phi.value.0 as usize], x);
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    let guard = t.guard((b, i));
                    let get = |v: Value| t.seen(v, guard);
                    let data = Reads {
                        inst,
                        operands: &operands[b][i],
                    };
                    let access = prep.access[b][i];
                    if let Some(s) = access.store {
                        let stored = prep.stored[b][i].iter().fold(Abs::Clean, |x, &v| x.join(get(v)));
                        if stored.tainted() {
                            let m = &mut memory[s.index()];
                            changed |= join_into(m, stored);
                            changed |= dirty[s.index()].add(reach, (b, i));
                        }
                    }
                    outs.clear();
                    if sources.binary_search(&(b, i)).is_ok() {
                        outs.extend(inst.writes.iter().map(|w| (w.1, Abs::Ptr(false))));
                    } else if let Some(s) = access.load {
                        // What a load gives is memory; its address is no part of it.
                        let loaded = if dirty[s.index()].reaches((b, i)) {
                            memory[s.index()]
                        } else {
                            Abs::Clean
                        };
                        outs.extend(inst.writes.iter().map(|w| (w.1, loaded)));
                    } else if prep.values[b][i].iter().all(|&v| !get(v).tainted()) {
                        // (what `transfer` gives without tainted data)
                        outs.extend(inst.writes.iter().map(|w| (w.1, Abs::Clean)));
                    } else {
                        outs.extend(transfer(inst, &data, &get, &high, &kind));
                    }
                    // Where some lane that gets here may not run it, a VGPR
                    // write keeps the old value there.
                    let whole = t.whole((b, i));
                    olds.clear();
                    olds.extend(inst.writes.iter().map(|w| match (whole, w.0) {
                        (false, Reg::V(_)) => {
                            inst.read(w.0).map_or(Abs::Clean, |v| t.abs[v.0 as usize])
                        }
                        _ => Abs::Clean,
                    }));
                    for (&(v, x), &old) in outs.iter().zip(&olds) {
                        let k = v.0 as usize;
                        changed |= join_into(&mut t.abs[k], x.join(old));
                        if let Some(g) = guard {
                            let was = t.fresh[k];
                            let now = (g, was.map_or(x, |w| w.1.join(x)));
                            t.fresh[k] = Some(now);
                            changed |= was != Some(now);
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        t
    }

    /// The guard of the vector instruction at `site` ([`Structured::guards`]),
    /// when there is one.
    pub(crate) fn guard(&self, (b, i): Site) -> Option<Bool> {
        self.prep.lanes?.guards.get(b)?.get(i).copied().flatten()
    }

    /// What every analysis of the program shares.
    pub(crate) fn prep(&self) -> &'a Prep<'a> {
        self.prep
    }

    /// The program's structure (`None` where it failed).
    pub(crate) fn lanes(&self) -> Option<&'a Structured> {
        self.prep.lanes
    }

    /// Whether every lane that runs the instruction at `reader` sees what the
    /// instruction at `def` wrote, not an old value a guarded VGPR write
    /// keeps ([`Self::must_node`]'s rule): `def` runs in every lane that gets
    /// to it, or `reader`'s guard implies `def`'s.
    pub(crate) fn fresh_for(&self, def: Site, reader: Site) -> bool {
        self.whole(def)
            || self
                .guard(reader)
                .zip(self.guard(def))
                .is_some_and(|(at, g)| self.implies(at, g))
    }

    /// Whether every lane that gets to the instruction at `site` runs it.
    pub(crate) fn whole(&self, (b, i): Site) -> bool {
        self.prep.lanes.is_some_and(|st| {
            st.guards
                .get(b)
                .and_then(|g| g.get(i))
                .is_some_and(Option::is_none)
        })
    }

    /// What `v` holds in the lanes that run an instruction under `guard`:
    /// without the old value a guarded write keeps where its guard is false,
    /// when `guard` implies that guard.
    fn seen(&self, v: Value, guard: Option<Bool>) -> Abs {
        let k = v.0 as usize;
        let all = self.abs.get(k).copied().unwrap_or(Abs::Top);
        match (guard, self.fresh.get(k).copied().flatten()) {
            (Some(at), Some((g, x))) if self.implies(at, g) => x,
            _ => all,
        }
    }

    fn implies(&self, a: Bool, b: Bool) -> bool {
        if a == b || b == Bool::TRUE {
            return true;
        }
        let Some(st) = self.prep.lanes else { return false };
        *self
            .implied
            .borrow_mut()
            .entry((a, b))
            .or_insert_with(|| !st.bools.meet(&[(a, true), (b, false)]))
    }

    /// What `v` holds where the instruction at `site` reads it.
    pub(crate) fn abs_at(&self, v: Value, site: Site) -> Abs {
        self.seen(v, self.guard(site))
    }

    /// Whether `v`, as the instruction at `site` reads it, is made from the
    /// node tests' results in every lane and on every path: a may-taint
    /// ([`Abs`]) joins an untainted value away (`Clean.join(x) == x`), so a
    /// select, a phi or the old value a guarded write keeps that brings in
    /// any untainted value (an unrelated address, a constant) is not. Other
    /// operations keep their tainted operands' provenance (an untainted
    /// operand there is an offset or a shift, no other address). A load is
    /// not: memory holds the join of what was stored.
    pub(crate) fn must_node(&self, p: &Program, v: Value, site: Site) -> bool {
        self.must(p, v, Some(site), &mut FxHashSet::default())
    }

    fn must(
        &self,
        p: &Program,
        v: Value,
        reader: Option<Site>,
        seen: &mut FxHashSet<(Value, Option<Site>)>,
    ) -> bool {
        let at = |v: Value, reader: Option<Site>| match reader {
            Some(s) => self.abs_at(v, s),
            None => self.abs.get(v.0 as usize).copied().unwrap_or(Abs::Top),
        };
        if !at(v, reader).tainted() {
            return false;
        }
        // A cycle of tainted values brings in nothing untainted.
        if !seen.insert((v, reader)) {
            return true;
        }
        if seen.len() > 256 {
            return false;
        }
        if let Some(args) = self.prep.phis.get(&v) {
            return args.iter().all(|&a| self.must(p, a, None, seen));
        }
        let Some(d) = self.prep.defs.get(v.0 as usize).copied().flatten() else {
            return false;
        };
        let Some(inst) = p.blocks.get(d.0).and_then(|b| b.insts.get(d.1)) else {
            return false;
        };
        let Some(w) = inst.writes.iter().find(|w| w.1 == v) else {
            return false;
        };
        // Lanes that do not run a guarded VGPR write keep the old value,
        // unless the reader runs only where the writer does. Those lanes do
        // not run the write either, so the old value is followed with no
        // reader: an earlier write under the same guard keeps theirs too.
        let fresh = self.whole(d)
            || !matches!(w.0, Reg::V(_))
            || reader.is_some_and(|r| {
                self.guard(r)
                    .zip(self.guard(d))
                    .is_some_and(|(at, g)| self.implies(at, g))
            });
        if !fresh && !inst.read(w.0).is_some_and(|old| self.must(p, old, None, seen)) {
            return false;
        }
        if self.sources.binary_search(&d).is_ok() {
            return true;
        }
        if access(inst).load.is_some() {
            return false;
        }
        let src: &[Operand] = match &inst.fields {
            Fields::Valu(u) => &u.src,
            Fields::Sop { src, .. } => src,
            _ => &[],
        };
        let k = match &inst.fields {
            Fields::Valu(u) => u.dst.as_ref(),
            Fields::Sop { dst, .. } => dst.as_ref(),
            _ => None,
        }
        .and_then(|dst| regs_of(dst).iter().position(|&r| r == w.0))
        .unwrap_or(0) as u8;
        // Every operand a selection may choose, untainted or not.
        let chosen = |ops: &[Operand], seen: &mut FxHashSet<(Value, Option<Site>)>| {
            !ops.is_empty()
                && ops.iter().all(|op| {
                    operand_value(inst, op, k).is_some_and(|u| self.must(p, u, Some(d), seen))
                })
        };
        match inst.name() {
            "v_cndmask_b32" | "s_cselect_b32" | "s_cselect_b64" => {
                chosen(&src[..2.min(src.len())], seen)
            }
            "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32" | "v_min3_u32"
            | "v_max3_u32" | "v_med3_u32" | "v_min3_i32" | "v_max3_i32" | "v_med3_i32"
            | "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => chosen(src, seen),
            "v_writelane_b32" => {
                chosen(&src[..1.min(src.len())], seen)
                    && inst.read(w.0).is_some_and(|old| self.must(p, old, Some(d), seen))
            }
            _ => {
                let operands = crate::ir::operand_reads(p, inst);
                let data = Reads {
                    inst,
                    operands: &operands,
                };
                let tainted: Vec<Value> = data
                    .values()
                    .filter(|&u| at(u, Some(d)).tainted())
                    .collect();
                // The written value itself is made from a node test's result,
                // not only the old value inactive lanes keep.
                !tainted.is_empty()
                    && tainted.into_iter().all(|u| self.must(p, u, Some(d), seen))
            }
        }
    }

    /// Whether the global load `inst` at `site` may read a byte of a
    /// triangle node a lifted node test gave: its address is tainted, and not
    /// known to be bytes 64..127 of a node ([module](self)).
    pub(crate) fn may_read_triangle(&self, inst: &Inst, site: Site) -> bool {
        let Fields::Flat {
            addr,
            saddr,
            offset,
            ..
        } = &inst.fields
        else {
            return true;
        };
        let read = |r: Reg| inst.read(r).map_or(Abs::Top, |v| self.abs_at(v, site));
        let dwords = |op: &Option<Operand>| -> Vec<Abs> {
            match *op {
                Some(Operand::Vector { reg, dwords }) => (0..dwords)
                    .map(|k| read(Reg::V(reg.wrapping_add(k))))
                    .collect(),
                Some(Operand::Scalar { code, dwords }) if code != NULL => (0..dwords)
                    .map(|k| read(Reg::S(code.wrapping_add(k))))
                    .collect(),
                _ => Vec::new(),
            }
        };
        let (address, base) = (dwords(addr), dwords(saddr));
        if !address.iter().chain(&base).any(|a| a.tainted()) {
            return false;
        }
        let span = 4 * load_dwords(inst.name());
        match address.first() {
            Some(&Abs::Node(k, instance)) if base.is_empty() => {
                let start = i64::from(k) + i64::from(*offset);
                let low = if instance { 0 } else { 64 };
                !(start >= low && start + span <= 128)
            }
            _ => true,
        }
    }
}

/// Joins `x` into `slot`; whether that changed it.
fn join_into(slot: &mut Abs, x: Abs) -> bool {
    let joined = slot.join(x);
    let new = joined != *slot;
    *slot = joined;
    new
}

/// Dwords a `global_load_*` reads (at most 4).
fn load_dwords(name: &str) -> i64 {
    match name.rsplit('_').next() {
        Some("dwordx2") => 2,
        Some("dwordx3") => 3,
        Some("dwordx4") => 4,
        _ => 1,
    }
}

/// An instruction's data reads.
struct Reads<'a> {
    inst: &'a Inst,
    /// [`crate::ir::operand_reads`].
    operands: &'a [Reg],
}

impl Reads<'_> {
    /// The values read as data: the operands but EXEC, which a vector
    /// instruction reads as its lane mask unless it names it as an operand.
    /// (The old value a VGPR write keeps is joined by the caller.)
    fn values(&self) -> impl Iterator<Item = Value> + '_ {
        let mask_only = match &self.inst.fields {
            Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => false,
            Fields::Valu(v) => !v.src.iter().any(names_exec),
            _ => true,
        };
        self.inst
            .reads
            .iter()
            .filter(move |r| !(mask_only && is_exec(r.0)))
            .filter(|r| self.operands.contains(&r.0))
            .map(|r| r.1)
    }
}

/// Dword `k` of operand `op` as `inst` reads it: a register's value, or
/// `None` for a constant.
fn operand_value(inst: &Inst, op: &Operand, k: u8) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code.wrapping_add(k))),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg.wrapping_add(k))),
        _ => None,
    }
}

/// The 32-bit value of a constant operand.
fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(x) => Some(x),
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Scalar { code: NULL, .. } => Some(0),
        _ => None,
    }
}

/// The registers of the destination operand `op`, one per dword.
fn regs_of(op: &Operand) -> Vec<Reg> {
    match *op {
        Operand::Vector { reg, dwords } => {
            (0..dwords).map(|k| Reg::V(reg.wrapping_add(k))).collect()
        }
        Operand::Scalar { code, dwords } if code != NULL => {
            (0..dwords).map(|k| Reg::S(code.wrapping_add(k))).collect()
        }
        _ => Vec::new(),
    }
}

/// What `inst`, no memory access, writes ([module](self)).
fn transfer(
    inst: &Inst,
    data: &Reads,
    get: &dyn Fn(Value) -> Abs,
    high: &dyn Fn(Value) -> bool,
    kind: &dyn Fn(Value) -> Option<(Value, bool)>,
) -> Vec<(Value, Abs)> {
    let any = data.values().fold(Abs::Clean, |x, v| x.join(get(v)));
    let mut out: Vec<(Value, Abs)> = inst
        .writes
        .iter()
        .map(|w| (w.1, if any.tainted() { Abs::Top } else { Abs::Clean }))
        .collect();
    if !any.tainted() {
        return out;
    }
    let (dst, src): (Option<&Operand>, &[Operand]) = match &inst.fields {
        Fields::Valu(v) => {
            // A lane select or a byte of a source is no copy of it.
            let plain = v.sdwa.is_none_or(|s| s.src_sel[0] == 6 && s.dst_sel == 6);
            if !plain || v.neg != 0 || v.abs != 0 || v.omod != 0 || v.clamp {
                return out;
            }
            (v.dst.as_ref(), &v.src)
        }
        Fields::Sop { dst, src, .. } => (dst.as_ref(), src),
        _ => return out,
    };
    let Some(dst) = dst else { return out };
    let regs = regs_of(dst);
    let of = |op: &Operand, k: u8| operand_value(inst, op, k).map_or(Abs::Clean, get);
    let old = |k: usize| {
        regs.get(k)
            .and_then(|&r| inst.read(r))
            .map_or(Abs::Clean, get)
    };
    let name = inst.name();
    let mut put = |k: usize, x: Abs| {
        if let Some(&r) = regs.get(k)
            && let Some(w) = inst.writes.iter().position(|w| w.0 == r)
        {
            out[w].1 = x;
        }
    };
    let joined = |ops: &[Operand], k: u8| ops.iter().fold(Abs::Clean, |x, op| x.join(of(op, k)));
    let shift = |op: &Operand| constant(op).map(|s| s & 63);
    // Bits 0..29 clear: a sort key the title puts above a pointer's index bits.
    let tag = |op: &Operand| match constant(op) {
        Some(c) => c & INDEX_BITS == 0 || c & INDEX_BITS == INDEX_BITS,
        None => operand_value(inst, op, 0).is_some_and(high),
    };
    let ptr = |op: &Operand| of(op, 0).ptr().is_some();
    // A pointer operand's kind flag (instance or not), for the rules that keep it.
    let pk = |op: &Operand| of(op, 0).ptr().unwrap_or(false);
    match name {
        "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32" | "v_mov_b64" => {
            for k in 0..regs.len() {
                put(k, of(&src[0], k as u8));
            }
        }
        "s_mov_b64" => {
            for k in 0..2 {
                put(k, of(&src[0], k as u8));
            }
        }
        "v_writelane_b32" => {
            let x = of(&src[0], 0).join(old(0));
            if let Some(&r) = regs.first()
                && let Some(w) = inst.writes.iter().position(|w| w.0 == r)
            {
                out[w].1 = x;
            }
        }
        "v_cndmask_b32" if src.len() == 3 => {
            // `cond ? src1 : src0`; a pointer chosen on its kind being 6
            // (`v_cmp_eq_u32 c, 6, ptr & 7`) is an instance's.
            let test = operand_value(inst, &src[2], 0).and_then(kind);
            let side = |k: usize| {
                let x = of(&src[k], 0);
                let v = operand_value(inst, &src[k], 0);
                match (x, test) {
                    (Abs::Ptr(_), Some((p, eq))) if v == Some(p) && eq == (k == 1) => {
                        Abs::Ptr(true)
                    }
                    _ => x,
                }
            };
            put(0, side(0).join(side(1)));
        }
        "v_cndmask_b32" | "s_cselect_b32" => put(0, joined(&src[..2.min(src.len())], 0)),
        "s_cselect_b64" => {
            for k in 0..2 {
                put(k, joined(&src[..2.min(src.len())], k as u8));
            }
        }
        "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32" | "v_min3_u32" | "v_max3_u32"
        | "v_med3_u32" | "v_min3_i32" | "v_max3_i32" | "v_med3_i32" | "s_min_u32" | "s_max_u32"
        | "s_min_i32" | "s_max_i32" => put(0, joined(src, 0)),
        // A bit field from bit 0 that keeps the index bits (the title's
        // stack keeps a pointer without its sort key).
        "v_bfe_u32" | "v_bfe_i32" if src.len() == 3 => {
            if ptr(&src[0])
                && constant(&src[1]) == Some(0)
                && constant(&src[2]).is_some_and(|w| w & 31 >= 29)
            {
                put(0, Abs::Ptr(pk(&src[0])));
            }
        }
        "s_bfe_u32" | "s_bfe_i32" if src.len() == 2 => {
            if ptr(&src[0]) && constant(&src[1]).is_some_and(|c| c & 31 == 0 && c >> 16 & 127 >= 29)
            {
                put(0, Abs::Ptr(pk(&src[0])));
            }
        }
        "v_and_b32" | "s_and_b32" if src.len() == 2 => {
            let keeps = |m: &Operand| constant(m).is_some_and(|m| m & INDEX_BITS == INDEX_BITS);
            if ptr(&src[0]) && keeps(&src[1]) {
                put(0, Abs::Ptr(pk(&src[0])));
            } else if ptr(&src[1]) && keeps(&src[0]) {
                put(0, Abs::Ptr(pk(&src[1])));
            }
        }
        // A sort key or-ed in above the index bits.
        "v_lshl_or_b32" if src.len() == 3 => {
            if ptr(&src[2]) && shift(&src[1]).is_some_and(|s| s >= 29) {
                put(0, Abs::Ptr(pk(&src[2])));
            }
        }
        "v_and_or_b32" if src.len() == 3 => {
            if ptr(&src[2]) && constant(&src[1]).is_some_and(|m| m & INDEX_BITS == 0) {
                put(0, Abs::Ptr(pk(&src[2])));
            }
        }
        "v_or3_b32" if src.len() == 3 => {
            let ptrs: Vec<&Operand> = src.iter().filter(|op| ptr(op)).collect();
            if let [p] = ptrs[..]
                && src.iter().all(|op| ptr(op) || tag(op))
            {
                put(0, Abs::Ptr(pk(p)));
            }
        }
        "v_lshrrev_b32" if src.len() == 2 => {
            if shift(&src[0]) == Some(3)
                && let Some(i) = of(&src[1], 0).ptr()
            {
                put(0, Abs::Index(i));
            }
        }
        "s_lshr_b32" if src.len() == 2 => {
            if shift(&src[1]) == Some(3)
                && let Some(i) = of(&src[0], 0).ptr()
            {
                put(0, Abs::Index(i));
            }
        }
        "v_lshlrev_b32" if src.len() == 2 => {
            if shift(&src[0]) == Some(6)
                && let Abs::Index(i) = of(&src[1], 0)
            {
                put(0, Abs::Node(0, i));
            }
        }
        "s_lshl_b32" if src.len() == 2 => {
            if shift(&src[1]) == Some(6)
                && let Abs::Index(i) = of(&src[0], 0)
            {
                put(0, Abs::Node(0, i));
            }
        }
        // The high dword takes bits of the low one: it stays unknown.
        "v_lshlrev_b64" if src.len() == 2 => {
            if shift(&src[0]) == Some(6)
                && let Abs::Index(i) = of(&src[1], 0)
            {
                put(0, Abs::Node(0, i));
            }
        }
        "s_lshl_b64" if src.len() == 2 => {
            if shift(&src[1]) == Some(6)
                && let Abs::Index(i) = of(&src[0], 0)
            {
                put(0, Abs::Node(0, i));
            }
        }
        "v_add_nc_u32" | "v_add_u32" | "v_add_co_u32" | "s_add_u32" | "s_add_i32"
        | "v_add3_u32" | "v_add_co_ci_u32" | "s_addc_u32" => {
            // A carry-in may move the node: only a plain add keeps it.
            let terms = if matches!(name, "v_add_co_ci_u32" | "s_addc_u32") {
                return out;
            } else {
                src
            };
            let nodes: Vec<(i32, bool)> = terms
                .iter()
                .filter_map(|op| match of(op, 0) {
                    Abs::Node(k, i) => Some((k, i)),
                    _ => None,
                })
                .collect();
            let others_clean = terms
                .iter()
                .all(|op| matches!(of(op, 0), Abs::Clean | Abs::Node(..)));
            if let [(k, i)] = nodes[..]
                && others_clean
            {
                let c = terms
                    .iter()
                    .filter_map(constant)
                    .fold(0i64, |s, c| s + i64::from(c as i32));
                let k = i64::from(k) + c;
                if (-4096..4096).contains(&k) {
                    put(0, Abs::Node(k as i32, i));
                }
            }
        }
        "v_or_b32" | "s_or_b32" if src.len() == 2 && ptr(&src[0]) && tag(&src[1]) => {
            put(0, Abs::Ptr(pk(&src[0])));
        }
        "v_or_b32" | "s_or_b32" if src.len() == 2 && ptr(&src[1]) && tag(&src[0]) => {
            put(0, Abs::Ptr(pk(&src[1])));
        }
        "v_or_b32" | "s_or_b32" if src.len() == 2 => {
            let (a, b) = (of(&src[0], 0), of(&src[1], 0));
            let node = match (a, b) {
                (Abs::Node(k, i), Abs::Clean) => constant(&src[1]).map(|c| (k, i, c)),
                (Abs::Clean, Abs::Node(k, i)) => constant(&src[0]).map(|c| (k, i, c)),
                _ => None,
            };
            if let Some((k, i, c)) = node
                && c < 64
                && k >= 0
                && (k as u32) & c == 0
            {
                put(0, Abs::Node(k + c as i32, i));
            }
        }
        _ => {}
    }
    out
}

/// The bits of a node pointer the title's node index comes from (`>> 3`):
/// its sort key goes above them.
const INDEX_BITS: u32 = 0x1fff_fff8;

/// For a lane mask `v` that `v_cmp_eq_u32` / `v_cmp_ne_u32` made of a
/// pointer's kind and 6 (`ptr & 7`): the pointer, and whether the mask holds
/// where the kind is 6 (`eq`) or where it is not.
fn instance_test(p: &Program, defs: &[Option<Site>], v: Value) -> Option<(Value, bool)> {
    let def = |v: Value| {
        let (b, i) = (*defs.get(v.0 as usize)?)?;
        let inst = &p.blocks[b].insts[i];
        let Fields::Valu(x) = &inst.fields else {
            return None;
        };
        (x.sdwa.is_none() && x.dpp.is_none() && inst.writes.first()?.1 == v)
            .then_some((inst, &x.src))
    };
    let (cmp, src) = def(v)?;
    let eq = match cmp.name() {
        "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
        "v_cmp_ne_u32" | "v_cmp_ne_i32" | "v_cmp_lg_u32" => false,
        _ => return None,
    };
    let [a, b] = &src[..] else { return None };
    let k = match (constant(a), constant(b)) {
        (Some(6), None) => operand_value(cmp, b, 0)?,
        (None, Some(6)) => operand_value(cmp, a, 0)?,
        _ => return None,
    };
    let (and, src) = def(k)?;
    if and.name() != "v_and_b32" {
        return None;
    }
    let [a, b] = &src[..] else { return None };
    let ptr = match (constant(a), constant(b)) {
        (Some(7), None) => operand_value(and, b, 0)?,
        (None, Some(7)) => operand_value(and, a, 0)?,
        _ => return None,
    };
    Some((ptr, eq))
}

/// Whether value `v`, or-ed into a node pointer, leaves its index bits as
/// they are or sets them all (no node), as its definition shows: a shift
/// left by 29 or more, a mask without those bits, or a choice among
/// constants each of which is one or the other (`-1`, a tag in bits 0..3).
fn high_only(p: &Program, defs: &[Option<Site>], v: Value) -> bool {
    index_safe(p, defs, v, 3)
}

fn index_safe(p: &Program, defs: &[Option<Site>], v: Value, depth: u8) -> bool {
    let Some(Some((b, i))) = defs.get(v.0 as usize) else {
        return false;
    };
    let inst = &p.blocks[*b].insts[*i];
    if depth == 0 || inst.writes.first().map(|w| w.1) != Some(v) {
        return false;
    }
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(x) if x.sdwa.is_none() && x.dpp.is_none() => &x.src,
        Fields::Sop { src, .. } => src,
        _ => return false,
    };
    let c = |k: usize| src.get(k).and_then(constant);
    let safe = |c: u32| c & INDEX_BITS == 0 || c & INDEX_BITS == INDEX_BITS;
    let operand = |k: usize| match src.get(k) {
        Some(op) => match constant(op) {
            Some(c) => safe(c),
            None => operand_value(inst, op, 0).is_some_and(|v| index_safe(p, defs, v, depth - 1)),
        },
        None => false,
    };
    match inst.name() {
        "v_lshlrev_b32" => c(0).is_some_and(|s| s & 31 >= 29),
        "s_lshl_b32" => c(1).is_some_and(|s| s & 31 >= 29),
        "v_and_b32" | "s_and_b32" => {
            c(0).is_some_and(|m| m & INDEX_BITS == 0) || c(1).is_some_and(|m| m & INDEX_BITS == 0)
        }
        "v_mov_b32" | "s_mov_b32" => operand(0),
        "v_cndmask_b32" | "s_cselect_b32" => operand(0) && operand(1),
        _ => false,
    }
}

fn value_count(p: &Program) -> usize {
    let mut n = 0u32;
    let mut see = |v: Value| n = n.max(v.0 + 1);
    p.inputs.iter().for_each(|i| see(i.1));
    for block in &p.blocks {
        for phi in &block.phis {
            see(phi.value);
            phi.args.iter().for_each(|&a| see(a));
        }
        for inst in &block.insts {
            inst.reads.iter().chain(&inst.writes).for_each(|r| see(r.1));
        }
    }
    n as usize
}

fn is_exec(reg: Reg) -> bool {
    matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
}

fn names_exec(op: &Operand) -> bool {
    matches!(*op, Operand::Scalar { code, dwords } if code <= EXEC + 1 && code + dwords > EXEC)
}

/// The values a store or atomic `inst` writes to memory (its data operands).
fn stored(inst: &Inst) -> Vec<Value> {
    let ops: Vec<&Operand> = match &inst.fields {
        Fields::Ds { data, .. } => data.iter().collect(),
        Fields::Flat { data, .. } => data.iter().collect(),
        Fields::Buffer { data, .. } | Fields::Smem { data, .. } => data.iter().collect(),
        Fields::Image { data, .. } => vec![data],
        _ => Vec::new(),
    };
    let mut out = Vec::new();
    for op in ops {
        for r in regs_of(op) {
            if let Some(v) = inst.read(r) {
                out.push(v);
            }
        }
    }
    // A load into LDS stores what it loads: unknown.
    if out.is_empty()
        && matches!(
            inst.fields,
            Fields::Flat { lds: true, .. } | Fields::Buffer { lds: true, .. }
        )
    {
        out.extend(inst.reads.iter().map(|r| r.1));
    }
    out
}

/// What `inst` loads and stores ([`Access`]).
fn access(inst: &Inst) -> Access {
    let name = inst.name();
    let rw = |load: bool, store: bool, s: Space| Access {
        load: load.then_some(s),
        store: store.then_some(s),
    };
    let atomic = name.contains("atomic");
    match &inst.fields {
        Fields::Ds { dst, data, gds, .. } => {
            if matches!(
                name,
                "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32"
            ) {
                return Access::default();
            }
            let s = if *gds || name.starts_with("ds_gws") {
                Space::Other
            } else {
                Space::Lds
            };
            rw(dst.is_some() || name.contains("rtn"), !data.is_empty(), s)
        }
        Fields::Flat { lds: true, .. } | Fields::Buffer { lds: true, .. } => Access {
            load: Some(Space::Other),
            store: Some(Space::Lds),
        },
        Fields::Flat { dst, .. } => {
            let store = name.contains("store") || atomic;
            rw(dst.is_some() || name.contains("load"), store, Space::Other)
        }
        Fields::Buffer { data: None, .. } => Access::default(),
        Fields::Buffer { .. } | Fields::Smem { .. } => {
            let store = name.contains("_store_") || atomic;
            let load = name.contains("_load_") || atomic && !inst.writes.is_empty();
            rw(load, store, Space::Other)
        }
        Fields::Image { .. } => {
            let store = name.contains("_store") || atomic;
            rw(!inst.writes.is_empty(), store, Space::Other)
        }
        _ => Access::default(),
    }
}

/// Blocks reachable from each block by one edge or more.
struct Reach {
    words: usize,
    bits: Vec<u64>,
}

impl Reach {
    fn new(p: &Program) -> Reach {
        let n = p.blocks.len();
        let words = n.div_ceil(64);
        let mut bits = vec![0u64; n * words];
        let mut stack = Vec::new();
        for b in 0..n {
            let row = &mut bits[b * words..(b + 1) * words];
            stack.extend(p.blocks[b].exit.successors());
            while let Some(s) = stack.pop() {
                if row[s / 64] >> (s % 64) & 1 == 0 {
                    row[s / 64] |= 1 << (s % 64);
                    stack.extend(p.blocks[s].exit.successors());
                }
            }
        }
        Reach { words, bits }
    }

    fn row(&self, b: usize) -> &[u64] {
        &self.bits[b * self.words..(b + 1) * self.words]
    }
}

/// Where tainted stores of one space reach.
struct Dirty {
    /// Blocks entered after a tainted store.
    entered: Vec<u64>,
    /// Per block, the index of its first tainted store.
    first: Vec<usize>,
}

impl Dirty {
    fn new(blocks: usize) -> Dirty {
        Dirty {
            entered: vec![0; blocks.div_ceil(64)],
            first: vec![usize::MAX; blocks],
        }
    }

    /// Adds a tainted store at `site`; whether it was new.
    fn add(&mut self, reach: &Reach, (b, i): Site) -> bool {
        if self.first[b] <= i {
            return false;
        }
        self.first[b] = i;
        for (w, r) in self.entered.iter_mut().zip(reach.row(b)) {
            *w |= r;
        }
        true
    }

    /// Whether a tainted store runs before `site` on some path.
    fn reaches(&self, (b, i): Site) -> bool {
        self.entered[b / 64] >> (b % 64) & 1 != 0 || self.first[b] < i
    }
}

/// A small GFX10 encoder for the analyses' tests (opcodes by name, wave32).
#[cfg(test)]
pub(crate) mod asm {
    use crate::gfx10::{Encoding, Instruction};

    /// A source operand.
    #[derive(Clone, Copy)]
    pub enum Src {
        V(u8),
        S(u8),
        K(i32),
        Lit(u32),
        Vcc,
    }

    impl Src {
        fn code(self) -> u32 {
            match self {
                Src::V(n) => 256 + u32::from(n),
                Src::S(n) => u32::from(n),
                Src::K(n) if n >= 0 => 128 + n as u32,
                Src::K(n) => (192 - n) as u32,
                Src::Lit(_) => 255,
                Src::Vcc => 106,
            }
        }

        fn literal(self) -> Option<u32> {
            match self {
                Src::Lit(x) => Some(x),
                _ => None,
            }
        }
    }

    fn op(encoding: Encoding, name: &str) -> u32 {
        (0..1024u16)
            .find(|&opcode| {
                Instruction::probe(encoding, opcode)
                .name()
                    == Some(name)
            })
            .unwrap_or_else(|| panic!("no opcode {name}")) as u32
    }

    #[derive(Default)]
    pub struct Asm {
        pub words: Vec<u32>,
    }

    impl Asm {
        /// The byte offset of the next instruction.
        pub fn at(&self) -> usize {
            4 * self.words.len()
        }

        fn put(&mut self, words: &[u32], srcs: &[Src]) -> usize {
            let at = self.at();
            self.words.extend(words);
            if let Some(l) = srcs.iter().find_map(|s| s.literal()) {
                self.words.push(l);
            }
            at
        }

        pub fn vop1(&mut self, name: &str, vdst: u8, src: Src) -> usize {
            let w = 0x3f << 25 | u32::from(vdst) << 17 | op(Encoding::Vop1, name) << 9 | src.code();
            self.put(&[w], &[src])
        }

        pub fn vop2(&mut self, name: &str, vdst: u8, src0: Src, vsrc1: u8) -> usize {
            let w = op(Encoding::Vop2, name) << 25
                | u32::from(vdst) << 17
                | u32::from(vsrc1) << 9
                | src0.code();
            self.put(&[w], &[src0])
        }

        /// A compare into VCC.
        pub fn vopc(&mut self, name: &str, src0: Src, vsrc1: u8) -> usize {
            let w =
                0x3e << 25 | op(Encoding::Vopc, name) << 17 | u32::from(vsrc1) << 9 | src0.code();
            self.put(&[w], &[src0])
        }

        pub fn vop3(&mut self, name: &str, vdst: u8, srcs: &[Src]) -> usize {
            let w0 = 0x35 << 26 | op(Encoding::Vop3, name) << 16 | u32::from(vdst);
            let w1 = srcs
                .iter()
                .enumerate()
                .fold(0, |w, (k, s)| w | s.code() << (9 * k));
            self.put(&[w0, w1], srcs)
        }

        pub fn sopc(&mut self, name: &str, s0: Src, s1: Src) -> usize {
            let w = 0x17e << 23 | op(Encoding::Sopc, name) << 16 | s1.code() << 8 | s0.code();
            self.put(&[w], &[s0, s1])
        }

        /// A branch to byte `to`.
        pub fn branch(&mut self, name: &str, to: usize) -> usize {
            let delta = (to as i64 - (self.at() as i64 + 4)) / 4;
            let w = 0x17f << 23 | op(Encoding::Sopp, name) << 16 | (delta as u32 & 0xffff);
            self.put(&[w], &[])
        }

        pub fn end(&mut self) -> usize {
            let w = 0x17f << 23 | op(Encoding::Sopp, "s_endpgm") << 16;
            self.put(&[w], &[])
        }

        /// A `global_*` access by a VGPR pair address, no scalar base.
        pub fn global(&mut self, name: &str, vdst: u8, addr: u8, data: u8, offset: i16) -> usize {
            let w0 =
                0x37 << 26 | op(Encoding::Global, name) << 18 | 2 << 14 | (offset as u32 & 0xfff);
            let w1 = u32::from(vdst) << 24 | 0x7d << 16 | u32::from(data) << 8 | u32::from(addr);
            self.put(&[w0, w1], &[])
        }

        pub fn ds(&mut self, name: &str, vdst: u8, addr: u8, data: u8) -> usize {
            let w0 = 0x36 << 26 | op(Encoding::Ds, name) << 18;
            let w1 = u32::from(vdst) << 24 | u32::from(data) << 8 | u32::from(addr);
            self.put(&[w0, w1], &[])
        }

        /// A scalar load of `s[sdata]` from `s[sbase:sbase+1] + offset`.
        pub fn smem(&mut self, name: &str, sdata: u8, sbase: u8, offset: i32) -> usize {
            self.smem_soffset(name, sdata, sbase, offset, 0x7d)
        }

        /// [`Self::smem`] plus the offset register `s[soffset]` (`0x7d`: none).
        pub fn smem_soffset(
            &mut self,
            name: &str,
            sdata: u8,
            sbase: u8,
            offset: i32,
            soffset: u8,
        ) -> usize {
            let w0 = 0x3d << 26
                | op(Encoding::Smem, name) << 18
                | u32::from(sdata) << 6
                | u32::from(sbase >> 1);
            let w1 = u32::from(soffset) << 25 | (offset as u32 & 0x1f_ffff);
            self.put(&[w0, w1], &[])
        }

        pub fn sop1(&mut self, name: &str, sdst: u8, s0: Src) -> usize {
            let w = 0x17d << 23 | u32::from(sdst) << 16 | op(Encoding::Sop1, name) << 8 | s0.code();
            self.put(&[w], &[s0])
        }

        pub fn sop2(&mut self, name: &str, sdst: u8, s0: Src, s1: Src) -> usize {
            let w = 0b10 << 30
                | op(Encoding::Sop2, name) << 23
                | u32::from(sdst) << 16
                | s1.code() << 8
                | s0.code();
            self.put(&[w], &[s0, s1])
        }

        /// `image_bvh64_intersect_ray v[vdata:+3], v[vaddr:+11], s[srsrc:+3]`.
        /// `image_bvh_intersect_ray v[vdata:+3], v[vaddr:+10], s[srsrc:+3]`
        /// (the 32-bit node test; its extent is `v[vaddr + 1]`).
        pub fn bvh(&mut self, vdata: u8, vaddr: u8, srsrc: u8) -> usize {
            let op = op(Encoding::Mimg, "image_bvh_intersect_ray");
            let w0 = 0x3c << 26 | (op & 0x7f) << 18 | op >> 7 | 1 << 15 | 1 << 12 | 0xf << 8;
            let w1 = u32::from(vaddr) | u32::from(vdata) << 8 | u32::from(srsrc / 4) << 16;
            self.put(&[w0, w1], &[])
        }

        pub fn bvh64(&mut self, vdata: u8, vaddr: u8, srsrc: u8) -> usize {
            let op = op(Encoding::Mimg, "image_bvh64_intersect_ray");
            let w0 = 0x3c << 26 | (op & 0x7f) << 18 | op >> 7 | 1 << 15 | 1 << 12 | 0xf << 8;
            let w1 = u32::from(vaddr) | u32::from(vdata) << 8 | u32::from(srsrc / 4) << 16;
            self.put(&[w0, w1], &[])
        }

        pub fn bytes(&self) -> Vec<u8> {
            self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
        }
    }

    /// The site of the instruction at byte `at` of `p`.
    pub fn site(p: &crate::ir::Program, at: usize) -> crate::resource::Site {
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.machine.offset == at {
                    return (b, i);
                }
            }
        }
        panic!("no instruction at {at:#x}")
    }
}

#[cfg(test)]
mod tests {
    use super::asm::{Asm, Src::*, site};
    use super::*;

    fn build(a: &Asm) -> Program {
        crate::ir::build(&a.bytes(), false, 64).unwrap()
    }

    fn lifted(p: &Program, at: &[usize]) -> FxHashSet<Site> {
        at.iter().map(|&a| site(p, a)).collect()
    }

    /// [`super::c5_loads`] with `p`'s own structure.
    fn c5_loads(p: &Program, res: &Resources, lifted: &FxHashSet<Site>) -> Option<FxHashSet<Site>> {
        let lanes = crate::structure::structure(p).ok();
        super::c5_loads(p, res, &Prep::new(p, lanes.as_ref()), lifted)
    }

    /// `v[lo:lo+1] = node address of the pointer in v[ptr]`; `v[lo+2]` its
    /// metadata address (`| 48`) with the high dword in `v[lo+3]`.
    fn node_address(a: &mut Asm, lo: u8, ptr: u8) {
        a.vop2("v_lshrrev_b32", lo, K(3), ptr);
        a.vop1("v_mov_b32", lo + 1, K(0));
        a.vop3("v_lshlrev_b64", lo, &[K(6), V(lo)]);
        a.vop2("v_or_b32", lo + 2, K(48), lo);
        a.vop1("v_mov_b32", lo + 3, V(lo + 1));
    }

    #[test]
    fn a_lifted_pointers_metadata_load_is_checked_its_transform_and_others_are_not() {
        let mut a = Asm::default();
        let test = a.bvh64(0, 40, 0);
        node_address(&mut a, 4, 0);
        let metadata = a.global("global_load_dwordx4", 8, 6, 0, 0);
        let transform = a.global("global_load_dwordx3", 12, 4, 0, 64);
        let below = a.global("global_load_dword", 15, 4, 0, 44);
        let other = a.global("global_load_dword", 16, 20, 0, 48);
        a.end();
        let p = build(&a);
        let set = c5_loads(&p, &Resources::default(), &lifted(&p, &[test])).unwrap();
        assert!(set.contains(&site(&p, metadata)));
        assert!(!set.contains(&site(&p, transform)));
        // Bytes 44..48 of a node: the triangle's own bytes, so checked.
        assert!(set.contains(&site(&p, below)));
        assert!(!set.contains(&site(&p, other)));
        assert_eq!(global_loads(&p).len(), 4);
        // Nothing lifted: no load reads a given triangle.
        assert!(
            c5_loads(&p, &Resources::default(), &FxHashSet::default())
                .unwrap()
                .is_empty()
        );
        // A site that is no node test: every load keeps the check.
        assert_eq!(
            c5_loads(&p, &Resources::default(), &lifted(&p, &[metadata])),
            None
        );
    }

    #[test]
    fn a_pointer_through_the_lds_stack_is_tainted_but_not_before_its_push() {
        let mut a = Asm::default();
        let early = a.ds("ds_read_b32", 22, 30, 0);
        let test = a.bvh64(0, 40, 0);
        a.vop3("v_bfe_u32", 1, &[V(0), K(0), K(29)]);
        a.ds("ds_write_b32", 0, 30, 1);
        a.ds("ds_read_b32", 12, 31, 0);
        node_address(&mut a, 13, 12);
        let popped = a.global("global_load_dword", 17, 15, 0, 0);
        node_address(&mut a, 23, 22);
        let stale = a.global("global_load_dword", 27, 25, 0, 0);
        a.end();
        let p = build(&a);
        let set = c5_loads(&p, &Resources::default(), &lifted(&p, &[test])).unwrap();
        assert!(set.contains(&site(&p, popped)));
        // Read before anything tainted was pushed (no path from the push).
        let _ = early;
        assert!(!set.contains(&site(&p, stale)));
    }

    #[test]
    fn a_pointer_carried_around_a_loop_is_tainted_through_its_phi() {
        let mut a = Asm::default();
        a.vop1("v_mov_b32", 6, K(0));
        let top = a.at();
        let test = a.bvh64(0, 40, 0);
        a.vop1("v_mov_b32", 7, V(6));
        a.vop1("v_mov_b32", 6, V(0));
        a.sopc("s_cmp_eq_u32", S(4), K(0));
        a.branch("s_cbranch_scc1", top);
        node_address(&mut a, 8, 7);
        let carried = a.global("global_load_dword", 12, 10, 0, 0);
        a.end();
        let p = build(&a);
        let set = c5_loads(&p, &Resources::default(), &lifted(&p, &[test])).unwrap();
        assert!(set.contains(&site(&p, carried)));
    }

    #[test]
    fn a_pointer_chosen_on_kind_6_is_an_instances_and_not_checked() {
        for (cmp, checked) in [("v_cmp_eq_u32", false), ("v_cmp_ne_u32", true)] {
            let mut a = Asm::default();
            let test = a.bvh64(0, 40, 0);
            a.vop2("v_and_b32", 12, K(7), 0);
            a.vopc(cmp, K(6), 12);
            a.vop2("v_cndmask_b32", 13, V(14), 0);
            node_address(&mut a, 16, 13);
            let load = a.global("global_load_dwordx4", 20, 18, 0, 0);
            a.end();
            let p = build(&a);
            let set = c5_loads(&p, &Resources::default(), &lifted(&p, &[test])).unwrap();
            assert_eq!(set.contains(&site(&p, load)), checked, "{cmp}");
        }
    }

    #[test]
    fn a_pointer_spilled_to_memory_taints_what_is_loaded_after() {
        let mut a = Asm::default();
        let test = a.bvh64(0, 40, 0);
        a.global("global_store_dword", 0, 30, 0, 0);
        a.global("global_load_dword", 12, 32, 0, 0);
        node_address(&mut a, 13, 12);
        let load = a.global("global_load_dword", 17, 15, 0, 0);
        a.end();
        let p = build(&a);
        let set = c5_loads(&p, &Resources::default(), &lifted(&p, &[test])).unwrap();
        assert!(set.contains(&site(&p, load)));
    }

    #[test]
    fn an_unknown_change_of_a_pointer_keeps_every_load_of_it_checked() {
        let mut a = Asm::default();
        let test = a.bvh64(0, 40, 0);
        // Bits 16 up dropped: no longer the node the pointer names.
        a.vop3("v_bfe_u32", 1, &[V(0), K(0), K(16)]);
        node_address(&mut a, 4, 1);
        let transform = a.global("global_load_dword", 8, 4, 0, 76);
        // A sort key above bit 29 keeps it.
        a.vop3("v_lshl_or_b32", 2, &[V(3), K(29), V(0)]);
        node_address(&mut a, 10, 2);
        let keyed = a.global("global_load_dword", 14, 10, 0, 76);
        a.end();
        let p = build(&a);
        let set = c5_loads(&p, &Resources::default(), &lifted(&p, &[test])).unwrap();
        assert!(set.contains(&site(&p, transform)));
        assert!(!set.contains(&site(&p, keyed)));
    }
}
