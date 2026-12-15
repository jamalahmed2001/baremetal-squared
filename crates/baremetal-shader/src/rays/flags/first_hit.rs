//! `BAREMETAL_RT_FIRST_HIT` ([`crate::emit::rt_first_hit`]): the title
//! ends its search at the first hit it accepts, so the query may end it there
//! too (`ACCEPT_FIRST_HIT_AND_END_SEARCH`).
//!
//! What the lift's query does with the title's acceptance: a candidate the
//! title kept is the one its extent now is the distance of, and the lift
//! commits it when the title tests its next node (the top-level mark). Where
//! the title tests no node of the traversal once it has narrowed its extent,
//! it asks for no candidate after the first it accepted, whatever the query's
//! flags: then ending the search at the first accepted hit (the hardware's
//! first opaque one on the opaque path included) gives the title what it
//! would have taken from the candidates it judges itself. A title that goes
//! on (a closest hit, `32ed072b` LaserLightShadow) would get another hit.
//!
//! The proof ([`Cx::first_hit`]), on the SSA form of the traversal
//! ([`Traversal::region`]: the judge loop, for the 32-bit form with the
//! pair's top-level loop):
//!
//! - P0, the end and the extent: the judge loop selects its state "end" (0)
//!   against "go on" (3) and tests it against 3 ([`Cx::end_selects`]); the
//!   extent web ([`Cx::extent_web`]): every value the node tests of the
//!   traversal may read their extent from, through copies, selections and
//!   phis, has a value made in the traversal that is no copy of the
//!   extent (a candidate's distance): the title narrows its extent. A
//!   traversal without either is refused here (`32ed072b` has no end
//!   selection).
//! - P1 to P3, one lane at a time ([`Walk`]): from each entry of the
//!   traversal, a lane `L` of the structured program
//!   ([`crate::structure::Structured`]: each lane follows its own branches,
//!   runs a vector instruction where its guard holds) is followed on every
//!   path, with what is known of the values it sees ([`Fact`]: known bits of
//!   its own lane's value and of every lane's, its bit of a lane mask, a
//!   compare's result, its lane index, the lanes of a VGPR read across lanes)
//!   and the lane conditions of the branches it took. `L` has narrowed
//!   ([`Lane::narrowed`]) once it writes into the register a node test reads
//!   its extent from a value of the extent web that is not the traversal's
//!   entry extent. A lane that has narrowed must not run a node test of the
//!   traversal again: not the judge loop's (P1: the state it carries to the
//!   latch is the end its selection chose; P2: the latch drops a lane whose
//!   state is not "go on"), nor any after it leaves the judge loop (P3: the
//!   top-level loop takes the lane out of its lanes, and every later node
//!   test runs only in lanes it keeps), until it leaves the traversal for a
//!   block from which no path comes back. Every branch the walk cannot decide
//!   is taken both ways, every value it cannot follow is unknown: an unknown
//!   that may let a narrowed lane test a node refuses the site.
//!
//! Wave32 programs only (the lift's forms); a walk past its budget refuses.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use crate::rays::{FxHashMap, FxHashSet};

use super::prove_v2::{Known, compare, compare_op};
use super::{Arg, Cx, Traversal, arg, constant, plain_src};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Reg, Value};
use crate::resource::Site;
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// Lane states one block keeps before the walk gives up.
const MAX_STATES: usize = 48;
/// Instructions the walk steps through before it gives up.
const MAX_STEPS: usize = 3_000_000;
/// Lanes of a wave32 program (the lane index range of `v_readlane_b32`).
const LANES: usize = 32;

const NO_END: &str = "P0: no end select in the judge loop";
const NO_NARROWING: &str = "P0: no narrowing of the extent in the traversal";
const EXTENT_OUTSIDE: &str = "P0: the extent is written between passes of the traversal";
const NO_STRUCTURE: &str = "first hit: no lane structure";
const WAVE64: &str = "first hit: a wave64 program";
const JUDGE_AGAIN: &str =
    "P1/P2: a lane that narrowed its extent tests another node of the judge loop";
const TEST_AGAIN: &str = "P3: a lane that narrowed its extent tests a node after the judge loop";
const UNSETTLED: &str = "first hit: the lane walk does not settle";
const INDIRECT: &str = "first hit: an indirect branch in the traversal";
const NOT_LANES: &str = "first hit: the lowering takes branches wave-wide";

/// What the walk knows of a lane's value, beside known bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaneValue {
    /// The lane's index (`v_mbcnt_lo_u32_b32 -1, 0`).
    Index,
    /// `1 << ` the lane's index.
    OneHot,
}

/// What is known of one lane of a VGPR read across lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot {
    known: Known,
    /// Its bit of the followed lane is clear.
    clear: bool,
}

impl Slot {
    const NONE: Slot = Slot {
        known: Known::NONE,
        clear: false,
    };

    fn meet(self, o: Slot) -> Slot {
        Slot {
            known: self.known.join(o.known),
            clear: self.clear && o.clear,
        }
    }
}

/// What the walk knows of one value for the lane `L` it follows
/// ([module](self)). The default knows nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Fact {
    /// `L`'s value: its lane's of a VGPR, the wave's of a scalar.
    own: Known,
    /// Bits every lane's value has (a scalar's: [`Self::own`]).
    all: Known,
    /// `L`'s bit of the value as a lane mask.
    bit: Option<bool>,
    /// Every lane's value has `L`'s bit clear.
    all_clear: bool,
    /// A VALU compare's result in `L`, before EXEC ([`Atom::Lane`]).
    cmp: Option<bool>,
    /// A value of the extent web: `Some(true)` narrowed (a candidate's
    /// distance), `Some(false)` the traversal's entry extent.
    ext: Option<bool>,
    lane: Option<LaneValue>,
    /// Each lane's value (`v_writelane_b32` / `v_readlane_b32`).
    slots: Option<Rc<[Slot; LANES]>>,
}

impl Fact {
    fn unknown() -> Fact {
        Fact {
            own: Known::NONE,
            all: Known::NONE,
            bit: None,
            all_clear: false,
            cmp: None,
            ext: None,
            lane: None,
            slots: None,
        }
    }

    fn exact(c: u32) -> Fact {
        let bit = match c {
            0 => Some(false),
            u32::MAX => Some(true),
            _ => None,
        };
        Fact {
            own: Known::exact(c),
            all: Known::exact(c),
            bit,
            all_clear: c == 0,
            ..Fact::unknown()
        }
    }

    /// The same in every lane: a scalar's.
    fn scalar(mut self) -> Fact {
        self.all = self.own;
        self.all_clear = self.bit == Some(false);
        self.lane = None;
        self.slots = None;
        self
    }

    fn is_unknown(&self) -> bool {
        *self == Fact::unknown()
    }

    /// What holds of both.
    fn meet(&self, o: &Fact) -> Fact {
        let same = |a: Option<bool>, b: Option<bool>| if a == b { a } else { None };
        Fact {
            own: self.own.join(o.own),
            all: self.all.join(o.all),
            bit: same(self.bit, o.bit),
            all_clear: self.all_clear && o.all_clear,
            cmp: same(self.cmp, o.cmp),
            ext: same(self.ext, o.ext),
            lane: if self.lane == o.lane { self.lane } else { None },
            slots: match (&self.slots, &o.slots) {
                (Some(a), Some(b)) if Rc::ptr_eq(a, b) => Some(a.clone()),
                (Some(a), Some(b)) => {
                    let mut s = [Slot::NONE; LANES];
                    for (k, x) in s.iter_mut().enumerate() {
                        *x = a[k].meet(b[k]);
                    }
                    Some(Rc::new(s))
                }
                _ => None,
            },
        }
    }

    /// Lane `k`'s value, active or not: known only where written lane by
    /// lane ([`Fact::slots`]; [`Fact::all`] holds of active lanes only).
    fn slot(&self, k: usize) -> Slot {
        self.slots.as_ref().map_or(Slot::NONE, |s| s[k])
    }
}

/// `a ^ b`.
fn xor(a: Known, b: Known) -> Known {
    let mask = (a.ones() | a.zeros()) & (b.ones() | b.zeros());
    let x = (a.ones() ^ b.ones()) & mask;
    Known::of(x, mask & !x)
}

/// `!a`.
fn not(a: Known) -> Known {
    Known::of(a.zeros(), a.ones())
}

/// `a + b + carry`, `carry` known or not (LLVM's `computeForAddCarry`).
fn add(a: Known, b: Known, carry: Option<bool>) -> Known {
    let (c_zero, c_one) = (carry == Some(false), carry == Some(true));
    let max = (!a.zeros())
        .wrapping_add(!b.zeros())
        .wrapping_add(u32::from(!c_zero));
    let min = a
        .ones()
        .wrapping_add(b.ones())
        .wrapping_add(u32::from(c_one));
    let carry_zero = !(max ^ a.zeros() ^ b.zeros());
    let carry_one = min ^ a.ones() ^ b.ones();
    let known = (a.ones() | a.zeros()) & (b.ones() | b.zeros()) & (carry_zero | carry_one);
    Known::of(min & known, !max & known)
}

/// The bits a lane mask written by a compare may be `L`'s, where `L` runs it
/// (`runs`) and its compare is `cmp`.
fn compare_bit(runs: Option<bool>, cmp: Option<bool>) -> Option<bool> {
    match (runs, cmp) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), c) => c,
        (None, _) => None,
    }
}

/// `a & b` of lane bits.
fn and_bit(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

/// `a | b` of lane bits.
fn or_bit(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), Some(false)) => Some(false),
        _ => None,
    }
}

/// A lane condition a path took, with the values whose atoms it reads (it
/// no longer holds once one is made again).
#[derive(Debug, Clone, PartialEq, Eq)]
struct Con {
    b: Bool,
    holds: bool,
    of: Rc<[Value]>,
}

/// The followed lane at one point of one path ([module](self)).
#[derive(Debug, Clone)]
struct Lane {
    facts: FxHashMap<Value, Fact>,
    cons: Vec<Con>,
    /// The lane has written a narrowed extent ([module](self)).
    narrowed: bool,
}

impl Lane {
    fn start() -> Lane {
        Lane {
            facts: FxHashMap::default(),
            cons: Vec::new(),
            narrowed: false,
        }
    }

    /// `v` made anew: `f` known of it, no condition on its old value.
    fn set(&mut self, v: Value, f: Fact) {
        if f.is_unknown() {
            self.facts.remove(&v);
        } else {
            self.facts.insert(v, f);
        }
        self.cons.retain(|c| !c.of.contains(&v));
    }

    /// The merge key: lanes that narrowed are kept apart from lanes that
    /// did not, and lanes by what they know of which extent web values
    /// `live` are candidates' distances.
    fn key(&self, live: &[Value]) -> (bool, Vec<Option<bool>>) {
        let ext = live
            .iter()
            .map(|v| self.facts.get(v).and_then(|f| f.ext))
            .collect();
        (self.narrowed, ext)
    }

    /// What holds of both; `None` where it is `self`.
    fn meet(&self, o: &Lane) -> Option<Lane> {
        let mut facts = FxHashMap::default();
        for (v, f) in &self.facts {
            if let Some(g) = o.facts.get(v) {
                let m = f.meet(g);
                if !m.is_unknown() {
                    facts.insert(*v, m);
                }
            }
        }
        let cons: Vec<Con> = self
            .cons
            .iter()
            .filter(|c| o.cons.contains(c))
            .cloned()
            .collect();
        if facts == self.facts && cons.len() == self.cons.len() {
            return None;
        }
        Some(Lane {
            facts,
            cons,
            narrowed: self.narrowed,
        })
    }
}

/// The values a node test of the traversal may read its extent from.
struct Web {
    values: FxHashSet<Value>,
    /// Registers the node tests read their extent from.
    regs: FxHashSet<Reg>,
    /// Values of [`Self::values`] made in the traversal by no copy,
    /// selection or phi: a candidate's distance.
    narrowing: usize,
}

/// What the walks of one program share ([`crate::rays::taint::Prep`]).
pub(crate) struct FirstHitPrep {
    /// The program's VGPR values ([`Walk::vgprs`]).
    vgprs: FxHashSet<Value>,
    /// [`Cx::joins`].
    joins: Vec<bool>,
    /// The walk's answer per node test pair: the sites of one pair share
    /// their traversal, and so the walk.
    walks: RefCell<FxHashMap<(Site, Site), Result<(), &'static str>>>,
}

/// The lane walk ([module](self)).
struct Walk<'w, 'a> {
    cx: &'w Cx<'a>,
    st: &'a Structured,
    web: Web,
    /// The traversal's node tests.
    tests: FxHashSet<Site>,
    /// Blocks from which a path reaches the traversal.
    to_region: FxHashSet<usize>,
    /// Lane masks a selection of an extent web value chooses by: the walk
    /// takes both of `L`'s bits where they are made.
    selectors: FxHashSet<Value>,
    steps: usize,
    /// What holds of values made before the traversal ([`Walk::before`]).
    before: RefCell<FxHashMap<Value, Fact>>,
    /// Per block, the extent web values live at its entry (ordered): states
    /// that differ in which of them are candidates' distances are kept apart.
    live: Vec<Vec<Value>>,
    /// The program's VGPR values: what is known of them in every lane
    /// ([`Fact::all`]) holds of the lanes active where it was learnt.
    vgprs: &'w FxHashSet<Value>,
    /// Per block, whether lanes that went separate ways may meet there
    /// ([`Cx::joins`]).
    joins: &'w [bool],
}

impl<'a> Cx<'a> {
    /// Whether the title ends its search at the first hit it accepts
    /// ([module](self)); `Err` names the part not proven.
    pub(super) fn first_hit(&self, t: &Traversal) -> Result<(), &'static str> {
        let st = self.nodes.lanes().ok_or(NO_STRUCTURE)?;
        if self.p.wave64 {
            return Err(WAVE64);
        }
        if !self.nodes.prep().lowered_as_lanes.get() {
            return Err(NOT_LANES);
        }
        let shared = self.nodes.prep().first_hit.get_or_init(|| {
            let mut vgprs = FxHashSet::default();
            for blk in &self.p.blocks {
                vgprs.extend(
                    blk.phis
                        .iter()
                        .filter(|p| matches!(p.reg, Reg::V(_)))
                        .map(|p| p.value),
                );
                for inst in &blk.insts {
                    vgprs.extend(
                        inst.writes
                            .iter()
                            .filter(|w| matches!(w.0, Reg::V(_)))
                            .map(|w| w.1),
                    );
                }
            }
            FirstHitPrep {
                vgprs,
                joins: self.joins(st),
                walks: RefCell::new(FxHashMap::default()),
            }
        });
        let pair = (t.top, t.judge);
        if let Some(&r) = shared.walks.borrow().get(&pair) {
            return r;
        }
        let r = self.walk(t, st, shared);
        shared.walks.borrow_mut().insert(pair, r);
        r
    }

    /// [`Self::first_hit`] past its per-program part.
    fn walk(
        &self,
        t: &Traversal,
        st: &Structured,
        shared: &FirstHitPrep,
    ) -> Result<(), &'static str> {
        if self.end_selects().is_empty() {
            return Err(NO_END);
        }
        let web = self.extent_web(t)?;
        if web.narrowing == 0 {
            return Err(NO_NARROWING);
        }
        // Every node test of the program: a lane that has narrowed is followed past the
        // region while a path brings it back, and a copy of the pair's tests there (`pair`'s
        // `unique`), or another traversal's on the query the lane has not finished, is a test
        // it must not run either.
        let mut tests = FxHashSet::default();
        for (b, blk) in self.p.blocks.iter().enumerate() {
            for (i, inst) in blk.insts.iter().enumerate() {
                if inst.name().starts_with("image_bvh") {
                    tests.insert((b, i));
                }
            }
        }
        let mut to_region: FxHashSet<usize> = self.region.clone();
        let mut todo: Vec<usize> = self.region.iter().copied().collect();
        while let Some(b) = todo.pop() {
            for &q in &self.p.blocks[b].preds {
                if to_region.insert(q) {
                    todo.push(q);
                }
            }
        }
        // The walk follows a lane that has not narrowed only inside the region and takes
        // an extent made outside it for the traversal's entry extent: not where a block the
        // region reaches, and that reaches it again, writes an extent register (a judge
        // that narrows in a loop around the node test's own).
        let mut from_region: FxHashSet<usize> = FxHashSet::default();
        let mut todo: Vec<usize> = self.region.iter().copied().collect();
        while let Some(b) = todo.pop() {
            for q in self.p.blocks[b].exit.successors() {
                if from_region.insert(q) {
                    todo.push(q);
                }
            }
        }
        let between = |b: usize| !self.region.contains(&b) && to_region.contains(&b);
        let writes_extent = |b: usize| {
            self.p.blocks[b]
                .insts
                .iter()
                .any(|inst| inst.writes.iter().any(|w| web.regs.contains(&w.0)))
        };
        if from_region.iter().any(|&b| between(b) && writes_extent(b)) {
            return Err(EXTENT_OUTSIDE);
        }
        let mut selectors = FxHashSet::default();
        for (_, inst) in self.region_insts() {
            if inst.name() == "v_cndmask_b32"
                && inst
                    .writes
                    .first()
                    .is_some_and(|w| web.values.contains(&w.1))
                && let Some([_, _, c]) = plain_src(inst)
                && let Operand::Scalar { code, .. } = *c
                && let Some(v) = inst.read(Reg::S(code))
            {
                selectors.insert(v);
            }
        }
        let live = self.live_web(&web);
        let mut walk = Walk {
            cx: self,
            st,
            web,
            tests,
            to_region,
            selectors,
            steps: 0,
            before: RefCell::new(FxHashMap::default()),
            live,
            vgprs: &shared.vgprs,
            joins: &shared.joins,
        };
        walk.run()
    }

    /// Per block, whether lanes a lane branch split may meet there: it is
    /// reached from both of the branch's targets. A wave branch, one on
    /// uniform conditions, or one on compares of values every active lane
    /// holds alike ([`Cx::uniform_compares`]) splits no lanes.
    fn joins(&self, st: &Structured) -> Vec<bool> {
        // Branches on compares alone: taken to split no lanes, then kept
        // only while their compares read values alike in every active lane
        // under the joins of the others (a greatest fixpoint: in time order,
        // each such branch decides alike for every lane, as the values its
        // compares read were made under the branches before it).
        let mut same: FxHashSet<usize> = (0..st.exits.len())
            .filter(|&x| match st.exits[x] {
                LaneExit::Branch { when, .. } => st.bools.support(when).iter().all(|a| {
                    matches!(
                        a,
                        Atom::Lane(_) | Atom::Uniform(_) | Atom::Constant(_)
                    )
                }),
                _ => false,
            })
            .collect();
        loop {
            let joins = self.joins_but(st, &same);
            let alike = self.uniform_compares(&joins);
            let kept: FxHashSet<usize> = same
                .iter()
                .copied()
                .filter(|&x| match st.exits[x] {
                    LaneExit::Branch { when, .. } => {
                        st.bools.support(when).iter().all(|a| match a {
                            Atom::Lane(c) => alike.contains(c),
                            _ => true,
                        })
                    }
                    _ => false,
                })
                .collect();
            if kept == same {
                return joins;
            }
            same = kept;
        }
    }

    /// The masks VALU compares write from operands every lane active at the
    /// compare holds alike, where lanes meet at `joins`: scalars, constants,
    /// and VGPRs made of them by lane-independent instructions since the
    /// active lanes last grew (a join, an EXEC set other than
    /// `s_and_saveexec_b32` / `v_cmpx_*`). A greatest fixpoint over the
    /// blocks: a loop's VGPR is alike where each iteration keeps it so.
    fn uniform_compares(&self, joins: &[bool]) -> FxHashSet<Value> {
        let blocks = &self.p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        // Per block end, the VGPR values alike in every active lane (`None`:
        // not reached yet, every value).
        let mut out: Vec<Option<FxHashSet<Value>>> = vec![None; blocks.len()];
        let mut alike = FxHashSet::default();
        let mut changed = true;
        while changed {
            changed = false;
            alike.clear();
            for &b in &order {
                let blk = &blocks[b];
                let mut live: FxHashSet<Value> = FxHashSet::default();
                if !joins[b] && !blk.preds.is_empty() {
                    let mut acc: Option<FxHashSet<Value>> = None;
                    for o in blk.preds.iter().filter_map(|&q| out[q].as_ref()) {
                        acc = Some(match acc {
                            None => o.clone(),
                            Some(a) => a.intersection(o).copied().collect(),
                        });
                    }
                    live = acc.unwrap_or_default();
                    for phi in blk.phis.iter().filter(|p| matches!(p.reg, Reg::V(_))) {
                        let each = blk
                            .preds
                            .iter()
                            .zip(&phi.args)
                            .all(|(&q, a)| out[q].as_ref().is_none_or(|o| o.contains(a)));
                        if each {
                            live.insert(phi.value);
                        }
                    }
                }
                for inst in &blk.insts {
                    let name = inst.name();
                    let reads_alike = inst
                        .reads
                        .iter()
                        .all(|&(r, v)| !matches!(r, Reg::V(_)) || live.contains(&v));
                    if name.starts_with("v_cmp") && !name.starts_with("v_cmpx") && reads_alike {
                        alike.extend(inst.writes.iter().map(|w| w.1));
                    }
                    if inst.writes.iter().any(|w| w.0 == Reg::S(EXEC))
                        && name != "s_and_saveexec_b32"
                        && !name.starts_with("v_cmpx")
                    {
                        live.clear();
                    }
                    // The lane's index, another lane's value, a lane mask's bit.
                    // (a carry-in is a lane mask's bit; a lifted node test answers from
                    // the thread's own query)
                    let by_lane = name.starts_with("v_mbcnt")
                        || name.starts_with("v_writelane")
                        || name.starts_with("v_cndmask")
                        || name.contains("_ci_")
                        || name.starts_with("image_bvh")
                        || name.starts_with("ds_swizzle")
                        || name.starts_with("ds_permute")
                        || name.starts_with("ds_bpermute")
                        || inst.machine.text(false).contains("dpp");
                    for &(r, v) in &inst.writes {
                        if matches!(r, Reg::V(_)) {
                            if reads_alike && !by_lane {
                                live.insert(v);
                            } else {
                                live.remove(&v);
                            }
                        }
                    }
                }
                if out[b].as_ref() != Some(&live) {
                    out[b] = Some(live);
                    changed = true;
                }
            }
        }
        alike
    }

    /// [`Cx::joins`] of the lane branches but `same`.
    fn joins_but(&self, st: &Structured, same: &FxHashSet<usize>) -> Vec<bool> {
        let blocks = &self.p.blocks;
        let n = blocks.len();
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (b, blk) in blocks.iter().enumerate() {
            for &q in &blk.preds {
                succs[q].push(b);
            }
        }
        let reach = |from: usize| {
            let mut seen = vec![false; n];
            let mut todo = vec![from];
            while let Some(b) = todo.pop() {
                if !std::mem::replace(&mut seen[b], true) {
                    todo.extend(&succs[b]);
                }
            }
            seen
        };
        let mut out = vec![false; n];
        for (x, exit) in st.exits.iter().enumerate() {
            let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = *exit
            else {
                continue;
            };
            let uniform = st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_) | Atom::Constant(_)));
            if taken == not_taken || st.is_wave_branch(x) || uniform || same.contains(&x) {
                continue;
            }
            let (r1, r2) = (reach(taken), reach(not_taken));
            for (o, (a, b)) in out.iter_mut().zip(r1.iter().zip(&r2)) {
                *o |= *a && *b;
            }
        }
        out
    }

    /// Per block, the values of `web` live at its entry.
    fn live_web(&self, web: &Web) -> Vec<Vec<Value>> {
        let blocks = &self.p.blocks;
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
        for (b, blk) in blocks.iter().enumerate() {
            for &q in &blk.preds {
                succs[q].push(b);
            }
        }
        let mut live: Vec<FxHashSet<Value>> = vec![FxHashSet::default(); blocks.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..blocks.len()).rev() {
                let mut out: FxHashSet<Value> = FxHashSet::default();
                for &t in &succs[b] {
                    let blk = &blocks[t];
                    let phis: FxHashSet<Value> = blk.phis.iter().map(|p| p.value).collect();
                    out.extend(live[t].iter().filter(|v| !phis.contains(v)));
                    for (k, &q) in blk.preds.iter().enumerate() {
                        if q == b {
                            out.extend(
                                blk.phis
                                    .iter()
                                    .filter_map(|p| p.args.get(k).copied())
                                    .filter(|a| web.values.contains(a)),
                            );
                        }
                    }
                }
                for inst in blocks[b].insts.iter().rev() {
                    for w in &inst.writes {
                        out.remove(&w.1);
                    }
                    out.extend(
                        inst.reads
                            .iter()
                            .map(|r| r.1)
                            .filter(|v| web.values.contains(v)),
                    );
                }
                for p in &blocks[b].phis {
                    if web.values.contains(&p.value) {
                        out.insert(p.value);
                    }
                }
                if out != live[b] {
                    live[b] = out;
                    changed = true;
                }
            }
        }
        live.into_iter()
            .map(|s| {
                let mut v: Vec<Value> = s.into_iter().collect();
                v.sort_unstable_by_key(|v| v.0);
                v
            })
            .collect()
    }

    /// The extent web of traversal `t` ([`Web`]).
    fn extent_web(&self, t: &Traversal) -> Result<Web, &'static str> {
        let mut values = FxHashSet::default();
        let mut regs = FxHashSet::default();
        let mut todo = Vec::new();
        for &s in &self.tests_of(t) {
            let inst = self.inst(s);
            let Fields::Image { addr, .. } = &inst.fields else {
                return Err(NO_NARROWING);
            };
            let mut dwords = Vec::new();
            for a in addr {
                if let Operand::Vector { reg, dwords: n } = *a {
                    dwords.extend((0..n).map(|k| reg + k));
                }
            }
            let at = if inst.name() == "image_bvh64_intersect_ray" {
                2
            } else {
                1
            };
            let reg = *dwords.get(at).ok_or(NO_NARROWING)?;
            let v = inst.read(Reg::V(reg)).ok_or(NO_NARROWING)?;
            regs.insert(Reg::V(reg));
            todo.push(v);
        }
        let mut narrowing = 0;
        while let Some(v) = todo.pop() {
            if !values.insert(v) {
                continue;
            }
            if values.len() > 512 {
                return Err(NO_NARROWING);
            }
            if let Some((b, phi)) = self.any_phi(v) {
                if self.region.contains(&b) {
                    todo.extend(phi.args.iter().copied());
                }
                continue;
            }
            let Some(&d) = self.defs.get(&v) else {
                continue;
            };
            if !self.in_region(d) {
                continue;
            }
            let inst = self.inst(d);
            if let Some(Some(old)) = self.kept_old(d, v) {
                todo.push(old);
            }
            let data: Vec<Operand> = match (inst.name(), plain_src(inst)) {
                ("v_mov_b32" | "s_mov_b32", Some([x])) => vec![*x],
                ("v_cndmask_b32", Some([a, b, _])) => vec![*a, *b],
                _ => {
                    narrowing += 1;
                    continue;
                }
            };
            for op in &data {
                if let Some(Arg::Value(x)) = arg(inst, op) {
                    todo.push(x);
                }
            }
        }
        Ok(Web {
            values,
            regs,
            narrowing,
        })
    }

    /// The traversal's two node tests (one for the 64-bit form).
    fn tests_of(&self, t: &Traversal) -> Vec<Site> {
        if t.top == t.judge {
            vec![t.judge]
        } else {
            vec![t.top, t.judge]
        }
    }
}

impl Walk<'_, '_> {
    /// Follows a lane from every entry of the traversal ([module](self)).
    fn run(&mut self) -> Result<(), &'static str> {
        let cx = self.cx;
        let mut states: FxHashMap<usize, Vec<Lane>> = FxHashMap::default();
        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        let mut entries: Vec<usize> = cx.region.iter().copied().collect();
        entries.sort_unstable();
        for h in entries {
            for (k, q) in cx.p.blocks[h].preds.iter().enumerate() {
                if !cx.region.contains(q) {
                    let l = self.enter(Lane::start(), h, k);
                    self.add(&mut states, &mut queue, h, l)?;
                }
            }
        }
        while let Some((b, i)) = queue.pop_front() {
            let Some(l) = states.get(&b).and_then(|s| s.get(i)).cloned() else {
                continue;
            };
            let mut lanes = vec![l];
            for i in 0..cx.p.blocks[b].insts.len() {
                let mut next = Vec::with_capacity(lanes.len());
                for l in lanes {
                    next.extend(self.step(l, (b, i))?);
                }
                if next.len() > MAX_STATES {
                    return Err(UNSETTLED);
                }
                lanes = next;
            }
            for l in lanes {
                self.leave(&mut states, &mut queue, b, l)?;
            }
        }
        Ok(())
    }

    /// `l` taking the branch at the end of block `b`.
    fn leave(
        &mut self,
        states: &mut FxHashMap<usize, Vec<Lane>>,
        queue: &mut VecDeque<(usize, usize)>,
        b: usize,
        l: Lane,
    ) -> Result<(), &'static str> {
        match self.st.exits[b] {
            LaneExit::Jump(t) => self.go(states, queue, b, t, l),
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                if taken == not_taken {
                    return self.go(states, queue, b, taken, l);
                }
                // The wave's decision says nothing of the lane's own bit.
                let decided = if self.st.is_wave_branch(b) {
                    None
                } else {
                    self.eval(&l, when)
                };
                match decided {
                    Some(true) => self.go(states, queue, b, taken, l),
                    Some(false) => self.go(states, queue, b, not_taken, l),
                    None => {
                        let wave = self.st.is_wave_branch(b);
                        let mut t = l.clone();
                        let mut n = l;
                        if !wave {
                            self.assume(&mut t, when, true);
                            self.assume(&mut n, when, false);
                        }
                        self.go(states, queue, b, taken, t)?;
                        self.go(states, queue, b, not_taken, n)
                    }
                }
            }
            LaneExit::End => Ok(()),
            LaneExit::Indirect => Err(INDIRECT),
        }
    }

    /// `l` along the edge `b` → `t`: a lane that has not narrowed is done
    /// with the traversal once it leaves it; one that has, once no path
    /// brings it back.
    fn go(
        &mut self,
        states: &mut FxHashMap<usize, Vec<Lane>>,
        queue: &mut VecDeque<(usize, usize)>,
        b: usize,
        t: usize,
        l: Lane,
    ) -> Result<(), &'static str> {
        if !self.cx.region.contains(&t) && (!l.narrowed || !self.to_region.contains(&t)) {
            return Ok(());
        }
        let Some(k) = self.cx.p.blocks[t].preds.iter().position(|&q| q == b) else {
            return Ok(());
        };
        let l = self.enter(l, t, k);
        self.add(states, queue, t, l)
    }

    /// `l` entering block `t` from its `k`th predecessor: its phis.
    fn enter(&self, mut l: Lane, t: usize, k: usize) -> Lane {
        let phis = &self.cx.p.blocks[t].phis;
        let new: Vec<(Value, Fact)> = phis
            .iter()
            .map(|phi| {
                (
                    phi.value,
                    phi.args
                        .get(k)
                        .map_or_else(Fact::unknown, |&a| self.fact(&l, a)),
                )
            })
            .collect();
        // Lanes that went other ways join it: a lane's value of a VGPR joined
        // here is its own edge's (a `v_writelane_b32` on a path the followed
        // lane did not take included), not the followed lane's.
        let joins = self.joins[t];
        for (v, mut f) in new {
            if joins {
                f.slots = None;
            }
            l.set(v, f);
        }
        if joins {
            self.widen(&mut l);
        }
        l
    }

    /// Lanes that did not run what the walk learnt of every lane's VGPRs may
    /// be active from here: that is no longer known.
    fn widen(&self, l: &mut Lane) {
        for (v, f) in l.facts.iter_mut() {
            if self.vgprs.contains(v) {
                f.all = Known::NONE;
                f.all_clear = false;
            }
        }
        l.facts.retain(|_, f| !f.is_unknown());
    }

    /// `l` at the entry of block `b`, merged with the state of its key there.
    fn add(
        &self,
        states: &mut FxHashMap<usize, Vec<Lane>>,
        queue: &mut VecDeque<(usize, usize)>,
        b: usize,
        l: Lane,
    ) -> Result<(), &'static str> {
        let list = states.entry(b).or_default();
        let live = &self.live[b];
        let key = l.key(live);
        match list.iter().position(|x| x.key(live) == key) {
            Some(i) => {
                if let Some(m) = list[i].meet(&l) {
                    list[i] = m;
                    queue.push_back((b, i));
                }
            }
            None => {
                if list.len() >= MAX_STATES {
                    return Err(UNSETTLED);
                }
                list.push(l);
                queue.push_back((b, list.len() - 1));
            }
        }
        Ok(())
    }

    /// `l` past the instruction at `s`: one lane, or two where it takes
    /// both ways of something it does not know.
    fn step(&mut self, l: Lane, s: Site) -> Result<Vec<Lane>, &'static str> {
        self.steps += 1;
        if self.steps > MAX_STEPS {
            return Err(UNSETTLED);
        }
        let inst = self.cx.inst(s);
        let vector = !matches!(
            inst.fields,
            Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
        );
        let guard = if vector { self.cx.nodes.guard(s) } else { None };
        let runs = match guard {
            None => Some(true),
            Some(g) => self.eval(&l, g),
        };
        // A write of the extent web the lane may skip: both ways.
        if runs.is_none()
            && let Some(g) = guard
            && inst
                .writes
                .iter()
                .any(|w| matches!(w.0, Reg::V(_)) && self.web.values.contains(&w.1))
        {
            let mut out = Vec::new();
            for holds in [true, false] {
                let mut x = l.clone();
                self.assume(&mut x, g, holds);
                out.extend(self.apply(x, s, inst, Some(holds), guard.is_none())?);
            }
            return Ok(out);
        }
        self.apply(l, s, inst, runs, guard.is_none())
    }

    /// `l` past the instruction at `s`, which the lane runs where `runs`
    /// (every lane at its block where `whole`).
    fn apply(
        &self,
        mut l: Lane,
        s: Site,
        inst: &Inst,
        runs: Option<bool>,
        whole: bool,
    ) -> Result<Vec<Lane>, &'static str> {
        if self.tests.contains(&s) && l.narrowed && runs != Some(false) {
            return Err(if self.cx.body.contains(&s.0) {
                JUDGE_AGAIN
            } else {
                TEST_AGAIN
            });
        }
        let facts = self.transfer(&l, inst, runs, whole);
        // EXEC set other than narrowed (`s_and_saveexec_b32`, `v_cmpx_*`).
        let name = inst.name();
        if inst.writes.iter().any(|w| w.0 == Reg::S(EXEC))
            && name != "s_and_saveexec_b32"
            && !name.starts_with("v_cmpx")
        {
            self.widen(&mut l);
        }
        for (&(reg, v), f) in inst.writes.iter().zip(facts) {
            if runs == Some(true)
                && self.web.regs.contains(&reg)
                && self.web.values.contains(&v)
                && f.ext != Some(false)
            {
                l.narrowed = true;
            }
            l.set(v, f);
        }
        // A lane mask an extent selection chooses by: both of the lane's bits.
        let mut out = vec![l];
        for &(_, v) in &inst.writes {
            if !self.selectors.contains(&v) || out[0].facts.get(&v).is_some_and(|f| f.bit.is_some())
            {
                continue;
            }
            let compare = inst.name().starts_with("v_cmp");
            let mut next = Vec::with_capacity(2 * out.len());
            for l in out {
                for x in [true, false] {
                    let mut y = l.clone();
                    let mut f = y.facts.get(&v).cloned().unwrap_or_else(Fact::unknown);
                    f.bit = Some(x);
                    f.all_clear = !x;
                    if compare {
                        // Set: the lane ran the compare and it held; clear:
                        // it did not hold where the lane ran it.
                        f.cmp = if x || runs == Some(true) {
                            Some(x)
                        } else {
                            f.cmp
                        };
                    }
                    y.facts.insert(v, f);
                    if let Some(b) = self.st.mask_bits(v, None) {
                        self.assume(&mut y, b, x);
                    }
                    next.push(y);
                }
            }
            out = next;
        }
        Ok(out)
    }

    /// What is known of each value `inst` writes, in its write order, for a
    /// lane that runs it where `runs`.
    fn transfer(&self, l: &Lane, inst: &Inst, runs: Option<bool>, whole: bool) -> Vec<Fact> {
        match inst.fields {
            Fields::Sop { .. } => return self.salu(l, inst),
            Fields::Sopp { .. } | Fields::Smem { .. } => {
                return inst.writes.iter().map(|w| self.raw(w.1)).collect();
            }
            _ => {}
        }
        let name = inst.name();
        let valu = matches!(inst.fields, Fields::Valu(_));
        let mut out = Vec::with_capacity(inst.writes.len());
        for &(reg, v) in &inst.writes {
            let f = match reg {
                Reg::V(_) if name == "v_writelane_b32" => self.writelane(l, inst, reg),
                Reg::V(_) => {
                    let mut new = if valu {
                        self.valu(l, inst)
                    } else {
                        Fact::unknown()
                    };
                    if self.web.values.contains(&v)
                        && !matches!(name, "v_mov_b32" | "v_cndmask_b32")
                    {
                        new.ext = Some(true);
                    }
                    let old = inst
                        .read(reg)
                        .map_or_else(Fact::unknown, |o| self.fact(l, o));
                    let mut f = match runs {
                        Some(true) => new.clone(),
                        Some(false) => old.clone(),
                        None => new.meet(&old),
                    };
                    // Lanes that skip it keep their old value.
                    let all = if whole { new } else { new.meet(&old) };
                    f.all = all.all;
                    f.all_clear = all.all_clear;
                    f.slots = all.slots;
                    f
                }
                _ if name.starts_with("v_cmp") => {
                    let cmp = self.compare(l, inst);
                    Fact {
                        cmp,
                        bit: compare_bit(runs, cmp),
                        ..Fact::unknown()
                    }
                    .scalar()
                }
                // The first active lane's value: [`Fact::all`] holds of it
                // where `L` is active (with no lane active it reads lane 0).
                _ if name == "v_readfirstlane_b32" && runs != Some(true) => Fact::unknown(),
                _ if name == "v_readfirstlane_b32" => {
                    let x = plain_src(inst)
                        .and_then(|s| s.first())
                        .map_or_else(Fact::unknown, |op| self.operand(l, inst, op));
                    Fact {
                        own: x.all,
                        bit: if x.all_clear { Some(false) } else { None },
                        ..Fact::unknown()
                    }
                    .scalar()
                }
                _ if name == "v_readlane_b32" => self.readlane(l, inst),
                _ => Fact::unknown(),
            };
            out.push(f);
        }
        out
    }

    /// What is known of a value no rule follows: a candidate's distance if
    /// it is of the extent web.
    fn raw(&self, v: Value) -> Fact {
        let mut f = Fact::unknown();
        if self.web.values.contains(&v) {
            f.ext = Some(true);
        }
        f
    }

    /// A SALU instruction's writes.
    fn salu(&self, l: &Lane, inst: &Inst) -> Vec<Fact> {
        let name = inst.name();
        let src = plain_src(inst).unwrap_or(&[]);
        let x: Vec<Fact> = src
            .iter()
            .map(|op| {
                let mut f = self.operand(l, inst, op);
                if f.bit.is_none()
                    && let Some(Arg::Value(v)) = arg(inst, op)
                {
                    f.bit = self.bit(l, v);
                }
                f
            })
            .collect();
        let scc_in = || {
            inst.read(Reg::Scc)
                .and_then(|c| self.fact(l, c).own.value())
        };
        let known = |k: Known, bit: Option<bool>| Fact {
            own: k,
            bit,
            ..Fact::unknown()
        };
        let shift = |f: &Fact| f.own.value().map(|s| s & 31);
        let main = match (name, x.as_slice()) {
            ("s_mov_b32", [a]) => a.clone(),
            ("s_and_b32", [a, b]) => known(a.own.and(b.own), and_bit(a.bit, b.bit)),
            ("s_or_b32", [a, b]) => known(a.own.or(b.own), or_bit(a.bit, b.bit)),
            ("s_xor_b32", [a, b]) => {
                known(xor(a.own, b.own), a.bit.zip(b.bit).map(|(p, q)| p != q))
            }
            ("s_andn2_b32", [a, b]) => {
                known(a.own.and(not(b.own)), and_bit(a.bit, b.bit.map(|p| !p)))
            }
            ("s_orn2_b32", [a, b]) => known(a.own.or(not(b.own)), or_bit(a.bit, b.bit.map(|p| !p))),
            ("s_not_b32", [a]) => known(not(a.own), a.bit.map(|p| !p)),
            ("s_lshl_b32", [a, s]) => known(shift(s).map_or(Known::NONE, |s| a.own.shl(s)), None),
            ("s_lshr_b32", [a, s]) => known(shift(s).map_or(Known::NONE, |s| a.own.shr(s)), None),
            ("s_add_u32" | "s_add_i32", [a, b]) => known(add(a.own, b.own, Some(false)), None),
            ("s_sub_u32" | "s_sub_i32", [a, b]) => known(add(a.own, not(b.own), Some(true)), None),
            ("s_cselect_b32", [a, b]) => match scc_in() {
                Some(0) => b.clone(),
                Some(_) => a.clone(),
                None => a.meet(b),
            },
            ("s_max_i32", [a, b]) => {
                let mut k = a.own.join(b.own);
                // At least the larger operand: not negative where one is not.
                if (a.own.zeros() | b.own.zeros()) & 0x8000_0000 != 0 {
                    k = Known::of(k.ones() & 0x7fff_ffff, k.zeros() | 0x8000_0000);
                }
                known(k, None)
            }
            ("s_min_i32" | "s_max_u32" | "s_min_u32", [a, b]) => known(a.own.join(b.own), None),
            ("s_brev_b32", [a]) => known(
                Known::of(a.own.ones().reverse_bits(), a.own.zeros().reverse_bits()),
                None,
            ),
            ("s_and_saveexec_b32", [a]) => {
                let old = inst.read(Reg::S(EXEC)).map_or_else(Fact::unknown, |e| {
                    let mut f = self.fact(l, e);
                    f.bit = f.bit.or_else(|| self.bit(l, e));
                    f
                });
                // (the new EXEC; the saved value is the old one, below)
                known(old.own.and(a.own), and_bit(old.bit, a.bit))
            }
            _ => Fact::unknown(),
        };
        let main = main.scalar();
        let scc = if name.starts_with("s_cmp_") {
            let (op, signed) = compare_op(name).unwrap_or(("", false));
            match x.as_slice() {
                [a, b] => compare(op, signed, a.own, b.own)
                    .map_or_else(Fact::unknown, |c| Fact::exact(u32::from(c))),
                _ => Fact::unknown(),
            }
        } else if matches!(
            name,
            "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_andn2_b32"
                | "s_orn2_b32"
                | "s_not_b32"
                | "s_and_saveexec_b32"
        ) {
            if main.own.value() == Some(0) {
                Fact::exact(0)
            } else if main.own.ones() != 0 {
                Fact::exact(1)
            } else {
                Fact::unknown()
            }
        } else {
            Fact::unknown()
        };
        inst.writes
            .iter()
            .map(|&(reg, v)| match reg {
                Reg::Scc => scc.clone(),
                Reg::S(c) if name == "s_and_saveexec_b32" && c != EXEC => {
                    let e = inst.read(Reg::S(EXEC));
                    let mut f = e.map_or_else(Fact::unknown, |e| self.fact(l, e));
                    f.bit = f.bit.or_else(|| e.and_then(|e| self.bit(l, e)));
                    f.ext = None;
                    f.scalar()
                }
                _ if self.web.values.contains(&v) && name != "s_mov_b32" => self.raw(v),
                _ => main.clone(),
            })
            .collect()
    }

    /// A VALU instruction's value in the lane, where it runs it (and every
    /// lane's).
    fn valu(&self, l: &Lane, inst: &Inst) -> Fact {
        let name = inst.name();
        let Some(src) = plain_src(inst) else {
            return Fact::unknown();
        };
        let x: Vec<Fact> = src.iter().map(|op| self.operand(l, inst, op)).collect();
        let both = |own: Known, all: Known| Fact {
            own,
            all,
            ..Fact::unknown()
        };
        let shift = |f: &Fact| f.own.value().map(|s| s & 31);
        match (name, x.as_slice()) {
            // (in the lanes that run it only: what is known of each lane's
            // value, active or not, does not come with the copy)
            ("v_mov_b32", [a]) => Fact {
                cmp: None,
                slots: None,
                ..a.clone()
            },
            ("v_cndmask_b32", [a, b, _]) => {
                let sel = self.bit_operand(l, inst, &src[2]);
                let pick = |p: Option<bool>, q: Option<bool>| match sel {
                    Some(true) => q,
                    Some(false) => p,
                    None if p == q => p,
                    None => None,
                };
                Fact {
                    own: match sel {
                        Some(true) => b.own,
                        Some(false) => a.own,
                        None => a.own.join(b.own),
                    },
                    all: a.all.join(b.all),
                    bit: pick(a.bit, b.bit),
                    all_clear: a.all_clear && b.all_clear,
                    cmp: None,
                    ext: pick(a.ext, b.ext),
                    lane: match sel {
                        Some(true) => b.lane,
                        Some(false) => a.lane,
                        None if a.lane == b.lane => a.lane,
                        None => None,
                    },
                    slots: None,
                }
            }
            ("v_and_b32", [a, b]) => {
                let mut f = both(a.own.and(b.own), a.all.and(b.all));
                f.bit = and_bit(a.bit, b.bit);
                f.all_clear = a.all_clear || b.all_clear;
                for (p, q) in [(a, b), (b, a)] {
                    if p.lane == Some(LaneValue::OneHot) {
                        match q.bit {
                            Some(false) => f.own = Known::exact(0),
                            Some(true) => f.lane = Some(LaneValue::OneHot),
                            None => {}
                        }
                    }
                }
                f
            }
            ("v_or_b32", [a, b]) => Fact {
                bit: or_bit(a.bit, b.bit),
                all_clear: a.all_clear && b.all_clear,
                ..both(a.own.or(b.own), a.all.or(b.all))
            },
            ("v_or3_b32", [a, b, c]) => Fact {
                bit: or_bit(or_bit(a.bit, b.bit), c.bit),
                all_clear: a.all_clear && b.all_clear && c.all_clear,
                ..both(a.own.or(b.own).or(c.own), a.all.or(b.all).or(c.all))
            },
            ("v_xor_b32", [a, b]) => Fact {
                bit: a.bit.zip(b.bit).map(|(p, q)| p != q),
                ..both(xor(a.own, b.own), xor(a.all, b.all))
            },
            ("v_not_b32", [a]) => Fact {
                bit: a.bit.map(|p| !p),
                ..both(not(a.own), not(a.all))
            },
            ("v_lshlrev_b32", [s, a]) => {
                if s.lane == Some(LaneValue::Index) && a.own.value() == Some(1) {
                    Fact {
                        bit: Some(true),
                        lane: Some(LaneValue::OneHot),
                        ..Fact::unknown()
                    }
                } else {
                    shift(s).map_or_else(Fact::unknown, |k| both(a.own.shl(k), a.all.shl(k)))
                }
            }
            ("v_lshrrev_b32", [s, a]) => {
                shift(s).map_or_else(Fact::unknown, |k| both(a.own.shr(k), a.all.shr(k)))
            }
            ("v_bfe_u32", [a, o, w]) => match (shift(o), w.own.value().map(|w| w & 31)) {
                (Some(o), Some(w)) => {
                    let m = if w == 0 {
                        Known::exact(0)
                    } else {
                        Known::of(0, !((1u32 << w) - 1))
                    };
                    let m = if w == 0 { m } else { Known::of(0, m.zeros()) };
                    both(a.own.shr(o).and(m), a.all.shr(o).and(m))
                }
                _ => Fact::unknown(),
            },
            ("v_lshl_or_b32", [a, s, c]) => shift(s).map_or_else(Fact::unknown, |k| {
                both(a.own.shl(k).or(c.own), a.all.shl(k).or(c.all))
            }),
            ("v_and_or_b32", [a, b, c]) => {
                both(a.own.and(b.own).or(c.own), a.all.and(b.all).or(c.all))
            }
            ("v_add_nc_u32" | "v_add_u32", [a, b]) => both(
                add(a.own, b.own, Some(false)),
                add(a.all, b.all, Some(false)),
            ),
            ("v_sub_nc_u32", [a, b]) => both(
                add(a.own, not(b.own), Some(true)),
                add(a.all, not(b.all), Some(true)),
            ),
            ("v_subrev_nc_u32", [a, b]) => both(
                add(b.own, not(a.own), Some(true)),
                add(b.all, not(a.all), Some(true)),
            ),
            (
                "v_max_u32" | "v_min_u32" | "v_max_i32" | "v_min_i32" | "v_max3_u32" | "v_min3_u32"
                | "v_med3_u32" | "v_max3_i32" | "v_min3_i32" | "v_med3_i32",
                xs,
            ) if !xs.is_empty() => {
                // One of the operands.
                let mut f = xs[0].clone();
                for y in &xs[1..] {
                    f = f.meet(y);
                }
                Fact {
                    cmp: None,
                    ext: None,
                    lane: None,
                    slots: None,
                    ..f
                }
            }
            ("v_mbcnt_lo_u32_b32", [a, b])
                if a.own.value() == Some(u32::MAX) && b.own.value() == Some(0) =>
            {
                let k = Known::of(0, !31u32);
                Fact {
                    lane: Some(LaneValue::Index),
                    ..both(k, k)
                }
            }
            _ => Fact::unknown(),
        }
    }

    /// `v_writelane_b32 v, s, k`: lane `k` of `v` set to `s`, whatever EXEC.
    fn writelane(&self, l: &Lane, inst: &Inst, reg: Reg) -> Fact {
        let old = inst
            .read(reg)
            .map_or_else(Fact::unknown, |o| self.fact(l, o));
        let Some([s, k]) = plain_src(inst) else {
            return Fact::unknown();
        };
        let (s, k) = (self.operand(l, inst, s), self.operand(l, inst, k));
        let put = Slot {
            known: s.own,
            clear: s.bit == Some(false) || s.own.value() == Some(0),
        };
        let lanes = candidates(k.own);
        let mut slots = [Slot::NONE; LANES];
        for (j, x) in slots.iter_mut().enumerate() {
            let was = old.slot(j);
            *x = match lanes[..] {
                [only] if only == j => put,
                _ if lanes.contains(&j) => was.meet(put),
                _ => was,
            };
        }
        // The followed lane may be the one written.
        Fact {
            own: old.own.join(s.own),
            all: old.all.join(s.own),
            bit: if old.bit == s.bit { old.bit } else { None },
            all_clear: old.all_clear && put.clear,
            slots: Some(Rc::new(slots)),
            ..Fact::unknown()
        }
    }

    /// `v_readlane_b32 s, v, k`.
    fn readlane(&self, l: &Lane, inst: &Inst) -> Fact {
        let Some([v, k]) = plain_src(inst) else {
            return Fact::unknown();
        };
        let (v, k) = (self.operand(l, inst, v), self.operand(l, inst, k));
        let lanes = candidates(k.own);
        let mut slot = v.slot(lanes[0]);
        for &j in &lanes[1..] {
            slot = slot.meet(v.slot(j));
        }
        Fact {
            own: slot.known,
            bit: if slot.clear { Some(false) } else { None },
            ..Fact::unknown()
        }
        .scalar()
    }

    /// The lane's result of the integer compare `inst`, before EXEC.
    fn compare(&self, l: &Lane, inst: &Inst) -> Option<bool> {
        let (op, signed) = compare_op(inst.name())?;
        let Some([a, b]) = plain_src(inst) else {
            return None;
        };
        let (a, b) = (self.operand(l, inst, a), self.operand(l, inst, b));
        if let Some(c) = compare(op, signed, a.own, b.own) {
            return Some(c);
        }
        // A lane's own bit against zero.
        let nonzero = |f: &Fact| f.bit == Some(true) || f.lane == Some(LaneValue::OneHot);
        let zero = |f: &Fact| f.own.value() == Some(0);
        let ne = (zero(&a) && nonzero(&b)) || (zero(&b) && nonzero(&a));
        match op {
            "ne" | "lg" if ne => Some(true),
            "eq" if ne => Some(false),
            _ => None,
        }
    }

    /// What is known of `v` on `l`'s path.
    fn fact(&self, l: &Lane, v: Value) -> Fact {
        if let Some(f) = l.facts.get(&v) {
            return f.clone();
        }
        let mut f = self.before(v);
        // Made before the traversal: its entry extent.
        if self.web.values.contains(&v) && !self.made_in_region(v) {
            f.ext = Some(false);
        }
        f
    }

    /// What holds of `v` in every lane where no path of the walk made it: by
    /// the rule of the instruction that made it outside the traversal, run by
    /// every lane at its block, over what holds so of its operands (the lane
    /// index, constants and what is made of them).
    fn before(&self, v: Value) -> Fact {
        if let Some(f) = self.before.borrow().get(&v) {
            return f.clone();
        }
        self.before.borrow_mut().insert(v, Fact::unknown());
        let mut f = Fact::unknown();
        if let Some(&s) = self.cx.defs.get(&v)
            && !self.cx.in_region(s)
        {
            let inst = self.cx.inst(s);
            let vector = !matches!(
                inst.fields,
                Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
            );
            // A VGPR: the lane made it where it reached its block, which
            // dominates its uses on every lane's path.
            if !vector || self.cx.nodes.guard(s).is_none() {
                let mut l = Lane::start();
                for &(_, r) in &inst.reads {
                    let g = self.before(r);
                    if !g.is_unknown() {
                        l.facts.insert(r, g);
                    }
                }
                if let Some(k) = inst.writes.iter().position(|w| w.1 == v) {
                    f = self.transfer(&l, inst, Some(true), true).swap_remove(k);
                    f.ext = None;
                }
            }
        }
        self.before.borrow_mut().insert(v, f.clone());
        f
    }

    fn made_in_region(&self, v: Value) -> bool {
        match self.cx.defs.get(&v) {
            Some(&s) => self.cx.in_region(s),
            None => self.cx.phi(v).is_some(),
        }
    }

    fn operand(&self, l: &Lane, inst: &Inst, op: &Operand) -> Fact {
        match arg(inst, op) {
            Some(Arg::Const(c)) => Fact::exact(c),
            Some(Arg::Value(v)) => self.fact(l, v),
            None => Fact::unknown(),
        }
    }

    /// The lane's bit of lane mask `v`: as followed, or the structure's.
    fn bit(&self, l: &Lane, v: Value) -> Option<bool> {
        self.fact(l, v)
            .bit
            .or_else(|| self.st.mask_bits(v, None).and_then(|b| self.eval(l, b)))
    }

    /// The lane's bit of the lane-mask operand `op` of `inst`.
    fn bit_operand(&self, l: &Lane, inst: &Inst, op: &Operand) -> Option<bool> {
        if let Some(c) = constant(op) {
            return Fact::exact(c).bit;
        }
        let Operand::Scalar { code, .. } = *op else {
            return None;
        };
        self.bit(l, inst.read(Reg::S(code))?)
    }

    /// The lane takes condition `b` to hold where `holds`.
    fn assume(&self, l: &mut Lane, b: Bool, holds: bool) {
        let of: Rc<[Value]> = self
            .st
            .bools
            .support(b)
            .iter()
            .filter_map(|a| atom_value(*a))
            .collect();
        let c = Con { b, holds, of };
        if !l.cons.contains(&c) {
            l.cons.push(c);
        }
    }

    /// The lane's value of atom `a`, where known.
    fn atom(&self, l: &Lane, a: Atom) -> Option<bool> {
        match a {
            Atom::Lane(v) => l.facts.get(&v).and_then(|f| f.cmp),
            Atom::Uniform(v) => l.facts.get(&v).and_then(|f| f.own.value()).map(|x| x != 0),
            Atom::Phi(v) | Atom::Opaque(v) => l.facts.get(&v).and_then(|f| f.bit),
            _ => None,
        }
    }

    /// Condition `b` in the lane, where what it knows and the conditions its
    /// path took decide it.
    fn eval(&self, l: &Lane, b: Bool) -> Option<bool> {
        if b == Bool::TRUE {
            return Some(true);
        }
        if b == Bool::FALSE {
            return Some(false);
        }
        let bools = &self.st.bools;
        let mut all: Vec<(Bool, bool)> = l.cons.iter().map(|c| (c.b, c.holds)).collect();
        let mut seen = FxHashSet::default();
        let roots: Vec<Bool> = all.iter().map(|c| c.0).chain([b]).collect();
        for r in roots {
            for a in bools.support(r) {
                if seen.insert(a)
                    && let Some(x) = self.atom(l, a)
                    && let Some(n) = bools.atom_node(a)
                {
                    all.push((n, x));
                }
            }
        }
        all.push((b, true));
        if !bools.meet(&all) {
            return Some(false);
        }
        all.pop();
        all.push((b, false));
        if !bools.meet(&all) {
            return Some(true);
        }
        None
    }
}

/// The value an atom reads.
fn atom_value(a: Atom) -> Option<Value> {
    match a {
        Atom::Lane(v)
        | Atom::Uniform(v)
        | Atom::Phi(v)
        | Atom::Quad(v)
        | Atom::Opaque(v)
        | Atom::Split(v) => Some(v),
        Atom::Constant(_) | Atom::HostBranch(_) => None,
    }
}

/// The lanes `v_readlane_b32` / `v_writelane_b32` may take for a lane
/// index of known bits `k` (its low five bits).
fn candidates(k: Known) -> Vec<usize> {
    let (mask, bits) = (k.ones() | k.zeros(), k.ones());
    (0..LANES)
        .filter(|&j| (j as u32 ^ bits) & mask & 31 == 0)
        .collect()
}

#[cfg(test)]
mod known_tests {
    use super::*;

    #[test]
    fn known_addition_is_exact_on_constants_and_keeps_the_low_bits() {
        for (a, b) in [(1u32, 2u32), (u32::MAX, 1), (0x7fff_ffff, 1), (6, 1)] {
            assert_eq!(
                add(Known::exact(a), Known::exact(b), Some(false)).value(),
                Some(a.wrapping_add(b))
            );
            assert_eq!(
                add(Known::exact(a), not(Known::exact(b)), Some(true)).value(),
                Some(a.wrapping_sub(b))
            );
        }
        // An even index below 8, plus one: odd, below 8.
        let even = Known::of(0, !6u32);
        let odd = add(even, Known::exact(1), Some(false));
        assert_eq!(candidates(odd), vec![1, 3, 5, 7]);
    }
}

#[path = "first_hit_tests.rs"]
#[cfg(test)]
mod first_hit_tests;
