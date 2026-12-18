//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! A pixel's discard (`s_andn2 live, live, exec`, then "no lane is left":
//! the exit) is the exception: on the console a discarded lane whose quad
//! has a live lane stays in EXEC (`s_wqm` of the live mask), a helper of
//! the quad's derivatives, and no lane takes the exit while its wave has a
//! live lane. Here it runs on as a live lane and is discarded at that point
//! ([`Structured::discards`]): the host's `discard` keeps it as a helper
//! (derivatives read it) and drops its outputs and stores.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives.

use std::collections::HashSet;

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use crate::resource::lane_of;

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// this value is a dword of.
    Opaque(Value),
    /// Wave64: an opaque mask read as a pair whose high dword is not the one [`pair_high`] finds
    /// for its low dword. `Opaque` stands for a low dword and lowers with that high dword, so
    /// this one lowers as a refusal wherever it is used (selects, EXEC, masks built from it;
    /// #236).
    Split(Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
    /// A branch taken together by the lanes of one host wave.
    HostBranch(usize),
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    unique: Map<(u32, Bool, Bool), Bool>,
    memo: Map<(Bool, Bool, Bool), Bool>,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
}

/// The tables below have small integer keys; SipHash dominated run time. The
/// emitter's tables (`emit::lower`, `emit::bitcode`) use the same hasher.
pub use baremetal_core::fast_hash::FxHasher as Fx;
pub type Map<K, V> = baremetal_core::fast_hash::FxHashMap<K, V>;
pub type Set<K> = baremetal_core::fast_hash::FxHashSet<K>;

/// A set of what a walk has met: a list scan while it is small (most lane
/// masks are a handful of nodes), a hash set once it grows.
struct Seen<T> {
    list: Vec<T>,
    set: Set<T>,
}

impl<T> Default for Seen<T> {
    fn default() -> Self {
        Seen {
            list: Vec::new(),
            set: Set::default(),
        }
    }
}

impl<T: Copy + Eq + std::hash::Hash> Seen<T> {
    const SCAN: usize = 32;

    /// Adds `x`; false if it was already in.
    fn insert(&mut self, x: T) -> bool {
        if self.set.is_empty() {
            if self.list.contains(&x) {
                return false;
            }
            if self.list.len() < Self::SCAN {
                self.list.push(x);
                return true;
            }
            self.set.extend(self.list.drain(..));
        }
        self.set.insert(x)
    }
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Cap the `ite` memo table so complex shaders cannot trigger multi-tens-of-MB
/// HashMap resizes (e.g. 35 MB at 2^21 buckets) under concurrent compilation.
const MAX_MEMO: usize = 1 << 18;

/// Memoization key for [`Bools::share_uniform`]: canonicalized per-lane fact sets for two lanes.
type ShareKey = (Vec<(Bool, bool)>, Vec<(Bool, bool)>);

impl Bools {
    fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            unique: Map::default(),
            memo: Map::default(),
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
        }
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        let mut vars = self.vars(b);
        vars.sort_unstable();
        vars.into_iter().map(|v| self.atoms[v as usize]).collect()
    }

    /// The variables `b` tests, in the order a depth-first walk meets them.
    /// Each node is visited once: scanning lists of every node and variable
    /// seen made this quadratic in the size of `b`.
    fn vars(&self, b: Bool) -> Vec<u32> {
        let (mut seen, mut found) = (Seen::default(), Seen::default());
        let (mut vars, mut stack) = (Vec::new(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            if found.insert(v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    pub(crate) fn atom_node(&self, atom: Atom) -> Option<Bool> {
        let v = *self.ids.get(&atom)?;
        self.unique.get(&(v, Bool::FALSE, Bool::TRUE)).copied()
    }

    fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        if let Some(&b) = self.unique.get(&(v, lo, hi)) {
            return b;
        }
        if self.nodes.len() >= MAX_NODES {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        let b = Bool(self.nodes.len() as u32);
        self.nodes.push((v, lo, hi));
        self.unique.insert((v, lo, hi), b);
        b
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        if f == Bool::TRUE || g == h {
            return g;
        }
        if f == Bool::FALSE {
            return h;
        }
        if (g, h) == (Bool::TRUE, Bool::FALSE) {
            return f;
        }
        if let Some(&r) = self.memo.get(&(f, g, h)) {
            return r;
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        let r = self.mk(v, lo, hi);
        if !self.overflow {
            if self.memo.len() >= MAX_MEMO {
                self.memo.clear();
            }
            self.memo.insert((f, g, h), r);
        }
        r
    }

    fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, b, Bool::FALSE)
    }

    fn and_not(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(b, Bool::FALSE, a)
    }

    fn or(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, Bool::TRUE, b)
    }

    fn or_not(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(b, a, Bool::TRUE)
    }

    fn not(&mut self, a: Bool) -> Bool {
        self.ite(a, Bool::FALSE, Bool::TRUE)
    }

    fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_bounded(all, MAX_MEET)
    }

    /// Like [`Self::meet`], but gives up conservatively (`true`) after at most `limit` splits.
    pub fn meet_bounded(&self, all: &[(Bool, bool)], limit: usize) -> bool {
        let mut budget = limit.min(MAX_MEET);
        self.meet_in(all.to_vec(), &mut budget, &mut HashSet::new())
    }

    /// `refuted`: conditions no lane meets, so a split reaching them again
    /// stops at once (diagrams sharing most atoms reach the same ones often).
    fn meet_in(
        &self,
        mut all: Vec<(Bool, bool)>,
        budget: &mut usize,
        refuted: &mut HashSet<Vec<(Bool, bool)>>,
    ) -> bool {
        let fails = |&(b, holds): &(Bool, bool)| b == if holds { Bool::FALSE } else { Bool::TRUE };
        if all.iter().any(fails) {
            return false;
        }
        all.retain(|&(b, _)| b != Bool::FALSE && b != Bool::TRUE);
        all.sort_unstable();
        all.dedup();
        if all.windows(2).any(|w| w[0].0 == w[1].0) {
            return false;
        }
        // Sound because `mk` folds `lo == hi`, so any single non-constant node can reach both `false` and `true`.
        if all.len() <= 1 || *budget == 0 {
            return true;
        }
        if refuted.contains(&all) {
            return false;
        }
        *budget -= 1;
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = all.iter().map(|&(b, _)| top(b)).min().expect("not empty");
        let met = [false, true].into_iter().any(|value| {
            let next = all
                .iter()
                .map(|&(b, holds)| {
                    let (lo, hi) = self.split(b, v);
                    (if value { hi } else { lo }, holds)
                })
                .collect();
            self.meet_in(next, budget, refuted)
        });
        if !met {
            refuted.insert(all);
        }
        met
    }

    /// The node for `atom`, if it has been interned in this table.
    pub fn atom_bool(&self, atom: Atom) -> Option<Bool> {
        self.unique
            .get(&(*self.ids.get(&atom)?, Bool::FALSE, Bool::TRUE))
            .copied()
    }

    /// The value `atom` has in every lane meeting `facts` (as [`Bools::meet`]
    /// takes them), if they decide it.
    pub fn decides(&self, facts: &[(Bool, bool)], atom: Atom) -> Option<bool> {
        let x = *self
            .unique
            .get(&(*self.ids.get(&atom)?, Bool::FALSE, Bool::TRUE))?;
        let can = |value| self.meet(&[facts, &[(x, value)]].concat());
        match (can(false), can(true)) {
            (false, true) => Some(true),
            (true, false) => Some(false),
            _ => None,
        }
    }

    /// Whether some wave-wide assignment to every atom matching `is_uniform` allows one lane to
    /// satisfy every `(b, holds)` in `a` and another lane (with possibly different non-uniform
    /// atoms) to satisfy every `(b, holds)` in `b`. Returning `false` proves no single wave can
    /// simultaneously satisfy both `a` and `b`. Conservatively returns `true` on budget overflow.
    pub fn share_uniform(
        &self,
        a: &[(Bool, bool)],
        b: &[(Bool, bool)],
        is_uniform: &impl Fn(Atom) -> bool,
    ) -> bool {
        let mut budget = MAX_MEET;
        self.share_uniform_in(
            a.to_vec(),
            b.to_vec(),
            is_uniform,
            &mut budget,
            &mut HashSet::new(),
        )
    }

    fn share_uniform_in(
        &self,
        mut a: Vec<(Bool, bool)>,
        mut b: Vec<(Bool, bool)>,
        is_uniform: &impl Fn(Atom) -> bool,
        budget: &mut usize,
        refuted: &mut HashSet<ShareKey>,
    ) -> bool {
        let fails = |&(x, holds): &(Bool, bool)| x == if holds { Bool::FALSE } else { Bool::TRUE };
        if a.iter().any(fails) || b.iter().any(fails) {
            return false;
        }
        a.retain(|&(x, _)| x != Bool::FALSE && x != Bool::TRUE);
        a.sort_unstable();
        a.dedup();
        b.retain(|&(x, _)| x != Bool::FALSE && x != Bool::TRUE);
        b.sort_unstable();
        b.dedup();
        if a.windows(2).any(|w| w[0].0 == w[1].0 && w[0].1 != w[1].1)
            || b.windows(2).any(|w| w[0].0 == w[1].0 && w[0].1 != w[1].1)
        {
            return false;
        }
        if a.is_empty() && b.is_empty() {
            return true;
        }
        if a.is_empty() {
            return self.meet(&b);
        }
        if b.is_empty() {
            return self.meet(&a);
        }
        let key = (a.clone(), b.clone());
        if refuted.contains(&key) {
            return false;
        }
        if *budget == 0 {
            return true;
        }
        *budget -= 1;
        let top = |x: Bool| self.nodes[x.0 as usize].0;
        let va = a.iter().map(|&(x, _)| top(x)).min().expect("not empty");
        let vb = b.iter().map(|&(x, _)| top(x)).min().expect("not empty");
        let uniform = |v: u32| is_uniform(self.atoms[v as usize]);
        let split_side = |side: &[(Bool, bool)], v: u32, val: bool| -> Vec<(Bool, bool)> {
            side.iter()
                .map(|&(x, holds)| {
                    let (lo, hi) = self.split(x, v);
                    (if val { hi } else { lo }, holds)
                })
                .collect()
        };
        let shared = if !uniform(va) {
            [false, true].into_iter().any(|val| {
                self.share_uniform_in(
                    split_side(&a, va, val),
                    b.clone(),
                    is_uniform,
                    budget,
                    refuted,
                )
            })
        } else if !uniform(vb) {
            [false, true].into_iter().any(|val| {
                self.share_uniform_in(
                    a.clone(),
                    split_side(&b, vb, val),
                    is_uniform,
                    budget,
                    refuted,
                )
            })
        } else {
            let v = va.min(vb);
            [false, true].into_iter().any(|val| {
                self.share_uniform_in(
                    split_side(&a, v, val),
                    split_side(&b, v, val),
                    is_uniform,
                    budget,
                    refuted,
                )
            })
        };
        if !shared {
            refuted.insert(key);
        }
        shared
    }

    /// Whether `m` agrees with `m` under `fixed` in every lane where `exec` holds:
    /// `exec => (m == m[fixed])` for every assignment to all atoms.
    /// Returns `false` conservatively if the memo budget is exceeded.
    pub fn agrees_on(&self, exec: Bool, m: Bool, fixed: &[(Atom, bool)]) -> bool {
        let mut fixed_vars: Vec<(u32, bool)> = Vec::with_capacity(fixed.len());
        for &(a, v) in fixed {
            if let Some(&id) = self.ids.get(&a) {
                fixed_vars.push((id, v));
            }
        }
        fixed_vars.sort_unstable_by_key(|&(v, _)| v);
        let mut budget = MAX_MEET;
        let mut memo = Map::default();
        self.agrees_in(exec, m, m, &fixed_vars, &mut budget, &mut memo)
    }

    fn agrees_in(
        &self,
        exec: Bool,
        m: Bool,
        m_ref: Bool,
        fixed: &[(u32, bool)],
        budget: &mut usize,
        memo: &mut Map<(Bool, Bool, Bool), bool>,
    ) -> bool {
        if exec == Bool::FALSE {
            return true;
        }
        if (m == Bool::FALSE || m == Bool::TRUE)
            && (m_ref == Bool::FALSE || m_ref == Bool::TRUE)
        {
            return m == m_ref;
        }
        if let Some(&r) = memo.get(&(exec, m, m_ref)) {
            return r;
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(exec).min(top(m)).min(top(m_ref));
        let (e_lo, e_hi) = self.split(exec, v);
        let (m_lo, m_hi) = self.split(m, v);
        let (r_lo, r_hi) = self.split(m_ref, v);
        let ok = if let Ok(i) = fixed.binary_search_by_key(&v, |&(fv, _)| fv) {
            let r_next = if fixed[i].1 { r_hi } else { r_lo };
            self.agrees_in(e_lo, m_lo, r_next, fixed, budget, memo)
                && self.agrees_in(e_hi, m_hi, r_next, fixed, budget, memo)
        } else {
            self.agrees_in(e_lo, m_lo, r_lo, fixed, budget, memo)
                && self.agrees_in(e_hi, m_hi, r_hi, fixed, budget, memo)
        };
        memo.insert((exec, m, m_ref), ok);
        ok
    }

    /// Whether `a => b` holds in every lane (`a & !b == FALSE`), without
    /// allocating diagram nodes.
    fn implies(&self, a: Bool, b: Bool) -> bool {
        if self.overflow {
            return true;
        }
        self.implies_in(a, b, &mut Seen::default())
    }

    fn implies_in(&self, a: Bool, b: Bool, ok: &mut Seen<(Bool, Bool)>) -> bool {
        if a == Bool::FALSE || b == Bool::TRUE || a == b {
            return true;
        }
        if a == Bool::TRUE || b == Bool::FALSE {
            return false;
        }
        // Sound: variable order is acyclic, and any `false` branch unwinds the
        // whole call immediately, so a pair already in `ok` proved `true`.
        if !ok.insert((a, b)) {
            return true;
        }
        let v = self.nodes[a.0 as usize].0.min(self.nodes[b.0 as usize].0);
        let (a0, a1) = self.split(a, v);
        let (b0, b1) = self.split(b, v);
        self.implies_in(a0, b0, ok) && self.implies_in(a1, b1, ok)
    }

    /// Whether `a => !b` holds in every lane (`a & b == FALSE`), without
    /// allocating diagram nodes.
    fn implies_not(&self, a: Bool, b: Bool) -> bool {
        if self.overflow {
            return true;
        }
        self.implies_not_in(a, b, &mut Seen::default())
    }

    fn implies_not_in(&self, a: Bool, b: Bool, ok: &mut Seen<(Bool, Bool)>) -> bool {
        if a == Bool::FALSE || b == Bool::FALSE {
            return true;
        }
        if a == Bool::TRUE || b == Bool::TRUE || a == b {
            return false;
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        if !ok.insert(pair) {
            return true;
        }
        let v = self.nodes[a.0 as usize].0.min(self.nodes[b.0 as usize].0);
        let (a0, a1) = self.split(a, v);
        let (b0, b1) = self.split(b, v);
        self.implies_not_in(a0, b0, ok) && self.implies_not_in(a1, b1, ok)
    }

    /// Whether `b` is `given` and a condition over atoms `drop` rejects alone: `b` equals
    /// `given` and `b` with every atom `drop` accepts existentially quantified. False when the
    /// diagrams overflow.
    pub(crate) fn given_and_only(&mut self, b: Bool, given: Bool, drop: &dyn Fn(Atom) -> bool) -> bool {
        let mut memo = Map::default();
        let rest = self.exists(b, drop, &mut memo);
        let back = self.and(given, rest);
        !self.overflow && back == b
    }

    /// `b` with every atom `drop` accepts existentially quantified.
    fn exists(&mut self, b: Bool, drop: &dyn Fn(Atom) -> bool, memo: &mut Map<Bool, Bool>) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.exists(lo, drop, memo);
        let hi = self.exists(hi, drop, memo);
        let r = if drop(self.atoms[v as usize]) { self.or(lo, hi) } else { self.mk(v, lo, hi) };
        memo.insert(b, r);
        r
    }

    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    fn forget(&mut self, b: Bool, from: usize, memo: &mut Map<Bool, Bool>) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget(lo, from, memo);
        let hi = self.forget(hi, from, memo);
        let r = if self.born[v as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        memo.insert(b, r);
        r
    }

    /// `b` with every variable in `values` (sorted by variable) replaced by
    /// its value. Nothing below a node testing a later variable than the
    /// last of them changes.
    fn restrict(&mut self, b: Bool, values: &[(u32, bool)], memo: &mut Map<Bool, Bool>) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL || values.last().is_none_or(|&(last, _)| v > last) {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let decided = values.binary_search_by_key(&v, |&(v, _)| v).ok();
        let r = match decided {
            Some(i) => self.restrict(if values[i].1 { hi } else { lo }, values, memo),
            None => {
                let l = self.restrict(lo, values, memo);
                let h = self.restrict(hi, values, memo);
                self.mk(v, l, h)
            }
        };
        // While only decided nodes were walked the walk is one path, which
        // meets no node twice: the table (and its allocation) can wait.
        if decided.is_none() || !memo.is_empty() {
            memo.insert(b, r);
        }
        r
    }

    /// Variables in `vars` (sorted, unique) that `known` forces to a single
    /// truth value, found in one read-only walk of `known` without allocating
    /// diagram nodes.
    fn decided_in(&self, known: Bool, vars: &[u32]) -> Vec<(u32, bool)> {
        if vars.is_empty() || known == Bool::TRUE {
            return Vec::new();
        }
        if known == Bool::FALSE {
            // A contradiction implies every variable is true, matching `implies(FALSE, x)`.
            return vars.iter().map(|&v| (v, true)).collect();
        }
        let max_v = *vars.last().expect("non-empty");
        let root_v = self.nodes[known.0 as usize].0;
        if root_v > max_v {
            return Vec::new();
        }
        let mut can_false = vec![false; vars.len()];
        let mut can_true = vec![false; vars.len()];
        // Difference array over `vars`: a positive prefix sum at `i` means some
        // satisfiable path of `known` skips `vars[i]`, so `vars[i]` is free.
        let mut skipped = vec![0i32; vars.len() + 1];
        let mark_skip = |skipped: &mut [i32], start: usize, hi_v: u32| {
            let end = vars.partition_point(|&v| v < hi_v);
            if start < end {
                skipped[start] += 1;
                skipped[end] -= 1;
            }
        };
        mark_skip(&mut skipped, 0, root_v);

        let mut seen = Seen::default();
        seen.insert(known);
        let mut stack = vec![known];
        while let Some(u) = stack.pop() {
            let (v, lo, hi) = self.nodes[u.0 as usize];
            let next_start = match vars.binary_search(&v) {
                Ok(i) => {
                    if lo != Bool::FALSE {
                        can_false[i] = true;
                    }
                    if hi != Bool::FALSE {
                        can_true[i] = true;
                    }
                    i + 1
                }
                Err(i) => i,
            };
            for c in [lo, hi] {
                if c == Bool::FALSE {
                    continue;
                }
                let cv = self.nodes[c.0 as usize].0;
                mark_skip(&mut skipped, next_start, cv);
                if cv <= max_v && seen.insert(c) {
                    stack.push(c);
                }
            }
        }
        let mut values = Vec::new();
        let mut skip_count = 0i32;
        for (i, &v) in vars.iter().enumerate() {
            skip_count += skipped[i];
            if skip_count == 0 {
                match (can_false[i], can_true[i]) {
                    (false, true) => values.push((v, true)),
                    (true, false) => values.push((v, false)),
                    _ => {}
                }
            }
        }
        values
    }

    /// `b` with each atom that `known` decides replaced by its value. The
    /// atoms are found in one read-only walk of `known` and replaced together
    /// in one walk of `b`: cofactors for different variables commute, and a
    /// walk per atom (or allocating `known & !v` per atom) blew up the diagram
    /// table on shaders with many live conditions.
    fn given(&mut self, b: Bool, known: Bool) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        if b == Bool::FALSE || b == Bool::TRUE || known == Bool::TRUE {
            return b;
        }
        let mut vars = self.vars(b);
        vars.sort_unstable();
        let values = self.decided_in(known, &vars);
        if values.is_empty() {
            return b;
        }
        self.restrict(b, &values, &mut Map::default())
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: Map<Value, Bool>,
    /// Lane masks not derived from EXEC or VALU results (constants, opaque
    /// values, uniform selects) resolved at uses such as `v_cndmask_b32`.
    pub other: Map<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Exact Wave64 pairs for `other` masks at their uses (selects, carry-ins).
    paired_other: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: Map<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data.
    pub active: Set<Value>,
    /// `v_readlane_b32` results of a constant lane: the SGPR value that
    /// `v_writelane_b32` spilled to that lane, the same along every path.
    pub restored: Map<Value, Value>,
    /// A pixel's discards, by block and instruction: the lanes (EXEC there)
    /// the instruction takes out of the live mask, which here stay in it.
    pub discards: Map<(usize, usize), Bool>,
    /// EXEC at each instruction, before restricting it to the lanes reaching the block.
    pub execs: Vec<Vec<Option<Bool>>>,
    /// Made by [`lockstep`]: the lowering runs the console wave's one PC in every lane.
    pub lockstep: bool,
    /// Lockstep in the paired form (`emit/lockstep.rs`): each host thread runs two console
    /// lanes, so a console wave of 64 is one host wave of 32. Set by the lockstep retry.
    pub paired: bool,
    /// Per host-wide branch, the original lane predicate and whether the vote is any or all.
    pub(crate) host_branches: Map<usize, (Bool, bool)>,
}

impl Structured {
    /// Whether `block` branches wave-wide (baremetal's `Structured` uses per-lane exits).
    pub(crate) fn is_wave_branch(&self, _block: usize) -> bool {
        false
    }

    /// A condition implied by taking the edge `block -> to`.
    pub(crate) fn edge_condition(&self, block: usize, to: usize) -> Option<(Bool, bool)> {
        let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = self.exits[block]
        else {
            return None;
        };
        (taken != not_taken && (to == taken || to == not_taken)).then_some((when, taken == to))
    }

    pub(crate) fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }

    /// The lane's bit of `(low, high)` from `masks` or `other`, matching the exact Wave64 pair
    /// when `low` was omitted as ambiguous across different high dwords (provided the mask does not
    /// carry an `Opaque`, `Split`, or `Phi` atom of an ambiguous low dword, whose lowering relies
    /// on `pair_high`).
    pub(crate) fn mask_or_other(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        if let Some(&m) = self.masks.get(&low).or_else(|| self.other.get(&low)) {
            return Some(m);
        }
        let high = high?;
        let m = *self
            .paired_masks
            .get(&(low, high))
            .or_else(|| self.paired_other.get(&(low, high)))?;
        if self.bools.support(m).into_iter().any(|a| {
            matches!(
                a,
                Atom::Opaque(x) | Atom::Split(x) | Atom::Phi(x)
                    if !self.masks.contains_key(&x) && !self.other.contains_key(&x)
            )
        }) {
            return None;
        }
        Some(m)
    }
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, true, false, false, false, false)
}

/// The per-lane form with a pixel's discarded lanes taken out of the live
/// mask, as the console does: wrong for derivatives after a discard, but
/// what a program needs whose discarded lanes would read values no
/// surviving lane does (see [`Structured::discards`]).
pub fn killing(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, false, false, false, false, false)
}

/// Every lane follows the console's wave-wide branches; EXEC guards vector work.
/// A join cannot assume that arriving lanes have their EXEC bit set.
pub fn structure_console(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, false, true, false, false, false)
}

/// The form a console wave run in lockstep takes (`emit/lockstep.rs`): every branch tests a
/// value the same in all lanes (the program's EXEC and VCC branches made SCC tests of the
/// whole mask first, [`crate::emit`]'s `lockstep_branches`), so every lane reaches every block
/// and each vector instruction keeps EXEC as its guard.
pub fn lockstep(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, true, false, true, false, false)
}

/// [`lockstep`] with a swap's last XOR taken for what it gives back ([`Lanes::swap_copy`]). Tried
/// only where every other form refuses (`emit_kept`), so what translated before is unchanged.
pub fn lockstep_swaps(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, true, false, true, true, false)
}

/// Retry mesh structure after an unmade mask reaches a join.
pub(crate) fn structure_spill_copies(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, true, false, false, false, true)
}

fn structure_as(
    program: &Program, helpers: bool, console: bool, lockstep: bool, swaps: bool, spill_copies: bool,
) -> Result<Structured, ShaderError> {
    let mut l = Lanes::new(program, spill_copies)?;
    l.console = console;
    l.lockstep = lockstep;
    l.swaps = swaps;
    if !helpers {
        l.kills.clear();
    }
    settle(l)
}

pub(crate) fn structure_wide_host(program: &Program, branches: Map<usize, bool>) -> Result<Structured, ShaderError> {
    let mut l = Lanes::new(program, false)?;
    l.kills.clear();
    l.host_branches = branches;
    settle(l)
}

fn settle(mut l: Lanes<'_>) -> Result<Structured, ShaderError> {
    loop {
        let (execs, kill_lanes) = l.masks_in_order();
        while let Some(key) = l.console_pending.pop() {
            l.mask(key);
        }
        let cond = l.paths()?;
        let wrong = l.wrong_joins(&cond);
        // Once a loop's back edges are known: a swap's copy of such a join is a mask after all.
        let loops = if l.swaps { l.new_loop_masks() } else { Vec::new() };
        if wrong.is_empty() && loops.is_empty() {
            return l.finish(&execs, kill_lanes, &cond);
        }
        l.unresolved.extend(wrong);
        l.loop_masks.extend(loops);
        l.reset();
    }
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
/// The high dword of the wave64 pair whose low dword is `lo`, as an opaque mask's lowering
/// takes it (`Lower::boolean`) and as [`Atom::Split`] is told from [`Atom::Opaque`] (#236): the
/// next register of the input, phi or instruction that gives `lo`; the `s_addc_u32` or
/// `s_subb_u32` reading the SCC of the `s_add_u32` or `s_sub_u32` that wrote `lo`; else the
/// high dword every 2-dword scalar operand reading `lo` reads with it (`None` if they differ).
pub(crate) fn pair_high(p: &Program, lo: Value) -> Option<Value> {
    let pick = |reg: Reg| match reg {
        Reg::S(c) => Some(Reg::S(c + 1)),
        _ => None,
    };
    if let Some(&(reg, _)) = p.inputs.iter().find(|i| i.1 == lo) {
        let h = pick(reg)?;
        return p.inputs.iter().find(|i| i.0 == h).map(|i| i.1);
    }
    for b in &p.blocks {
        if let Some(phi) = b.phis.iter().find(|q| q.value == lo) {
            let h = pick(phi.reg)?;
            return b.phis.iter().find(|q| q.reg == h).map(|q| q.value);
        }
    }
    let (block, inst) = p.blocks.iter().find_map(|b| {
        b.insts.iter().find(|i| i.writes.iter().any(|w| w.1 == lo)).map(|i| (b, i))
    })?;
    let &(reg, _) = inst.writes.iter().find(|w| w.1 == lo)?;
    let hreg = pick(reg)?;
    if let Some(hi) = inst.write(hreg) {
        return Some(hi);
    }
    // Split 64-bit add/sub pair: `s_sub_u32` + `s_subb_u32` (or `s_add_u32`
    // + `s_addc_u32`) sharing SCC into adjacent SGPRs.
    if let Some(scc) = inst.write(Reg::Scc)
        && matches!(inst.name(), "s_sub_u32" | "s_add_u32")
        && let Some(hi) = block.insts.iter().find_map(|u| {
            (matches!(u.name(), "s_subb_u32" | "s_addc_u32") && u.read(Reg::Scc) == Some(scc))
                .then(|| u.write(hreg))
                .flatten()
        })
    {
        return Some(hi);
    }
    // Fallback: a 2-dword scalar operand reading `lo` alongside `reg + 1`.
    let mut found = None;
    for block in &p.blocks {
        for u in &block.insts {
            let ops: &[Operand] = match &u.fields {
                Fields::Sop { src, .. } => src,
                Fields::Valu(v) => &v.src,
                _ => continue,
            };
            for op in ops {
                if let Operand::Scalar { code, dwords: 2 } = *op
                    && u.read(Reg::S(code)) == Some(lo)
                    && let Some(h) = u.read(Reg::S(code + 1))
                {
                    match found {
                        None => found = Some(h),
                        Some(prev) if prev == h => {}
                        Some(_) => return None,
                    }
                }
            }
        }
    }
    found
}

type Key = (Value, Value);
type Execs = Vec<Vec<Option<Bool>>>;
type Discards = Map<(usize, usize), Bool>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Spilled {
    Value(Value),
    Const(u32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HalfOp {
    Val(Value),
    Const(u32),
}

enum SplitPair {
    Not(HalfOp, HalfOp),
    Bin {
        op: &'static str,
        a0: HalfOp,
        b0: HalfOp,
        a1: HalfOp,
        b1: HalfOp,
        comm: bool,
    },
    Select {
        scc: Value,
        a: (HalfOp, HalfOp),
        c: (HalfOp, HalfOp),
    },
}

struct Lanes<'a> {
    p: &'a Program,
    console: bool,
    console_pending: Vec<Key>,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    /// In lockstep: joins at a loop header taken for data by their forward edges that a back
    /// edge brings a lane mask to ([`Lanes::swap_copy`]).
    loop_masks: Set<Value>,
    /// [`lockstep_swaps`]: a swap's last XOR is what it gives back.
    swaps: bool,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    host_branches: Map<usize, bool>,
    host_conditions: Map<usize, (Bool, bool)>,
    /// See [`Structured::active`].
    active: Set<Value>,
    /// See [`Structured::restored`].
    restored: Map<Value, Value>,
    /// `v_readlane_b32` results of a constant lane whose spilled value was a
    /// 32-bit scalar constant.
    restored_const: Map<Value, u32>,
    /// A pixel's discards (see [`Structured::discards`]) by block and
    /// instruction.
    kills: HashSet<(usize, usize)>,
    /// [`lockstep`]: SCC of a mask operation is a wave-wide test, not the lane's bit.
    lockstep: bool,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

impl<'a> Lanes<'a> {
    fn new(p: &'a Program, spill_copies: bool) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        check_reducible(p, &order, &index)?;
        let mut incoming = vec![Vec::new(); blocks.len()];
        let (mut defs, mut phis) = (Map::default(), Map::default());
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        let mut l = Lanes {
            p,
            console: false,
            console_pending: Vec::new(),
            order,
            index,
            incoming,
            defs,
            phis,
            unresolved: HashSet::new(),
            loop_masks: Set::default(),
            swaps: false,
            b: Bools::new(),
            masks: Map::default(),
            other: Map::default(),
            scc_lane: Map::default(),
            joins: Vec::new(),
            first: vec![Bool::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            host_branches: Map::default(),
            host_conditions: Map::default(),
            active: Set::default(),
            restored: Map::default(),
            restored_const: Map::default(),
            kills: HashSet::new(),
            lockstep: false,
        };
        // A discard's exit is taken once no lane is live while the live lanes go on, forward (the
        // console compiler's early exit is a block of its own at the end). A branch back to the code
        // before it while lanes are left, falling into a null export, is a loop whose lanes leave
        // one at a time (`s_andn2 left, left, exec` of the lanes done): no discard.
        let back = |from: &Inst, to: usize| blocks[to].insts.first().is_some_and(|i| i.machine.offset < from.machine.offset);
        for block in blocks {
            if let Exit::Branch { taken, not_taken } = block.exit
                && let Some(last) = block.insts.last()
                && (l.kill_exit(taken) && !back(last, not_taken) || l.kill_exit(not_taken) && !back(last, taken))
                && let Some(def) = l.discard_def(last)
            {
                l.kills.insert(def);
            }
        }
        for inst in blocks.iter().flat_map(|b| &b.insts) {
            if let Fields::Valu(v) = &inst.fields
                && inst.name() == "v_readlane_b32"
                && let [Operand::Vector { reg, .. }, lane] = v.src[..]
                && let Some(lane) = lane_of(lane, p.wave64)
                && let Some(spill) = inst.read(Reg::V(reg))
                && let Some(s) = l.spilled(spill, lane, &mut Vec::new()).ok().flatten().or_else(|| {
                    spill_copies.then(|| l.spilled_copies(spill, lane)).flatten()
                })
                && let Some(&(_, r)) = inst.writes.first()
            {
                match s {
                    Spilled::Value(v) => {
                        l.restored.insert(r, v);
                    }
                    Spilled::Const(c) => {
                        l.restored_const.insert(r, c);
                    }
                }
            }
        }
        Ok(l)
    }

    /// What lane `lane` of VGPR value `v` holds when `v_writelane_b32` put
    /// an SGPR or scalar constant there: `Ok(None)` for a phi in `seen`
    /// (being resolved).
    fn spilled(&self, v: Value, lane: u32, seen: &mut Vec<Value>) -> Result<Option<Spilled>, ()> {
        if let Some(&(b, i)) = self.phis.get(&v) {
            if seen.contains(&v) {
                return Ok(None);
            }
            seen.push(v);
            let mut found = None;
            for &a in &self.p.blocks[b].phis[i].args {
                if let Some(s) = self.spilled(a, lane, seen)? {
                    if found.is_some_and(|f| f != s) {
                        return Err(());
                    }
                    found = Some(s);
                }
            }
            return Ok(found);
        }
        let &(b, i) = self.defs.get(&v).ok_or(())?;
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Valu(w) = &inst.fields else {
            return Err(());
        };
        let (Some(Operand::Vector { reg, .. }), [value, at]) = (w.dst, &w.src[..]) else {
            return Err(());
        };
        if inst.name() != "v_writelane_b32" {
            return Err(());
        }
        if lane_of(*at, self.p.wave64).ok_or(())? != lane {
            return self.spilled(inst.read(Reg::V(reg)).ok_or(())?, lane, seen);
        }
        match *value {
            Operand::Scalar { code: NULL, .. } => Ok(Some(Spilled::Const(0))),
            Operand::Scalar { code, .. } => inst
                .read(Reg::S(code))
                .map(|v| Some(Spilled::Value(v)))
                .ok_or(()),
            Operand::Const(253) => inst
                .read(Reg::Scc)
                .map(|v| Some(Spilled::Value(v)))
                .ok_or(()),
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| Some(Spilled::Const(x)))
                .ok_or(()),
            Operand::Literal(x) => Ok(Some(Spilled::Const(x))),
            _ => Err(()),
        }
    }

    /// If both arms spilled copies of the same scalar dword, restoring the slot gives that
    /// dword. Require its definition to run at most once so that different arms cannot have
    /// captured it on different iterations.
    fn spilled_copies(&self, spill: Value, lane: u32) -> Option<Spilled> {
        let &(b, i) = self.phis.get(&spill)?;
        let block = &self.p.blocks[b];
        if block.preds.iter().any(|&q| self.index[q] >= self.index[b]) {
            return None;
        }
        let def = |v| self.defs.get(&v).map(|&(b, i)| &self.p.blocks[b].insts[i]);
        let mut common = None;
        for &a in &block.phis[i].args {
            let Spilled::Value(mut v) = self.spilled(a, lane, &mut Vec::new()).ok()?? else {
                return None;
            };
            for _ in 0..8 {
                let Some(i) = def(v).filter(|i| matches!(i.name(), "s_mov_b32" | "s_mov_b64")) else {
                    break;
                };
                let Some(x) = copied(i, v, def) else { break };
                v = x;
            }
            if common.is_some_and(|leaf| leaf != v) {
                return None;
            }
            common = Some(v);
        }
        let v = common?;
        let source = self.defs.get(&v).or_else(|| self.phis.get(&v));
        if let Some(&(db, _)) = source {
            if self.index[db] >= self.index[b] {
                return None;
            }
            let mut seen = vec![false; self.p.blocks.len()];
            let mut pending = self.p.blocks[db].exit.successors();
            while let Some(q) = pending.pop() {
                if q == db {
                    return None;
                }
                if !std::mem::replace(&mut seen[q], true) {
                    pending.extend(self.p.blocks[q].exit.successors());
                }
            }
        } else if !self.p.inputs.iter().any(|&(_, input)| input == v) {
            return None;
        }
        Some(Spilled::Value(v))
    }

    fn reset(&mut self) {
        self.b = Bools::new();
        self.masks.clear();
        self.other.clear();
        self.scc_lane.clear();
        self.joins.clear();
        self.first.fill(Bool::FALSE);
        self.when.fill(None);
        self.host_conditions.clear();
        self.active.clear();
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it
    /// and the discarded lanes at each pixel discard.
    fn masks_in_order(&mut self) -> (Execs, Discards) {
        let p = self.p;
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            // Every lane, or the lanes a dispatch of thread counts launches
            // (the lowering gives each lane its bit).
            let on = if p.thread_counts {
                self.b.atom(Atom::Lane(lo), 0)
            } else {
                Bool::TRUE
            };
            self.masks.insert((lo, hi), on);
            self.active.insert(lo);
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        let mut kill_lanes: Map<(usize, usize), Bool> = Map::default();
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Bool::TRUE } else { Bool::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.b.or(c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                }
            }
            // EXEC where known in this block (read or written so far).
            let mut now = None;
            // Pending split 32-bit writes to exec_lo/exec_hi in wave64.
            let mut split_exec: (Option<Value>, Option<Value>) = (None, None);
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if let Some(k) = self.key(|r| inst.read(r), EXEC) {
                    let e = self.mask(k).0;
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if self.kills.contains(&(b, i))
                    && let Fields::Sop {
                        dst: Some(Operand::Scalar { code: dst_code, .. }),
                        src,
                        ..
                    } = &inst.fields
                    && let [
                        Operand::Scalar { code: live_code, .. },
                        Operand::Scalar { code: kill_code, .. },
                    ] = src[..]
                    && let (Some(old), Some(killed), Some(new)) = (
                        self.key(|r| inst.read(r), live_code),
                        self.key(|r| inst.read(r), kill_code),
                        self.key(|r| inst.write(r), *dst_code),
                    )
                {
                    let m = self.mask(old).0;
                    let k = self.mask(killed).0;
                    self.masks.insert(new, m);
                    if now.is_some_and(|e| self.b.implies(m, e)) {
                        self.active.insert(new.0);
                    }
                    if let Some(scc) = inst.write(Reg::Scc) {
                        self.scc_lane.insert(scc, m);
                    }
                    kill_lanes.insert((b, i), k);
                }
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    split_exec = (None, None);
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                } else if p.wave64
                    && (inst.write(Reg::S(EXEC)).is_some()
                        || inst.write(Reg::S(EXEC + 1)).is_some())
                {
                    if let Some(lo) = inst.write(Reg::S(EXEC)) {
                        split_exec.0 = Some(lo);
                    }
                    if let Some(hi) = inst.write(Reg::S(EXEC + 1)) {
                        split_exec.1 = Some(hi);
                    }
                    if let (Some(lo), Some(hi)) = split_exec {
                        let m = self.mask((lo, hi)).0;
                        self.active.insert(lo);
                        now = Some(m);
                        split_exec = (None, None);
                    } else {
                        now = None;
                    }
                }
            }
            if let Exit::Branch { taken, not_taken } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                let mut w = self.branch(last);
                // A discard's "no lane is left" exit: no lane takes it (the
                // live mask keeps every lane, see `kills`).
                if self.discard_def(last).is_some_and(|d| self.kills.contains(&d)) {
                    if self.kill_exit(taken) {
                        w = Bool::FALSE;
                    } else if self.kill_exit(not_taken) {
                        w = Bool::TRUE;
                    }
                }
                if let Some(&any) = self.host_branches.get(&b) {
                    self.host_conditions.insert(b, (w, any));
                    w = self.b.atom(Atom::HostBranch(b), self.index[b]);
                }
                self.when[b] = Some(w);
            }
        }
        self.exec_copies_at_joins();
        (execs, kill_lanes)
    }

    /// A register joined at a block entry that takes EXEC's own incoming value on every edge
    /// (a copy of it, or the same result written to both) holds exactly the lanes that arrive,
    /// as EXEC there does: a structurized loop's "lanes still looping", which the compiler keeps
    /// beside EXEC and tests with `s_andn2_b64 s, s, exec` for its exit. It is that mask, and a
    /// ballot at the block gives it.
    fn exec_copies_at_joins(&mut self) {
        let p = self.p;
        // Follow s_mov copies and restored writelane/readlane parking to the common leaf.
        let leaf = |mut v: Value| -> Value {
            for _ in 0..8 {
                if let Some(&s) = self.restored.get(&v) {
                    v = s;
                    continue;
                }
                let Some(&(b, i)) = self.defs.get(&v) else {
                    break;
                };
                let inst = &p.blocks[b].insts[i];
                let def = |x: Value| self.defs.get(&x).map(|&(db, di)| &p.blocks[db].insts[di]);
                let Some(c) = copied(inst, v, def) else {
                    break;
                };
                v = c;
            }
            v
        };
        let same = |a: Value, e: Value, reg: Reg| -> bool {
            if leaf(a) == leaf(e) {
                return true;
            }
            let Some(&(b, i)) = self.defs.get(&a) else {
                return false;
            };
            let inst = &p.blocks[b].insts[i];
            // `s_*_wrexec_b64`: the destination and EXEC get the same result (distinct SSA values).
            inst.name().contains("_wrexec_") && inst.write(reg) == Some(e)
        };
        let mut found = Vec::new();
        for b in 0..p.blocks.len() {
            let phis = &p.blocks[b].phis;
            let find = |r: Reg| phis.iter().find(|ph| ph.reg == r);
            let Some(elo) = find(Reg::S(EXEC)) else { continue };
            let ehi = if p.wave64 { find(Reg::S(EXEC + 1)) } else { Some(elo) };
            let Some(ehi) = ehi else { continue };
            let exec = (elo.value, ehi.value);
            for lo in phis {
                let Reg::S(code) = lo.reg else { continue };
                if code == EXEC || code == EXEC + 1 || (p.wave64 && code % 2 == 1) {
                    continue;
                }
                let hi = if p.wave64 { find(Reg::S(code + 1)) } else { Some(lo) };
                let Some(hi) = hi else { continue };
                let all = (0..lo.args.len()).all(|n| {
                    same(lo.args[n], elo.args[n], Reg::S(EXEC))
                        && (!p.wave64 || same(hi.args[n], ehi.args[n], Reg::S(EXEC + 1)))
                });
                if all && lo.args.len() == elo.args.len() {
                    found.push(((lo.value, hi.value), exec));
                }
            }
        }
        for (k, exec) in found {
            let m = self.mask(exec).0;
            self.masks.insert(k, m);
            self.active.insert(k.0);
        }
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    fn edge(&mut self, c: Bool, q: usize, taken: bool) -> Bool {
        match self.when[q] {
            Some(w) if taken => self.b.and(c, w),
            Some(w) => self.b.and_not(c, w),
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, given what lanes know.
    fn wrong_joins(&mut self, cond: &[Bool]) -> Vec<Value> {
        let mut wrong = Vec::new();
        let mut j = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() {
            let (block, id, value) = (self.joins[j].block, self.joins[j].id, self.joins[j].value);
            for (n, a) in self.joins[j].args.clone().into_iter().enumerate() {
                let (q, taken) = self.incoming[block][n];
                let e = self.edge(cond[q], q, taken);
                let m = self.mask(a).0;
                let holds = if value {
                    self.b.implies(e, m)
                } else {
                    self.b.implies_not(e, m)
                };
                if !holds {
                    wrong.push(id);
                    break;
                }
            }
            j += 1;
        }
        wrong
    }

    fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        kill_lanes: Discards,
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                // Reachability is fixed within the block. Vector instructions
                // with the same EXEC therefore need the same guard.
                let mut last_guard = None;
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(e), _) => {
                            if let Some((prev, guard)) = last_guard
                                && prev == e
                            {
                                return guard;
                            }
                            let guard = (!b.implies(cond[n], e)).then(|| b.given(e, cond[n]));
                            last_guard = Some((e, guard));
                            guard
                        }
                    })
                    .collect()
            })
            .collect();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => LaneExit::Branch {
                    when: b.given(self.when[n].unwrap_or(Bool::FALSE), cond[n]),
                    taken,
                    not_taken,
                },
            })
            .collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        // Wave64: two pairs can share a low dword (`s_mov_b32 s11, ..` between two reads of
        // s[10:11]). `masks` and `other` are by low dword, so a dword whose pairs hold different
        // masks is left out of both (`paired_masks` and `paired_other` keep the exact pairs).
        let mut by_low = Map::default();
        let mut ambiguous = Set::default();
        for (&(lo, _), &m) in self.masks.iter().chain(&self.other) {
            if *by_low.entry(lo).or_insert(m) != m {
                ambiguous.insert(lo);
            }
        }
        let by_low = |map: &Map<Key, Bool>| -> Map<Value, Bool> {
            map.iter()
                .filter(|((lo, _), _)| !ambiguous.contains(lo))
                .map(|(&(lo, _), &m)| (lo, m))
                .collect()
        };
        Ok(Structured {
            masks: by_low(&self.masks),
            other: by_low(&self.other),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 {
                self.masks
            } else {
                Map::default()
            },
            paired_other: if self.p.wave64 {
                self.other
            } else {
                Map::default()
            },
            active: self.active,
            restored: self.restored,
            discards: kill_lanes,
            execs: execs.to_vec(),
            bools: self.b,
            exits,
            guards,
            reach: cond.to_vec(),
            lockstep: self.lockstep,
            paired: false,
            host_branches: self.host_conditions,
        })
    }

    fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    fn constant(&mut self, v: u64) -> Bool {
        let v = if self.p.wave64 { v } else { v & 0xFFFF_FFFF };
        match v {
            0 => Bool::FALSE,
            _ if v == u64::MAX >> (32 * u8::from(!self.p.wave64)) => Bool::TRUE,
            _ => self.b.atom(Atom::Constant(v), 0),
        }
    }

    fn has_opaque(&self, b: Bool) -> bool {
        self.b
            .support(b)
            .iter()
            .any(|a| matches!(a, Atom::Opaque(_) | Atom::Split(_)))
    }

    fn half_const(op: &Operand) -> Option<u32> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Some(0),
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Literal(x) => Some(x),
            _ => None,
        }
    }

    /// The key the last XORs of a swap ([`xored_back`]) give back in `k`, each half, or both
    /// halves of a 32-lane key.
    fn copy_key(&self, k: Key) -> Option<Key> {
        let p = self.p;
        let def = |x: Value| self.defs.get(&x).map(|&(b, i)| &p.blocks[b].insts[i]);
        let copy = |v: Value| {
            let inst = def(v)?;
            xored_back(inst, inst.writes.iter().position(|&(_, x)| x == v)? as u8, def)
        };
        let lo = copy(k.0)?;
        let hi = if p.wave64 { copy(k.1)? } else { lo };
        Some((lo, hi))
    }

    /// [`Self::copy_key`] in [`lockstep_swaps`], where a swap's last XOR is what it gives back, a lane mask
    /// only if that is (see `mask`). Not where that judgement rests on a join at a loop header that
    /// takes a mask round a back edge ([`Self::loop_judged`]): the copy is left to `sop`, which
    /// counts it a mask as before.
    fn swap_copy(&self, k: Key) -> Option<Key> {
        let src = self.copy_key(k).filter(|_| self.swaps)?;
        (!self.loop_judged(src)).then_some(src)
    }

    /// Whether taking `k` for a lane mask or data rests on one of [`Lanes::loop_masks`], whose
    /// `join` looked at its forward edges alone. Follows what that judgement follows: phis'
    /// arguments, spill restores and the scalar operands of lane-width scalar operations (`sop`).
    fn loop_judged(&self, k: Key) -> bool {
        if self.loop_masks.is_empty() {
            return false;
        }
        let p = self.p;
        let width = if p.wave64 { "_b64" } else { "_b32" };
        let (mut seen, mut todo) = (Set::default(), vec![k.0, k.1]);
        while let Some(v) = todo.pop() {
            if self.loop_masks.contains(&v) {
                return true;
            }
            if !seen.insert(v) {
                continue;
            }
            // shortcut: a bounded walk, past which the judgement is taken as resting on one.
            if seen.len() > 64 {
                return true;
            }
            if let Some(&(b, i)) = self.phis.get(&v) {
                todo.extend(&p.blocks[b].phis[i].args);
            } else if let Some(&s) = self.restored.get(&v) {
                todo.push(s);
            } else if let Some(&(b, i)) = self.defs.get(&v)
                && let inst = &p.blocks[b].insts[i]
                && matches!(inst.fields, Fields::Sop { .. })
                && inst.name().ends_with(width)
            {
                let scalar = |r: &&(Reg, Value)| matches!(r.0, Reg::S(c) if c != EXEC && c != EXEC + 1);
                todo.extend(inst.reads.iter().filter(scalar).map(|r| r.1));
            }
        }
        false
    }

    /// Joins at a loop header taken for data, by their forward edges (`join`), that a back edge
    /// brings a lane mask to, not yet in [`Lanes::loop_masks`].
    fn new_loop_masks(&self) -> Vec<Value> {
        let p = self.p;
        let masks: Set<Value> = self.masks.keys().flat_map(|&(lo, hi)| [lo, hi]).collect();
        let mut found = Vec::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                let back = self.incoming[b]
                    .iter()
                    .zip(&phi.args)
                    .any(|(&(q, _), a)| self.index[q] >= self.index[b] && masks.contains(a));
                if back && !masks.contains(&phi.value) && !self.loop_masks.contains(&phi.value) {
                    found.push(phi.value);
                }
            }
        }
        found
    }

    /// One step back across a 32-bit value-preserving copy or spill restore.
    fn unwrap_half_step(&self, v: Value) -> Option<Value> {
        if let Some(&s) = self.restored.get(&v) {
            return Some(s);
        }
        if !self.p.wave64 {
            return None;
        }
        let &(b, i) = self.defs.get(&v)?;
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        let scalar = |op: &Operand| match *op {
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        };
        match (inst.name(), src.as_slice()) {
            ("s_mov_b32", [a]) => scalar(a),
            ("s_and_b32", [a, c]) if Self::half_const(c) == Some(u32::MAX) => scalar(a),
            ("s_and_b32", [a, c]) if Self::half_const(a) == Some(u32::MAX) => scalar(c),
            ("s_or_b32" | "s_xor_b32", [a, c]) if Self::half_const(c) == Some(0) => scalar(a),
            ("s_or_b32" | "s_xor_b32", [a, c]) if Self::half_const(a) == Some(0) => scalar(c),
            ("s_andn2_b32", [a, c]) if Self::half_const(c) == Some(0) => scalar(a),
            // The last XOR of a swap by three gives back the dword swapped out (`xored_back`):
            // a wave64 mask moved half by half, one half by `s_mov_b32`, the other swapped
            // through another register (`s_xor_b32 vcc_hi, vcc_hi, s65` three times, #12).
            ("s_xor_b32", _) => {
                xored_back(inst, 0, |x| self.defs.get(&x).map(|&(b, i)| &self.p.blocks[b].insts[i]))
            }
            _ => None,
        }
    }

    fn unwrap_key(&self, mut k: Key) -> Key {
        for _ in 0..16 {
            if self.masks.contains_key(&k) || self.other.contains_key(&k) {
                break;
            }
            let (u0, u1) = (self.unwrap_half_step(k.0), self.unwrap_half_step(k.1));
            let next = (u0.unwrap_or(k.0), u1.unwrap_or(k.1));
            if next == k {
                break;
            }
            k = next;
        }
        k
    }

    /// 32-bit constant held by scalar value `v`, following copies and spills.
    fn const32(&self, mut v: Value) -> Option<u32> {
        for _ in 0..16 {
            if let Some(&c) = self.restored_const.get(&v) {
                return Some(c);
            }
            if let Some(&(b, i)) = self.defs.get(&v) {
                let inst = &self.p.blocks[b].insts[i];
                if let Fields::Sop { src, imm, .. } = &inst.fields {
                    let same_reg = |a: &Operand, c: &Operand| {
                        matches!(a, Operand::Scalar { code, .. } if *code != NULL) && a == c
                    };
                    match (inst.name(), src.as_slice()) {
                        // A field mask of constant width and place; of a pair, this value's half.
                        ("s_bfm_b32" | "s_bfm_b64", [w, at]) => {
                            let bits = if inst.name() == "s_bfm_b32" { 31 } else { 63 };
                            let w = Self::half_const(w)? & bits;
                            let at = Self::half_const(at)? & bits;
                            let m = ((1u64 << w) - 1) << at;
                            let high = inst.writes.iter().position(|&(_, x)| x == v)? == 1;
                            return Some((m >> (32 * u8::from(high))) as u32);
                        }
                        // A pair's integer constant, sign-extended; of a pair, this value's half.
                        ("s_mov_b64", [Operand::Const(c @ 128..=208)]) => {
                            let c = i64::from(*c);
                            let m = (if c <= 192 { c - 128 } else { 192 - c }) as u64;
                            let high = inst.writes.iter().position(|&(_, x)| x == v)? == 1;
                            return Some((m >> (32 * u8::from(high))) as u32);
                        }
                        ("s_mov_b32", [a]) => {
                            if let Some(c) = Self::half_const(a) {
                                return Some(c);
                            }
                        }
                        // Two constants' halves packed (a lighting program's `s_pack_ll_b32_b16
                        // exec_lo, 1, 1`, issue #1): `ll` the low halves, `lh` a's low and c's
                        // high, `hl` a's high and c's low, `hh` the high halves.
                        ("s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hl_b32_b16" | "s_pack_hh_b32_b16", [a, c]) => {
                            let (a, c) = (Self::half_const(a)?, Self::half_const(c)?);
                            let half = |x: u32, high: bool| if high { x >> 16 } else { x & 0xFFFF };
                            let kind = &inst.name()[7..9];
                            return Some(half(a, kind.starts_with('h')) | half(c, kind.ends_with('h')) << 16);
                        }
                        ("s_movk_i32", _) => {
                            if let Some(x) = imm {
                                return Some(i32::from(*x as i16) as u32);
                            }
                        }
                        ("s_xor_b32" | "s_andn2_b32" | "s_sub_u32" | "s_sub_i32", [a, c])
                            if same_reg(a, c) =>
                        {
                            return Some(0);
                        }
                        ("s_orn2_b32", [a, c]) if same_reg(a, c) => return Some(u32::MAX),
                        ("s_and_b32", [a, c])
                            if Self::half_const(a) == Some(0)
                                || Self::half_const(c) == Some(0) =>
                        {
                            return Some(0);
                        }
                        ("s_or_b32", [a, c])
                            if Self::half_const(a) == Some(u32::MAX)
                                || Self::half_const(c) == Some(u32::MAX) =>
                        {
                            return Some(u32::MAX);
                        }
                        _ => {}
                    }
                }
            }
            v = self.unwrap_half_step(v)?;
        }
        None
    }

    fn half_op(&self, inst: &Inst, op: &Operand) -> Option<HalfOp> {
        if let Some(c) = Self::half_const(op) {
            return Some(HalfOp::Const(c));
        }
        match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let v = inst.read(Reg::S(code))?;
                Some(self.const32(v).map_or(HalfOp::Val(v), HalfOp::Const))
            }
            _ => None,
        }
    }

    /// Unwraps a 32-bit `s_not_b32` on a single half of a wave64 pair.
    fn not_half(&self, v: Value) -> Option<Value> {
        let &(b, i) = self.defs.get(&v)?;
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        if inst.name() != "s_not_b32" {
            return None;
        }
        match self.half_op(inst, src.first()?)? {
            HalfOp::Val(x) => Some(x),
            HalfOp::Const(_) => None,
        }
    }

    /// Matches two distinct 32-bit SOP instructions defining the low and high
    /// halves of a wave64 pair with the same bitwise, select, or cmov op.
    fn split_pair(&self, k: Key) -> Option<SplitPair> {
        let (d0, d1) = (self.defs.get(&k.0)?, self.defs.get(&k.1)?);
        if d0 == d1 {
            return None;
        }
        let (i0, i1) = (
            &self.p.blocks[d0.0].insts[d0.1],
            &self.p.blocks[d1.0].insts[d1.1],
        );
        let (
            Fields::Sop {
                dst: dst0,
                src: s0,
                imm: imm0,
            },
            Fields::Sop {
                dst: dst1,
                src: s1,
                imm: imm1,
            },
        ) = (&i0.fields, &i1.fields)
        else {
            return None;
        };
        match (i0.name(), i1.name()) {
            ("s_not_b32", "s_not_b32") => Some(SplitPair::Not(
                self.half_op(i0, s0.first()?)?,
                self.half_op(i1, s1.first()?)?,
            )),
            ("s_cselect_b32", "s_cselect_b32") => {
                let scc = i0.read(Reg::Scc)?;
                if i1.read(Reg::Scc) != Some(scc) {
                    return None;
                }
                Some(SplitPair::Select {
                    scc,
                    a: (
                        self.half_op(i0, s0.first()?)?,
                        self.half_op(i1, s1.first()?)?,
                    ),
                    c: (
                        self.half_op(i0, s0.get(1)?)?,
                        self.half_op(i1, s1.get(1)?)?,
                    ),
                })
            }
            ("s_cmov_b32" | "s_cmovk_i32", "s_cmov_b32" | "s_cmovk_i32") => {
                let scc = i0.read(Reg::Scc)?;
                if i1.read(Reg::Scc) != Some(scc) {
                    return None;
                }
                let src_half = |inst: &Inst, s: &[Operand], imm: Option<u16>| {
                    if inst.name() == "s_cmovk_i32" {
                        imm.map(|x| HalfOp::Const(i32::from(x as i16) as u32))
                    } else {
                        self.half_op(inst, s.first()?)
                    }
                };
                Some(SplitPair::Select {
                    scc,
                    a: (src_half(i0, s0, *imm0)?, src_half(i1, s1, *imm1)?),
                    c: (
                        self.half_op(i0, dst0.as_ref()?)?,
                        self.half_op(i1, dst1.as_ref()?)?,
                    ),
                })
            }
            (n0, n1) if n0 == n1 => {
                let op = n0.strip_prefix("s_")?.strip_suffix("_b32")?;
                let comm = match op {
                    "and" | "or" | "xor" | "nand" | "nor" | "xnor" => true,
                    "andn2" | "orn2" => false,
                    _ => return None,
                };
                Some(SplitPair::Bin {
                    op,
                    a0: self.half_op(i0, s0.first()?)?,
                    b0: self.half_op(i0, s0.get(1)?)?,
                    a1: self.half_op(i1, s1.first()?)?,
                    b1: self.half_op(i1, s1.get(1)?)?,
                    comm,
                })
            }
            _ => None,
        }
    }

    /// Read-only check whether `k` derives from a tracked mask in `self.masks`
    /// without creating any `Atom::Opaque`.
    fn derives_mask(&self, k: Key, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        if self.masks.contains_key(&k) {
            return true;
        }
        if self.other.contains_key(&k) {
            return false;
        }
        let (u0, u1) = (self.unwrap_half_step(k.0), self.unwrap_half_step(k.1));
        if u0.is_some() || u1.is_some() {
            let next = (u0.unwrap_or(k.0), u1.unwrap_or(k.1));
            if next != k && self.derives_mask(next, depth - 1) {
                return true;
            }
        }
        if !self.p.wave64 {
            return false;
        }
        let pair_has_mask = |a: HalfOp, c: HalfOp| match (a, c) {
            (HalfOp::Val(v0), HalfOp::Val(v1)) => self.derives_mask((v0, v1), depth - 1),
            _ => false,
        };
        let pair_compat = |a: HalfOp, c: HalfOp| {
            matches!(
                (a, c),
                (HalfOp::Const(_), HalfOp::Const(_)) | (HalfOp::Val(_), HalfOp::Val(_))
            )
        };
        match self.split_pair(k) {
            Some(SplitPair::Not(a0, a1)) => pair_has_mask(a0, a1),
            Some(SplitPair::Select { a, c, .. }) => {
                pair_compat(a.0, a.1)
                    && pair_compat(c.0, c.1)
                    && (pair_has_mask(a.0, a.1) || pair_has_mask(c.0, c.1))
            }
            Some(SplitPair::Bin {
                a0,
                b0,
                a1,
                b1,
                comm,
                ..
            }) => {
                pair_compat(a0, a1)
                    && pair_compat(b0, b1)
                    && (pair_has_mask(a0, a1) || pair_has_mask(b0, b1))
                    || comm
                        && pair_compat(a0, b1)
                        && pair_compat(b0, a1)
                        && (pair_has_mask(a0, b1) || pair_has_mask(b0, a1))
            }
            None => {
                self.not_half(k.1)
                    .is_some_and(|a1| self.derives_mask((k.0, a1), depth - 1))
                    || self
                        .not_half(k.0)
                        .is_some_and(|a0| self.derives_mask((a0, k.1), depth - 1))
            }
        }
    }

    /// Resolves `k` only if it is a known structural mask or constant (never
    /// returning a diagram containing `Atom::Opaque`).
    fn try_known(&mut self, k: Key, depth: u8) -> Option<(Bool, bool)> {
        if depth == 0 {
            return None;
        }
        if let Some(&m) = self.masks.get(&k) {
            return (!self.has_opaque(m)).then_some((m, true));
        }
        if let Some(&m) = self.other.get(&k) {
            return (!self.has_opaque(m)).then_some((m, false));
        }
        if (self.phis.contains_key(&k.0) || self.phis.contains_key(&k.1)) && !self.joins_loaded(k) {
            if let Some((m, d)) = self.join(k)
                && !self.has_opaque(m)
            {
                let cache = if d { &mut self.masks } else { &mut self.other };
                cache.insert(k, m);
                return Some((m, d));
            }
            return None;
        }
        let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
        if let (Some(at), Some(hi_at)) = (lo, hi)
            && at == hi_at
        {
            let inst = &self.p.blocks[at.0].insts[at.1];
            if let Some(r) = self.sop(inst)
                && let Some((_, m)) = r.dst
                && !self.has_opaque(m)
            {
                let cache = if r.derived {
                    &mut self.masks
                } else {
                    &mut self.other
                };
                cache.insert(k, m);
                return Some((m, r.derived));
            }
            // A wave32 constant a lane-width op does not make (`s_bfm_b64`'s halves).
            if self.p.wave64 {
                return None;
            }
        }
        if !self.p.wave64 {
            if let Some(c) = self.const32(k.0) {
                let m = self.constant(u64::from(c));
                self.other.insert(k, m);
                return Some((m, false));
            }
            return None;
        }
        let (m, d) = self.split_wave64(k, depth - 1)?;
        let cache = if d { &mut self.masks } else { &mut self.other };
        cache.insert(k, m);
        Some((m, d))
    }

    /// Resolves a wave64 mask or constant built from two 32-bit halves
    /// (copies, spill restores, constants, or matching 32-bit SOP ops).
    fn split_wave64(&mut self, k: Key, depth: u8) -> Option<(Bool, bool)> {
        if depth == 0 {
            return None;
        }
        let (u0, u1) = (self.unwrap_half_step(k.0), self.unwrap_half_step(k.1));
        if u0.is_some() || u1.is_some() {
            let next = (u0.unwrap_or(k.0), u1.unwrap_or(k.1));
            if next != k
                && let Some(res) = self.try_known(next, depth - 1)
            {
                return Some(res);
            }
        }
        if let (Some(c0), Some(c1)) = (self.const32(k.0), self.const32(k.1)) {
            let v = u64::from(c0) | (u64::from(c1) << 32);
            return Some((self.constant(v), false));
        }
        let eval_pair = |l: &mut Self, a: HalfOp, c: HalfOp| -> Option<(Bool, bool)> {
            match (a, c) {
                (HalfOp::Const(lo), HalfOp::Const(hi)) => {
                    let v = u64::from(lo) | (u64::from(hi) << 32);
                    Some((l.constant(v), false))
                }
                (HalfOp::Val(v0), HalfOp::Val(v1)) => l.try_known((v0, v1), depth - 1),
                _ => None,
            }
        };
        let Some(pair) = self.split_pair(k) else {
            // Single-half `s_not_b32` (e.g. Wave64 cross-half permute flipping `vcc_hi` only):
            // inverting lanes 32..63 (or 0..31) of `(lo, hi)` is `m ^ 0xFFFF_FFFF_0000_0000`
            // (or `m ^ 0x0000_0000_FFFF_FFFF`).
            if let Some(a1) = self.not_half(k.1)
                && let Some((m, d)) = self.try_known((k.0, a1), depth - 1)
            {
                let hi = self.constant(0xFFFF_FFFF_0000_0000);
                return Some((self.b.xor(m, hi), d));
            }
            if let Some(a0) = self.not_half(k.0)
                && let Some((m, d)) = self.try_known((a0, k.1), depth - 1)
            {
                let lo = self.constant(0x0000_0000_FFFF_FFFF);
                return Some((self.b.xor(m, lo), d));
            }
            return None;
        };
        match pair {
            SplitPair::Not(a0, a1) => {
                let (a, d) = eval_pair(self, a0, a1)?;
                Some((self.b.not(a), d))
            }
            SplitPair::Select { scc, a, c } => {
                let (a, d0) = eval_pair(self, a.0, a.1)?;
                let (c, d1) = eval_pair(self, c.0, c.1)?;
                let u = self.select_scc(scc);
                Some((self.b.ite(u, a, c), d0 || d1))
            }
            SplitPair::Bin {
                op,
                a0,
                b0,
                a1,
                b1,
                comm,
            } => {
                let (a, da, c, dc) =
                    if let (Some((a, da)), Some((c, dc))) =
                        (eval_pair(self, a0, a1), eval_pair(self, b0, b1))
                    {
                        (a, da, c, dc)
                    } else if comm
                        && let (Some((a, da)), Some((c, dc))) =
                            (eval_pair(self, a0, b1), eval_pair(self, b0, a1))
                    {
                        (a, da, c, dc)
                    } else {
                        return None;
                    };
                let r = self.combine(op, a, c)?;
                Some((r, da || dc))
            }
        }
    }

    /// A 32-lane program moving two registers at once (`s_mov_b64 s[24:25], s[58:59]`, a
    /// compare's mask beside a float, or two masks): each destination dword is its own register,
    /// a copy of the source's same dword, so `v` is that dword's mask (as an `s_mov_b32` copy is),
    /// not an opaque number (issue #12). Only the move: the bitwise 64-bit ops' SCC is of both
    /// dwords, which a mask of one does not give, and the title's programs were found to need
    /// only the move (world corpus, #12). `None` for anything else.
    fn pair_dword(&mut self, v: Value) -> Option<(Bool, bool)> {
        let p = self.p;
        if p.wave64 {
            return None;
        }
        let &(b, i) = self.defs.get(&v)?;
        let inst = &p.blocks[b].insts[i];
        let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, .. } = &inst.fields else {
            return None;
        };
        if inst.name() != "s_mov_b64" || *code >= EXEC - 1 {
            return None;
        }
        let h = if inst.write(Reg::S(*code)) == Some(v) {
            0
        } else if inst.write(Reg::S(code + 1)) == Some(v) {
            1
        } else {
            return None;
        };
        match *src.first()? {
            Operand::Scalar { code, .. } if code != NULL && code < EXEC - 1 => {
                let x = inst.read(Reg::S(code + h))?;
                Some(self.mask((x, x)))
            }
            _ => None,
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let restored = (
            self.restored.get(&k.0).copied(),
            self.restored.get(&k.1).copied(),
        );
        let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
        let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
        // What an EXEC write the pass does not follow leaves there.
        let exec_write = |d: Option<(usize, usize)>, v: Value| {
            def(d).is_some_and(|i| {
                i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
            })
        };
        let exec_w = exec_write(lo, k.0) || exec_write(hi, k.1);
        let (m, derived) = match (self.join(k), restored) {
            (Some(join), _) => join,
            // A mask spilled to VGPR lanes and read back: the same mask.
            (None, (Some(rlo), Some(rhi))) => self.mask((rlo, rhi)),
            (None, _) => {
                if let Some(src) = self.swap_copy(k) {
                    // In lockstep, the last XOR of a swap is what it gives back, a lane mask only
                    // if that is: data swapped through a mask's register comes back data. The
                    // per-lane form keeps counting it a mask (`sop`, below), which keeps a join
                    // of it with other data off per-lane phis, where each lane would take its own
                    // edge and not the one the wave ran last.
                    let (m, d) = self.mask(src);
                    (m, d || exec_w)
                } else if let (Some(at), Some(hi_at)) = (lo, hi)
                    && at == hi_at
                    && let Some(r) = def(lo).and_then(|i| self.sop(i))
                    && let Some((_, m)) = r.dst
                {
                    (m, r.derived || exec_w)
                } else if !p.wave64
                    && let Some(c) = self.const32(k.0)
                {
                    (self.constant(u64::from(c)), exec_w)
                } else if p.wave64
                    && let Some((m, d)) = self.split_wave64(k, 16)
                {
                    (m, d || exec_w)
                } else if let Some(src) = self.copy_key(k) {
                    // The last XOR of a swap (also of a pair a 32-lane program swaps with
                    // `s_xor_b64`): the mask it gives back, bit for bit. (Moves are `sop`'s.)
                    let (m, d) = self.mask(src);
                    (m, d || exec_w)
                } else if !p.wave64
                    && let Some((m, d)) = self.pair_dword(k.0)
                {
                    (m, d || exec_w)
                } else {
                    // A wave64 pair whose high dword is not the low dword's own (#236).
                    let split = p.wave64 && k.0 != k.1 && pair_high(p, k.0) != Some(k.1);
                    let born = self.born(k.0);
                    let atom = if split { Atom::Split(k.0) } else { Atom::Opaque(k.0) };
                    (self.b.atom(atom, born), exec_w)
                }
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (lo, hi) = (self.phis.get(&k.0).copied(), self.phis.get(&k.1).copied());
        let (lo, hi, block) = match (lo, hi) {
            (Some((a, ia)), Some((b, ib))) if a == b => (Some((a, ia)), Some((b, ib)), a),
            (Some((a, ia)), Some((b, ib))) => {
                let (ra, rb) = (self.index[a], self.index[b]);
                if ra == usize::MAX || rb == usize::MAX {
                    return None;
                }
                if ra > rb {
                    (Some((a, ia)), None, a)
                } else {
                    (None, Some((b, ib)), b)
                }
            }
            (Some((b, i)), None) => (Some((b, i)), None, b),
            (None, Some((b, i))) => (None, Some((b, i)), b),
            (None, None) => return None,
        };
        let target = &p.blocks[block];
        let arg = |phi: Option<(usize, usize)>, own: Value, n: usize| {
            phi.map_or(own, |(_, i)| target.phis[i].args[n])
        };
        let args: Vec<Key> = (0..target.preds.len())
            .map(|n| (arg(lo, k.0, n), arg(hi, k.1, n)))
            .collect();
        if let Some(x) = self.unchanged(k, &args) {
            return Some(self.mask(x));
        }
        let id = lo.map_or(k.1, |_| k.0);
        let mut derived = false;
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.console && !self.unresolved.contains(&id) {
            for value in [true, false] {
                let b = &self.b;
                let holds = forward.iter().all(|&(e, m)| {
                    if value {
                        b.implies(e, m)
                    } else {
                        b.implies_not(e, m)
                    }
                });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        args,
                    });
                    let m = if value { Bool::TRUE } else { Bool::FALSE };
                    return Some((m, derived));
                }
            }
        }
        if self.console {
            self.console_pending.extend(args);
        }
        let born = self.index[block];
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }

    /// The one value a join of `args` at `k` holds when every edge brings `k` itself, a copy of
    /// it, or that value (a register a loop carries round and spills, but never changes).
    fn unchanged(&self, k: Key, args: &[Key]) -> Option<Key> {
        let p = self.p;
        let copy = |v: Value| -> Option<Value> {
            if let Some(&s) = self.restored.get(&v) {
                return Some(s);
            }
            let def = |x: Value| self.defs.get(&x).map(|&(b, i)| &p.blocks[b].insts[i]);
            copied(def(v)?, v, def)
        };
        let phi_args = |k: Key| -> Option<Vec<Key>> {
            let (&(b, i), &(hb, hi)) = (self.phis.get(&k.0)?, self.phis.get(&k.1)?);
            (b == hb).then(|| {
                let (lo, hi) = (&p.blocks[b].phis[i], &p.blocks[b].phis[hi]);
                lo.args.iter().copied().zip(hi.args.iter().copied()).collect()
            })
        };
        let (mut seen, mut todo, mut leaf) = (Set::default(), args.to_vec(), None);
        seen.insert(k);
        while let Some(mut a) = todo.pop() {
            // Each half on its own: a pair's copy can be two `s_mov_b32`s, or one half's.
            while let next @ (lo, hi) = (copy(a.0).unwrap_or(a.0), copy(a.1).unwrap_or(a.1))
                && next != a
            {
                a = (lo, hi);
            }
            if !seen.insert(a) {
                continue;
            }
            // shortcut: a bounded web, as joins of spilled loop registers are small.
            if seen.len() > 64 {
                return None;
            }
            match phi_args(a) {
                Some(more) => todo.extend(more),
                None if leaf.is_none_or(|x| x == a) => leaf = Some(a),
                None => return None,
            }
        }
        leaf
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<(Bool, bool)> {
        Some(match *op {
            Operand::Scalar { code: NULL, .. } => (Bool::FALSE, false),
            Operand::Scalar { code, .. } => {
                let k = self.key(|r| inst.read(r), code)?;
                self.mask(k)
            }
            Operand::Const(c @ 128..=208) => {
                let v = if c <= 192 {
                    i64::from(c) - 128
                } else {
                    192 - i64::from(c)
                };
                (self.constant(v as u64), false)
            }
            Operand::Literal(x) => (self.constant(u64::from(x)), false),
            _ => return None,
        })
    }

    /// Lane-mask meaning of a lane-width scalar operation.
    fn sop(&mut self, inst: &Inst) -> Option<SopMasks> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            return None;
        };
        let dst_op = match dst {
            Some(op @ Operand::Scalar { code, .. }) if *code != NULL => Some(*op),
            _ => None,
        };
        let dst = match dst_op {
            Some(Operand::Scalar { code, .. }) => self.key(|r| inst.write(r), code),
            _ => None,
        };
        let exec_out = self.key(|r| inst.write(r), EXEC);
        if !self.p.wave64 {
            match inst.name() {
                "s_movk_i32" => {
                    let v = i32::from((*imm)? as i16) as u32;
                    let r = self.constant(u64::from(v));
                    return Some(SopMasks {
                        dst: dst.map(|d| (d, r)),
                        exec: exec_out.map(|e| (e, r)),
                        derived: exec_out.is_some(),
                        scc: None,
                    });
                }
                "s_cmovk_i32" => {
                    let v = i32::from((*imm)? as i16) as u32;
                    let a = self.constant(u64::from(v));
                    let (old, d) = self.operand(inst, &dst_op?)?;
                    let scc = inst.read(Reg::Scc)?;
                    let born = self.born(scc);
                    let u = self.b.atom(Atom::Uniform(scc), born);
                    let r = self.b.ite(u, a, old);
                    return Some(SopMasks {
                        dst: dst.map(|k| (k, r)),
                        exec: exec_out.map(|e| (e, r)),
                        derived: exec_out.is_some() || d,
                        scc: None,
                    });
                }
                _ => {}
            }
        }
        let width = if self.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(width)?;
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let mut derived = exec_out.is_some() || save.is_some();
        let mut arg = |n: usize, l: &mut Self| {
            let (m, d) = l.operand(inst, src.get(n)?)?;
            derived |= d;
            Some(m)
        };
        if let Some(saveexec) = save {
            let s = arg(0, self)?;
            let exec = self.exec(inst);
            let new = self.combine(f, s, exec)?;
            let saved = if saveexec { exec } else { new };
            return Some(SopMasks {
                dst: dst.map(|d| (d, saved)),
                exec: exec_out.map(|e| (e, new)),
                derived,
                scc: Some(new),
            });
        }
        let (result, scc) = match op {
            "mov" => (arg(0, self)?, None),
            "cmov" => {
                let a = arg(0, self)?;
                let (old, d) = self.operand(inst, &dst_op?)?;
                derived |= d;
                let scc = inst.read(Reg::Scc)?;
                let u = self.select_scc(scc);
                (self.b.ite(u, a, old), None)
            }
            "not" => {
                let a = arg(0, self)?;
                let r = self.b.not(a);
                (r, Some(r))
            }
            "wqm" => {
                let a = arg(0, self)?;
                let lo = dst.or(exec_out)?.0;
                let born = self.born(lo);
                let q = self.b.atom(Atom::Quad(lo), born);
                let r = self.b.or(a, q);
                (r, Some(r))
            }
            "cselect" => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let scc = inst.read(Reg::Scc)?;
                let u = self.select_scc(scc);
                (self.b.ite(u, a, c), None)
            }
            _ => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let r = self.combine(op, a, c)?;
                (r, Some(r))
            }
        };
        Some(SopMasks {
            dst: dst.map(|d| (d, result)),
            exec: exec_out.map(|e| (e, result)),
            derived,
            scc,
        })
    }

    /// Condition of a scalar select (`s_cselect` / `s_cmov`): when `scc` comes from a pixel
    /// discard (`self.kills`), use the same surviving+helper mask (`self.scc_lane`) that the
    /// discard's closing branch uses instead of introducing `Atom::Uniform(scc)` (the raw
    /// mask-op SCC) as a spurious guard on the fallthrough path.
    fn select_scc(&mut self, scc: Value) -> Bool {
        if !self.lockstep
            && self.defs.get(&scc).is_some_and(|at| self.kills.contains(at))
            && let Some(&m) = self.scc_lane.get(&scc)
        {
            return m;
        }
        let born = self.born(scc);
        self.b.atom(Atom::Uniform(scc), born)
    }

    fn combine(&mut self, f: &str, a: Bool, c: Bool) -> Option<Bool> {
        let b = &mut self.b;
        Some(match f {
            "and" => b.and(a, c),
            "or" => b.or(a, c),
            "xor" => b.xor(a, c),
            "andn2" => b.and_not(a, c),
            "orn2" => b.or_not(a, c),
            "andn1" => b.and_not(c, a),
            "orn1" => b.or_not(c, a),
            "nand" => {
                let r = b.and(a, c);
                b.not(r)
            }
            "nor" => {
                let r = b.or(a, c);
                b.not(r)
            }
            "xnor" => {
                let r = b.xor(a, c);
                b.not(r)
            }
            _ => return None,
        })
    }

    /// Records the masks `inst` defines; `exec` is EXEC there, if known.
    fn step(&mut self, inst: &Inst, exec: Option<Bool>) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { dst, src, imm } => {
                let mut takes_mask = false;
                let extra = dst.as_ref().filter(|_| name.starts_with("s_cmov"));
                for s in src.iter().chain(extra) {
                    if let Operand::Scalar { code, .. } = *s
                        && code != NULL
                        && let Some(k) = self.key(|r| inst.read(r), code)
                    {
                        let u = self.unwrap_key(k);
                        let phi = self.phis.contains_key(&u.0) || self.phis.contains_key(&u.1);
                        takes_mask |= self.derives_mask(u, 8)
                            || phi && !self.joins_loaded(u) && self.mask(u).1;
                    }
                }
                let touches_exec =
                    inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some();
                if (takes_mask || touches_exec)
                    && let Some(r) = self.sop(inst).filter(|r| r.derived)
                {
                    for (k, m) in r.dst.into_iter().chain(r.exec) {
                        // In lockstep, a swap's last XOR gives back data that only passed a mask's
                        // register (see `mask`).
                        if r.exec.is_none_or(|e| e.0 != k)
                            && self.swap_copy(k).is_some_and(|src| !self.mask(src).1)
                        {
                            continue;
                        }
                        self.masks.insert(k, m);
                        // EXEC itself holds the lanes that run here.
                        if r.exec.is_some_and(|e| e.0 == k)
                            || exec.is_some_and(|e| self.b.implies(m, e))
                        {
                            self.active.insert(k.0);
                        }
                    }
                    if let (Some(scc), Some(m)) = (inst.write(Reg::Scc), r.scc) {
                        self.scc_lane.insert(scc, m);
                    }
                } else if let Some(&Operand::Scalar { code, .. }) = dst.as_ref()
                    && let Some(k) = self.key(|r| inst.write(r), code)
                    && let Some(src) = self.swap_copy(k)
                    && let (m, true) = self.mask(src)
                {
                    // In lockstep, the last XOR of a swap whose operands are data is still a copy
                    // of the mask it gives back (`mask` takes it as that), within EXEC as it is.
                    if exec.is_some_and(|e| self.b.implies(m, e)) {
                        self.active.insert(k.0);
                    }
                }
                // Wave64: `s_or_b32 tmp, lo, hi` sets SCC iff `(lo | hi) != 0`
                // ("some lane of the 64-bit mask is set").
                if self.p.wave64
                    && name == "s_or_b32"
                    && let Some(scc) = inst.write(Reg::Scc)
                    && let [
                        Operand::Scalar { code: a, .. },
                        Operand::Scalar { code: c, .. },
                    ] = src[..]
                    && a != NULL
                    && c != NULL
                    && let (Some(va), Some(vc)) = (inst.read(Reg::S(a)), inst.read(Reg::S(c)))
                {
                    for k in [(va, vc), (vc, va)] {
                        let u = self.unwrap_key(k);
                        if self.derives_mask(u, 8) {
                            let (m, d) = self.mask(k);
                            if d {
                                self.scc_lane.insert(scc, m);
                                break;
                            }
                        }
                    }
                }
                // `s_cmp_eq/lg` of a mask: "no lane differs" per lane.
                let width = if self.p.wave64 { "64" } else { "32" };
                if takes_mask
                    && let (Some(rest), Some(scc)) =
                        (name.strip_prefix("s_cmp_"), inst.write(Reg::Scc))
                    && rest.strip_suffix(width).is_some_and(|r| {
                        r == "eq_u" || r == "lg_u" || !self.p.wave64 && (r == "eq_i" || r == "lg_i")
                    })
                    && let [a, c] = &src[..]
                    && let (Some((a, _)), Some((c, _))) =
                        (self.operand(inst, a), self.operand(inst, c))
                {
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                }
                if !self.p.wave64
                    && takes_mask
                    && let (Some(rest), Some(scc), Some(imm)) =
                        (name.strip_prefix("s_cmpk_"), inst.write(Reg::Scc), *imm)
                    && matches!(rest, "eq_i32" | "lg_i32" | "eq_u32" | "lg_u32")
                    && let [a] = &src[..]
                    && let Some((a, _)) = self.operand(inst, a)
                {
                    let v = if rest.ends_with("i32") {
                        i32::from(imm as i16) as u32
                    } else {
                        u32::from(imm)
                    };
                    let c = self.constant(u64::from(v));
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                }
            }
            Fields::Valu(v) => {
                let exec = self.exec(inst);
                let lane = |l: &mut Self, k: Key| {
                    let born = l.born(k.0);
                    let a = l.b.atom(Atom::Lane(k.0), born);
                    let m = l.b.and(exec, a);
                    l.masks.insert(k, m);
                    l.active.insert(k.0);
                };
                // A select or carry-in reads a mask nothing else may: a join of
                // compare/carry results is resolved here, as for EXEC.
                if (name == "v_cndmask_b32" || name.ends_with("_ci_u32"))
                    && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                    && code != NULL
                    && let Some(k) = self.key(|r| inst.read(r), code)
                {
                    self.mask(k);
                }
                if name.starts_with("v_cmpx") {
                    if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                        lane(self, k);
                    }
                } else {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                    for op in compare.iter().chain(&v.carry) {
                        if let Operand::Scalar { code, .. } = *op
                            && let Some(k) = self.key(|r| inst.write(r), code)
                        {
                            lane(self, k);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Whether a join takes a value loaded from memory on some edge: data
    /// that the other paths leave a stale lane mask in place of (a register
    /// reused after a branch), so operations on it are no mask operations.
    fn joins_loaded(&self, k: Key) -> bool {
        [k.0, k.1].iter().any(|v| {
            self.phis.get(v).is_some_and(|&(b, i)| {
                self.p.blocks[b].phis[i].args.iter().any(|a| {
                    self.defs.get(a).is_some_and(|&(db, di)| {
                        matches!(self.p.blocks[db].insts[di].fields, Fields::Smem { .. })
                    })
                })
            })
        })
    }

    /// The `s_andn2` updating a pixel's live mask before `inst` branches to a
    /// discard exit (`kill_exit`), if `inst` tests whether any lane remains.
    fn discard_def(&self, inst: &Inst) -> Option<(usize, usize)> {
        let andn2_name = if self.p.wave64 {
            "s_andn2_b64"
        } else {
            "s_andn2_b32"
        };
        let wqm_name = if self.p.wave64 {
            "s_wqm_b64"
        } else {
            "s_wqm_b32"
        };
        let is_andn2 = |at: (usize, usize)| -> bool {
            let def = &self.p.blocks[at.0].insts[at.1];
            let Fields::Sop {
                dst: Some(Operand::Scalar { code: d, .. }),
                src,
                ..
            } = &def.fields
            else {
                return false;
            };
            def.name() == andn2_name
                && *d != NULL
                && matches!(
                    src.as_slice(),
                    [
                        Operand::Scalar { code: s0, .. },
                        Operand::Scalar { code: s1, .. },
                    ] if *s0 != NULL && *s1 != NULL
                )
        };
        let def_of_pair = |inst: &Inst, code: u8| -> Option<(usize, usize)> {
            let k = self.key(|r| inst.read(r), code)?;
            let d0 = *self.defs.get(&k.0)?;
            let d1 = *self.defs.get(&k.1)?;
            (d0 == d1).then_some(d0)
        };
        let wqm_to_andn2 = |at: (usize, usize)| -> Option<(usize, usize)> {
            let def = &self.p.blocks[at.0].insts[at.1];
            if def.name() != wqm_name {
                return None;
            }
            let Fields::Sop { src, .. } = &def.fields else {
                return None;
            };
            let [Operand::Scalar { code, .. }] = src[..] else {
                return None;
            };
            let prev = def_of_pair(def, code)?;
            is_andn2(prev).then_some(prev)
        };
        let name = inst.name();
        if name.starts_with("s_cbranch_scc") {
            let at = *inst.read(Reg::Scc).and_then(|v| self.defs.get(&v))?;
            if is_andn2(at) {
                return Some(at);
            }
            if let Some(prev) = wqm_to_andn2(at) {
                return Some(prev);
            }
            // `s_cmp_{eq,lg}` of the updated live mask against 0.
            let def = &self.p.blocks[at.0].insts[at.1];
            let width = if self.p.wave64 { "64" } else { "32" };
            let cmp_ok = def
                .name()
                .strip_prefix("s_cmp_")
                .and_then(|r| r.strip_suffix(width))
                .is_some_and(|r| {
                    r == "eq_u" || r == "lg_u" || !self.p.wave64 && (r == "eq_i" || r == "lg_i")
                });
            if cmp_ok && let Fields::Sop { src, .. } = &def.fields {
                let code = match src.as_slice() {
                    [Operand::Scalar { code, .. }, z]
                    | [z, Operand::Scalar { code, .. }]
                        if *code != NULL && Self::half_const(z) == Some(0) =>
                    {
                        *code
                    }
                    _ => return None,
                };
                let prev = def_of_pair(def, code)?;
                if is_andn2(prev) {
                    return Some(prev);
                }
            }
            return None;
        }
        if matches!(name, "s_cbranch_execz" | "s_cbranch_execnz") {
            let at = def_of_pair(inst, EXEC)?;
            return wqm_to_andn2(at);
        }
        None
    }

    /// Whether a lane entering block `b` leaves the program doing nothing but
    /// scalar work and a `done` export to `null` (a discard's exit).
    fn kill_exit(&self, mut b: usize) -> bool {
        for _ in 0..8 {
            let block = &self.p.blocks[b];
            let mut null_done = false;
            for inst in &block.insts {
                match inst.fields {
                    Fields::Exp {
                        target: 9,
                        done: true,
                        ..
                    } => null_done = true,
                    Fields::Sop { .. } | Fields::Sopp { .. } => {}
                    _ => return false,
                }
            }
            match block.exit {
                Exit::End => return null_done,
                Exit::Jump(next) if !null_done => b = next,
                _ => return false,
            }
        }
        false
    }

    /// Whether `inst` reads `EXEC` as a non-zero constant bitmask set directly (not masked with
    /// entry `EXEC`, which on a partial wave may have that bit off). On the hardware a wave-wide
    /// `s_cbranch_execz` on such a mask is never taken (`Bool::FALSE`) and `s_cbranch_execnz` is
    /// always taken (`Bool::TRUE`); treating it as a per-lane branch skips wave-wide scalar writes
    /// (such as `v_readfirstlane_b32`) on all other lanes.
    fn nonzero_const_exec(&self, inst: &Inst) -> bool {
        let Some((lo, hi)) = self.key(|r| inst.read(r), EXEC) else {
            return false;
        };
        let Some(c0) = self.const_exec_half(lo) else {
            return false;
        };
        if !self.p.wave64 {
            return c0 != 0;
        }
        let Some(c1) = self.const_exec_half(hi) else {
            return false;
        };
        (c0 | c1) != 0
    }

    /// 32-bit constant half of an `EXEC` bitmask, following `s_mov_b64` register copies as well
    /// as [`Self::const32`] (constants, `s_mov_b32`, `s_movk_i32`, `s_bfm_*`, spills).
    fn const_exec_half(&self, mut v: Value) -> Option<u32> {
        for _ in 0..16 {
            if let Some(c) = self.const32(v) {
                return Some(c);
            }
            if let Some(next) = self.unwrap_half_step(v) {
                v = next;
                continue;
            }
            let &(b, i) = self.defs.get(&v)?;
            let inst = &self.p.blocks[b].insts[i];
            let Fields::Sop { src, .. } = &inst.fields else {
                return None;
            };
            let high = inst.writes.iter().position(|&(_, x)| x == v)? as u8;
            match (inst.name(), src.as_slice()) {
                ("s_mov_b64", [Operand::Scalar { code, .. }]) if *code != NULL => {
                    v = inst.read(Reg::S(code + high))?;
                }
                ("s_mov_b32", [Operand::Scalar { code, .. }]) if *code != NULL => {
                    v = inst.read(Reg::S(*code))?;
                }
                ("s_mov_b64", [Operand::Scalar { code: NULL, .. }]) => return Some(0),
                ("s_mov_b64", [Operand::Literal(x)]) => {
                    return Some(if high == 0 { *x } else { 0 });
                }
                _ => return None,
            }
        }
        None
    }

    /// Whether `scc` is written by `s_cmp_{eq,lg}` comparing a proved non-zero `WaveIsFirstLane`
    /// lane mask against 0 (`Some(false)` for `== 0`, `Some(true)` for `!= 0`). Used in lockstep,
    /// where `lockstep::branches` lowers `s_cbranch_exec{z,nz}` into `s_cmp_{eq,lg} exec, 0`.
    fn nonzero_first_lane_cmp_scc(&self, scc: Value) -> Option<bool> {
        let &(b, i) = self.defs.get(&scc)?;
        let def = &self.p.blocks[b].insts[i];
        let width = if self.p.wave64 { "64" } else { "32" };
        let eq = match def.name().strip_prefix("s_cmp_").and_then(|r| r.strip_suffix(width))? {
            "eq_u" => true,
            "lg_u" => false,
            "eq_i" if !self.p.wave64 => true,
            "lg_i" if !self.p.wave64 => false,
            _ => return None,
        };
        let Fields::Sop { src, .. } = &def.fields else { return None };
        let code = match src.as_slice() {
            [Operand::Scalar { code, .. }, z] | [z, Operand::Scalar { code, .. }]
                if *code != NULL && Self::half_const(z) == Some(0) =>
            {
                *code
            }
            _ => return None,
        };
        let mask = self.key(|r| def.read(r), code)?;
        self.nonzero_first_lane_mask(mask).then_some(!eq)
    }

    /// Whether `mask` is `v_cmpx_eq_{i,u}32` / `v_cmp_eq_{i,u}32` comparing `s_ff1_i32(M)` against
    /// the hardware lane index (`v_mbcnt`) under an `EXEC` (`e_prev`) where `entry_exec ⊆ M ⊆ e_prev`
    /// and `e_prev ⊆ lane_exec`. When `!p.thread_counts`, every launched wave has `entry_exec != 0`
    /// (all lanes active), so `k = ctz(M)` is an active lane of `e_prev` with `lane_id[k] == k` and
    /// bit `k` is guaranteed set in `mask`.
    fn nonzero_first_lane_mask(&self, mask: (Value, Value)) -> bool {
        if self.p.thread_counts {
            return false;
        }
        let mask = self.unwrap_mask_copy(mask);
        let Some(&(b, i)) = self.defs.get(&mask.0) else { return false };
        if self.p.wave64 && self.defs.get(&mask.1) != Some(&(b, i)) {
            return false;
        }
        let inst = &self.p.blocks[b].insts[i];
        if !matches!(
            inst.name(),
            "v_cmpx_eq_i32" | "v_cmpx_eq_u32" | "v_cmp_eq_i32" | "v_cmp_eq_u32"
        ) {
            return false;
        }
        let Fields::Valu(v) = &inst.fields else { return false };
        if v.neg != 0 || v.abs != 0 || v.opsel != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return false;
        }
        let dst = match v.dst {
            Some(Operand::Scalar { code, .. }) if code != NULL => code,
            _ => return false,
        };
        if inst.write(Reg::S(dst)) != Some(mask.0)
            || (self.p.wave64 && inst.write(Reg::S(dst + 1)) != Some(mask.1))
        {
            return false;
        }
        let (s_code, v_reg) = match v.src.as_slice() {
            [Operand::Scalar { code, dwords: 1 }, Operand::Vector { reg, dwords: 1 }]
            | [Operand::Vector { reg, dwords: 1 }, Operand::Scalar { code, dwords: 1 }]
                if *code != NULL =>
            {
                (*code, *reg)
            }
            _ => return false,
        };
        let Some(e_prev) = self.key(|r| inst.read(r), EXEC) else { return false };
        let Some(lane_v) = inst.read(Reg::V(v_reg)) else { return false };
        let Some(idx_v) = inst.read(Reg::S(s_code)) else { return false };
        if !self.is_lane_id_on(lane_v, e_prev) {
            return false;
        }
        let Some(m) = self.ff1_source_mask(idx_v) else { return false };
        let Some(entry_exec) = self.key(
            |r| self.p.inputs.iter().find(|&&(ir, _)| ir == r).map(|&(_, val)| val),
            EXEC,
        ) else {
            return false;
        };
        self.mask_covers_entry(m, entry_exec, 0) && self.mask_subset(m, e_prev, 0)
    }

    /// Unwraps `s_mov_b32` / `s_mov_b64` scalar copies of a mask pair.
    fn unwrap_mask_copy(&self, mut k: (Value, Value)) -> (Value, Value) {
        let mov = if self.p.wave64 { "s_mov_b64" } else { "s_mov_b32" };
        for _ in 0..16 {
            let Some(&(b, i)) = self.defs.get(&k.0) else { break };
            if self.p.wave64 && self.defs.get(&k.1) != Some(&(b, i)) {
                break;
            }
            let inst = &self.p.blocks[b].insts[i];
            if inst.name() != mov {
                break;
            }
            let Fields::Sop { dst: Some(Operand::Scalar { code: d, .. }), src, .. } = &inst.fields
            else {
                break;
            };
            if inst.write(Reg::S(*d)) != Some(k.0)
                || (self.p.wave64 && inst.write(Reg::S(*d + 1)) != Some(k.1))
            {
                break;
            }
            let [Operand::Scalar { code, .. }] = src.as_slice() else { break };
            if *code == NULL {
                break;
            }
            let Some(next) = self.key(|r| inst.read(r), *code) else { break };
            k = next;
        }
        k
    }

    /// Whether `lane_v` equals the hardware lane index `0..(wave_size - 1)` in every lane of `e_prev`.
    fn is_lane_id_on(&self, lane_v: Value, e_prev: (Value, Value)) -> bool {
        let is_mbcnt_lo = |v: Value| -> Option<(Value, Value)> {
            let &(b, i) = self.defs.get(&v)?;
            let inst = &self.p.blocks[b].insts[i];
            if inst.name() != "v_mbcnt_lo_u32_b32" {
                return None;
            }
            let Fields::Valu(f) = &inst.fields else { return None };
            if f.neg != 0 || f.abs != 0 || f.opsel != 0 || f.sdwa.is_some() || f.dpp.is_some() {
                return None;
            }
            let [s0, s1] = f.src.as_slice() else { return None };
            (Self::half_const(s0) == Some(u32::MAX) && Self::half_const(s1) == Some(0))
                .then(|| self.key(|r| inst.read(r), EXEC))
                .flatten()
        };
        if !self.p.wave64 {
            return is_mbcnt_lo(lane_v).is_some_and(|e| self.mask_subset(e_prev, e, 0));
        }
        let Some(&(b, i)) = self.defs.get(&lane_v) else { return false };
        let inst = &self.p.blocks[b].insts[i];
        if inst.name() != "v_mbcnt_hi_u32_b32" {
            return false;
        }
        let Fields::Valu(f) = &inst.fields else { return false };
        if f.neg != 0 || f.abs != 0 || f.opsel != 0 || f.sdwa.is_some() || f.dpp.is_some() {
            return false;
        }
        let [s0, Operand::Vector { reg, dwords: 1 }] = f.src.as_slice() else { return false };
        if Self::half_const(s0) != Some(u32::MAX) {
            return false;
        }
        let Some(e_hi) = self.key(|r| inst.read(r), EXEC) else { return false };
        let Some(lo_v) = inst.read(Reg::V(*reg)) else { return false };
        let Some(e_lo) = is_mbcnt_lo(lo_v) else { return false };
        self.mask_subset(e_prev, e_hi, 0) && self.mask_subset(e_prev, e_lo, 0)
    }

    /// Mask operand `M` when `idx_v` (through `s_mov_b32`) is `s_ff1_i32_b{32,64}(M)`.
    fn ff1_source_mask(&self, mut idx_v: Value) -> Option<(Value, Value)> {
        let ff1 = if self.p.wave64 { "s_ff1_i32_b64" } else { "s_ff1_i32_b32" };
        for _ in 0..16 {
            let &(b, i) = self.defs.get(&idx_v)?;
            let inst = &self.p.blocks[b].insts[i];
            let Fields::Sop { src, .. } = &inst.fields else { return None };
            match (inst.name(), src.as_slice()) {
                ("s_mov_b32", [Operand::Scalar { code, .. }]) if *code != NULL => {
                    idx_v = inst.read(Reg::S(*code))?;
                }
                (n, [Operand::Scalar { code, .. }]) if n == ff1 && *code != NULL => {
                    return self.key(|r| inst.read(r), *code);
                }
                _ => return None,
            }
        }
        None
    }

    /// Proves `entry_exec ⊆ k` (so `k != 0` on every launched wave).
    fn mask_covers_entry(&self, k: (Value, Value), entry_exec: (Value, Value), depth: u8) -> bool {
        if depth > 8 {
            return false;
        }
        let k = self.unwrap_mask_copy(k);
        if k == entry_exec {
            return true;
        }
        let Some(&(b, i)) = self.defs.get(&k.0) else { return false };
        if self.p.wave64 && self.defs.get(&k.1) != Some(&(b, i)) {
            return false;
        }
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Sop { dst: Some(Operand::Scalar { code: d, .. }), src, .. } = &inst.fields
        else {
            return false;
        };
        if inst.write(Reg::S(*d)) != Some(k.0)
            || (self.p.wave64 && inst.write(Reg::S(*d + 1)) != Some(k.1))
        {
            return false;
        }
        let wqm = if self.p.wave64 { "s_wqm_b64" } else { "s_wqm_b32" };
        let and = if self.p.wave64 { "s_and_b64" } else { "s_and_b32" };
        let or = if self.p.wave64 { "s_or_b64" } else { "s_or_b32" };
        match (inst.name(), src.as_slice()) {
            (n, [Operand::Scalar { code, .. }]) if n == wqm && *code != NULL => {
                self.key(|r| inst.read(r), *code)
                    .is_some_and(|x| self.mask_covers_entry(x, entry_exec, depth + 1))
            }
            (n, [Operand::Scalar { code: a, .. }, Operand::Scalar { code: c, .. }])
                if n == and && *a != NULL && *c != NULL =>
            {
                let Some(ka) = self.key(|r| inst.read(r), *a) else { return false };
                let Some(kc) = self.key(|r| inst.read(r), *c) else { return false };
                self.mask_covers_entry(ka, entry_exec, depth + 1)
                    && self.mask_covers_entry(kc, entry_exec, depth + 1)
            }
            (n, [Operand::Scalar { code: a, .. }, Operand::Scalar { code: c, .. }])
                if n == or && *a != NULL && *c != NULL =>
            {
                let Some(ka) = self.key(|r| inst.read(r), *a) else { return false };
                let Some(kc) = self.key(|r| inst.read(r), *c) else { return false };
                self.mask_covers_entry(ka, entry_exec, depth + 1)
                    || self.mask_covers_entry(kc, entry_exec, depth + 1)
            }
            _ => false,
        }
    }

    /// Proves every set bit of `sub` is set in `sup` (`sub ⊆ sup`).
    fn mask_subset(&self, sub: (Value, Value), sup: (Value, Value), depth: u8) -> bool {
        if depth > 8 {
            return false;
        }
        let sub = self.unwrap_mask_copy(sub);
        let sup = self.unwrap_mask_copy(sup);
        if sub == sup {
            return true;
        }
        let and = if self.p.wave64 { "s_and_b64" } else { "s_and_b32" };
        let wqm = if self.p.wave64 { "s_wqm_b64" } else { "s_wqm_b32" };
        if let Some(&(b, i)) = self.defs.get(&sub.0)
            && (!self.p.wave64 || self.defs.get(&sub.1) == Some(&(b, i)))
        {
            let inst = &self.p.blocks[b].insts[i];
            if inst.name() == and
                && let Fields::Sop {
                    dst: Some(Operand::Scalar { code: d, .. }),
                    src,
                    ..
                } = &inst.fields
                && let [Operand::Scalar { code: a, .. }, Operand::Scalar { code: c, .. }] =
                    src.as_slice()
                && *a != NULL
                && *c != NULL
                && inst.write(Reg::S(*d)) == Some(sub.0)
                && (!self.p.wave64 || inst.write(Reg::S(*d + 1)) == Some(sub.1))
            {
                if self
                    .key(|r| inst.read(r), *a)
                    .is_some_and(|ka| self.mask_subset(ka, sup, depth + 1))
                {
                    return true;
                }
                if self
                    .key(|r| inst.read(r), *c)
                    .is_some_and(|kc| self.mask_subset(kc, sup, depth + 1))
                {
                    return true;
                }
            }
        }
        if let Some(&(b, i)) = self.defs.get(&sup.0)
            && (!self.p.wave64 || self.defs.get(&sup.1) == Some(&(b, i)))
        {
            let inst = &self.p.blocks[b].insts[i];
            if inst.name() == wqm
                && let Fields::Sop {
                    dst: Some(Operand::Scalar { code: d, .. }),
                    src,
                    ..
                } = &inst.fields
                && let [Operand::Scalar { code: a, .. }] = src.as_slice()
                && *a != NULL
                && inst.write(Reg::S(*d)) == Some(sup.0)
                && (!self.p.wave64 || inst.write(Reg::S(*d + 1)) == Some(sup.1))
                && self
                    .key(|r| inst.read(r), *a)
                    .is_some_and(|ka| self.mask_subset(sub, ka, depth + 1))
            {
                return true;
            }
        }
        false
    }

    /// The per-lane condition under which a block's closing branch is taken.
    fn branch(&mut self, inst: &Inst) -> Bool {
        let exec = self.exec(inst);
        match inst.name() {
            "s_cbranch_execz" => {
                if self.nonzero_const_exec(inst) {
                    Bool::FALSE
                } else {
                    self.b.not(exec)
                }
            }
            "s_cbranch_execnz" => {
                if self.nonzero_const_exec(inst) {
                    Bool::TRUE
                } else {
                    exec
                }
            }
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc = match self.key(|r| inst.read(r), VCC) {
                    Some(k) => self.mask(k).0,
                    None => Bool::FALSE,
                };
                let any = self.b.and(vcc, exec);
                if n.ends_with("nz") {
                    any
                } else {
                    self.b.not(any)
                }
            }
            n => {
                let Some(scc) = inst.read(Reg::Scc) else {
                    return Bool::FALSE;
                };
                let set = match self.scc_lane.get(&scc) {
                    Some(&m) if !self.lockstep => m,
                    _ if self.lockstep
                        && let Some(c) = self.nonzero_first_lane_cmp_scc(scc) =>
                    {
                        if c { Bool::TRUE } else { Bool::FALSE }
                    }
                    _ => {
                        let born = self.born(scc);
                        self.b.atom(Atom::Uniform(scc), born)
                    }
                };
                if n == "s_cbranch_scc1" {
                    set
                } else {
                    self.b.not(set)
                }
            }
        }
    }

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    fn paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        let n = self.p.blocks.len();
        let mut cond = vec![Bool::FALSE; n];
        if let Some(&entry) = self.order.first() {
            cond[entry] = Bool::TRUE;
        }
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for i in 1..self.order.len() {
                let s = self.order[i];
                let mut c = Bool::FALSE;
                for k in 0..self.incoming[s].len() {
                    let (q, taken) = self.incoming[s][k];
                    let mut e = self.edge(cond[q], q, taken);
                    if i <= self.index[q] {
                        e = self.b.forget(e, i, &mut Map::default());
                    }
                    c = self.b.or(c, e);
                }
                if c != cond[s] {
                    cond[s] = c;
                    changed = true;
                }
            }
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if !changed {
                return Ok(cond);
            }
        }
        Err(ShaderError::Isa {
            offset: 0,
            reason: "lane conditions do not settle",
        })
    }
}

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// `ir::build` splits irreducible loops; checked again because everything
/// here assumes a reducible graph.
fn check_reducible(p: &Program, order: &[usize], index: &[usize]) -> Result<(), ShaderError> {
    match crate::ir::irreducible_edge(&p.blocks, order, index) {
        Some((from, _)) => Err(ShaderError::Unsupported {
            offset: p.blocks[from].offset,
            what: "irreducible control flow",
        }),
        None => Ok(()),
    }
}

/// What `v`, which `inst` writes, is a copy of: the SGPR an `s_mov` moves (each dword of a pair
/// on its own), or what a swap's last XOR gives back ([`xored_back`]). `def` gives a value's
/// instruction.
pub(crate) fn copied<'a>(
    inst: &Inst,
    v: Value,
    def: impl Fn(Value) -> Option<&'a Inst>,
) -> Option<Value> {
    let half = inst.writes.iter().position(|&(_, x)| x == v)? as u8;
    match (inst.name(), &inst.fields) {
        ("s_mov_b32" | "s_mov_b64", Fields::Sop { src, .. }) => match src.as_slice() {
            [Operand::Scalar { code, .. }] if *code != NULL => inst.read(Reg::S(code + half)),
            _ => None,
        },
        _ => xored_back(inst, half, def),
    }
}

/// The value dword `half` of `s_xor` `inst` equals when one operand is itself an XOR (of the
/// same width) of the other and that value: the last XOR of a swap by three, as the console
/// compiler swaps two SGPRs. `def` gives a value's instruction.
pub(crate) fn xored_back<'a>(
    inst: &Inst,
    half: u8,
    def: impl Fn(Value) -> Option<&'a Inst>,
) -> Option<Value> {
    let name = inst.name();
    if !matches!(name, "s_xor_b32" | "s_xor_b64") {
        return None;
    }
    let pair = |i: &Inst, k: u8| -> Option<(Value, Value)> {
        let Fields::Sop { src, .. } = &i.fields else { return None };
        let [Operand::Scalar { code: a, .. }, Operand::Scalar { code: b, .. }] = src[..] else {
            return None;
        };
        Some((i.read(Reg::S(a + k))?, i.read(Reg::S(b + k))?))
    };
    let (x, y) = pair(inst, half)?;
    let other = |v: Value, u: Value| {
        let i = def(v).filter(|i| i.name() == name)?;
        let k = i.writes.iter().position(|w| w.1 == v)? as u8;
        let (a, b) = pair(i, k)?;
        (b == u).then_some(a).or((a == u).then_some(b))
    };
    other(x, y).or_else(|| other(y, x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn build(words: &[u32], wave64: bool) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ir::build(&code, wave64, 256).unwrap()
    }

    fn guarded(s: &Structured) -> usize {
        s.guards.iter().flatten().filter(|g| g.is_some()).count()
    }

    /// A swap's last XOR giving back a register joined at a loop header: 0 from before the loop
    /// (data, the only edge `join` judges by) and, on the back edge, the compare the swap left in
    /// it. The copy (`s12`) is that mask from the second trip on, read as one by EXEC, so lockstep
    /// keeps counting it a mask (`Lanes::loop_judged`) where a copy of data is data.
    #[test]
    fn a_swap_copy_of_a_loop_join_stays_a_mask_in_lockstep() {
        let p = build(
            &[
                0xBE8A_0380, // s_mov_b32 s10, 0
                0xBE8E_0380, // s_mov_b32 s14, 0
                0xD4C4_000C,
                0x0002_0090, // LOOP: v_cmp_gt_u32 s12, 16, v0
                0x890A_0C0A, // s_xor_b32 s10, s10, s12
                0x890C_0C0A, // s_xor_b32 s12, s10, s12 (s12: the join of s10)
                0x890A_0C0A, // s_xor_b32 s10, s10, s12 (s10: the compare, round the back edge)
                0x800E_810E, // s_add_u32 s14, s14, 1
                0xBF0A_840E, // s_cmp_lt_u32 s14, 4
                0xBF85_FFF8, // s_cbranch_scc1 LOOP
                0xBE90_3C0C, // s_and_saveexec_b32 s16, s12
                0x7E02_0281, // v_mov_b32 v1, 1
                S_ENDPGM,
            ],
            false,
        );
        let copy = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.machine.offset == 20)
            .and_then(|i| i.write(Reg::S(12)))
            .unwrap();
        assert!(p.blocks.iter().any(|b| b.phis.iter().any(|f| f.reg == Reg::S(10))));
        for s in [structure(&p).unwrap(), lockstep_swaps(&p).unwrap()] {
            assert!(s.masks.contains_key(&copy), "lockstep {}", s.lockstep);
        }
    }

    /// A 32-lane program's `s_mov_b64` moves each dword as its own register: the low dword of
    /// the copy is the compare's own mask (`Lanes::pair_dword`, #12). The bitwise 64-bit ops are
    /// not read so: their SCC is of both dwords, which a mask of one does not give, so
    /// `s_not_b64`'s low dword stays the opaque number it was.
    #[test]
    fn a_32_lane_move_of_two_registers_copies_each_dword_and_bitwise_ops_stay_opaque() {
        let p = build(
            &[
                0xD4C1_0004, 0x0002_0085, // v_cmp_lt_u32_e64 s4, 5, v0
                0xBE85_0381, // s_mov_b32 s5, 1
                0xBE86_0404, // s_mov_b64 s[6:7], s[4:5]
                0xBE88_0804, // s_not_b64 s[8:9], s[4:5]
                0xBE8A_3C06, // s_and_saveexec_b32 s10, s6
                0xBE8B_3C08, // s_and_saveexec_b32 s11, s8
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            false,
        );
        let written = |offset: usize, reg: u8| {
            p.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|i| i.machine.offset == offset)
                .and_then(|i| i.write(Reg::S(reg)))
                .unwrap()
        };
        let (cmp, copy, not) = (written(0, 4), written(12, 6), written(16, 8));
        let s = structure(&p).unwrap();
        assert_eq!(s.masks.get(&copy), s.masks.get(&cmp));
        assert!(s.masks.contains_key(&cmp));
        let m = s.masks.get(&not).or(s.other.get(&not)).copied().expect("s8 read as a mask");
        assert!(s.bools.support(m).iter().any(|a| matches!(a, Atom::Opaque(_))), "{:?}", s.bools.support(m));
    }

    /// A compare swapped as a pair (`s_xor_b64`, which `sop` does not follow in a 32-lane
    /// program) and then by three `s_xor_b32` with data: no operand of the last XOR is a mask the
    /// pass recorded, yet it is a copy of the compare, so lockstep takes it for that mask and,
    /// within EXEC as the compare is, marks it active (its number a ballot, not worked out through
    /// XORs with the data, a descriptor dword with no host value in `c2d8053b05ea9ff9`).
    #[test]
    fn a_swap_copy_of_a_mask_through_data_is_that_mask_in_lockstep() {
        let p = build(
            &[
                0xBE94_0381, // s_mov_b32 s20, 1
                0xBE95_0382, // s_mov_b32 s21, 2
                0xBE9E_0383, // s_mov_b32 s30, 3
                0xD4C4_000C,
                0x0002_0090, // v_cmp_gt_u32 s12, 16, v0
                0x8994_0C14, // s_xor_b64 s[20:21], s[20:21], s[12:13]
                0x898C_0C14, // s_xor_b64 s[12:13], s[20:21], s[12:13]
                0x8994_0C14, // s_xor_b64 s[20:21], s[20:21], s[12:13] (s20: the compare)
                0x891E_141E, // s_xor_b32 s30, s30, s20
                0x8914_141E, // s_xor_b32 s20, s30, s20
                0x891E_141E, // s_xor_b32 s30, s30, s20 (s30: the compare)
                0xBE90_3C1E, // s_and_saveexec_b32 s16, s30
                0x7E02_0281, // v_mov_b32 v1, 1
                S_ENDPGM,
            ],
            false,
        );
        let at = |offset: usize, r: Reg| {
            let mut insts = p.blocks.iter().flat_map(|b| &b.insts);
            insts.find(|i| i.machine.offset == offset).and_then(|i| i.write(r)).unwrap()
        };
        let (cmp, copy) = (at(12, Reg::S(12)), at(40, Reg::S(30)));
        let s = lockstep_swaps(&p).unwrap();
        assert_eq!(s.masks.get(&copy), s.masks.get(&cmp));
        assert!(s.active.contains(&copy));
        // The plain lockstep form, which the translation tries first, judges it as before: what
        // translated before keeps its output (#221's review).
        assert!(!lockstep(&p).unwrap().active.contains(&copy));
    }

    #[test]
    fn divergent_if_becomes_a_lane_branch() {
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE80_3C6A, // s_and_saveexec_b32 s0, vcc_lo
                0xBF88_0001, // s_cbranch_execz -> 16
                0x7E02_0280, // v_mov_b32 v1, 0
                0x887E_007E, // 16: s_or_b32 exec_lo, exec_lo, s0
                0x7E04_0280, // v_mov_b32 v2, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch {
            when,
            taken: 2,
            not_taken: 1,
        } = s.exits[0]
        else {
            panic!("{:?}", s.exits)
        };
        // Skipped exactly where the compare fails.
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
    }

    /// `s_pack_{ll,lh,hh}_b32_b16` of a literal and an inline constant fold to the halves the ISA
    /// packs (D = S1's chosen half above S0's), the constants #134 made a wave64 mask of (#146).
    #[test]
    fn packs_of_two_constants_fold_to_their_halves() {
        let p = build(
            &[
                0x9900_F2FF, // s_pack_ll_b32_b16 s0, 0x12345678, 1.0
                0x1234_5678,
                0x9981_F2FF, // s_pack_lh_b32_b16 s1, 0x12345678, 1.0
                0x1234_5678,
                0x9A02_F2FF, // s_pack_hh_b32_b16 s2, 0x12345678, 1.0
                0x1234_5678,
                S_ENDPGM,
            ],
            false,
        );
        let l = Lanes::new(&p, false).unwrap();
        let insts = &p.blocks[0].insts;
        let folded: Vec<_> = (0..3).map(|i| l.const32(insts[i].write(Reg::S(i as u8)).unwrap())).collect();
        // 1.0 is 0x3f800000: its low half is 0.
        assert_eq!(folded, [Some(0x0000_5678), Some(0x3F80_5678), Some(0x3F80_1234)]);
    }

    #[test]
    fn a_mask_spilled_to_a_vgpr_lane_comes_back_as_itself() {
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE80_036A, // s_mov_b32 s0, vcc_lo
                0xD761_0001,
                0x0001_0600, // v_writelane_b32 v1, s0, 3
                0xD760_0005,
                0x0001_0701, // v_readlane_b32 s5, v1, 3
                0xBE86_3C05, // s_and_saveexec_b32 s6, s5
                0xBF88_0001, // s_cbranch_execz -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let insts = &p.blocks[0].insts;
        let saved = insts[1].write(Reg::S(0)).unwrap();
        let restored = insts[3].write(Reg::S(5)).unwrap();
        assert_eq!(s.restored.get(&restored), Some(&saved));
        // Skipped exactly where the compare fails, as without the spill.
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits)
        };
        let cmp = insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );
    }

    #[test]
    fn data_loaded_where_a_mask_was_is_no_mask() {
        // s1 holds a mask on one path and a loaded value on the other; the
        // bit test after the join is data (wave32: `_b32` operations would
        // otherwise read as mask operations).
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE81_036A, // s_mov_b32 s1, vcc_lo
                0xBF06_8004, // s_cmp_eq_u32 s4, 0
                0xBF85_0002, // s_cbranch_scc1 -> join
                0xF400_0041,
                0xFA00_0000, // s_load_dword s1, s[2:3], 0
                0x8702_FF01,
                0x0010_0000, // join: s_and_b32 s2, s1, 0x100000
                0xBF06_8002, // s_cmp_eq_u32 s2, 0
                0xBF85_0001, // s_cbranch_scc1 -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let join = p
            .blocks
            .iter()
            .position(|b| b.insts.iter().any(|i| i.name() == "s_and_b32"))
            .unwrap();
        let LaneExit::Branch { when, .. } = s.exits[join] else {
            panic!("{:?}", s.exits)
        };
        let scc = p.blocks[join].insts[1].write(Reg::Scc).unwrap();
        assert_eq!(s.bools.support(when), vec![Atom::Uniform(scc)]);
    }

    #[test]
    fn exec_narrowed_without_a_branch_leaves_a_guard() {
        let p = build(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert_eq!(s.guards[0][0], None, "the compare runs in every lane");
        let g = s.guards[0][1].expect("guard");
        assert!(matches!(s.bools.support(g)[..], [Atom::Lane(_)]));
    }

    #[test]
    fn exec_on_entry_is_a_lane_mask_under_thread_counts() {
        let mut p = build(
            &[
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        assert_eq!(structure(&p).unwrap().guards[0][0], None, "every lane is on");
        // A dispatch of thread counts launches some of the lanes: the move is
        // guarded by the entry EXEC's own bit.
        p.thread_counts = true;
        let s = structure(&p).unwrap();
        let exec = p.inputs.iter().find(|i| i.0 == Reg::S(EXEC)).unwrap().1;
        let g = s.guards[0][0].expect("guard");
        assert_eq!(s.bools.node(g), Some((Atom::Lane(exec), Bool::FALSE, Bool::TRUE)));
    }

    #[test]
    fn guards_follow_exec_and_block_reachability() {
        let p = build(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E02_0280, // v_mov_b32 v1, 0
                0x7E04_0280, // v_mov_b32 v2, 0
                0xBF88_0005, // s_cbranch_execz -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                0x7DA4_0880, // v_cmpx_eq_u32 exec, 0, v4
                0x7E06_0280, // v_mov_b32 v3, 0
                0xBE82_0480, // s_mov_b64 s[2:3], 0
                0x7E0A_0280, // v_mov_b32 v5, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let lane = |block: usize, i: usize| {
            Atom::Lane(p.blocks[block].insts[i].write(Reg::S(EXEC)).unwrap())
        };
        let a = s.guards[0][1].unwrap();
        let b = s.guards[1][2].unwrap();
        assert_eq!(s.bools.node(a), Some((lane(0, 0), Bool::FALSE, Bool::TRUE)));
        assert_eq!(s.guards[0], [None, Some(a), Some(a), None]);
        // The fallthrough already implies the first compare. Only the second
        // compare needs testing, and the scalar move never needs a guard.
        assert_eq!(s.bools.node(b), Some((lane(1, 1), Bool::FALSE, Bool::TRUE)));
        assert_eq!(s.guards[1], [None, None, Some(b), None, Some(b)]);
    }

    #[test]
    fn divergent_loop_exits_per_lane() {
        let p = build(
            &[
                0xBE82_0480, // s_mov_b64 s[2:3], 0
                0x4A00_0081, // 4: v_add_nc_u32 v0, 1, v0
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
                0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
                0xBF89_FFFB, // s_cbranch_execnz -> 4
                0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
        let LaneExit::Branch {
            when,
            taken: 1,
            not_taken: 2,
        } = s.exits[1]
        else {
            panic!("{:?}", s.exits)
        };
        // Back while the lane's compare fails.
        assert!(matches!(
            s.bools.node(when),
            Some((Atom::Lane(_), Bool::TRUE, Bool::FALSE))
        ));
    }

    #[test]
    fn scalar_branches_stay_uniform() {
        let p = build(
            &[
                0xBF06_0100, // s_cmp_eq_u32 s0, s1
                0xBF85_0001, // s_cbranch_scc1 -> 12
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,    // 12
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!()
        };
        assert!(matches!(s.bools.support(when)[..], [Atom::Uniform(_)]));
        assert_eq!(guarded(&s), 0);
    }

    #[test]
    fn irreducible_loops_are_split() {
        let p = build(
            &[
                0xBF06_0100, // s_cmp_eq_u32 s0, s1
                0xBF85_0001, // s_cbranch_scc1 -> 12, into the loop's middle
                0x8002_8102, // 8: s_add_u32 s2, s2, 1
                0xBF84_FFFE, // 12: s_cbranch_scc0 -> 8
                S_ENDPGM,
            ],
            false,
        );
        // The loop keeps 12 as its header; the entry into 8 gets a copy of it.
        let copy = &p.blocks[4];
        assert_eq!((copy.offset, copy.exit), (8, ir::Exit::Jump(2)));
        assert_eq!(p.blocks[0].exit.successors(), [2, 4]);
        assert_eq!(p.blocks[1].preds, [2]);
        assert!(structure(&p).is_ok());
    }

    fn has_any_opaque(s: &Structured) -> bool {
        let exit_conds = s.exits.iter().filter_map(|e| match *e {
            LaneExit::Branch { when, .. } => Some(when),
            _ => None,
        });
        let guard_conds = s.guards.iter().flatten().flatten().copied();
        let discard_conds = s.discards.values().copied();
        exit_conds
            .chain(guard_conds)
            .chain(discard_conds)
            .any(|b| {
                s.bools
                    .support(b)
                    .iter()
                    .any(|a| matches!(a, Atom::Opaque(_) | Atom::Split(_)))
            })
    }

    #[test]
    fn s_cmov_selects_between_lane_masks_without_opaque() {
        // Wave64: s_cmov_b64 s[4:5], vcc (over 0), then branch on it.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE84_0480, // s_mov_b64 s[4:5], 0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBE84_066A, // s_cmov_b64 s[4:5], vcc
                0xBE86_2404, // s_and_saveexec_b64 s[6:7], s[4:5]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        let scc = p.blocks[0].insts[2].write(Reg::Scc).unwrap();
        assert_eq!(
            s.bools.support(when),
            vec![Atom::Lane(cmp), Atom::Uniform(scc)]
        );
        assert_eq!(guarded(&s), 0);

        // Wave64: s_cmov_b64 s[4:5], 0 where old dst holds a mask.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE84_046A, // s_mov_b64 s[4:5], vcc
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBE84_0680, // s_cmov_b64 s[4:5], 0
                0xBE86_2404, // s_and_saveexec_b64 s[6:7], s[4:5]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let cmov_dst = p.blocks[0].insts[3].write(Reg::S(4)).unwrap();
        assert!(s.masks.contains_key(&cmov_dst));
        assert!(s.active.contains(&cmov_dst));

        // Wave64: s_cmov_b64 exec, vcc writes EXEC directly.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBEFE_066A, // s_cmov_b64 exec, vcc
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let g = s.guards[0][3].expect("guarded by s_cmov_b64 exec");
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        let scc = p.blocks[0].insts[1].write(Reg::Scc).unwrap();
        assert_eq!(
            s.bools.support(g),
            vec![Atom::Lane(cmp), Atom::Uniform(scc)]
        );

        // Wave32: s_cmov_b32 and s_cmovk_i32.
        for words in [
            vec![
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc_lo, 0, v0
                0xBE84_0380, // s_mov_b32 s4, 0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBE84_056A, // s_cmov_b32 s4, vcc_lo
                0xBE86_3C04, // s_and_saveexec_b32 s6, s4
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            vec![
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc_lo, 0, v0
                0xBE84_036A, // s_mov_b32 s4, vcc_lo
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xB104_0000, // s_cmovk_i32 s4, 0
                0xBE86_3C04, // s_and_saveexec_b32 s6, s4
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
        ] {
            let p = build(&words, false);
            let s = structure(&p).unwrap();
            assert!(!has_any_opaque(&s));
            assert_eq!(guarded(&s), 0);
        }
    }

    #[test]
    fn split_32bit_moves_and_constants_resolve_wave64_masks() {
        // Save/restore EXEC with split s_mov_b32 pairs across a divergent branch.
        let p = build(
            &[
                0xBE94_037E, // s_mov_b32 s20, exec_lo
                0xBE95_037F, // s_mov_b32 s21, exec_hi
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                0xBEFE_0314, // s_mov_b32 exec_lo, s20
                0xBEFF_0315, // s_mov_b32 exec_hi, s21
                0x7E04_0282, // v_mov_b32_e32 v2, 2
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
        let restored_exec_lo = p.blocks[2].insts[0].write(Reg::S(EXEC)).unwrap();
        assert!(s.masks.contains_key(&restored_exec_lo));
        assert!(s.active.contains(&restored_exec_lo));

        // Split s_mov_b32 of vcc_lo/vcc_hi used by s_and_saveexec_b64.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE94_036A, // s_mov_b32 s20, vcc_lo
                0xBE95_036B, // s_mov_b32 s21, vcc_hi
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );

        // Split 32-bit zero and all-ones constants.
        for (lo_w, hi_w, expect) in [
            (0xBE94_0380, 0xBE95_0380, Bool::TRUE),  // 0, 0 -> execz always taken
            (0xBE94_03C1, 0xBE95_03C1, Bool::FALSE), // -1, -1 -> execz never taken
        ] {
            let p = build(
                &[
                    lo_w,
                    hi_w,
                    0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                    0xBF88_0001, // s_cbranch_execz 1
                    0x7E02_0281, // v_mov_b32_e32 v1, 1
                    S_ENDPGM,
                ],
                true,
            );
            let s = structure(&p).unwrap();
            assert!(!has_any_opaque(&s));
            let LaneExit::Branch { when, .. } = s.exits[0] else {
                panic!("{:?}", s.exits);
            };
            assert_eq!(when, expect);
        }

        // Split 32-bit asymmetric constant (0, -1) -> Atom::Constant, not Atom::Opaque.
        let p = build(
            &[
                0xBE94_0380, // s_mov_b32 s20, 0
                0xBE95_03C1, // s_mov_b32 s21, -1
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        assert_eq!(
            s.bools.support(when),
            vec![Atom::Constant(0xFFFF_FFFF_0000_0000)]
        );
    }

    #[test]
    fn single_half_not_resolves_wave64_mask() {
        // Flipping only `vcc_hi` (or only `vcc_lo`) via `s_not_b32` inactivates the other half's
        // sense via `Atom::Constant` without producing `Atom::Split` / `Atom::Opaque`.
        for (flip_w, half_const) in [
            (0xBEEB_076B, 0xFFFF_FFFF_0000_0000u64), // s_not_b32 vcc_hi, vcc_hi
            (0xBEEA_076A, 0x0000_0000_FFFF_FFFFu64), // s_not_b32 vcc_lo, vcc_lo
        ] {
            let p = build(
                &[
                    0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                    0xBE88_047E, // s_mov_b64 s[8:9], exec
                    flip_w,
                    0x8AFE_6A08, // s_andn2_b64 exec, s[8:9], vcc
                    0xBF88_0001, // s_cbranch_execz 1
                    0x7E02_0281, // v_mov_b32_e32 v1, 1
                    S_ENDPGM,
                ],
                true,
            );
            let s = structure(&p).unwrap();
            assert!(!has_any_opaque(&s));
            let LaneExit::Branch { when, .. } = s.exits[0] else {
                panic!("{:?}", s.exits);
            };
            let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
            let sup = s.bools.support(when);
            assert_eq!(sup, vec![Atom::Lane(cmp), Atom::Constant(half_const)]);
            // `exec = s[8:9] & ~(cmp ^ half_const)`: taken (`execz`) iff `cmp ^ half_const`.
            for (c, h) in [(false, false), (false, true), (true, false), (true, true)] {
                let want_taken = c ^ h;
                assert_eq!(
                    s.bools.decides(&[(when, true)], Atom::Lane(cmp)),
                    None
                );
                let sat_taken = s.bools.meet(&[
                    (when, true),
                    (s.bools.atom_bool(Atom::Lane(cmp)).unwrap(), c),
                    (s.bools.atom_bool(Atom::Constant(half_const)).unwrap(), h),
                ]);
                assert_eq!(sat_taken, want_taken, "c={c} h={h}");
            }
        }

        // Flipping an untracked/opaque half must NOT fabricate a non-opaque mask.
        let p = build(
            &[
                0xBE95_0705, // s_not_b32 s21, s5 (input s[4:5] is opaque)
                0xBE94_0304, // s_mov_b32 s20, s4
                0x8AFE_147E, // s_andn2_b64 exec, exec, s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(has_any_opaque(&s));
    }

    #[test]
    fn split_32bit_bitwise_cselect_and_cmov_resolve_wave64_masks() {
        // Matching 32-bit binary bitwise ops on wave64 mask halves.
        for (op_lo, op_hi) in [
            (0x8714_086A, 0x8715_096B), // s_and_b32
            (0x8814_086A, 0x8815_096B), // s_or_b32
            (0x8A14_086A, 0x8A15_096B), // s_andn2_b32
            (0x8914_086A, 0x8915_096B), // s_xor_b32
        ] {
            let p = build(
                &[
                    0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                    0xD4C4_0008,
                    0x0002_0085, // v_cmp_gt_u32_e64 s[8:9], 5, v0
                    op_lo,
                    op_hi,
                    0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                    0xBF88_0001, // s_cbranch_execz 1
                    0x7E02_0281, // v_mov_b32_e32 v1, 1
                    S_ENDPGM,
                ],
                true,
            );
            let s = structure(&p).unwrap();
            assert!(!has_any_opaque(&s), "op {op_lo:#x}/{op_hi:#x}");
            assert_eq!(guarded(&s), 0);
        }

        // Split s_not_b32 + s_or_b32 non-zero test into s_cbranch_scc0.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE94_076A, // s_not_b32 s20, vcc_lo
                0xBE95_076B, // s_not_b32 s21, vcc_hi
                0x8818_1514, // s_or_b32 s24, s20, s21
                0xBF84_0001, // s_cbranch_scc0 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        // s_or_b32 sets SCC iff ~vcc != 0; s_cbranch_scc0 taken iff vcc holds.
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::FALSE, Bool::TRUE))
        );

        // Split s_cselect_b32 with matching SCC.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xD4C4_0008,
                0x0002_0085, // v_cmp_gt_u32_e64 s[8:9], 5, v0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0x8514_086A, // s_cselect_b32 s20, vcc_lo, s8
                0x8515_096B, // s_cselect_b32 s21, vcc_hi, s9
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(guarded(&s), 0);

        // Split s_cmov_b32 with matching SCC over split 0.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE84_0380, // s_mov_b32 s4, 0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBE84_056A, // s_cmov_b32 s4, vcc_lo
                0xBE85_056B, // s_cmov_b32 s5, vcc_hi
                0xBE86_2404, // s_and_saveexec_b64 s[6:7], s[4:5]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(guarded(&s), 0);
    }

    /// A loop whose lanes leave one at a time (the lanes done taken out of the lanes left with
    /// `s_andn2`, back while some are left), then a null export: every lane reaches the export.
    /// Taken for a discard, each lane was discarded as it finished and, kept on as a helper by the
    /// host's discard, ran on round the loop to its iteration limit (a light-proxy draw of
    /// 16384 passes a pixel: the GPU hang at the first world frame).
    #[test]
    fn a_loop_left_lane_by_lane_before_a_null_export_is_no_discard() {
        let p = build(
            &[
                0x7E0C_0280, // v_mov_b32 v6, 0
                0xBE88_047E, // s_mov_b64 s[8:9], exec (lanes left)
                0xBF82_0002, // s_branch BODY
                0x87FE_0802, // BACK: s_and_b64 exec, s[2:3], s[8:9]
                0x7E0C_0335, // v_mov_b32 v6, v53
                0x4A6A_0C81, // BODY: v_add_nc_u32 v53, 1, v6
                0xBE82_047E, // s_mov_b64 s[2:3], exec
                0x7DA8_0135, // v_cmpx_gt_u32 v53, v0 (EXEC: the lanes done)
                0x8A88_7E08, // s_andn2_b64 s[8:9], s[8:9], exec
                0xBF85_FFF9, // s_cbranch_scc1 BACK
                0xF800_1890,
                0x0000_0000, // exp null off, off, off, off done vm
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(s.discards.is_empty(), "{:?}", s.discards);
    }

    #[test]
    fn pixel_wqm_discard_and_saveexec_patterns_resolve_cleanly() {
        // WQM + s_andn2_b64 s_live, s_live, vcc; s_cbranch_scc0 .kill_exit
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0xBEFE_0A7E, // s_wqm_b64 exec, exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0x8A84_6A04, // s_andn2_b64 s[4:5], s[4:5], vcc
                0xBF84_0003, // s_cbranch_scc0 -> kill_exit (skip 3 words)
                0xBE86_2404, // s_and_saveexec_b64 s[6:7], s[4:5]
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
                0xF800_0890,
                0x0000_0000, // kill_exit: exp null off, off, off, off done
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(s.discards.len(), 1);
        let cmp = p.blocks[0].insts[2].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(s.discards[&(0, 3)]),
            Some((Atom::Lane(cmp), Bool::FALSE, Bool::TRUE))
        );
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::FALSE,
                ..
            }
        ));

        // WQM + s_andn2_b64 s_live, s_live, exec; s_wqm_b64 exec, s_live; s_cbranch_execz .kill_exit
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0xBEFE_0A7E, // s_wqm_b64 exec, exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
                0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec
                0xBEFE_0A04, // s_wqm_b64 exec, s[4:5]
                0xBF88_0002, // s_cbranch_execz -> kill_exit (skip 2 words)
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
                0xF800_0890,
                0x0000_0000, // kill_exit: exp null off, off, off, off done
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(s.discards.len(), 1);
        assert!(s.discards.contains_key(&(0, 4)));
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::FALSE,
                ..
            }
        ));

        // s_andn2_saveexec_b64, s_or_saveexec_b64, s_andn1_wrexec_b64, s_andn2_wrexec_b64.
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
                0xBE86_2706, // s_andn2_saveexec_b64 s[6:7], s[6:7]
                0xBE86_256A, // s_or_saveexec_b64 s[6:7], vcc
                0xBE86_396A, // s_andn1_wrexec_b64 s[6:7], vcc
                0xBE86_3A04, // s_andn2_wrexec_b64 s[6:7], s[4:5]
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        for idx in 2..=6 {
            let exec_w = p.blocks[0].insts[idx].write(Reg::S(EXEC)).unwrap();
            assert!(s.masks.contains_key(&exec_w), "inst {idx}");
            assert!(s.active.contains(&exec_w), "inst {idx}");
        }
    }

    #[test]
    fn discard_cselect_and_cmov_use_discard_lane_mask_instead_of_uniform_scc() {
        // Pixel discard followed by `s_cselect_b64 exec, exec, 0; s_cbranch_scc0 .kill_exit`:
        // `s_andn2_b64` lowers to a host `discard` and keeps `s[4:5]` as the surviving+helper
        // mask (`scc_lane`). `s_cselect_b64` reading that same SCC must use `scc_lane` too,
        // leaving the fallthrough block unguarded instead of guarding it with `Atom::Uniform(scc)`.
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0xBEFE_0A7E, // s_wqm_b64 exec, exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0x8A84_6A04, // s_andn2_b64 s[4:5], s[4:5], vcc
                0x85FE_807E, // s_cselect_b64 exec, exec, 0
                0xBF84_0002, // s_cbranch_scc0 -> kill_exit (skip 2 words)
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
                0xF800_0890,
                0x0000_0000, // kill_exit: exp null off, off, off, off done
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(s.discards.len(), 1);
        assert!(s.discards.contains_key(&(0, 3)));
        assert_eq!(
            s.guards[1][0], None,
            "fallthrough after discard s_cselect must not be guarded by raw SCC"
        );
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::FALSE,
                ..
            }
        ));

        // Same for `s_cmov_b64` reading the discard's SCC.
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0xBEFE_0A7E, // s_wqm_b64 exec, exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_0480, // s_mov_b64 s[6:7], 0
                0x8A84_6A04, // s_andn2_b64 s[4:5], s[4:5], vcc
                0xBE86_067E, // s_cmov_b64 s[6:7], exec
                0xBEFE_0406, // s_mov_b64 exec, s[6:7]
                0xBF84_0002, // s_cbranch_scc0 -> kill_exit (skip 2 words)
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
                0xF800_0890,
                0x0000_0000, // kill_exit: exp null off, off, off, off done
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(s.discards.len(), 1);
        assert!(s.discards.contains_key(&(0, 4)));
        assert_eq!(
            s.guards[1][0], None,
            "fallthrough after discard s_cmov must not be guarded by raw SCC"
        );

        // Negative: a non-discard `s_andn2_b64` (branch target is NOT a kill exit) must keep
        // `Atom::Uniform(scc)` on `s_cselect_b64`, because its wave-wide SCC is 1 in every lane
        // whenever any lane survives (not per-lane).
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0x8A84_6A04, // s_andn2_b64 s[4:5], s[4:5], vcc
                0x85FE_807E, // s_cselect_b64 exec, exec, 0
                0xBF84_0002, // s_cbranch_scc0 -> other (skip 2 words)
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
                0x7E02_0282, // other: v_mov_b32_e32 v1, 2 (not a kill exit)
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(s.discards.is_empty());
        let scc = p.blocks[0].insts[2].write(Reg::Scc).unwrap();
        let g = s.guards[1][0].expect("non-discard s_cselect must keep Atom::Uniform(scc)");
        assert_eq!(
            s.bools.node(g),
            Some((Atom::Uniform(scc), Bool::FALSE, Bool::TRUE))
        );
    }

    #[test]
    fn a_spill_join_restores_only_copies_of_one_scalar_definition() {
        let program = |right_source, looped| {
            let mut words = vec![
                0xBF80_0000, // s_nop
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBF06_8000, // s_cmp_eq_u32 s0, 0
                0xBF85_0006, // s_cbranch_scc1 RIGHT
                0xBE94_046A, // s_mov_b64 s[20:21], vcc
                0xD761_0001, 0x0001_0014, // v_writelane_b32 v1, s20, 0
                0xD761_0001, 0x0001_0215, // v_writelane_b32 v1, s21, 1
                0xBF82_0006, // s_branch JOIN
                0xBE98_046A, // RIGHT: s_mov_b64 s[24:25], vcc
                right_source,
                0xD761_0001, 0x0001_0018, // v_writelane_b32 v1, s24, 0
                0xD761_0001, 0x0001_0219, // v_writelane_b32 v1, s25, 1
                0xD760_000A, 0x0001_0101, // JOIN: v_readlane_b32 s10, v1, 0
                0xD760_000B, 0x0001_0301, // v_readlane_b32 s11, v1, 1
                0xBE96_240A, // s_and_saveexec_b64 s[22:23], s[10:11]
            ];
            if looped {
                words.extend([
                    0xBF06_8001, // s_cmp_eq_u32 s1, 0
                    0xBF84_FFEA, // s_cbranch_scc0 to the compare defining VCC
                ]);
            }
            words.push(S_ENDPGM);
            build(&words, true)
        };
        let restores = |p: &Program, st: &Structured| {
            let insts = p.blocks.iter().flat_map(|b| &b.insts);
            let pair = insts.clone().find(|i| i.name() == "v_cmp_eq_u32").unwrap();
            let mut restored = insts.filter(|i| i.name() == "v_readlane_b32");
            [VCC, VCC + 1].map(|r| {
                let out = restored.next().unwrap().writes[0].1;
                st.restored.get(&out).copied() == pair.write(Reg::S(r))
            })
        };
        let nop = 0xBF80_0000;
        let same = program(nop, false);
        assert_eq!(restores(&same, &structure(&same).unwrap()), [false, false]);
        assert_eq!(restores(&same, &structure_spill_copies(&same).unwrap()), [true, true]);
        let changed = program(0xBE99_0381, false); // s_mov_b32 s25, 1
        assert_eq!(restores(&changed, &structure_spill_copies(&changed).unwrap()), [true, false]);
        let looped = program(nop, true);
        assert_eq!(restores(&looped, &structure_spill_copies(&looped).unwrap()), [false, false]);
    }

    #[test]
    fn spilled_wave64_masks_and_partial_spills_resolve_without_opaque() {
        // Direct spill of exec_lo/exec_hi + restore + s_not_b64 + s_cmp_eq_u64 (no EXEC touch on use).
        let p = build(
            &[
                0xD761_0001,
                0x0001_007E, // v_writelane_b32 v1, exec_lo, 0
                0xD761_0001,
                0x0001_027F, // v_writelane_b32 v1, exec_hi, 1
                0xD760_0014,
                0x0001_0101, // v_readlane_b32 s20, v1, 0
                0xD760_0015,
                0x0001_0301, // v_readlane_b32 s21, v1, 1
                0xBE96_0814, // s_not_b64 s[22:23], s[20:21]
                0xBF12_8016, // s_cmp_eq_u64 s[22:23], 0
                0xBF85_0001, // s_cbranch_scc1 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        // ~TRUE == 0 always holds -> branch taken unconditionally.
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::TRUE,
                ..
            }
        ));

        // Copy before and after spill into EXEC.
        let p = build(
            &[
                0xBE94_037E, // s_mov_b32 s20, exec_lo
                0xBE95_037F, // s_mov_b32 s21, exec_hi
                0xD761_0001,
                0x0001_0014, // v_writelane_b32 v1, s20, 0
                0xD761_0001,
                0x0001_0215, // v_writelane_b32 v1, s21, 1
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
                0xD760_000A,
                0x0001_0101, // v_readlane_b32 s10, v1, 0
                0xD760_000B,
                0x0001_0301, // v_readlane_b32 s11, v1, 1
                0xBEFE_030A, // s_mov_b32 exec_lo, s10
                0xBEFF_030B, // s_mov_b32 exec_hi, s11
                0x7E04_0282, // v_mov_b32_e32 v2, 2
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        // The two v_readlane_b32 run while EXEC is narrowed; v_mov_b32 after
        // restoring EXEC via split s_mov_b32 is unguarded.
        assert_eq!(s.guards[0][10], None, "{:?}", s.guards);

        // Partial spill: low half spilled via v_writelane/v_readlane, high half copied via s_mov_b32.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xD761_0001,
                0x0001_046A, // v_writelane_b32 v1, vcc_lo, 2
                0xBE95_036B, // s_mov_b32 s21, vcc_hi
                0xD760_0014,
                0x0001_0501, // v_readlane_b32 s20, v1, 2
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );

        // Spilled constant zero mask.
        let p = build(
            &[
                0xD761_0001,
                0x0001_0080, // v_writelane_b32 v1, 0, 0
                0xD761_0001,
                0x0001_0280, // v_writelane_b32 v1, 0, 1
                0xD760_0014,
                0x0001_0101, // v_readlane_b32 s20, v1, 0
                0xD760_0015,
                0x0001_0301, // v_readlane_b32 s21, v1, 1
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::TRUE,
                ..
            }
        ));
    }

    /// EXEC twin at a join: one arm parks EXEC via writelane/readlane then `s_mov`, the other
    /// copies the saved EXEC with `s_mov` only (WinMac #46 value-equivalence).
    #[test]
    fn exec_copy_at_join_follows_writelane_parking_and_s_mov() {
        let p = build(
            &[
                0xBE86_047E, // s_mov_b64 s[6:7], exec
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
                0xBF88_000C, // s_cbranch_execz ELSE
                // THEN: park saved EXEC (s6/s7), restore to s20/s21, restore EXEC
                0xD761_0001,
                0x0001_0006, // v_writelane_b32 v1, s6, 0
                0xD761_0001,
                0x0001_0207, // v_writelane_b32 v1, s7, 1
                0xD760_0014,
                0x0001_0101, // v_readlane_b32 s20, v1, 0
                0xD760_0015,
                0x0001_0301, // v_readlane_b32 s21, v1, 1
                0xBEFE_0406, // s_mov_b64 exec, s[6:7]
                0xBF82_0004, // s_branch JOIN
                // ELSE: s_mov the saved EXEC into s20/s21, restore EXEC
                0xBE94_0306, // s_mov_b32 s20, s6
                0xBE95_0307, // s_mov_b32 s21, s7
                0xBEFE_0406, // s_mov_b64 exec, s[6:7]
                0xBF80_0000, // JOIN
                0xBF12_8014, // s_cmp_eq_u64 s[20:21], 0
                0xBF85_0001, // s_cbranch_scc1 1
                0x7E02_0281, // v_mov_b32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let join = p
            .blocks
            .iter()
            .position(|b| {
                b.phis.iter().any(|ph| ph.reg == Reg::S(EXEC))
                    && b.phis.iter().any(|ph| ph.reg == Reg::S(20))
            })
            .expect("join of EXEC and s20");
        let s20 = p.blocks[join]
            .phis
            .iter()
            .find(|ph| ph.reg == Reg::S(20))
            .unwrap()
            .value;
        assert!(
            s.active.contains(&s20) || s.masks.contains_key(&s20),
            "s20 must be an EXEC copy through parking+s_mov"
        );
    }

    #[test]
    fn genuinely_opaque_masks_still_produce_opaque() {
        // 1. Loaded from memory into EXEC.
        let p = build(
            &[
                0xF404_0100,
                0xFA00_0000, // s_load_dwordx2 s[4:5], s[0:1], 0x0
                0xBEFE_0404, // s_mov_b64 exec, s[4:5]
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 2. Shifted mask written to EXEC.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0x8FFE_816A, // s_lshl_b64 exec, vcc, 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 3. Duplicated low half (vcc_lo into both s20 and s21).
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE94_036A, // s_mov_b32 s20, vcc_lo
                0xBE95_036A, // s_mov_b32 s21, vcc_lo
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 4. Mixed mask half + constant half (vcc_lo and 0).
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE94_036A, // s_mov_b32 s20, vcc_lo
                0xBE95_0380, // s_mov_b32 s21, 0
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 5. Split s_cselect_b32 with DIFFERENT SCCs between lo and hi.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xD4C4_0008,
                0x0002_0085, // v_cmp_gt_u32_e64 s[8:9], 5, v0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0x8514_086A, // s_cselect_b32 s20, vcc_lo, s8
                0xBF06_8201, // s_cmp_eq_u32 s1, 2 (clobbers SCC!)
                0x8515_096B, // s_cselect_b32 s21, vcc_hi, s9
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 6. Split s_and_b32 of loaded scalar pairs.
        let p = build(
            &[
                0xF404_0100,
                0xFA00_0000, // s_load_dwordx2 s[4:5], s[0:1], 0x0
                0xF404_0180,
                0xFA00_0008, // s_load_dwordx2 s[6:7], s[0:1], 0x8
                0x8714_0604, // s_and_b32 s20, s4, s6
                0x8715_0705, // s_and_b32 s21, s5, s7
                0xBEFE_0414, // s_mov_b64 exec, s[20:21]
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));
    }

    /// [`Bools::vars`] as it was: lists of the nodes and variables seen.
    fn vars_by_scan(b: &Bools, root: Bool) -> Vec<u32> {
        let (mut seen, mut vars, mut stack) = (Vec::new(), Vec::new(), vec![root]);
        while let Some(n) = stack.pop() {
            let (v, lo, hi) = b.nodes[n.0 as usize];
            if v == TERMINAL || seen.contains(&n) {
                continue;
            }
            seen.push(n);
            if !vars.contains(&v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    /// One variable's cofactor, as `restrict` did before it took several.
    fn restrict_one(
        b: &mut Bools,
        f: Bool,
        v: u32,
        value: bool,
        memo: &mut Map<Bool, Bool>,
    ) -> Bool {
        let (bv, lo, hi) = b.nodes[f.0 as usize];
        if bv == TERMINAL || bv > v {
            return f;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if let Some(&r) = memo.get(&f) {
            return r;
        }
        let l = restrict_one(b, lo, v, value, memo);
        let h = restrict_one(b, hi, v, value, memo);
        let r = b.mk(bv, l, h);
        memo.insert(f, r);
        r
    }

    /// [`Bools::given`] as it was: a walk of `f` per decided variable.
    fn given_by_walks(b: &mut Bools, mut f: Bool, known: Bool) -> Bool {
        for v in vars_by_scan(b, f) {
            let x = b.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = b.not(x);
            if b.implies(known, x) {
                f = restrict_one(b, f, v, true, &mut Map::default());
            } else if b.implies(known, nx) {
                f = restrict_one(b, f, v, false, &mut Map::default());
            }
        }
        f
    }

    /// Atoms `0..n` of a fresh [`Bools`], in variable order.
    fn atoms(n: u64) -> (Bools, Vec<Bool>) {
        let mut b = Bools::new();
        let xs = (0..n).map(|i| b.atom(Atom::Constant(i), 0)).collect();
        (b, xs)
    }

    /// `x[i] == y[i]` for every `i`, with every `x` ordered before every
    /// `y`: the classic order that makes the diagram exponential in `n`.
    fn pairs_equal(b: &mut Bools, xs: &[Bool], n: usize) -> Bool {
        let mut f = Bool::TRUE;
        for i in 0..n {
            let ne = b.xor(xs[i], xs[n + i]);
            let eq = b.not(ne);
            f = b.and(f, eq);
        }
        f
    }

    /// A deterministic mix of ands, ors and xors over `xs`.
    fn mixed(b: &mut Bools, xs: &[Bool], seed: u64, steps: usize) -> Bool {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as usize
        };
        let mut f = xs[next() % xs.len()];
        for _ in 0..steps {
            let x = xs[next() % xs.len()];
            let x = if next() % 2 == 0 { b.not(x) } else { x };
            f = match next() % 3 {
                0 => b.and(f, x),
                1 => b.or(f, x),
                _ => b.xor(f, x),
            };
        }
        f
    }

    /// The function of `f` on the assignment `bits` (bit `v`: variable `v`).
    fn value_at(b: &Bools, mut f: Bool, bits: u64) -> bool {
        loop {
            match f {
                Bool::FALSE => return false,
                Bool::TRUE => return true,
                _ => {
                    let (v, lo, hi) = b.nodes[f.0 as usize];
                    f = if bits >> v & 1 == 1 { hi } else { lo };
                }
            }
        }
    }

    #[test]
    fn vars_match_the_scan() {
        let (mut b, xs) = atoms(16);
        let mut fs = vec![Bool::FALSE, Bool::TRUE, xs[3], pairs_equal(&mut b, &xs, 8)];
        for seed in 0..40 {
            fs.push(mixed(&mut b, &xs, seed, 30));
        }
        for f in fs {
            assert_eq!(b.vars(f), vars_by_scan(&b, f));
        }
    }

    #[test]
    fn given_matches_a_walk_per_variable() {
        let (mut b, xs) = atoms(12);
        for seed in 0..60 {
            let f = mixed(&mut b, &xs, seed, 24);
            let known = mixed(&mut b, &xs, seed ^ 0x9e37, 3);
            let fast = b.given(f, known);
            // Equal functions are equal nodes, so the ids match too.
            assert_eq!(fast, given_by_walks(&mut b, f, known), "seed {seed}");
            // Where `known` holds, the result agrees with `f`.
            for bits in 0..1u64 << 12 {
                if value_at(&b, known, bits) {
                    assert_eq!(value_at(&b, fast, bits), value_at(&b, f, bits));
                }
            }
        }
    }

    #[test]
    fn given_replaces_every_decided_atom() {
        let (mut b, xs) = atoms(12);
        let f = pairs_equal(&mut b, &xs, 6);
        // x0..x5 all true: f becomes y0 && .. && y5.
        let mut known = Bool::TRUE;
        let mut ys = Bool::TRUE;
        for i in 0..6 {
            known = b.and(known, xs[i]);
            ys = b.and(ys, xs[6 + i]);
        }
        assert_eq!(b.given(f, known), ys);
        // Nothing decided: unchanged; a contradiction decides nothing useful
        // but must not panic.
        assert_eq!(b.given(f, Bool::TRUE), f);
        let _ = b.given(f, Bool::FALSE);
        assert_eq!(b.given(Bool::TRUE, known), Bool::TRUE);
    }

    #[test]
    fn nonzero_constant_exec_branch_is_not_per_lane() {
        // Wave64: `s_mov_b64 exec, 1` saved in `s[8:9]` and restored before `s_cbranch_execz`
        // (the title's NGG/mesh epilogue): EXEC is unconditionally non-zero, so `s_cbranch_execz`
        // is never taken (`Bool::FALSE`) while the body's vector ops keep their lane-0 guard.
        let p = build(
            &[
                0xBEFE_0481, // s_mov_b64 exec, 1
                0xBE88_047E, // s_mov_b64 s[8:9], exec
                0xBEFE_04C1, // s_mov_b64 exec, -1
                0xBEFE_0408, // s_mov_b64 exec, s[8:9]
                0xBF88_0002, // s_cbranch_execz +2 (skip next 2 dwords)
                0x7E02_0287, // v_mov_b32 v1, 7
                0x7E10_0501, // v_readfirstlane_b32 s8, v1
                0xBEFE_04C1, // s_mov_b64 exec, -1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch { when, not_taken, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        assert_eq!(when, Bool::FALSE);
        // The body's `v_mov_b32 v1, 7` stays guarded to lane 0 (`Atom::Constant(1)`).
        let g = s.guards[not_taken][0].expect("body vector op stays guarded to lane 0");
        assert_eq!(s.bools.support(g), vec![Atom::Constant(1)]);

        // `s_cbranch_execnz` on a non-zero constant EXEC is always taken (`Bool::TRUE`).
        let p_nz = build(
            &[
                0xBEFE_0481, // s_mov_b64 exec, 1
                0xBF89_0001, // s_cbranch_execnz +1
                0x7E02_0287, // v_mov_b32 v1, 7
                S_ENDPGM,
            ],
            true,
        );
        let s_nz = structure(&p_nz).unwrap();
        assert!(matches!(s_nz.exits[0], LaneExit::Branch { when: Bool::TRUE, .. }));

        // Wave32 copy chain: `s_mov_b32 exec_lo, 1` -> `s8` -> `exec_lo` -> `s_cbranch_execz`.
        let p32 = build(
            &[
                0xBEFE_0381, // s_mov_b32 exec_lo, 1
                0xBE88_037E, // s_mov_b32 s8, exec_lo
                0xBEFE_0308, // s_mov_b32 exec_lo, s8
                0xBF88_0001, // s_cbranch_execz +1
                0x7E02_0287, // v_mov_b32 v1, 7
                S_ENDPGM,
            ],
            false,
        );
        let s32 = structure(&p32).unwrap();
        assert!(matches!(s32.exits[0], LaneExit::Branch { when: Bool::FALSE, .. }));

        // Masking entry EXEC (`s_and_saveexec_b64`) is NOT a direct constant move: a partial wave
        // may have bit 0 off at entry, so the branch stays per-lane.
        let p_and = build(
            &[
                0xBE88_2481, // s_and_saveexec_b64 s[8:9], 1
                0xBF88_0001, // s_cbranch_execz +1
                0x7E02_0287, // v_mov_b32 v1, 7
                S_ENDPGM,
            ],
            true,
        );
        let s_and = structure(&p_and).unwrap();
        let LaneExit::Branch { when, .. } = s_and.exits[0] else {
            panic!("{:?}", s_and.exits);
        };
        assert_eq!(s_and.bools.support(when), vec![Atom::Constant(1)]);
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p baremetal-shader bench_bools -- --ignored --nocapture"]
    fn bench_bools() {
        // Microseconds per call, over at least 3 calls and 50 ms.
        let time = |f: &mut dyn FnMut()| {
            let (t, mut calls) = (std::time::Instant::now(), 0);
            while calls < 3 || t.elapsed().as_millis() < 50 {
                f();
                calls += 1;
            }
            t.elapsed().as_secs_f64() * 1e6 / f64::from(calls)
        };
        for n in [2, 4, 8, 10, 12, 13] {
            let (mut b, xs) = atoms(2 * n as u64);
            let f = pairs_equal(&mut b, &xs, n);
            let count = vars_by_scan(&b, f).len();
            let size = {
                let (mut seen, mut stack) = (Set::default(), vec![f]);
                while let Some(g) = stack.pop() {
                    let (v, lo, hi) = b.nodes[g.0 as usize];
                    if v != TERMINAL && seen.insert(g) {
                        stack.extend([lo, hi]);
                    }
                }
                seen.len()
            };
            // Half the x's known true.
            let mut known = Bool::TRUE;
            for x in &xs[..n / 2] {
                known = b.and(known, *x);
            }
            let (expect, mut got) = (given_by_walks(&mut b, f, known), Bool::FALSE);
            let vars_old = time(&mut || assert_eq!(vars_by_scan(&b, f).len(), count));
            let vars_new = time(&mut || assert_eq!(b.vars(f).len(), count));
            let given_old = time(&mut || got = given_by_walks(&mut b, f, known));
            assert_eq!(got, expect);
            let given_new = time(&mut || got = b.given(f, known));
            assert_eq!(got, expect);
            println!(
                "n={n} nodes={size}: vars {vars_old:.2} -> {vars_new:.2} us ({:.1}x), \
                 given {given_old:.2} -> {given_new:.2} us ({:.1}x)",
                vars_old / vars_new,
                given_old / given_new
            );
        }
    }

    #[test]
    fn share_uniform_distinguishes_uniform_and_per_lane_joins() {
        let mut b = Bools::new();
        let u = b.atom(Atom::Uniform(Value(1)), 0);
        let nu = b.not(u);
        let outer = b.atom(Atom::Lane(Value(2)), 0);
        let lane = b.atom(Atom::Lane(Value(3)), 0);
        let nlane = b.not(lane);
        let extra = b.atom(Atom::Lane(Value(4)), 0);
        let is_uniform = |a: Atom| matches!(a, Atom::Uniform(_));

        // Uniform diamond inside a per-lane outer EXEC: mutually exclusive per wave.
        let arm_a = b.and(outer, u);
        let arm_b = b.and(outer, nu);
        let arm_a_inner = b.and(arm_a, extra);
        assert!(!b.share_uniform(&[(arm_a, true)], &[(arm_b, true)], &is_uniform));
        assert!(!b.share_uniform(&[(arm_a_inner, true)], &[(arm_b, true)], &is_uniform));
        assert!(!b.share_uniform(
            &[(outer, true), (u, true)],
            &[(outer, true), (u, false)],
            &is_uniform,
        ));

        // When `is_uniform` excludes a split-wave SCC (`v_readfirstlane_b32`), both arms can run
        // in different host halves of the same console wave.
        let no_split = |a: Atom| matches!(a, Atom::Uniform(v) if v != Value(1));
        assert!(b.share_uniform(&[(arm_a, true)], &[(arm_b, true)], &no_split));

        // Per-lane diamond under the same uniform state: different lanes can take opposite arms.
        let lane_a = b.and(outer, lane);
        let lane_b = b.and(outer, nlane);
        assert!(b.share_uniform(&[(lane_a, true)], &[(lane_b, true)], &is_uniform));
        assert!(b.share_uniform(
            &[(outer, true), (lane, true)],
            &[(outer, true), (lane, false)],
            &is_uniform,
        ));
    }

    #[test]
    fn agrees_on_proves_uniform_equivalence_under_disjunctive_exec() {
        let mut b = Bools::new();
        let a = Atom::Lane(Value(1));
        let lane = Atom::Lane(Value(2));
        let u = Atom::Uniform(Value(3));
        let c = Atom::Lane(Value(4));
        let ba = b.atom(a, 0);
        let bl = b.atom(lane, 0);
        let bu = b.atom(u, 0);
        let bc = b.atom(c, 0);
        // exec = a & (!lane | !u): `lane` is not fixed by `exec == true`.
        let nl = b.not(bl);
        let nu = b.not(bu);
        let disj = b.or(nl, nu);
        let exec = b.and(ba, disj);
        let m = b.and(exec, bc);
        assert_eq!(b.decides(&[(exec, true)], a), Some(true));
        assert_eq!(b.decides(&[(exec, true)], lane), None);
        // Fixing (a=true, lane=false) makes m[fixed] = c, which agrees with m everywhere exec holds.
        assert!(b.agrees_on(exec, m, &[(a, true), (lane, false)]));
        // Fixing (a=true, lane=true) yields m[fixed] = !u & c, which disagrees when u=true, lane=false.
        assert!(!b.agrees_on(exec, m, &[(a, true), (lane, true)]));
        // A mask that genuinely depends on `lane` inside `exec` agrees for neither choice.
        let per_lane = b.and(exec, bl);
        assert!(!b.agrees_on(exec, per_lane, &[(a, true), (lane, false)]));
        assert!(!b.agrees_on(exec, per_lane, &[(a, true), (lane, true)]));
    }

    #[test]
    fn atom_bool_and_meet_bounded_shortcuts() {
        let mut b = Bools::new();
        let a0 = Atom::Constant(1);
        let a1 = Atom::Constant(2);
        assert_eq!(b.atom_bool(a0), None);
        let x0 = b.atom(a0, 0);
        let x1 = b.atom(a1, 0);
        assert_eq!(b.atom_bool(a0), Some(x0));
        assert_eq!(b.atom_bool(Atom::Constant(3)), None);
        let conj = b.and(x0, x1);
        // Contradiction on the same BDD node and single non-constant BDDs resolve in 0 splits.
        assert!(!b.meet_bounded(&[(conj, false), (conj, true)], 0));
        assert!(b.meet_bounded(&[(conj, true)], 0));
        assert!(b.meet_bounded(&[(conj, false)], 0));
        // Satisfiable vs unsatisfiable multi-BDD queries with budget > 0 vs conservative 0.
        assert!(!b.meet_bounded(&[(conj, true), (x0, false)], 16));
        assert!(b.meet_bounded(&[(conj, true), (x0, false)], 0));
    }

    #[test]
    fn implies_and_implies_not_match_truth_tables_without_allocating_nodes() {
        let (mut b, xs) = atoms(8);
        let mut fs = vec![Bool::FALSE, Bool::TRUE, xs[0], xs[3]];
        for seed in 0..24 {
            fs.push(mixed(&mut b, &xs, seed, 12));
        }
        let before = b.nodes.len();
        for &a in &fs {
            for &c in &fs {
                let imp = b.implies(a, c);
                let imp_not = b.implies_not(a, c);
                assert_eq!(
                    b.nodes.len(),
                    before,
                    "implies / implies_not must not allocate BDD nodes"
                );
                let mut expect_imp = true;
                let mut expect_imp_not = true;
                for bits in 0..1u64 << 8 {
                    let va = value_at(&b, a, bits);
                    let vc = value_at(&b, c, bits);
                    if va && !vc {
                        expect_imp = false;
                    }
                    if va && vc {
                        expect_imp_not = false;
                    }
                }
                assert_eq!(imp, expect_imp, "implies({a:?}, {c:?})");
                assert_eq!(imp_not, expect_imp_not, "implies_not({a:?}, {c:?})");
            }
        }
    }

    #[test]
    fn given_and_decided_in_do_not_allocate_query_nodes() {
        let (mut b, xs) = atoms(16);
        let known = pairs_equal(&mut b, &xs, 8);
        let f = mixed(&mut b, &xs, 0x1234, 24);
        // `pairs_equal` constrains pairs `x[i] == y[i]` but forces no individual variable.
        let before = b.nodes.len();
        assert_eq!(b.given(f, known), f);
        assert_eq!(
            b.nodes.len(),
            before,
            "given must not allocate BDD nodes when known decides no variable of f"
        );

        // Edge-skip corner cases (both DFS visit orders of the shared `tail` node):
        // `v1` is forced true on one branch of `v0` and skipped on the other, both merging into
        // the same `tail = !v2 & v3` node; `v2` is forced false and `v3` is forced true on both.
        let (mut b2, ys) = atoms(5);
        let not_v2 = b2.not(ys[2]);
        let tail = b2.and(not_v2, ys[3]);
        let arm = b2.and(ys[1], tail);
        for known2 in [b2.ite(ys[0], tail, arm), b2.ite(ys[0], arm, tail)] {
            let before2 = b2.nodes.len();
            assert_eq!(b2.decided_in(known2, &[0, 1, 2, 3, 4]), vec![(2, false), (3, true)]);
            assert_eq!(b2.nodes.len(), before2);
        }
        // Root skipping every queried variable returns empty without allocating.
        let before3 = b2.nodes.len();
        assert_eq!(b2.decided_in(tail, &[0, 1]), vec![]);
        assert_eq!(b2.decided_in(tail, &[0, 1, 2, 3]), vec![(2, false), (3, true)]);
        assert_eq!(b2.nodes.len(), before3);
    }

    #[test]
    fn and_not_and_or_not_match_negated_ops_truth_tables() {
        let (mut b, xs) = atoms(8);
        for seed in 0..20 {
            let a = mixed(&mut b, &xs, seed, 10);
            let c = mixed(&mut b, &xs, seed ^ 0x55aa, 10);
            let an = b.and_not(a, c);
            let on = b.or_not(a, c);
            for bits in 0..1u64 << 8 {
                let va = value_at(&b, a, bits);
                let vc = value_at(&b, c, bits);
                assert_eq!(value_at(&b, an, bits), va && !vc);
                assert_eq!(value_at(&b, on, bits), va || !vc);
            }
        }
    }
}
