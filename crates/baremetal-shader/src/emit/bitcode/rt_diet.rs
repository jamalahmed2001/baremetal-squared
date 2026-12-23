//! Ray-query register diet (Wave 12 W12-195, `VICTORY_SHADER_RT_DIET=1`, default off):
//! 32-bit halves for the 64-bit address arithmetic of ray-query programs, behind a
//! register-pressure guard.
//!
//! The lowering of a lifted node test (`emit/rayquery.rs`, `intersect.rs`) and the title's own
//! BVH walk form node addresses as the console does, in 64 bits: `zext` of 32-bit words,
//! `shl`/`lshr` by constants, `or` of the halves, `add` of offsets. Every reader then takes a
//! 32-bit half back with `trunc` or `trunc(lshr(v, 32))`. In the five largest RT programs of
//! `shaders.rpf` that is 800-1,050 of these instructions each, and every 64-bit value holds two
//! registers while it is live. EXEC-SSA, POISON_EXACT and INT_OPT do not touch them: no guard
//! select is involved and INT_OPT folds within one width.
//!
//! Here each `trunc` to 32 bits or less of a 64-bit value is read from the value's halves,
//! made in 32 bits beside the 64-bit instructions they come from:
//!
//! ```text
//! lo(zext x) = x                         hi(zext x) = 0             (x: i32; narrower: zext to i32)
//! lo(sext x) = x                         hi(sext x) = ashr(x, 31)
//! lo(c) = c & 0xffffffff                 hi(c) = c >> 32            (constants)
//! lo(a op b) = lo a op lo b              hi(a op b) = hi a op hi b  (op: and, or, xor)
//! lo(shl a, k) = shl(lo a, k)            hi = shl(hi a, k) | lshr(lo a, 32 - k)    (0 < k < 32)
//!              = 0                          = lo a                                 (k = 32)
//!              = 0                          = shl(lo a, k - 32)                    (32 < k < 64)
//! lo(lshr a, k) = lshr(lo a, k) | shl(hi a, 32 - k)   hi = lshr(hi a, k)          (0 < k < 32)
//!               = hi a                                   = 0                       (k = 32)
//!               = lshr(hi a, k - 32)                     = 0                       (32 < k < 64)
//! lo(ashr a, k) as lshr                  hi = ashr(hi a, k), ashr(hi a, 31) from k = 32
//! lo(a + b) = lo a + lo b                hi = hi a + hi b + zext(lo(a + b) <u lo a)
//! lo(a - b) = lo a - lo b                hi = hi a - hi b - zext(lo a <u lo b)
//! lo(a * b) = lo a * lo b                (no hi)
//! trunc(v) to i32 = lo v;  to a narrower type: trunc(lo v)
//! ```
//!
//! A shift by `k` of 64 or more, a join, a call or a load stops the walk: the `trunc` stays.
//! Constants fold and `x | 0`, `x + 0`, `x & 0`, `shl(0, k)` are their values, so
//! `trunc(lshr(shl(zext x, 8), 32))` is `lshr(x, 24)`. Nothing here reads poison that the
//! 64-bit form did not (shift amounts are constants below 32), and each half is the 64-bit
//! result's for every input (`scripts/formal/rt_diet/check.py`).
//!
//! A `trunc` is rewritten only where its 64-bit source dies with the rewrite (every reader of
//! every 64-bit instruction it rests on is rewritten or dies too), so no 64-bit value stays
//! live beside its halves. Then the register guard: the module's `max_live` (in 32-bit
//! registers, [`Module::max_live`]) and its instruction count are measured before and after; if
//! either grew, the module is restored as it was. A ray-query program at Apple9's register
//! file edge never gets a spill from this pass.
//!
//! Only modules that allocate a ray query are touched (`dx.op.allocateRayQuery`).

use std::collections::{HashMap, HashSet, VecDeque};

use super::{Bin, Cast, Module, Op, Term, Ty, TypeDef, V, map_operands, pred};

/// Maximum register-guard retry rounds dropping peak-block chains.
const MAX_GUARD_RETRIES: usize = 4;

/// The two 32-bit halves of a 64-bit value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Half {
    Lo,
    Hi,
}

impl Half {
    const fn idx(self) -> usize {
        match self {
            Half::Lo => 0,
            Half::Hi => 1,
        }
    }
}

/// What [`Module::rt_diet`] did to a module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Diet {
    /// `trunc`s read from 32-bit halves.
    pub narrowed: u32,
    /// The rewrite was undone: `max_live` or the instruction count would have grown.
    pub reverted: bool,
}

/// One connected component of dying 64-bit instructions and the `trunc`s reading them.
struct Chain {
    truncs: Vec<u32>,
    wide: Vec<u32>,
    blocks: HashSet<usize>,
}

/// The halves made so far, and where each new instruction goes: right after the 64-bit
/// instruction whose half it is (or in `blk.phis` via `phi_after` for 64-bit `Op::Phi`s).
struct Halves {
    i32t: Ty,
    i1t: Ty,
    made: HashMap<(u32, Half), Option<V>>,
    after: HashMap<u32, Vec<u32>>,
    phi_after: HashMap<u32, Vec<u32>>,
    phi_repl: HashMap<V, V>,
    pending_phis: Vec<(u32, Half, u32, Vec<(V, usize)>)>,
}

fn resolve_val(repl: &HashMap<V, V>, mut v: V) -> V {
    for _ in 0..64 {
        let Some(&next) = repl.get(&v) else {
            break;
        };
        if next == v {
            break;
        }
        v = next;
    }
    v
}

fn uf_find(parent: &mut HashMap<u32, u32>, x: u32) -> u32 {
    let mut r = x;
    while let Some(&p) = parent.get(&r) {
        if p == r {
            break;
        }
        r = p;
    }
    let mut cur = x;
    while let Some(&p) = parent.get(&cur) {
        if p == r {
            break;
        }
        parent.insert(cur, r);
        cur = p;
    }
    r
}

fn uf_union(parent: &mut HashMap<u32, u32>, a: u32, b: u32) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent.insert(rb, ra);
        } else {
            parent.insert(ra, rb);
        }
    }
}

/// Which halves of `a` half `h` of `op(a, k)` reads (`0 <= k < 64`): (low, high).
fn shift_needs(op: Bin, k: u32, h: Half) -> (bool, bool) {
    match (op, h) {
        _ if k == 0 => (h == Half::Lo, h == Half::Hi),
        (Bin::Shl, Half::Lo) => (k < 32, false),
        (Bin::Shl, Half::Hi) => (true, k < 32),
        (_, Half::Lo) => (k < 32, true),
        (Bin::LShr, Half::Hi) => (false, k < 32),
        (_, Half::Hi) => (false, true),
    }
}

impl Module {
    /// See the module's documentation.
    pub(crate) fn rt_diet(&mut self) -> Diet {
        self.rt_diet_with(true)
    }

    /// [`Module::rt_diet`], with the register guard or (tests) without it.
    pub(crate) fn rt_diet_with(&mut self, guard: bool) -> Diet {
        if self.blocks.is_empty() || !self.declares("dx.op.allocateRayQuery") {
            return Diet::default();
        }
        let Some(i64t) = self.type_ids.get(&TypeDef::Int(64)).map(|&t| Ty(t)) else {
            return Diet::default();
        };
        let reached = self.reached();
        let chains = self.narrowable_chains(i64t, &reached);
        if chains.is_empty() {
            return Diet::default();
        }
        let before_regs = if guard {
            let Some(regs) = self.try_max_live() else {
                return Diet::default();
            };
            regs
        } else {
            0
        };
        let before_count = self.written_count(&reached);
        // (the types and constants the halves add are dropped too, so a restored module writes
        // the same bitcode)
        let saved = (
            self.insts.clone(),
            self.blocks.clone(),
            self.types.len(),
            self.consts.len(),
        );
        let mut banned: HashSet<usize> = HashSet::new();
        for round in 0..MAX_GUARD_RETRIES {
            let mut all_after: HashMap<u32, Vec<u32>> = HashMap::default();
            let mut all_phi_after: HashMap<u32, Vec<u32>> = HashMap::default();
            let mut all_repl: HashMap<V, V> = HashMap::default();
            let mut all_narrow_truncs: Vec<(u32, V)> = Vec::new();
            let mut accepted: Vec<usize> = Vec::new();
            let mut total_narrowed = 0u32;

            for (ci, chain) in chains.iter().enumerate() {
                if banned.contains(&ci) {
                    continue;
                }
                let saved_insts = self.insts.len();
                let saved_types = self.types.len();
                let saved_consts = self.consts.len();
                let (s, chain_repl, chain_narrow, chain_narrowed) = self.try_narrow_chain(chain);
                let emitted: usize = s.after.values().map(Vec::len).sum::<usize>()
                    + s.phi_after.values().map(Vec::len).sum::<usize>();
                let dead_count = chain.wide.len() + chain_repl.len();
                if chain_narrowed == 0 || (guard && emitted > dead_count) {
                    self.insts.truncate(saved_insts);
                    self.types.truncate(saved_types);
                    self.type_ids.retain(|_, id| (*id as usize) < saved_types);
                    self.consts.truncate(saved_consts);
                    self.const_ids.retain(|_, id| (*id as usize) < saved_consts);
                    continue;
                }
                for (at, list) in s.after {
                    all_after.entry(at).or_default().extend(list);
                }
                for (at, list) in s.phi_after {
                    all_phi_after.entry(at).or_default().extend(list);
                }
                all_repl.extend(s.phi_repl);
                all_repl.extend(chain_repl);
                all_narrow_truncs.extend(chain_narrow);
                accepted.push(ci);
                total_narrowed += chain_narrowed;
            }

            if accepted.is_empty() {
                self.restore_snapshot(saved.0, saved.1, saved.2, saved.3);
                return Diet { narrowed: 0, reverted: true };
            }

            self.apply_narrowed(&all_after, &all_phi_after, &all_repl, &all_narrow_truncs);
            // (the 64-bit instructions now unread leave their blocks, as DEAD would drop them)
            let live = self.live_instructions(&[], &reached);
            for (b, blk) in self.blocks.iter_mut().enumerate() {
                if reached[b] {
                    blk.body.retain(|&i| live[i as usize]);
                    blk.phis.retain(|&i| live[i as usize]);
                }
            }

            if !guard {
                self.drop_unused_functions();
                self.drop_unused_tables();
                return Diet { narrowed: total_narrowed, reverted: false };
            }

            let count_ok = self.written_count(&reached) <= before_count;
            let pressure = self.try_pressure();
            if count_ok
                && let Some(p) = &pressure
                && p.max.div_ceil(2) <= before_regs
            {
                self.drop_unused_functions();
                self.drop_unused_tables();
                return Diet { narrowed: total_narrowed, reverted: false };
            }

            // If `max_live` grew, drop any accepted chains touching peak blocks and retry.
            let mut dropped_any = false;
            if round + 1 < MAX_GUARD_RETRIES
                && let Some(p) = pressure
                && p.max.div_ceil(2) > before_regs
            {
                let peak_blocks: HashSet<usize> = p
                    .peak
                    .iter()
                    .enumerate()
                    .filter(|&(_, &pk)| pk.div_ceil(2) > before_regs)
                    .map(|(b, _)| b)
                    .collect();
                for &ci in &accepted {
                    if chains[ci].blocks.iter().any(|b| peak_blocks.contains(b)) {
                        dropped_any |= banned.insert(ci);
                    }
                }
            }

            if dropped_any {
                self.restore_snapshot(saved.0.clone(), saved.1.clone(), saved.2, saved.3);
            } else {
                self.restore_snapshot(saved.0, saved.1, saved.2, saved.3);
                return Diet { narrowed: 0, reverted: true };
            }
        }

        self.restore_snapshot(saved.0, saved.1, saved.2, saved.3);
        Diet { narrowed: 0, reverted: true }
    }

    fn restore_snapshot(
        &mut self,
        insts: Vec<super::Inst>,
        blocks: Vec<super::Block>,
        types: usize,
        consts: usize,
    ) {
        self.insts = insts;
        self.blocks = blocks;
        self.types.truncate(types);
        self.type_ids.retain(|_, id| (*id as usize) < types);
        self.consts.truncate(consts);
        self.const_ids.retain(|_, id| (*id as usize) < consts);
    }

    /// The instructions written in the blocks reached from the entry.
    fn written_count(&self, reached: &[bool]) -> usize {
        self.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| reached[*b])
            .map(|(_, blk)| blk.phis.len() + blk.body.len())
            .sum()
    }

    /// Connected components of `trunc`s of 64-bit instructions (to 32 bits or fewer) whose halves
    /// can be made and whose 64-bit sources die once every such `trunc` reads them instead.
    fn narrowable_chains(&self, i64t: Ty, reached: &[bool]) -> Vec<Chain> {
        let mut readers: HashMap<u32, Vec<u32>> = HashMap::default();
        let mut inst_block: HashMap<u32, usize> = HashMap::default();
        let mut wide: Vec<u32> = Vec::new();
        let mut truncs: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                inst_block.insert(i, b);
                let inst = &self.insts[i as usize];
                super::for_each_operand(&inst.op, |v| {
                    if let V::Inst(j) = v {
                        readers.entry(j).or_default().push(i);
                    }
                });
                if inst.ty == i64t {
                    wide.push(i);
                }
                if let Op::Cast(Cast::Trunc, V::Inst(x)) = inst.op
                    && self.insts[x as usize].ty == i64t
                    && self.int_bits(inst.ty).is_some_and(|b| b <= 32)
                {
                    truncs.push(i);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                // (a branch on a 64-bit value keeps it)
                readers.entry(c).or_default().push(u32::MAX);
            }
        }
        if truncs.is_empty() {
            return Vec::new();
        }
        let can = self.can_half_map(&wide, &readers);
        let mut ok: HashSet<u32> = truncs
            .iter()
            .copied()
            .filter(|&t| self.val_can_half(self.trunc_source(t), Half::Lo, &can))
            .collect();
        // The 64-bit instructions that die: every reader a rewritten trunc or one that dies.
        let mut dies: HashSet<u32> = wide.iter().copied().collect();
        loop {
            let before = dies.len();
            let kept: HashSet<u32> = dies
                .iter()
                .copied()
                .filter(|i| {
                    readers
                        .get(i)
                        .is_none_or(|rs| rs.iter().all(|r| ok.contains(r) || dies.contains(r)))
                })
                .collect();
            dies = kept;
            ok.retain(|&t| match self.trunc_source(t) {
                V::Inst(x) => dies.contains(&x),
                _ => true,
            });
            if dies.len() == before {
                break;
            }
        }
        truncs.retain(|t| ok.contains(t));
        if truncs.is_empty() {
            return Vec::new();
        }

        // Partition `dies ∪ truncs` into isolated connected components via Union-Find.
        let mut parent: HashMap<u32, u32> = HashMap::with_capacity(dies.len() + truncs.len());
        for &w in &dies {
            parent.insert(w, w);
        }
        for &t in &truncs {
            parent.insert(t, t);
        }
        for &w in &dies {
            super::for_each_operand(&self.insts[w as usize].op, |v| {
                if let V::Inst(j) = v
                    && dies.contains(&j)
                {
                    uf_union(&mut parent, w, j);
                }
            });
        }
        for &t in &truncs {
            if let V::Inst(x) = self.trunc_source(t)
                && dies.contains(&x)
            {
                uf_union(&mut parent, t, x);
            }
        }

        let mut comps: HashMap<u32, Chain> = HashMap::default();
        for &t in &truncs {
            let root = uf_find(&mut parent, t);
            let entry = comps.entry(root).or_insert_with(|| Chain {
                truncs: Vec::new(),
                wide: Vec::new(),
                blocks: HashSet::new(),
            });
            entry.truncs.push(t);
            if let Some(&blk) = inst_block.get(&t) {
                entry.blocks.insert(blk);
            }
        }
        for &w in &wide {
            if !dies.contains(&w) {
                continue;
            }
            let root = uf_find(&mut parent, w);
            if let Some(entry) = comps.get_mut(&root) {
                entry.wide.push(w);
                if let Some(&blk) = inst_block.get(&w) {
                    entry.blocks.insert(blk);
                }
            }
        }
        let mut out: Vec<Chain> = comps.into_values().collect();
        out.sort_unstable_by_key(|c| c.truncs[0]);
        out
    }

    fn trunc_source(&self, t: u32) -> V {
        let Op::Cast(Cast::Trunc, x) = self.insts[t as usize].op else {
            unreachable!("a trunc")
        };
        x
    }

    fn val_can_half(&self, v: V, h: Half, can: &HashMap<u32, [bool; 2]>) -> bool {
        match v {
            V::Inst(j) => can.get(&j).is_some_and(|pair| pair[h.idx()]),
            _ => self.int_k(v).is_some(),
        }
    }

    /// Greatest-fixpoint analysis over all reached 64-bit instructions (`wide`), including
    /// loop-carried `Op::Phi` cycles and `Op::Select`.
    fn can_half_map(&self, wide: &[u32], readers: &HashMap<u32, Vec<u32>>) -> HashMap<u32, [bool; 2]> {
        let mut can: HashMap<u32, [bool; 2]> = wide.iter().map(|&i| (i, [true, true])).collect();
        let mut worklist: VecDeque<u32> = wide.iter().copied().collect();
        let mut in_queue: HashSet<u32> = wide.iter().copied().collect();

        while let Some(i) = worklist.pop_front() {
            in_queue.remove(&i);
            let old = can[&i];
            let mut next = old;
            for h in [Half::Lo, Half::Hi] {
                if !next[h.idx()] {
                    continue;
                }
                let ok = match &self.insts[i as usize].op {
                    Op::Cast(Cast::ZExt | Cast::SExt, x) => {
                        self.int_bits(self.type_of(*x)).is_some_and(|b| b <= 32)
                    }
                    Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => {
                        self.val_can_half(*a, h, &can) && self.val_can_half(*b, h, &can)
                    }
                    Op::Bin(Bin::Add | Bin::Sub, a, b) => match h {
                        Half::Lo => {
                            self.val_can_half(*a, Half::Lo, &can)
                                && self.val_can_half(*b, Half::Lo, &can)
                        }
                        Half::Hi => {
                            self.val_can_half(*a, Half::Hi, &can)
                                && self.val_can_half(*b, Half::Hi, &can)
                                && self.val_can_half(*a, Half::Lo, &can)
                                && self.val_can_half(*b, Half::Lo, &can)
                        }
                    },
                    Op::Bin(Bin::Mul, a, b) => {
                        h == Half::Lo
                            && self.val_can_half(*a, Half::Lo, &can)
                            && self.val_can_half(*b, Half::Lo, &can)
                    }
                    Op::Bin(op @ (Bin::Shl | Bin::LShr | Bin::AShr), a, k) => match self.int_k(*k) {
                        Some((_, k)) if k < 64 => {
                            let (lo, hi) = shift_needs(*op, k as u32, h);
                            (!lo || self.val_can_half(*a, Half::Lo, &can))
                                && (!hi || self.val_can_half(*a, Half::Hi, &can))
                        }
                        _ => false,
                    },
                    Op::Select(_, t, f) => {
                        self.val_can_half(*t, h, &can) && self.val_can_half(*f, h, &can)
                    }
                    Op::Phi(inc) => {
                        !inc.is_empty() && inc.iter().all(|&(x, _)| self.val_can_half(x, h, &can))
                    }
                    _ => false,
                };
                next[h.idx()] = ok;
            }
            if next != old {
                can.insert(i, next);
                if let Some(rs) = readers.get(&i) {
                    for &r in rs {
                        if can.contains_key(&r) && in_queue.insert(r) {
                            worklist.push_back(r);
                        }
                    }
                }
            }
        }
        can
    }

    /// Tentatively narrow one chain (appends new 32-bit insts/types/consts only; does not
    /// mutate existing instructions or blocks so rollback is O(1) truncate).
    fn try_narrow_chain(&mut self, chain: &Chain) -> (Halves, Vec<(V, V)>, Vec<(u32, V)>, u32) {
        let mut s = Halves {
            i32t: self.int(32),
            i1t: self.int(1),
            made: HashMap::default(),
            after: HashMap::default(),
            phi_after: HashMap::default(),
            phi_repl: HashMap::default(),
            pending_phis: Vec::new(),
        };
        let mut repl: Vec<(V, V)> = Vec::new();
        let mut narrow_truncs: Vec<(u32, V)> = Vec::new();
        let mut narrowed = 0u32;
        for &t in &chain.truncs {
            let x = self.trunc_source(t);
            let Some(lo) = self.half_of(&mut s, x, Half::Lo) else {
                continue;
            };
            narrowed += 1;
            if self.insts[t as usize].ty == s.i32t {
                repl.push((V::Inst(t), lo));
            } else {
                narrow_truncs.push((t, lo));
            }
        }
        // Populate deferred 32-bit phi incoming edges now that all non-phi DAG nodes exist.
        let mut built_phis: Vec<(u32, Half, u32)> = Vec::new();
        while let Some((orig_i, h, phi_id, inc)) = s.pending_phis.pop() {
            let mut half_inc = Vec::with_capacity(inc.len());
            for (v_in, pred_blk) in inc {
                let Some(hv) = self.half_of(&mut s, v_in, h) else {
                    return (s, Vec::new(), Vec::new(), 0);
                };
                half_inc.push((hv, pred_blk));
            }
            self.insts[phi_id as usize].op = Op::Phi(half_inc);
            built_phis.push((orig_i, h, phi_id));
        }
        // Fold uniform self-cycles (e.g. `phi(0, or(phi, 0)) -> 0` or `phi(0, phi) -> 0`) to a fixpoint.
        let mut folded: HashSet<u32> = HashSet::new();
        loop {
            let mut changed = false;
            for &(orig_i, h, phi_id) in &built_phis {
                if folded.contains(&phi_id) {
                    continue;
                }
                let placeholder = V::Inst(phi_id);
                let Op::Phi(ref inc) = self.insts[phi_id as usize].op else {
                    continue;
                };
                let mut unique: Option<V> = None;
                let mut uniform = true;
                for &(hv, _) in inc {
                    let rv = resolve_val(&s.phi_repl, hv);
                    if rv == placeholder {
                        continue;
                    }
                    // Also treat trivial identity ops like `or(placeholder, 0)` / `add(placeholder, 0)` as self.
                    let is_self_id = match rv {
                        V::Inst(id) => match self.insts[id as usize].op {
                            Op::Bin(Bin::Or | Bin::Xor | Bin::Add | Bin::Sub, a, b) => {
                                let ra = resolve_val(&s.phi_repl, a);
                                let rb = resolve_val(&s.phi_repl, b);
                                (ra == placeholder && self.int_k(rb).is_some_and(|(_, k)| k == 0))
                                    || (rb == placeholder && self.int_k(ra).is_some_and(|(_, k)| k == 0))
                            }
                            _ => false,
                        },
                        _ => false,
                    };
                    if is_self_id {
                        continue;
                    }
                    match unique {
                        None => unique = Some(rv),
                        Some(u) if u == rv => {}
                        Some(_) => {
                            uniform = false;
                            break;
                        }
                    }
                }
                if uniform
                    && let Some(u) = unique
                {
                    s.made.insert((orig_i, h), Some(u));
                    s.phi_repl.insert(placeholder, u);
                    folded.insert(phi_id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for &(orig_i, _, phi_id) in &built_phis {
            if !folded.contains(&phi_id) {
                if let Op::Phi(ref mut inc) = self.insts[phi_id as usize].op {
                    for (hv, _) in inc.iter_mut() {
                        *hv = resolve_val(&s.phi_repl, *hv);
                    }
                }
                s.phi_after.entry(orig_i).or_default().push(phi_id);
            }
        }
        for (_, v) in &mut repl {
            *v = resolve_val(&s.phi_repl, *v);
        }
        for (_, v) in &mut narrow_truncs {
            *v = resolve_val(&s.phi_repl, *v);
        }
        (s, repl, narrow_truncs, narrowed)
    }

    /// Commit accepted chains: rewrite narrow truncs, splice `phi_after` into `blk.phis` and
    /// `after` into `blk.body`, and apply transitive operand replacements.
    fn apply_narrowed(
        &mut self,
        after: &HashMap<u32, Vec<u32>>,
        phi_after: &HashMap<u32, Vec<u32>>,
        repl: &HashMap<V, V>,
        narrow_truncs: &[(u32, V)],
    ) {
        for &(t, lo) in narrow_truncs {
            self.insts[t as usize].op = Op::Cast(Cast::Trunc, resolve_val(repl, lo));
        }
        for blk in &mut self.blocks {
            if blk.phis.iter().any(|i| phi_after.contains_key(i)) {
                let mut phis = Vec::with_capacity(blk.phis.len());
                for &i in &blk.phis {
                    phis.push(i);
                    if let Some(made) = phi_after.get(&i) {
                        phis.extend_from_slice(made);
                    }
                }
                blk.phis = phis;
            }
            if blk.body.iter().any(|i| after.contains_key(i)) {
                let mut body = Vec::with_capacity(blk.body.len());
                for &i in &blk.body {
                    body.push(i);
                    if let Some(made) = after.get(&i) {
                        body.extend_from_slice(made);
                    }
                }
                blk.body = body;
            }
        }
        if !repl.is_empty() {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| resolve_val(repl, v));
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve_val(repl, c), t, f));
                }
            }
        }
    }

    /// Half `h` of the 64-bit value `v` as a 32-bit value, made beside `v` (`None` where
    /// [`Module::can_half_map`] says no). Cycle-safe for 64-bit `Op::Phi` loops.
    fn half_of(&mut self, s: &mut Halves, v: V, h: Half) -> Option<V> {
        let V::Inst(i) = v else {
            let (_, k) = self.int_k(v)?;
            return Some(self.i32(match h {
                Half::Lo => k as u32,
                Half::Hi => (k >> 32) as u32,
            }));
        };
        if let Some(&made) = s.made.get(&(i, h)) {
            return made.map(|x| resolve_val(&s.phi_repl, x));
        }

        enum WideOp {
            Cast(Cast, V),
            Bin(Bin, V, V),
            Select(V, V, V),
            Phi(Vec<(V, usize)>),
            Other,
        }
        let op = match &self.insts[i as usize].op {
            Op::Cast(c, x) => WideOp::Cast(*c, *x),
            Op::Bin(op, a, b) => WideOp::Bin(*op, *a, *b),
            Op::Select(c, t, f) => WideOp::Select(*c, *t, *f),
            Op::Phi(inc) => WideOp::Phi(inc.clone()),
            _ => WideOp::Other,
        };

        if let WideOp::Phi(inc) = op {
            if inc.is_empty() {
                s.made.insert((i, h), None);
                return None;
            }
            // Defer incoming-edge population to `try_narrow_chain`'s worklist so callers along
            // the back-edge (`next = op(phi, ...)`) never re-enter themselves mid-recursion.
            let phi_id = self.append_inst(super::Inst {
                ty: s.i32t,
                op: Op::Phi(Vec::new()),
            });
            let placeholder = V::Inst(phi_id);
            s.made.insert((i, h), Some(placeholder));
            s.pending_phis.push((i, h, phi_id, inc));
            return Some(placeholder);
        }

        // Guard against any non-Phi cycle before recursing.
        s.made.insert((i, h), None);
        let zero = self.i32(0);
        let made = match op {
            WideOp::Cast(c @ (Cast::ZExt | Cast::SExt), x) => {
                let bits = self.int_bits(self.type_of(x))?;
                if bits > 32 {
                    return None;
                }
                let lo = if bits == 32 {
                    x
                } else {
                    self.made(s, i, s.i32t, Op::Cast(c, x))
                };
                match (h, c) {
                    (Half::Lo, _) => Some(lo),
                    (Half::Hi, Cast::ZExt) => Some(zero),
                    (Half::Hi, _) => {
                        let k31 = self.i32(31);
                        Some(self.made_bin(s, i, Bin::AShr, lo, k31))
                    }
                }
            }
            WideOp::Bin(op @ (Bin::And | Bin::Or | Bin::Xor | Bin::Mul), a, b)
                if h == Half::Lo || op != Bin::Mul =>
            {
                let x = self.half_of(s, a, h)?;
                let y = self.half_of(s, b, h)?;
                let x = resolve_val(&s.phi_repl, x);
                let y = resolve_val(&s.phi_repl, y);
                Some(self.made_bin(s, i, op, x, y))
            }
            WideOp::Bin(op @ (Bin::Add | Bin::Sub), a, b) => {
                let la = self.half_of(s, a, Half::Lo)?;
                let lb = self.half_of(s, b, Half::Lo)?;
                let la = resolve_val(&s.phi_repl, la);
                let lb = resolve_val(&s.phi_repl, lb);
                match h {
                    Half::Lo => Some(self.made_bin(s, i, op, la, lb)),
                    Half::Hi => {
                        let ha = self.half_of(s, a, Half::Hi)?;
                        let hb = self.half_of(s, b, Half::Hi)?;
                        let ha = resolve_val(&s.phi_repl, ha);
                        let hb = resolve_val(&s.phi_repl, hb);
                        let high = self.made_bin(s, i, op, ha, hb);
                        // add: the low sum wrapped (below an addend); sub: a borrow (lo a <u lo b).
                        let (p, q) = if op == Bin::Add {
                            let lo = self.half_of(s, v, Half::Lo)?;
                            (resolve_val(&s.phi_repl, lo), la)
                        } else {
                            (la, lb)
                        };
                        let carry = self.made_carry(s, i, p, q);
                        Some(self.made_bin(s, i, op, high, carry))
                    }
                }
            }
            WideOp::Bin(op @ (Bin::Shl | Bin::LShr | Bin::AShr), a, k) => {
                let (_, k) = self.int_k(k)?;
                if k >= 64 {
                    return None;
                }
                let (need_lo, need_hi) = shift_needs(op, k as u32, h);
                // (a half the result does not read is never made: zero stands in)
                let lo = if need_lo {
                    self.half_of(s, a, Half::Lo)?
                } else {
                    zero
                };
                let hi = if need_hi {
                    self.half_of(s, a, Half::Hi)?
                } else {
                    zero
                };
                let lo = resolve_val(&s.phi_repl, lo);
                let hi = resolve_val(&s.phi_repl, hi);
                Some(self.shifted_half(s, i, op, lo, hi, k as u32, h))
            }
            WideOp::Select(cond, t, f) => {
                let ht = self.half_of(s, t, h)?;
                let hf = self.half_of(s, f, h)?;
                let ht = resolve_val(&s.phi_repl, ht);
                let hf = resolve_val(&s.phi_repl, hf);
                if ht == hf {
                    Some(ht)
                } else {
                    Some(self.made(s, i, s.i32t, Op::Select(cond, ht, hf)))
                }
            }
            _ => None,
        };
        s.made.insert((i, h), made);
        made
    }

    /// Half `h` of `op(a, k)` for a 64-bit `a` of halves `lo`, `hi` and `0 <= k < 64`.
    fn shifted_half(&mut self, s: &mut Halves, at: u32, op: Bin, lo: V, hi: V, k: u32, h: Half) -> V {
        let zero = self.i32(0);
        let kk = |m: &mut Self, k: u32| m.i32(k);
        if k == 0 {
            return if h == Half::Lo { lo } else { hi };
        }
        // The high half's fill from the left: zeros, or its sign.
        let fill = |m: &mut Self, s: &mut Halves| {
            if op == Bin::AShr {
                let k31 = m.i32(31);
                m.made_bin(s, at, Bin::AShr, hi, k31)
            } else {
                zero
            }
        };
        match (op, h) {
            (Bin::Shl, Half::Lo) if k < 32 => {
                let k = kk(self, k);
                self.made_bin(s, at, Bin::Shl, lo, k)
            }
            (Bin::Shl, Half::Lo) => zero,
            (Bin::Shl, Half::Hi) if k < 32 => {
                let (k1, k2) = (kk(self, k), kk(self, 32 - k));
                let up = self.made_bin(s, at, Bin::Shl, hi, k1);
                let carried = self.made_bin(s, at, Bin::LShr, lo, k2);
                self.made_bin(s, at, Bin::Or, up, carried)
            }
            (Bin::Shl, Half::Hi) if k == 32 => lo,
            (Bin::Shl, Half::Hi) => {
                let k = kk(self, k - 32);
                self.made_bin(s, at, Bin::Shl, lo, k)
            }
            (_, Half::Lo) if k < 32 => {
                let (k1, k2) = (kk(self, k), kk(self, 32 - k));
                let down = self.made_bin(s, at, Bin::LShr, lo, k1);
                let carried = self.made_bin(s, at, Bin::Shl, hi, k2);
                self.made_bin(s, at, Bin::Or, down, carried)
            }
            (_, Half::Lo) if k == 32 => hi,
            (_, Half::Lo) => {
                let k = kk(self, k - 32);
                self.made_bin(s, at, op, hi, k)
            }
            (_, Half::Hi) if k < 32 => {
                let k = kk(self, k);
                self.made_bin(s, at, op, hi, k)
            }
            (_, Half::Hi) => fill(self, s),
        }
    }

    /// `zext(p <u q)` to 32 bits, made after `at`.
    fn made_carry(&mut self, s: &mut Halves, at: u32, p: V, q: V) -> V {
        if let (Some((_, p)), Some((_, q))) = (self.int_k(p), self.int_k(q)) {
            return self.i32(u32::from(p < q));
        }
        if self.int_k(q) == Some((32, 0)) {
            return self.i32(0);
        }
        let below = self.made(s, at, s.i1t, Op::Cmp(pred::IULT, p, q));
        self.made(s, at, s.i32t, Op::Cast(Cast::ZExt, below))
    }

    /// `op(a, b)` on 32 bits made after `at`, or its value where constants or an identity
    /// give it.
    fn made_bin(&mut self, s: &mut Halves, at: u32, op: Bin, a: V, b: V) -> V {
        let (ka, kb) = (self.int_k(a).map(|k| k.1 as u32), self.int_k(b).map(|k| k.1 as u32));
        if let (Some(x), Some(y)) = (ka, kb) {
            return self.i32(match op {
                Bin::And => x & y,
                Bin::Or => x | y,
                Bin::Xor => x ^ y,
                Bin::Add => x.wrapping_add(y),
                Bin::Sub => x.wrapping_sub(y),
                Bin::Mul => x.wrapping_mul(y),
                Bin::Shl => x << y,
                Bin::LShr => x >> y,
                Bin::AShr => ((x as i32) >> y) as u32,
                _ => unreachable!("not made"),
            });
        }
        match (op, ka, kb) {
            (Bin::Or | Bin::Xor | Bin::Add, Some(0), _) => return b,
            (Bin::Or | Bin::Xor | Bin::Add | Bin::Sub | Bin::Shl | Bin::LShr | Bin::AShr, _, Some(0)) => {
                return a;
            }
            (Bin::And | Bin::Mul | Bin::Shl | Bin::LShr | Bin::AShr, Some(0), _) | (Bin::And | Bin::Mul, _, Some(0)) => {
                return self.i32(0);
            }
            (Bin::And, Some(u32::MAX), _) | (Bin::Mul, Some(1), _) => return b,
            (Bin::And, _, Some(u32::MAX)) | (Bin::Mul, _, Some(1)) => return a,
            _ => {}
        }
        self.made(s, at, s.i32t, Op::Bin(op, a, b))
    }

    fn made(&mut self, s: &mut Halves, at: u32, ty: Ty, op: Op) -> V {
        let i = self.append_inst(super::Inst { ty, op });
        s.after.entry(at).or_default().push(i);
        V::Inst(i)
    }
}

#[path = "rt_diet_tests.rs"]
#[cfg(test)]
mod rt_diet_tests;
