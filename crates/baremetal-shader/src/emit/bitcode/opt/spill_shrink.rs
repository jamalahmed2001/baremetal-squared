//! [`SPILL_SHRINK`](super::SPILL_SHRINK) (Wave 9-5, `BAREMETAL_SHADER_SPILL_SHRINK=1`, off by
//! default): the console's compiler computes a lane's arithmetic early, for latency, on a
//! budget of 256 VGPRs, and the lowering emits it where the console code has it. Translated,
//! each result is a per-thread value live from its definition to its far reader, beside the
//! operands the reader's neighbours still need. [`REMAT`](super::REMAT) copies only values that
//! are live through busy blocks without being read there, and [`SINK_D`](super::SINK_D) moves
//! reads (and the address arithmetic of a read it moved); neither moves the arithmetic on
//! lane values (`D` in the census, most of the heaviest programs' peak) inside a block, nor
//! across blocks on its own. Where a program's estimated pressure ([`Module::max_live`]) is
//! above [`GATE`], this pass moves (never copies) a pure operation to just before its first
//! reader in the nearest block that dominates every reader (in its own block: further down),
//! when the registers its operands then keep live up to there are no more than its own: each
//! operand is read again at or after the new place, or is live after its block.
//!
//! Exact, for each thread:
//! - Only pure operations move: arithmetic, compares, casts, selects, extracts, addresses,
//!   and calls of `ReadNone` functions, never a derivative, a wave or quad operation, a
//!   handle, a constant buffer read (its handle may be a dynamic heap index marked uniform,
//!   uniform only where the lanes that ran it run together), `getDimensions` or an attribute
//!   evaluation. A pure operation reads no memory, so no store, atomic,
//!   barrier or other call it passes can change its result, and it changes nothing itself.
//! - The new place is dominated by the old one and dominates every reader; every operand of
//!   what moved dominates its new place (checked after the pass, [`Module::shrink_sound`]).
//!   The operands are the same SSA values, so the result is the same, NaNs and poison alike.
//! - The new place never runs more often than the old one: never in a loop deeper than the
//!   old block's, nor in a block that can run again without it
//!   ([`Module::runs_again_without`]). A thread that runs the new place ran the old one before
//!   it with the same operands, so an operation with undefined cases (a division by zero) is
//!   undefined at the new place only where it was at the old one; where a reader no longer
//!   runs the operation does not run either.
//! - A value read from a block not reached from the entry never moves.
//!
//! The pass keeps its work only if the program's peak in whole 32-bit registers
//! ([`Module::max_live`]) drops and the sum of the blocks' peaks drops. It runs before [`SINK_D`](super::SINK_D),
//! whose reads can then follow their readers down.

use super::super::{FxHashMap, FxHashSet};

use super::super::census::Pressure;
use super::super::{Const, Module, Op, Term, V, for_each_operand};
use super::sink::common_dominator;
use super::{Effect, Tree, dominates};

/// Programs whose estimated peak ([`Module::max_live`]) is at most this many 32-bit registers
/// are left alone by [`SPILL_SHRINK`]: the host's budget.
const GATE: u32 = 128;
/// Pixel shader gate for W12-317 Part 3B (`BAREMETAL_SHADER_PS_OPT_V1`): run intra-block
/// pressure-reducing sinking on any pixel shader with `max_live > 96`.
const PS_OPT_GATE: u32 = 96;
/// Maximum nodes in a single exclusive pure/read expression tree moved together in Part 3B.
const PS_OPT_MAX_TREE: usize = 24;
/// Read-only SRV texture/buffer reads eligible for strictly intra-block sinking when no
/// fence (store, atomic, barrier, discard, or `Effect::Writes` call) intervenes.
const PS_OPT_SRV_READS: [&str; 10] = [
    "dx.op.textureLoad.",
    "dx.op.sampleLevel.",
    "dx.op.sampleGrad.",
    "dx.op.textureGather.",
    "dx.op.sample.",
    "dx.op.sampleBias.",
    "dx.op.sampleCmp.",
    "dx.op.calculateLOD.",
    "dx.op.rawBufferLoad.",
    "dx.op.bufferLoad.",
];
/// Passes over the program: an operation that moved down to its reader lets the operations
/// that made its operands follow it in the next pass.
const ROUNDS: usize = 3;
/// Pure calls that never move (by name stem): handles, sizes, wave and quad operations,
/// attribute evaluations (which may read their quad), and constant buffer reads: a read
/// through a dynamic heap handle marked uniform must not cross a reconvergence (a loop's
/// exit), where lanes that ran it with distinct indices join.
const KEPT_CALLS: [&str; 8] = [
    "dx.op.createHandle",
    "dx.op.cbufferLoadLegacy",
    "dx.op.annotateHandle",
    "dx.op.getDimensions",
    "dx.op.wave",
    "dx.op.quad",
    "dx.op.eval",
    "dx.op.attributeAtVertex",
];

#[cfg(test)]
thread_local! {
    /// A test's [`GATE`], for its thread only.
    static TEST_GATE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

fn gate() -> u32 {
    #[cfg(test)]
    if let Some(gate) = TEST_GATE.get() {
        return gate;
    }
    GATE
}

/// Runs `f` with the pass's gate at `gate` registers (`0`: every program), on this thread.
#[cfg(test)]
pub(super) fn with_gate<R>(gate: u32, f: impl FnOnce() -> R) -> R {
    let before = TEST_GATE.replace(Some(gate));
    let result = f();
    TEST_GATE.set(before);
    result
}

/// Who reads a value.
#[derive(Clone, Copy)]
enum User {
    /// An instruction, wherever it now is.
    Inst(u32),
    /// The end of a block: its branch, or a join's input from it (`usize::MAX`: a block not
    /// reached from the entry).
    End(usize),
}

/// What the pass knows of the program while it moves instructions.
struct Facts<'a> {
    tree: Tree,
    /// Per block: its depth in the dominator tree.
    dom_depth: Vec<u32>,
    /// Per block: how many natural loops hold it.
    loop_depth: Vec<u32>,
    effects: Vec<Effect>,
    /// Per instruction: the block that holds it now (`usize::MAX`: none reached).
    home: Vec<usize>,
    /// Per instruction: its index in its block's body now.
    pos: Vec<usize>,
    /// Per instruction: who reads it.
    users: Vec<Vec<User>>,
    /// Per block: liveness snapshot at the start of the round.
    pressure: &'a Pressure,
}

impl Module {
    /// See the module's documentation. Whether the module changed.
    #[cfg(test)]
    pub(super) fn spill_shrink(&mut self) -> bool {
        self.spill_shrink_with(&mut None)
    }

    /// See the module's documentation, reusing and updating a cached [`Pressure`] across passes.
    pub(super) fn spill_shrink_with(&mut self, pressure: &mut Option<Pressure>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let before = match pressure.take() {
            Some(p) => p,
            None => match self.try_pressure() {
                Some(p) => p,
                None => return false,
            },
        };
        if before.max.div_ceil(2) <= gate() {
            *pressure = Some(before);
            return false;
        }
        let regs_before = before.max.div_ceil(2);
        let sum_before: u64 = before.peak.iter().map(|&p| u64::from(p)).sum();
        let saved = self.blocks.clone();
        let mut moved = FxHashSet::default();
        for round in 0..ROUNDS {
            crate::budget::check();
            let round_pressure;
            let p_ref = if round == 0 {
                &before
            } else {
                let Some(p) = self.try_pressure() else {
                    self.blocks = saved;
                    *pressure = Some(before);
                    return false;
                };
                round_pressure = p;
                &round_pressure
            };
            let mut facts = self.shrink_facts(p_ref);
            let order: Vec<u32> = facts
                .tree
                .order
                .iter()
                .flat_map(|&b| self.blocks[b].body.iter().copied())
                .collect();
            let mut changed = false;
            // (last first: an operation moved down to its reader before the operations that
            // made its operands are looked at, which may then follow it)
            for &p in order.iter().rev() {
                crate::budget::tick();
                if self.shrinkable(p, &facts.effects) && self.shrink_one(&mut facts, p) {
                    moved.insert(p);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if moved.is_empty() {
            *pressure = Some(before);
            return false;
        }
        let sound = self.shrink_sound(&moved);
        debug_assert!(sound, "a moved operation does not dominate its readers");
        if !sound {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        }
        let Some(after) = self.try_pressure() else {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        };
        let sum_after: u64 = after.peak.iter().map(|&p| u64::from(p)).sum();
        // (whole registers: a half-register gain the driver cannot use is no gain)
        if after.max.div_ceil(2) >= regs_before || sum_after >= sum_before {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        }
        *pressure = Some(after);
        true
    }

    fn shrink_facts<'a>(&self, pressure: &'a Pressure) -> Facts<'a> {
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut dom_depth = vec![0; n];
        for &b in tree.order.iter().skip(1) {
            dom_depth[b] = dom_depth[tree.idom[b]] + 1;
        }
        let loop_depth = self.loop_depths(&tree);
        let effects = self.effects();
        let mut reached = vec![false; n];
        for &b in &tree.order {
            reached[b] = true;
        }
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut pos = vec![0; self.insts.len()];
        let mut users = vec![Vec::new(); self.insts.len()];
        for b in 0..n {
            let block = &self.blocks[b];
            // (what a block not reached reads stays where it is: `End(usize::MAX)`)
            let at = |i: u32| if reached[b] { User::Inst(i) } else { User::End(usize::MAX) };
            if reached[b] {
                for &i in block.phis.iter().chain(&block.body) {
                    home[i as usize] = b;
                }
                for (k, &i) in block.body.iter().enumerate() {
                    pos[i as usize] = k;
                }
            }
            for &i in &block.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        users[x as usize].push(at(i));
                    }
                });
            }
            for &phi in &block.phis {
                let Op::Phi(args) = &self.insts[phi as usize].op else { continue };
                for &(v, from) in args {
                    if let V::Inst(x) = v {
                        let end = if reached[b] && reached.get(from).copied().unwrap_or(false) {
                            from
                        } else {
                            usize::MAX
                        };
                        users[x as usize].push(User::End(end));
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = block.term {
                users[x as usize].push(User::End(if reached[b] { b } else { usize::MAX }));
            }
        }
        Facts { tree, dom_depth, loop_depth, effects, home, pos, users, pressure }
    }

    /// Whether `id` is an operation the pass may move (see the module's documentation).
    fn shrinkable(&self, id: u32, effects: &[Effect]) -> bool {
        match &self.insts[id as usize].op {
            Op::Bin(..)
            | Op::Cmp(..)
            | Op::Cast(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Call(f, args) => {
                let name = &self.funcs[*f as usize].name;
                effects[*f as usize] == Effect::Pure
                    && !self.reads_quad(*f, args)
                    && !KEPT_CALLS.iter().any(|stem| name.starts_with(stem))
            }
            _ => false,
        }
    }

    /// Moves the pure operation `p` to just before its first reader in the nearest block that
    /// dominates every reader and runs no more often than `p`'s, when the registers its
    /// operands then keep live up to there are no more than its own. Whether it moved.
    fn shrink_one(&mut self, facts: &mut Facts<'_>, p: u32) -> bool {
        let from = facts.home[p as usize];
        if from == usize::MAX || facts.users[p as usize].is_empty() {
            return false;
        }
        let mut readers = Vec::new();
        let mut to = usize::MAX;
        for &u in &facts.users[p as usize] {
            crate::budget::tick();
            let b = match u {
                User::Inst(x) => {
                    readers.push(x);
                    facts.home[x as usize]
                }
                User::End(b) => b,
            };
            if b == usize::MAX {
                return false;
            }
            to = if to == usize::MAX {
                b
            } else {
                common_dominator(&facts.tree.idom, &facts.dom_depth, to, b)
            };
        }
        if !dominates(&facts.tree.idom, from, to) {
            return false;
        }
        // (never into a loop deeper than `p`'s block, nor into one that runs without it)
        while to != from
            && (facts.loop_depth[to] > facts.loop_depth[from]
                || self.runs_again_without(to, from))
        {
            to = facts.tree.idom[to];
        }
        // (the first reader's index in `b`, or the end of `b`)
        let first = |m: &Module, facts: &Facts<'_>, b: usize| {
            readers
                .iter()
                .inspect(|_| crate::budget::tick())
                .filter(|&&x| facts.home[x as usize] == b)
                .map(|&x| facts.pos[x as usize])
                .min()
                .unwrap_or(m.blocks[b].body.len())
        };
        let at = first(&*self, &*facts, to);
        // (nothing between `p` and its first reader: no gain)
        if to == from && at <= facts.pos[p as usize] + 1 {
            return false;
        }
        let mut operands = Vec::new();
        for_each_operand(&self.insts[p as usize].op, |v| operands.push(v));
        let mut seen = Vec::new();
        let mut added = 0;
        for v in operands {
            let Some(q) = self.register(v) else { continue };
            if seen.contains(&q) {
                continue;
            }
            seen.push(q);
            if !self.live_from(facts, to, at, q, p) {
                added += self.halves(self.insts[q as usize].ty);
            }
        }
        if added > self.halves(self.insts[p as usize].ty) {
            return false;
        }
        let k = facts.pos[p as usize];
        debug_assert_eq!(self.blocks[from].body[k], p);
        self.blocks[from].body.remove(k);
        self.reindex(facts, from, k);
        let at = first(&*self, &*facts, to);
        self.blocks[to].body.insert(at, p);
        facts.home[p as usize] = to;
        self.reindex(facts, to, at);
        true
    }

    /// The indices of `b`'s instructions from index `from` on in [`Facts::pos`] after a move
    /// into or out of it there (one [`tick`](crate::budget::tick) each: a block of a huge
    /// program must not overrun the translation's deadline).
    fn reindex(&self, facts: &mut Facts<'_>, b: usize, from: usize) {
        for (k, &i) in self.blocks[b].body.iter().enumerate().skip(from) {
            crate::budget::tick();
            facts.pos[i as usize] = k;
        }
    }

    /// Whether `q` is live at index `at` of `b` without `p`: read there or later by an
    /// instruction other than `p`, by the block's branch or a join's input from it, or live
    /// after the block.
    fn live_from(&self, facts: &Facts<'_>, b: usize, at: usize, q: u32, p: u32) -> bool {
        facts.pressure.live_out_contains(b, q)
            || facts.users[q as usize].iter().any(|&u| match u {
                User::Inst(x) => {
                    crate::budget::tick();
                    x != p && facts.home[x as usize] == b && facts.pos[x as usize] >= at
                }
                User::End(e) => e == b,
            })
    }

    /// Whether every read in the blocks reached from the entry of a `moved` value, or by a
    /// `moved` instruction, comes after the value's definition on every path to it.
    fn shrink_sound(&self, moved: &FxHashSet<u32>) -> bool {
        let tree = self.dominator_tree();
        let mut at = FxHashMap::default();
        for &b in &tree.order {
            for &i in &self.blocks[b].phis {
                at.insert(i, (b, 0));
            }
            for (k, &i) in self.blocks[b].body.iter().enumerate() {
                at.insert(i, (b, k + 1));
            }
        }
        let idom = &tree.idom;
        let precedes = |(b, k): (usize, usize), (c, j): (usize, usize)| {
            if b == c { k < j } else { dominates(idom, b, c) }
        };
        let fine = |v: V, reader_moved: bool, place: (usize, usize)| {
            let V::Inst(q) = v else { return true };
            if !reader_moved && !moved.contains(&q) {
                return true;
            }
            at.get(&q).is_some_and(|&def| precedes(def, place))
        };
        let mut sound = true;
        for &b in &tree.order {
            for (k, &i) in self.blocks[b].body.iter().enumerate() {
                let reader_moved = moved.contains(&i);
                for_each_operand(&self.insts[i as usize].op, |v| {
                    sound &= fine(v, reader_moved, (b, k + 1));
                });
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                sound &= fine(c, false, (b, usize::MAX));
            }
            for &phi in &self.blocks[b].phis {
                let Op::Phi(args) = &self.insts[phi as usize].op else { continue };
                for &(v, from) in args {
                    if idom.get(from).is_some_and(|&d| d != usize::MAX) {
                        sound &= fine(v, false, (from, usize::MAX));
                    }
                }
            }
        }
        sound
    }

    /// W12-317 Part 3B (`BAREMETAL_SHADER_PS_OPT_V1`): strictly-lossless, strictly-monotonic
    /// intra-block register-pressure-aware sinking for high-pressure pixel shaders
    /// (`max_live > 96`).
    ///
    /// Moves pure ops, exclusive multi-op pure expression trees, constant/root
    /// `cbufferLoadLegacy` groups, and read-only SRV texture/buffer read groups (`textureLoad`,
    /// `sampleLevel`, `sample`, etc.) down toward their earliest consumer **within the same
    /// basic block**. Reads never cross any store, atomic, barrier, discard, or `Effect::Writes`
    /// call (preserving exact memory visibility and exact pixel-quad active lanes for implicit
    /// LOD `sample`). Accepted ONLY when `after.max_live < before.max_live`.
    #[cfg(test)]
    pub(super) fn ps_opt_intra_block_sink(&mut self) -> bool {
        self.ps_opt_intra_block_sink_with(&mut None)
    }

    /// Like [`Module::ps_opt_intra_block_sink`], reusing and updating a cached [`Pressure`].
    pub(super) fn ps_opt_intra_block_sink_with(&mut self, pressure: &mut Option<Pressure>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let before = match pressure.take() {
            Some(p) => p,
            None => match self.try_pressure() {
                Some(p) => p,
                None => return false,
            },
        };
        let regs_before = before.max.div_ceil(2);
        let ps_gate = {
            #[cfg(test)]
            {
                TEST_GATE.get().unwrap_or(PS_OPT_GATE)
            }
            #[cfg(not(test))]
            {
                PS_OPT_GATE
            }
        };
        if regs_before <= ps_gate {
            *pressure = Some(before);
            return false;
        }
        let effects = self.effects();
        let saved = self.blocks.clone();
        let mut all_moved = FxHashSet::default();

        // Phase 1: Cross-block exclusive pure expression-tree sinking (same soundness rules as
        // `SPILL_SHRINK`: strictly pure ops only, common dominator of all readers, never into a
        // deeper loop or a block that runs again without the source block, zero reads/samples).
        self.ps_opt_sink_pure_trees_cross_block(&before, &effects, &mut all_moved);

        // Recompute pressure for Phase 2 if Phase 1 moved anything.
        let p2_owned;
        let p2_ref = if all_moved.is_empty() {
            &before
        } else if let Some(p) = self.try_pressure() {
            p2_owned = p;
            &p2_owned
        } else {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        };

        // Phase 2: Intra-block pressure-reducing sink of pure ops, multi-op pure trees,
        // constant/root `cbufferLoadLegacy`, and read-only SRV texture/buffer reads (`sample`,
        // `sampleLevel`, `textureLoad`, etc.) in every high-pressure block (`peak > ps_gate`).
        let reached = self.reached();
        let hot_blocks: Vec<usize> = (0..self.blocks.len())
            .filter(|&b| {
                reached[b]
                    && self.blocks[b].body.len() >= 3
                    && p2_ref.peak.get(b).is_some_and(|&p| p.div_ceil(2) > ps_gate)
            })
            .collect();
        for &b in &hot_blocks {
            crate::budget::check();
            self.ps_opt_sink_block(b, p2_ref, &effects, &mut all_moved);
        }
        if all_moved.is_empty() {
            *pressure = Some(before);
            return false;
        }
        let sound = self.shrink_sound(&all_moved);
        debug_assert!(sound, "Part 3B intra-block sink violated dominance");
        if !sound {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        }
        let Some(after) = self.try_pressure() else {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        };
        let regs_after = after.max.div_ceil(2);
        // Strict monotonic guard: accept ONLY when `max_live` strictly drops.
        if regs_after >= regs_before {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        }
        *pressure = Some(after);
        true
    }

    /// Whether `h` is a read-only constant/root CBV handle (`createHandleFromBinding` with an
    /// ordinary binding, or `createHandleFromHeap`, tracing through `annotateHandle`,
    /// `createHandleForLib`, `Select`, and `Phi` leaves — never `SLOT_MEMORY`/`SLOT_FAULTS`).
    /// Used ONLY intra-block where no control-flow reconvergence or fence can intervene.
    fn ps_opt_const_cbv_handle(&self, h: V) -> bool {
        self.known_ordinary_handle(h)
    }

    /// Whether `h` is positively known to be a read-only SRV handle (not a UAV, not
    /// `SLOT_MEMORY`, not `SLOT_FAULTS`).
    fn ps_opt_read_only_srv_handle(&self, h: V) -> bool {
        if !self.known_ordinary_handle(h) {
            return false;
        }
        let mut work = vec![h];
        let mut seen = Vec::new();
        while let Some(cur) = work.pop() {
            let V::Inst(i) = cur else { return false };
            if seen.contains(&i) {
                continue;
            }
            seen.push(i);
            match &self.insts[i as usize].op {
                Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                    "dx.op.annotateHandle" => {
                        let Some(&V::Const(props)) = args.get(2) else { return false };
                        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                            return false;
                        };
                        let is_srv = fields
                            .first()
                            .and_then(|&w| self.int_value(V::Const(w)))
                            .is_some_and(|w| w & 0x1000 == 0);
                        if !is_srv {
                            return false;
                        }
                    }
                    "dx.op.createHandleForLib" => {
                        let Some(&inner) = args.get(1) else { return false };
                        work.push(inner);
                    }
                    _ => return false,
                },
                Op::Select(_, t, e) => {
                    work.push(*t);
                    work.push(*e);
                }
                Op::Phi(args) => {
                    if args.is_empty() {
                        return false;
                    }
                    for &(in_v, _) in args {
                        work.push(in_v);
                    }
                }
                _ => return false,
            }
        }
        true
    }

    /// Whether `id` is a read-only `cbufferLoadLegacy` (constant/root CBV handle) or read-only
    /// SRV texture/buffer read eligible for intra-block sinking without crossing any fence.
    fn ps_opt_sinkable_read(&self, id: u32, effects: &[Effect]) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        let name = &self.funcs[*f as usize].name;
        if name.starts_with("dx.op.cbufferLoadLegacy") {
            return args.get(1).is_some_and(|&h| self.ps_opt_const_cbv_handle(h));
        }
        if effects[*f as usize] == Effect::Reads
            && !self.reads_quad(*f, args)
            && PS_OPT_SRV_READS.iter().any(|stem| name.starts_with(stem))
        {
            let h_ok = args.get(1).is_some_and(|&h| self.ps_opt_read_only_srv_handle(h));
            if !h_ok {
                return false;
            }
            // For sampler-taking ops (`sample*` / `textureGather*` / `calculateLOD*`), also
            // verify the sampler handle is ordinary.
            if name.starts_with("dx.op.sample")
                || name.starts_with("dx.op.textureGather.")
                || name.starts_with("dx.op.calculateLOD.")
            {
                return args.get(2).is_some_and(|&s| self.known_ordinary_handle(s));
            }
            return true;
        }
        false
    }

    /// Whether `id` is an exclusive constant descriptor-handle constructor (`createHandleFromBinding`,
    /// constant-index `createHandleFromHeap`, `annotateHandle`, `createHandleForLib`) that may
    /// travel *intra-block* together with its single read consumer (never across blocks).
    fn ps_opt_intra_handle_op(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" | "dx.op.createHandleForLib" => true,
            "dx.op.createHandleFromBinding" => {
                matches!(args.get(1), Some(&V::Const(c)) if self.is_ordinary_binding(c))
            }
            "dx.op.createHandleFromHeap" => matches!(args.get(1), Some(V::Const(_))),
            _ => false,
        }
    }

    /// Phase 1 of Part 3B: sinks strictly pure ops and exclusive multi-op pure expression trees
    /// across dominated blocks toward their readers (`common_dominator`, same/shallower loop
    /// depth, `!runs_again_without`). Never moves any memory read, sample, handle, or quad op.
    fn ps_opt_sink_pure_trees_cross_block(
        &mut self,
        initial: &Pressure,
        effects: &[Effect],
        all_moved: &mut FxHashSet<u32>,
    ) {
        for round in 0..4usize {
            crate::budget::check();
            let round_p;
            let p_ref = if round == 0 {
                initial
            } else {
                let Some(p) = self.try_pressure() else { break };
                round_p = p;
                &round_p
            };
            let mut facts = self.shrink_facts(p_ref);
            let order: Vec<u32> = facts
                .tree
                .order
                .iter()
                .flat_map(|&b| self.blocks[b].body.iter().copied())
                .collect();
            let mut changed = false;
            for &root in order.iter().rev() {
                crate::budget::tick();
                if !self.shrinkable(root, effects) {
                    continue;
                }
                let from = facts.home[root as usize];
                if from == usize::MAX || facts.users[root as usize].is_empty() {
                    continue;
                }
                // Find nearest block `to` dominating all readers of `root`.
                let mut readers = Vec::new();
                let mut to = usize::MAX;
                let mut unreached = false;
                for &u in &facts.users[root as usize] {
                    let b = match u {
                        User::Inst(x) => {
                            readers.push(x);
                            facts.home[x as usize]
                        }
                        User::End(b) => b,
                    };
                    if b == usize::MAX {
                        unreached = true;
                        break;
                    }
                    to = if to == usize::MAX {
                        b
                    } else {
                        common_dominator(&facts.tree.idom, &facts.dom_depth, to, b)
                    };
                }
                if unreached || to == usize::MAX || to == from || !dominates(&facts.tree.idom, from, to) {
                    continue;
                }
                while to != from
                    && (facts.loop_depth[to] > facts.loop_depth[from]
                        || self.runs_again_without(to, from))
                {
                    to = facts.tree.idom[to];
                }
                if to == from {
                    continue;
                }
                // Build exclusive pure tree in `from` rooted at `root`.
                let mut tree = vec![root];
                let mut tree_set = FxHashSet::default();
                tree_set.insert(root);
                let mut idx = 0;
                while idx < tree.len() && tree.len() < PS_OPT_MAX_TREE {
                    let cur = tree[idx];
                    idx += 1;
                    let mut ops = Vec::new();
                    for_each_operand(&self.insts[cur as usize].op, |v| {
                        if let V::Inst(q) = v {
                            ops.push(q);
                        }
                    });
                    for q in ops {
                        if tree.len() >= PS_OPT_MAX_TREE || tree_set.contains(&q) {
                            continue;
                        }
                        if facts.home[q as usize] != from || !self.shrinkable(q, effects) {
                            continue;
                        }
                        // `q` must be read exclusively by instructions already in `tree`!
                        let exclusive = !facts.users[q as usize].is_empty()
                            && facts.users[q as usize]
                                .iter()
                                .all(|u| matches!(u, User::Inst(x) if tree_set.contains(x)));
                        if exclusive {
                            tree_set.insert(q);
                            tree.push(q);
                        }
                    }
                }
                // Compute insert position `at` in `to` (before earliest reader in `to`).
                let at = readers
                    .iter()
                    .filter(|&&x| facts.home[x as usize] == to)
                    .map(|&x| facts.pos[x as usize])
                    .min()
                    .unwrap_or(self.blocks[to].body.len());
                // Check register pressure delta: added external operands <= halves(root).
                let freed = self.halves(self.insts[root as usize].ty);
                let mut ext_seen = FxHashSet::default();
                let mut added = 0u32;
                for &g in &tree {
                    for_each_operand(&self.insts[g as usize].op, |v| {
                        if let Some(q) = self.register(v)
                            && !tree_set.contains(&q)
                            && ext_seen.insert(q)
                            && !self.live_from(&facts, to, at, q, root)
                        {
                            added += self.halves(self.insts[q as usize].ty);
                        }
                    });
                }
                if added > freed {
                    continue;
                }
                // Relocate `tree` in ascending original order from `from` to `(to, at)`.
                tree.sort_unstable_by_key(|&g| facts.pos[g as usize]);
                let min_from = facts.pos[tree[0] as usize];
                self.blocks[from].body.retain(|x| !tree_set.contains(x));
                self.reindex(&mut facts, from, min_from);
                let insert_at = readers
                    .iter()
                    .filter(|&&x| facts.home[x as usize] == to)
                    .map(|&x| facts.pos[x as usize])
                    .min()
                    .unwrap_or(self.blocks[to].body.len());
                for (k, &g) in tree.iter().enumerate() {
                    self.blocks[to].body.insert(insert_at + k, g);
                    facts.home[g as usize] = to;
                    all_moved.insert(g);
                }
                self.reindex(&mut facts, to, insert_at);
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }

    /// Runs strictly-lossless peak-targeted intra-block register-pressure sinking on hot block `b`.
    ///
    /// Iteratively computes the exact intra-block liveness profile `live_at[0..=n]`, finds the
    /// peak point `k_peak`, and:
    /// 1. Sinks hoisted pure ops, exclusive multi-op pure trees, `cbufferLoadLegacy` groups, and
    ///    read-only SRV texture/buffer read groups (`textureLoad`, `sampleLevel`, `sample`, etc.)
    ///    defined before `k_peak` (and unused until `>= k_peak`) past `k_peak` whenever doing so
    ///    strictly reduces pressure at `k_peak` without crossing any fence (store, atomic,
    ///    barrier, discard, or `Effect::Writes` call).
    /// 2. Hoists pure consumers located after `k_peak` that kill more `live_in`/pre-peak
    ///    registers than they allocate across `k_peak` (when all their operands are already
    ///    defined before `k_peak`).
    ///
    /// Commits changes to block `b` ONLY if block `b`'s local peak strictly drops.
    fn ps_opt_sink_block(
        &mut self,
        b: usize,
        pressure: &Pressure,
        effects: &[Effect],
        all_moved: &mut FxHashSet<u32>,
    ) {
        let n = self.blocks[b].body.len();
        if n < 3 {
            return;
        }
        let orig_body = self.blocks[b].body.clone();
        let term_cond = match self.blocks[b].term {
            Some(Term::CondBr(V::Inst(c), ..)) => Some(c),
            _ => None,
        };
        let is_live_out = |id: u32| -> bool {
            pressure.live_out_contains(b, id) || term_cond == Some(id)
        };

        // Precompute per-instruction properties (invariant under intra-block reordering).
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Kind {
            Pure,
            Read,
            Fence,
        }
        let mut kind_of: FxHashMap<u32, Kind> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut op_regs_of: FxHashMap<u32, Vec<u32>> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut halves_of: FxHashMap<u32, u32> = FxHashMap::with_capacity_and_hasher(n * 2, Default::default());
        let mut users_of: FxHashMap<u32, Vec<u32>> = FxHashMap::with_capacity_and_hasher(n * 2, Default::default());

        for &inst in &orig_body {
            crate::budget::tick();
            let k = if self.shrinkable(inst, effects) {
                Kind::Pure
            } else if self.ps_opt_sinkable_read(inst, effects) || self.ps_opt_intra_handle_op(inst) {
                Kind::Read
            } else {
                Kind::Fence
            };
            kind_of.insert(inst, k);
            halves_of.insert(inst, self.halves(self.insts[inst as usize].ty));
            let mut ops = Vec::new();
            for_each_operand(&self.insts[inst as usize].op, |v| {
                if let V::Inst(q) = v
                    && !ops.contains(&q)
                    && self.register(v).is_some()
                {
                    let qh = self.halves(self.insts[q as usize].ty);
                    if qh > 0 {
                        ops.push(q);
                        halves_of.entry(q).or_insert(qh);
                        users_of.entry(q).or_default().push(inst);
                    }
                }
            });
            op_regs_of.insert(inst, ops);
        }

        // Exact backward liveness profile of `seq`: returns `(peak_halves, k_peak, live_at_peak)`.
        // `live_at_peak` is the set of values live immediately BEFORE instruction `k_peak`.
        let profile = |seq: &[u32]| -> (u32, usize, FxHashSet<u32>) {
            let mut live: FxHashSet<u32> = FxHashSet::with_capacity_and_hasher(64, Default::default());
            let mut cur: u32 = 0;
            for &id in seq {
                if is_live_out(id) && live.insert(id) {
                    cur += halves_of[&id];
                }
            }
            for &id in seq {
                for &q in &op_regs_of[&id] {
                    if !kind_of.contains_key(&q) && is_live_out(q) && live.insert(q) {
                        cur += halves_of[&q];
                    }
                }
            }
            let mut best = cur;
            let mut best_k = seq.len();
            // Pass 1: find exact peak position `best_k`.
            let mut live_scan = live.clone();
            let mut cur_scan = cur;
            for (k, &id) in seq.iter().enumerate().rev() {
                if live_scan.remove(&id) {
                    cur_scan = cur_scan.saturating_sub(halves_of[&id]);
                }
                for &q in &op_regs_of[&id] {
                    if live_scan.insert(q) {
                        cur_scan += halves_of[&q];
                    }
                }
                if cur_scan > best {
                    best = cur_scan;
                    best_k = k;
                }
            }
            // Pass 2: materialize `live_at_peak` at `best_k`.
            for (k, &id) in seq.iter().enumerate().rev() {
                if k < best_k {
                    break;
                }
                if live.remove(&id) {
                    cur = cur.saturating_sub(halves_of[&id]);
                }
                for &q in &op_regs_of[&id] {
                    if live.insert(q) {
                        cur += halves_of[&q];
                    }
                }
            }
            (best, best_k, live)
        };

        let mut body = orig_body.clone();
        let (before_peak, _, _) = profile(&body);
        let mut best_peak = before_peak;
        let mut best_body = body.clone();

        // Up to 128 targeted peak-reducing moves per hot block (fast, deterministic, strictly bounded).
        for _step in 0..128usize {
            crate::budget::tick();
            let (cur_peak, k_peak, live_at_peak) = profile(&body);
            if cur_peak < best_peak {
                best_peak = cur_peak;
                best_body = body.clone();
            }
            if k_peak == 0 || k_peak >= body.len() {
                break;
            }
            let mut pos_of: FxHashMap<u32, usize> = FxHashMap::with_capacity_and_hasher(body.len(), Default::default());
            for (k, &id) in body.iter().enumerate() {
                pos_of.insert(id, k);
            }
            // Build fence prefix array (`fence_prefix[k]` = fences in `body[..k]`).
            let mut fence_prefix: Vec<u32> = Vec::with_capacity(body.len() + 1);
            fence_prefix.push(0);
            for &id in &body {
                let prev = *fence_prefix.last().unwrap();
                fence_prefix.push(prev + u32::from(kind_of[&id] == Kind::Fence));
            }

            // Find the single best peak-reducing move (strictly deterministic index order!):
            // (A) sink a cluster from `< k_peak` to `>= k_peak`, or
            // (B) hoist a pure consumer from `>= k_peak` to `< k_peak`.
            enum Move {
                Sink { cluster: Vec<u32>, target: usize, gain: i32 },
                Hoist { cluster: Vec<u32>, target: usize, gain: i32 },
            }
            let mut best_move: Option<Move> = None;
            let best_gain = |m: &Option<Move>| -> i32 {
                match m {
                    Some(Move::Sink { gain, .. }) | Some(Move::Hoist { gain, .. }) => *gain,
                    None => 0,
                }
            };

            // (A0) Whole-component sink of the exact downward-closed `unused_before_peak` sub-DAG
            //      in `body[..k_peak]`: catches arbitrarily deep diamonds, shared producers, and
            //      `cbufferLoadLegacy`/`sample` + extracts + unpack trees in O(k_peak) time!
            let mut unused_before = vec![false; k_peak];
            for k in (0..k_peak).rev() {
                let id = body[k];
                let kd = kind_of[&id];
                if kd == Kind::Fence {
                    continue;
                }
                if kd == Kind::Read && fence_prefix[k_peak + 1] != fence_prefix[k + 1] {
                    continue;
                }
                let ok = users_of.get(&id).is_none_or(|us| {
                    us.iter().all(|u| {
                        let upos = pos_of[u];
                        upos >= k_peak || unused_before[upos]
                    })
                });
                if ok {
                    unused_before[k] = true;
                }
            }
            // Group `unused_before` nodes into weakly-connected components (via intra-D edges).
            let mut comp_visited = vec![false; k_peak];
            for start in 0..k_peak {
                if !unused_before[start] || comp_visited[start] {
                    continue;
                }
                let mut stack = vec![start];
                comp_visited[start] = true;
                let mut comp_pos = Vec::new();
                while let Some(u) = stack.pop() {
                    comp_pos.push(u);
                    let uid = body[u];
                    for &q in &op_regs_of[&uid] {
                        if let Some(&qpos) = pos_of.get(&q)
                            && qpos < k_peak
                            && unused_before[qpos]
                            && !comp_visited[qpos]
                        {
                            comp_visited[qpos] = true;
                            stack.push(qpos);
                        }
                    }
                    if let Some(us) = users_of.get(&uid) {
                        for &w in us {
                            let wpos = pos_of[&w];
                            if wpos < k_peak && unused_before[wpos] && !comp_visited[wpos] {
                                comp_visited[wpos] = true;
                                stack.push(wpos);
                            }
                        }
                    }
                }
                comp_pos.sort_unstable();
                let cluster: Vec<u32> = comp_pos.iter().map(|&p| body[p]).collect();
                let cset: FxHashSet<u32> = cluster.iter().copied().collect();
                let freed: i32 = cluster
                    .iter()
                    .filter(|g| live_at_peak.contains(g))
                    .map(|g| halves_of[g] as i32)
                    .sum();
                if freed == 0 {
                    continue;
                }
                let mut ext_seen = FxHashSet::default();
                let mut added: i32 = 0;
                for &g in &cluster {
                    for &q in &op_regs_of[&g] {
                        if !cset.contains(&q) && ext_seen.insert(q) && !live_at_peak.contains(&q) {
                            added += halves_of[&q] as i32;
                        }
                    }
                }
                let gain = freed - added;
                if gain > best_gain(&best_move) {
                    // Earliest external consumer of `cluster` (all are >= k_peak by construction!).
                    let mut max_target = body.len();
                    for &g in &cluster {
                        if let Some(us) = users_of.get(&g) {
                            for &u in us {
                                if !cset.contains(&u) {
                                    max_target = max_target.min(pos_of[&u]);
                                }
                            }
                        }
                    }
                    // Clamp before the earliest fence after any Read in `cluster`.
                    for &p in &comp_pos {
                        if kind_of[&body[p]] == Kind::Read {
                            let rf = fence_prefix[p + 1];
                            if fence_prefix[max_target] != rf {
                                let mut lo = p + 1;
                                let mut hi = max_target;
                                while lo < hi {
                                    let mid = lo + (hi - lo) / 2;
                                    if fence_prefix[mid + 1] > rf {
                                        hi = mid;
                                    } else {
                                        lo = mid + 1;
                                    }
                                }
                                max_target = lo;
                            }
                        }
                    }
                    let mut sink_to = max_target;
                    for &g in &cluster {
                        for &q in &op_regs_of[&g] {
                            if !cset.contains(&q)
                                && live_at_peak.contains(&q)
                                && !is_live_out(q)
                                && let Some(us) = users_of.get(&q)
                                && let Some(last_u) = us
                                    .iter()
                                    .filter(|u| !cset.contains(u))
                                    .map(|u| pos_of[u])
                                    .max()
                                && last_u >= k_peak
                            {
                                sink_to = sink_to.min((last_u + 1).min(max_target));
                            }
                        }
                    }
                    if sink_to > k_peak && sink_to > *comp_pos.last().unwrap() + 1 {
                        let fence_ok = comp_pos.iter().all(|&p| {
                            kind_of[&body[p]] != Kind::Read
                                || fence_prefix[sink_to] == fence_prefix[p + 1]
                        });
                        if fence_ok {
                            best_move = Some(Move::Sink { cluster, target: sink_to, gain });
                        }
                    }
                }
            }

            // (A) Candidate sinks in deterministic ascending position order `0..k_peak`.
            for (rpos, &root) in body[..k_peak].iter().enumerate() {
                let rkind = kind_of[&root];
                if rkind == Kind::Fence {
                    continue;
                }
                let mut cluster = Vec::new();
                let mut cset = FxHashSet::default();
                if rkind == Kind::Read {
                    // Bundle a read (`cbufferLoadLegacy`, `sample`, `sampleLevel`, `textureLoad`,
                    // etc.) together with ALL its in-block `Op::Extract`s (and check that at
                    // least one member is live at `k_peak`!).
                    cluster.push(root);
                    cset.insert(root);
                    let mut touches_peak = live_at_peak.contains(&root);
                    if let Some(us) = users_of.get(&root) {
                        for &u in us {
                            if pos_of.contains_key(&u)
                                && matches!(self.insts[u as usize].op, Op::Extract(V::Inst(x), _) if x == root)
                                && cset.insert(u)
                            {
                                touches_peak |= live_at_peak.contains(&u);
                                cluster.push(u);
                            }
                        }
                    }
                    if !touches_peak {
                        continue;
                    }
                } else if live_at_peak.contains(&root) {
                    cluster.push(root);
                    cset.insert(root);
                } else if !is_live_out(root)
                    && let Some(us) = users_of.get(&root)
                    && us.len() >= 2
                    && us.len() <= 8
                    && us.iter().all(|u| {
                        pos_of.get(u).is_some_and(|&p| p < k_peak)
                            && kind_of[u] == Kind::Pure
                            && live_at_peak.contains(u)
                    })
                {
                    // Shared pure producer whose consumers are all pure and live across `k_peak`
                    // (e.g. a shared unpack feeding multiple components live across the peak).
                    cluster.push(root);
                    cset.insert(root);
                    for &u in us {
                        if cset.insert(u) {
                            cluster.push(u);
                        }
                    }
                } else {
                    continue;
                }
                // Earliest external user of `cluster` must be `>= k_peak` (so we can move past `k_peak`)!
                let mut earliest_use = body.len();
                let mut all_after_peak = true;
                for &g in &cluster {
                    if let Some(us) = users_of.get(&g) {
                        for &u in us {
                            if cset.contains(&u) {
                                continue;
                            }
                            let upos = pos_of[&u];
                            if upos < k_peak {
                                all_after_peak = false;
                                break;
                            }
                            earliest_use = earliest_use.min(upos);
                        }
                    }
                    if !all_after_peak {
                        break;
                    }
                }
                if !all_after_peak {
                    continue;
                }
                // Check fence constraint if cluster starts with a Read.
                let mut max_target = earliest_use;
                if rkind == Kind::Read {
                    if fence_prefix[k_peak + 1] != fence_prefix[rpos + 1] {
                        continue;
                    }
                    let rf = fence_prefix[rpos + 1];
                    if fence_prefix[max_target] != rf {
                        let mut lo = rpos + 1;
                        let mut hi = max_target;
                        while lo < hi {
                            let mid = lo + (hi - lo) / 2;
                            if fence_prefix[mid + 1] > rf {
                                hi = mid;
                            } else {
                                lo = mid + 1;
                            }
                        }
                        max_target = lo;
                    }
                    if max_target < k_peak {
                        continue;
                    }
                }
                let target = max_target;
                // Expand `cluster` upward with exclusive producers in `0..k_peak` whose uses are all
                // in `cset` (multi-op pure trees & exclusive read/handle producers!).
                let mut idx = 0;
                while idx < cluster.len() && cluster.len() < PS_OPT_MAX_TREE {
                    let cur = cluster[idx];
                    idx += 1;
                    for &q in &op_regs_of[&cur] {
                        if cluster.len() >= PS_OPT_MAX_TREE || cset.contains(&q) {
                            continue;
                        }
                        let Some(&qpos) = pos_of.get(&q) else { continue };
                        if is_live_out(q) {
                            continue;
                        }
                        let qk = kind_of[&q];
                        if qk == Kind::Fence {
                            continue;
                        }
                        if qk == Kind::Read && fence_prefix[target] != fence_prefix[qpos + 1] {
                            continue;
                        }
                        let exclusive = users_of
                            .get(&q)
                            .is_some_and(|us| !us.is_empty() && us.iter().all(|u| cset.contains(u)));
                        if exclusive {
                            cset.insert(q);
                            cluster.push(q);
                        }
                    }
                }
                // Compute exact pressure gain at `k_peak`.
                let freed: i32 = cluster
                    .iter()
                    .filter(|g| live_at_peak.contains(g))
                    .map(|g| halves_of[g] as i32)
                    .sum();
                let mut ext_seen = FxHashSet::default();
                let mut added: i32 = 0;
                for &g in &cluster {
                    for &q in &op_regs_of[&g] {
                        if !cset.contains(&q) && ext_seen.insert(q) && !live_at_peak.contains(&q) {
                            added += halves_of[&q] as i32;
                        }
                    }
                }
                let gain = freed - added;
                if gain > best_gain(&best_move) {
                    let mut sink_to = max_target;
                    for &g in &cluster {
                        for &q in &op_regs_of[&g] {
                            if !cset.contains(&q)
                                && live_at_peak.contains(&q)
                                && !is_live_out(q)
                                && let Some(us) = users_of.get(&q)
                                && let Some(last_u) = us
                                    .iter()
                                    .filter(|u| !cset.contains(u))
                                    .map(|u| pos_of[u])
                                    .max()
                                && last_u >= k_peak
                            {
                                sink_to = sink_to.min((last_u + 1).min(max_target));
                            }
                        }
                    }
                    if sink_to > k_peak {
                        let mut sorted = cluster;
                        sorted.sort_unstable_by_key(|g| pos_of[g]);
                        let fence_ok = sorted.iter().all(|g| {
                            kind_of[g] != Kind::Read
                                || fence_prefix[sink_to] == fence_prefix[pos_of[g] + 1]
                        });
                        if fence_ok && sink_to > pos_of[sorted.last().unwrap()] + 1 {
                            best_move = Some(Move::Sink { cluster: sorted, target: sink_to, gain });
                        }
                    }
                }
            }

            // (B) Candidate hoists: pure instructions at `>= k_peak` whose operands are ALL
            //     already defined `< k_peak` (or outside `b`) and which kill more registers
            //     live at `k_peak` than their own output size!
            for (k, &cand) in body.iter().enumerate().skip(k_peak) {
                if kind_of[&cand] != Kind::Pure {
                    continue;
                }
                let ops = &op_regs_of[&cand];
                if ops.is_empty() {
                    continue;
                }
                // All in-block SSA operands (including non-register defs such as `Op::Alloca`)
                // must be defined strictly before `k_peak`, and `cand` must remain after every one.
                let mut latest_def = 0usize;
                let mut all_ready = true;
                for_each_operand(&self.insts[cand as usize].op, |v| {
                    if let V::Inst(q) = v
                        && let Some(&qpos) = pos_of.get(&q)
                    {
                        if qpos >= k_peak {
                            all_ready = false;
                        } else {
                            latest_def = latest_def.max(qpos + 1);
                        }
                    }
                });
                if !all_ready {
                    continue;
                }
                // Count how many operands `q` live at `k_peak` have `cand` as their ONLY
                // remaining user (not live-out, no other user at `>= k_peak`)!
                let mut killed: i32 = 0;
                for &q in ops {
                    if !live_at_peak.contains(&q) || is_live_out(q) {
                        continue;
                    }
                    let only_here = users_of
                        .get(&q)
                        .is_some_and(|us| us.iter().all(|&u| u == cand || pos_of[&u] < k_peak));
                    if only_here {
                        killed += halves_of[&q] as i32;
                    }
                }
                let gain = killed - halves_of[&cand] as i32;
                if gain > best_gain(&best_move) {
                    // Place right at `latest_def` (strictly before `k_peak`!).
                    let hoist_to = latest_def.min(k_peak);
                    if hoist_to < k {
                        best_move = Some(Move::Hoist { cluster: vec![cand], target: hoist_to, gain });
                    }
                }
            }

            match best_move {
                Some(Move::Sink { cluster, target, .. }) => {
                    let cset: FxHashSet<u32> = cluster.iter().copied().collect();
                    let min_pos = pos_of[&cluster[0]];
                    let mut kept = Vec::with_capacity(target - min_pos - cluster.len());
                    for &id in &body[min_pos..target] {
                        if !cset.contains(&id) {
                            kept.push(id);
                        }
                    }
                    let mut w = min_pos;
                    for id in kept {
                        body[w] = id;
                        w += 1;
                    }
                    for &id in &cluster {
                        body[w] = id;
                        w += 1;
                    }
                    debug_assert_eq!(w, target);
                }
                Some(Move::Hoist { cluster, target, .. }) => {
                    let cand = cluster[0];
                    let old_pos = pos_of[&cand];
                    body.remove(old_pos);
                    body.insert(target, cand);
                }
                None => break,
            }
        }

        let (final_peak, _, _) = profile(&body);
        if final_peak < best_peak {
            best_peak = final_peak;
            best_body = body;
        }
        if best_peak >= before_peak {
            return;
        }
        for (idx, &inst) in best_body.iter().enumerate() {
            if orig_body[idx] != inst {
                all_moved.insert(inst);
            }
        }
        self.blocks[b].body = best_body;
    }
}

#[cfg(test)]
mod tests {
    use super::super::FxHashMap;

    use super::super::super::{Attr, Bin, Module, Op, Term, Ty, V, for_each_operand, pred};
    use super::super::{ALL, DEAD, DEFAULT, MODULE, SPILL_SHRINK, dominates};

    /// The functions a test program calls.
    struct Kit {
        m: Module,
        /// `dx.op.unary.i32` (`ReadNone`; opcode 83, a derivative, reads its quad).
        unary: V,
        /// `dx.op.bufferStore.i32` (an effect: a store a resource read could see).
        store: V,
        /// `dx.op.barrier` (a group barrier).
        barrier: V,
        /// Groupshared memory of `LDS` dwords.
        lds: V,
        int: Ty,
    }

    const LDS: u32 = 256;

    fn kit() -> Kit {
        let mut m = Module::default();
        let int = m.int(32);
        let void = m.void();
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, Some(attr), false)
        };
        let unary = declare(&mut m, "dx.op.unary.i32", int, vec![int, int], Attr::ReadNone);
        let store = declare(&mut m, "dx.op.bufferStore.i32", void, vec![int, int], Attr::NoUnwind);
        let barrier = declare(&mut m, "dx.op.barrier", void, vec![int, int], Attr::NoDuplicate);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let lds_ty = m.array(LDS, int);
        let lds = m.global("lds", lds_ty, 3);
        Kit { m, unary, store, barrier, lds, int }
    }

    impl Kit {
        /// A load of groupshared dword `k` in `b` (an instruction no pass here moves).
        fn shared(&mut self, b: usize, k: u32) -> V {
            let index = self.m.i32(k);
            let at = self.m.element(b, self.lds, index);
            self.m.load(b, at)
        }

        fn write(&mut self, b: usize, k: u32, v: V) {
            let at = self.m.i32(k);
            self.m.call(b, self.store, vec![at, v]);
        }

        fn group_barrier(&mut self, b: usize) {
            let (opcode, flags) = (self.m.i32(80), self.m.i32(9));
            self.m.call(b, self.barrier, vec![opcode, flags]);
        }
    }

    const N: u32 = 70;
    const MID: u32 = 80;

    /// A hoisted block: `N` groupshared loads `l`, then `c = l * 3` for each (as the console
    /// schedules arithmetic early), a group barrier and `MID` more loads summed at the end,
    /// then `c + l` of each stored. `l` stays live to the end anyway; `c` need not.
    fn one_block() -> (Module, usize, Vec<V>) {
        let mut k = kit();
        let b = k.m.new_block();
        let loads: Vec<V> = (0..N).map(|i| k.shared(b, i)).collect();
        let three = k.m.i32(3);
        let products: Vec<V> = loads.iter().map(|&l| k.m.bin(b, Bin::Mul, l, three)).collect();
        k.group_barrier(b);
        let others: Vec<V> = (0..MID).map(|i| k.shared(b, N + i)).collect();
        let mut sum = k.m.i32(0);
        for &o in &others {
            sum = k.m.bin(b, Bin::Add, sum, o);
        }
        k.write(b, 0, sum);
        for (i, (&c, &l)) in products.iter().zip(&loads).enumerate() {
            let s = k.m.bin(b, Bin::Add, c, l);
            k.write(b, i as u32 + 1, s);
        }
        k.m.terminate(b, Term::Ret);
        (k.m, b, products)
    }

    fn inst(v: V) -> u32 {
        let V::Inst(i) = v else { panic!("an instruction") };
        i
    }

    fn position(m: &Module, i: u32) -> (usize, usize) {
        m.blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.body.iter().position(|&x| x == i).map(|k| (b, k)))
            .expect("placed")
    }

    /// The instructions with an effect or a memory access, in order, per block: what no
    /// move may reorder.
    fn effects_in_order(m: &Module) -> Vec<Vec<u32>> {
        m.blocks
            .iter()
            .map(|block| {
                block
                    .body
                    .iter()
                    .copied()
                    .filter(|&i| {
                        matches!(m.insts[i as usize].op, Op::Load(..) | Op::Store(..) | Op::Call(..))
                    })
                    .filter(|&i| match &m.insts[i as usize].op {
                        Op::Call(f, _) => m.funcs[*f as usize].name != "dx.op.unary.i32",
                        _ => true,
                    })
                    .collect()
            })
            .collect()
    }

    /// Every value read is defined where every path to the read has run its definition.
    fn assert_dominance(m: &Module) {
        let tree = m.dominator_tree();
        let mut at = FxHashMap::default();
        for &b in &tree.order {
            for &i in &m.blocks[b].phis {
                at.insert(i, (b, 0));
            }
            for (k, &i) in m.blocks[b].body.iter().enumerate() {
                at.insert(i, (b, k + 1));
            }
        }
        let check = |v: V, b: usize, k: usize| {
            if let V::Inst(i) = v {
                let (d, dk) =
                    *at.get(&i).unwrap_or_else(|| panic!("{i} read in {b} is not placed"));
                let before = if d == b { dk < k } else { dominates(&tree.idom, d, b) };
                assert!(before, "{i} read in {b}");
            }
        };
        for &b in &tree.order {
            for (k, &i) in m.blocks[b].body.iter().enumerate() {
                for_each_operand(&m.insts[i as usize].op, |v| check(v, b, k + 1));
            }
            if let Some(Term::CondBr(c, ..)) = m.blocks[b].term {
                check(c, b, usize::MAX);
            }
            for &phi in &m.blocks[b].phis {
                let Op::Phi(args) = &m.insts[phi as usize].op else { unreachable!() };
                for &(v, from) in args {
                    check(v, from, usize::MAX);
                }
            }
        }
    }

    #[test]
    fn early_arithmetic_moves_down_to_its_readers_across_a_barrier_in_its_block() {
        let (mut m, b, products) = one_block();
        let before = m.max_live();
        assert!(before > super::GATE, "{before}");
        let effects = effects_in_order(&m);
        assert!(m.spill_shrink());
        assert_dominance(&m);
        // (the loads, the barrier and the stores keep their order)
        assert_eq!(effects_in_order(&m), effects);
        let after = m.max_live();
        // each product (one register) is no longer live beside the later loads
        assert!(after + N - 2 <= before, "{before} -> {after}");
        let barrier = m.blocks[b]
            .body
            .iter()
            .position(|&i| matches!(&m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"))
            .expect("the barrier");
        for &c in &products {
            let (home, k) = position(&m, inst(c));
            assert_eq!(home, b);
            assert!(k > barrier, "a product moved past the barrier");
            // just before the sum that reads it
            let next = m.blocks[b].body[k + 1];
            assert!(matches!(m.insts[next as usize].op, Op::Bin(Bin::Add, x, _) if x == c));
        }
    }

    #[test]
    fn values_move_into_later_blocks_but_never_into_a_deeper_loop() {
        const K: u32 = 10;
        let mut k = kit();
        let (entry, mid) = (k.m.new_block(), k.m.new_block());
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        let loads: Vec<V> = (0..N).map(|i| k.shared(entry, i)).collect();
        let three = k.m.i32(3);
        let products: Vec<V> = loads.iter().map(|&l| k.m.bin(entry, Bin::Mul, l, three)).collect();
        k.m.terminate(entry, Term::Br(mid));
        k.group_barrier(mid);
        let others: Vec<V> = (0..MID).map(|i| k.shared(mid, N + i)).collect();
        k.m.terminate(mid, Term::Br(head));
        // a loop that reads the first K products every iteration
        let int = k.int;
        let counter = k.m.phi(head, int);
        for (i, &c) in products.iter().take(K as usize).enumerate() {
            let t = k.m.bin(head, Bin::Add, c, counter);
            k.write(head, i as u32, t);
        }
        let one = k.m.i32(1);
        let next = k.m.bin(head, Bin::Add, counter, one);
        let ten = k.m.i32(10);
        let more = k.m.cmp(head, pred::IULT, next, ten);
        let zero = k.m.i32(0);
        k.m.set_phi(counter, vec![(zero, mid), (next, head)]);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        let mut sum = k.m.i32(0);
        for &o in &others {
            sum = k.m.bin(exit, Bin::Add, sum, o);
        }
        k.write(exit, 100, sum);
        for (i, (&c, &l)) in products.iter().zip(&loads).enumerate() {
            let v = if (i as u32) < K { l } else { k.m.bin(exit, Bin::Add, c, l) };
            k.write(exit, 200 + i as u32, v);
        }
        k.m.terminate(exit, Term::Ret);
        let mut m = k.m;
        let before = m.max_live();
        assert!(before > super::GATE, "{before}");
        let effects = effects_in_order(&m);
        assert!(m.spill_shrink());
        assert_dominance(&m);
        assert_eq!(effects_in_order(&m), effects);
        assert!(m.max_live() < before, "{before} -> {}", m.max_live());
        for (i, &c) in products.iter().enumerate() {
            let (home, _) = position(&m, inst(c));
            if (i as u32) < K {
                // (the loop is deeper: the nearest block above it, after the barrier)
                assert_eq!(home, mid, "product {i}");
            } else {
                assert_eq!(home, exit, "product {i}");
            }
        }
        let into_loop = products.iter().any(|&c| position(&m, inst(c)).0 == head);
        assert!(!into_loop, "nothing moves into the loop");
    }

    #[test]
    fn derivatives_stay_and_operands_dying_early_keep_their_operation() {
        let mut k = kit();
        let b = k.m.new_block();
        let loads: Vec<V> = (0..N).map(|i| k.shared(b, i)).collect();
        let (deriv, plain) = (k.m.i32(83), k.m.i32(6));
        // a derivative of each load (reads its quad: never moves) and a plain unary call
        let quads: Vec<V> = loads.iter().map(|&l| k.m.call(b, k.unary, vec![deriv, l])).collect();
        let pures: Vec<V> = loads.iter().map(|&l| k.m.call(b, k.unary, vec![plain, l])).collect();
        // a sum of two loads read nowhere else: moving it would keep two registers for one
        let (e0, e1) = (k.shared(b, 200), k.shared(b, 201));
        let early = k.m.bin(b, Bin::Add, e0, e1);
        let others: Vec<V> = (0..MID).map(|i| k.shared(b, N + i)).collect();
        let mut sum = k.m.i32(0);
        for &o in &others {
            sum = k.m.bin(b, Bin::Add, sum, o);
        }
        k.write(b, 0, sum);
        k.write(b, 1, early);
        for (i, (&q, &p)) in quads.iter().zip(&pures).enumerate() {
            let s = k.m.bin(b, Bin::Add, q, p);
            k.write(b, 2 + i as u32, s);
        }
        k.m.terminate(b, Term::Ret);
        let mut m = k.m;
        let placed: Vec<usize> = quads.iter().map(|&q| position(&m, inst(q)).1).collect();
        let early_at = position(&m, inst(early)).1;
        m.spill_shrink();
        assert_dominance(&m);
        let pure_index_before = |m: &Module, v: V| position(m, inst(v)).1;
        // the derivatives keep their places relative to each other and to the start
        let now: Vec<usize> = quads.iter().map(|&q| position(&m, inst(q)).1).collect();
        assert!(now.iter().zip(&placed).all(|(a, b)| a <= b), "{placed:?} -> {now:?}");
        assert!(pure_index_before(&m, early) <= early_at, "the early sum stays early");
    }

    /// A constant buffer read in a loop, read after the loop's exit, stays in the loop: its
    /// handle may be a dynamic heap index marked uniform, uniform only among the lanes that
    /// ran the read together, not among those that join at the exit. A product beside it
    /// does follow its reader out of the loop (the move is open to it: the test is not empty).
    #[test]
    fn constant_buffer_reads_never_leave_a_loop_through_its_exit() {
        const K: u32 = 20;
        let mut k = kit();
        let int = k.int;
        let cb_ty = k.m.func_ty(int, vec![int, int, int]);
        k.m.ptr(cb_ty);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let (entry, head, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(entry, Term::Br(head));
        let counter = k.m.phi(head, int);
        let loads: Vec<V> = (0..K).map(|i| k.shared(head, i)).collect();
        let three = k.m.i32(3);
        let products: Vec<V> = loads.iter().map(|&l| k.m.bin(head, Bin::Mul, l, three)).collect();
        let opcode = k.m.i32(59);
        let reads: Vec<V> = (0..K)
            .map(|i| {
                let handle = k.m.i32(i);
                k.m.call(head, cb, vec![opcode, handle, counter])
            })
            .collect();
        let one = k.m.i32(1);
        let next = k.m.bin(head, Bin::Add, counter, one);
        let ten = k.m.i32(10);
        let more = k.m.cmp(head, pred::IULT, next, ten);
        let zero = k.m.i32(0);
        k.m.set_phi(counter, vec![(zero, entry), (next, head)]);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        let others: Vec<V> = (0..MID).map(|i| k.shared(exit, K + i)).collect();
        let mut sum = k.m.i32(0);
        for &o in &others {
            sum = k.m.bin(exit, Bin::Add, sum, o);
        }
        k.write(exit, 0, sum);
        for (i, ((&c, &l), &r)) in products.iter().zip(&loads).zip(&reads).enumerate() {
            let s = k.m.bin(exit, Bin::Add, c, l);
            let t = k.m.bin(exit, Bin::Add, s, r);
            k.write(exit, 1 + i as u32, t);
        }
        k.m.terminate(exit, Term::Ret);
        let mut m = k.m;
        assert!(super::with_gate(0, || m.spill_shrink()));
        assert_dominance(&m);
        for (i, &r) in reads.iter().enumerate() {
            assert_eq!(position(&m, inst(r)).0, head, "constant buffer read {i} left the loop");
        }
        for (i, &c) in products.iter().enumerate() {
            assert_eq!(position(&m, inst(c)).0, exit, "product {i}");
        }
    }

    #[test]
    fn a_program_under_the_gate_is_left_alone() {
        let mut k = kit();
        let b = k.m.new_block();
        let loads: Vec<V> = (0..20).map(|i| k.shared(b, i)).collect();
        let three = k.m.i32(3);
        let products: Vec<V> = loads.iter().map(|&l| k.m.bin(b, Bin::Mul, l, three)).collect();
        k.group_barrier(b);
        for (i, (&c, &l)) in products.iter().zip(&loads).enumerate() {
            let s = k.m.bin(b, Bin::Add, c, l);
            k.write(b, i as u32, s);
        }
        k.m.terminate(b, Term::Ret);
        let mut m = k.m;
        assert!(m.max_live() <= super::GATE);
        let kept = m.blocks[b].body.clone();
        assert!(!m.spill_shrink());
        assert_eq!(m.blocks[b].body, kept);
        // (forced past its gate, the same program does change)
        assert!(super::with_gate(0, || m.spill_shrink()));
        assert_ne!(m.blocks[b].body, kept);
    }

    #[test]
    fn off_unless_asked_and_then_the_module_is_byte_for_byte_the_same() {
        assert_eq!(DEFAULT & SPILL_SHRINK, 0);
        assert_eq!(MODULE & SPILL_SHRINK, 0);
        assert_eq!(ALL & SPILL_SHRINK, 0, "no BAREMETAL_SHADER_OPT value turns it on");
        let written = |passes: u32| {
            let (mut m, ..) = one_block();
            m.optimise(passes);
            m.write()
        };
        let off = written(DEFAULT);
        assert_eq!(written(DEFAULT), off);
        assert_eq!(written(DEFAULT | DEAD), written(DEFAULT));
        // (the same program does change with the pass: the comparison is not vacuous)
        assert_ne!(written(DEFAULT | SPILL_SHRINK), off);
    }

    #[test]
    fn ps_opt_3b_sinks_multi_op_pure_tree_and_drops_max_live() {
        // Multi-op pure trees `(l * 3) + (l ^ 5)` hoisted before a high-pressure middle section
        // where single-op sinking cannot move the root alone (2 operands > 1 result) without
        // moving the whole exclusive tree!
        let mut k = kit();
        let b = k.m.new_block();
        let loads: Vec<V> = (0..60).map(|i| k.shared(b, i)).collect();
        let three = k.m.i32(3);
        let five = k.m.i32(5);
        let mut trees = Vec::new();
        for &l in &loads {
            let a = k.m.bin(b, Bin::Mul, l, three);
            let c = k.m.bin(b, Bin::Xor, l, five);
            let t = k.m.bin(b, Bin::Add, a, c);
            trees.push(t);
        }
        // High-pressure middle region (`max_live > 96`).
        let others: Vec<V> = (0..60).map(|i| k.shared(b, 60 + i)).collect();
        let mut sum = k.m.i32(0);
        for &o in &others {
            sum = k.m.bin(b, Bin::Add, sum, o);
        }
        k.write(b, 0, sum);
        for (i, (&t, &l)) in trees.iter().zip(&loads).enumerate() {
            let out = k.m.bin(b, Bin::Add, t, l);
            k.write(b, i as u32 + 1, out);
        }
        k.m.terminate(b, Term::Ret);
        let mut m = k.m;
        let before = m.max_live();
        assert!(before > super::PS_OPT_GATE, "before={before}");
        let effects = effects_in_order(&m);
        assert!(m.ps_opt_intra_block_sink());
        assert_dominance(&m);
        assert_eq!(effects_in_order(&m), effects);
        let after = m.max_live();
        assert!(after < before, "strict monotonic drop required: {before} -> {after}");
    }

    #[test]
    fn ps_opt_3b_sinks_cbv_and_srv_sample_but_never_crosses_discard_or_store() {
        let mut k = kit();
        let int = k.int;
        let void = k.m.void();
        let i8t = k.m.int(8);
        let i1t = k.m.int(1);
        let pty = k.m.ptr(i8t);
        let handle = k.m.named_struct("dx.types.Handle", vec![pty]);
        let res_bind = k.m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
        let res_props = k.m.named_struct("dx.types.ResourceProperties", vec![int, int]);
        let cbuf_ret = k.m.named_struct("dx.types.CBufRet.i32", vec![int, int, int, int]);
        let res_ret = k.m.named_struct("dx.types.ResRet.i32", vec![int, int, int, int, int]);
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, attr, false)
        };
        let mk_bind = declare(
            &mut k.m,
            "dx.op.createHandleFromBinding",
            handle,
            vec![int, res_bind, int, i1t],
            Some(Attr::ReadNone),
        );
        let annotate = declare(
            &mut k.m,
            "dx.op.annotateHandle",
            handle,
            vec![int, handle, res_props],
            Some(Attr::ReadNone),
        );
        let cbload = declare(
            &mut k.m,
            "dx.op.cbufferLoadLegacy.i32",
            cbuf_ret,
            vec![int, handle, int],
            Some(Attr::ReadOnly),
        );
        let sample = declare(
            &mut k.m,
            "dx.op.sample.i32",
            res_ret,
            vec![int, handle, handle, int, int],
            Some(Attr::ReadOnly),
        );
        let discard = declare(&mut k.m, "dx.op.discard", void, vec![int, i1t], Some(Attr::NoUnwind));

        // Build constant CBV and SRV handles (props word0 bit 0x1000 == 0 => read-only SRV).
        let (z, f0, f1) = (k.m.i32(0), k.m.i32(1), k.m.i8(0));
        let bind_c = k.m.aggregate(res_bind, &[z, f0, z, f1]);
        let props_srv = k.m.aggregate(res_props, &[f0, z]);
        let no = k.m.bool(false);
        let b = k.m.new_block();
        let op217 = k.m.i32(217);
        let op216 = k.m.i32(216);
        let op59 = k.m.i32(59);
        let op60 = k.m.i32(60);
        let op82 = k.m.i32(82);
        let h_raw = k.m.call(b, mk_bind, vec![op217, bind_c, z, no]);
        let h_srv = k.m.call(b, annotate, vec![op216, h_raw, props_srv]);

        // Hoisted CBV loads + SRV sample BEFORE a `discard` (must NEVER cross `discard`!).
        let pre_cb = k.m.call(b, cbload, vec![op59, h_srv, z]);
        let pre_cb_x = k.m.extract(b, pre_cb, 0);
        let pre_smp = k.m.call(b, sample, vec![op60, h_srv, h_srv, z, z]);
        let pre_smp_x = k.m.extract(b, pre_smp, 0);
        let cond_c = k.m.bool(false);
        let disc = k.m.call(b, discard, vec![op82, cond_c]);

        // Hoisted CBV loads + SRV samples AFTER `discard` with NO intervening fence (CAN sink!).
        let mut post_vals = Vec::new();
        for i in 0..20u32 {
            let row = k.m.i32(i + 1);
            let cb = k.m.call(b, cbload, vec![op59, h_srv, row]);
            let x0 = k.m.extract(b, cb, 0);
            let x1 = k.m.extract(b, cb, 1);
            let x2 = k.m.extract(b, cb, 2);
            let x3 = k.m.extract(b, cb, 3);
            post_vals.push((x0, x1, x2, x3));
        }
        // High-pressure middle section (`> 96` live regs).
        let mid: Vec<V> = (0..60).map(|i| k.shared(b, i)).collect();
        let mut acc = k.m.i32(0);
        for &o in &mid {
            acc = k.m.bin(b, Bin::Add, acc, o);
        }
        let s_pre = k.m.bin(b, Bin::Add, pre_cb_x, pre_smp_x);
        acc = k.m.bin(b, Bin::Add, acc, s_pre);
        for (x0, x1, x2, x3) in post_vals {
            let s01 = k.m.bin(b, Bin::Add, x0, x1);
            let s23 = k.m.bin(b, Bin::Add, x2, x3);
            let s = k.m.bin(b, Bin::Add, s01, s23);
            acc = k.m.bin(b, Bin::Add, acc, s);
        }
        k.write(b, 0, acc);
        k.m.terminate(b, Term::Ret);

        let mut m = k.m;
        let before = m.max_live();
        assert!(before > super::PS_OPT_GATE, "before={before}");
        assert!(m.ps_opt_intra_block_sink());
        assert_dominance(&m);
        let after = m.max_live();
        assert!(after < before, "post-discard CBV loads must sink and cut max_live: {before} -> {after}");
        let disc_pos = position(&m, inst(disc)).1;
        assert!(
            position(&m, inst(pre_cb)).1 < disc_pos,
            "cbufferLoadLegacy must NEVER cross discard"
        );
        assert!(
            position(&m, inst(pre_smp)).1 < disc_pos,
            "implicit-LOD sample must NEVER cross discard"
        );
    }

    #[test]
    fn ps_opt_3b_strict_monotonic_guard_and_off_identity() {
        assert_eq!(DEFAULT & super::super::PS_OPT_SINK, 0);
        assert_eq!(MODULE & super::super::PS_OPT_SINK, 0);
        assert_eq!(ALL & super::super::PS_OPT_SINK, 0);
        // Under gate (<= 96): left completely unchanged.
        let mut k = kit();
        let b = k.m.new_block();
        let loads: Vec<V> = (0..10).map(|i| k.shared(b, i)).collect();
        let mut sum = k.m.i32(0);
        for &l in &loads {
            sum = k.m.bin(b, Bin::Add, sum, l);
        }
        k.write(b, 0, sum);
        k.m.terminate(b, Term::Ret);
        let mut m = k.m;
        assert!(m.max_live() <= super::PS_OPT_GATE);
        let orig = m.blocks[b].body.clone();
        assert!(!m.ps_opt_intra_block_sink());
        assert_eq!(m.blocks[b].body, orig);

        // UAV handle (`props` bit 0x1000 set) must NEVER be classified as a read-only SRV handle.
        let mut ku = kit();
        let int = ku.int;
        let i8t = ku.m.int(8);
        let i1t = ku.m.int(1);
        let pty = ku.m.ptr(i8t);
        let handle = ku.m.named_struct("dx.types.Handle", vec![pty]);
        let res_bind = ku.m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
        let res_props = ku.m.named_struct("dx.types.ResourceProperties", vec![int, int]);
        let res_ret = ku.m.named_struct("dx.types.ResRet.i32", vec![int, int, int, int, int]);
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, attr, false)
        };
        let mk_bind = declare(
            &mut ku.m,
            "dx.op.createHandleFromBinding",
            handle,
            vec![int, res_bind, int, i1t],
            Some(Attr::ReadNone),
        );
        let annotate = declare(
            &mut ku.m,
            "dx.op.annotateHandle",
            handle,
            vec![int, handle, res_props],
            Some(Attr::ReadNone),
        );
        let texload = declare(
            &mut ku.m,
            "dx.op.textureLoad.i32",
            res_ret,
            vec![int, handle, int, int],
            Some(Attr::ReadOnly),
        );
        let (z, f1, f_uav, f0_8) = (ku.m.i32(0), ku.m.i32(1), ku.m.i32(0x1001), ku.m.i8(0));
        let bind_c = ku.m.aggregate(res_bind, &[z, f1, z, f0_8]);
        let props_uav = ku.m.aggregate(res_props, &[f_uav, z]);
        let no = ku.m.bool(false);
        let bu = ku.m.new_block();
        let op217 = ku.m.i32(217);
        let op216 = ku.m.i32(216);
        let op66 = ku.m.i32(66);
        let h_raw = ku.m.call(bu, mk_bind, vec![op217, bind_c, z, no]);
        let h_uav = ku.m.call(bu, annotate, vec![op216, h_raw, props_uav]);
        let uav_ld = ku.m.call(bu, texload, vec![op66, h_uav, z, z]);
        let uav_x = ku.m.extract(bu, uav_ld, 0);
        ku.write(bu, 0, uav_x);
        ku.m.terminate(bu, Term::Ret);
        let effs = ku.m.effects();
        assert!(
            !ku.m.ps_opt_sinkable_read(inst(uav_ld), &effs),
            "UAV textureLoad (props bit 0x1000) must NEVER be sinkable"
        );

        // Two-block tie test: block b0 has irreducible peak > 110, block b1 has shrinkable peak ~100.
        // Global `max_live` does NOT strictly drop (remains b0's peak), so strict monotonic guard
        // (`regs_after >= regs_before`) MUST reject and restore the module untouched!
        let mut kt = kit();
        let b0 = kt.m.new_block();
        let b1 = kt.m.new_block();
        let b2 = kt.m.new_block();
        let big: Vec<V> = (0..115).map(|i| kt.shared(b0, i)).collect();
        let mut acc0 = kt.m.i32(0);
        for &v in &big {
            acc0 = kt.m.bin(b0, Bin::Add, acc0, v);
        }
        let one = kt.m.i32(1);
        let cond = kt.m.cmp(b0, pred::IULT, acc0, one);
        kt.m.terminate(b0, Term::CondBr(cond, b1, b2));
        // b1: hoisted pure tree + 98 shared loads -> local peak ~102, shrinkable, but < b0's peak!
        let base = kt.shared(b1, 200);
        let mut hoisted = Vec::new();
        for i in 0..8u32 {
            let c = kt.m.i32(i + 1);
            let t = kt.m.bin(b1, Bin::Add, base, c);
            hoisted.push(kt.m.bin(b1, Bin::Xor, t, c));
        }
        let mid: Vec<V> = (0..98).map(|i| kt.shared(b1, i)).collect();
        let mut acc1 = kt.m.i32(0);
        for &v in &mid {
            acc1 = kt.m.bin(b1, Bin::Add, acc1, v);
        }
        for v in hoisted {
            acc1 = kt.m.bin(b1, Bin::Add, acc1, v);
        }
        // Keep `base` live across `k_peak` so sinking each `hoisted` tree has strict local gain
        // (`freed = 2 halves, added = 0`) in `b1` while global `max_live` remains tied at `b0`!
        acc1 = kt.m.bin(b1, Bin::Add, acc1, base);
        kt.write(b1, 0, acc1);
        kt.m.terminate(b1, Term::Br(b2));
        kt.write(b2, 1, acc0);
        kt.m.terminate(b2, Term::Ret);
        let mut mt = kt.m;
        let orig_b1 = mt.blocks[b1].body.clone();
        assert!(mt.max_live() > super::PS_OPT_GATE);
        assert!(
            !mt.ps_opt_intra_block_sink(),
            "must reject when global max_live ties (strict monotonic)"
        );
        assert_eq!(mt.blocks[b1].body, orig_b1);
    }

    #[test]
    fn ps_opt_3b_p1_2_hoist_respects_alloca_operand_order() {
        // Case A: `Op::Alloca` defined at/after `k_peak`, used by `Op::Gep(alloca, [0, i0, i1, i2])`
        // whose 3 register indices (`6` halves > `4` halves pointer) are defined before `k_peak`.
        // `Hoist (B)` must NEVER hoist `Op::Gep` before its `Op::Alloca` base pointer!
        let build_case = |alloca_after_peak: bool| -> (Module, usize, u32, u32) {
            let mut k = kit();
            let b = k.m.new_block();
            let i0 = k.shared(b, 0);
            let i1 = k.shared(b, 1);
            let i2 = k.shared(b, 2);
            let arr1 = k.m.array(2, k.int);
            let arr2 = k.m.array(2, arr1);
            let arr3 = k.m.array(2, arr2);
            let elem_ptr_ty = k.m.ptr(k.int);
            let zero = k.m.i32(0);

            let slot_before = if !alloca_after_peak {
                // Place `alloca` after `i0..i2` (still `< k_peak`), so hoisting to `latest_def`
                // without scanning non-register operands would jump BEFORE `alloca`!
                Some(k.m.alloca(b, arr3))
            } else {
                None
            };

            let live: Vec<V> = (0..100).map(|idx| k.shared(b, idx + 10)).collect();
            let mut acc = k.m.i32(0);
            for &v in &live {
                acc = k.m.bin(b, Bin::Add, acc, v);
            }
            let slot = slot_before.unwrap_or_else(|| k.m.alloca(b, arr3));
            let gep = k.m.push(b, elem_ptr_ty, Op::Gep(arr3, slot, vec![zero, i0, i1, i2]));
            k.m.store(b, gep, acc);
            let loaded = k.m.load(b, gep);
            k.write(b, 0, loaded);
            k.m.terminate(b, Term::Ret);
            (k.m, b, inst(slot), inst(gep))
        };

        // Case A (`alloca` after `k_peak`): must not panic on `shrink_sound` and must keep
        // `pos(alloca) < pos(gep)`.
        let (mut m_after, b_after, slot_after, gep_after) = build_case(true);
        assert!(m_after.max_live() > super::PS_OPT_GATE);
        let _ = m_after.ps_opt_intra_block_sink();
        let pos_slot = m_after.blocks[b_after].body.iter().position(|&x| x == slot_after).unwrap();
        let pos_gep = m_after.blocks[b_after].body.iter().position(|&x| x == gep_after).unwrap();
        assert!(
            pos_slot < pos_gep,
            "Op::Gep must stay after Op::Alloca when alloca is at/after peak ({pos_slot} vs {pos_gep})"
        );

        // Case B (`alloca` after `i0..i2` but before `k_peak`): `Hoist (B)` reduces peak pressure
        // (kills 6 halves of indices for 4 halves of ptr!) while STILL placing `Op::Gep` strictly
        // after `Op::Alloca`!
        let (mut m_before, b_before, slot_before, gep_before) = build_case(false);
        let regs_before = m_before.max_live();
        assert!(regs_before > super::PS_OPT_GATE);
        assert!(
            m_before.ps_opt_intra_block_sink(),
            "Hoist (B) should still shrink pressure when alloca precedes peak"
        );
        assert!(m_before.max_live() < regs_before);
        let pos_slot = m_before.blocks[b_before].body.iter().position(|&x| x == slot_before).unwrap();
        let pos_gep = m_before.blocks[b_before].body.iter().position(|&x| x == gep_before).unwrap();
        assert!(
            pos_slot < pos_gep,
            "Op::Gep must stay after Op::Alloca when hoisted before peak ({pos_slot} vs {pos_gep})"
        );
    }
}
