//! [`SINK_D`](super::SINK_D) (Wave 7 W7-3, DESIGN-WAVE7-SILICON-CRUSH §3 and §6): the
//! console's compiler schedules a lane's buffer and texture reads far ahead of their readers,
//! for latency, on a budget of 256 VGPRs. Translated, each result is a per-thread value live
//! from the read to its reader, and most of the peak of the heaviest programs is such lane
//! values (`D` in the census), which [`REMAT`](super::REMAT) does not touch. Where a
//! program's estimated pressure ([`Module::max_live`]) is above [`GATE`], a read with an
//! explicit level of detail or none ([`READS`]) and its `extractvalue`s are moved, not copied,
//! to just before their first reader in the nearest block that dominates every reader (or,
//! where that block is in a loop the read is not in, the nearest one above it that is not).
//! The pure operations that computed only a moved read's address or handle follow it when
//! that keeps no more registers live than it frees.
//!
//! Exact, for each thread:
//! - The new place is dominated by the old one, and dominates every reader; every operand of
//!   what moved dominates its new place ([`Module::moves_dominate`], checked after the pass).
//! - The new place never runs more often than the old one: never in a loop deeper than the
//!   read's, and never in a block that can run again without the read's block running first
//!   (a sibling loop, an irreducible cycle: [`Module::runs_again_without`]). A thread that
//!   runs the new place ran the old one before it, and a read has no side effect (an
//!   out-of-bounds read gives zeros at either place).
//! - The read sees the same memory: no fence ([`Module::fence`]: a store or atomic a resource
//!   read could see, a barrier, any call with an effect) on any path from the read to its new
//!   place, unless no store of the dispatch changes the memory read (a bound view that is not
//!   a UAV, or any memory of a program that writes none; never the memory directory
//!   `SLOT_MEMORY` or the fault list `SLOT_FAULTS`). A store to private or groupshared memory
//!   is no fence: a resource read cannot see either.
//! - Never an implicit-LOD sample (`sample`, `sampleBias`, `sampleCmp`), a derivative, a wave
//!   or quad operation, or `getDimensions` (but see [`SINK_SAMPLES`](super::SINK_SAMPLES)).
//!
//! [`SINK_SAMPLES`](super::SINK_SAMPLES) (Wave 8, pixel programs): the console's compiler
//! hoists a pixel program's implicit-LOD samples ([`IMPLICIT`]) to its top too, and the
//! tiled-lighting and G-buffer programs keep their results live across their long lighting
//! code. Such a read takes its level of detail from its quad's other lanes, so it moves only
//! where exactly the lanes that ran it run, as often: further down its own block, or into a
//! block `d` that it dominates, that post-dominates it with no cycle on the way that avoids it
//! ([`Module::post_dominates`]), at the same loop depth, where neither runs again without the
//! other. Every lane of the quad that ran the read then reaches `d` once for each time it did,
//! with the same coordinates (values defined where the read was), so the derivatives, the level
//! and the texels are the same. The fence rules are those of every other read (a `discard` is
//! always one).
//!
//! The pass keeps its work only if the program's peak pressure drops.

use super::super::{FxHashMap, FxHashSet};

use super::super::census::Pressure;
use super::super::wave_schedule::read_only_view;
use super::super::{Const, Module, Op, Term, TypeDef, V, for_each_operand, successors};
use super::{Effect, Tree, dominates};
use crate::emit::{ROOT_CBV_SPACE, SLOT_FAULTS, SLOT_MEMORY};

/// Programs whose estimated peak ([`Module::max_live`]) is at most this many 32-bit registers
/// are left alone: the host's budget.
const GATE: u32 = 128;
/// Passes over the program: a moved read lets the operations of its address follow it, and
/// a read whose address was another read's result follow that one.
const ROUNDS: usize = 4;
/// The reads that move: buffer loads, and texture reads with an explicit level of detail or
/// none. The dot ends each name's stem, so `sampleCmpLevel`, `sampleCmpGrad`,
/// `textureGatherCmp` and `textureGatherRaw` are not among them, nor `sample`, `sampleBias`
/// and `sampleCmp`, whose level of detail is the quad's derivatives.
const READS: [&str; 6] = [
    "dx.op.rawBufferLoad.",
    "dx.op.bufferLoad.",
    "dx.op.textureLoad.",
    "dx.op.sampleLevel.",
    "dx.op.sampleGrad.",
    "dx.op.textureGather.",
];
/// The reads [`SINK_SAMPLES`](super::SINK_SAMPLES) moves: texture reads whose level of detail
/// is the quad's derivatives of their coordinates. The dot ends each stem, so `sampleCmpLevel`
/// and `sampleCmpLevelZero` are not among them.
const IMPLICIT: [&str; 4] = [
    "dx.op.sample.",
    "dx.op.sampleBias.",
    "dx.op.sampleCmp.",
    "dx.op.calculateLOD.",
];

/// Who reads a value.
#[derive(Clone, Copy)]
enum User {
    /// An instruction, wherever it now is.
    Inst(u32),
    /// The end of a block: its branch, or a join's input from it.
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
    /// Whether the program writes memory a resource read could see.
    writes: bool,
    /// Per block: whether it holds a [`Module::fence`].
    fenced: Vec<bool>,
    /// Per block: whether it holds a [`Module::hard_fence`] (unconditional even for steady reads).
    hard_fenced: Vec<bool>,
    /// Per instruction: the block that holds it now (`usize::MAX`: none reached).
    home: Vec<usize>,
    /// Per instruction: who reads it, in the blocks reached from the entry.
    users: Vec<Vec<User>>,
    /// Per block: liveness snapshot before the pass.
    pressure: &'a Pressure,
    /// The instructions moved.
    moved: FxHashSet<u32>,
}

/// The nearest block that dominates both `a` and `b`.
pub(super) fn common_dominator(idom: &[usize], depth: &[u32], mut a: usize, mut b: usize) -> usize {
    while a != b {
        if depth[a] >= depth[b] {
            a = idom[a];
        } else {
            b = idom[b];
        }
    }
    a
}

impl Module {
    /// [`SINK_D`](super::SINK_D) alone: [`Module::sink_reads`] of the explicit reads.
    #[cfg(test)]
    pub(super) fn sink_d_loads(&mut self) -> bool {
        self.sink_reads(true, false)
    }

    /// See the module's documentation: moves the [`READS`] if `explicit`
    /// ([`SINK_D`](super::SINK_D)) and the [`IMPLICIT`] ones if `implicit`
    /// ([`SINK_SAMPLES`](super::SINK_SAMPLES)). Whether the module changed.
    #[cfg(test)]
    pub(super) fn sink_reads(&mut self, explicit: bool, implicit: bool) -> bool {
        self.sink_reads_with(explicit, implicit, &mut None)
    }

    /// Like [`Module::sink_reads`], reusing and updating a cached [`Pressure`] across passes.
    pub(super) fn sink_reads_with(
        &mut self,
        explicit: bool,
        implicit: bool,
        pressure: &mut Option<Pressure>,
    ) -> bool {
        if self.blocks.is_empty() || !(explicit || implicit) {
            return false;
        }
        let before = match pressure.take() {
            Some(p) => p,
            None => match self.try_pressure() {
                Some(p) => p,
                None => return false,
            },
        };
        let peak = before.max;
        if peak.div_ceil(2) <= GATE {
            *pressure = Some(before);
            return false;
        }
        let mut facts = self.sink_facts(&before);
        let reads: Vec<u32> = facts
            .tree
            .order
            .iter()
            .flat_map(|&b| self.blocks[b].body.iter().copied())
            .filter(|&i| self.movable_read(i, &facts.effects, explicit, implicit))
            .collect();
        if reads.is_empty() {
            drop(facts);
            *pressure = Some(before);
            return false;
        }
        let saved = self.blocks.clone();
        for _ in 0..ROUNDS {
            let mut changed = false;
            // (last first: a read moved down to the read that takes its result follows it)
            for &l in reads.iter().rev() {
                changed |= self.sink_read(&mut facts, l);
            }
            let pure: Vec<u32> = facts
                .tree
                .order
                .iter()
                .flat_map(|&b| self.blocks[b].body.iter().copied())
                .filter(|&i| self.movable_pure(i, &facts.effects))
                .collect();
            for &p in pure.iter().rev() {
                changed |= self.sink_pure(&mut facts, p);
            }
            if !changed {
                break;
            }
        }
        let sound = self.moves_dominate(&facts);
        debug_assert!(sound, "a moved instruction does not dominate its readers");
        let moved_empty = facts.moved.is_empty();
        drop(facts);
        if moved_empty || !sound {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        }
        let Some(after) = self.try_pressure() else {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        };
        // (in the registers `max_live` gives: a half less that rounds to the same count is no gain)
        if after.max.div_ceil(2) >= peak.div_ceil(2) {
            self.blocks = saved;
            *pressure = Some(before);
            return false;
        }
        *pressure = Some(after);
        true
    }

    fn sink_facts<'a>(&self, pressure: &'a Pressure) -> Facts<'a> {
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut dom_depth = vec![0; n];
        for &b in tree.order.iter().skip(1) {
            dom_depth[b] = dom_depth[tree.idom[b]] + 1;
        }
        let loop_depth = self.loop_depths(&tree);
        let effects = self.effects();
        let fenced = self.blocks.iter().map(|b| b.body.iter().any(|&i| self.fence(i, &effects))).collect();
        let hard_fenced = self.blocks.iter().map(|b| b.body.iter().any(|&i| self.hard_fence(i, &effects))).collect();
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut users = vec![Vec::new(); self.insts.len()];
        for &b in &tree.order {
            let block = &self.blocks[b];
            for &i in block.phis.iter().chain(&block.body) {
                home[i as usize] = b;
            }
            for &i in &block.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        users[x as usize].push(User::Inst(i));
                    }
                });
            }
            for &phi in &block.phis {
                let Op::Phi(args) = &self.insts[phi as usize].op else { continue };
                for &(v, from) in args {
                    // (an input from a block not reached is never taken)
                    if let V::Inst(x) = v
                        && tree.idom.get(from).is_some_and(|&d| d != usize::MAX)
                    {
                        users[x as usize].push(User::End(from));
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = block.term {
                users[x as usize].push(User::End(b));
            }
        }
        Facts {
            tree,
            dom_depth,
            loop_depth,
            effects,
            writes: self.writes_memory(),
            fenced,
            hard_fenced,
            home,
            users,
            pressure,
            moved: FxHashSet::default(),
        }
    }

    /// Whether `id` is a read the pass moves: one of [`READS`] if `explicit`, one of
    /// [`IMPLICIT`] if `implicit`; never a derivative.
    fn movable_read(&self, id: u32, effects: &[Effect], explicit: bool, implicit: bool) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        let name = &self.funcs[*f as usize].name;
        effects[*f as usize] == Effect::Reads
            && !self.reads_quad(*f, args)
            && ((explicit && READS.iter().any(|p| name.starts_with(p)))
                || (implicit && IMPLICIT.iter().any(|p| name.starts_with(p))))
    }

    /// Whether `id` is one of the [`IMPLICIT`] reads, whose level of detail is its quad's.
    fn quad_lod(&self, id: u32) -> bool {
        let Op::Call(f, _) = &self.insts[id as usize].op else { return false };
        let name = &self.funcs[*f as usize].name;
        IMPLICIT.iter().any(|p| name.starts_with(p))
    }

    /// Whether every path from the end of `a` reaches `d` after finitely many blocks: `d`
    /// post-dominates `a`, and no cycle avoids it. In the graph without `d`, no block reachable
    /// from `a` (`a` included) may end the program or lie on a cycle (a self-loop, a natural
    /// loop, or a cycle with several entries): a lane caught in one might never come to `d`,
    /// and its quad's other lanes would take their derivatives there without it. `a` that ends
    /// the program itself is not post-dominated.
    fn post_dominates(&self, d: usize, a: usize) -> bool {
        const ON_PATH: u8 = 1;
        const DONE: u8 = 2;
        let mut state = vec![0u8; self.blocks.len()];
        state[a] = ON_PATH;
        // (depth-first: each block on the path with the index of its next successor)
        let mut path = vec![(a, 0usize)];
        while let Some((b, next)) = path.last_mut() {
            let to = successors(self.blocks[*b].term);
            if to.is_empty() {
                return false;
            }
            let Some(&s) = to.get(*next) else {
                state[*b] = DONE;
                path.pop();
                continue;
            };
            *next += 1;
            if s == d {
                continue;
            }
            match state[s] {
                ON_PATH => return false,
                DONE => {}
                _ => {
                    state[s] = ON_PATH;
                    path.push((s, 0));
                }
            }
        }
        true
    }

    /// Whether `id` is a pure operation that may follow a moved read: arithmetic, casts,
    /// compares, selects, extracts, addresses, and pure calls other than derivatives, wave
    /// and quad operations and `getDimensions`.
    fn movable_pure(&self, id: u32, effects: &[Effect]) -> bool {
        match &self.insts[id as usize].op {
            Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
            Op::Call(f, args) => {
                let name = &self.funcs[*f as usize].name;
                effects[*f as usize] == Effect::Pure
                    && !self.reads_quad(*f, args)
                    && !self.is_dynamic_uniform_heap_handle_inst(id)
                    && !["dx.op.getDimensions", "dx.op.wave", "dx.op.quad"].iter().any(|p| name.starts_with(p))
            }
            _ => false,
        }
    }

    /// Whether `id` is `dx.op.createHandleFromHeap` with a non-constant index and
    /// `nonUniform == false`: moving it across reconvergence could turn a wave-uniform
    /// index into a divergent one while keeping `nonUniform == false`.
    pub(super) fn is_dynamic_uniform_heap_handle_inst(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        if self.funcs[*f as usize].name != "dx.op.createHandleFromHeap" {
            return false;
        }
        let index_dynamic = !matches!(args.get(1), Some(V::Const(_)));
        let uniform = args.get(3).and_then(|&v| self.int_value(v)) == Some(0);
        index_dynamic && uniform
    }

    /// Whether handle value `v` derives from a dynamic `createHandleFromHeap(..., nonUniform=false)`.
    pub(super) fn uses_dynamic_uniform_heap_handle(&self, v: V) -> bool {
        let mut work = vec![v];
        // (a set: the walk goes through whole phi and select webs)
        let mut seen = FxHashSet::default();
        while let Some(cur) = work.pop() {
            let V::Inst(i) = cur else { continue };
            if !seen.insert(i) {
                continue;
            }
            if self.is_dynamic_uniform_heap_handle_inst(i) {
                return true;
            }
            match &self.insts[i as usize].op {
                Op::Call(f, args)
                    if matches!(
                        self.funcs[*f as usize].name.as_str(),
                        "dx.op.annotateHandle" | "dx.op.createHandleForLib"
                    ) =>
                {
                    if let Some(&inner) = args.get(1) {
                        work.push(inner);
                    }
                }
                Op::Select(_, t, e) => {
                    work.push(*t);
                    work.push(*e);
                }
                Op::Phi(args) => {
                    for &(in_v, _) in args {
                        work.push(in_v);
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Whether `id` is an ordinary non-atomic resource store whose target handle is positively
    /// known (across every `Select`/`Phi` leaf) to be neither `SLOT_MEMORY` nor `SLOT_FAULTS`.
    /// Only these may be bypassed by [`Self::steady`].
    fn ordinary_resource_store(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        let name = &self.funcs[*f as usize].name;
        ["dx.op.rawBufferStore.", "dx.op.bufferStore.", "dx.op.textureStore."]
            .iter()
            .any(|p| name.starts_with(p))
            && args.get(1).is_some_and(|&h| self.known_ordinary_handle(h))
    }

    /// Whether no read moves across `id`: a call with an effect (a store, an atomic, a
    /// barrier, an output, a discard), any atomic, or a store a resource read could see (not
    /// to private or groupshared memory).
    pub(super) fn fence(&self, id: u32, effects: &[Effect]) -> bool {
        match &self.insts[id as usize].op {
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            Op::Store(p, _) => !matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 0 | 3)),
            Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            _ => false,
        }
    }

    /// Hard ordering event that even a [`Self::steady`] read may never cross: `discard`,
    /// barriers, outputs, atomics, `SLOT_MEMORY`/`SLOT_FAULTS` stores, and non-local memory stores.
    fn hard_fence(&self, id: u32, effects: &[Effect]) -> bool {
        self.fence(id, effects) && !self.ordinary_resource_store(id)
    }

    /// Whether the read `l` reads memory no store of the dispatch changes, so that it may
    /// move across ordinary disjoint resource stores: a bound view that is not a UAV, or any
    /// view of a program that writes none; never the memory directory or the fault list.
    fn steady(&self, facts: &Facts<'_>, l: u32) -> bool {
        let Op::Call(_, args) = &self.insts[l as usize].op else { return false };
        args.get(1)
            .is_some_and(|&h| self.known_ordinary_handle(h) && (!facts.writes || read_only_view(self, h)))
    }

    /// Whether every handle leaf reachable from `h` (through `annotateHandle`,
    /// `createHandleForLib`, `Select`, and `Phi`) is positively known to be an ordinary
    /// descriptor — never `SLOT_MEMORY`, `SLOT_FAULTS`, or an unknown/untraceable handle.
    pub(super) fn known_ordinary_handle(&self, h: V) -> bool {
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
                    "dx.op.annotateHandle" | "dx.op.createHandleForLib" => {
                        let Some(&inner) = args.get(1) else { return false };
                        work.push(inner);
                    }
                    "dx.op.createHandleFromHeap" => {}
                    "dx.op.createHandleFromBinding" => {
                        let Some(&V::Const(c)) = args.get(1) else { return false };
                        if !self.is_ordinary_binding(c) {
                            return false;
                        }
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

    /// Whether binding constant `c` positively decodes as a `ResBind` aggregate whose
    /// `(lower..=upper, space)` range excludes both `SLOT_MEMORY` and `SLOT_FAULTS` in
    /// `ROOT_CBV_SPACE`. Unreadable, scalar, or inverted bindings return `false`.
    pub(super) fn is_ordinary_binding(&self, c: u32) -> bool {
        let Const::Aggregate(fields) = &self.consts[c as usize].1 else { return false };
        let field = |k: usize| fields.get(k).and_then(|&w| self.int_value(V::Const(w)));
        let (Some(lower), Some(upper), Some(space)) = (field(0), field(1), field(2)) else {
            return false;
        };
        let (lower, upper, space) = (lower as u32, upper as u32, space as u32);
        if lower > upper {
            return false;
        }
        if space == crate::emit::MEMORY_SPACE {
            // BareMetal reserves MEMORY_SPACE=2 for title memory dirty-marks & view writes (u0/u1).
            return false;
        }
        if space != u32::from(ROOT_CBV_SPACE) {
            return true;
        }
        let reserved = [u32::from(SLOT_MEMORY), u32::from(SLOT_FAULTS)];
        !reserved.iter().any(|&slot| lower <= slot && slot <= upper)
    }

    /// Whether `d` can run again after it ran without `a` running in between (`a` dominates
    /// `d`): `d` is in a loop or cycle that does not hold `a`.
    pub(super) fn runs_again_without(&self, d: usize, a: usize) -> bool {
        let mut seen = vec![false; self.blocks.len()];
        let mut work: Vec<usize> = successors(self.blocks[d].term).iter().copied().collect();
        while let Some(b) = work.pop() {
            if b == d {
                return true;
            }
            if b == a || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            work.extend(successors(self.blocks[b].term).iter().copied());
        }
        false
    }

    /// Whether a fenced block lies on a path from the end of `a` to the top of `d` that
    /// passes through neither (a path that runs `a` again runs the read again; one that
    /// runs `d` reaches the new place). When `only_hard` is true, only hard ordering events
    /// (discard, barriers, atomics, outputs, fault/memory stores) count.
    fn fence_between(&self, facts: &Facts<'_>, a: usize, d: usize, only_hard: bool) -> bool {
        let n = self.blocks.len();
        let mut after = vec![false; n];
        let mut work: Vec<usize> = successors(self.blocks[a].term).iter().copied().collect();
        while let Some(b) = work.pop() {
            if b == a || b == d || std::mem::replace(&mut after[b], true) {
                continue;
            }
            work.extend(successors(self.blocks[b].term).iter().copied());
        }
        let mut before = vec![false; n];
        let mut work = facts.tree.preds[d].clone();
        while let Some(b) = work.pop() {
            if b == a || b == d || std::mem::replace(&mut before[b], true) {
                continue;
            }
            work.extend(facts.tree.preds[b].iter().copied());
        }
        let table = if only_hard { &facts.hard_fenced } else { &facts.fenced };
        (0..n).any(|b| after[b] && before[b] && table[b])
    }

    /// Moves the read `l` and its extracts to just before their first reader in the nearest
    /// block that dominates every reader and runs no more often than `l`'s. Whether it moved.
    fn sink_read(&mut self, facts: &mut Facts<'_>, l: u32) -> bool {
        let a = facts.home[l as usize];
        if a == usize::MAX {
            return false;
        }
        let mut group = vec![l];
        for &u in &facts.users[l as usize] {
            if let User::Inst(e) = u
                && matches!(self.insts[e as usize].op, Op::Extract(V::Inst(x), _) if x == l)
                && !group.contains(&e)
            {
                group.push(e);
            }
        }
        // The readers of the group, and the nearest block that dominates them all.
        let mut readers = FxHashSet::default();
        let mut d = usize::MAX;
        for &g in &group {
            for &u in &facts.users[g as usize] {
                let b = match u {
                    User::Inst(x) if group.contains(&x) => continue,
                    User::Inst(x) => {
                        readers.insert(x);
                        facts.home[x as usize]
                    }
                    User::End(b) => b,
                };
                d = if d == usize::MAX { b } else { common_dominator(&facts.tree.idom, &facts.dom_depth, d, b) };
            }
        }
        if d == usize::MAX || !dominates(&facts.tree.idom, a, d) {
            return false;
        }
        // (never into a loop deeper than the read's, nor one that runs without it; a read whose
        // level of detail is its quad's only where every lane that ran it comes, as often)
        let quad = self.quad_lod(l);
        while d != a
            && (facts.loop_depth[d] > facts.loop_depth[a]
                || self.runs_again_without(d, a)
                || (quad
                    && (facts.loop_depth[d] != facts.loop_depth[a]
                        || self.runs_again_without(a, d)
                        || !self.post_dominates(d, a))))
        {
            d = facts.tree.idom[d];
        }
        // A read whose resource or sampler handle comes from a dynamic `createHandleFromHeap`
        // marked `nonUniform=false` must not cross block reconvergence (e.g. out of a
        // divergent loop), where active lanes may merge with distinct indices.
        if d != a
            && let Op::Call(_, args) = &self.insts[l as usize].op
            && (args.get(1).is_some_and(|&h| self.uses_dynamic_uniform_heap_handle(h))
                || args.get(2).is_some_and(|&h| self.uses_dynamic_uniform_heap_handle(h)))
        {
            d = a;
        }
        let first = |m: &Module, b: usize| {
            let body = &m.blocks[b].body;
            body.iter().position(|x| readers.contains(x)).unwrap_or(body.len())
        };
        let from = self.blocks[a].body.iter().position(|&x| x == l).expect("a read in its block");
        let steady = self.steady(facts, l);
        let fenced = |m: &Module, list: &[u32]| {
            if steady {
                list.iter().any(|&x| m.hard_fence(x, &facts.effects))
            } else {
                list.iter().any(|&x| m.fence(x, &facts.effects))
            }
        };
        if d == a {
            let to = first(self, a);
            if to <= from {
                return false;
            }
            let between = &self.blocks[a].body[from + 1..to];
            // (what is between is only this group or what the pass moved there: no gain)
            if !between.iter().any(|x| !group.contains(x) && !facts.moved.contains(x)) {
                return false;
            }
            if fenced(self, between) {
                return false;
            }
        } else if fenced(self, &self.blocks[a].body[from + 1..])
            || fenced(self, &self.blocks[d].body[..first(self, d)])
            || self.fence_between(facts, a, d, steady)
        {
            return false;
        }
        for &g in &group {
            let b = facts.home[g as usize];
            self.blocks[b].body.retain(|&x| x != g);
        }
        let at = first(self, d);
        for (k, &g) in group.iter().enumerate() {
            self.blocks[d].body.insert(at + k, g);
            facts.home[g as usize] = d;
            facts.moved.insert(g);
        }
        true
    }

    /// Moves the pure operation `p`, read only in one later block and by something moved
    /// there, to just before its first reader there, when the registers its operands then
    /// keep live up to there are no more than its own. Whether it moved.
    fn sink_pure(&mut self, facts: &mut Facts<'_>, p: u32) -> bool {
        let from = facts.home[p as usize];
        if from == usize::MAX {
            return false;
        }
        let mut to = usize::MAX;
        let mut after_moved = false;
        for &u in &facts.users[p as usize] {
            let User::Inst(x) = u else { return false };
            let b = facts.home[x as usize];
            if to != usize::MAX && to != b {
                return false;
            }
            to = b;
            after_moved |= facts.moved.contains(&x);
        }
        if to == usize::MAX
            || to == from
            || !after_moved
            || !dominates(&facts.tree.idom, from, to)
            || facts.loop_depth[to] > facts.loop_depth[from]
            || self.runs_again_without(to, from)
        {
            return false;
        }
        let mut added = 0;
        let mut seen = Vec::new();
        for_each_operand(&self.insts[p as usize].op, |v| {
            if let Some(q) = self.register(v)
                && !seen.contains(&q)
            {
                seen.push(q);
                if !facts.pressure.live_in_contains(to, q) {
                    added += self.halves(self.insts[q as usize].ty);
                }
            }
        });
        if added > self.halves(self.insts[p as usize].ty) {
            return false;
        }
        self.blocks[from].body.retain(|&x| x != p);
        let users = &facts.users[p as usize];
        let at = self.blocks[to]
            .body
            .iter()
            .position(|&x| users.iter().any(|&u| matches!(u, User::Inst(y) if y == x)))
            .expect("a reader in the block");
        self.blocks[to].body.insert(at, p);
        facts.home[p as usize] = to;
        facts.moved.insert(p);
        true
    }

    /// Whether every moved instruction's operands are defined where every path to it has run
    /// them, and it is where every path to each of its readers has run it.
    fn moves_dominate(&self, facts: &Facts<'_>) -> bool {
        let mut at = FxHashMap::default();
        for &b in &facts.tree.order {
            for &i in &self.blocks[b].phis {
                at.insert(i, (b, 0));
            }
            for (k, &i) in self.blocks[b].body.iter().enumerate() {
                at.insert(i, (b, k + 1));
            }
        }
        let idom = &facts.tree.idom;
        let precedes =
            |(b, k): (usize, usize), (c, j): (usize, usize)| if b == c { k < j } else { dominates(idom, b, c) };
        facts.moved.iter().all(|&m| {
            let Some(&place) = at.get(&m) else { return false };
            let mut fine = true;
            for_each_operand(&self.insts[m as usize].op, |v| {
                if let V::Inst(q) = v {
                    fine &= at.get(&q).is_some_and(|&def| precedes(def, place));
                }
            });
            fine && facts.users[m as usize].iter().all(|&u| match u {
                User::Inst(x) => at.get(&x).is_some_and(|&reader| precedes(place, reader)),
                User::End(b) => precedes(place, (b, usize::MAX)),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::FxHashMap;

    use super::super::super::{Attr, Bin, Module, Op, Term, Ty, V, for_each_operand, pred};
    use super::super::{ALL, DEAD, DEFAULT, MODULE, SINK_D, SINK_SAMPLES, dominates};

    /// The hoisted reads.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Read {
        Raw,
        Texel,
        Level,
        Grad,
        Gather,
        /// `sample`: its level of detail is the quad's derivatives.
        Implicit,
    }

    impl Read {
        fn name(self) -> &'static str {
            match self {
                Read::Raw => "dx.op.rawBufferLoad.i32",
                Read::Texel => "dx.op.textureLoad.i32",
                Read::Level => "dx.op.sampleLevel.i32",
                Read::Grad => "dx.op.sampleGrad.i32",
                Read::Gather => "dx.op.textureGather.i32",
                Read::Implicit => "dx.op.sample.i32",
            }
        }

        fn opcode(self) -> u32 {
            match self {
                Read::Raw => 139,
                Read::Texel => 66,
                Read::Level => 62,
                Read::Grad => 63,
                Read::Gather => 73,
                Read::Implicit => 60,
            }
        }

        fn sampled(self) -> bool {
            matches!(self, Read::Level | Read::Grad | Read::Gather | Read::Implicit)
        }
    }

    /// What stands between the reads and their readers.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Between {
        /// Shared-memory loads only.
        Nothing,
        /// One block: the reads, the shared-memory loads, the readers.
        SameBlock,
        /// A store to groupshared memory.
        GroupStore,
        /// A store to a UAV.
        Store,
        /// An atomic on a UAV.
        Atomic,
        /// A group barrier.
        Barrier,
        /// A store to a UAV on one side of a branch only.
        StoreOnOneSide,
        /// The readers are in a loop.
        Loop,
        /// The reads are in a loop, the readers in a later one.
        SiblingLoop,
        /// A `discard` (pixel programs).
        Discard,
        /// The readers on one side of a branch only (the other side ends the program).
        ReadersOnOneSide,
    }

    const N: u32 = 40;
    const MID: u32 = 100;

    struct Shape {
        read: Read,
        /// The view read is a UAV (else a bound SRV).
        writable: bool,
        between: Between,
        reads: u32,
        mid_loads: u32,
        /// Each read's index is a derivative plus a constant.
        derivative: bool,
    }

    impl Shape {
        fn new(read: Read, writable: bool, between: Between) -> Self {
            Self { read, writable, between, reads: N, mid_loads: MID, derivative: false }
        }
    }

    /// An RDNA-style hoisted program: `reads` reads at the top (in the entry, or in a loop
    /// after it), what `between` says, `mid_loads` loads from groupshared memory, and a last
    /// block (a loop for [`Between::Loop`] and [`Between::SiblingLoop`]) that adds every value
    /// up and stores the sum through a UAV. Gives the module, the reads' block and the last.
    fn hoisted(s: &Shape) -> (Module, usize, usize) {
        let mut m = Module::default();
        let entry = m.new_block();
        let int = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let void = m.void();
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
        let bool_t = m.int(1);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![int; 5]);
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, Some(attr), false)
        };
        let bind = declare(
            &mut m,
            "dx.op.createHandleFromBinding",
            handle,
            vec![int, bind_ty, int, bool_t],
            Attr::ReadNone,
        );
        let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
        let params = if s.read.sampled() { vec![int, handle, handle, int] } else { vec![int, handle, int] };
        let load = declare(&mut m, s.read.name(), ret, params, Attr::ReadOnly);
        let store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
        let atomic = declare(&mut m, "dx.op.atomicBinOp.i32", int, vec![int, handle, int, int], Attr::NoUnwind);
        let barrier = declare(&mut m, "dx.op.barrier", void, vec![int, int], Attr::NoDuplicate);
        // (declared only where used: the other shapes' modules stay as they were)
        let discard = (s.between == Between::Discard)
            .then(|| declare(&mut m, "dx.op.discard", void, vec![int, bool_t], Attr::NoUnwind));
        let unary = declare(&mut m, "dx.op.unary.i32", int, vec![int, int], Attr::ReadNone);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let view = |m: &mut Module, at: usize, n: u32, kind: u32| {
            let class = if kind & 0x1000 != 0 { 1 } else if kind == 14 { 3 } else { 0 };
            let bfields = [m.i32(n), m.i32(n), m.i32(0), m.i8(class)];
            let rb = m.aggregate(bind_ty, &bfields);
            let (opcode, index, nu) = (m.i32(217), m.i32(n), m.bool(false));
            let h = m.call(at, bind, vec![opcode, rb, index, nu]);
            let fields = [m.i32(kind), m.i32(0)];
            let p = m.aggregate(props, &fields);
            let opcode = m.i32(216);
            m.call(at, annotate, vec![opcode, h, p])
        };
        const UAV: u32 = 11 | 0x1000;
        let source = view(&mut m, entry, 0, if s.writable { UAV } else { 11 });
        let sampler = view(&mut m, entry, 2, 14);
        let quad = s.derivative.then(|| {
            let (opcode, x) = (m.i32(83), m.i32(7));
            m.call(entry, unary, vec![opcode, x])
        });
        let home = if s.between == Between::SiblingLoop {
            let home = m.new_block();
            m.terminate(entry, Term::Br(home));
            home
        } else {
            entry
        };
        let values: Vec<V> = (0..s.reads)
            .map(|k| {
                let mut index = m.i32(k);
                if let Some(q) = quad {
                    index = m.bin(home, Bin::Add, q, index);
                }
                let opcode = m.i32(s.read.opcode());
                let args =
                    if s.read.sampled() { vec![opcode, source, sampler, index] } else { vec![opcode, source, index] };
                let r = m.call(home, load, args);
                m.extract(home, r, 0)
            })
            .collect();
        let mid = if s.between == Between::SameBlock { home } else { m.new_block() };
        match s.between {
            Between::SameBlock => {}
            Between::StoreOnOneSide => {
                let (left, right) = (m.new_block(), m.new_block());
                let c = m.bool(true);
                m.terminate(home, Term::CondBr(c, left, right));
                let uav = view(&mut m, left, 1, UAV);
                let (opcode, zero) = (m.i32(140), m.i32(0));
                m.call(left, store, vec![opcode, uav, zero, zero]);
                m.terminate(left, Term::Br(mid));
                m.terminate(right, Term::Br(mid));
            }
            Between::SiblingLoop => {
                let again = m.bool(true);
                m.terminate(home, Term::CondBr(again, home, mid));
            }
            _ => m.terminate(home, Term::Br(mid)),
        }
        let lds_ty = m.array(s.mid_loads.max(1), int);
        let lds = m.global("lds", lds_ty, 3);
        let (zero, one) = (m.i32(0), m.i32(1));
        match s.between {
            Between::GroupStore => {
                let at = m.element(mid, lds, zero);
                m.store(mid, at, one);
            }
            Between::Store => {
                let uav = view(&mut m, mid, 1, UAV);
                let opcode = m.i32(140);
                m.call(mid, store, vec![opcode, uav, zero, one]);
            }
            Between::Atomic => {
                let uav = view(&mut m, mid, 1, UAV);
                let opcode = m.i32(78);
                m.call(mid, atomic, vec![opcode, uav, zero, one]);
            }
            Between::Discard => {
                let (opcode, kill) = (m.i32(82), m.bool(false));
                m.call(mid, discard.expect("declared for the shape"), vec![opcode, kill]);
            }
            Between::Barrier => {
                let (opcode, flags) = (m.i32(80), m.i32(3));
                m.call(mid, barrier, vec![opcode, flags]);
            }
            _ => {}
        }
        let others: Vec<V> = (0..s.mid_loads)
            .map(|k| {
                let index = m.i32(k);
                let at = m.element(mid, lds, index);
                m.load(mid, at)
            })
            .collect();
        let last = if s.between == Between::SameBlock {
            mid
        } else if s.between == Between::ReadersOnOneSide {
            let (last, skip) = (m.new_block(), m.new_block());
            let c = m.bool(true);
            m.terminate(mid, Term::CondBr(c, last, skip));
            m.terminate(skip, Term::Ret);
            last
        } else {
            let last = m.new_block();
            m.terminate(mid, Term::Br(last));
            last
        };
        let out = view(&mut m, last, 1, UAV);
        let mut sum = m.i32(0);
        for &v in values.iter().chain(&others) {
            sum = m.bin(last, Bin::Add, sum, v);
        }
        let opcode = m.i32(140);
        m.call(last, store, vec![opcode, out, zero, sum]);
        if matches!(s.between, Between::Loop | Between::SiblingLoop) {
            let exit = m.new_block();
            let again = m.bool(true);
            m.terminate(last, Term::CondBr(again, last, exit));
            m.terminate(exit, Term::Ret);
        } else {
            m.terminate(last, Term::Ret);
        }
        (m, home, last)
    }

    /// Calls in block `b` of functions whose names start with `name`.
    fn calls(m: &Module, b: usize, name: &str) -> usize {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs[*f as usize].name.starts_with(name)))
            .count()
    }

    fn bodies(m: &Module) -> Vec<Vec<u32>> {
        m.blocks.iter().map(|b| b.body.clone()).collect()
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
                let (d, dk) = *at.get(&i).unwrap_or_else(|| panic!("{i} read in {b} is not placed"));
                assert!(if d == b { dk < k } else { dominates(&tree.idom, d, b) }, "{i} read in {b}");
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
    fn hoisted_reads_sink_to_their_readers_only_where_nothing_can_change_them() {
        use Between::*;
        use Read::*;
        for (read, writable, between, moves) in [
            // a lane read of a view the program writes, over a write-free region
            (Raw, true, Nothing, true),
            (Texel, true, Nothing, true),
            (Level, true, Nothing, true),
            (Grad, true, Nothing, true),
            (Gather, true, Nothing, true),
            // (a resource read cannot see groupshared memory)
            (Raw, true, GroupStore, true),
            // (no store of the dispatch changes a bound SRV: ordinary disjoint stores do not matter,
            //  but hard ordering events like barriers remain unconditional)
            (Raw, false, Store, true),
            (Level, false, Barrier, false),
            // a store, atomic or barrier on any path between a writable view's read and its readers
            (Raw, true, Store, false),
            (Texel, true, Atomic, false),
            (Level, true, Barrier, false),
            (Raw, true, StoreOnOneSide, false),
            // never into a deeper loop, nor into a loop that runs without the read
            (Raw, false, Loop, false),
            (Level, false, Loop, false),
            (Raw, false, SiblingLoop, false),
            // never an implicit-LOD sample
            (Implicit, false, Nothing, false),
            (Implicit, true, Nothing, false),
        ] {
            let what = format!("{read:?} writable {writable} {between:?}");
            let (mut m, home, last) = hoisted(&Shape::new(read, writable, between));
            let before = m.max_live();
            assert!(before > super::GATE, "{what}: {before}");
            if moves {
                m.optimise(SINK_D | DEAD);
                let after = m.max_live();
                assert!(after < before, "{what}: {before} -> {after}");
                assert_eq!(calls(&m, home, read.name()), 0, "{what}");
                assert_eq!(calls(&m, last, read.name()), N as usize, "{what}");
                // (the handles read follow their reads; nothing is left in the entry)
                assert_eq!(calls(&m, home, "dx.op.annotateHandle"), 0, "{what}");
            } else {
                let kept = bodies(&m);
                assert!(!m.sink_d_loads(), "{what}");
                assert_eq!(bodies(&m), kept, "{what}");
                assert_eq!(m.max_live(), before, "{what}");
                assert_eq!(calls(&m, home, read.name()), N as usize, "{what}");
                assert_eq!(calls(&m, last, read.name()), 0, "{what}");
            }
            assert_dominance(&m);
        }
    }

    #[test]
    fn reads_hoisted_in_one_block_sink_to_their_readers_in_it() {
        let (mut m, home, _) = hoisted(&Shape::new(Read::Raw, true, Between::SameBlock));
        let before = m.max_live();
        assert!(before > super::GATE, "{before}");
        assert!(m.sink_d_loads());
        assert!(m.max_live() < before, "{before} -> {}", m.max_live());
        let body = &m.blocks[home].body;
        let is_read = |i: u32| matches!(&m.insts[i as usize].op,
            Op::Call(f, _) if m.funcs[*f as usize].name == Read::Raw.name());
        let last_lds = body.iter().rposition(|&i| matches!(m.insts[i as usize].op, Op::Load(_))).unwrap();
        let reads: Vec<usize> = (0..body.len()).filter(|&k| is_read(body[k])).collect();
        assert_eq!(reads.len(), N as usize);
        // (each read is now after every shared-memory load, its extract right after it)
        assert!(reads.iter().all(|&k| k > last_lds), "{reads:?} vs {last_lds}");
        let extract_follows = |k: usize| {
            matches!(m.insts[body[k + 1] as usize].op, Op::Extract(V::Inst(r), 0) if r == body[k])
        };
        assert!(reads.iter().all(|&k| extract_follows(k)));
        assert_dominance(&m);
    }

    #[test]
    fn a_derivative_in_an_address_stays_where_it_is() {
        let shape = Shape { derivative: true, ..Shape::new(Read::Level, true, Between::Nothing) };
        let (mut m, home, last) = hoisted(&shape);
        let before = m.max_live();
        assert!(before > super::GATE, "{before}");
        m.optimise(SINK_D | DEAD);
        assert!(m.max_live() < before);
        assert_eq!(calls(&m, last, Read::Level.name()), N as usize);
        // (the reads' address arithmetic follows them; the derivative, read across the quad, does not)
        assert_eq!(calls(&m, home, "dx.op.unary"), 1);
        assert_eq!(calls(&m, last, "dx.op.unary"), 0);
        let adds_left = m.blocks[home]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Add, ..)))
            .count();
        assert_eq!(adds_left, 0);
        assert_dominance(&m);
    }

    #[test]
    fn a_program_under_the_gate_is_left_alone() {
        let shape = Shape { mid_loads: 60, ..Shape::new(Read::Raw, true, Between::Nothing) };
        let (mut m, home, _) = hoisted(&shape);
        assert!(m.max_live() <= super::GATE, "{}", m.max_live());
        let kept = bodies(&m);
        assert!(!m.sink_d_loads());
        assert_eq!(bodies(&m), kept);
        m.optimise(SINK_D | DEAD);
        assert_eq!(calls(&m, home, Read::Raw.name()), N as usize);
    }

    /// What [`SINK_SAMPLES`] does with a shape's implicit-LOD samples.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Sampled {
        /// They move down to their readers in the last block.
        Move,
        /// Nothing moves at all.
        Stay,
        /// None reaches the last block (the pass may move them within lanes-equal blocks above
        /// it, and keeps that only if the pressure drops).
        NotIntoLast,
    }

    #[test]
    fn implicit_samples_sink_with_their_switch_only_where_exactly_their_lanes_run() {
        use Between::*;
        use Sampled::*;
        for (between, expect) in [
            // every lane that ran the samples reaches their readers, once: further down one
            // block, a straight run, a branch whose sides join again before the readers
            (SameBlock, Move),
            (Nothing, Move),
            (GroupStore, Move),
            (StoreOnOneSide, Move),
            // the readers on one side of a branch only: not every lane of the quad comes
            (ReadersOnOneSide, NotIntoLast),
            // never across a discard or a barrier
            (Discard, Stay),
            (Barrier, Stay),
            // never into a loop, nor into one that runs without the samples
            (Loop, NotIntoLast),
            (SiblingLoop, NotIntoLast),
        ] {
            let what = format!("{between:?}");
            let (mut m, home, last) = hoisted(&Shape::new(Read::Implicit, false, between));
            let before = m.max_live();
            assert!(before > super::GATE, "{what}: {before}");
            // (SINK_D alone never moves them)
            let kept = bodies(&m);
            assert!(!m.sink_d_loads(), "{what}");
            assert_eq!(bodies(&m), kept, "{what}");
            match expect {
                Move => {
                    m.optimise(SINK_SAMPLES | DEAD);
                    let after = m.max_live();
                    assert!(after < before, "{what}: {before} -> {after}");
                    assert_eq!(calls(&m, last, Read::Implicit.name()), N as usize, "{what}");
                    if home != last {
                        assert_eq!(calls(&m, home, Read::Implicit.name()), 0, "{what}");
                    }
                }
                Stay => {
                    assert!(!m.sink_reads(false, true), "{what}");
                    assert_eq!(bodies(&m), kept, "{what}");
                    assert_eq!(calls(&m, home, Read::Implicit.name()), N as usize, "{what}");
                }
                NotIntoLast => {
                    m.sink_reads(false, true);
                    assert!(m.max_live() <= before, "{what}");
                    assert_eq!(calls(&m, last, Read::Implicit.name()), 0, "{what}");
                }
            }
            assert_dominance(&m);
        }
    }

    #[test]
    fn the_samples_switch_moves_no_explicit_read_and_the_loads_switch_still_does() {
        let (mut m, home, last) = hoisted(&Shape::new(Read::Raw, false, Between::ReadersOnOneSide));
        let kept = bodies(&m);
        assert!(!m.sink_reads(false, true));
        assert_eq!(bodies(&m), kept);
        // (an explicit read is lane-local: it goes down into one side of the branch)
        assert!(m.sink_d_loads());
        assert_eq!(calls(&m, home, Read::Raw.name()), 0);
        assert_eq!(calls(&m, last, Read::Raw.name()), N as usize);
        assert_dominance(&m);
    }

    #[test]
    fn both_switches_move_both_kinds_of_read() {
        for read in [Read::Raw, Read::Level, Read::Implicit] {
            let (mut m, home, last) = hoisted(&Shape::new(read, false, Between::Nothing));
            m.optimise(SINK_D | SINK_SAMPLES | DEAD);
            assert_eq!(calls(&m, home, read.name()), 0, "{read:?}");
            assert_eq!(calls(&m, last, read.name()), N as usize, "{read:?}");
            assert_dominance(&m);
        }
    }

    #[test]
    fn a_block_post_dominates_where_every_path_on_passes_it() {
        let (m, home, last) = hoisted(&Shape::new(Read::Implicit, false, Between::StoreOnOneSide));
        assert!(m.post_dominates(last, home), "the sides join before the readers");
        // (the last block ends the program: nothing post-dominates it)
        assert!(!m.post_dominates(home, last));
        let (m, home, last) = hoisted(&Shape::new(Read::Implicit, false, Between::ReadersOnOneSide));
        assert!(!m.post_dominates(last, home), "the other side ends the program first");
        let (m, home, last) = hoisted(&Shape::new(Read::Implicit, false, Between::Loop));
        assert!(m.post_dominates(last, home), "every path leaves through the loop");
    }

    /// A graph of `n` empty blocks with the given edges (one successor: `Br`; two: `CondBr`;
    /// none: `Ret`).
    fn graph(n: usize, edges: &[&[usize]]) -> Module {
        let mut m = Module::default();
        let blocks: Vec<usize> = (0..n).map(|_| m.new_block()).collect();
        let c = m.bool(true);
        for (b, to) in edges.iter().enumerate() {
            let term = match **to {
                [] => Term::Ret,
                [t] => Term::Br(blocks[t]),
                [t, f] => Term::CondBr(c, blocks[t], blocks[f]),
                _ => unreachable!(),
            };
            m.terminate(blocks[b], term);
        }
        m
    }

    #[test]
    fn a_cycle_that_bypasses_the_block_breaks_post_dominance() {
        // A(0) -> {D(1), L(2)}, L -> L: a lane in L may never reach D (or the end)
        let m = graph(3, &[&[1, 2], &[], &[2]]);
        assert!(!m.post_dominates(1, 0), "self-loop bypass");
        // A(0) -> {D(1), E(4)}, E -> {X(2), Y(3)}, X <-> Y: a cycle with two entries, not through D
        let m = graph(5, &[&[1, 4], &[], &[3], &[2], &[2, 3]]);
        assert!(!m.post_dominates(1, 0), "two-entry cycle bypass");
        // (the same cycle with an exit to D: still a path that never reaches it)
        let m = graph(4, &[&[1, 2], &[], &[3, 1], &[2]]);
        assert!(!m.post_dominates(1, 0), "cycle with an exit to D");
        // a cycle through D itself is fine: every path from A comes to D first
        let m = graph(4, &[&[1, 2], &[3], &[1], &[1, 3]]);
        assert!(m.post_dominates(1, 0), "cycles only after D");
        // a cycle on A itself bypasses D
        let m = graph(2, &[&[0, 1], &[]]);
        assert!(!m.post_dominates(1, 0), "A loops on itself");
    }

    #[test]
    fn off_unless_asked_samples_and_then_the_module_is_byte_for_byte_the_same() {
        assert_eq!(DEFAULT & SINK_SAMPLES, 0);
        assert_eq!(MODULE & SINK_SAMPLES, 0);
        assert_eq!(ALL & SINK_SAMPLES, 0, "no BAREMETAL_SHADER_OPT value turns it on");
        let shape = Shape::new(Read::Implicit, false, Between::Nothing);
        let written = |passes: u32| {
            let (mut m, ..) = hoisted(&shape);
            m.optimise(passes);
            m.write()
        };
        let off = written(DEFAULT);
        // (SINK_D's switch alone leaves a pixel program's samples where they were)
        assert_eq!(written(DEFAULT | SINK_D), off);
        // (the same program does change with the pass: the comparison is not vacuous)
        assert_ne!(written(DEFAULT | SINK_SAMPLES), off);
    }

    #[test]
    fn off_unless_asked_and_then_the_module_is_byte_for_byte_the_same() {
        assert_eq!(DEFAULT & SINK_D, 0);
        assert_eq!(MODULE & SINK_D, 0);
        assert_eq!(ALL & SINK_D, 0, "no BAREMETAL_SHADER_OPT value turns it on");
        let shape = Shape::new(Read::Raw, true, Between::Nothing);
        let written = |passes: u32| {
            let (mut m, ..) = hoisted(&shape);
            m.optimise(passes);
            m.write()
        };
        let off = written(DEFAULT);
        assert_eq!(written(DEFAULT), off);
        // (the same program does change with the pass: the comparison is not vacuous)
        assert_ne!(written(DEFAULT | SINK_D), off);
    }

    /// Regression for P1-1: a pixel shader that reads a UAV with no UAV writes anywhere
    /// (`steady == true`) must never sink a UAV read past `dx.op.discard` (which precedes
    /// a `quadReadLaneAt` reading the neighbor's pre-discard UAV value).
    #[test]
    fn uav_load_never_moves_past_discard_even_without_uav_writes() {
        for same_block in [false, true] {
            let mut m = Module::default();
            let entry = m.new_block();
            let int = m.int(32);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let bool_t = m.int(1);
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
            let ret = m.named_struct("dx.types.ResRet.i32", vec![int; 5]);
            let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
                let ty = m.func_ty(ret, params);
                m.ptr(ty);
                m.function(name, ty, Some(attr), false)
            };
            let bind = declare(
                &mut m,
                "dx.op.createHandleFromBinding",
                handle,
                vec![int, bind_ty, int, bool_t],
                Attr::ReadNone,
            );
            let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
            let load = declare(&mut m, "dx.op.rawBufferLoad.i32", ret, vec![int, handle, int], Attr::ReadOnly);
            let discard = declare(&mut m, "dx.op.discard", void, vec![int, bool_t], Attr::NoUnwind);
            let tid_fn = declare(&mut m, "dx.op.threadId.i32", int, vec![int, int], Attr::ReadNone);
            let quad = declare(&mut m, "dx.op.quadReadLaneAt.i32", int, vec![int, int, int], Attr::ReadNone);
            let store_out = declare(&mut m, "dx.op.storeOutput.i32", void, vec![int, int, int, i8t, int], Attr::NoUnwind);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let idx0 = m.i32(0);
            let bfields = [idx0, idx0, idx0, m.i8(1)];
            let rb = m.aggregate(bind_ty, &bfields);
            let (op_bind, nu) = (m.i32(217), m.bool(false));
            let h = m.call(entry, bind, vec![op_bind, rb, idx0, nu]);
            let uav_fields = [m.i32(11 | 0x1000), m.i32(0)];
            let p = m.aggregate(props, &uav_fields);
            let op_ann = m.i32(216);
            let uav = m.call(entry, annotate, vec![op_ann, h, p]);
            assert!(m.known_ordinary_handle(uav), "fixture UAV binding must qualify as steady");
            let values: Vec<V> = (0..N)
                .map(|k| {
                    let (op, idx) = (m.i32(139), m.i32(k));
                    let r = m.call(entry, load, vec![op, uav, idx]);
                    m.extract(entry, r, 0)
                })
                .collect();
            let mid = if same_block { entry } else { let b = m.new_block(); m.terminate(entry, Term::Br(b)); b };
            // Lane-dependent conditional discard: lane 0 is discarded, surviving lanes read lane 0 via quad shuffle.
            let (op_tid, comp0) = (m.i32(93), m.i32(0));
            let lane_id = m.call(mid, tid_fn, vec![op_tid, comp0]);
            let cond = m.cmp(mid, pred::EQ, lane_id, idx0);
            let op_disc = m.i32(82);
            m.call(mid, discard, vec![op_disc, cond]);
            let lds_ty = m.array(MID, int);
            let lds = m.global("lds", lds_ty, 3);
            let others: Vec<V> = (0..MID)
                .map(|k| {
                    let idx = m.i32(k);
                    let at = m.element(mid, lds, idx);
                    m.load(mid, at)
                })
                .collect();
            let last = if same_block { mid } else { let b = m.new_block(); m.terminate(mid, Term::Br(b)); b };
            let mut sum = m.i32(0);
            for &v in &values {
                let (op_q, lane) = (m.i32(122), m.i32(0));
                let q = m.call(last, quad, vec![op_q, v, lane]);
                sum = m.bin(last, Bin::Add, sum, q);
            }
            for &v in &others {
                sum = m.bin(last, Bin::Add, sum, v);
            }
            let (op_out, z0, z1, col) = (m.i32(5), m.i32(0), m.i32(0), m.i8(0));
            m.call(last, store_out, vec![op_out, z0, z1, col, sum]);
            m.terminate(last, Term::Ret);

            assert!(!m.writes_memory(), "test shader must have no UAV writes");
            assert!(m.max_live() > super::GATE);
            let kept = bodies(&m);
            assert!(!m.sink_d_loads(), "same_block={same_block}: read must not move past discard");
            assert_eq!(bodies(&m), kept);
            assert_dominance(&m);
        }
    }

    /// Regression for P1-2: a dynamic `createHandleFromHeap(k, false, false)` (marked
    /// uniform) and its reads inside a lane-divergent loop must never sink out of the loop
    /// to a post-loop reconvergence block where lanes exiting on different iterations carry
    /// distinct `k` values.
    #[test]
    fn dynamic_uniform_heap_handle_never_sinks_out_of_divergent_loop() {
        let mut m = Module::default();
        let entry = m.new_block();
        let loop_b = m.new_block();
        let exit = m.new_block();
        let int = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let bool_t = m.int(1);
        let void = m.void();
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![int; 5]);
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, Some(attr), false)
        };
        let from_heap = declare(
            &mut m,
            "dx.op.createHandleFromHeap",
            handle,
            vec![int, int, bool_t, bool_t],
            Attr::ReadNone,
        );
        let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
        let load = declare(&mut m, "dx.op.rawBufferLoad.i32", ret, vec![int, handle, int], Attr::ReadOnly);
        let store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
        let tid_fn = declare(&mut m, "dx.op.threadId.i32", int, vec![int, int], Attr::ReadNone);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let zero = m.i32(0);
        let one = m.i32(1);
        let op_tid = m.i32(93);
        let lane_limit = m.call(entry, tid_fn, vec![op_tid, zero]);
        m.terminate(entry, Term::Br(loop_b));

        // Loop header with dynamic iteration counter `k` (uniform inside each iteration,
        // divergent across lanes that exit on iterations 0 vs 1 via `k < lane_limit`).
        let k_phi = m.phi(loop_b, int);
        let (op_heap, not_sampler, uniform) = (m.i32(218), m.bool(false), m.bool(false));
        let raw_h = m.call(loop_b, from_heap, vec![op_heap, k_phi, not_sampler, uniform]);
        let srv_fields = [m.i32(11), m.i32(0)];
        let srv_props = m.aggregate(props, &srv_fields);
        let op_ann = m.i32(216);
        let h = m.call(loop_b, annotate, vec![op_ann, raw_h, srv_props]);
        let values: Vec<V> = (0..N)
            .map(|i| {
                let (op, off) = (m.i32(139), m.i32(i));
                let r = m.call(loop_b, load, vec![op, h, off]);
                m.extract(loop_b, r, 0)
            })
            .collect();
        let next_k = m.bin(loop_b, Bin::Add, k_phi, one);
        let again = m.cmp(loop_b, pred::IULT, k_phi, lane_limit);
        if let V::Inst(phi_id) = k_phi {
            m.insts[phi_id as usize].op = Op::Phi(vec![(zero, entry), (next_k, loop_b)]);
        }
        m.terminate(loop_b, Term::CondBr(again, loop_b, exit));

        // Post-loop reconvergence block with high register pressure before using `values`.
        let lds_ty = m.array(MID, int);
        let lds = m.global("lds", lds_ty, 3);
        let others: Vec<V> = (0..MID)
            .map(|i| {
                let idx = m.i32(i);
                let at = m.element(exit, lds, idx);
                m.load(exit, at)
            })
            .collect();
        let mut sum = zero;
        for &v in values.iter().chain(&others) {
            sum = m.bin(exit, Bin::Add, sum, v);
        }
        let op_h2 = m.i32(218);
        let out_raw = m.call(exit, from_heap, vec![op_h2, zero, not_sampler, uniform]);
        let uav_fields = [m.i32(11 | 0x1000), m.i32(0)];
        let uav_props = m.aggregate(props, &uav_fields);
        let op_a2 = m.i32(216);
        let out_h = m.call(exit, annotate, vec![op_a2, out_raw, uav_props]);
        let op_st = m.i32(140);
        m.call(exit, store, vec![op_st, out_h, zero, sum]);
        m.terminate(exit, Term::Ret);

        assert!(m.max_live() > super::GATE);
        let kept = bodies(&m);
        assert!(!m.sink_d_loads(), "dynamic nonUniform=false handle and its reads must not sink out of loop");
        assert_eq!(bodies(&m), kept);
        assert_eq!(calls(&m, loop_b, "dx.op.createHandleFromHeap"), 1);
        assert_eq!(calls(&m, loop_b, "dx.op.rawBufferLoad.i32"), N as usize);
        assert_eq!(calls(&m, exit, "dx.op.rawBufferLoad.i32"), 0);
        assert_dominance(&m);
    }

    /// Regression for P1-1 (merged store handles): a `rawBufferStore` through
    /// `select(cond, faults_handle, ordinary_uav)` may write `SLOT_FAULTS` and must stay a
    /// hard fence for steady reads on both same-block and cross-block paths.
    #[test]
    fn select_merged_faults_store_blocks_steady_read() {
        for same_block in [false, true] {
            let mut m = Module::default();
            let entry = m.new_block();
            let int = m.int(32);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
            let ret = m.named_struct("dx.types.ResRet.i32", vec![int; 5]);
            let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
                let ty = m.func_ty(ret, params);
                m.ptr(ty);
                m.function(name, ty, Some(attr), false)
            };
            let bool_t = m.int(1);
            let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, bind_ty, int, bool_t], Attr::ReadNone);
            let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
            let load = declare(&mut m, "dx.op.rawBufferLoad.i32", ret, vec![int, handle, int], Attr::ReadOnly);
            let store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
            let tid_fn = declare(&mut m, "dx.op.threadId.i32", int, vec![int, int], Attr::ReadNone);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let make_bound = |m: &mut Module, at: usize, slot: u32, space: u32, kind: u32, class: u8| {
                let bfields = [m.i32(slot), m.i32(slot), m.i32(space), m.i8(class)];
                let rb = m.aggregate(bind_ty, &bfields);
                let (op, idx, nu) = (m.i32(217), m.i32(slot), m.bool(false));
                let raw = m.call(at, bind, vec![op, rb, idx, nu]);
                let pfields = [m.i32(kind), m.i32(0)];
                let pr = m.aggregate(props, &pfields);
                let op_a = m.i32(216);
                m.call(at, annotate, vec![op_a, raw, pr])
            };
            // Bound SRV (steady!) read at top.
            let srv = make_bound(&mut m, entry, 0, 0, 11, 0);
            let faults = make_bound(&mut m, entry, u32::from(super::SLOT_FAULTS), u32::from(super::ROOT_CBV_SPACE), 11 | 0x1000, 1);
            let ord_uav = make_bound(&mut m, entry, 1, 0, 11 | 0x1000, 1);
            let values: Vec<V> = (0..N)
                .map(|k| {
                    let (op, idx) = (m.i32(139), m.i32(k));
                    let r = m.call(entry, load, vec![op, srv, idx]);
                    m.extract(entry, r, 0)
                })
                .collect();
            let mid = if same_block { entry } else { let b = m.new_block(); m.terminate(entry, Term::Br(b)); b };
            let (op_tid, zero) = (m.i32(93), m.i32(0));
            let tid = m.call(mid, tid_fn, vec![op_tid, zero]);
            let cond = m.cmp(mid, pred::EQ, tid, zero);
            let chosen = m.select(mid, cond, faults, ord_uav);
            let op_st = m.i32(140);
            m.call(mid, store, vec![op_st, chosen, zero, zero]);

            let lds_ty = m.array(MID, int);
            let lds = m.global("lds", lds_ty, 3);
            let others: Vec<V> = (0..MID)
                .map(|k| {
                    let idx = m.i32(k);
                    let at = m.element(mid, lds, idx);
                    m.load(mid, at)
                })
                .collect();
            let last = if same_block { mid } else { let b = m.new_block(); m.terminate(mid, Term::Br(b)); b };
            let mut sum = zero;
            for &v in values.iter().chain(&others) {
                sum = m.bin(last, Bin::Add, sum, v);
            }
            let op_st2 = m.i32(140);
            m.call(last, store, vec![op_st2, ord_uav, zero, sum]);
            m.terminate(last, Term::Ret);

            assert!(m.max_live() > super::GATE);
            let kept = bodies(&m);
            assert!(!m.sink_d_loads(), "same_block={same_block}: select(faults, uav) store must block steady read");
            assert_eq!(bodies(&m), kept);
            assert_dominance(&m);
        }
    }

    /// Regression: a `ROOT_CBV_SPACE` binding range `[lower, upper]` that spans `SLOT_FAULTS`
    /// or `SLOT_MEMORY` (e.g. `[252, 254]` at index 253), or a scalar/unreadable binding,
    /// must NOT be classified as ordinary.
    #[test]
    fn binding_range_spanning_reserved_slot_or_scalar_is_not_ordinary() {
        let mut m = Module::default();
        let entry = m.new_block();
        let int = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let bool_t = m.int(1);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, Some(Attr::ReadNone), false)
        };
        let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, bind_ty, int, bool_t]);
        let bind_scalar = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, int]);
        let root_space = u32::from(super::ROOT_CBV_SPACE);
        let (op, nu) = (m.i32(217), m.bool(false));

        // Range [252, 254] in ROOT_CBV_SPACE covers SLOT_FAULTS (253) -> NOT ordinary!
        let span_fields = [m.i32(252), m.i32(254), m.i32(root_space), m.i8(1)];
        let span_rb = m.aggregate(bind_ty, &span_fields);
        let idx253 = m.i32(253);
        let span_h = m.call(entry, bind, vec![op, span_rb, idx253, nu]);
        assert!(!m.known_ordinary_handle(span_h));

        // Scalar binding (unreadable ResBind) -> NOT ordinary!
        let zero = m.i32(0);
        let scalar_h = m.call(entry, bind_scalar, vec![op, zero]);
        assert!(!m.known_ordinary_handle(scalar_h));

        // Inverted range [7, 0] in non-root space 0 -> NOT ordinary!
        let inv_fields = [m.i32(7), m.i32(0), m.i32(0), m.i8(1)];
        let inv_rb = m.aggregate(bind_ty, &inv_fields);
        let inv_h = m.call(entry, bind, vec![op, inv_rb, zero, nu]);
        assert!(!m.known_ordinary_handle(inv_h));

        // Disjoint range [0, 7] in ROOT_CBV_SPACE -> ordinary!
        let ok_fields = [m.i32(0), m.i32(7), m.i32(root_space), m.i8(1)];
        let ok_rb = m.aggregate(bind_ty, &ok_fields);
        let ok_h = m.call(entry, bind, vec![op, ok_rb, zero, nu]);
        assert!(m.known_ordinary_handle(ok_h));
    }
}
