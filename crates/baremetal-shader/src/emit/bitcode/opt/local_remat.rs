//! Split long live ranges inside a basic block. REUSE joins repeated descriptor creation,
//! constant-buffer extracts and arithmetic even when their readers are far apart. REMAT
//! only considers values not read in a hot intervening block; SPILL_SHRINK can move a
//! definition to its first reader, but cannot shorten the gap between two readers.
//!
//! Copies have the original SSA operands (or copies of those operands), stay in the same
//! block and precede all rewritten uses. No control-flow edge or loop boundary is crossed.
//! Only pure arithmetic, addresses, handles and immutable constant-buffer reads
//! are eligible; buffer/texture loads, wave/quad operations and derivatives are excluded.

use super::super::{FxHashMap, FxHashSet};

use super::super::census::LiveRef;
use super::super::{Module, Op, Term, V, for_each_operand};
use super::{Effect, map_operands};

const GATE: u32 = 112;
const MIN_GAP: usize = 24;
const TREE_SIZE: usize = 8;
const TREE_DEPTH: usize = 4;
const MAX_COPIES: usize = 256;
/// At most 32 million bits (~4 MiB) per dense liveness matrix.
const MAX_LIVE_WORDS: usize = 32_000_000 / 64;

struct BlockUses {
    /// Definitions in the original body; inserted copies are excluded.
    defs: FxHashSet<u32>,
    readers: FxHashMap<u32, Vec<usize>>,
}

impl BlockUses {
    fn new(m: &Module, b: usize) -> Self {
        let body = &m.blocks[b].body;
        let defs = body.iter().copied().collect();
        let mut readers = FxHashMap::<u32, Vec<usize>>::default();
        for (p, &id) in body.iter().enumerate() {
            for_each_operand(&m.insts[id as usize].op, |v| {
                if let V::Inst(i) = v {
                    let list = readers.entry(i).or_default();
                    if list.last() != Some(&p) {
                        list.push(p);
                    }
                }
            });
        }
        if let Some(Term::CondBr(V::Inst(i), ..)) = m.blocks[b].term {
            readers.entry(i).or_default().push(body.len());
        }
        Self { defs, readers }
    }
}

struct Plan<'a> {
    uses: &'a BlockUses,
    live_out: LiveRef<'a>,
    effects: &'a [Effect],
    target: usize,
    nodes: Vec<u32>,
    open: usize,
}

impl Plan<'_> {
    /// A leaf must already be live at the late reader; otherwise cloning the small
    /// expression tree would merely exchange one long live range for another.
    fn take(&mut self, m: &Module, id: u32, root: bool, depth: usize) -> bool {
        if !root
            && (self.live_out.contains(id)
                || self.uses.readers.get(&id).and_then(|r| r.last()).is_some_and(|&p| p >= self.target))
        {
            return true;
        }
        if self.nodes.contains(&id) {
            return true;
        }
        if depth == 0 || self.nodes.len() + self.open >= TREE_SIZE
            || !self.uses.defs.contains(&id) || !m.local_copyable(id, self.effects)
        {
            return false;
        }
        self.open += 1;
        let mut valid = true;
        for_each_operand(&m.insts[id as usize].op, |v| {
            if valid && let V::Inst(i) = v {
                valid = self.take(m, i, false, depth - 1);
            }
        });
        self.open -= 1;
        if valid {
            self.nodes.push(id);
        }
        valid
    }
}

impl Module {
    fn local_copyable(&self, id: u32, effects: &[Effect]) -> bool {
        match &self.insts[id as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
            Op::Call(f, args) => {
                let name = &self.funcs[*f as usize].name;
                effects[*f as usize] == Effect::Pure && !self.reads_quad(*f, args)
                    && (matches!(name.as_str(), "dx.op.createHandleFromBinding"
                        | "dx.op.createHandleFromHeap" | "dx.op.annotateHandle"
                        | "dx.op.legacyF16ToF32" | "dx.op.legacyF32ToF16")
                        || ["dx.op.cbufferLoadLegacy.", "dx.op.binary.", "dx.op.tertiary.",
                            "dx.op.unaryBits.", "dx.op.isSpecialFloat."]
                            .iter().any(|prefix| name.starts_with(prefix)))
            }
            _ => false,
        }
    }

    fn local_remat_fits(&self) -> bool {
        // pressure() allocates rows for all blocks, even unreachable ones.
        let words = self.insts.len().div_ceil(64);
        if words.saturating_mul(self.blocks.len()) > MAX_LIVE_WORDS {
            return false;
        }
        // A definition and two readers separated by MIN_GAP must fit in one body.
        self.blocks.iter().zip(self.reached()).any(|(block, reached)| {
            reached && block.body.len() >= MIN_GAP + 2
        })
    }

    /// Try one split per value in hot blocks, in descending pressure order. A block
    /// keeps its copies only if its whole-register peak decreases. No copy has a
    /// use outside its block, so failed blocks can be restored independently.
    pub(super) fn local_remat(&mut self) -> bool {
        if !self.local_remat_fits() {
            return false;
        }
        let Some(before) = self.try_pressure() else {
            return false;
        };
        if before.max.div_ceil(2) <= GATE {
            return false;
        }
        let effects = self.effects();
        let saved = (self.insts.clone(), self.blocks.clone());
        let mut hot: Vec<_> = (0..self.blocks.len())
            .filter(|&b| self.blocks[b].body.len() >= MIN_GAP + 2 && before.peak[b].div_ceil(2) > GATE)
            .collect();
        hot.sort_unstable_by_key(|&b| (std::cmp::Reverse(before.peak[b]), b));
        let mut remaining = MAX_COPIES;
        let mut changed = Vec::new();
        for b in hot {
            if remaining == 0 {
                break;
            }
            crate::budget::tick();
            let copied = self.split_block(b, before.live_out(b), &effects, remaining);
            if copied != 0 {
                changed.push(b);
                remaining -= copied;
            }
        }
        if changed.is_empty() {
            return false;
        }
        let mut kept = false;
        for b in changed {
            if self.block_peak(b, &before).div_ceil(2) < before.peak[b].div_ceil(2) {
                kept = true;
            } else {
                // Originals still have their first readers, and no copy is referenced
                // by another block, so the block boundary liveness stays the same.
                for &id in &saved.1[b].body {
                    self.insts[id as usize] = saved.0[id as usize].clone();
                }
                self.blocks[b].body.clone_from(&saved.1[b].body);
            }
        }
        if !kept {
            (self.insts, self.blocks) = saved;
        }
        kept
    }

    fn split_block(&mut self, b: usize, live_out: LiveRef<'_>, effects: &[Effect], cap: usize) -> usize {
        let uses = BlockUses::new(self, b);
        let original = self.blocks[b].body.clone();
        let mut candidates = Vec::new();
        for &id in &original {
            if live_out.contains(id) || !self.local_copyable(id, effects) {
                continue;
            }
            let Some(readers) = uses.readers.get(&id) else { continue };
            // A branch is an end-of-block use. Leave it and any cross-block uses alone.
            if readers.last() == Some(&original.len()) {
                continue;
            }
            if let Some(gap) = readers.windows(2).max_by_key(|w| w[1] - w[0]) {
                let distance = gap[1] - gap[0];
                if distance >= MIN_GAP {
                    let score = distance as u64 * u64::from(self.halves(self.insts[id as usize].ty));
                    candidates.push((std::cmp::Reverse(score), id, gap[1]));
                }
            }
        }
        candidates.sort_unstable();
        let mut copied = 0;
        for (_, id, target) in candidates {
            crate::budget::tick();
            let mut plan = Plan { uses: &uses, live_out, effects, target, nodes: Vec::new(), open: 0 };
            if !plan.take(self, id, true, TREE_DEPTH) || copied + plan.nodes.len() > cap {
                continue;
            }
            let first = original[target];
            let at = self.blocks[b].body.iter().position(|&i| i == first).expect("original reader");
            let mut copies = FxHashMap::default();
            for (offset, &node) in plan.nodes.iter().enumerate() {
                let mut inst = self.insts[node as usize].clone();
                map_operands(&mut inst.op, |v| copies.get(&v).copied().unwrap_or(v));
                let new = self.append_inst(inst);
                self.blocks[b].body.insert(at + offset, new);
                copies.insert(V::Inst(node), V::Inst(new));
            }
            let replacement = copies[&V::Inst(id)];
            for &p in uses.readers[&id].iter().filter(|&&p| p >= target) {
                map_operands(&mut self.insts[original[p] as usize].op, |v| {
                    if v == V::Inst(id) { replacement } else { v }
                });
            }
            copied += plan.nodes.len();
            if copied == cap {
                break;
            }
        }
        copied
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Ty};

    fn declare(m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr: Attr) -> V {
        let ty = m.func_ty(ret, params);
        m.ptr(ty);
        m.function(name, ty, Some(attr), false)
    }

    #[test]
    fn skips_modules_without_a_long_enough_reachable_block() {
        let mut m = Module::default();
        let zero = m.i32(0);
        let blocks: Vec<_> = (0..128).map(|_| m.new_block()).collect();
        for (i, &b) in blocks.iter().enumerate() {
            for _ in 0..3 {
                m.bin(b, Bin::Add, zero, zero);
            }
            m.terminate(b, blocks.get(i + 1).map_or(Term::Ret, |&next| Term::Br(next)));
        }
        let insts = m.insts.len();
        assert!(!m.local_remat_fits());
        assert!(!m.local_remat());
        assert_eq!(m.insts.len(), insts);
        assert!(m.blocks.iter().all(|block| block.body.len() == 3));

        let unreachable = m.new_block();
        for _ in 0..MIN_GAP + 2 {
            m.bin(unreachable, Bin::Add, zero, zero);
        }
        m.terminate(unreachable, Term::Ret);
        assert!(!m.local_remat_fits());
        assert!(!m.local_remat());
    }

    #[test]
    fn skips_modules_over_the_dense_liveness_budget() {
        let mut m = Module::default();
        let entry = m.new_block();
        let zero = m.i32(0);
        for _ in 0..8192 {
            m.bin(entry, Bin::Add, zero, zero);
        }
        m.terminate(entry, Term::Ret);
        for _ in 1..4096 {
            let b = m.new_block();
            m.terminate(b, Term::Ret);
        }
        assert!(!m.local_remat_fits());
        assert!(!m.local_remat());
        assert_eq!(m.insts.len(), 8192);
    }

    #[test]
    fn local_peak_matches_full_pressure_and_controls_split_acceptance() {
        for lowers_peak in [true, false] {
            let mut m = Module::default();
            let b = m.new_block();
            let exit = m.new_block();
            let int = m.int(32);
            let void = m.void();
            let store = declare(&mut m, "dx.op.bufferStore.i32", void, vec![int, int], Attr::NoUnwind);
            let zero = m.i32(0);
            let value = m.bin(b, Bin::Add, zero, zero);
            let kept = m.bin(b, Bin::Add, zero, zero);
            if lowers_peak {
                m.call(b, store, vec![zero, value]);
            }
            let temporaries: Vec<_> = (0..GATE).map(|_| m.bin(b, Bin::Add, zero, zero)).collect();
            if !lowers_peak {
                m.call(b, store, vec![zero, value]);
            }
            for temporary in temporaries {
                m.call(b, store, vec![zero, temporary]);
            }
            m.call(b, store, vec![zero, value]);
            m.terminate(b, Term::Br(exit));
            m.call(exit, store, vec![zero, kept]);
            // Force the new copy's ID beyond the original dense bitset's capacity.
            while !m.insts.len().is_multiple_of(64) {
                m.call(exit, store, vec![zero, zero]);
            }
            m.terminate(exit, Term::Ret);

            let before = m.pressure();
            assert_eq!(before.peak[b].div_ceil(2), GATE + 2);
            assert_eq!(m.block_peak(b, &before), before.peak[b]);
            let saved = (m.insts.clone(), m.blocks.clone());
            let effects = m.effects();
            assert_eq!(m.split_block(b, before.live_out(b), &effects, MAX_COPIES), 1);
            let after = m.pressure();
            assert!(before.live_out(b).iter().eq(after.live_out(b).iter()));
            assert_eq!(m.block_peak(b, &before), after.peak[b]);
            let expected = if lowers_peak { GATE + 1 } else { GATE + 2 };
            assert_eq!(after.peak[b].div_ceil(2), expected);

            let original_count = saved.0.len();
            (m.insts, m.blocks) = saved;
            assert_eq!(m.local_remat(), lowers_peak);
            assert_eq!(m.insts.len(), original_count + usize::from(lowers_peak));
            assert_eq!(m.pressure().peak[b].div_ceil(2), expected);
        }
    }

    #[test]
    fn remakes_a_constant_buffer_extract_and_its_heap_handle_between_readers() {
        let mut m = Module::default();
        let b = m.new_block();
        let int = m.int(32);
        let i1 = m.int(1);
        let i8 = m.int(8);
        let ptr = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![ptr]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
        let cbuf = m.named_struct("dx.types.CBufRet.i32", vec![int; 4]);
        let void = m.void();
        let heap = declare(&mut m, "dx.op.createHandleFromHeap", handle, vec![int, int, i1, i1], Attr::ReadNone);
        let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
        let load = declare(&mut m, "dx.op.cbufferLoadLegacy.i32", cbuf, vec![int, handle, int], Attr::ReadOnly);
        let store = declare(&mut m, "dx.op.bufferStore.i32", void, vec![int, int], Attr::NoUnwind);
        let (opcode, index, no) = (m.i32(218), m.i32(17), m.bool(false));
        let raw = m.call(b, heap, vec![opcode, index, no, no]);
        let fields = [m.i32(13), m.i32(0)];
        let properties = m.aggregate(props, &fields);
        let opcode = m.i32(216);
        let view = m.call(b, annotate, vec![opcode, raw, properties]);
        let (opcode, row) = (m.i32(59), m.i32(9));
        let loaded = m.call(b, load, vec![opcode, view, row]);
        let value = m.extract(b, loaded, 2);
        let zero = m.i32(0);
        let first = m.call(b, store, vec![zero, value]);
        for _ in 0..MIN_GAP {
            m.call(b, store, vec![zero, zero]);
        }
        let last = m.call(b, store, vec![zero, value]);
        m.terminate(b, Term::Ret);
        let pressure = m.pressure();
        let effects = m.effects();
        // The four-instruction tree must fit the budget as a whole.
        assert_eq!(m.split_block(b, pressure.live_out(b), &effects, 3), 0);
        assert!(!m.local_remat(), "small shaders are below the pressure gate");
        assert_eq!(m.split_block(b, pressure.live_out(b), &effects, MAX_COPIES), 4);
        let V::Inst(first) = first else { unreachable!() };
        let V::Inst(last) = last else { unreachable!() };
        let Op::Call(_, first_args) = &m.insts[first as usize].op else { unreachable!() };
        let Op::Call(_, last_args) = &m.insts[last as usize].op else { unreachable!() };
        assert_eq!(first_args[1], value);
        assert_ne!(last_args[1], value);
        let V::Inst(copy) = last_args[1] else { unreachable!() };
        let Op::Extract(V::Inst(new_load), 2) = m.insts[copy as usize].op else { unreachable!() };
        let Op::Call(_, args) = &m.insts[new_load as usize].op else { unreachable!() };
        assert_eq!(args[0], opcode);
        assert_eq!(args[2], row);
        let V::Inst(new_view) = args[1] else { unreachable!() };
        let Op::Call(_, args) = &m.insts[new_view as usize].op else { unreachable!() };
        assert_eq!(args[2], properties);
        let V::Inst(new_raw) = args[1] else { unreachable!() };
        let Op::Call(_, args) = &m.insts[new_raw as usize].op else { unreachable!() };
        assert_eq!(args[1..], [index, no, no]);
    }

    #[test]
    fn cross_block_read_keeps_the_original_live_range() {
        let mut m = Module::default();
        let b = m.new_block();
        let exit = m.new_block();
        let int = m.int(32);
        let void = m.void();
        let store = declare(&mut m, "dx.op.bufferStore.i32", void, vec![int, int], Attr::NoUnwind);
        let zero = m.i32(0);
        let one = m.i32(1);
        let v = m.bin(b, Bin::Add, zero, one);
        m.call(b, store, vec![zero, v]);
        for _ in 0..MIN_GAP {
            m.call(b, store, vec![zero, zero]);
        }
        m.call(b, store, vec![zero, v]);
        m.terminate(b, Term::Br(exit));
        m.call(exit, store, vec![zero, v]);
        m.terminate(exit, Term::Ret);
        let pressure = m.pressure();
        let effects = m.effects();
        assert_eq!(m.split_block(b, pressure.live_out(b), &effects, MAX_COPIES), 0);
    }

    #[test]
    fn mutable_reads_wave_ops_and_derivatives_are_never_copied() {
        let mut m = Module::default();
        let b = m.new_block();
        let int = m.int(32);
        let zero = m.i32(0);
        for (name, opcode, attr) in [
            ("dx.op.rawBufferLoad.i32", 139, Attr::ReadOnly),
            ("dx.op.waveReadLaneFirst.i32", 118, Attr::ReadOnly),
            ("dx.op.unary.i32", 83, Attr::ReadNone),
            ("dx.op.sample.f32", 60, Attr::ReadOnly),
        ] {
            let f = declare(&mut m, name, int, vec![int, int], attr);
            let opcode = m.i32(opcode);
            let V::Inst(id) = m.call(b, f, vec![opcode, zero]) else { unreachable!() };
            assert!(!m.local_copyable(id, &m.effects()), "{name}");
        }
    }
}
