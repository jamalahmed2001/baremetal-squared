//! Typed-buffer class-dispatch grouping and view-class CSE
//! (`BAREMETAL_SHADER_TYPED_BUF_CSE=1`, default off, W12-266).
//!
//! Lowering a heap typed-buffer load (`emit/lower/typed_buffer.rs`) emits a
//! `VM_SRV_255` (`SLOT_STRIDES`) read for `(is_int, is_signed)` and a three-way
//! `FLOAT` / `UINT` / `SINT` diamond at every load site. When a shader reads
//! the same descriptor slot repeatedly, this pass performs two lossless IR
//! simplifications before `REMAT` / Direct MSL:
//!
//! 1. **Dominating view-class CSE**: reuses `(is_int, is_signed)` across
//!    dominated reads of the same `VM_SRV_255` offset (bounded at high register
//!    pressure so live ranges do not blow up).
//! 2. **Adjacent same-slot class-dispatch grouping**: merges consecutive
//!    three-way typed-buffer load diamonds that branch on the same
//!    `(is_int, is_signed)` into a single three-way dispatch, hoisting pure
//!    non-trapping setup instructions to the diamond head and sinking pure
//!    phi-dependent instructions (such as EXEC-guarded `select`s) to the merged
//!    join. Never reorders across stores, atomics, barriers, discards, or
//!    intervening loads, and preserves exact load order inside every arm.

use super::super::{FxHashMap, FxHashSet};

use super::super::{Bin, Cast, Const, Module, Op, Term, V, for_each_operand, pred};
use super::{Effect, Tree, remat};
use crate::emit::shader::{SLOT_STRIDES_COUNT, VIEW_INTEGER, VIEW_SIGNED};

/// Maximum distinct `VM_SRV_255` offsets cached across non-adjacent dominating
/// blocks when `max_live > remat::GATE`.
const MAX_CLASS_CACHE_HIGH_PRESSURE: usize = 8;

/// Maximum distinct typed-buffer slots hoisted out of a loop when
/// `max_live > remat::GATE` (`BAREMETAL_SHADER_TYPED_BUF_V2=1`).
const MAX_LOOP_HOIST_HIGH_PRESSURE: usize = 4;

/// Maximum consecutive same-slot typed-buffer load diamonds merged into one
/// three-way dispatch (v1 default).
const MAX_GROUP_LOADS: usize = 16;

/// Maximum consecutive same-slot typed-buffer load diamonds merged into one
/// dispatch under `BAREMETAL_SHADER_TYPED_BUF_V2=1` (W12-318).
const MAX_GROUP_LOADS_V2: usize = 64;

/// A recognized 3-way typed-buffer load diamond:
/// `head -> CondBr(is_int, int_bb, float_bb)`
/// `int_bb -> CondBr(is_signed, sint_bb, uint_bb)`
/// `{float_bb, uint_bb, sint_bb} -> Br(join)`
#[derive(Clone, Copy)]
struct Diamond {
    head: usize,
    int_bb: usize,
    float_bb: usize,
    uint_bb: usize,
    sint_bb: usize,
    join: usize,
    is_int: V,
    is_signed: V,
}

/// A recognized 2-way integer typed-buffer load diamond (`TypedBufTier::Int`):
/// `head -> CondBr(is_signed, sint_bb, uint_bb)`
/// `{uint_bb, sint_bb} -> Br(join)`
#[derive(Clone, Copy)]
struct Diamond2 {
    head: usize,
    uint_bb: usize,
    sint_bb: usize,
    join: usize,
    is_signed: V,
}

/// A natural loop detected by backedge `(latch -> header)`.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

/// Tagged canonical key for a `VM_SRV_255` (`SLOT_STRIDES`) byte offset.
/// Keeps clamped slot indices (`shl(umin(slot, SLOT_STRIDES_COUNT - 1), 2)`)
/// disjoint from raw byte offsets so `ClampedSlot(Const(4))` never aliases
/// `ByteOff(Const(4))` and distinct `umin` bounds never collide.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum OffsetKey {
    ClampedSlot(V),
    ByteOff(V),
}

fn offset_key_ord(k: OffsetKey) -> (u8, (u8, u32)) {
    match k {
        OffsetKey::ClampedSlot(v) => (0, v_ord(v)),
        OffsetKey::ByteOff(v) => (1, v_ord(v)),
    }
}

/// A view-class diamond entry for V2 CSE / LCA hoisting (supports 3-way load,
/// 3-way store, and 2-way integer load diamonds).
#[derive(Clone, Copy)]
struct ClassSite {
    head: usize,
    int_bb: Option<usize>,
    float_bb: Option<usize>,
    uint_bb: usize,
    sint_bb: usize,
    join: usize,
    is_int: Option<V>,
    is_signed: V,
    /// Tagged canonical key for the `VM_SRV_255` byte offset (`args[2]` of the `rawBufferLoad`).
    off: OffsetKey,
    /// `rawBufferLoad` instruction id reading `VM_SRV_255` at `off`.
    load_inst: u32,
}

impl Module {
    /// Runs dominating view-class CSE and adjacent same-slot class-dispatch
    /// grouping (`bitcode::opt::TYPED_BUF_CSE`). Under
    /// `BAREMETAL_SHADER_TYPED_BUF_V2=1` (W12-318), additionally hoists
    /// loop-invariant `VM_SRV_255` view-class loads and `annotateHandle`
    /// metadata to loop preheaders, hoists sibling-branch view-class loads to
    /// their dominator LCA, supports 2-way `VIEW_SIGNED` & store diamonds,
    /// allows hoisting immutable CBV loads across adjacent diamonds, and raises
    /// `MAX_GROUP_LOADS` to 64.
    /// Returns whether the module changed.
    pub(super) fn typed_buf_cse(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        if crate::emit::typed_buf_v2() {
            let mut changed = self.hoist_loop_typed_invariants();
            let tree = self.dominator_tree();
            changed |= self.cse_view_class_v2(&tree, &effects);
            changed |= self.group_typed_diamonds_v2(&tree, &effects);
            return changed;
        }
        let tree = self.dominator_tree();
        let mut changed = self.cse_view_class(&tree, &effects);
        changed |= self.group_typed_diamonds(&tree, &effects);
        changed
    }

    /// Recognizes a `view_class` predicate `((word & bit) != 0)` where `word`
    /// comes from `VM_SRV_255` (`reads_slot_strides`) at byte offset `off`.
    /// Returns `(off, bit)`.
    fn view_class_pred(&self, v: V) -> Option<(V, u32)> {
        let V::Inst(cmp_i) = v else { return None };
        let Op::Cmp(pred::NE, lhs, rhs) = self.insts[cmp_i as usize].op else {
            return None;
        };
        let masked = if self.int_k(rhs).is_some_and(|(_, k)| k == 0) {
            lhs
        } else if self.int_k(lhs).is_some_and(|(_, k)| k == 0) {
            rhs
        } else {
            return None;
        };
        let V::Inst(and_i) = masked else { return None };
        let Op::Bin(Bin::And, a, b) = self.insts[and_i as usize].op else {
            return None;
        };
        let (word, bit) = if let Some((_, k)) = self.int_k(b) {
            (a, k as u32)
        } else if let Some((_, k)) = self.int_k(a) {
            (b, k as u32)
        } else {
            return None;
        };
        if bit != VIEW_INTEGER && bit != VIEW_SIGNED {
            return None;
        }
        let V::Inst(w_i) = word else { return None };
        let extracted = match self.insts[w_i as usize].op {
            Op::Cast(Cast::Bitcast, inner) => inner,
            _ => word,
        };
        let V::Inst(ex_i) = extracted else { return None };
        let Op::Extract(load, 0) = self.insts[ex_i as usize].op else {
            return None;
        };
        let V::Inst(load_i) = load else { return None };
        if !self.reads_slot_strides(load_i) {
            return None;
        }
        let (_, args) = self.call_of(load)?;
        let off = *args.get(2)?;
        Some((off, bit))
    }

    /// Checks whether block `b` is the head of a 3-way typed-buffer load
    /// diamond whose arms contain only pure ops and `bufferLoad` calls.
    fn match_typed_diamond(&self, b: usize, preds: &[Vec<usize>], effects: &[Effect]) -> Option<Diamond> {
        let Some(Term::CondBr(is_int, int_bb, float_bb)) = self.blocks[b].term else {
            return None;
        };
        if int_bb == float_bb || int_bb == b || float_bb == b {
            return None;
        }
        if preds[int_bb].len() != 1 || preds[int_bb][0] != b {
            return None;
        }
        if !self.blocks[int_bb].phis.is_empty() || !self.blocks[int_bb].body.is_empty() {
            return None;
        }
        let Some(Term::CondBr(is_signed, sint_bb, uint_bb)) = self.blocks[int_bb].term else {
            return None;
        };
        if sint_bb == uint_bb
            || sint_bb == b
            || uint_bb == b
            || sint_bb == int_bb
            || uint_bb == int_bb
            || sint_bb == float_bb
            || uint_bb == float_bb
        {
            return None;
        }
        if preds[float_bb].len() != 1 || preds[float_bb][0] != b {
            return None;
        }
        if preds[uint_bb].len() != 1 || preds[uint_bb][0] != int_bb {
            return None;
        }
        if preds[sint_bb].len() != 1 || preds[sint_bb][0] != int_bb {
            return None;
        }
        let Some(Term::Br(join)) = self.blocks[float_bb].term else {
            return None;
        };
        if !matches!(self.blocks[uint_bb].term, Some(Term::Br(j)) if j == join)
            || !matches!(self.blocks[sint_bb].term, Some(Term::Br(j)) if j == join)
        {
            return None;
        }
        if join == b || join == int_bb || join == float_bb || join == uint_bb || join == sint_bb {
            return None;
        }
        if preds[join].len() != 3
            || !preds[join].contains(&float_bb)
            || !preds[join].contains(&uint_bb)
            || !preds[join].contains(&sint_bb)
        {
            return None;
        }
        for arm in [float_bb, uint_bb, sint_bb] {
            if !self.blocks[arm].phis.is_empty() {
                return None;
            }
            if !self.is_typed_load_arm(arm, effects) {
                return None;
            }
        }
        Some(Diamond {
            head: b,
            int_bb,
            float_bb,
            uint_bb,
            sint_bb,
            join,
            is_int,
            is_signed,
        })
    }

    /// Whether `arm` contains only pure ops and read-only `dx.op.bufferLoad.*`
    /// calls, with at least one `bufferLoad`.
    fn is_typed_load_arm(&self, arm: usize, effects: &[Effect]) -> bool {
        let mut saw_load = false;
        for &i in &self.blocks[arm].body {
            match &self.insts[i as usize].op {
                Op::Call(f, _) => {
                    let name = &self.funcs[*f as usize].name;
                    if name == "dx.op.bufferLoad.f32" || name == "dx.op.bufferLoad.i32" {
                        saw_load = true;
                    } else if effects[*f as usize] != Effect::Pure {
                        return false;
                    }
                }
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Load(..) | Op::Alloca(..) => {
                    return false;
                }
                _ => {}
            }
        }
        saw_load
    }

    /// Phase A: reuses dominating `(is_int, is_signed)` pairs for typed-buffer
    /// diamonds sharing the same `VM_SRV_255` offset.
    fn cse_view_class(&mut self, tree: &Tree, effects: &[Effect]) -> bool {
        // Collect all typed-buffer diamonds and their `VM_SRV_255` offset key.
        let mut diamonds: FxHashMap<usize, (Diamond, V)> = FxHashMap::default();
        let mut off_counts: FxHashMap<V, usize> = FxHashMap::default();
        for &b in &tree.order {
            let Some(d) = self.match_typed_diamond(b, &tree.preds, effects) else {
                continue;
            };
            let Some((off_i, bit_i)) = self.view_class_pred(d.is_int) else {
                continue;
            };
            let Some((off_s, bit_s)) = self.view_class_pred(d.is_signed) else {
                continue;
            };
            if bit_i != VIEW_INTEGER || bit_s != VIEW_SIGNED || off_i != off_s {
                continue;
            }
            *off_counts.entry(off_i).or_default() += 1;
            diamonds.insert(b, (d, off_i));
        }
        if !off_counts.values().any(|&c| c >= 2) {
            return false;
        }

        // At high register pressure, cap non-adjacent cross-block class caching
        // to the top `MAX_CLASS_CACHE_HIGH_PRESSURE` most-repeated slots; adjacent
        // diamonds (`prev.join == cur.head`) are always allowed because Phase B
        // merges them and shrinks live ranges.
        let high_pressure = !Self::slot_stride_liveness_fits(self.blocks.len(), self.insts.len())
            || self.try_max_live().is_none_or(|m| m > remat::GATE);
        let allowed_cross: FxHashSet<V> = if high_pressure {
            let mut ranked: Vec<(V, usize)> = off_counts
                .iter()
                .filter(|&(_, &c)| c >= 2)
                .map(|(&off, &c)| (off, c))
                .collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| v_ord(a.0).cmp(&v_ord(b.0))));
            ranked
                .into_iter()
                .take(MAX_CLASS_CACHE_HIGH_PRESSURE)
                .map(|(off, _)| off)
                .collect()
        } else {
            off_counts
                .iter()
                .filter(|&(_, &c)| c >= 2)
                .map(|(&off, _)| off)
                .collect()
        };

        // Record defining block for every instruction so Phase A only rewrites
        // a dominated diamond's own branch terminators (never `replace_everywhere`
        // across sibling branches).
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                def_block[i as usize] = b;
            }
        }
        let dominates_val = |v: V, use_b: usize| -> bool {
            match v {
                V::Inst(i) => {
                    let db = def_block[i as usize];
                    db != usize::MAX && super::dominates(&tree.idom, db, use_b)
                }
                _ => true,
            }
        };

        // Dominator-tree DFS pre-order walk with scoped bindings.
        let mut changed = false;
        // Map `off -> (is_int, is_signed, join_block)` for the nearest dominating diamond.
        let mut active: FxHashMap<V, (V, V, usize)> = FxHashMap::default();
        // Explicit stack: `(block, child_index, undo_entry)`
        enum Frame {
            Enter(usize),
            Leave(Option<(V, Option<(V, V, usize)>)>),
        }
        let mut stack = vec![Frame::Enter(0)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Leave(undo) => {
                    if let Some((off, prev)) = undo {
                        match prev {
                            Some(old) => {
                                active.insert(off, old);
                            }
                            None => {
                                active.remove(&off);
                            }
                        }
                    }
                }
                Frame::Enter(b) => {
                    let mut undo = None;
                    if let Some(&(d, off)) = diamonds.get(&b) {
                        if let Some(&(dom_int, dom_signed, dom_join)) = active.get(&off) {
                            let adjacent = dom_join == b;
                            if adjacent || allowed_cross.contains(&off) {
                                if d.is_int != dom_int && dominates_val(dom_int, d.head) {
                                    self.blocks[d.head].term = Some(Term::CondBr(dom_int, d.int_bb, d.float_bb));
                                    changed = true;
                                }
                                if d.is_signed != dom_signed && dominates_val(dom_signed, d.int_bb) {
                                    self.blocks[d.int_bb].term =
                                        Some(Term::CondBr(dom_signed, d.sint_bb, d.uint_bb));
                                    changed = true;
                                }
                                // Update `dom_join` so a chain of 3+ adjacent diamonds stays adjacent.
                                let prev = active.insert(off, (dom_int, dom_signed, d.join));
                                undo = Some((off, prev));
                            }
                        } else if off_counts.get(&off).copied().unwrap_or(0) >= 2 {
                            let prev = active.insert(off, (d.is_int, d.is_signed, d.join));
                            undo = Some((off, prev));
                        }
                    }
                    stack.push(Frame::Leave(undo));
                    for &child in tree.children[b].iter().rev() {
                        stack.push(Frame::Enter(child));
                    }
                }
            }
        }

        changed
    }

    /// Phase B: merges consecutive same-slot 3-way typed-buffer load diamonds
    /// sharing the same `(is_int, is_signed)` into a single 3-way dispatch.
    fn group_typed_diamonds(&mut self, tree: &Tree, effects: &[Effect]) -> bool {
        let mut merged_any = false;
        let mut consumed: FxHashSet<usize> = FxHashSet::default();

        for &b in &tree.order {
            if consumed.contains(&b) {
                continue;
            }
            let Some(mut d1) = self.match_typed_diamond(b, &tree.preds, effects) else {
                continue;
            };
            let mut group_len = 1usize;

            while group_len < MAX_GROUP_LOADS {
                let next_head = d1.join;
                if consumed.contains(&next_head) {
                    break;
                }
                let Some(d2) = self.match_typed_diamond(next_head, &tree.preds, effects) else {
                    break;
                };
                if d1.is_int != d2.is_int || d1.is_signed != d2.is_signed {
                    break;
                }
                let Some((hoist, sink)) = self.partition_between(&d1, &d2, effects) else {
                    break;
                };

                // 1. Hoist pure non-phi-dependent instructions to `d1.head`.
                self.blocks[d1.head].body.extend(hoist);

                // 2-4. Append `d2`'s arm bodies to `d1`'s arms and retarget them to `d2.join`.
                for (a1, a2) in [
                    (d1.float_bb, d2.float_bb),
                    (d1.uint_bb, d2.uint_bb),
                    (d1.sint_bb, d2.sint_bb),
                ] {
                    let body2 = std::mem::take(&mut self.blocks[a2].body);
                    self.blocks[a1].body.extend(body2);
                    self.blocks[a1].term = Some(Term::Br(d2.join));
                }

                // 5. Rewrite `d2.join`'s phis incoming blocks from `d2`'s arms to `d1`'s arms.
                for &p in &self.blocks[d2.join].phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        for (_, from) in inc.iter_mut() {
                            if *from == d2.float_bb {
                                *from = d1.float_bb;
                            } else if *from == d2.uint_bb {
                                *from = d1.uint_bb;
                            } else if *from == d2.sint_bb {
                                *from = d1.sint_bb;
                            }
                        }
                    }
                }

                // 6. Prepend `d1.join`'s phis to `d2.join`'s phis (their incoming blocks are already `d1`'s arms).
                let mut p1 = std::mem::take(&mut self.blocks[d1.join].phis);
                let p2 = std::mem::take(&mut self.blocks[d2.join].phis);
                p1.extend(p2);
                self.blocks[d2.join].phis = p1;

                // 7. Prepend `sink` instructions to `d2.join`'s body.
                let body_after = std::mem::take(&mut self.blocks[d2.join].body);
                let mut new_body = sink;
                new_body.extend(body_after);
                self.blocks[d2.join].body = new_body;

                // 8. Clear the now-unreachable intermediate blocks.
                for dead in [d1.join, d2.int_bb, d2.float_bb, d2.uint_bb, d2.sint_bb] {
                    self.blocks[dead].phis.clear();
                    self.blocks[dead].body.clear();
                    self.blocks[dead].term = None;
                    consumed.insert(dead);
                }

                // 9. Advance `d1.join` to `d2.join` and keep checking for more adjacent diamonds.
                d1.join = d2.join;
                group_len += 1;
                merged_any = true;
            }
        }

        merged_any
    }

    /// Partitions `d1.join.body` into `(hoist_to_d1_head, sink_to_d2_join)`,
    /// returning `None` if any instruction has side effects, could trap, or if
    /// `d2` depends on `d1.join`'s phis or any sunk instruction.
    fn partition_between(
        &self,
        d1: &Diamond,
        d2: &Diamond,
        effects: &[Effect],
    ) -> Option<(Vec<u32>, Vec<u32>)> {
        let mut dep_on_p1: FxHashSet<u32> = self.blocks[d1.join].phis.iter().copied().collect();
        let mut hoist = Vec::new();
        let mut sink = Vec::new();

        for &k in &self.blocks[d1.join].body {
            let mut uses_p1 = false;
            for_each_operand(&self.insts[k as usize].op, |v| {
                if let V::Inst(id) = v
                    && dep_on_p1.contains(&id)
                {
                    uses_p1 = true;
                }
            });
            if uses_p1 {
                if !self.is_pure_non_trapping(k, effects) {
                    return None;
                }
                dep_on_p1.insert(k);
                sink.push(k);
            } else {
                if !self.is_pure_non_trapping(k, effects) && !self.reads_slot_strides(k) {
                    return None;
                }
                hoist.push(k);
            }
        }

        // Neither `d2`'s conditions nor any instruction in `d2`'s arms may depend
        // on `d1`'s phis or any sunk instruction.
        for cond in [d2.is_int, d2.is_signed] {
            if let V::Inst(id) = cond
                && dep_on_p1.contains(&id)
            {
                return None;
            }
        }
        for arm in [d2.float_bb, d2.uint_bb, d2.sint_bb] {
            for &i in &self.blocks[arm].body {
                let mut bad = false;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(id) = v
                        && dep_on_p1.contains(&id)
                    {
                        bad = true;
                    }
                });
                if bad {
                    return None;
                }
            }
        }
        // No phi in `d2.join` may take any phi of `d1.join` or any sunk instruction
        // as an incoming value: after fusion they would live in the same phi-header / body.
        for &p in &self.blocks[d2.join].phis {
            let mut bad = false;
            for_each_operand(&self.insts[p as usize].op, |v| {
                if let V::Inst(id) = v
                    && dep_on_p1.contains(&id)
                {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }

        Some((hoist, sink))
    }

    /// Whether instruction `i` is strictly pure and non-trapping (no memory
    /// reads/writes, no wave/quad ops, no integer division/remainder).
    fn is_pure_non_trapping(&self, i: u32, effects: &[Effect]) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::SDiv | Bin::DivArcp | Bin::UDiv | Bin::URem, _, _) => false,
            Op::Bin(..) | Op::Cmp(..) | Op::Select(..) | Op::Cast(..) | Op::Extract(..) | Op::Gep(..) => {
                true
            }
            Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
            Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Alloca(..) | Op::Phi(..) => {
                false
            }
        }
    }

    // ---- W12-318 (`BAREMETAL_SHADER_TYPED_BUF_V2=1`) ----

    /// Like [`Self::view_class_pred`], also returning the `VM_SRV_255`
    /// `rawBufferLoad` instruction id.
    fn view_class_pred_with_load(&self, v: V) -> Option<(V, u32, u32)> {
        let V::Inst(cmp_i) = v else { return None };
        let Op::Cmp(pred::NE, lhs, rhs) = self.insts[cmp_i as usize].op else {
            return None;
        };
        let masked = if self.int_k(rhs).is_some_and(|(_, k)| k == 0) {
            lhs
        } else if self.int_k(lhs).is_some_and(|(_, k)| k == 0) {
            rhs
        } else {
            return None;
        };
        let V::Inst(and_i) = masked else { return None };
        let Op::Bin(Bin::And, a, b) = self.insts[and_i as usize].op else {
            return None;
        };
        let (word, bit) = if let Some((_, k)) = self.int_k(b) {
            (a, k as u32)
        } else if let Some((_, k)) = self.int_k(a) {
            (b, k as u32)
        } else {
            return None;
        };
        if bit != VIEW_INTEGER && bit != VIEW_SIGNED {
            return None;
        }
        let V::Inst(w_i) = word else { return None };
        let extracted = match self.insts[w_i as usize].op {
            Op::Cast(Cast::Bitcast, inner) => inner,
            _ => word,
        };
        let V::Inst(ex_i) = extracted else { return None };
        let Op::Extract(load, 0) = self.insts[ex_i as usize].op else {
            return None;
        };
        let V::Inst(load_i) = load else { return None };
        if !self.reads_slot_strides(load_i) {
            return None;
        }
        let (_, args) = self.call_of(load)?;
        let off = *args.get(2)?;
        Some((off, bit, load_i))
    }

    /// Whether `arm` contains only pure ops and `dx.op.bufferStore.*` calls,
    /// with at least one `bufferStore`.
    fn is_typed_store_arm(&self, arm: usize, effects: &[Effect]) -> bool {
        let mut saw_store = false;
        for &i in &self.blocks[arm].body {
            match &self.insts[i as usize].op {
                Op::Call(f, _) => {
                    let name = &self.funcs[*f as usize].name;
                    if name == "dx.op.bufferStore.f32" || name == "dx.op.bufferStore.i32" {
                        saw_store = true;
                    } else if effects[*f as usize] != Effect::Pure {
                        return false;
                    }
                }
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Load(..) | Op::Alloca(..) => {
                    return false;
                }
                _ => {}
            }
        }
        saw_store
    }

    /// Checks whether block `b` is the head of a 3-way typed-buffer store
    /// diamond (`FLOAT`/`UINT`/`SINT`).
    fn match_typed_store_diamond(&self, b: usize, preds: &[Vec<usize>], effects: &[Effect]) -> Option<Diamond> {
        let Some(Term::CondBr(is_int, int_bb, float_bb)) = self.blocks[b].term else {
            return None;
        };
        if int_bb == float_bb || int_bb == b || float_bb == b {
            return None;
        }
        if preds[int_bb].len() != 1 || preds[int_bb][0] != b {
            return None;
        }
        if !self.blocks[int_bb].phis.is_empty() || !self.blocks[int_bb].body.is_empty() {
            return None;
        }
        let Some(Term::CondBr(is_signed, sint_bb, uint_bb)) = self.blocks[int_bb].term else {
            return None;
        };
        if sint_bb == uint_bb
            || sint_bb == b
            || uint_bb == b
            || sint_bb == int_bb
            || uint_bb == int_bb
            || sint_bb == float_bb
            || uint_bb == float_bb
        {
            return None;
        }
        if preds[float_bb].len() != 1 || preds[float_bb][0] != b {
            return None;
        }
        if preds[uint_bb].len() != 1 || preds[uint_bb][0] != int_bb {
            return None;
        }
        if preds[sint_bb].len() != 1 || preds[sint_bb][0] != int_bb {
            return None;
        }
        let Some(Term::Br(join)) = self.blocks[float_bb].term else {
            return None;
        };
        if !matches!(self.blocks[uint_bb].term, Some(Term::Br(j)) if j == join)
            || !matches!(self.blocks[sint_bb].term, Some(Term::Br(j)) if j == join)
        {
            return None;
        }
        if join == b || join == int_bb || join == float_bb || join == uint_bb || join == sint_bb {
            return None;
        }
        if preds[join].len() != 3
            || !preds[join].contains(&float_bb)
            || !preds[join].contains(&uint_bb)
            || !preds[join].contains(&sint_bb)
        {
            return None;
        }
        for arm in [float_bb, uint_bb, sint_bb] {
            if !self.blocks[arm].phis.is_empty() {
                return None;
            }
            if !self.is_typed_store_arm(arm, effects) {
                return None;
            }
        }
        Some(Diamond {
            head: b,
            int_bb,
            float_bb,
            uint_bb,
            sint_bb,
            join,
            is_int,
            is_signed,
        })
    }

    /// Checks whether block `b` is the head of a 2-way `VIEW_SIGNED` typed-buffer
    /// load diamond (`CondBr(is_signed, sint_bb, uint_bb)` where `is_signed` is a
    /// `VM_SRV_255` `VIEW_SIGNED` predicate).
    fn match_typed_diamond2(&self, b: usize, preds: &[Vec<usize>], effects: &[Effect]) -> Option<Diamond2> {
        let Some(Term::CondBr(is_signed, sint_bb, uint_bb)) = self.blocks[b].term else {
            return None;
        };
        if !matches!(self.view_class_pred(is_signed), Some((_, VIEW_SIGNED))) {
            return None;
        }
        if sint_bb == uint_bb || sint_bb == b || uint_bb == b {
            return None;
        }
        if preds[uint_bb].len() != 1 || preds[uint_bb][0] != b {
            return None;
        }
        if preds[sint_bb].len() != 1 || preds[sint_bb][0] != b {
            return None;
        }
        let Some(Term::Br(join)) = self.blocks[uint_bb].term else {
            return None;
        };
        if !matches!(self.blocks[sint_bb].term, Some(Term::Br(j)) if j == join) {
            return None;
        }
        if join == b || join == uint_bb || join == sint_bb {
            return None;
        }
        if preds[join].len() != 2 || !preds[join].contains(&uint_bb) || !preds[join].contains(&sint_bb) {
            return None;
        }
        for arm in [uint_bb, sint_bb] {
            if !self.blocks[arm].phis.is_empty() || !self.is_typed_load_arm(arm, effects) {
                return None;
            }
        }
        Some(Diamond2 {
            head: b,
            uint_bb,
            sint_bb,
            join,
            is_signed,
        })
    }

    /// Detects all natural loops in `tree`, sorted innermost-first.
    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let mut latches_by_header: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &b in &tree.order {
            for s in term_succs(self.blocks[b].term) {
                if super::dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        let n_blocks = self.blocks.len();
        let mut loops = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop {
                header,
                in_loop,
                size,
            });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    /// Splits conditional loop-entry edge `entry_pred -> header` into
    /// `entry_pred -> ph -> header`, updating header phis, `tree`, and outer
    /// loop memberships.
    fn split_loop_preheader(
        &mut self,
        entry_pred: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur_idx: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_loop_preheader called on non-CondBr predecessor"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    /// Whether every operand of `i` is defined outside `in_loop` and dominates
    /// `dom_target`.
    fn loop_operands_invariant(
        &self,
        i: u32,
        in_loop: &[bool],
        def_block: &[usize],
        idom: &[usize],
        dom_target: usize,
    ) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !super::dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    /// Extracts `(props0, props1)` from a `dx.op.annotateHandle` call.
    fn annotated_handle_props(&self, h: V) -> Option<(u32, u32)> {
        let ("dx.op.annotateHandle", args) = self.call_of(h)? else {
            return None;
        };
        let V::Const(ci) = *args.get(2)? else { return None };
        let Const::Aggregate(fields) = &self.consts[ci as usize].1 else { return None };
        let [a, b] = fields.as_slice() else { return None };
        Some((
            self.int_k(V::Const(*a))?.1 as u32,
            self.int_k(V::Const(*b))?.1 as u32,
        ))
    }

    /// Extracts `slot` from `shl(umin(slot, SLOT_STRIDES_COUNT - 1), 2)`,
    /// handling both commutative operand orders of `dx.op.binary.i32(40, ..)`
    /// (`umin`) and strictly verifying the upper bound is `SLOT_STRIDES_COUNT - 1`.
    fn extract_clamped_slot(&self, off: V) -> Option<V> {
        let V::Inst(sh_i) = off else { return None };
        let Op::Bin(Bin::Shl, clamped, sh) = self.insts[sh_i as usize].op else {
            return None;
        };
        if !self.int_k(sh).is_some_and(|(_, k)| k == 2) {
            return None;
        }
        let ("dx.op.binary.i32", cargs) = self.call_of(clamped)? else {
            return None;
        };
        if cargs.len() < 3 || !self.int_k(cargs[0]).is_some_and(|(_, k)| k == 40) {
            return None;
        }
        let last = u64::from(SLOT_STRIDES_COUNT - 1);
        if self.int_k(cargs[2]).is_some_and(|(_, k)| k == last) {
            Some(cargs[1])
        } else if self.int_k(cargs[1]).is_some_and(|(_, k)| k == last) {
            Some(cargs[2])
        } else {
            None
        }
    }

    /// Canonicalizes a `VM_SRV_255` byte offset into a tagged [`OffsetKey`] so
    /// sibling branches with their own local `umin(slot, SLOT_STRIDES_COUNT - 1)`
    /// and `shl 2` share one key without ever aliasing raw byte offsets or
    /// mismatched `umin` bounds.
    fn canon_slot_key(&self, off: V) -> OffsetKey {
        match self.extract_clamped_slot(off) {
            Some(slot) => OffsetKey::ClampedSlot(slot),
            None => OffsetKey::ByteOff(off),
        }
    }

    /// Whether `off` (the byte offset operand of `rawBufferLoad(VM_SRV_255, off)`)
    /// is provably in-bounds of the `SLOT_STRIDES` root SRV (`SLOT_STRIDES_COUNT * 4`
    /// view-class bytes, 4-byte aligned), making speculative hoisting to a loop
    /// preheader or dominator LCA memory-safe.
    fn is_provably_inbounds_slot_strides_off(&self, off: V) -> bool {
        let max_bytes = u64::from(SLOT_STRIDES_COUNT) * 4;
        if let Some((_, k)) = self.int_k(off) {
            return k < max_bytes && (k & 3) == 0;
        }
        if let V::Inst(sh_i) = off
            && let Op::Bin(Bin::Shl, clamped, sh) = self.insts[sh_i as usize].op
            && self.int_k(sh).is_some_and(|(_, k)| k == 2)
            && let Some(("dx.op.binary.i32", cargs)) = self.call_of(clamped)
            && cargs.len() >= 3
            && self.int_k(cargs[0]).is_some_and(|(_, k)| k == 40)
        {
            let bound = |v: V| self.int_k(v).is_some_and(|(_, k)| k < u64::from(SLOT_STRIDES_COUNT));
            return bound(cargs[1]) || bound(cargs[2]);
        }
        false
    }

    /// Phase 0 (V2): hoists loop-invariant typed-buffer `annotateHandle`
    /// metadata (resource kind 10, `Attr::ReadNone` pure) and immutable
    /// `VM_SRV_255` (`SLOT_STRIDES`) view-class extraction (`umin` clamp,
    /// `shl 2`, `rawBufferLoad`, `extract`, `bitcast`, `and`, `cmp`) out of
    /// natural loops to dominating preheaders.
    fn hoist_loop_typed_invariants(&mut self) -> bool {
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }

        // Identify all typed-buffer `annotateHandle` instructions and provably
        // in-bounds `VM_SRV_255` view-class chain instructions across the module.
        let mut view_class_insts: FxHashSet<u32> = FxHashSet::default();
        let mut typed_annot_insts: FxHashSet<u32> = FxHashSet::default();
        let mut view_loads: FxHashSet<u32> = FxHashSet::default();
        let mut view_extracts: FxHashSet<u32> = FxHashSet::default();
        let mut view_words: FxHashSet<u32> = FxHashSet::default();
        let mut view_masks: FxHashSet<u32> = FxHashSet::default();
        let mut inst_key: FxHashMap<u32, OffsetKey> = FxHashMap::default();
        let mut chain_load: FxHashMap<u32, u32> = FxHashMap::default();

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if self.reads_slot_strides(i)
                    && let Some((_, args)) = self.call_of(V::Inst(i))
                    && let Some(&off) = args.get(2)
                    && self.is_provably_inbounds_slot_strides_off(off)
                {
                    let key = self.canon_slot_key(off);
                    view_loads.insert(i);
                    view_class_insts.insert(i);
                    inst_key.insert(i, key);
                    chain_load.insert(i, i);
                    if let V::Inst(off_i) = off
                        && let Op::Bin(Bin::Shl, clamped, sh) = self.insts[off_i as usize].op
                        && self.int_k(sh).is_some_and(|(_, k)| k == 2)
                    {
                        view_class_insts.insert(off_i);
                        inst_key.entry(off_i).or_insert(key);
                        if let V::Inst(clamp_i) = clamped
                            && let Some(("dx.op.binary.i32", cargs)) = self.call_of(clamped)
                            && cargs.first().and_then(|&v| self.int_k(v)).is_some_and(|(_, k)| k == 40)
                        {
                            view_class_insts.insert(clamp_i);
                            inst_key.entry(clamp_i).or_insert(key);
                        }
                    }
                }
                if let Some((props0, _)) = self.annotated_handle_props(V::Inst(i))
                    && (props0 & 0xff) == 10
                {
                    typed_annot_insts.insert(i);
                }
            }
        }
        if view_loads.is_empty() && typed_annot_insts.is_empty() {
            return false;
        }
        // Trace forward from `view_loads`: extract(load, 0) -> bitcast -> and(VIEW_INTEGER|VIEW_SIGNED) -> cmp(!= 0).
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                match self.insts[i as usize].op {
                    Op::Extract(V::Inst(src), 0) if view_loads.contains(&src) => {
                        view_extracts.insert(i);
                        view_words.insert(i);
                        view_class_insts.insert(i);
                        chain_load.insert(i, src);
                        if let Some(&k) = inst_key.get(&src) {
                            inst_key.insert(i, k);
                        }
                    }
                    Op::Cast(Cast::Bitcast, V::Inst(src)) if view_extracts.contains(&src) => {
                        view_words.insert(i);
                        view_class_insts.insert(i);
                        if let Some(&ld) = chain_load.get(&src) {
                            chain_load.insert(i, ld);
                        }
                        if let Some(&k) = inst_key.get(&src) {
                            inst_key.insert(i, k);
                        }
                    }
                    Op::Bin(Bin::And, a, b_op) => {
                        let src_word = match (a, b_op) {
                            (V::Inst(w), k) | (k, V::Inst(w))
                                if view_words.contains(&w)
                                    && self.int_k(k).is_some_and(|(_, mask)| {
                                        mask as u32 == VIEW_INTEGER || mask as u32 == VIEW_SIGNED
                                    }) =>
                            {
                                Some(w)
                            }
                            _ => None,
                        };
                        if let Some(w) = src_word {
                            view_masks.insert(i);
                            view_class_insts.insert(i);
                            if let Some(&ld) = chain_load.get(&w) {
                                chain_load.insert(i, ld);
                            }
                            if let Some(&k) = inst_key.get(&w) {
                                inst_key.insert(i, k);
                            }
                        }
                    }
                    Op::Cmp(pred::NE, a, b_op) => {
                        let src_mask = match (a, b_op) {
                            (V::Inst(m), z) | (z, V::Inst(m))
                                if view_masks.contains(&m)
                                    && self.int_k(z).is_some_and(|(_, k)| k == 0) =>
                            {
                                Some(m)
                            }
                            _ => None,
                        };
                        if let Some(m) = src_mask {
                            view_class_insts.insert(i);
                            if let Some(&ld) = chain_load.get(&m) {
                                chain_load.insert(i, ld);
                            }
                            if let Some(&k) = inst_key.get(&m) {
                                inst_key.insert(i, k);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let high_pressure = !Self::slot_stride_liveness_fits(self.blocks.len(), self.insts.len())
            || self.try_max_live().is_none_or(|m| m > remat::GATE);

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !loops[idx].in_loop[p])
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| loops[idx].in_loop[b])
                .collect();

            // Under high pressure, cap how many distinct root keys (slot/offset) we hoist
            // out of this loop to avoid inflating register live ranges. Dependent chain ops
            // (`extract`/`bitcast`/`and`/`cmp`) always follow their already-hoisted load so
            // a 5-field `ResRet.f32` struct is never left live across the loop.
            let mut hoisted_keys: FxHashSet<OffsetKey> = FxHashSet::default();
            let mut hoisted_loads: FxHashSet<u32> = FxHashSet::default();

            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        let dom_target = preheader.unwrap_or(entry_pred);
                        let cap_ok = if view_class_insts.contains(&i) {
                            if let Some(&root_load) = chain_load.get(&i)
                                && root_load != i
                                && hoisted_loads.contains(&root_load)
                            {
                                true
                            } else if let Some(&k) = inst_key.get(&i) {
                                !high_pressure
                                    || hoisted_keys.contains(&k)
                                    || hoisted_keys.len() < MAX_LOOP_HOIST_HIGH_PRESSURE
                            } else {
                                false
                            }
                        } else if !high_pressure && typed_annot_insts.contains(&i) {
                            // `annotateHandle` is `Attr::ReadNone` pure; once its underlying
                            // handle is outside the loop (and dominates `dom_target`), hoisting
                            // it to `preheader` is always safe.
                            self.call_of(V::Inst(i)).and_then(|(_, a)| a.get(1).copied()).is_some()
                        } else {
                            false
                        };

                        if cap_ok
                            && self.loop_operands_invariant(
                                i,
                                &loops[idx].in_loop,
                                &def_block,
                                &tree.idom,
                                dom_target,
                            )
                        {
                            if self.reads_slot_strides(i) {
                                if let Some(&k) = inst_key.get(&i) {
                                    hoisted_keys.insert(k);
                                }
                                hoisted_loads.insert(i);
                            }
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_loop_preheader(
                                        entry_pred,
                                        header,
                                        &mut tree,
                                        &mut loops,
                                        idx,
                                    );
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
        }
        any_changed
    }

    /// Phase A (V2): supports 3-way load, 2-way integer load, and 3-way store
    /// diamonds; hoists shared `VM_SRV_255` view-class computations to the
    /// dominator-tree LCA across sibling branches, then runs dominating-diamond
    /// scoped DFS reuse.
    fn cse_view_class_v2(&mut self, tree: &Tree, effects: &[Effect]) -> bool {
        let mut sites: Vec<ClassSite> = Vec::new();
        let mut by_head: FxHashMap<usize, usize> = FxHashMap::default();
        let mut off_counts: FxHashMap<OffsetKey, usize> = FxHashMap::default();

        for &b in &tree.order {
            if let Some(d) = self
                .match_typed_diamond(b, &tree.preds, effects)
                .or_else(|| self.match_typed_store_diamond(b, &tree.preds, effects))
            {
                let Some((off_i, bit_i, load_i)) = self.view_class_pred_with_load(d.is_int) else {
                    continue;
                };
                let Some((off_s, bit_s, _)) = self.view_class_pred_with_load(d.is_signed) else {
                    continue;
                };
                if bit_i != VIEW_INTEGER || bit_s != VIEW_SIGNED || off_i != off_s {
                    continue;
                }
                let key = self.canon_slot_key(off_i);
                *off_counts.entry(key).or_default() += 1;
                by_head.insert(b, sites.len());
                sites.push(ClassSite {
                    head: b,
                    int_bb: Some(d.int_bb),
                    float_bb: Some(d.float_bb),
                    uint_bb: d.uint_bb,
                    sint_bb: d.sint_bb,
                    join: d.join,
                    is_int: Some(d.is_int),
                    is_signed: d.is_signed,
                    off: key,
                    load_inst: load_i,
                });
            } else if let Some(d2) = self.match_typed_diamond2(b, &tree.preds, effects) {
                let Some((off_s, bit_s, load_s)) = self.view_class_pred_with_load(d2.is_signed) else {
                    continue;
                };
                if bit_s != VIEW_SIGNED {
                    continue;
                }
                let key = self.canon_slot_key(off_s);
                *off_counts.entry(key).or_default() += 1;
                by_head.insert(b, sites.len());
                sites.push(ClassSite {
                    head: b,
                    int_bb: None,
                    float_bb: None,
                    uint_bb: d2.uint_bb,
                    sint_bb: d2.sint_bb,
                    join: d2.join,
                    is_int: None,
                    is_signed: d2.is_signed,
                    off: key,
                    load_inst: load_s,
                });
            }
        }
        if !off_counts.values().any(|&c| c >= 2) {
            return false;
        }

        let high_pressure = !Self::slot_stride_liveness_fits(self.blocks.len(), self.insts.len())
            || self.try_max_live().is_none_or(|m| m > remat::GATE);
        let allowed_cross: FxHashSet<OffsetKey> = if high_pressure {
            let mut ranked: Vec<(OffsetKey, usize)> = off_counts
                .iter()
                .filter(|&(_, &c)| c >= 2)
                .map(|(&off, &c)| (off, c))
                .collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| offset_key_ord(a.0).cmp(&offset_key_ord(b.0))));
            ranked
                .into_iter()
                .take(MAX_CLASS_CACHE_HIGH_PRESSURE)
                .map(|(off, _)| off)
                .collect()
        } else {
            off_counts
                .iter()
                .filter(|&(_, &c)| c >= 2)
                .map(|(&off, _)| off)
                .collect()
        };

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                def_block[i as usize] = b;
            }
        }
        let dominates_val = |def_block: &[usize], v: V, use_b: usize| -> bool {
            match v {
                V::Inst(i) => {
                    let db = def_block[i as usize];
                    db != usize::MAX && super::dominates(&tree.idom, db, use_b)
                }
                _ => true,
            }
        };

        // Precompute dominator depths and loop depths for safe LCA hoisting.
        let n_blocks = self.blocks.len();
        let mut dom_depth = vec![0usize; n_blocks];
        for &b in &tree.order {
            if b != 0 {
                let p = tree.idom[b];
                if p < n_blocks {
                    dom_depth[b] = dom_depth[p] + 1;
                }
            }
        }
        let loops = self.natural_loops(tree);
        let mut loop_depth = vec![0usize; n_blocks];
        for lp in &loops {
            for (b, &in_l) in lp.in_loop.iter().enumerate() {
                if in_l {
                    loop_depth[b] += 1;
                }
            }
        }

        let mut changed = false;

        // Phase A1: Dominator-tree LCA hoisting for sibling branches sharing the
        // same `VM_SRV_255` offset `off`.
        let mut by_off: FxHashMap<OffsetKey, Vec<usize>> = FxHashMap::default();
        for (idx, s) in sites.iter().enumerate() {
            if allowed_cross.contains(&s.off) {
                by_off.entry(s.off).or_default().push(idx);
            }
        }
        let mut off_keys: Vec<OffsetKey> = by_off.keys().copied().collect();
        off_keys.sort_by_key(|&k| offset_key_ord(k));

        for off in off_keys {
            let group = &by_off[&off];
            if group.len() < 2 {
                continue;
            }
            let mut lca = sites[group[0]].head;
            let mut min_depth = loop_depth[lca];
            let mut needs_int = sites[group[0]].is_int.is_some();
            for &idx in &group[1..] {
                let h = sites[idx].head;
                lca = dom_lca(&tree.idom, &dom_depth, lca, h);
                min_depth = min_depth.min(loop_depth[h]);
                needs_int |= sites[idx].is_int.is_some();
            }
            // Every loop containing `lca` must also contain every site in `group`.
            // Otherwise `lca` sits inside an earlier sequential loop (e.g. `L1` in
            // `L1 -> L2`) and inserting there would sink loads back into `L1`.
            loop {
                let mut bad_header: Option<usize> = None;
                for lp in &loops {
                    if lp.in_loop[lca] && group.iter().any(|&idx| !lp.in_loop[sites[idx].head]) {
                        bad_header = Some(lp.header);
                        break;
                    }
                }
                let Some(hdr) = bad_header else { break };
                if hdr == 0 || tree.idom[hdr] >= n_blocks || tree.idom[hdr] == lca {
                    lca = usize::MAX;
                    break;
                }
                lca = tree.idom[hdr];
            }
            if lca == usize::MAX || self.blocks[lca].term.is_none() || loop_depth[lca] > min_depth {
                continue;
            }
            // If one of the sites itself dominates all others (and already computes
            // `is_int` if needed), Phase A2 handles it without inserting anything.
            let dom_site_suffices = group.iter().any(|&idx| {
                let s = sites[idx];
                s.head == lca && (!needs_int || s.is_int.is_some())
            });
            if dom_site_suffices {
                continue;
            }
            // Prefer reusing an already-hoisted dominating predicate (e.g. from
            // Phase 0 LICM) rather than inserting a duplicate `VM_SRV_255` load.
            let existing_int = if needs_int {
                group
                    .iter()
                    .find_map(|&idx| sites[idx].is_int.filter(|&v| dominates_val(&def_block, v, lca)))
            } else {
                None
            };
            let existing_signed = group
                .iter()
                .find_map(|&idx| dominates_val(&def_block, sites[idx].is_signed, lca).then_some(sites[idx].is_signed));
            if let Some(hoisted_signed) = existing_signed
                && (!needs_int || existing_int.is_some())
            {
                for &idx in group {
                    let s = &mut sites[idx];
                    if let (Some(int_bb), Some(float_bb), Some(hi)) = (s.int_bb, s.float_bb, existing_int) {
                        if s.is_int != Some(hi) {
                            self.blocks[s.head].term = Some(Term::CondBr(hi, int_bb, float_bb));
                            s.is_int = Some(hi);
                            changed = true;
                        }
                        if s.is_signed != hoisted_signed {
                            self.blocks[int_bb].term = Some(Term::CondBr(hoisted_signed, s.sint_bb, s.uint_bb));
                            s.is_signed = hoisted_signed;
                            changed = true;
                        }
                    } else if s.int_bb.is_none() && s.is_signed != hoisted_signed {
                        self.blocks[s.head].term = Some(Term::CondBr(hoisted_signed, s.sint_bb, s.uint_bb));
                        s.is_signed = hoisted_signed;
                        changed = true;
                    }
                }
                continue;
            }
            // Verify `h_srv255` and either `byte_off` directly OR its unwrapped `slot`
            // (re-materializing `umin(slot, SLOT_STRIDES_COUNT - 1)` + `shl 2` at `lca`)
            // dominate `lca`, and that `raw_off` is provably in-bounds for speculative
            // execution at `lca`.
            let sample_load = sites[group[0]].load_inst;
            let Op::Call(load_f, ref load_args) = self.insts[sample_load as usize].op else {
                continue;
            };
            let mut load_args = load_args.clone();
            let raw_off = load_args[2];
            if !self.is_provably_inbounds_slot_strides_off(raw_off) {
                continue;
            }
            let need_remat_off = !dominates_val(&def_block, raw_off, lca);
            let remat_clamp = if need_remat_off {
                if self.extract_clamped_slot(raw_off).is_some()
                    && let V::Inst(sh_i) = raw_off
                    && let Op::Bin(Bin::Shl, V::Inst(cl_i), sh_v) = self.insts[sh_i as usize].op
                    && let Op::Call(cl_f, ref cl_args) = self.insts[cl_i as usize].op
                    && cl_args.iter().all(|&a| dominates_val(&def_block, a, lca))
                {
                    Some((cl_f, cl_args.clone(), sh_v))
                } else {
                    continue;
                }
            } else {
                None
            };
            if !load_args
                .iter()
                .enumerate()
                .all(|(idx, &a)| (idx == 2 && need_remat_off) || dominates_val(&def_block, a, lca))
            {
                continue;
            }
            if let Some((cl_f, cl_args, sh_v)) = remat_clamp {
                let clamped = self.call(lca, V::Func(cl_f), cl_args);
                let byte_off = self.bin(lca, Bin::Shl, clamped, sh_v);
                load_args[2] = byte_off;
            }
            // Emit one `rawBufferLoad(VM_SRV_255, off)` + `extract` + `bitcast` +
            // `(is_int, is_signed)` at the end of `self.blocks[lca].body`.
            let load_v = self.call(lca, V::Func(load_f), load_args);
            let ex_v = self.extract(lca, load_v, 0);
            let i32t = self.int(32);
            let word_v = if self.insts[match ex_v { V::Inst(id) => id as usize, _ => unreachable!() }].ty == i32t {
                ex_v
            } else {
                self.cast(lca, Cast::Bitcast, ex_v, i32t)
            };
            let zero = self.i32(0);
            let hoisted_int = if needs_int {
                let bit_i = self.i32(VIEW_INTEGER);
                let mi = self.bin(lca, Bin::And, word_v, bit_i);
                Some(self.cmp(lca, pred::NE, mi, zero))
            } else {
                None
            };
            let bit_s = self.i32(VIEW_SIGNED);
            let ms = self.bin(lca, Bin::And, word_v, bit_s);
            let hoisted_signed = self.cmp(lca, pred::NE, ms, zero);
            def_block.resize(self.insts.len(), lca);

            for &idx in group {
                let s = &mut sites[idx];
                if let (Some(int_bb), Some(float_bb), Some(hi)) = (s.int_bb, s.float_bb, hoisted_int) {
                    if s.is_int != Some(hi) {
                        self.blocks[s.head].term = Some(Term::CondBr(hi, int_bb, float_bb));
                        s.is_int = Some(hi);
                        changed = true;
                    }
                    if s.is_signed != hoisted_signed {
                        self.blocks[int_bb].term = Some(Term::CondBr(hoisted_signed, s.sint_bb, s.uint_bb));
                        s.is_signed = hoisted_signed;
                        changed = true;
                    }
                } else if s.int_bb.is_none() && s.is_signed != hoisted_signed {
                    self.blocks[s.head].term = Some(Term::CondBr(hoisted_signed, s.sint_bb, s.uint_bb));
                    s.is_signed = hoisted_signed;
                    changed = true;
                }
            }
        }

        // Phase A2: Dominator-tree DFS pre-order walk with scoped bindings (handles
        // remaining dominated pairs, including adjacent diamonds under high pressure).
        // Map `off -> (Option<is_int>, is_signed, join_block)` for nearest dominating site.
        let mut active: FxHashMap<OffsetKey, (Option<V>, V, usize)> = FxHashMap::default();
        enum FrameV2 {
            Enter(usize),
            Leave(Option<(OffsetKey, Option<(Option<V>, V, usize)>)>),
        }
        let mut stack = vec![FrameV2::Enter(0)];
        while let Some(frame) = stack.pop() {
            match frame {
                FrameV2::Leave(undo) => {
                    if let Some((off, prev)) = undo {
                        match prev {
                            Some(old) => {
                                active.insert(off, old);
                            }
                            None => {
                                active.remove(&off);
                            }
                        }
                    }
                }
                FrameV2::Enter(b) => {
                    let mut undo = None;
                    if let Some(&idx) = by_head.get(&b) {
                        let s = sites[idx];
                        if let Some(&(dom_int, dom_signed, dom_join)) = active.get(&s.off) {
                            let adjacent = dom_join == b;
                            if adjacent || allowed_cross.contains(&s.off) {
                                if let (Some(int_bb), Some(float_bb)) = (s.int_bb, s.float_bb) {
                                    if let Some(di) = dom_int
                                        && s.is_int != Some(di)
                                        && dominates_val(&def_block, di, s.head)
                                    {
                                        self.blocks[s.head].term = Some(Term::CondBr(di, int_bb, float_bb));
                                        changed = true;
                                    }
                                    if s.is_signed != dom_signed && dominates_val(&def_block, dom_signed, int_bb) {
                                        self.blocks[int_bb].term =
                                            Some(Term::CondBr(dom_signed, s.sint_bb, s.uint_bb));
                                        changed = true;
                                    }
                                    let next_int = dom_int.or(s.is_int);
                                    let prev = active.insert(s.off, (next_int, dom_signed, s.join));
                                    undo = Some((s.off, prev));
                                } else {
                                    if s.is_signed != dom_signed && dominates_val(&def_block, dom_signed, s.head) {
                                        self.blocks[s.head].term =
                                            Some(Term::CondBr(dom_signed, s.sint_bb, s.uint_bb));
                                        changed = true;
                                    }
                                    let prev = active.insert(s.off, (dom_int, dom_signed, s.join));
                                    undo = Some((s.off, prev));
                                }
                            }
                        } else if off_counts.get(&s.off).copied().unwrap_or(0) >= 2 {
                            let prev = active.insert(s.off, (s.is_int, s.is_signed, s.join));
                            undo = Some((s.off, prev));
                        }
                    }
                    stack.push(FrameV2::Leave(undo));
                    for &child in tree.children[b].iter().rev() {
                        stack.push(FrameV2::Enter(child));
                    }
                }
            }
        }

        changed
    }

    /// Whether instruction `i` is an immutable constant-buffer load
    /// (`dx.op.cbufferLoadLegacy.*` or `dx.op.cbufferLoad.*`).
    fn is_immutable_cbv_load(&self, i: u32) -> bool {
        self.call_of(V::Inst(i)).is_some_and(|(name, _)| {
            name.starts_with("dx.op.cbufferLoadLegacy.") || name.starts_with("dx.op.cbufferLoad.")
        })
    }

    /// Phase B (V2): merges up to `MAX_GROUP_LOADS_V2` (`64`) consecutive
    /// same-slot 3-way OR 2-way typed-buffer load diamonds, allowing immutable
    /// CBV loads to hoist across adjacent diamonds.
    fn group_typed_diamonds_v2(&mut self, tree: &Tree, effects: &[Effect]) -> bool {
        let mut merged_any = false;
        let mut consumed: FxHashSet<usize> = FxHashSet::default();

        for &b in &tree.order {
            if consumed.contains(&b) {
                continue;
            }
            if let Some(mut d1) = self.match_typed_diamond(b, &tree.preds, effects) {
                let mut group_len = 1usize;
                while group_len < MAX_GROUP_LOADS_V2 {
                    let next_head = d1.join;
                    if consumed.contains(&next_head) {
                        break;
                    }
                    let Some(d2) = self.match_typed_diamond(next_head, &tree.preds, effects) else {
                        break;
                    };
                    if d1.is_int != d2.is_int || d1.is_signed != d2.is_signed {
                        break;
                    }
                    let Some((hoist, sink)) = self.partition_between_arms(
                        d1.join,
                        d2.join,
                        &[d2.is_int, d2.is_signed],
                        &[d2.float_bb, d2.uint_bb, d2.sint_bb],
                        effects,
                    ) else {
                        break;
                    };

                    self.blocks[d1.head].body.extend(hoist);
                    for (a1, a2) in [
                        (d1.float_bb, d2.float_bb),
                        (d1.uint_bb, d2.uint_bb),
                        (d1.sint_bb, d2.sint_bb),
                    ] {
                        let body2 = std::mem::take(&mut self.blocks[a2].body);
                        self.blocks[a1].body.extend(body2);
                        self.blocks[a1].term = Some(Term::Br(d2.join));
                    }
                    for &p in &self.blocks[d2.join].phis {
                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                            for (_, from) in inc.iter_mut() {
                                if *from == d2.float_bb {
                                    *from = d1.float_bb;
                                } else if *from == d2.uint_bb {
                                    *from = d1.uint_bb;
                                } else if *from == d2.sint_bb {
                                    *from = d1.sint_bb;
                                }
                            }
                        }
                    }
                    let mut p1 = std::mem::take(&mut self.blocks[d1.join].phis);
                    let p2 = std::mem::take(&mut self.blocks[d2.join].phis);
                    p1.extend(p2);
                    self.blocks[d2.join].phis = p1;

                    let body_after = std::mem::take(&mut self.blocks[d2.join].body);
                    let mut new_body = sink;
                    new_body.extend(body_after);
                    self.blocks[d2.join].body = new_body;

                    for dead in [d1.join, d2.int_bb, d2.float_bb, d2.uint_bb, d2.sint_bb] {
                        self.blocks[dead].phis.clear();
                        self.blocks[dead].body.clear();
                        self.blocks[dead].term = None;
                        consumed.insert(dead);
                    }
                    d1.join = d2.join;
                    group_len += 1;
                    merged_any = true;
                }
            } else if let Some(mut d1) = self.match_typed_diamond2(b, &tree.preds, effects) {
                let mut group_len = 1usize;
                while group_len < MAX_GROUP_LOADS_V2 {
                    let next_head = d1.join;
                    if consumed.contains(&next_head) {
                        break;
                    }
                    let Some(d2) = self.match_typed_diamond2(next_head, &tree.preds, effects) else {
                        break;
                    };
                    if d1.is_signed != d2.is_signed {
                        break;
                    }
                    let Some((hoist, sink)) = self.partition_between_arms(
                        d1.join,
                        d2.join,
                        &[d2.is_signed],
                        &[d2.uint_bb, d2.sint_bb],
                        effects,
                    ) else {
                        break;
                    };

                    self.blocks[d1.head].body.extend(hoist);
                    for (a1, a2) in [(d1.uint_bb, d2.uint_bb), (d1.sint_bb, d2.sint_bb)] {
                        let body2 = std::mem::take(&mut self.blocks[a2].body);
                        self.blocks[a1].body.extend(body2);
                        self.blocks[a1].term = Some(Term::Br(d2.join));
                    }
                    for &p in &self.blocks[d2.join].phis {
                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                            for (_, from) in inc.iter_mut() {
                                if *from == d2.uint_bb {
                                    *from = d1.uint_bb;
                                } else if *from == d2.sint_bb {
                                    *from = d1.sint_bb;
                                }
                            }
                        }
                    }
                    let mut p1 = std::mem::take(&mut self.blocks[d1.join].phis);
                    let p2 = std::mem::take(&mut self.blocks[d2.join].phis);
                    p1.extend(p2);
                    self.blocks[d2.join].phis = p1;

                    let body_after = std::mem::take(&mut self.blocks[d2.join].body);
                    let mut new_body = sink;
                    new_body.extend(body_after);
                    self.blocks[d2.join].body = new_body;

                    for dead in [d1.join, d2.uint_bb, d2.sint_bb] {
                        self.blocks[dead].phis.clear();
                        self.blocks[dead].body.clear();
                        self.blocks[dead].term = None;
                        consumed.insert(dead);
                    }
                    d1.join = d2.join;
                    group_len += 1;
                    merged_any = true;
                }
            }
        }

        merged_any
    }

    /// V2 partition of `d1_join.body` into `(hoist_to_d1_head, sink_to_d2_join)`,
    /// additionally permitting immutable `cbufferLoadLegacy`/`cbufferLoad` in `hoist`.
    fn partition_between_arms(
        &self,
        d1_join: usize,
        d2_join: usize,
        d2_conds: &[V],
        d2_arms: &[usize],
        effects: &[Effect],
    ) -> Option<(Vec<u32>, Vec<u32>)> {
        let mut dep_on_p1: FxHashSet<u32> = self.blocks[d1_join].phis.iter().copied().collect();
        let mut hoist = Vec::new();
        let mut sink = Vec::new();

        for &k in &self.blocks[d1_join].body {
            let mut uses_p1 = false;
            for_each_operand(&self.insts[k as usize].op, |v| {
                if let V::Inst(id) = v
                    && dep_on_p1.contains(&id)
                {
                    uses_p1 = true;
                }
            });
            if uses_p1 {
                if !self.is_pure_non_trapping(k, effects) {
                    return None;
                }
                dep_on_p1.insert(k);
                sink.push(k);
            } else {
                if !self.is_pure_non_trapping(k, effects)
                    && !self.reads_slot_strides(k)
                    && !self.is_immutable_cbv_load(k)
                {
                    return None;
                }
                hoist.push(k);
            }
        }

        for &cond in d2_conds {
            if let V::Inst(id) = cond
                && dep_on_p1.contains(&id)
            {
                return None;
            }
        }
        for &arm in d2_arms {
            for &i in &self.blocks[arm].body {
                let mut bad = false;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(id) = v
                        && dep_on_p1.contains(&id)
                    {
                        bad = true;
                    }
                });
                if bad {
                    return None;
                }
            }
        }
        for &p in &self.blocks[d2_join].phis {
            let mut bad = false;
            for_each_operand(&self.insts[p as usize].op, |v| {
                if let V::Inst(id) = v
                    && dep_on_p1.contains(&id)
                {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }

        Some((hoist, sink))
    }
}

fn term_succs(term: Option<Term>) -> Vec<usize> {
    match term {
        Some(Term::Br(t)) => vec![t],
        Some(Term::CondBr(_, t, f)) => {
            if t == f {
                vec![t]
            } else {
                vec![t, f]
            }
        }
        Some(Term::Ret) | None => Vec::new(),
    }
}

fn dom_lca(idom: &[usize], depth: &[usize], mut a: usize, mut b: usize) -> usize {
    while depth[a] > depth[b] {
        a = idom[a];
    }
    while depth[b] > depth[a] {
        b = idom[b];
    }
    while a != b {
        a = idom[a];
        b = idom[b];
    }
    a
}

/// Deterministic tie-breaker for `V`.
fn v_ord(v: V) -> (u8, u32) {
    match v {
        V::Inst(i) => (0, i),
        V::Const(c) => (1, c),
        V::Global(g) => (2, g),
        V::Func(f) => (3, f),
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Cast, Module, Op, Rmw, Term, V, for_each_operand, pred};
    use super::super::{ALL, DEFAULT, EXEC_SSA, FOLD, MODULE, REUSE, TYPED_BUF_CSE, dominates};
    use crate::emit::{ROOT_CBV_SPACE, SLOT_STRIDES, parse_typed_buf_v2_pass, typed_buf_cse_for, typed_buf_v2_for};
    use crate::emit::shader::{FINISH_PASSES, VIEW_INTEGER, VIEW_SIGNED};

    /// Verifies SSA dominance and phi incoming-edge invariants across all reachable blocks.
    fn assert_valid_ssa(m: &Module) {
        let tree = m.dominator_tree();
        let mut def_block = vec![usize::MAX; m.insts.len()];
        let mut def_pos = vec![0usize; m.insts.len()];
        let mut is_phi = vec![false; m.insts.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            for (pos, &i) in blk.phis.iter().enumerate() {
                def_block[i as usize] = b;
                def_pos[i as usize] = pos;
                is_phi[i as usize] = true;
            }
            for (pos, &i) in blk.body.iter().enumerate() {
                def_block[i as usize] = b;
                def_pos[i as usize] = pos;
            }
        }
        for &b in &tree.order {
            for &p in &m.blocks[b].phis {
                let Op::Phi(inc) = &m.insts[p as usize].op else {
                    panic!("non-phi in phis list of bb{b}");
                };
                for &(val, from) in inc {
                    assert!(
                        tree.preds[b].contains(&from),
                        "phi v{p} in bb{b} has foreign incoming block bb{from}"
                    );
                    if let V::Inst(id) = val {
                        let db = def_block[id as usize];
                        assert_ne!(db, usize::MAX, "phi v{p} in bb{b} uses unplaced v{id}");
                        assert!(
                            dominates(&tree.idom, db, from),
                            "phi v{p} in bb{b} (edge from bb{from}) uses v{id} from non-dominating bb{db}"
                        );
                    }
                }
            }
            for (pos, &i) in m.blocks[b].body.iter().enumerate() {
                for_each_operand(&m.insts[i as usize].op, |v| {
                    if let V::Inst(id) = v {
                        let db = def_block[id as usize];
                        assert_ne!(db, usize::MAX, "inst v{i} in bb{b} uses unplaced v{id}");
                        if db == b {
                            assert!(
                                is_phi[id as usize] || def_pos[id as usize] < pos,
                                "inst v{i} in bb{b} uses v{id} defined later in bb{b}"
                            );
                        } else {
                            assert!(
                                dominates(&tree.idom, db, b),
                                "inst v{i} in bb{b} uses v{id} from non-dominating bb{db}"
                            );
                        }
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = m.blocks[b].term
                && let V::Inst(id) = c
            {
                let db = def_block[id as usize];
                assert_ne!(db, usize::MAX, "term in bb{b} uses unplaced v{id}");
                assert!(
                    dominates(&tree.idom, db, b),
                    "term in bb{b} uses v{id} from non-dominating bb{db}"
                );
            }
        }
    }

    /// Builds a minimal module with `VM_SRV_255` handle and two consecutive
    /// 3-way typed-buffer load diamonds on the same offset `off`, with an
    /// optional intervening instruction in `join1` (`intervene`: `"none"`,
    /// `"pure"`, `"select_p1"`, `"store"`, `"atomic"`, `"barrier"`, `"discard"`,
    /// `"dep_on_p1"`).
    fn two_diamonds_module(intervene: &str) -> Module {
        let mut m = Module::default();
        let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let i8p = m.ptr(i8t);
        let i32p = m.ptr(i32t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
            let fty = m.func_ty(ret, params);
            m.function(name, fty, attr, false)
        };
        let create_bind = decl(
            &mut m,
            "dx.op.createHandleFromBinding",
            Some(Attr::ReadNone),
            handle,
            vec![i32t, bind, i32t, i1],
        );
        let create_heap = decl(
            &mut m,
            "dx.op.createHandleFromHeap",
            Some(Attr::ReadNone),
            handle,
            vec![i32t, i32t, i1, i1],
        );
        let raw_load = decl(
            &mut m,
            "dx.op.rawBufferLoad.f32",
            Some(Attr::ReadOnly),
            res_f,
            vec![i32t, handle, i32t, i32t, i8t, i32t],
        );
        let buf_load_f = decl(
            &mut m,
            "dx.op.bufferLoad.f32",
            Some(Attr::ReadOnly),
            res_f,
            vec![i32t, handle, i32t, i32t],
        );
        let buf_load_i = decl(
            &mut m,
            "dx.op.bufferLoad.i32",
            Some(Attr::ReadOnly),
            res_i,
            vec![i32t, handle, i32t, i32t],
        );
        let buf_store_i = decl(
            &mut m,
            "dx.op.bufferStore.i32",
            Some(Attr::NoUnwind),
            void,
            vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t],
        );
        let barrier_fn = decl(&mut m, "dx.op.barrier", Some(Attr::NoUnwind), void, vec![i32t, i32t]);
        let discard_fn = decl(&mut m, "dx.op.discard", Some(Attr::NoUnwind), void, vec![i32t, i1]);
        let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

        let entry = m.new_block();
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c4 = m.i32(4);
        let c5 = m.i32(5);
        let c68 = m.i32(68);
        let c69 = m.i32(69);
        let c80 = m.i32(80);
        let c82 = m.i32(82);
        let c99 = m.i32(99);
        let c139 = m.i32(139);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c_strides = m.i32(u32::from(SLOT_STRIDES));
        let c_space = m.i32(ROOT_CBV_SPACE);
        let c_int_bit = m.i32(VIEW_INTEGER);
        let c_sgn_bit = m.i32(VIEW_SIGNED);
        let b0 = m.i8(0);
        let b1 = m.i8(1);
        let b_f = m.i8(0xf);
        let f_bool = m.bool(false);
        let t_bool = m.bool(true);
        let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
        let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
        let slot = m.i32(7);
        let off = m.i32(28);
        let h_buf = m.call(entry, create_heap, vec![c218, slot, f_bool, f_bool]);
        let iu = m.undef(i32t);
        let scratch = m.alloca(entry, i32t);
        let _ = i32p;

        let emit_class = |m: &mut Module, bb: usize| -> (V, V) {
            let r = m.call(bb, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
            let f = m.extract(bb, r, 0);
            let w = m.cast(bb, Cast::Bitcast, f, i32t);
            let mi = m.bin(bb, Bin::And, w, c_int_bit);
            let is_int = m.cmp(bb, pred::NE, mi, c0);
            let ms = m.bin(bb, Bin::And, w, c_sgn_bit);
            let is_signed = m.cmp(bb, pred::NE, ms, c0);
            (is_int, is_signed)
        };

        let emit_diamond = |m: &mut Module, head: usize, idx: V| -> (usize, V) {
            let (is_int, is_signed) = emit_class(m, head);
            let int_bb = m.new_block();
            let float_bb = m.new_block();
            let uint_bb = m.new_block();
            let sint_bb = m.new_block();
            let join = m.new_block();
            m.terminate(head, Term::CondBr(is_int, int_bb, float_bb));
            m.terminate(int_bb, Term::CondBr(is_signed, sint_bb, uint_bb));

            let rf = m.call(float_bb, buf_load_f, vec![c68, h_buf, idx, iu]);
            let xf = m.extract(float_bb, rf, 0);
            let xf_i = m.cast(float_bb, Cast::Bitcast, xf, i32t);
            m.terminate(float_bb, Term::Br(join));

            let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
            let xu = m.extract(uint_bb, ru, 0);
            m.terminate(uint_bb, Term::Br(join));

            let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
            let xs = m.extract(sint_bb, rs, 0);
            m.terminate(sint_bb, Term::Br(join));

            let phi = m.phi(join, i32t);
            m.set_phi(phi, vec![(xf_i, float_bb), (xu, uint_bb), (xs, sint_bb)]);
            (join, phi)
        };

        let (join1, p1) = emit_diamond(&mut m, entry, c0);
        let (idx2, out1) = match intervene {
            "none" => (c1, p1),
            "pure" => (m.bin(join1, Bin::Add, c1, c2), p1),
            "select_p1" => {
                let s = m.select(join1, t_bool, p1, c99);
                (c1, s)
            }
            "store" => {
                m.call(join1, buf_store_i, vec![c69, h_buf, c5, iu, p1, c0, c0, c0, b_f]);
                (c1, p1)
            }
            "atomic" => {
                m.atomic(join1, Rmw::Add, scratch, p1);
                (c1, p1)
            }
            "barrier" => {
                m.call(join1, barrier_fn, vec![c80, c1]);
                (c1, p1)
            }
            "discard" => {
                m.call(join1, discard_fn, vec![c82, t_bool]);
                (c1, p1)
            }
            "dep_on_p1" => (m.bin(join1, Bin::Add, p1, c1), p1),
            _ => unreachable!(),
        };
        let (join2, p2) = emit_diamond(&mut m, join1, idx2);
        let sum = m.bin(join2, Bin::Add, out1, p2);
        m.call(join2, sink_fn, vec![c0, sum]);
        m.terminate(join2, Term::Ret);
        m
    }

    fn count_cond_brs(m: &Module) -> usize {
        let reached = m.reached();
        m.blocks
            .iter()
            .enumerate()
            .filter(|&(b, blk)| reached[b] && matches!(blk.term, Some(Term::CondBr(..))))
            .count()
    }

    #[test]
    fn switch_parsing_and_opt_bit_isolation() {
        for on in [Some("1"), Some(" 1 "), Some("on"), Some(" on\n")] {
            assert!(typed_buf_cse_for(on), "{on:?}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("ON"), Some("true"), Some("2")] {
            assert!(!typed_buf_cse_for(off), "{off:?}");
        }
        assert_eq!((DEFAULT | MODULE | ALL) & TYPED_BUF_CSE, 0);
        assert_eq!(FINISH_PASSES & TYPED_BUF_CSE, TYPED_BUF_CSE);
    }

    #[test]
    fn adjacent_same_slot_diamonds_merge_and_hoist_or_sink_pure_ops() {
        for case in ["none", "pure", "select_p1"] {
            let mut m = two_diamonds_module(case);
            assert_eq!(count_cond_brs(&m), 4, "{case}: 2 diamonds = 4 CondBrs before");
            m.optimise(FOLD | REUSE | TYPED_BUF_CSE);
            assert_eq!(count_cond_brs(&m), 2, "{case}: merged to 1 diamond = 2 CondBrs");
            assert_valid_ssa(&m);
            m.write();
        }
    }

    #[test]
    fn intervening_store_or_phi_dependency_blocks_merge() {
        for case in ["store", "atomic", "barrier", "discard", "dep_on_p1"] {
            let mut m = two_diamonds_module(case);
            m.optimise(FOLD | REUSE | TYPED_BUF_CSE);
            assert_eq!(count_cond_brs(&m), 4, "{case}: must NOT merge across {case}");
            assert_valid_ssa(&m);
            m.write();
        }
    }

    /// P1-1 regression: post-`TYPED_BUF_CSE` cleanup `merge` must preserve `EXEC_SSA`
    /// (`finite = true`) so it never folds bitcasts into NaN or +Inf float literals.
    #[test]
    fn typed_buf_cse_with_exec_ssa_never_creates_nan_or_inf_literals() {
        let mut m = two_diamonds_module("none");
        let (void, i32t, f32t) = (m.void(), m.int(32), m.float());
        let fty = m.func_ty(void, vec![i32t, f32t]);
        let sink_f = m.function("dx.op.storeOutput.f32", fty, Some(Attr::NoUnwind), false);
        let join2 = m.blocks.len() - 1;
        let c0 = m.i32(0);
        let nan_bits = m.i32(0xffff_ffff);
        let inf_bits = m.i32(0x7f80_0000);
        let f_nan = m.cast(join2, Cast::Bitcast, nan_bits, f32t);
        let f_inf = m.cast(join2, Cast::Bitcast, inf_bits, f32t);
        m.call(join2, sink_f, vec![c0, f_nan]);
        m.call(join2, sink_f, vec![c0, f_inf]);

        m.optimise(FOLD | REUSE | EXEC_SSA | TYPED_BUF_CSE);
        assert_valid_ssa(&m);
        let reached = m.reached();
        for (b, blk) in m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&m.insts[i as usize].op, |v| {
                    assert!(!m.non_finite(v), "non-finite float literal folded under EXEC_SSA in bb{b} v{i}");
                });
            }
        }
        m.write();
    }

    /// P2-2 regression: when `(is_int, is_signed)` is computed in `entry` and used by
    /// both a diamond dominated by another diamond in `left` AND a diamond in sibling
    /// branch `right`, Phase A must NOT replace uses in `right` with `left`'s values.
    #[test]
    fn phase_a_preserves_ssa_dominance_with_shared_entry_class_in_sibling_branch() {
        let mut m = Module::default();
        let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
            let fty = m.func_ty(ret, params);
            m.function(name, fty, attr, false)
        };
        let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
        let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
        let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let buf_load_f = decl(&mut m, "dx.op.bufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t]);
        let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
        let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
        let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

        let entry = m.new_block();
        let (c0, c1, c4, c68, c93, c139, c217, c218) =
            (m.i32(0), m.i32(1), m.i32(4), m.i32(68), m.i32(93), m.i32(139), m.i32(217), m.i32(218));
        let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
        let c_strides = m.i32(u32::from(SLOT_STRIDES));
        let c_space = m.i32(ROOT_CBV_SPACE);
        let c_int_bit = m.i32(VIEW_INTEGER);
        let c_sgn_bit = m.i32(VIEW_SIGNED);
        let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
        let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
        let off = m.i32(28);
        let c7 = m.i32(7);
        let h_buf = m.call(entry, create_heap, vec![c218, c7, f_bool, f_bool]);
        let iu = m.undef(i32t);

        let emit_class = |m: &mut Module, bb: usize| -> (V, V) {
            let r = m.call(bb, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
            let f = m.extract(bb, r, 0);
            let w = m.cast(bb, Cast::Bitcast, f, i32t);
            let mi = m.bin(bb, Bin::And, w, c_int_bit);
            let is_int = m.cmp(bb, pred::NE, mi, c0);
            let ms = m.bin(bb, Bin::And, w, c_sgn_bit);
            let is_signed = m.cmp(bb, pred::NE, ms, c0);
            (is_int, is_signed)
        };
        let emit_diamond_with = |m: &mut Module, head: usize, is_int: V, is_signed: V, idx: V| -> (usize, V) {
            let (int_bb, float_bb, uint_bb, sint_bb, join) =
                (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
            m.terminate(head, Term::CondBr(is_int, int_bb, float_bb));
            m.terminate(int_bb, Term::CondBr(is_signed, sint_bb, uint_bb));
            let rf = m.call(float_bb, buf_load_f, vec![c68, h_buf, idx, iu]);
            let xf = m.extract(float_bb, rf, 0);
            let xf_i = m.cast(float_bb, Cast::Bitcast, xf, i32t);
            m.terminate(float_bb, Term::Br(join));
            let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
            let xu = m.extract(uint_bb, ru, 0);
            m.terminate(uint_bb, Term::Br(join));
            let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
            let xs = m.extract(sint_bb, rs, 0);
            m.terminate(sint_bb, Term::Br(join));
            let phi = m.phi(join, i32t);
            m.set_phi(phi, vec![(xf_i, float_bb), (xu, uint_bb), (xs, sint_bb)]);
            (join, phi)
        };

        // Compute class in `entry`, then branch to `left` vs sibling `right`.
        let (entry_int, entry_sgn) = emit_class(&mut m, entry);
        let tid = m.call(entry, tid_fn, vec![c93, c0]);
        let cond = m.cmp(entry, pred::NE, tid, c0);
        let left = m.new_block();
        let right = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::CondBr(cond, left, right));

        // In `left`: d1 computes its own class in `left`, followed by d2 using `entry`'s class.
        let (left_int, left_sgn) = emit_class(&mut m, left);
        let (j1, p1) = emit_diamond_with(&mut m, left, left_int, left_sgn, c0);
        let (j2, p2) = emit_diamond_with(&mut m, j1, entry_int, entry_sgn, c1);
        let sum_l = m.bin(j2, Bin::Add, p1, p2);
        m.terminate(j2, Term::Br(exit));

        // In sibling `right`: d3 ALSO uses `entry`'s class (must NOT be rewritten to `left_int`).
        let (j3, p3) = emit_diamond_with(&mut m, right, entry_int, entry_sgn, c0);
        m.terminate(j3, Term::Br(exit));

        let res = m.phi(exit, i32t);
        m.set_phi(res, vec![(sum_l, j2), (p3, j3)]);
        m.call(exit, sink_fn, vec![c0, res]);
        m.terminate(exit, Term::Ret);

        assert_valid_ssa(&m);
        m.optimise(TYPED_BUF_CSE);
        assert_valid_ssa(&m);
        m.write();
    }

    /// P2-3 regression: if any phi in `d2.join` takes a phi of `d1.join` as an incoming
    /// value, Phase B must reject fusion so `d2.join` never contains a phi referencing
    /// another phi in the same block.
    #[test]
    fn phase_b_rejects_fusion_when_d2_join_phi_depends_on_d1_join_phi() {
        let mut m = two_diamonds_module("none");
        // In `two_diamonds_module("none")`:
        // block 5 is join1 (holds phi p1), block 10 is join2 (holds phi p2).
        let p1 = V::Inst(m.blocks[5].phis[0]);
        let p2_id = m.blocks[10].phis[0];
        if let Op::Phi(inc) = &mut m.insts[p2_id as usize].op {
            inc[0].0 = p1;
        }
        assert_valid_ssa(&m);
        m.optimise(FOLD | REUSE | TYPED_BUF_CSE);
        assert_eq!(count_cond_brs(&m), 4, "must NOT fuse when d2.join phi references d1.join phi");
        assert_valid_ssa(&m);
        m.write();
    }

    fn with_v2<R>(on: bool, f: impl FnOnce() -> R) -> R {
        let old = crate::emit::TEST_TYPED_BUF_V2.replace(Some(on));
        let r = f();
        crate::emit::TEST_TYPED_BUF_V2.set(old);
        r
    }

    #[test]
    fn v2_group_loads_merges_over_16_up_to_64() {
        let build_24 = || {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let buf_load_f = decl(&mut m, "dx.op.bufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let (c0, c4, c68, c139, c217, c218) = (m.i32(0), m.i32(4), m.i32(68), m.i32(139), m.i32(217), m.i32(218));
            let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_int_bit = m.i32(VIEW_INTEGER);
            let c_sgn_bit = m.i32(VIEW_SIGNED);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let c7 = m.i32(7);
            let off = m.i32(28);
            let h_buf = m.call(entry, create_heap, vec![c218, c7, f_bool, f_bool]);
            let iu = m.undef(i32t);

            let mut cur = entry;
            let mut acc = c0;
            for k in 0..24u32 {
                let r = m.call(cur, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
                let f = m.extract(cur, r, 0);
                let w = m.cast(cur, Cast::Bitcast, f, i32t);
                let mi = m.bin(cur, Bin::And, w, c_int_bit);
                let is_int = m.cmp(cur, pred::NE, mi, c0);
                let ms = m.bin(cur, Bin::And, w, c_sgn_bit);
                let is_signed = m.cmp(cur, pred::NE, ms, c0);
                let (int_bb, float_bb, uint_bb, sint_bb, join) =
                    (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
                m.terminate(cur, Term::CondBr(is_int, int_bb, float_bb));
                m.terminate(int_bb, Term::CondBr(is_signed, sint_bb, uint_bb));
                let idx = m.i32(k);
                let rf = m.call(float_bb, buf_load_f, vec![c68, h_buf, idx, iu]);
                let xf = m.extract(float_bb, rf, 0);
                let xf_i = m.cast(float_bb, Cast::Bitcast, xf, i32t);
                m.terminate(float_bb, Term::Br(join));
                let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xu = m.extract(uint_bb, ru, 0);
                m.terminate(uint_bb, Term::Br(join));
                let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xs = m.extract(sint_bb, rs, 0);
                m.terminate(sint_bb, Term::Br(join));
                let phi = m.phi(join, i32t);
                m.set_phi(phi, vec![(xf_i, float_bb), (xu, uint_bb), (xs, sint_bb)]);
                acc = m.bin(join, Bin::Add, acc, phi);
                cur = join;
            }
            m.call(cur, sink_fn, vec![c0, acc]);
            m.terminate(cur, Term::Ret);
            m
        };

        let mut m_v1 = build_24();
        with_v2(false, || m_v1.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_eq!(count_cond_brs(&m_v1), 4, "v1 caps at MAX_GROUP_LOADS=16 -> 2 diamonds (4 CondBrs)");

        let mut m = build_24();
        with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_eq!(count_cond_brs(&m), 2, "v2 merges all 24 loads into 1 diamond (2 CondBrs)");
        assert_valid_ssa(&m);
        m.write();
    }

    #[test]
    fn v2_two_way_int_diamonds_merge_across_cbv_and_block_store() {
        let build = |with_store: bool| {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let cb_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let cb_load = decl(&mut m, "dx.op.cbufferLoadLegacy.i32", None, cb_ret, vec![i32t, handle, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let buf_store_i = decl(&mut m, "dx.op.bufferStore.i32", Some(Attr::NoUnwind), void, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let (c0, c1, c4, c59, c68, c69, c139, c217, c218) =
                (m.i32(0), m.i32(1), m.i32(4), m.i32(59), m.i32(68), m.i32(69), m.i32(139), m.i32(217), m.i32(218));
            let (b0, b1, b_f, f_bool) = (m.i8(0), m.i8(1), m.i8(0xf), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_sgn_bit = m.i32(VIEW_SIGNED);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let c7 = m.i32(7);
            let off = m.i32(28);
            let h_buf = m.call(entry, create_heap, vec![c218, c7, f_bool, f_bool]);
            let iu = m.undef(i32t);

            let emit_d2 = |m: &mut Module, head: usize, idx: V| -> (usize, V) {
                let r = m.call(head, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
                let f = m.extract(head, r, 0);
                let w = m.cast(head, Cast::Bitcast, f, i32t);
                let ms = m.bin(head, Bin::And, w, c_sgn_bit);
                let is_signed = m.cmp(head, pred::NE, ms, c0);
                let (uint_bb, sint_bb, join) = (m.new_block(), m.new_block(), m.new_block());
                m.terminate(head, Term::CondBr(is_signed, sint_bb, uint_bb));
                let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xu = m.extract(uint_bb, ru, 0);
                m.terminate(uint_bb, Term::Br(join));
                let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xs = m.extract(sint_bb, rs, 0);
                m.terminate(sint_bb, Term::Br(join));
                let phi = m.phi(join, i32t);
                m.set_phi(phi, vec![(xu, uint_bb), (xs, sint_bb)]);
                (join, phi)
            };

            let (j1, p1) = emit_d2(&mut m, entry, c0);
            let cb = m.call(j1, cb_load, vec![c59, h_srv, c1]);
            let idx2 = m.extract(j1, cb, 0);
            if with_store {
                m.call(j1, buf_store_i, vec![c69, h_buf, c1, iu, c0, c0, c0, c0, b_f]);
            }
            let (j2, p2) = emit_d2(&mut m, j1, idx2);
            let sum = m.bin(j2, Bin::Add, p1, p2);
            m.call(j2, sink_fn, vec![c0, sum]);
            m.terminate(j2, Term::Ret);
            m
        };

        let mut m_ok = build(false);
        assert_eq!(count_cond_brs(&m_ok), 2);
        with_v2(true, || m_ok.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_eq!(count_cond_brs(&m_ok), 1, "2-way diamonds merge across immutable CBV load");
        assert_valid_ssa(&m_ok);
        m_ok.write();

        let mut m_blocked = build(true);
        with_v2(true, || m_blocked.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_eq!(count_cond_brs(&m_blocked), 2, "intervening store must block 2-way merge");
        assert_valid_ssa(&m_blocked);
        m_blocked.write();
    }

    #[test]
    fn typed_buf_v2_switch_parsing_and_pass_bit() {
        for on in [Some("1"), Some(" 1 "), Some("on"), Some(" on\n")] {
            assert!(typed_buf_v2_for(on), "{on:?}");
            assert_eq!(parse_typed_buf_v2_pass(on), TYPED_BUF_CSE, "v2 {on:?} must set TYPED_BUF_CSE bit");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("ON"), Some("true"), Some("2")] {
            assert!(!typed_buf_v2_for(off), "{off:?}");
            assert_eq!(parse_typed_buf_v2_pass(off), 0, "v2 {off:?} must NOT set TYPED_BUF_CSE bit");
        }
    }

    #[test]
    fn v2_hoists_loop_invariant_view_class_and_handles_and_rejects_variant_slot() {
        // `heap_in_loop = false`: real lowered IR where `createHandleFromHeap` dominates the loop
        // and `annotateHandle` lives inside the loop's diamond arms.
        // `heap_in_loop = true`: `createHandleFromHeap` inside the loop must NOT be speculatively hoisted.
        let build_loop = |variant_slot: bool, heap_in_loop: bool| {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let annotate = decl(&mut m, "dx.op.annotateHandle", Some(Attr::ReadNone), handle, vec![i32t, handle, props_ty]);
            let umin_fn = decl(&mut m, "dx.op.binary.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t, i32t]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let header = m.new_block();
            let uint_bb = m.new_block();
            let sint_bb = m.new_block();
            let join = m.new_block();
            let exit = m.new_block();

            let (c0, c1, c2, c4, c7, c10, c40, c68, c93, c139, c216, c217, c218) = (
                m.i32(0), m.i32(1), m.i32(2), m.i32(4), m.i32(7), m.i32(10), m.i32(40), m.i32(68),
                m.i32(93), m.i32(139), m.i32(216), m.i32(217), m.i32(218),
            );
            let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_last = m.i32(crate::emit::SLOT_STRIDES_COUNT - 1);
            let c_sgn_bit = m.i32(VIEW_SIGNED);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let dom_raw = if !variant_slot && !heap_in_loop {
                Some(m.call(entry, create_heap, vec![c218, c7, f_bool, f_bool]))
            } else {
                None
            };
            let tid = m.call(entry, tid_fn, vec![c93, c0]);
            let enter = m.cmp(entry, pred::NE, tid, c0);
            m.terminate(entry, Term::CondBr(enter, header, exit));

            let iv = m.phi(header, i32t);
            let acc = m.phi(header, i32t);
            let slot = if variant_slot { iv } else { c7 };
            let clamped = m.call(header, umin_fn, vec![c40, slot, c_last]);
            let off = m.bin(header, Bin::Shl, clamped, c2);
            let iu = m.undef(i32t);
            let r = m.call(header, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
            let f = m.extract(header, r, 0);
            let w = m.cast(header, Cast::Bitcast, f, i32t);
            let ms = m.bin(header, Bin::And, w, c_sgn_bit);
            let is_signed = m.cmp(header, pred::NE, ms, c0);
            m.terminate(header, Term::CondBr(is_signed, sint_bb, uint_bb));

            let c_uint = m.i32(0x405);
            let p_uint = m.aggregate(props_ty, &[c10, c_uint]);
            let hu_raw = dom_raw.unwrap_or_else(|| m.call(uint_bb, create_heap, vec![c218, slot, f_bool, f_bool]));
            let hu = m.call(uint_bb, annotate, vec![c216, hu_raw, p_uint]);
            let ru = m.call(uint_bb, buf_load_i, vec![c68, hu, iv, iu]);
            let xu = m.extract(uint_bb, ru, 0);
            m.terminate(uint_bb, Term::Br(join));

            let c_sint = m.i32(0x404);
            let p_sint = m.aggregate(props_ty, &[c10, c_sint]);
            let hs_raw = dom_raw.unwrap_or_else(|| m.call(sint_bb, create_heap, vec![c218, slot, f_bool, f_bool]));
            let hs = m.call(sint_bb, annotate, vec![c216, hs_raw, p_sint]);
            let rs = m.call(sint_bb, buf_load_i, vec![c68, hs, iv, iu]);
            let xs = m.extract(sint_bb, rs, 0);
            m.terminate(sint_bb, Term::Br(join));

            let val = m.phi(join, i32t);
            m.set_phi(val, vec![(xu, uint_bb), (xs, sint_bb)]);
            let next_acc = m.bin(join, Bin::Add, acc, val);
            let next_iv = m.bin(join, Bin::Add, iv, c1);
            let cont = m.cmp(join, pred::IULT, next_iv, c10);
            m.terminate(join, Term::CondBr(cont, header, exit));

            m.set_phi(iv, vec![(c0, entry), (next_iv, join)]);
            m.set_phi(acc, vec![(c0, entry), (next_acc, join)]);

            let res = m.phi(exit, i32t);
            m.set_phi(res, vec![(c0, entry), (next_acc, join)]);
            m.call(exit, sink_fn, vec![c0, res]);
            m.terminate(exit, Term::Ret);
            (m, header, uint_bb, sint_bb)
        };

        let (mut m_inv, header, uint_bb, sint_bb) = build_loop(false, false);
        assert_valid_ssa(&m_inv);
        with_v2(true, || m_inv.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_valid_ssa(&m_inv);
        assert!(
            !m_inv.blocks[header].body.iter().any(|&i| m_inv.reads_slot_strides(i)),
            "VM_SRV_255 read must be hoisted out of loop header"
        );
        for arm in [uint_bb, sint_bb] {
            assert!(
                !m_inv.blocks[arm]
                    .body
                    .iter()
                    .any(|&i| m_inv.call_of(V::Inst(i)).is_some_and(|(n, _)| n == "dx.op.annotateHandle")),
                "loop-invariant annotateHandle must be hoisted out of arm bb{arm}"
            );
        }
        m_inv.write();

        let (mut m_var, header_v, _, _) = build_loop(true, false);
        assert_valid_ssa(&m_var);
        with_v2(true, || m_var.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_valid_ssa(&m_var);
        assert!(
            m_var.blocks[header_v].body.iter().any(|&i| m_var.reads_slot_strides(i)),
            "loop-variant slot must keep VM_SRV_255 read inside loop"
        );
        m_var.write();

        let (mut m_heap, _, uint_h, sint_h) = build_loop(false, true);
        assert_valid_ssa(&m_heap);
        with_v2(true, || m_heap.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_valid_ssa(&m_heap);
        for arm in [uint_h, sint_h] {
            assert!(
                m_heap.blocks[arm]
                    .body
                    .iter()
                    .any(|&i| m_heap.call_of(V::Inst(i)).is_some_and(|(n, _)| n == "dx.op.createHandleFromHeap")),
                "createHandleFromHeap inside loop arm bb{arm} must NOT be speculatively hoisted"
            );
        }
        m_heap.write();
    }

    #[test]
    fn v2_sibling_branches_hoist_shared_slot_view_class_to_lca() {
        let mut m = Module::default();
        let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
            let fty = m.func_ty(ret, params);
            m.function(name, fty, attr, false)
        };
        let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
        let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
        let umin_fn = decl(&mut m, "dx.op.binary.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t, i32t]);
        let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
        let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
        let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let exit = m.new_block();
        let (c0, c1, c2, c4, c40, c68, c93, c139, c217, c218) =
            (m.i32(0), m.i32(1), m.i32(2), m.i32(4), m.i32(40), m.i32(68), m.i32(93), m.i32(139), m.i32(217), m.i32(218));
        let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
        let c_strides = m.i32(u32::from(SLOT_STRIDES));
        let c_space = m.i32(ROOT_CBV_SPACE);
        let c_last = m.i32(crate::emit::SLOT_STRIDES_COUNT - 1);
        let c_sgn_bit = m.i32(VIEW_SIGNED);
        let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
        let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
        let slot = m.call(entry, tid_fn, vec![c93, c0]);
        let h_buf = m.call(entry, create_heap, vec![c218, slot, f_bool, f_bool]);
        let cond = m.cmp(entry, pred::NE, slot, c0);
        m.terminate(entry, Term::CondBr(cond, left, right));
        let iu = m.undef(i32t);

        let emit_branch = |m: &mut Module, head: usize, idx: V| -> (usize, V) {
            let clamped = m.call(head, umin_fn, vec![c40, slot, c_last]);
            let off = m.bin(head, Bin::Shl, clamped, c2);
            let r = m.call(head, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
            let f = m.extract(head, r, 0);
            let w = m.cast(head, Cast::Bitcast, f, i32t);
            let ms = m.bin(head, Bin::And, w, c_sgn_bit);
            let is_signed = m.cmp(head, pred::NE, ms, c0);
            let (uint_bb, sint_bb, join) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(head, Term::CondBr(is_signed, sint_bb, uint_bb));
            let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
            let xu = m.extract(uint_bb, ru, 0);
            m.terminate(uint_bb, Term::Br(join));
            let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
            let xs = m.extract(sint_bb, rs, 0);
            m.terminate(sint_bb, Term::Br(join));
            let phi = m.phi(join, i32t);
            m.set_phi(phi, vec![(xu, uint_bb), (xs, sint_bb)]);
            (join, phi)
        };

        let (jl, pl) = emit_branch(&mut m, left, c0);
        m.terminate(jl, Term::Br(exit));
        let (jr, pr) = emit_branch(&mut m, right, c1);
        m.terminate(jr, Term::Br(exit));
        let res = m.phi(exit, i32t);
        m.set_phi(res, vec![(pl, jl), (pr, jr)]);
        m.call(exit, sink_fn, vec![c0, res]);
        m.terminate(exit, Term::Ret);

        assert_valid_ssa(&m);
        with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE | super::super::DEAD));
        assert_valid_ssa(&m);
        let reached = m.reached();
        let total_srv255: usize = m
            .blocks
            .iter()
            .enumerate()
            .filter(|&(b, _)| reached[b])
            .flat_map(|(_, blk)| blk.body.iter().copied())
            .filter(|&i| m.reads_slot_strides(i))
            .count();
        assert_eq!(total_srv255, 1, "sibling branches must collapse to 1 LCA VM_SRV_255 load");
        assert!(
            m.blocks[entry].body.iter().any(|&i| m.reads_slot_strides(i)),
            "LCA VM_SRV_255 load must live in entry"
        );
        m.write();
    }

    #[test]
    fn v2_rejects_merging_diamonds_with_different_conditions() {
        // Test 3-way diamonds under V2 with:
        // (a) both `is_int` and `is_signed` different (distinct slots),
        // (b) same `is_int` but different `is_signed`,
        // (c) different `is_int` but same `is_signed`.
        for mode in ["both_diff", "signed_diff", "int_diff"] {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let buf_load_f = decl(&mut m, "dx.op.bufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let (c0, c1, c4, c7, c8, c68, c139, c217, c218) =
                (m.i32(0), m.i32(1), m.i32(4), m.i32(7), m.i32(8), m.i32(68), m.i32(139), m.i32(217), m.i32(218));
            let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_int_bit = m.i32(VIEW_INTEGER);
            let c_sgn_bit = m.i32(VIEW_SIGNED);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let h_buf1 = m.call(entry, create_heap, vec![c218, c7, f_bool, f_bool]);
            let h_buf2 = m.call(entry, create_heap, vec![c218, c8, f_bool, f_bool]);
            let off1 = m.i32(28);
            let off2 = m.i32(32);
            let iu = m.undef(i32t);

            let read_class = |m: &mut Module, bb: usize, off: V| -> (V, V) {
                let r = m.call(bb, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
                let f = m.extract(bb, r, 0);
                let w = m.cast(bb, Cast::Bitcast, f, i32t);
                let mi = m.bin(bb, Bin::And, w, c_int_bit);
                let is_int = m.cmp(bb, pred::NE, mi, c0);
                let ms = m.bin(bb, Bin::And, w, c_sgn_bit);
                let is_signed = m.cmp(bb, pred::NE, ms, c0);
                (is_int, is_signed)
            };
            let (i1_p, s1_p) = read_class(&mut m, entry, off1);
            let (i2_p, s2_p) = read_class(&mut m, entry, off2);
            let (d2_i, d2_s) = match mode {
                "both_diff" => (i2_p, s2_p),
                "signed_diff" => (i1_p, s2_p),
                "int_diff" => (i2_p, s1_p),
                _ => unreachable!(),
            };

            let emit_d3 = |m: &mut Module, head: usize, is_int: V, is_signed: V, h: V, idx: V| -> (usize, V) {
                let (int_bb, float_bb, uint_bb, sint_bb, join) =
                    (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
                m.terminate(head, Term::CondBr(is_int, int_bb, float_bb));
                m.terminate(int_bb, Term::CondBr(is_signed, sint_bb, uint_bb));
                let rf = m.call(float_bb, buf_load_f, vec![c68, h, idx, iu]);
                let xf = m.extract(float_bb, rf, 0);
                let xf_i = m.cast(float_bb, Cast::Bitcast, xf, i32t);
                m.terminate(float_bb, Term::Br(join));
                let ru = m.call(uint_bb, buf_load_i, vec![c68, h, idx, iu]);
                let xu = m.extract(uint_bb, ru, 0);
                m.terminate(uint_bb, Term::Br(join));
                let rs = m.call(sint_bb, buf_load_i, vec![c68, h, idx, iu]);
                let xs = m.extract(sint_bb, rs, 0);
                m.terminate(sint_bb, Term::Br(join));
                let phi = m.phi(join, i32t);
                m.set_phi(phi, vec![(xf_i, float_bb), (xu, uint_bb), (xs, sint_bb)]);
                (join, phi)
            };

            let (j1, p1) = emit_d3(&mut m, entry, i1_p, s1_p, h_buf1, c0);
            let (j2, p2) = emit_d3(&mut m, j1, d2_i, d2_s, h_buf2, c1);
            let sum = m.bin(j2, Bin::Add, p1, p2);
            m.call(j2, sink_fn, vec![c0, sum]);
            m.terminate(j2, Term::Ret);

            assert_eq!(count_cond_brs(&m), 4);
            with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
            assert_eq!(count_cond_brs(&m), 4, "3-way diamonds ({mode}) with different conditions MUST NOT merge");
            assert_valid_ssa(&m);
            m.write();
        }

        // Test 2-way `VIEW_SIGNED` diamonds with different conditions (distinct slots):
        let mut m = Module::default();
        let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
            let fty = m.func_ty(ret, params);
            m.function(name, fty, attr, false)
        };
        let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
        let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
        let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
        let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

        let entry = m.new_block();
        let (c0, c1, c4, c7, c8, c68, c139, c217, c218) =
            (m.i32(0), m.i32(1), m.i32(4), m.i32(7), m.i32(8), m.i32(68), m.i32(139), m.i32(217), m.i32(218));
        let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
        let c_strides = m.i32(u32::from(SLOT_STRIDES));
        let c_space = m.i32(ROOT_CBV_SPACE);
        let c_sgn_bit = m.i32(VIEW_SIGNED);
        let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
        let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
        let h_buf1 = m.call(entry, create_heap, vec![c218, c7, f_bool, f_bool]);
        let h_buf2 = m.call(entry, create_heap, vec![c218, c8, f_bool, f_bool]);
        let off1 = m.i32(28);
        let off2 = m.i32(32);
        let iu = m.undef(i32t);

        let emit_d2 = |m: &mut Module, head: usize, off: V, h: V, idx: V| -> (usize, V) {
            let r = m.call(head, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
            let f = m.extract(head, r, 0);
            let w = m.cast(head, Cast::Bitcast, f, i32t);
            let ms = m.bin(head, Bin::And, w, c_sgn_bit);
            let is_signed = m.cmp(head, pred::NE, ms, c0);
            let (uint_bb, sint_bb, join) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(head, Term::CondBr(is_signed, sint_bb, uint_bb));
            let ru = m.call(uint_bb, buf_load_i, vec![c68, h, idx, iu]);
            let xu = m.extract(uint_bb, ru, 0);
            m.terminate(uint_bb, Term::Br(join));
            let rs = m.call(sint_bb, buf_load_i, vec![c68, h, idx, iu]);
            let xs = m.extract(sint_bb, rs, 0);
            m.terminate(sint_bb, Term::Br(join));
            let phi = m.phi(join, i32t);
            m.set_phi(phi, vec![(xu, uint_bb), (xs, sint_bb)]);
            (join, phi)
        };

        let (j1, p1) = emit_d2(&mut m, entry, off1, h_buf1, c0);
        let (j2, p2) = emit_d2(&mut m, j1, off2, h_buf2, c1);
        let sum = m.bin(j2, Bin::Add, p1, p2);
        m.call(j2, sink_fn, vec![c0, sum]);
        m.terminate(j2, Term::Ret);

        assert_eq!(count_cond_brs(&m), 2);
        with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_eq!(count_cond_brs(&m), 2, "2-way diamonds with different VIEW_SIGNED conditions MUST NOT merge");
        assert_valid_ssa(&m);
        m.write();
    }

    #[test]
    fn v2_rejects_sinking_impure_or_trapping_ops_dependent_on_p1() {
        // Under V2, `partition_between_arms` must reject sinking any instruction depending on `p1`
        // that is impure (`bufferStore`, `atomicrmw`) or potentially trapping (`sdiv`, `udiv`).
        for case in ["store", "atomic"] {
            let mut m = two_diamonds_module(case);
            assert_eq!(count_cond_brs(&m), 4);
            with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
            assert_eq!(count_cond_brs(&m), 4, "V2 must NOT sink impure `{case}` using p1");
            assert_valid_ssa(&m);
            m.write();
        }

        // Trapping `sdiv`/`udiv` depending on `p1` between two adjacent 3-way diamonds.
        for op in [Bin::SDiv, Bin::UDiv] {
            let mut m = two_diamonds_module("none");
            // Block 5 is `join1` (holds `p1`), block 10 is `join2` (holds `p2` and `sum`).
            let p1 = V::Inst(m.blocks[5].phis[0]);
            let c3 = m.i32(3);
            let div = m.bin(5, op, p1, c3);
            // Replace `p1` use in `join2`'s `sum = add p1, p2` with `div` so `div` stays live.
            let sum_id = m.blocks[10].body[0];
            if let Op::Bin(Bin::Add, ref mut a, _) = m.insts[sum_id as usize].op {
                *a = div;
            }
            assert_valid_ssa(&m);
            with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
            assert_eq!(count_cond_brs(&m), 4, "V2 must NOT sink trapping {op:?} using p1");
            assert_valid_ssa(&m);
            m.write();
        }
    }

    #[test]
    fn v2_rejects_merge_when_d2_depends_on_p1_or_crosses_barrier() {
        // 3-way V2: `d2` arm depends on `p1` (`idx2 = add(p1, 1)`), or barrier/discard intervenes.
        for case in ["dep_on_p1", "barrier", "discard"] {
            let mut m = two_diamonds_module(case);
            assert_eq!(count_cond_brs(&m), 4);
            with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
            assert_eq!(count_cond_brs(&m), 4, "V2 3-way must NOT merge across `{case}`");
            assert_valid_ssa(&m);
            m.write();
        }

        // 3-way V2: `d2.join` phi references `p1`.
        {
            let mut m = two_diamonds_module("none");
            let p1 = V::Inst(m.blocks[5].phis[0]);
            let p2_id = m.blocks[10].phis[0];
            if let Op::Phi(inc) = &mut m.insts[p2_id as usize].op {
                inc[0].0 = p1;
            }
            assert_valid_ssa(&m);
            with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
            assert_eq!(count_cond_brs(&m), 4, "V2 must NOT merge when d2.join phi references d1.join phi");
            assert_valid_ssa(&m);
            m.write();
        }

        // 2-way V2: `d2`'s arms use `idx2 = add(p1, 1)` (dependent on `d1`'s phi `p1`).
        let mut m = Module::default();
        let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
            let fty = m.func_ty(ret, params);
            m.function(name, fty, attr, false)
        };
        let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
        let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
        let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
        let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

        let entry = m.new_block();
        let (c0, c1, c4, c7, c68, c139, c217, c218) =
            (m.i32(0), m.i32(1), m.i32(4), m.i32(7), m.i32(68), m.i32(139), m.i32(217), m.i32(218));
        let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
        let c_strides = m.i32(u32::from(SLOT_STRIDES));
        let c_space = m.i32(ROOT_CBV_SPACE);
        let c_sgn_bit = m.i32(VIEW_SIGNED);
        let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
        let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
        let h_buf = m.call(entry, create_heap, vec![c218, c7, f_bool, f_bool]);
        let off = m.i32(28);
        let iu = m.undef(i32t);

        let emit_d2 = |m: &mut Module, head: usize, idx: V| -> (usize, V) {
            let r = m.call(head, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
            let f = m.extract(head, r, 0);
            let w = m.cast(head, Cast::Bitcast, f, i32t);
            let ms = m.bin(head, Bin::And, w, c_sgn_bit);
            let is_signed = m.cmp(head, pred::NE, ms, c0);
            let (uint_bb, sint_bb, join) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(head, Term::CondBr(is_signed, sint_bb, uint_bb));
            let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
            let xu = m.extract(uint_bb, ru, 0);
            m.terminate(uint_bb, Term::Br(join));
            let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
            let xs = m.extract(sint_bb, rs, 0);
            m.terminate(sint_bb, Term::Br(join));
            let phi = m.phi(join, i32t);
            m.set_phi(phi, vec![(xu, uint_bb), (xs, sint_bb)]);
            (join, phi)
        };

        let (j1, p1) = emit_d2(&mut m, entry, c0);
        let idx2 = m.bin(j1, Bin::Add, p1, c1);
        let (j2, p2) = emit_d2(&mut m, j1, idx2);
        let sum = m.bin(j2, Bin::Add, p1, p2);
        m.call(j2, sink_fn, vec![c0, sum]);
        m.terminate(j2, Term::Ret);

        assert_eq!(count_cond_brs(&m), 2);
        with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
        assert_eq!(count_cond_brs(&m), 2, "V2 2-way must NOT merge when d2 arms depend on p1");
        assert_valid_ssa(&m);
        m.write();
    }

    #[test]
    fn v2_match_typed_diamond2_requires_view_signed_predicate() {
        // Two consecutive 2-way branches whose condition is NOT a `VIEW_SIGNED` predicate:
        // (a) an arbitrary boolean (`tid != 0`),
        // (b) a `VIEW_INTEGER` predicate (wrong view-class bit).
        // Neither may match `match_typed_diamond2` or be merged.
        for kind in ["arbitrary_bool", "view_integer"] {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let (c0, c1, c4, c7, c68, c93, c139, c217, c218) =
                (m.i32(0), m.i32(1), m.i32(4), m.i32(7), m.i32(68), m.i32(93), m.i32(139), m.i32(217), m.i32(218));
            let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_int_bit = m.i32(VIEW_INTEGER);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let h_buf = m.call(entry, create_heap, vec![c218, c7, f_bool, f_bool]);
            let off = m.i32(28);
            let iu = m.undef(i32t);

            let cond = if kind == "arbitrary_bool" {
                let tid = m.call(entry, tid_fn, vec![c93, c0]);
                m.cmp(entry, pred::NE, tid, c0)
            } else {
                let r = m.call(entry, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
                let f = m.extract(entry, r, 0);
                let w = m.cast(entry, Cast::Bitcast, f, i32t);
                let mi = m.bin(entry, Bin::And, w, c_int_bit);
                m.cmp(entry, pred::NE, mi, c0)
            };

            let emit_branch2 = |m: &mut Module, head: usize, idx: V| -> (usize, V) {
                let (arm_f, arm_t, join) = (m.new_block(), m.new_block(), m.new_block());
                m.terminate(head, Term::CondBr(cond, arm_t, arm_f));
                let rf = m.call(arm_f, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xf = m.extract(arm_f, rf, 0);
                m.terminate(arm_f, Term::Br(join));
                let rt = m.call(arm_t, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xt = m.extract(arm_t, rt, 0);
                m.terminate(arm_t, Term::Br(join));
                let phi = m.phi(join, i32t);
                m.set_phi(phi, vec![(xf, arm_f), (xt, arm_t)]);
                (join, phi)
            };

            let (j1, p1) = emit_branch2(&mut m, entry, c0);
            let (j2, p2) = emit_branch2(&mut m, j1, c1);
            let sum = m.bin(j2, Bin::Add, p1, p2);
            m.call(j2, sink_fn, vec![c0, sum]);
            m.terminate(j2, Term::Ret);

            assert_eq!(count_cond_brs(&m), 2);
            with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
            assert_eq!(
                count_cond_brs(&m),
                2,
                "match_typed_diamond2 must reject non-VIEW_SIGNED condition ({kind})"
            );
            assert_valid_ssa(&m);
            m.write();
        }
    }

    #[test]
    fn v2_canon_slot_key_rejects_aliased_offsets_and_mismatched_bounds() {
        // Negative cases that MUST NOT share a single LCA VM_SRV_255 load:
        // (a) `shl(umin(Const(4), LAST), 2)` vs raw `Const(4)` (tagged ClampedSlot vs ByteOff),
        // (b) `shl(umin(x, K1), 2)` vs `shl(umin(x, K2), 2)` with `K1 != K2`,
        // (c) commuted `umin(LAST, slotA)` vs `umin(LAST, slotB)` (`slotA != slotB`).
        for case in ["clamped_vs_raw_const", "mismatched_umin_bounds", "commuted_distinct_slots"] {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let umin_fn = decl(&mut m, "dx.op.binary.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t, i32t]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let exit = m.new_block();
            let (c0, c1, c2, c4, c16, c40, c68, c93, c139, c217, c218) = (
                m.i32(0), m.i32(1), m.i32(2), m.i32(4), m.i32(16), m.i32(40), m.i32(68), m.i32(93),
                m.i32(139), m.i32(217), m.i32(218),
            );
            let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_last = m.i32(crate::emit::SLOT_STRIDES_COUNT - 1);
            let c_sgn_bit = m.i32(VIEW_SIGNED);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let slot_a = m.call(entry, tid_fn, vec![c93, c0]);
            let slot_b = m.call(entry, tid_fn, vec![c93, c1]);
            let h_buf = m.call(entry, create_heap, vec![c218, slot_a, f_bool, f_bool]);
            let cond = m.cmp(entry, pred::NE, slot_a, c0);
            m.terminate(entry, Term::CondBr(cond, left, right));
            let iu = m.undef(i32t);

            let (off_l, off_r) = match case {
                "clamped_vs_raw_const" => {
                    let cl = m.call(left, umin_fn, vec![c40, c4, c_last]);
                    let sh = m.bin(left, Bin::Shl, cl, c2);
                    (sh, c4)
                }
                "mismatched_umin_bounds" => {
                    let cl1 = m.call(left, umin_fn, vec![c40, slot_a, c_last]);
                    let sh1 = m.bin(left, Bin::Shl, cl1, c2);
                    let cl2 = m.call(right, umin_fn, vec![c40, slot_a, c16]);
                    let sh2 = m.bin(right, Bin::Shl, cl2, c2);
                    (sh1, sh2)
                }
                "commuted_distinct_slots" => {
                    let cl1 = m.call(left, umin_fn, vec![c40, c_last, slot_a]);
                    let sh1 = m.bin(left, Bin::Shl, cl1, c2);
                    let cl2 = m.call(right, umin_fn, vec![c40, c_last, slot_b]);
                    let sh2 = m.bin(right, Bin::Shl, cl2, c2);
                    (sh1, sh2)
                }
                _ => unreachable!(),
            };

            let emit_branch = |m: &mut Module, head: usize, off: V, idx: V| -> (usize, V) {
                let r = m.call(head, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
                let f = m.extract(head, r, 0);
                let w = m.cast(head, Cast::Bitcast, f, i32t);
                let ms = m.bin(head, Bin::And, w, c_sgn_bit);
                let is_signed = m.cmp(head, pred::NE, ms, c0);
                let (uint_bb, sint_bb, join) = (m.new_block(), m.new_block(), m.new_block());
                m.terminate(head, Term::CondBr(is_signed, sint_bb, uint_bb));
                let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xu = m.extract(uint_bb, ru, 0);
                m.terminate(uint_bb, Term::Br(join));
                let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xs = m.extract(sint_bb, rs, 0);
                m.terminate(sint_bb, Term::Br(join));
                let phi = m.phi(join, i32t);
                m.set_phi(phi, vec![(xu, uint_bb), (xs, sint_bb)]);
                (join, phi)
            };

            let (jl, pl) = emit_branch(&mut m, left, off_l, c0);
            m.terminate(jl, Term::Br(exit));
            let (jr, pr) = emit_branch(&mut m, right, off_r, c1);
            m.terminate(jr, Term::Br(exit));
            let res = m.phi(exit, i32t);
            m.set_phi(res, vec![(pl, jl), (pr, jr)]);
            m.call(exit, sink_fn, vec![c0, res]);
            m.terminate(exit, Term::Ret);

            assert_valid_ssa(&m);
            with_v2(true, || m.optimise(TYPED_BUF_CSE | super::super::DEAD));
            assert_valid_ssa(&m);
            assert!(
                !m.blocks[entry].body.iter().any(|&i| m.reads_slot_strides(i)),
                "{case}: distinct VM_SRV_255 offsets MUST NOT hoist/merge into entry"
            );
            assert!(
                m.blocks[left].body.iter().any(|&i| m.reads_slot_strides(i))
                    && m.blocks[right].body.iter().any(|&i| m.reads_slot_strides(i)),
                "{case}: both branches must keep their own VM_SRV_255 loads"
            );
            m.write();
        }
    }

    #[test]
    fn v2_rejects_speculative_hoist_of_unclamped_dynamic_srv255_off() {
        // (a) Loop preheader hoisting MUST NOT hoist an unclamped dynamic `VM_SRV_255` load.
        {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let header = m.new_block();
            let uint_bb = m.new_block();
            let sint_bb = m.new_block();
            let join = m.new_block();
            let exit = m.new_block();
            let (c0, c1, c4, c10, c68, c93, c139, c217, c218) =
                (m.i32(0), m.i32(1), m.i32(4), m.i32(10), m.i32(68), m.i32(93), m.i32(139), m.i32(217), m.i32(218));
            let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_sgn_bit = m.i32(VIEW_SIGNED);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let dyn_off = m.call(entry, tid_fn, vec![c93, c0]);
            let h_buf = m.call(entry, create_heap, vec![c218, dyn_off, f_bool, f_bool]);
            let enter = m.cmp(entry, pred::NE, dyn_off, c0);
            m.terminate(entry, Term::CondBr(enter, header, exit));

            let iv = m.phi(header, i32t);
            let acc = m.phi(header, i32t);
            let iu = m.undef(i32t);
            let r = m.call(header, raw_load, vec![c139, h_srv, dyn_off, iu, b1, c4]);
            let f = m.extract(header, r, 0);
            let w = m.cast(header, Cast::Bitcast, f, i32t);
            let ms = m.bin(header, Bin::And, w, c_sgn_bit);
            let is_signed = m.cmp(header, pred::NE, ms, c0);
            m.terminate(header, Term::CondBr(is_signed, sint_bb, uint_bb));

            let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, iv, iu]);
            let xu = m.extract(uint_bb, ru, 0);
            m.terminate(uint_bb, Term::Br(join));
            let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, iv, iu]);
            let xs = m.extract(sint_bb, rs, 0);
            m.terminate(sint_bb, Term::Br(join));

            let val = m.phi(join, i32t);
            m.set_phi(val, vec![(xu, uint_bb), (xs, sint_bb)]);
            let next_acc = m.bin(join, Bin::Add, acc, val);
            let next_iv = m.bin(join, Bin::Add, iv, c1);
            let cont = m.cmp(join, pred::IULT, next_iv, c10);
            m.terminate(join, Term::CondBr(cont, header, exit));
            m.set_phi(iv, vec![(c0, entry), (next_iv, join)]);
            m.set_phi(acc, vec![(c0, entry), (next_acc, join)]);

            let res = m.phi(exit, i32t);
            m.set_phi(res, vec![(c0, entry), (next_acc, join)]);
            m.call(exit, sink_fn, vec![c0, res]);
            m.terminate(exit, Term::Ret);

            assert_valid_ssa(&m);
            with_v2(true, || m.optimise(FOLD | REUSE | TYPED_BUF_CSE));
            assert_valid_ssa(&m);
            assert!(
                m.blocks[header].body.iter().any(|&i| m.reads_slot_strides(i)),
                "unclamped dynamic VM_SRV_255 load MUST NOT hoist out of loop header"
            );
            m.write();
        }

        // (b) Sibling-branch LCA hoisting MUST NOT hoist an unclamped dynamic `VM_SRV_255` load.
        {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let exit = m.new_block();
            let (c0, c1, c4, c68, c93, c139, c217, c218) =
                (m.i32(0), m.i32(1), m.i32(4), m.i32(68), m.i32(93), m.i32(139), m.i32(217), m.i32(218));
            let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_sgn_bit = m.i32(VIEW_SIGNED);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let dyn_off = m.call(entry, tid_fn, vec![c93, c0]);
            let h_buf = m.call(entry, create_heap, vec![c218, dyn_off, f_bool, f_bool]);
            let cond = m.cmp(entry, pred::NE, dyn_off, c0);
            m.terminate(entry, Term::CondBr(cond, left, right));
            let iu = m.undef(i32t);

            let emit_branch = |m: &mut Module, head: usize, idx: V| -> (usize, V) {
                let r = m.call(head, raw_load, vec![c139, h_srv, dyn_off, iu, b1, c4]);
                let f = m.extract(head, r, 0);
                let w = m.cast(head, Cast::Bitcast, f, i32t);
                let ms = m.bin(head, Bin::And, w, c_sgn_bit);
                let is_signed = m.cmp(head, pred::NE, ms, c0);
                let (uint_bb, sint_bb, join) = (m.new_block(), m.new_block(), m.new_block());
                m.terminate(head, Term::CondBr(is_signed, sint_bb, uint_bb));
                let ru = m.call(uint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xu = m.extract(uint_bb, ru, 0);
                m.terminate(uint_bb, Term::Br(join));
                let rs = m.call(sint_bb, buf_load_i, vec![c68, h_buf, idx, iu]);
                let xs = m.extract(sint_bb, rs, 0);
                m.terminate(sint_bb, Term::Br(join));
                let phi = m.phi(join, i32t);
                m.set_phi(phi, vec![(xu, uint_bb), (xs, sint_bb)]);
                (join, phi)
            };

            let (jl, pl) = emit_branch(&mut m, left, c0);
            m.terminate(jl, Term::Br(exit));
            let (jr, pr) = emit_branch(&mut m, right, c1);
            m.terminate(jr, Term::Br(exit));
            let res = m.phi(exit, i32t);
            m.set_phi(res, vec![(pl, jl), (pr, jr)]);
            m.call(exit, sink_fn, vec![c0, res]);
            m.terminate(exit, Term::Ret);

            assert_valid_ssa(&m);
            with_v2(true, || m.optimise(TYPED_BUF_CSE | super::super::DEAD));
            assert_valid_ssa(&m);
            assert!(
                !m.blocks[entry].body.iter().any(|&i| m.reads_slot_strides(i)),
                "unclamped dynamic VM_SRV_255 load MUST NOT speculatively hoist to LCA"
            );
            assert!(
                m.blocks[left].body.iter().any(|&i| m.reads_slot_strides(i))
                    && m.blocks[right].body.iter().any(|&i| m.reads_slot_strides(i)),
                "both branches must keep their own unclamped dynamic VM_SRV_255 loads"
            );
            m.write();
        }
    }

    #[test]
    fn v2_sequential_loops_hoist_single_srv255_load_before_first_loop() {
        // Two sequential loops `L1 -> L2` accessing the same invariant slot:
        // (a) both 2-way: Phase 0 hoists `L1`'s load to `entry` and Phase A1 reuses it;
        // (b) `L1` 2-way + `L2` 3-way (`needs_int = true`): Phase A1 must emit a load with
        //     `is_int`, and the loop-containment walk must lift `lca` from `H1` to `entry`
        //     (depth 0) instead of sinking a new load back into `H1`!
        for l2_three_way in [false, true] {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let res_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
                let fty = m.func_ty(ret, params);
                m.function(name, fty, attr, false)
            };
            let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
            let create_heap = decl(&mut m, "dx.op.createHandleFromHeap", Some(Attr::ReadNone), handle, vec![i32t, i32t, i1, i1]);
            let umin_fn = decl(&mut m, "dx.op.binary.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t, i32t]);
            let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let buf_load_f = decl(&mut m, "dx.op.bufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t]);
            let buf_load_i = decl(&mut m, "dx.op.bufferLoad.i32", Some(Attr::ReadOnly), res_i, vec![i32t, handle, i32t, i32t]);
            let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
            let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

            let entry = m.new_block();
            let h1 = m.new_block();
            let b1 = m.new_block();
            let u1 = m.new_block();
            let s1 = m.new_block();
            let j1 = m.new_block();
            let mid = m.new_block();
            let h2 = m.new_block();
            let b2 = m.new_block();
            let u2 = m.new_block();
            let s2 = m.new_block();
            let j2 = m.new_block();
            let exit = m.new_block();

            let (c0, c1, c2, c4, c10, c40, c68, c93, c139, c217, c218) = (
                m.i32(0), m.i32(1), m.i32(2), m.i32(4), m.i32(10), m.i32(40), m.i32(68), m.i32(93),
                m.i32(139), m.i32(217), m.i32(218),
            );
            let (b0, b1_i8, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
            let c_strides = m.i32(u32::from(SLOT_STRIDES));
            let c_space = m.i32(ROOT_CBV_SPACE);
            let c_last = m.i32(crate::emit::SLOT_STRIDES_COUNT - 1);
            let c_int_bit = m.i32(VIEW_INTEGER);
            let c_sgn_bit = m.i32(VIEW_SIGNED);
            let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
            let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);
            let slot = m.call(entry, tid_fn, vec![c93, c0]);
            let h_buf = m.call(entry, create_heap, vec![c218, slot, f_bool, f_bool]);
            m.terminate(entry, Term::Br(h1));
            let iu = m.undef(i32t);

            // Loop 1: h1 -> (iv1 < 10 ? b1 : mid); b1 has 2-way diamond -> j1 -> h1
            let iv1 = m.phi(h1, i32t);
            let acc1 = m.phi(h1, i32t);
            let cond1 = m.cmp(h1, pred::IULT, iv1, c10);
            m.terminate(h1, Term::CondBr(cond1, b1, mid));
            let cl1 = m.call(b1, umin_fn, vec![c40, slot, c_last]);
            let off1 = m.bin(b1, Bin::Shl, cl1, c2);
            let r1 = m.call(b1, raw_load, vec![c139, h_srv, off1, iu, b1_i8, c4]);
            let f1 = m.extract(b1, r1, 0);
            let w1 = m.cast(b1, Cast::Bitcast, f1, i32t);
            let m1 = m.bin(b1, Bin::And, w1, c_sgn_bit);
            let sgn1 = m.cmp(b1, pred::NE, m1, c0);
            m.terminate(b1, Term::CondBr(sgn1, s1, u1));
            let ru1 = m.call(u1, buf_load_i, vec![c68, h_buf, iv1, iu]);
            let xu1 = m.extract(u1, ru1, 0);
            m.terminate(u1, Term::Br(j1));
            let rs1 = m.call(s1, buf_load_i, vec![c68, h_buf, iv1, iu]);
            let xs1 = m.extract(s1, rs1, 0);
            m.terminate(s1, Term::Br(j1));
            let v1 = m.phi(j1, i32t);
            m.set_phi(v1, vec![(xu1, u1), (xs1, s1)]);
            let n_acc1 = m.bin(j1, Bin::Add, acc1, v1);
            let n_iv1 = m.bin(j1, Bin::Add, iv1, c1);
            m.terminate(j1, Term::Br(h1));
            m.set_phi(iv1, vec![(c0, entry), (n_iv1, j1)]);
            m.set_phi(acc1, vec![(c0, entry), (n_acc1, j1)]);

            // Mid -> Loop 2: h2 -> (iv2 < 10 ? b2 : exit); b2 has 2-way or 3-way diamond -> j2 -> h2
            m.terminate(mid, Term::Br(h2));
            let iv2 = m.phi(h2, i32t);
            let acc2 = m.phi(h2, i32t);
            let cond2 = m.cmp(h2, pred::IULT, iv2, c10);
            m.terminate(h2, Term::CondBr(cond2, b2, exit));
            let cl2 = m.call(b2, umin_fn, vec![c40, slot, c_last]);
            let off2 = m.bin(b2, Bin::Shl, cl2, c2);
            let r2 = m.call(b2, raw_load, vec![c139, h_srv, off2, iu, b1_i8, c4]);
            let f2 = m.extract(b2, r2, 0);
            let w2 = m.cast(b2, Cast::Bitcast, f2, i32t);
            let m2 = m.bin(b2, Bin::And, w2, c_sgn_bit);
            let sgn2 = m.cmp(b2, pred::NE, m2, c0);
            let v2 = m.phi(j2, i32t);
            if l2_three_way {
                let int2 = m.new_block();
                let flt2 = m.new_block();
                let mi2 = m.bin(b2, Bin::And, w2, c_int_bit);
                let is_int2 = m.cmp(b2, pred::NE, mi2, c0);
                m.terminate(b2, Term::CondBr(is_int2, int2, flt2));
                m.terminate(int2, Term::CondBr(sgn2, s2, u2));
                let rf2 = m.call(flt2, buf_load_f, vec![c68, h_buf, iv2, iu]);
                let xf2 = m.extract(flt2, rf2, 0);
                let xf2_i = m.cast(flt2, Cast::Bitcast, xf2, i32t);
                m.terminate(flt2, Term::Br(j2));
                let ru2 = m.call(u2, buf_load_i, vec![c68, h_buf, iv2, iu]);
                let xu2 = m.extract(u2, ru2, 0);
                m.terminate(u2, Term::Br(j2));
                let rs2 = m.call(s2, buf_load_i, vec![c68, h_buf, iv2, iu]);
                let xs2 = m.extract(s2, rs2, 0);
                m.terminate(s2, Term::Br(j2));
                m.set_phi(v2, vec![(xf2_i, flt2), (xu2, u2), (xs2, s2)]);
            } else {
                m.terminate(b2, Term::CondBr(sgn2, s2, u2));
                let ru2 = m.call(u2, buf_load_i, vec![c68, h_buf, iv2, iu]);
                let xu2 = m.extract(u2, ru2, 0);
                m.terminate(u2, Term::Br(j2));
                let rs2 = m.call(s2, buf_load_i, vec![c68, h_buf, iv2, iu]);
                let xs2 = m.extract(s2, rs2, 0);
                m.terminate(s2, Term::Br(j2));
                m.set_phi(v2, vec![(xu2, u2), (xs2, s2)]);
            }
            let n_acc2 = m.bin(j2, Bin::Add, acc2, v2);
            let n_iv2 = m.bin(j2, Bin::Add, iv2, c1);
            m.terminate(j2, Term::Br(h2));
            m.set_phi(iv2, vec![(c0, mid), (n_iv2, j2)]);
            m.set_phi(acc2, vec![(acc1, mid), (n_acc2, j2)]);

            m.call(exit, sink_fn, vec![c0, acc2]);
            m.terminate(exit, Term::Ret);

            assert_valid_ssa(&m);
            with_v2(true, || m.optimise(TYPED_BUF_CSE | super::super::DEAD));
            assert_valid_ssa(&m);

            let reached = m.reached();
            let total_srv255: usize = m
                .blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter().copied())
                .filter(|&i| m.reads_slot_strides(i))
                .count();
            assert_eq!(
                total_srv255, 1,
                "L1 -> L2 (l2_three_way={l2_three_way}) must collapse to a single VM_SRV_255 load"
            );
            assert!(
                m.blocks[entry].body.iter().any(|&i| m.reads_slot_strides(i)),
                "single VM_SRV_255 load must live in entry (depth 0 before L1, l2_three_way={l2_three_way})"
            );
            assert!(
                !m.blocks[h1].body.iter().any(|&i| m.reads_slot_strides(i)),
                "Phase A1 must NOT sink a VM_SRV_255 load into L1 header h1 (l2_three_way={l2_three_way})"
            );
            m.write();
        }
    }

    #[test]
    fn v2_high_pressure_loop_hoists_four_complete_class_chains() {
        // Under high register pressure (`max_live > remat::GATE`), a loop with 4 distinct
        // invariant `VM_SRV_255` loads must hoist ALL 4 complete chains
        // (`rawBufferLoad`, `extract`, `bitcast`, `and`, `cmp`) out of the loop, leaving
        // ZERO orphaned `extract`/`bitcast`/`and`/`cmp` for those 4 loads inside the loop.
        let mut m = Module::default();
        let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let decl = |m: &mut Module, name: &str, attr: Option<Attr>, ret, params| {
            let fty = m.func_ty(ret, params);
            m.function(name, fty, attr, false)
        };
        let create_bind = decl(&mut m, "dx.op.createHandleFromBinding", Some(Attr::ReadNone), handle, vec![i32t, bind, i32t, i1]);
        let raw_load = decl(&mut m, "dx.op.rawBufferLoad.f32", Some(Attr::ReadOnly), res_f, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let tid_fn = decl(&mut m, "dx.op.threadId.i32", Some(Attr::ReadNone), i32t, vec![i32t, i32t]);
        let sink_fn = decl(&mut m, "dx.op.storeOutput.i32", Some(Attr::NoUnwind), void, vec![i32t, i32t]);

        let entry = m.new_block();
        let header = m.new_block();
        let exit = m.new_block();
        let (c0, c1, c4, c10, c93, c139, c217) =
            (m.i32(0), m.i32(1), m.i32(4), m.i32(10), m.i32(93), m.i32(139), m.i32(217));
        let (b0, b1, f_bool) = (m.i8(0), m.i8(1), m.bool(false));
        let c_strides = m.i32(u32::from(SLOT_STRIDES));
        let c_space = m.i32(ROOT_CBV_SPACE);
        let c_sgn_bit = m.i32(VIEW_SIGNED);
        let bind_c = m.aggregate(bind, &[c_strides, c_strides, c_space, b0]);
        let h_srv = m.call(entry, create_bind, vec![c217, bind_c, c_strides, f_bool]);

        // Create > remat::GATE (112) live values across the loop to trigger `high_pressure`.
        let mut live_vals = Vec::with_capacity(120);
        for k in 0..120u32 {
            let ck = m.i32(k);
            live_vals.push(m.call(entry, tid_fn, vec![c93, ck]));
        }
        m.terminate(entry, Term::Br(header));

        let iv = m.phi(header, i32t);
        let acc_phi = m.phi(header, i32t);
        let mut acc = acc_phi;
        let iu = m.undef(i32t);
        let mut chain_insts = Vec::new();
        for k in 0..4u32 {
            let off = m.i32(k * 4);
            let r = m.call(header, raw_load, vec![c139, h_srv, off, iu, b1, c4]);
            let f = m.extract(header, r, 0);
            let w = m.cast(header, Cast::Bitcast, f, i32t);
            let ms = m.bin(header, Bin::And, w, c_sgn_bit);
            let is_signed = m.cmp(header, pred::NE, ms, c0);
            for v in [r, f, w, ms, is_signed] {
                if let V::Inst(id) = v {
                    chain_insts.push(id);
                }
            }
            let sel = m.select(header, is_signed, c1, c0);
            acc = m.bin(header, Bin::Add, acc, sel);
        }
        let next_iv = m.bin(header, Bin::Add, iv, c1);
        let cont = m.cmp(header, pred::IULT, next_iv, c10);
        m.terminate(header, Term::CondBr(cont, header, exit));
        m.set_phi(iv, vec![(c0, entry), (next_iv, header)]);
        m.set_phi(acc_phi, vec![(c0, entry), (acc, header)]);

        let mut total = acc;
        for lv in live_vals {
            total = m.bin(exit, Bin::Add, total, lv);
        }
        m.call(exit, sink_fn, vec![c0, total]);
        m.terminate(exit, Term::Ret);

        assert_valid_ssa(&m);
        assert!(
            m.try_max_live().is_some_and(|ml| ml > super::super::remat::GATE),
            "test fixture must exceed remat::GATE ({})",
            super::super::remat::GATE
        );
        with_v2(true, || m.optimise(TYPED_BUF_CSE));
        assert_valid_ssa(&m);
        for id in chain_insts {
            assert!(
                !m.blocks[header].body.contains(&id),
                "inst {id} of the 4 hoisted class chains must NOT be orphaned inside loop header"
            );
            assert!(
                m.blocks[entry].body.contains(&id),
                "inst {id} of the 4 hoisted class chains must be hoisted into entry preheader"
            );
        }
        m.write();
    }
}
