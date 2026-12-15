//! Which LDS bytes a store can touch before a particular group barrier. A loop's back
//! edge may be possible in the program but impossible in the phase of a read (#288).

use crate::gfx10::{Fields, Operand};
use crate::ir::{Phi, Program, Reg, Value};
use crate::native::ComputeIo;
use crate::structure::{Map, Structured};

pub(super) struct Prefix<'a> {
    p: &'a Program,
    st: &'a Structured,
    cs: &'a ComputeIo,
    defs: &'a Map<Value, (usize, usize)>,
    phis: Map<Value, (usize, &'a Phi)>,
    entry: Vec<u32>,
    exit: Vec<u32>,
    order: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Bounds(u32, u32);

impl Bounds {
    fn exact(x: u32) -> Self {
        Self(x, x)
    }

    fn single(self) -> Option<u32> {
        (self.0 == self.1).then_some(self.0)
    }

    fn add(self, rhs: Self) -> Option<Self> {
        Some(Self(self.0.checked_add(rhs.0)?, self.1.checked_add(rhs.1)?))
    }

    fn shl(self, k: u32) -> Option<Self> {
        let k = k & 31;
        (self.1 <= u32::MAX >> k).then(|| Self(self.0 << k, self.1 << k))
    }
}

impl<'a> Prefix<'a> {
    pub(super) fn new(
        p: &'a Program,
        st: &'a Structured,
        cs: &'a ComputeIo,
        defs: &'a Map<Value, (usize, usize)>,
    ) -> Self {
        // Shortest path from entry, counting title barriers. Paths need not be feasible:
        // extra edges can only lower the minimum and make the proof more conservative.
        let counts: Vec<_> = p
            .blocks
            .iter()
            .map(|b| b.insts.iter().filter(|i| i.name() == "s_barrier").count() as u32)
            .collect();
        let mut entry = vec![u32::MAX; p.blocks.len()];
        entry[0] = 0;
        let mut pending = vec![0];
        while let Some(b) = pending.pop() {
            let next = entry[b].saturating_add(counts[b]);
            for q in p.blocks[b].exit.successors() {
                if next < entry[q] {
                    entry[q] = next;
                    pending.push(q);
                }
            }
        }
        let exit = entry
            .iter()
            .zip(counts)
            .map(|(n, k)| n.saturating_add(k))
            .collect();
        let phis = p
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| block.phis.iter().map(move |phi| (phi.value, (b, phi))))
            .collect();
        let mut order = vec![usize::MAX; p.blocks.len()];
        for (i, b) in crate::ir::reverse_postorder(&p.blocks)
            .into_iter()
            .enumerate()
        {
            order[b] = i;
        }
        Self {
            p,
            st,
            cs,
            defs,
            phis,
            entry,
            exit,
            order,
        }
    }

    pub(super) fn misses(&self, b: usize, i: usize, phase: u32, word: u32) -> bool {
        let block = &self.p.blocks[b];
        let before = block.insts[..i]
            .iter()
            .filter(|i| i.name() == "s_barrier")
            .count() as u32;
        if self.entry[b].saturating_add(before) > phase {
            return true;
        }
        let inst = &block.insts[i];
        let Fields::Ds {
            addr: Some(Operand::Vector { reg, .. }),
            offset0,
            offset1,
            gds: false,
            ..
        } = inst.fields
        else {
            return false;
        };
        if !word.is_multiple_of(4) {
            return false;
        }
        let Some(v) = inst.read(Reg::V(reg)) else {
            return false;
        };
        // Cap expression and phi walks, including recurrences within one phase.
        let mut fuel = 128;
        let Some(Bounds(lo, hi)) = self.bounds(v, b, i, phase, &mut fuel) else {
            return false;
        };
        let misses = |offset: u32| {
            let end = u64::from(hi) + u64::from(offset) + 4;
            end <= 1 << 32
                && (end <= u64::from(word)
                    || u64::from(lo) + u64::from(offset) >= u64::from(word) + 4)
        };
        match inst.name() {
            "ds_write_b32" => misses(u32::from(offset0) | u32::from(offset1) << 8),
            "ds_write2st64_b32" => {
                misses(u32::from(offset0) * 256) && misses(u32::from(offset1) * 256)
            }
            _ => false,
        }
    }

    fn bounds(&self, v: Value, b: usize, i: usize, phase: u32, fuel: &mut u32) -> Option<Bounds> {
        *fuel = fuel.checked_sub(1)?;
        if let Some(&(Reg::V(k), _)) = self.p.inputs.iter().find(|x| x.1 == v) {
            if k >= self.cs.thread_id_vgprs() {
                return None;
            }
            return self
                .cs
                .threads
                .get(usize::from(k))?
                .checked_sub(1)
                .map(|hi| Bounds(0, hi));
        }
        if let Some(&(q, phi)) = self.phis.get(&v) {
            // A scalar is written for the whole wave. A vector join could also carry a
            // kept value from inactive lanes; leave it unknown.
            if !matches!(phi.reg, Reg::S(_)) {
                return None;
            }
            let mut bounds: Option<Bounds> = None;
            for (&pred, &arg) in self.p.blocks[q].preds.iter().zip(&phi.args) {
                if self.exit[pred] <= phase {
                    let next = self.bounds(arg, b, i, phase, fuel)?;
                    bounds =
                        Some(bounds.map_or(next, |r| Bounds(r.0.min(next.0), r.1.max(next.1))));
                }
            }
            return bounds;
        }
        let &(q, j) = self.defs.get(&v)?;
        let inst = &self.p.blocks[q].insts[j];
        let operand = |op: Operand, fuel: &mut u32| match op {
            Operand::Const(k) => crate::resource::inline(k).map(Bounds::exact),
            Operand::Literal(x) => Some(Bounds::exact(x)),
            Operand::Scalar { code, dwords: 1 } => {
                self.bounds(inst.read(Reg::S(code))?, q, j, phase, fuel)
            }
            Operand::Vector { reg, dwords: 1 } => {
                self.bounds(inst.read(Reg::V(reg))?, q, j, phase, fuel)
            }
            _ => None,
        };
        match &inst.fields {
            Fields::Sop {
                dst: Some(Operand::Scalar { code, dwords: 1 }),
                src,
                ..
            } if inst.writes.contains(&(Reg::S(*code), v)) => {
                let a = operand(*src.first()?, fuel)?.single()?;
                let mut rhs = || operand(*src.get(1)?, fuel)?.single();
                Some(Bounds::exact(match inst.name() {
                    "s_mov_b32" => a,
                    "s_lshr_b32" => a >> (rhs()? & 31),
                    "s_lshl_b32" => a << (rhs()? & 31),
                    "s_add_u32" | "s_add_i32" => a.wrapping_add(rhs()?),
                    "s_ff1_i32_b32" => {
                        if a == 0 {
                            u32::MAX
                        } else {
                            a.trailing_zeros()
                        }
                    }
                    _ => return None,
                }))
            }
            Fields::Valu(f)
                if f.abs == 0
                    && f.neg == 0
                    && f.omod == 0
                    && !f.clamp
                    && f.opsel == 0
                    && f.dpp.is_none()
                    && f.sdwa.is_none() =>
            {
                let guard = self.st.guards[q][j];
                // A guarded definition provides its new value only to a subset of lanes.
                // Compare EXEC in the same visit: in one block, or across its sole incoming
                // forward edge in this prefix. Across a back edge the same mask expression
                // could refer to a different iteration.
                if guard.is_some() {
                    let follows = if b == q {
                        j < i
                    } else {
                        self.p.blocks[b]
                            .preds
                            .iter()
                            .copied()
                            .filter(|&p| self.exit[p] <= phase)
                            .eq([q])
                            && self.order[q] < self.order[b]
                    };
                    let covered = self.st.execs[q][j]
                        .zip(self.st.execs[b][i])
                        .is_some_and(|(d, u)| !self.st.bools.meet(&[(d, false), (u, true)]));
                    if !follows || !covered {
                        return None;
                    }
                }
                let mut src = |k: usize| operand(*f.src.get(k)?, fuel);
                let a = src(0)?;
                match inst.name() {
                    "v_mov_b32" => Some(a),
                    "v_add_nc_u32" => a.add(src(1)?),
                    "v_sub_nc_u32" => {
                        let rhs = src(1)?;
                        Some(Bounds(a.0.checked_sub(rhs.1)?, a.1.checked_sub(rhs.0)?))
                    }
                    "v_and_b32" => Some(Bounds(0, a.1.min(src(1)?.1))),
                    "v_lshlrev_b32" => src(1)?.shl(a.single()?),
                    "v_lshrrev_b32" => {
                        let k = a.single()? & 31;
                        let x = src(1)?;
                        Some(Bounds(x.0 >> k, x.1 >> k))
                    }
                    "v_add_lshl_u32" => a.add(src(1)?)?.shl(src(2)?.single()?),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the last store in a synthetic program misses the word in phase zero.
    fn misses(words: &[u32], word: u32) -> bool {
        let code: Vec<_> = words
            .iter()
            .chain([&0xBF81_0000])
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let p = crate::ir::build(&code, true, 8).unwrap();
        let st = crate::structure::lockstep(&p).unwrap();
        let cs = ComputeIo {
            rsrc2: 1 << 15,
            threads: [128, 1, 1],
        };
        let mut defs = Map::default();
        let mut store = None;
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                defs.extend(inst.writes.iter().map(|w| (w.1, (b, i))));
                if inst.name().starts_with("ds_write") {
                    store = Some((b, i));
                }
            }
        }
        let (b, i) = store.unwrap();
        Prefix::new(&p, &st, &cs, &defs).misses(b, i, 0, word)
    }

    #[test]
    fn a_wrapping_store_or_either_word_of_a_strided_pair_may_hit_the_counter() {
        // v1 = -4, ds_write_b32 [v1 + 4]: the effective byte address wraps to 0.
        assert!(!misses(&[0x7E02_02C4, 0xD834_0004, 0x0000_0001], 0));
        // v1 = 0, ds_write2st64_b32 at offsets 1 and 3, in units of 64 dwords.
        let pair = [0x7E02_0280, 0xD83C_0301, 0x0000_0001];
        assert!(!misses(&pair, 256));
        assert!(misses(&pair, 512));
        assert!(!misses(&pair, 768));
    }

    #[test]
    fn a_guarded_address_only_bounds_the_lanes_that_wrote_it() {
        // v1 starts at 0; only threads below 40 set it to 8. With EXEC restored,
        // the other threads still write word 0.
        let mut w = vec![0x7E02_0280, 0x7DA8_00A8, 0x7E02_0288];
        let write = [0xD834_0000, 0x0000_0001];
        w.extend(write);
        assert!(misses(&w, 0));
        w.extend([0xBEFE_04C1]); // s_mov_b64 exec, -1
        w.extend(write);
        assert!(!misses(&w, 0));
    }

    #[test]
    fn a_store_in_the_next_block_can_use_an_address_under_a_wider_defining_mask() {
        // Branch on a user value after setting v1 only in threads below 40.
        // On the fall-through edge the store narrows EXEC further, to threads below 20.
        let mut w = [
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7DA8_00A8, // v_cmpx_gt_u32 40, v0
            0x7E02_0288, // v_mov_b32 v1, 8
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF84_0003, // s_cbranch_scc0 end
            0x7DA8_0094, // v_cmpx_gt_u32 20, v0
            0xD834_0000,
            0x0000_0001, // ds_write_b32 v1, v0
        ];
        assert!(misses(&w, 0));
        w[5] = 0xBEFE_04C1; // s_mov_b64 exec, -1: includes lanes still holding zero.
        assert!(!misses(&w, 0));
    }

    #[test]
    fn every_incoming_edge_reachable_in_the_read_phase_contributes_to_the_address() {
        // One path chooses byte 8. The other chooses byte 0 after crossing a barrier.
        // Only the former can reach the store in phase zero.
        let mut w = [
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF84_0002, // s_cbranch_scc0 other
            0xBE88_0388, // s_mov_b32 s8, 8
            0xBF82_0002, // s_branch join
            0xBF8A_0000, // other: s_barrier
            0xBE88_0380, // s_mov_b32 s8, 0
            0x7E02_0208, // join: v_mov_b32 v1, s8
            0xD834_0000,
            0x0000_0001, // ds_write_b32 v1, v0
        ];
        assert!(misses(&w, 0));
        w[4] = 0xBF80_0000; // s_nop 0: both predecessors can reach the store in phase zero.
        assert!(!misses(&w, 0));
    }
}
