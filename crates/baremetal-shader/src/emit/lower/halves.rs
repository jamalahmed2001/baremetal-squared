//! Wave64 on a 32-lane host ([`Options::wave32_host`](crate::emit::Options)):
//! Apple's Metal Shader Converter takes `WaveSize(32)` only, and Apple GPUs
//! run 32-lane SIMD groups.
//!
//! One thread stays one console lane. A console wave of 64 lanes is two host
//! waves of the group (flat ids `64n..64n+31` and `64n+32..64n+63`), and a
//! thread's console lane is its group index modulo 64 (`console_flat`, which
//! also makes the host lane the console's). What stays inside 32 lanes is
//! the host's own: DPP rows and quads, `ds_swizzle` (its masks keep bit 5),
//! `ds_bpermute_b32`, `v_mbcnt`, `v_writelane`, and lane-bit tests of numeric masks.
//! In the per-lane fast path `v_readfirstlane` reads per half only a value the
//! same in every lane of the console wave ([`Lower::wave_uniform`]); any other
//! reads the first lane of the console's 64-lane EXEC across the halves, or is
//! refused (#5, [`Lower::split_first_lane`]).
//!
//! What reaches across halves uses group-shared memory between barriers:
//! masks read as data, named lane reads, and whole-wave reductions. In a
//! group of one console wave, console flow makes every thread follow the
//! wave-wide branch while EXEC guards vector effects. This permits exchanges
//! inside divergent console loops without placing a host barrier in divergent
//! host control flow. Multi-wave groups retain the uniform-site restriction unless
//! `predicate.rs` if-converts an acyclic program: all threads then visit every exchange,
//! while wave predicates guard resource accesses and EXEC additionally guards vector work.
//! First-lane reads in console flow and lockstep read the first set lane of
//! the complete EXEC mask. RDNA2 `ds_bpermute_b32` stays within its own half.
//!
//! The `xchg` array holds one dword per thread between two group barriers.
//! A ballot joins each half's 32 bits; a lane read loads the source lane's slot;
//! a reduction combines the half results; a prefix combines the lower half's
//! total with each upper lane's prefix.
//! Group barriers need every thread of the group. Such an operation is
//! therefore lowered only in a block each thread runs exactly once
//! ([`once_blocks`](super::once_blocks)), or, in a group that is one console
//! wave, in one reached by uniform (SCC) branches alone and outside any loop
//! ([`wave_blocks`](super::wave_blocks)): both halves then arrive together.
//! A block outside any loop that holds one of the title's own `s_barrier`s
//! counts too ([`barrier_blocks`](super::barrier_blocks)): the console's
//! barrier waits for every wave that has not ended, so the title brings every
//! live wave there together, and the host's group barrier for it already
//! relies on that (not past a branch on an SCC from a `v_readfirstlane`,
//! unless of an LDS word read alike in a barrier phase: `barrier_reads`).
//! An SCC computed from a `v_readfirstlane` is still counted as split here
//! (`split_scc`, which the per-half reads of mesh programs need): conservative
//! for compute, where the read is the console wave's. Elsewhere (in a branch of EXEC, a
//! per-lane loop) the translation is refused. Cost: two barriers and a
//! shared-memory round trip per such operation, 4 bytes per thread of
//! group-shared memory in all, and `WaveSize(32)` in place of 64.
//!
//! Lanes the group lacks (a group whose lanes are not a multiple of 64)
//! write no exchange slot: their ballot bits are 0, a missing upper half
//! adds nothing to a reduction, and a lane read of one gives 0.
//!
//! LDS shared by one console wave gets barriers between accesses in console
//! flow. The existing narrow-wave barrier analysis is retained elsewhere.

use super::{Lower, Why};
use crate::emit::bitcode::{Attr, Bin, V, pred};
use crate::emit::shader::flags;
use crate::emit::wave::Op;

impl Lower<'_> {
    /// Continuation and cancellation share one packed slot and one rendezvous.
    /// Bitwise OR preserves both votes independently; no extra shared storage.
    pub(super) fn group_vote(&mut self, at: usize, on: V, abort: Option<V>) -> (V, Option<V>) {
        let f = self.console_flat();
        let index = if self.communicating {
            let five = self.s.m.i32(5);
            self.s.m.bin(at, Bin::LShr, f, five)
        } else { f };
        let slot = self.xchg_slot(at, index);
        let mut x = self.s.m.cast(at, super::Cast::ZExt, on, self.s.t.i32);
        if let Some(abort) = abort {
            let bit = self.s.m.cast(at, super::Cast::ZExt, abort, self.s.t.i32);
            let one = self.s.m.i32(1);
            let bit = self.s.m.bin(at, Bin::Shl, bit, one);
            x = self.s.m.bin(at, Bin::Or, x, bit);
        }
        self.s.m.store(at, slot, x);
        self.xchg_barrier(at);
        let mut any = self.s.m.i32(0);
        let lanes = self.s.threads.unwrap().iter().product::<u32>();
        for lane in (0..lanes).step_by(32) {
            let lane = self.s.m.i32(if self.communicating { lane / 32 } else { lane });
            let p = self.xchg_slot(at, lane);
            let x = self.s.m.load(at, p);
            any = self.s.m.bin(at, Bin::Or, any, x);
        }
        self.xchg_barrier(at);
        let z = self.s.m.i32(0);
        if abort.is_none() { return (self.s.m.cmp(at, pred::NE, any, z), None); }
        let (one, two) = (self.s.m.i32(1), self.s.m.i32(2));
        let active = self.s.m.bin(at, Bin::And, any, one);
        let aborted = self.s.m.bin(at, Bin::And, any, two);
        (self.s.m.cmp(at, pred::NE, active, z), Some(self.s.m.cmp(at, pred::NE, aborted, z)))
    }

    /// A group barrier with a shared-memory fence in DXIL block `at`.
    fn xchg_barrier(&mut self, at: usize) {
        let mode = self.s.m.i32(1 | 8);
        let void = self.s.t.void;
        self.s
            .op(at, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Whether every thread of the group (both halves of a console wave)
    /// reaches IR block `ir` together.
    fn exchange_site(&self, ir: usize) -> Result<(), Why> {
        // Both wave-wide forms bring every thread to each exchange.
        if self.console_cf || self.once[ir] || self.x.st.lockstep {
            return Ok(());
        }
        Err(super::DIVERGENT_EXCHANGE)
    }

    /// The group-shared slot `index`.
    fn xchg_slot(&mut self, at: usize, index: V) -> V {
        let g = self.s.xchg();
        self.s.m.element(at, g, index)
    }

    /// Whether exchange slot `index`, which holds lanes `index << shift` on, is a thread's, where
    /// the group's lanes are not a multiple of 64 (its last console wave lacks lanes, or a whole
    /// host wave, and no thread writes their slots). `None`: every slot is a thread's.
    fn xchg_written(&mut self, at: usize, index: V, shift: u32) -> Option<V> {
        let lanes: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        if lanes.is_multiple_of(64) {
            return None;
        }
        let k = self.s.m.i32(shift);
        let first = self.s.m.bin(at, Bin::Shl, index, k);
        let n = self.s.m.i32(lanes);
        Some(self.s.m.cmp(at, pred::IULT, first, n))
    }

    /// The low and high words of the current host wave's active ballot.
    pub(super) fn host_ballot(&mut self, at: usize, on: V) -> (V, V) {
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self
            .s
            .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
        self.s.flags |= flags::WAVE_OPS;
        (
            self.s.m.extract(at, ballot, 0),
            self.s.m.extract(at, ballot, 1),
        )
    }

    /// Evaluate the already-proved mask BDD on pairs of scalar words. Only a
    /// new vector predicate or a loop mask phi needs a ballot; save/restore,
    /// intersections and uniform conditions reuse those words. Ballots live
    /// at their atom's definition, so cached values dominate every use.
    pub(super) fn wide_mask(&mut self, mask: super::Bool, at: usize, ir: usize) -> Result<(V, V), Why> {
        use crate::structure::{Atom, Bool};
        if let Some(&words) = self.numeric_masks.get(&(at, mask)) { return Ok(words); }
        let zero = self.s.m.i32(0);
        let ones = self.s.m.i32(u32::MAX);
        if mask == Bool::FALSE { return Ok((zero, zero)); }
        if mask == Bool::TRUE {
            let lanes = self.s.threads.unwrap().iter().product::<u32>();
            if lanes.is_multiple_of(64) { return Ok((ones, ones)); }
            let f = self.console_flat();
            let last = self.s.m.i32(lanes / 64 * 64);
            let partial = self.s.m.cmp(at, pred::IUGE, f, last);
            let count = lanes % 64;
            let low = self.s.m.i32(u32::MAX >> (32 - count.min(32)));
            let high = self.s.m.i32(if count > 32 { u32::MAX >> (64 - count) } else { 0 });
            return Ok((self.s.m.select(at, partial, low, ones), self.s.m.select(at, partial, high, ones)));
        }
        let (atom, lo, hi) = self.x.st.bools.node(mask).expect("nonconstant mask");
        let a = match atom {
            Atom::Uniform(_) => {
                let bit = self.atom(atom, at)?;
                let word = self.s.m.select(at, bit, ones, zero);
                (word, word)
            }
            Atom::Constant(bits) => (self.s.m.i32(bits as u32), self.s.m.i32((bits >> 32) as u32)),
            _ => match self.atom_ballots.get(&atom).copied() {
                Some(words) => words,
                None if matches!(atom, Atom::Phi(_)) => {
                    let Atom::Phi(v) = atom else { unreachable!() };
                    let &(b, i) = self.phi_at.get(&v).ok_or("a mask atom without a phi")?;
                    let head = self.block[b].ok_or("an unreachable mask atom")?;
                    let words = (self.s.m.phi(head, self.s.t.i32), self.s.m.phi(head, self.s.t.i32));
                    self.atom_ballots.insert(atom, words);
                    self.pending_numeric_masks.push((words, b, i));
                    words
                }
                None => {
                    let (block, place) = match atom {
                        Atom::Phi(v) => {
                            let &(b, _) = self.phi_at.get(&v).ok_or("a mask atom without a phi")?;
                            (b, self.block[b].ok_or("an unreachable mask atom")?)
                        }
                        Atom::Lane(v) => match self.def_block.get(&v).copied() {
                            Some(b) if b == self.cur_ir => (b, self.cur),
                            Some(b) => (b, self.tail[b].ok_or("a mask atom after its use")?),
                            None => (0, self.s.entry),
                        },
                        // Opaque numeric values and quad masks keep the existing
                        // materialization rules; no unproved numeric equivalence.
                        _ => (ir, at),
                    };
                    let bit = self.atom(atom, place)?;
                    let words = self.wide_ballot(place, block, bit)?;
                    if matches!(atom, Atom::Phi(_) | Atom::Lane(_)) {
                        self.atom_ballots.insert(atom, words);
                    }
                    words
                }
            },
        };
        let l = self.wide_mask(lo, at, ir)?;
        let h = self.wide_mask(hi, at, ir)?;
        let select = |m: &mut crate::emit::bitcode::Module, a, l, h| {
            let difference = m.bin(at, Bin::Xor, l, h);
            let picked = m.bin(at, Bin::And, a, difference);
            m.bin(at, Bin::Xor, l, picked)
        };
        let words = (select(&mut self.s.m, a.0, l.0, h.0), select(&mut self.s.m, a.1, l.1, h.1));
        self.numeric_masks.insert((at, mask), words);
        Ok(words)
    }

    /// A console PC chooses one predecessor for the entire console wave, so
    /// carry the two words through that same edge instead of re-balloting a
    /// per-lane phi on every loop visit. Mixed mask/data joins stay refused.
    pub(super) fn fill_numeric_masks(&mut self) -> Result<(), Why> {
        while let Some((words, b, i)) = self.pending_numeric_masks.pop() {
            let phi = &self.x.p.blocks[b].phis[i];
            let high = self.pair_high(phi.value)
                .and_then(|h| self.phi_at.get(&h))
                .map(|&(b, i)| &self.x.p.blocks[b].phis[i]);
            let mut incoming = [Vec::new(), Vec::new()];
            for (n, &q) in self.x.p.blocks[b].preds.iter().enumerate() {
                let Some(tail) = self.tail[q] else { continue };
                let mask = self.x.st.mask_bits(phi.args[n], high.map(|h| h.args[n]))
                    .ok_or("a register joining a lane mask and data, read as data")?;
                let at = self.edges.get(&(q, b)).copied().unwrap_or(tail);
                let here = (self.cur, self.cur_ir);
                // A new ballot of a lane value `q` defines is cached for every
                // later use, so it belongs to `q`'s own region and not to this
                // edge's: the schedule carries a value from its region's last
                // visit, and an edge the wave did not take holds a stale one.
                (self.cur, self.cur_ir) = (tail, q);
                let result = self.wide_mask(mask, at, q);
                (self.cur, self.cur_ir) = here;
                let (lo, hi) = result?;
                incoming[0].push((lo, at));
                incoming[1].push((hi, at));
            }
            let [lo, hi] = incoming;
            self.s.m.set_phi(words.0, lo);
            self.s.m.set_phi(words.1, hi);
        }
        Ok(())
    }

    /// The console's ballot of `on` in DXIL block `at` (IR block `ir`): the
    /// low and high dwords.
    pub(super) fn wide_ballot(&mut self, at: usize, ir: usize, on: V) -> Result<(V, V), Why> {
        if self.paired {
            // A host ballot holds one of each thread's two console lanes: the paired form takes
            // its masks through `paired_ballot`, with both.
            return Err("a ballot the paired form does not take");
        }
        let start = self.s.m.exchange_start(at);
        let (x, y) = self.host_ballot(at, on);
        if !self.halves {
            return Ok((x, y));
        }
        self.exchange_site(ir)?;
        let f = self.console_flat();
        let (five, six, one) = (self.s.m.i32(5), self.s.m.i32(6), self.s.m.i32(1));
        let mine = self.s.m.bin(at, Bin::LShr, f, five);
        let slot = self.xchg_slot(at, mine);
        self.s.m.store(at, slot, x);
        self.xchg_barrier(at);
        let pair = self.s.m.bin(at, Bin::LShr, f, six);
        let lo_at = self.s.m.bin(at, Bin::Shl, pair, one);
        let hi_at = self.s.m.bin(at, Bin::Add, lo_at, one);
        let (lo_p, hi_p) = (self.xchg_slot(at, lo_at), self.xchg_slot(at, hi_at));
        let (lo, hi) = (self.s.m.load(at, lo_p), self.s.m.load(at, hi_p));
        self.xchg_barrier(at);
        // A missing upper half has no lanes on.
        let hi = match self.xchg_written(at, hi_at, 5) {
            Some(there) => {
                let z = self.s.m.i32(0);
                self.s.m.select(at, there, hi, z)
            }
            None => hi,
        };
        if self.synchronized { self.s.m.exchange_end(at, start); }
        Ok((lo, hi))
    }

    /// `x` of the console wave's first lane that is `on`, in a wave64 mesh program (whose threads
    /// are console lanes, `lane_index_at`), at a block every thread runs once: each host wave
    /// finds its own first lane on and that lane's `x`; its lane 0 stores the value and its lane 1
    /// whether any lane was on, in their own slots; after a group barrier every thread takes the
    /// lower half's value if any of its lanes was on, else the upper half's. A wave with no lane on
    /// gives the upper half's (undefined on the console).
    pub(super) fn mesh_first_lane(&mut self, x: V, on: V) -> V {
        let at = self.cur;
        let f = self.mesh_thread();
        let (lo, _) = self.host_ballot(at, on);
        let i32t = self.s.t.i32;
        // First set bit (-1 for none); the host wave's own lanes, 32 of them.
        let first = self.s.op(at, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let k31 = self.s.m.i32(31);
        let src = self.s.m.bin(at, Bin::And, first, k31);
        let value = self.read_lane(x, src);
        let z = self.s.m.i32(0);
        let any = self.s.m.cmp(at, pred::NE, lo, z);
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let any = self.s.m.select(at, any, one, zero);
        // Host lane 0 stores the value, lane 1 the flag: each in its own slot.
        let host_lane = self.s.m.bin(at, Bin::And, f, k31);
        let is_flag = self.s.m.cmp(at, pred::EQ, host_lane, one);
        let mine = self.s.m.select(at, is_flag, any, value);
        let slot = self.xchg_slot(at, f);
        self.s.m.store(at, slot, mine);
        self.xchg_barrier(at);
        let k = self.s.m.i32(!63);
        let base = self.s.m.bin(at, Bin::And, f, k);
        let k32 = self.s.m.i32(32);
        let upper = self.s.m.bin(at, Bin::Add, base, k32);
        let base1 = self.s.m.bin(at, Bin::Add, base, one);
        let (lv, lf, uv) = (self.xchg_slot(at, base), self.xchg_slot(at, base1), self.xchg_slot(at, upper));
        let (lv, lf, uv) = (self.s.m.load(at, lv), self.s.m.load(at, lf), self.s.m.load(at, uv));
        self.xchg_barrier(at);
        self.s.flags |= flags::WAVE_OPS;
        let lower_on = self.s.m.cmp(at, pred::NE, lf, z);
        self.s.m.select(at, lower_on, lv, uv)
    }

    /// The bit each thread reads after lane-mask join `i` of IR block `b`, in a wave64 mesh
    /// program whose console waves skip a region as a whole ([`Self::mesh_wave_skip`], which
    /// says why each step is exact). On the console the register is the wave's: the region's
    /// value in every lane once one lane ran the region, and the data only where the whole
    /// wave skipped. So each thread stores, in its own slot, whether it ran the region (the
    /// edge it came by) and its bit of the region's mask; after a group barrier it ORs the 64
    /// slots of its console wave (threads `64w..64w+63`: a thread is a console lane,
    /// `lane_index_at`). A thread that skipped takes the region's bit if a thread of its wave
    /// ran the region, else its bit of the data. No host wave operation is used, so nothing
    /// depends on which threads share a host wave.
    /// Cost: two group barriers, one store and 64 loads a thread.
    // shortcut: 64 loads a thread; a two-level OR takes 16 with two more barriers, if a
    // profile ever shows these joins.
    pub(super) fn mesh_wave_join(&mut self, b: usize, i: usize) -> Result<V, Why> {
        use super::{HOST_LANES, Val};
        let p = self.x.p;
        let n = self.mesh_wave_skip(b, i).ok_or(HOST_LANES)?;
        let phi = &p.blocks[b].phis[i];
        let &(hb, hi) = self
            .pair_high(phi.value)
            .and_then(|h| self.phi_at.get(&h))
            .ok_or(HOST_LANES)?;
        let high = p.blocks[hb].phis[hi].args[n];
        let (Some(&Val::I32(lo)), Some(&Val::I32(hi))) =
            (self.vals.get(&phi.args[n]), self.vals.get(&high))
        else {
            return Err(HOST_LANES);
        };
        let mask = self.region_mask(phi.args[1 - n]).ok_or(HOST_LANES)?;
        // The exchange goes in the block the join's phis are in: every thread enters it, and
        // every read of the join comes after it.
        let at = self.block[b].ok_or("an unreachable join")?;
        // Whether the thread ran the region, and its bit of the region's mask if so: by the
        // edge it came by.
        let (mut ran, mut set) = (Vec::new(), Vec::new());
        for (k, &q) in p.blocks[b].preds.iter().enumerate() {
            let tail = self.tail[q].ok_or("a lane-mask join before one of its edges")?;
            let from = self.edges.get(&(q, b)).copied().unwrap_or(tail);
            ran.push((self.s.m.bool(k != n), from));
            let bit = if k == n {
                self.s.m.bool(false)
            } else {
                self.boolean(mask, from)?
            };
            set.push((bit, from));
        }
        let i1 = self.s.t.i1;
        let (ran_phi, set_phi) = (self.s.m.phi(at, i1), self.s.m.phi(at, i1));
        self.s.m.set_phi(ran_phi, ran);
        self.s.m.set_phi(set_phi, set);
        let (ran, set) = (ran_phi, set_phi);
        let threads: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        if self.s.xchg_dwords == 0 {
            self.s.xchg_dwords = threads.next_multiple_of(64);
        }
        let i32t = self.s.t.i32;
        let (z, one, two) = (self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(2));
        let f = self.mesh_thread();
        let ran32 = self.s.m.cast(at, super::Cast::ZExt, ran, i32t);
        let set32 = self.s.m.cast(at, super::Cast::ZExt, set, i32t);
        let set32 = self.s.m.bin(at, Bin::Shl, set32, one);
        let mine = self.s.m.bin(at, Bin::Or, ran32, set32);
        let slot = self.xchg_slot(at, f);
        self.s.m.store(at, slot, mine);
        self.xchg_barrier(at);
        let k = self.s.m.i32(!63);
        let base = self.s.m.bin(at, Bin::And, f, k);
        let mut wave = z;
        for lane in 0..64 {
            let k = self.s.m.i32(lane);
            let index = self.s.m.bin(at, Bin::Add, base, k);
            let slot = self.xchg_slot(at, index);
            let mut word = self.s.m.load(at, slot);
            // A lane the group lacks wrote no slot.
            if let Some(there) = self.xchg_written(at, index, 0) {
                word = self.s.m.select(at, there, word, z);
            }
            wave = self.s.m.bin(at, Bin::Or, wave, word);
        }
        self.xchg_barrier(at);
        let any = self.s.m.bin(at, Bin::And, wave, one);
        let any = self.s.m.cmp(at, pred::NE, any, z);
        let bit = self.s.m.bin(at, Bin::And, wave, two);
        let bit = self.s.m.cmp(at, pred::NE, bit, z);
        let data = self.lane_bit(at, lo, Some(hi));
        let skipped = self.s.m.select(at, any, bit, data);
        Ok(self.s.m.select(at, ran, set, skipped))
    }

    /// `x` of console lane `lane` (the low six bits count).
    pub(super) fn wide_read_lane(&mut self, x: V, lane: V) -> Result<V, Why> {
        if self.paired {
            // The paired form reads lanes through `paired_cross`, with both lanes' values.
            return Err("a lane read the paired form does not take");
        }
        if !self.host32 {
            return Ok(self.read_lane(x, lane));
        }
        let c = self.cur;
        let (k31, k32, z) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(0));
        if !self.halves {
            // A group of 32 lanes or fewer: no thread holds a lane above 31.
            self.s.flags |= flags::WAVE_OPS;
            let low = self.s.m.bin(c, Bin::And, lane, k31);
            let r = self.read_lane(x, low);
            let there = self.s.m.cmp(c, pred::IULT, lane, k32);
            return Ok(self.s.m.select(c, there, r, z));
        }
        self.exchange_site(self.cur_ir)?;
        self.s.flags |= flags::WAVE_OPS;
        let start = self.s.m.exchange_start(c);
        let f = self.console_flat();
        // One slot per host half: every thread of it stores the same value.
        let (slot_index, value) = if self.communicating {
            let five = self.s.m.i32(5);
            let low = self.s.m.bin(c, Bin::And, lane, k31);
            let value = self.read_lane(x, low);
            (self.s.m.bin(c, Bin::LShr, f, five), value)
        } else { (f, x) };
        let slot = self.xchg_slot(c, slot_index);
        self.s.m.store(c, slot, value);
        self.xchg_barrier(c);
        let (k63, not63) = (self.s.m.i32(63), self.s.m.i32(!63));
        let wave = self.s.m.bin(c, Bin::And, f, not63);
        let lane = self.s.m.bin(c, Bin::And, lane, k63);
        let src = self.s.m.bin(c, Bin::Or, wave, lane);
        let index = if self.communicating {
            let five = self.s.m.i32(5);
            self.s.m.bin(c, Bin::LShr, src, five)
        } else { src };
        let p = self.xchg_slot(c, index);
        let r = self.s.m.load(c, p);
        self.xchg_barrier(c);
        // Guess: a lane the group lacks reads as 0 (the console reads whatever its VGPR holds).
        let result = match self.xchg_written(c, src, 0) {
            Some(there) => self.s.m.select(c, there, r, z),
            None => r,
        };
        if self.synchronized { self.s.m.exchange_end(c, start); }
        Ok(result)
    }

    /// `v_readfirstlane_b32` outside console flow and lockstep (#5). The console reads the first
    /// lane of its EXEC, and every lane sees that value; `waveReadLaneFirst` reads the first
    /// host thread running, in each host wave: its own half of a console wave split into two,
    /// and a thread outside EXEC where EXEC was narrowed with no branch around (`narrowed`, the
    /// instruction's guard).
    ///
    /// - A value the same in every host thread of the console wave ([`Self::wave_uniform`]) is
    ///   read as before (`None`): each host wave's first thread holds it.
    /// - In a console wave of one host wave (32 lanes or fewer), under a narrowed EXEC: the lane
    ///   is the lowest bit of EXEC, read in the host wave ([`Self::wide_read_lane`]).
    /// - Otherwise, where both halves arrive together ([`Self::exchange_site`]), the lane is the
    ///   lowest bit of EXEC as `inst` reads it, read across the halves ([`Self::wide_read_lane`]).
    /// - Otherwise the program is refused as any exchange in divergent code; a group of one
    ///   console wave is then retried with console flow, and an acyclic group of several with
    ///   predication, which read it exactly.
    pub(super) fn split_first_lane(&mut self, inst: &crate::ir::Inst, a: V, narrowed: bool) -> Result<Option<V>, Why> {
        use crate::gfx10::{Fields, Operand};
        use crate::ir::Reg;
        // The paired form reads lanes its own way (`paired_cross`).
        if self.paired {
            return Ok(None);
        }
        let lanes = self.s.threads.map_or(0, |t| t.iter().product::<u32>());
        let split = self.host32 && lanes > 32;
        if !split && !narrowed {
            return Ok(None);
        }
        let source = match &inst.fields {
            Fields::Valu(f) => match f.src.first() {
                Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).map(|v| (Reg::V(reg), v)),
                Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)).map(|v| (Reg::S(code), v)),
                // A constant is the same in every lane.
                Some(Operand::Const(_) | Operand::Literal(_)) => return Ok(None),
                _ => None,
            },
            _ => None,
        };
        if let Some((reg, v)) = source
            && self.wave_uniform(reg, v)
        {
            return Ok(None);
        }
        // A VGPR with one value in every active lane under the same EXEC needs no exchange.
        if self.x.st.guards[self.cur_ir][self.here].is_none() {
            if let Some((Reg::V(_), src_v)) = source {
                let rfl_exec = inst.read(Reg::S(crate::ir::EXEC));
                if self.one_value_vgpr(src_v, rfl_exec) {
                    return Ok(None);
                }
            }
        }
        if !split {
            let lane = self.lockstep_first_lane(inst)?;
            return Ok(Some(self.wide_read_lane(a, lane)?));
        }
        if !self.halves {
            // Lowered again with the console's lanes, which turn the halves on.
            return Err(super::FIRST_LANE_ACROSS_HALVES);
        }
        // Refused as any exchange in divergent code ([`super::DIVERGENT_EXCHANGE`]), so a
        // program the predication or console flow takes is retried there.
        self.exchange_site(self.cur_ir)?;
        let lane = self.lockstep_first_lane(inst)?;
        Ok(Some(self.wide_read_lane(a, lane)?))
    }

    /// Whether VGPR `v` has one value in every lane active under `exec` (no mode-setting, plain VALU only).
    fn one_value_vgpr(&self, v: crate::ir::Value, exec: Option<crate::ir::Value>) -> bool {
        use crate::gfx10::Fields;
        if self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let n = i.name();
            n.starts_with("s_setreg")
                || n.starts_with("s_round_mode")
                || n.starts_with("s_denorm_mode")
        }) {
            return false;
        }
        self.one_value_inner(crate::ir::Reg::V(0), v, exec, &mut std::collections::HashSet::new(), 0)
    }

    fn one_value_inner(
        &self,
        reg: crate::ir::Reg,
        v: crate::ir::Value,
        exec: Option<crate::ir::Value>,
        seen: &mut std::collections::HashSet<crate::ir::Value>,
        depth: u32,
    ) -> bool {
        use crate::gfx10::Fields;
        use crate::ir::{EXEC, Reg, VCC};
        if depth > 48 || !seen.insert(v) {
            return depth <= 48;
        }
        if !self.def_block.contains_key(&v) {
            return matches!(reg, Reg::S(_));
        }
        if let Some(inst) = self.def_inst(v) {
            match &inst.fields {
                Fields::Valu(f) => {
                    if exec.is_some() && inst.read(Reg::S(EXEC)) != exec {
                        return false;
                    }
                    let n = inst.name();
                    if f.dpp.is_some()
                        || n.starts_with("v_mbcnt")
                        || n.starts_with("v_cmp")
                        || n.starts_with("v_readlane")
                        || n.starts_with("v_writelane")
                        || n.starts_with("v_permlane")
                        || n.starts_with("v_interp")
                    {
                        return false;
                    }
                    inst.reads.iter().all(|&(r, rv)| {
                        if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                            return true;
                        }
                        if matches!(r, Reg::S(c) if c == VCC || c == VCC + 1) {
                            return false;
                        }
                        self.one_value_inner(r, rv, exec, seen, depth + 1)
                    })
                }
                Fields::Smem { .. } => {
                    let Some(&b) = self.def_block.get(&v) else { return false };
                    b == 0
                        && inst
                            .reads
                            .iter()
                            .all(|&(r, rv)| self.one_value_inner(r, rv, exec, seen, depth + 1))
                }
                Fields::Sop { .. } => inst
                    .reads
                    .iter()
                    .all(|&(r, rv)| self.one_value_inner(r, rv, exec, seen, depth + 1)),
                _ => false,
            }
        } else {
            let Some(&b) = self.def_block.get(&v) else { return false };
            let Some(phi) = self.x.p.blocks[b].phis.iter().find(|ph| ph.value == v) else {
                return false;
            };
            phi.args
                .iter()
                .all(|&a| self.one_value_inner(phi.reg, a, exec, seen, depth + 1))
        }
    }

    /// Whether `v`, what `reg` holds where the block being lowered reads it, is provably the same
    /// in every host thread running there, in both halves of the console wave: then each half's
    /// first thread holds the console's first lane's value, whichever lanes EXEC holds.
    /// Conservative: what it cannot show is not uniform. Uniform are constants; program inputs
    /// in SGPRs (user data); scalar instructions of uniform values; first-lane reads (the
    /// console wave's, or refused), a waterfall loop's aside; values an earlier whole-wave
    /// section left the same in every lane; scalar joins of uniform values where every lane
    /// takes the wave's edge ([`Self::uniform_join`]); and VALU instructions of uniform values
    /// written in every host thread that ran them (no guard), with no DPP and no lane mask read
    /// per lane. Nothing made in a loop the lanes leave at different passes is uniform after it.
    pub(super) fn wave_uniform(&self, reg: crate::ir::Reg, v: crate::ir::Value) -> bool {
        let mut seen = std::collections::HashSet::new();
        self.uniform_in(reg, v, &mut seen, 0)
    }

    fn uniform_in(
        &self,
        reg: crate::ir::Reg,
        v: crate::ir::Value,
        seen: &mut std::collections::HashSet<crate::ir::Value>,
        depth: u32,
    ) -> bool {
        use crate::gfx10::{Fields, Operand};
        use crate::ir::{EXEC, Reg, VCC};
        if depth > 48 {
            return false;
        }
        if !seen.insert(v) {
            // Only phis close a cycle, and each of their other arguments is checked.
            return true;
        }
        if self.section_uniform(v) {
            return true;
        }
        // Made in a loop the lanes leave at different passes, read after it: each lane holds
        // what its own last pass made there (a scalar too, per lane on the host).
        if let Some(&b) = self.def_block.get(&v)
            && self.lane_loops().iter().any(|body| body.contains(&b) && !body.contains(&self.cur_ir))
        {
            return false;
        }
        let mask = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1 || c == VCC || c == VCC + 1);
        if mask(reg) {
            // A lane mask read as a number: with the halves on, the console's 64 bits in both
            // (a ballot across the halves, or refused).
            return self.halves;
        }
        let p = self.x.p;
        let Some(inst) = self.def_inst(v) else {
            let Some(&b) = self.def_block.get(&v) else {
                // A program input: user data in SGPRs is the wave's; VGPR inputs are per lane.
                return matches!(reg, Reg::S(_));
            };
            let Some(phi) = p.blocks[b].phis.iter().find(|ph| ph.value == v) else {
                return false;
            };
            // A scalar join where every lane enters by the wave's edge holds that edge's value:
            // uniform when every edge brings a uniform value. A join some lanes enter by a
            // per-lane branch (an EXEC skip, a loop's per-lane exit) holds, in each lane, what
            // its own edge brought; like a vector join, uniform only when every edge brings the
            // same value.
            let args: Vec<_> = phi.args.iter().copied().filter(|&x| x != v).collect();
            let Some(&first) = args.first() else {
                return false;
            };
            if matches!(phi.reg, Reg::S(_)) && self.uniform_join(b, |_| true) {
                return args.iter().all(|&x| self.uniform_in(phi.reg, x, seen, depth + 1));
            }
            return args.iter().all(|&x| x == first) && self.uniform_in(phi.reg, first, seen, depth + 1);
        };
        let name = inst.name();
        // `vector`: a VALU instruction, which reads a lane mask per lane (a lane's own bit), so a
        // mask operand is not uniform there. Its EXEC is not an operand: it wrote every host
        // thread (below). Its read of its destination's old value is one only for instructions
        // that use it ([`Self::reads_own_dst`]): unguarded, no lane keeps that value.
        let dst = match &inst.fields {
            Fields::Valu(f) => match f.dst {
                Some(Operand::Vector { reg, dwords }) => Some((reg, dwords.max(1))),
                _ => None,
            },
            _ => None,
        };
        let own = Self::reads_own_dst(inst);
        let old = |r: Reg| {
            !own && matches!((r, dst), (Reg::V(x), Some((d, n))) if x >= d && x < d.saturating_add(n))
        };
        let reads_ok = |l: &Self, seen: &mut std::collections::HashSet<crate::ir::Value>, vector: bool| {
            inst.reads.iter().all(|&(r, x)| {
                if vector && (matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || old(r)) {
                    return true;
                }
                !(vector && mask(r)) && l.uniform_in(r, x, seen, depth + 1)
            })
        };
        match &inst.fields {
            // A first-lane read is the console wave's first lane (exact, or refused); a waterfall
            // loop's read is the lane's own.
            Fields::Valu(_) if name == "v_readfirstlane_b32" => {
                !inst.writes.iter().any(|w| self.waterfall_reads.contains(&w.1))
            }
            Fields::Valu(f) => {
                if f.dpp.is_some()
                    || name.starts_with("v_mbcnt")
                    || name.starts_with("v_cmp")
                    || name.starts_with("v_readlane")
                    || name.starts_with("v_writelane")
                    || name.starts_with("v_interp")
                    || f.src.iter().any(|o| matches!(o, Operand::Attr { .. }))
                {
                    return false;
                }
                // Written in every host thread that ran it, with no guard: a write under a
                // narrowed EXEC with no branch around it leaves the lanes outside the old value,
                // and the per-half read takes the first host thread, which can be one of those.
                if !self.whole_writes.contains(&v) {
                    return false;
                }
                reads_ok(self, seen, true)
            }
            // Scalar ALU and scalar loads of uniform operands.
            Fields::Sop { .. } | Fields::Smem { .. } => reads_ok(self, seen, false),
            _ => false,
        }
    }

    /// Whether VALU instruction `inst` uses its destination's old value as a source, beyond the
    /// lanes outside EXEC keeping it: accumulators, a swap, a lane write, a 16-bit result that
    /// keeps the other half, an SDWA or `op_sel` destination. Conservative: 16-bit and packed
    /// instructions all count.
    fn reads_own_dst(inst: &crate::ir::Inst) -> bool {
        use crate::gfx10::Fields;
        let Fields::Valu(f) = &inst.fields else { return true };
        let n = inst.name();
        f.sdwa.is_some()
            || f.opsel != 0
            || ["v_fmac", "v_mac", "v_dot", "v_swap", "v_movrel", "v_writelane", "v_permlane", "v_pk_", "v_fma_mix", "v_interp", "v_cvt_pk_"]
                .iter()
                .any(|p| n.starts_with(p))
            || ["_f16", "_u16", "_i16", "_b16"].iter().any(|e| n.ends_with(e))
            || Self::writes_single_half(n)
    }

    /// The console lane `v_readfirstlane_b32` reads in lockstep (`lockstep.rs`): the lowest bit of
    /// EXEC as `inst` reads it, as a number (0 when none is set, as the console reads lane 0:
    /// `FirstbitLo(0)` is all ones, which plus 32 would come out as lane 31).
    pub(super) fn lockstep_first_lane(&mut self, inst: &crate::ir::Inst) -> Result<V, Why> {
        use crate::ir::{EXEC, Reg};
        let c = self.cur;
        let word = |l: &mut Self, r: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(r)).ok_or("EXEC of a first lane read")?;
            let was = std::mem::replace(&mut l.mask_ok, true);
            let x = l.i32_of(v);
            l.mask_ok = was;
            x
        };
        // (A 32-lane program's EXEC is one dword.)
        let hi = if self.x.native.wave64 { word(self, EXEC + 1)? } else { self.s.m.i32(0) };
        let lo = word(self, EXEC)?;
        let i32t = self.s.t.i32;
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let (z, k32, k63) = (self.s.m.i32(0), self.s.m.i32(32), self.s.m.i32(63));
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        let none_hi = self.s.m.cmp(c, pred::EQ, hi, z);
        let fhi = self.s.m.select(c, none_hi, z, fhi);
        let low = self.s.m.cmp(c, pred::NE, lo, z);
        let r = self.s.m.select(c, low, flo, fhi);
        Ok(self.s.m.bin(c, Bin::And, r, k63))
    }

    /// Extend a host wave's result over the console's 64 lanes. A prefix
    /// also supplies its combining operation and the whole host wave's total.
    pub(super) fn halves_reduce(
        &mut self,
        op: Op,
        r: V,
        prefix: Option<(Bin, V)>,
    ) -> Result<V, Why> {
        let c = self.cur;
        self.exchange_site(self.cur_ir)?;
        let float = matches!(op, Op::AddF | Op::MulF | Op::MinF | Op::MaxF);
        let mine = prefix.map_or(r, |(_, total)| total);
        let bits = if float { self.as_int(mine) } else { mine };
        let f = self.console_flat();
        let (five, six, one) = (self.s.m.i32(5), self.s.m.i32(6), self.s.m.i32(1));
        let half = self.s.m.bin(c, Bin::LShr, f, five);
        let slot = self.xchg_slot(c, half);
        self.s.m.store(c, slot, bits);
        self.xchg_barrier(c);
        let pair = self.s.m.bin(c, Bin::LShr, f, six);
        let lo_at = self.s.m.bin(c, Bin::Shl, pair, one);
        let hi_at = self.s.m.bin(c, Bin::Add, lo_at, one);
        let (lo_p, hi_p) = (self.xchg_slot(c, lo_at), self.xchg_slot(c, hi_at));
        let (lo, hi) = (self.s.m.load(c, lo_p), self.s.m.load(c, hi_p));
        self.xchg_barrier(c);
        let (lo, hi) = if float {
            (self.as_float(lo), self.as_float(hi))
        } else {
            (lo, hi)
        };
        if let Some((bin, _)) = prefix {
            // The upper half's lanes also have every lane of the lower below.
            let upper = self.s.m.bin(c, Bin::And, half, one);
            let z = self.s.m.i32(0);
            let is_upper = self.s.m.cmp(c, pred::NE, upper, z);
            let combined = self.s.m.bin(c, bin, lo, r);
            return Ok(self.s.m.select(c, is_upper, combined, r));
        }
        let both = match op {
            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
            Op::MulU | Op::MulF => self.s.m.bin(c, Bin::Mul, lo, hi),
            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
            Op::MinF | Op::MaxF => self.max_min_flushed(op == Op::MaxF, lo, hi),
            Op::MinU | Op::MaxU | Op::MinI | Op::MaxI => {
                let p = match op {
                    Op::MinU => pred::IULT,
                    Op::MaxU => pred::IUGT,
                    Op::MinI => pred::SLT,
                    _ => pred::SGT,
                };
                let t = self.s.m.cmp(c, p, lo, hi);
                self.s.m.select(c, t, lo, hi)
            }
            Op::AddH => return Err("a 16-bit wave reduction across the host's waves"),
        };
        // A missing upper half adds nothing: the lower half's result alone.
        Ok(match self.xchg_written(c, hi_at, 5) {
            Some(there) => self.s.m.select(c, there, both, lo),
            None => both,
        })
    }

    /// `ds_append` / `ds_consume` across a console wave split into two 32-lane
    /// host waves: gathers the 64-lane active count via [`Self::wide_ballot`],
    /// has the console wave's first active lane atomically update `LDS[m0 + offset]`
    /// once and publish the old value through `xchg[wave]`, and returns `outside`
    /// for inactive lanes.
    pub(super) fn wide_append(
        &mut self,
        guard: Option<V>,
        m0: V,
        offset: u32,
        op: crate::emit::bitcode::Rmw,
        outside: V,
    ) -> Result<V, Why> {
        let on = guard.unwrap_or_else(|| self.s.m.bool(true));
        let (lo, hi) = self.wide_ballot(self.cur, self.cur_ir, on)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let nx = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[lo]);
        let ny = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[hi]);
        let n = self.s.m.bin(c, Bin::Add, nx, ny);
        let (z, k32, k63, six) = (
            self.s.m.i32(0),
            self.s.m.i32(32),
            self.s.m.i32(63),
            self.s.m.i32(6),
        );
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        let has_lo = self.s.m.cmp(c, pred::NE, lo, z);
        let lead_lane = self.s.m.select(c, has_lo, flo, fhi);
        let f = self.console_flat();
        let pair = self.s.m.bin(c, Bin::LShr, f, six);
        let my_lane = self.s.m.bin(c, Bin::And, f, k63);
        let has_any = self.s.m.cmp(c, pred::NE, n, z);
        let is_lead = self.s.m.cmp(c, pred::EQ, my_lane, lead_lane);
        let do_atomic = self.s.m.bin(c, Bin::And, has_any, is_lead);
        let o = self.s.m.i32(offset);
        let at = self.s.m.bin(c, Bin::Add, m0, o);

        let lead = self.begin_guarded(Some(do_atomic));
        let old = self.atomic_lds_counter(at, op, n);
        let bc = self.cur;
        let slot = self.xchg_slot(bc, pair);
        self.s.m.store(bc, slot, old);
        self.end_guarded(lead, &[]);

        let jc = self.cur;
        self.xchg_barrier(jc);
        let slot = self.xchg_slot(jc, pair);
        let r = self.s.m.load(jc, slot);
        self.xchg_barrier(jc);
        Ok(match guard {
            Some(g) => self.s.m.select(jc, g, r, outside),
            None => r,
        })
    }
}
