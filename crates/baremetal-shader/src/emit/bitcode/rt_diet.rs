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

use std::collections::{HashMap, HashSet};

use super::{Bin, Cast, Module, Op, Ty, TypeDef, V, map_operands, pred};

/// How deep the walk from a `trunc` follows 64-bit operands.
const DEPTH: u32 = 24;

/// The two 32-bit halves of a 64-bit value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Half {
    Lo,
    Hi,
}

/// What [`Module::rt_diet`] did to a module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Diet {
    /// `trunc`s read from 32-bit halves.
    pub narrowed: u32,
    /// The rewrite was undone: `max_live` or the instruction count would have grown.
    pub reverted: bool,
}

/// The halves made so far, and where each new instruction goes: right after the 64-bit
/// instruction whose half it is, so it is defined wherever that one was.
struct Halves {
    i32t: Ty,
    i1t: Ty,
    made: HashMap<(u32, Half), Option<V>>,
    after: HashMap<u32, Vec<u32>>,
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
        let truncs = self.narrowable_truncs(i64t, &reached);
        if truncs.is_empty() {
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
        let saved = (self.insts.clone(), self.blocks.clone(), self.types.len(), self.consts.len());
        let narrowed = self.narrow(&truncs);
        // (the 64-bit instructions now unread leave their blocks, as DEAD would drop them)
        let live = self.live_instructions(&[], &reached);
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            }
        }
        let reg_exceeded = guard && self.try_max_live().is_none_or(|after| after > before_regs);
        if guard && (reg_exceeded || self.written_count(&reached) > before_count) {
            let (insts, blocks, types, consts) = saved;
            (self.insts, self.blocks) = (insts, blocks);
            self.types.truncate(types);
            self.type_ids.retain(|_, id| (*id as usize) < types);
            self.consts.truncate(consts);
            self.const_ids.retain(|_, id| (*id as usize) < consts);
            return Diet { narrowed: 0, reverted: true };
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
        Diet { narrowed, reverted: false }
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

    /// The `trunc`s of a 64-bit instruction (to 32 bits or fewer) whose halves can be made and
    /// whose 64-bit source dies once every such `trunc` reads them instead.
    fn narrowable_truncs(&self, i64t: Ty, reached: &[bool]) -> Vec<u32> {
        let mut readers: HashMap<u32, Vec<u32>> = HashMap::default();
        let mut wide: Vec<u32> = Vec::new();
        let mut truncs: Vec<u32> = Vec::new();
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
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
            if let Some(super::Term::CondBr(V::Inst(c), ..)) = blk.term {
                // (a branch on a 64-bit value keeps it)
                readers.entry(c).or_default().push(u32::MAX);
            }
        }
        let mut can = HashMap::default();
        let mut ok: HashSet<u32> =
            truncs.iter().copied().filter(|&t| self.can_half(self.trunc_source(t), Half::Lo, &mut can, 0)).collect();
        // The 64-bit instructions that die: every reader a rewritten trunc or one that dies.
        let mut dies: HashSet<u32> = wide.iter().copied().collect();
        loop {
            let before = dies.len();
            let kept: HashSet<u32> = dies
                .iter()
                .copied()
                .filter(|i| readers.get(i).is_none_or(|rs| rs.iter().all(|r| ok.contains(r) || dies.contains(r))))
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
        truncs
    }

    fn trunc_source(&self, t: u32) -> V {
        let Op::Cast(Cast::Trunc, x) = self.insts[t as usize].op else { unreachable!("a trunc") };
        x
    }

    /// Whether [`Module::half_of`] can make `h` of the 64-bit value `v` (without making it).
    fn can_half(&self, v: V, h: Half, memo: &mut HashMap<(u32, Half), bool>, depth: u32) -> bool {
        let V::Inst(i) = v else { return self.int_k(v).is_some() };
        if let Some(&known) = memo.get(&(i, h)) {
            return known;
        }
        if depth > DEPTH {
            return false;
        }
        let d = depth + 1;
        let ok = match self.insts[i as usize].op {
            Op::Cast(Cast::ZExt | Cast::SExt, x) => self.int_bits(self.type_of(x)).is_some_and(|b| b <= 32),
            Op::Bin(Bin::And | Bin::Or | Bin::Xor | Bin::Add | Bin::Sub, a, b) => {
                let both = |m: &Self, memo: &mut HashMap<_, _>, h| m.can_half(a, h, memo, d) && m.can_half(b, h, memo, d);
                match h {
                    Half::Lo => both(self, memo, Half::Lo),
                    Half::Hi => both(self, memo, Half::Hi) && both(self, memo, Half::Lo),
                }
            }
            Op::Bin(Bin::Mul, a, b) => h == Half::Lo && self.can_half(a, Half::Lo, memo, d) && self.can_half(b, Half::Lo, memo, d),
            Op::Bin(op @ (Bin::Shl | Bin::LShr | Bin::AShr), a, k) => match self.int_k(k) {
                Some((_, k)) if k < 64 => {
                    let (lo, hi) = shift_needs(op, k as u32, h);
                    (!lo || self.can_half(a, Half::Lo, memo, d)) && (!hi || self.can_half(a, Half::Hi, memo, d))
                }
                _ => false,
            },
            _ => false,
        };
        memo.insert((i, h), ok);
        ok
    }

    /// Reads every `trunc` of `truncs` from the 32-bit halves of its source. How many.
    fn narrow(&mut self, truncs: &[u32]) -> u32 {
        let mut s = Halves { i32t: self.int(32), i1t: self.int(1), made: HashMap::default(), after: HashMap::default() };
        let mut repl: HashMap<V, V> = HashMap::default();
        let mut narrowed = 0;
        for &t in truncs {
            let x = self.trunc_source(t);
            let Some(lo) = self.half_of(&mut s, x, Half::Lo, 0) else { continue };
            narrowed += 1;
            if self.insts[t as usize].ty == s.i32t {
                repl.insert(V::Inst(t), lo);
            } else {
                self.insts[t as usize].op = Op::Cast(Cast::Trunc, lo);
            }
        }
        for blk in &mut self.blocks {
            if blk.body.iter().any(|i| s.after.contains_key(i)) {
                let mut body = Vec::with_capacity(blk.body.len());
                for &i in &blk.body {
                    body.push(i);
                    if let Some(made) = s.after.get(&i) {
                        body.extend_from_slice(made);
                    }
                }
                blk.body = body;
            }
        }
        if !repl.is_empty() {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| repl.get(&v).copied().unwrap_or(v));
            }
        }
        narrowed
    }

    /// Half `h` of the 64-bit value `v` as a 32-bit value, made beside `v` (`None` where
    /// [`Module::can_half`] says no).
    fn half_of(&mut self, s: &mut Halves, v: V, h: Half, depth: u32) -> Option<V> {
        let V::Inst(i) = v else {
            let (_, k) = self.int_k(v)?;
            return Some(self.i32(match h {
                Half::Lo => k as u32,
                Half::Hi => (k >> 32) as u32,
            }));
        };
        if let Some(&made) = s.made.get(&(i, h)) {
            return made;
        }
        if depth > DEPTH {
            return None;
        }
        let d = depth + 1;
        let zero = self.i32(0);
        let made = match self.insts[i as usize].op {
            Op::Cast(c @ (Cast::ZExt | Cast::SExt), x) => {
                let bits = self.int_bits(self.type_of(x))?;
                if bits > 32 {
                    return None;
                }
                let lo = if bits == 32 { x } else { self.made(s, i, s.i32t, Op::Cast(c, x)) };
                match (h, c) {
                    (Half::Lo, _) => Some(lo),
                    (Half::Hi, Cast::ZExt) => Some(zero),
                    (Half::Hi, _) => {
                        let k31 = self.i32(31);
                        Some(self.made_bin(s, i, Bin::AShr, lo, k31))
                    }
                }
            }
            Op::Bin(op @ (Bin::And | Bin::Or | Bin::Xor | Bin::Mul), a, b) if h == Half::Lo || op != Bin::Mul => {
                let x = self.half_of(s, a, h, d)?;
                let y = self.half_of(s, b, h, d)?;
                Some(self.made_bin(s, i, op, x, y))
            }
            Op::Bin(op @ (Bin::Add | Bin::Sub), a, b) => {
                let (la, lb) = (self.half_of(s, a, Half::Lo, d)?, self.half_of(s, b, Half::Lo, d)?);
                match h {
                    Half::Lo => Some(self.made_bin(s, i, op, la, lb)),
                    Half::Hi => {
                        let (ha, hb) = (self.half_of(s, a, Half::Hi, d)?, self.half_of(s, b, Half::Hi, d)?);
                        let high = self.made_bin(s, i, op, ha, hb);
                        // add: the low sum wrapped (below an addend); sub: a borrow (lo a <u lo b).
                        let (p, q) = if op == Bin::Add {
                            (self.half_of(s, v, Half::Lo, depth)?, la)
                        } else {
                            (la, lb)
                        };
                        let carry = self.made_carry(s, i, p, q);
                        Some(self.made_bin(s, i, op, high, carry))
                    }
                }
            }
            Op::Bin(op @ (Bin::Shl | Bin::LShr | Bin::AShr), a, k) => {
                let (_, k) = self.int_k(k)?;
                if k >= 64 {
                    return None;
                }
                let (need_lo, need_hi) = shift_needs(op, k as u32, h);
                // (a half the result does not read is never made: zero stands in)
                let lo = if need_lo { self.half_of(s, a, Half::Lo, d)? } else { zero };
                let hi = if need_hi { self.half_of(s, a, Half::Hi, d)? } else { zero };
                Some(self.shifted_half(s, i, op, lo, hi, k as u32, h))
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
