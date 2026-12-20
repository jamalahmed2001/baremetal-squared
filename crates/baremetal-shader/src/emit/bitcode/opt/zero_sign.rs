//! [`ZERO_SIGN`](super::ZERO_SIGN) (`BAREMETAL_SHADER_ZERO_SIGN=1` or `on`, default off): the
//! zero fixup of a float minimum or maximum left out where it cannot change the result.
//!
//! `v_max_f32` and `v_min_f32` order -0 below +0, and DXIL `FMax`/`FMin` may return either
//! zero of two. The lowering (`Lower::max_min`) therefore follows each with
//!
//! ```text
//! r = FMax(a, b)                                 ; or FMin
//! c = ((bits a | bits b) & 0x7fffffff) == 0      ; both are zeros
//! s = bits a & bits b                            ; max: +0 unless both are -0 (min: `|`)
//! select(c, float s, r)
//! ```
//!
//! after the clean-up folds a literal operand into `c` and `s`. The select gives `r` for every
//! input when one of two facts holds:
//!
//! - **An operand is never a zero** ([`Zero::NEVER`]): its bits have a magnitude bit set, so
//!   `c` is false whatever the other operand is. An integer fact about bits: it holds on any
//!   host. Sources: a literal with a magnitude bit; an `or` with such a value.
//! - **Both operands are never -0** ([`Zero::PLUS`]). Where `c` holds both are +0, so `s` is
//!   0 (+0) and `FMax(+0, +0)` is +0: the select's arms agree. The select's other arm must be a
//!   function of the operands' bits that gives 0 for two zero words
//!   ([`Module::zero_at_zeros`]). Sources whose zero is +0, and which are never a negative
//!   subnormal (so a host that flushes subnormals to the zero of their sign makes no -0 of
//!   them either): `FAbs` (the sign bit cleared), an integer converted to a float (never
//!   subnormal, 0 is +0), a value times itself (the sign bit `s ^ s`, or a NaN, never a
//!   zero), a literal other than -0 and the negative subnormals, `FMax`/`FMin` of two such
//!   values (one of them, or one flushed), and a select, join or bitcast of such values.
//!
//! A select whose result the rules prove is replaced by `r`; the dead-code pass drops what
//! only it read. Every other instruction is left as it is. Proof:
//! `scripts/formal/zero_sign/check.py` (Z3, all 2^64 operand pairs of each rule, with and
//! without a host that flushes subnormals).

use super::super::{Bin, Cast, Const, Module, Op, TypeDef, V, pred};

/// Above this, skip O(N²) `MEM_FWD | BARRIERS | LOADS` late passes; 129 KB shaders hang without it.
const LATE_MEM_INST_LIMIT: usize = 8_192;

/// What is known of a 32-bit value's zeros: a set of [`Zero::NEVER`] and [`Zero::PLUS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Zero(u8);

impl Zero {
    /// A magnitude bit is always set: never ±0 (a fact of the bits; a host may still flush a
    /// subnormal one to a zero where it computes with it).
    const NEVER: u8 = 1;
    /// A zero of it is +0, and it is never a negative subnormal, so a host that flushes
    /// subnormals to the zero of their sign never makes -0 of it either.
    const PLUS: u8 = 2;
    const ALL: Zero = Zero(Self::NEVER | Self::PLUS);
    const NONE: Zero = Zero(0);

    fn has(self, bits: u8) -> bool {
        self.0 & bits == bits
    }

    fn meet(self, other: Zero) -> Zero {
        Zero(self.0 & other.0)
    }
}

/// The magnitude bits of an f32.
const MAGNITUDE: u64 = 0x7FFF_FFFF;

/// The pass bit `value` of `BAREMETAL_SHADER_ZERO_SIGN` adds: [`super::ZERO_SIGN`] for `1` or
/// `on` (trimmed), else none. Pure, for testing.
pub(crate) fn pass_for(value: Option<&str>) -> u32 {
    if matches!(value.map(str::trim), Some("1" | "on")) { super::ZERO_SIGN } else { 0 }
}

impl Module {
    /// [`ZERO_SIGN`](super::ZERO_SIGN): replaces each max/min zero fixup the module notes prove
    /// by its `FMax`/`FMin`. Returns whether one was replaced.
    pub(super) fn zero_sign(&mut self) -> bool {
        let mut any = false;
        let fast = super::EXT_FOLD | super::FOLD | super::REUSE;
        let (late, iters) = if self.insts.len() <= LATE_MEM_INST_LIMIT {
            (fast | super::MEM_FWD | super::BARRIERS | super::LOADS, 3)
        } else {
            (fast, 1)
        };
        for _ in 0..iters {
            if !self.merge(late) {
                break;
            }
            any = true;
        }
        // A replaced fixup makes its `FMax` a direct operand of other minimums and maximums,
        // whose facts can then improve.
        for _ in 0..4 {
            let facts = self.zero_facts();
            let mut repl = vec![None; self.insts.len()];
            let mut changed = false;
            for blk in &self.blocks {
                for &i in &blk.body {
                    if let Some(r) = self.fixup_result(i, &facts) {
                        repl[i as usize] = Some(r);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
            self.replace_everywhere(&repl);
            any = true;
        }
        any
    }

    /// Per instruction, what is known of its zeros: the greatest fixed point of the rules of the
    /// module notes, every value starting at [`Zero::ALL`] (joins in a loop keep a fact their
    /// incoming values all give, a fixup in a loop is its `FMax`/`FMin` where the facts of the
    /// loop prove it).
    fn zero_facts(&self) -> Vec<Zero> {
        let mut facts = vec![Zero::ALL; self.insts.len()];
        for _ in 0..64 {
            let mut changed = false;
            for blk in &self.blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    let new = self.zero_transfer(i, &facts).meet(facts[i as usize]);
                    if new != facts[i as usize] {
                        facts[i as usize] = new;
                        changed = true;
                    }
                }
            }
            if !changed {
                return facts;
            }
        }
        // Did not converge: conservative bottom — partial result over-approximates, so discard it.
        vec![Zero::NONE; self.insts.len()]
    }

    /// What the module notes' rules give for instruction `i` from the facts so far.
    fn zero_transfer(&self, i: u32, facts: &[Zero]) -> Zero {
        let inst = &self.insts[i as usize];
        if !self.is_word(inst.ty) {
            return Zero::NONE;
        }
        let of = |v: V| self.zero_of(v, facts);
        let plus = Zero(Zero::PLUS);
        match &inst.op {
            Op::Cast(Cast::Bitcast, x) => of(*x),
            // An integer is never subnormal, and 0 converts to +0.
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => plus,
            // Never negative: the sign bit is `s ^ s` (or a NaN's, which is never a zero).
            Op::Bin(Bin::Mul, a, b) if a == b && self.is_f32(inst.ty) => plus,
            // Bits: a magnitude bit set in either operand is set in the result.
            Op::Bin(Bin::Or, a, b) if of(*a).has(Zero::NEVER) || of(*b).has(Zero::NEVER) => Zero(Zero::NEVER),
            // A fixup these facts prove is its `FMax`/`FMin` (true of the fixed point as a whole:
            // each value's fact holds for each run of it, by induction over the run).
            Op::Select(..) if let Some(r) = self.fixup_result(i, facts) => of(r),
            Op::Select(_, t, f) => of(*t).meet(of(*f)),
            Op::Phi(inc) => inc.iter().fold(Zero::ALL, |z, &(v, _)| z.meet(of(v))),
            Op::Call(..) => match self.dx_float_op(i) {
                // FAbs: the sign bit clear.
                Some((6, _)) => plus,
                // FMax/FMin give one of their operands, or that operand flushed to the zero
                // of its sign: +0 for either.
                Some((35 | 36, [a, b])) if of(a).has(Zero::PLUS) && of(b).has(Zero::PLUS) => plus,
                _ => Zero::NONE,
            },
            _ => Zero::NONE,
        }
    }

    /// What is known of `v`'s zeros: a literal's by its bits, an instruction's from `facts`.
    fn zero_of(&self, v: V, facts: &[Zero]) -> Zero {
        match v {
            V::Inst(i) => facts[i as usize],
            V::Const(_) => match self.word_bits(v) {
                Some(bits) => {
                    let never = if bits & MAGNITUDE != 0 { Zero::NEVER } else { 0 };
                    // Neither -0 nor a negative subnormal.
                    let negative_small = bits >> 31 != 0 && bits & 0x7F80_0000 == 0;
                    Zero(never | if negative_small { 0 } else { Zero::PLUS })
                }
                None => Zero::NONE,
            },
            _ => Zero::NONE,
        }
    }

    /// The 32 bits of the literal `v` (an i32 or f32), if it is one.
    fn word_bits(&self, v: V) -> Option<u64> {
        let V::Const(k) = v else { return None };
        let (ty, c) = &self.consts[k as usize];
        match (&self.types[ty.0 as usize], c) {
            (TypeDef::Float, Const::Float(bits)) => Some(u64::from(*bits)),
            (TypeDef::Int(32), Const::Int(x)) => Some(*x as u64 & 0xFFFF_FFFF),
            _ => None,
        }
    }

    fn is_f32(&self, ty: super::super::Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Float)
    }

    /// An f32 or an i32.
    fn is_word(&self, ty: super::super::Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Float | TypeDef::Int(32))
    }

    /// The `dx.op` opcode and value operands of `dx.op.unary.f32` (`[x, x]`) or
    /// `dx.op.binary.f32` (`[a, b]`) instruction `i`.
    fn dx_float_op(&self, i: u32) -> Option<(u64, [V; 2])> {
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let name = self.funcs[*f as usize].name.as_str();
        let (_, op) = self.int_k(*args.first()?)?;
        match (name, args.len()) {
            ("dx.op.unary.f32", 2) => Some((op, [args[1], args[1]])),
            ("dx.op.binary.f32", 3) => Some((op, [args[1], args[2]])),
            _ => None,
        }
    }

    /// Whether `w` is the bits of the f32 `x`: a bitcast of one to the other, or two literals
    /// with the same bits.
    fn bits_of(&self, w: V, x: V) -> bool {
        let cast_of = |v: V, of: V| {
            matches!(v, V::Inst(i) if matches!(self.insts[i as usize].op, Op::Cast(Cast::Bitcast, y) if y == of))
        };
        if cast_of(w, x) || cast_of(x, w) {
            return true;
        }
        matches!((self.word_bits(w), self.word_bits(x)), (Some(p), Some(q)) if p == q)
    }

    /// If `v` is `(e & 0x7fffffff) == 0` (in either operand order), `e`.
    fn magnitude_zero_test(&self, v: V) -> Option<V> {
        let V::Inst(c) = v else { return None };
        let Op::Cmp(pred::EQ, x, y) = self.insts[c as usize].op else { return None };
        let m = match (self.word_bits(x), self.word_bits(y)) {
            (_, Some(0)) => x,
            (Some(0), _) => y,
            _ => return None,
        };
        let V::Inst(m) = m else { return None };
        let Op::Bin(Bin::And, p, q) = self.insts[m as usize].op else { return None };
        match (self.word_bits(p), self.word_bits(q)) {
            (_, Some(MAGNITUDE)) => Some(p),
            (Some(MAGNITUDE), _) => Some(q),
            _ => None,
        }
    }

    /// Whether `e` is true exactly where both `a` and `b` are zeros: `bits a | bits b`, or the
    /// bits of one where the other is a literal zero of either sign.
    fn tests_both_zero(&self, e: V, a: V, b: V) -> bool {
        if let V::Inst(o) = e
            && let Op::Bin(Bin::Or, p, q) = self.insts[o as usize].op
            && ((self.bits_of(p, a) && self.bits_of(q, b)) || (self.bits_of(p, b) && self.bits_of(q, a)))
        {
            return true;
        }
        let zero_literal = |v: V| self.word_bits(v).is_some_and(|bits| bits & MAGNITUDE == 0);
        (self.bits_of(e, a) && zero_literal(b)) || (self.bits_of(e, b) && zero_literal(a))
    }

    /// Whether `v` is 0 (or +0) when `a` and `b` both have the bits 0: a literal 0, the bits of
    /// either, or a bitcast, `and`, `or` or `xor` of such values.
    fn zero_at_zeros(&self, v: V, a: V, b: V, depth: u32) -> bool {
        if self.word_bits(v) == Some(0) || v == a || v == b || self.bits_of(v, a) || self.bits_of(v, b) {
            return true;
        }
        let V::Inst(i) = v else { return false };
        if depth == 0 || !self.is_word(self.insts[i as usize].ty) {
            return false;
        }
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => self.zero_at_zeros(x, a, b, depth - 1),
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, x, y) => {
                self.zero_at_zeros(x, a, b, depth - 1) && self.zero_at_zeros(y, a, b, depth - 1)
            }
            _ => false,
        }
    }

    /// If instruction `i` is a max/min zero fixup that the module notes prove gives its
    /// `FMax`/`FMin` for every input, that `FMax`/`FMin`.
    fn fixup_result(&self, i: u32, facts: &[Zero]) -> Option<V> {
        let Op::Select(c, fixed, r) = self.insts[i as usize].op else { return None };
        let V::Inst(ri) = r else { return None };
        let (35 | 36, [a, b]) = self.dx_float_op(ri)? else { return None };
        let e = self.magnitude_zero_test(c)?;
        if !self.tests_both_zero(e, a, b) {
            return None;
        }
        let (za, zb) = (self.zero_of(a, facts), self.zero_of(b, facts));
        let never = za.has(Zero::NEVER) || zb.has(Zero::NEVER);
        let plus = za.has(Zero::PLUS) && zb.has(Zero::PLUS) && self.zero_at_zeros(fixed, a, b, 4);
        (never || plus).then_some(r)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Cast, Module, Op, Term, V, pred};
    use super::super::{DEAD, FOLD, REUSE, ZERO_SIGN};
    use super::{Bin, pass_for};

    struct Kit {
        m: Module,
        b: usize,
        unary: V,
        binary: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let (i32t, f32t, void) = (m.int(32), m.float(), m.void());
        let uty = m.func_ty(f32t, vec![i32t, f32t]);
        let unary = m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
        let bty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let binary = m.function("dx.op.binary.f32", bty, Some(Attr::ReadNone), false);
        let rty = m.func_ty(f32t, vec![i32t, i32t]);
        let reads = m.function("dx.op.bufferLoad.f32", rty, Some(Attr::ReadOnly), false);
        let wty = m.func_ty(void, vec![i32t, f32t]);
        let writes = m.function("dx.op.bufferStore.f32", wty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit { m, b, unary, binary, reads, writes }
    }

    impl Kit {
        fn load(&mut self, k: u32) -> V {
            let (zero, k) = (self.m.i32(0), self.m.i32(k));
            self.m.call(self.b, self.reads, vec![zero, k])
        }

        fn fabs(&mut self, x: V) -> V {
            let op = self.m.i32(6);
            self.m.call(self.b, self.unary, vec![op, x])
        }

        /// `Lower::max_min`'s form: the `FMax`/`FMin` and its zero fixup.
        fn max_min(&mut self, max: bool, a: V, b: V) -> V {
            let (m, blk) = (&mut self.m, self.b);
            let (i32t, f32t) = (m.int(32), m.float());
            let op = m.i32(if max { 35 } else { 36 });
            let r = m.call(blk, self.binary, vec![op, a, b]);
            let (ia, ib) = (m.cast(blk, Cast::Bitcast, a, i32t), m.cast(blk, Cast::Bitcast, b, i32t));
            let either = m.bin(blk, Bin::Or, ia, ib);
            let magnitude = m.i32(0x7FFF_FFFF);
            let either = m.bin(blk, Bin::And, either, magnitude);
            let zero = m.i32(0);
            let zeros = m.cmp(blk, pred::EQ, either, zero);
            let sign = m.bin(blk, if max { Bin::And } else { Bin::Or }, ia, ib);
            let signed = m.cast(blk, Cast::Bitcast, sign, f32t);
            m.select(blk, zeros, signed, r)
        }

        fn store(&mut self, v: V) {
            let zero = self.m.i32(0);
            self.m.call(self.b, self.writes, vec![zero, v]);
        }

        /// The selects left after `passes` and the dead-code pass.
        fn selects_after(mut self, passes: u32) -> usize {
            self.m.terminate(self.b, Term::Ret);
            self.m.optimise(passes | DEAD | FOLD | REUSE);
            let n = self.m.blocks[self.b]
                .body
                .iter()
                .filter(|&&i| matches!(self.m.insts[i as usize].op, Op::Select(..)))
                .count();
            self.m.write();
            n
        }
    }

    #[test]
    fn the_switch_is_on_for_1_and_on_only() {
        assert_eq!(pass_for(Some("1")), ZERO_SIGN);
        assert_eq!(pass_for(Some(" on ")), ZERO_SIGN);
        for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert_eq!(pass_for(off), 0, "{off:?}");
        }
    }

    #[test]
    fn a_maximum_of_two_magnitudes_loses_its_fixup() {
        for max in [true, false] {
            let mut k = kit();
            let (x, y) = (k.load(0), k.load(1));
            let (ax, ay) = (k.fabs(x), k.fabs(y));
            let r = k.max_min(max, ax, ay);
            k.store(r);
            assert_eq!(k.selects_after(ZERO_SIGN), 0, "max {max}");
        }
    }

    #[test]
    fn a_maximum_with_a_value_that_may_be_minus_zero_keeps_it() {
        for max in [true, false] {
            let mut k = kit();
            let (x, y) = (k.load(0), k.load(1));
            let ax = k.fabs(x);
            let r = k.max_min(max, ax, y);
            k.store(r);
            assert_eq!(k.selects_after(ZERO_SIGN), 1, "max {max}");
        }
    }

    #[test]
    fn without_the_switch_every_fixup_stays() {
        let mut k = kit();
        let (x, y) = (k.load(0), k.load(1));
        let (ax, ay) = (k.fabs(x), k.fabs(y));
        let r = k.max_min(true, ax, ay);
        k.store(r);
        assert_eq!(k.selects_after(0), 1);
    }

    #[test]
    fn a_literal_that_is_never_zero_drops_the_fixup_of_any_partner() {
        for max in [true, false] {
            for bits in [0x3F80_0000u32, 0xBF80_0000, 0x0000_0001, 0x8000_0001, 0x7FC0_0000, 0xFF80_0000] {
                let mut k = kit();
                let x = k.load(0);
                let c = k.m.f32(bits);
                let r = k.max_min(max, c, x);
                k.store(r);
                assert_eq!(k.selects_after(ZERO_SIGN), 0, "max {max} {bits:#x}");
            }
        }
    }

    #[test]
    fn a_literal_zero_partner_needs_a_plus_zero_operand() {
        for max in [true, false] {
            // +0 with |x|: both never -0.
            let mut k = kit();
            let x = k.load(0);
            let ax = k.fabs(x);
            let z = k.m.f32(0);
            let r = k.max_min(max, z, ax);
            k.store(r);
            assert_eq!(k.selects_after(ZERO_SIGN), 0, "max {max} +0");
            // -0 with |x|: the two zeros differ.
            let mut k = kit();
            let x = k.load(0);
            let ax = k.fabs(x);
            let z = k.m.f32(0x8000_0000);
            let r = k.max_min(max, z, ax);
            k.store(r);
            assert_eq!(k.selects_after(ZERO_SIGN), 1, "max {max} -0");
            // +0 with an unknown value.
            let mut k = kit();
            let x = k.load(0);
            let z = k.m.f32(0);
            let r = k.max_min(max, z, x);
            k.store(r);
            assert_eq!(k.selects_after(ZERO_SIGN), 1, "max {max} +0 any");
        }
    }

    #[test]
    fn facts_pass_through_squares_conversions_selects_and_nested_maxima() {
        let mut k = kit();
        let (x, y, w) = (k.load(0), k.load(1), k.load(2));
        let i32t = k.m.int(32);
        let f32t = k.m.float();
        let sq = k.m.bin(k.b, Bin::Mul, x, x);
        let n = k.m.cast(k.b, Cast::Bitcast, w, i32t);
        let conv = k.m.cast(k.b, Cast::UiToFp, n, f32t);
        let c = k.m.cmp(k.b, pred::OLT, x, y);
        let pick = k.m.select(k.b, c, sq, conv);
        let ay = k.fabs(y);
        let inner = k.max_min(true, pick, ay);
        let outer = k.max_min(false, inner, sq);
        k.store(outer);
        // `pick` itself is the one select left.
        assert_eq!(k.selects_after(ZERO_SIGN), 1);
    }

    #[test]
    fn a_product_of_two_values_is_not_a_square() {
        let mut k = kit();
        let (x, y) = (k.load(0), k.load(1));
        let p = k.m.bin(k.b, Bin::Mul, x, y);
        let ay = k.fabs(y);
        let r = k.max_min(true, p, ay);
        k.store(r);
        assert_eq!(k.selects_after(ZERO_SIGN), 1);
    }

    #[test]
    fn a_join_in_a_loop_keeps_the_fact_its_values_give() {
        let mut k = kit();
        let f32t = k.m.float();
        let entry = k.b;
        let x = k.load(0);
        let ax = k.fabs(x);
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(entry, Term::Br(head));
        let phi = k.m.phi(head, f32t);
        k.b = head;
        let y = k.load(1);
        let ay = k.fabs(y);
        let next = k.max_min(true, phi, ay);
        let more = k.m.cmp(head, pred::OLT, next, x);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(phi, vec![(ax, entry), (next, head)]);
        k.b = exit;
        k.store(next);
        let mut m = k.m;
        m.terminate(exit, Term::Ret);
        m.optimise(ZERO_SIGN | DEAD | FOLD | REUSE);
        let selects = m.insts.iter().enumerate().filter(|(i, inst)| {
            matches!(inst.op, Op::Select(..)) && m.blocks.iter().any(|b| b.body.contains(&(*i as u32)))
        });
        assert_eq!(selects.count(), 0);
        m.write();
    }

    #[test]
    fn zero_sign_late_ext_fold_cancels_add_of_sub() {
        // EXT_FOLD identity `(x - y) + y => x`, not in base FOLD; ZERO_SIGN runs it late.
        let build = || {
            let mut k = kit();
            let (x, y) = (k.load(0), k.load(1));
            let i32t = k.m.int(32);
            let (xi, yi) = (
                k.m.cast(k.b, Cast::Bitcast, x, i32t),
                k.m.cast(k.b, Cast::Bitcast, y, i32t),
            );
            let d = k.m.bin(k.b, Bin::Sub, xi, yi);
            let back = k.m.bin(k.b, Bin::Add, d, yi);
            let f32t = k.m.float();
            let out = k.m.cast(k.b, Cast::Bitcast, back, f32t);
            k.store(out);
            k.m.terminate(k.b, Term::Ret);
            k.m
        };
        let mut with = build();
        with.optimise(ZERO_SIGN | DEAD | FOLD | REUSE);
        let mut without = build();
        without.optimise(DEAD | FOLD | REUSE);
        let bins = |m: &Module| {
            m.blocks[0]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Add | Bin::Sub, ..)))
                .count()
        };
        assert!(bins(&with) < bins(&without), "late EXT_FOLD must cancel the add/sub pair");
        with.write();
    }

    #[test]
    fn a_join_with_a_value_that_may_be_minus_zero_keeps_the_fixup() {
        let mut k = kit();
        let f32t = k.m.float();
        let entry = k.b;
        let x = k.load(0);
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(entry, Term::Br(head));
        let phi = k.m.phi(head, f32t);
        k.b = head;
        let y = k.load(1);
        let ay = k.fabs(y);
        let next = k.max_min(true, phi, ay);
        let more = k.m.cmp(head, pred::OLT, next, x);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        // `x` may be -0.
        k.m.set_phi(phi, vec![(x, entry), (next, head)]);
        k.b = exit;
        k.store(next);
        let mut m = k.m;
        m.terminate(exit, Term::Ret);
        m.optimise(ZERO_SIGN | DEAD | FOLD | REUSE);
        let selects = m.insts.iter().enumerate().filter(|(i, inst)| {
            matches!(inst.op, Op::Select(..)) && m.blocks.iter().any(|b| b.body.contains(&(*i as u32)))
        });
        assert_eq!(selects.count(), 1);
        m.write();
    }

    #[test]
    fn small_module_full_late_passes_drop_fabs_fixup() {
        let mut k = kit();
        let (x, y) = (k.load(0), k.load(1));
        let (ax, ay) = (k.fabs(x), k.fabs(y));
        let r = k.max_min(true, ax, ay);
        k.store(r);
        assert_eq!(k.selects_after(ZERO_SIGN), 0, "full late passes must drop the FAbs fixup");
    }

    #[test]
    fn large_module_fast_path_preserves_literal_never_zero_optimisation() {
        // 1.0f32 has magnitude bits set so Zero::NEVER fires from literal facts alone — no MEM_FWD.
        let mut k = kit();
        let mut v = k.load(0);
        for _ in 0..super::LATE_MEM_INST_LIMIT + 10 {
            v = k.fabs(v);
        }
        let c = k.m.f32(0x3F80_0000);
        let r = k.max_min(true, c, v);
        k.store(r);
        assert_eq!(k.selects_after(ZERO_SIGN), 0, "literal never-zero must eliminate fixup on fast path");
    }
}
