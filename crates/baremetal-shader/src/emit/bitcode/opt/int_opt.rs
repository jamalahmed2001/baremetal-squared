//! [`INT_OPT`](super::INT_OPT) (Wave 9-6, `BAREMETAL_SHADER_INT_OPT=1`, default off): integer
//! folds for the scaffolding the lowering writes around each console operation, run with
//! [`FOLD`](super::FOLD) on every instruction of the clean-up's walk. The lowering masks a
//! shift amount to five bits (`v_lshlrev_b32`), a 24-bit factor by a shift pair
//! (`v_mul_u32_u24`), an SDWA byte by a shift pair (`select_bits`), a field by a mask after its
//! shift (`bfe`), whatever the operand already is; and it bounds an index it has itself just
//! masked. Each fold here keeps the result for every defined input: where the operands are
//! defined it is the instruction's own, and no new value is read. A constant fold may refine
//! poison to a defined value (`and(poison, 0)` is 0, a compare a bound decides is its
//! constant), which LLVM allows, never the other way.
//!
//! - known zero bits ([`Module::known_zero`]: constants, masks, shifts by a constant, `or`,
//!   `xor`, the alignment of sums and products, extensions and truncations, selects and joins,
//!   unsigned minimum and maximum, `countbits`), followed at most [`DEPTH`] operands deep:
//!   - `and(x, m)` is `x` when every bit `m` clears is known zero in `x`, and 0 when every
//!     bit it keeps is;
//!   - a shift by a constant whose operand's bits that reach the result are all known zero
//!     is 0;
//!   - an unsigned compare against a constant decided by the largest value `x` can have, an
//!     equality by a bit of the constant `x` cannot have, a signed one where `x`'s sign bit
//!     is known zero;
//!   - `zext(trunc(y))` back to `y`'s type is `y` when the bits the truncation dropped are
//!     known zero;
//! - shift pairs: `(x << s) >> s` (logical) is `x & (-1 >> s)`, `(x >> s) << s` (logical or
//!   arithmetic) is `x & (-1 << s)`;
//! - a mask that keeps every bit a shift by a constant or a truncation reads is left out of
//!   it: `(x & m) << s`, `(x & m) >> s`, `trunc(x & m)`;
//! - a multiply by a power of two is a shift, an unsigned division by one a shift, an
//!   unsigned remainder by one a mask.
//!
//! Nothing here swaps a select's arms or changes a condition's form: [`GUARDS`](super::GUARDS)
//! and [`EXEC_SSA`](super::EXEC_SSA) match guards by the condition values the lowering made.

use super::super::{Bin, Cast, Module, Op, Ty, V, pred};
use super::mask;

/// How many operands deep [`Module::known_zero`] looks.
const DEPTH: u32 = 6;

/// At most this many joined values make a join's known zero bits.
const JOIN_WIDTH: usize = 4;

/// What one step of [`Module::int_simplify`] did.
enum Step {
    /// Nothing.
    Same,
    /// The instruction's value is this one.
    Value(V),
    /// The instruction was rewritten in place to a simpler one of the same value.
    Rewritten,
}

/// `(x op m)` with a constant `m`, either side of a commutative `op`.
fn masked(m: &Module, a: V, b: V) -> Option<(V, u64)> {
    match (m.int_k(a), m.int_k(b)) {
        (None, Some((_, k))) => Some((a, k)),
        (Some((_, k)), None) => Some((b, k)),
        _ => None,
    }
}

/// The predicate of `b p' a` for `a p b`.
fn swapped(p: u8) -> u8 {
    match p {
        pred::IUGT => pred::IULT,
        pred::IULT => pred::IUGT,
        pred::IUGE => pred::IULE,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SLT => pred::SGT,
        pred::SGE => pred::SLE,
        pred::SLE => pred::SGE,
        p => p,
    }
}

/// How many of the top bits of a `bits`-bit value are known zero in `zero`.
fn high_zeros(zero: u64, bits: u32) -> u32 {
    (zero | !mask(bits)).leading_ones() - (64 - bits)
}

/// The top `n` bits of a `bits`-bit value.
fn high_bits(n: u32, bits: u32) -> u64 {
    mask(bits) & !mask(bits).checked_shr(n).unwrap_or(0)
}

impl Module {
    /// [`INT_OPT`](super::INT_OPT) on instruction `i`: the value it is known to have (an
    /// earlier value or a constant), or `None`, having maybe rewritten it in place to a
    /// simpler instruction (`changed` says so).
    pub(super) fn int_simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        crate::budget::tick();
        // A rewrite can open another fold of the same instruction.
        for _ in 0..4 {
            match self.int_step(i) {
                Step::Same => return None,
                Step::Value(v) => return Some(v),
                Step::Rewritten => *changed = true,
            }
        }
        None
    }

    fn int_step(&mut self, i: u32) -> Step {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => match self.int_bits(ty) {
                Some(bits) => self.int_bin(i, ty, bits, op, a, b),
                None => Step::Same,
            },
            Op::Cmp(p, a, b) if (pred::EQ..=pred::SLE).contains(&p) => self.int_cmp(p, a, b),
            Op::Cast(Cast::Trunc, x) => {
                let Some(to) = self.int_bits(ty) else { return Step::Same };
                let V::Inst(j) = x else { return Step::Same };
                let Op::Bin(Bin::And, p, q) = self.insts[j as usize].op else {
                    return Step::Same;
                };
                match masked(self, p, q) {
                    Some((y, m)) if m & mask(to) == mask(to) => {
                        self.insts[i as usize].op = Op::Cast(Cast::Trunc, y);
                        Step::Rewritten
                    }
                    _ => Step::Same,
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let (Some(to), Some(from)) = (self.int_bits(ty), self.int_bits(self.type_of(x))) else {
                    return Step::Same;
                };
                let V::Inst(j) = x else { return Step::Same };
                let Op::Cast(Cast::Trunc, y) = self.insts[j as usize].op else {
                    return Step::Same;
                };
                let all = mask(to);
                if self.type_of(y) == ty && (self.known_zero(y, to, DEPTH) | mask(from)) & all == all {
                    Step::Value(y)
                } else {
                    Step::Same
                }
            }
            _ => Step::Same,
        }
    }

    fn int_bin(&mut self, i: u32, ty: Ty, bits: u32, op: Bin, a: V, b: V) -> Step {
        let all = mask(bits);
        match op {
            Bin::And => {
                let Some((x, m)) = masked(self, a, b) else { return Step::Same };
                let zero = self.known_zero(x, bits, DEPTH);
                if (zero | m) & all == all {
                    return Step::Value(x);
                }
                if !zero & m & all == 0 {
                    return Step::Value(self.k(ty, bits, 0));
                }
                Step::Same
            }
            Bin::Shl | Bin::LShr | Bin::AShr => {
                let Some(s) = self.int_k(b).map(|k| k.1).filter(|&s| s > 0 && s < u64::from(bits)) else {
                    return Step::Same;
                };
                // The operand's bits that reach the result (an arithmetic shift's sign bit too).
                let read = if op == Bin::Shl { all >> s } else { (all << s) & all };
                if self.known_zero(a, bits, DEPTH) & read == read {
                    return Step::Value(self.k(ty, bits, 0));
                }
                let V::Inst(j) = a else { return Step::Same };
                match self.insts[j as usize].op {
                    Op::Bin(inner, x, by)
                        if self.int_k(by).map(|k| k.1) == Some(s)
                            && matches!(
                                (op, inner),
                                (Bin::LShr, Bin::Shl) | (Bin::Shl, Bin::LShr | Bin::AShr)
                            ) =>
                    {
                        // `(x << s) >> s` keeps the low bits, `(x >> s) << s` the high ones.
                        let keep = if op == Bin::LShr { all >> s } else { (all << s) & all };
                        let keep = self.k(ty, bits, keep);
                        self.insts[i as usize].op = Op::Bin(Bin::And, x, keep);
                        Step::Rewritten
                    }
                    Op::Bin(Bin::And, p, q) => match masked(self, p, q) {
                        Some((x, m)) if m & read == read => {
                            self.insts[i as usize].op = Op::Bin(op, x, b);
                            Step::Rewritten
                        }
                        _ => Step::Same,
                    },
                    _ => Step::Same,
                }
            }
            Bin::Mul => match masked(self, a, b) {
                Some((x, c)) if c > 1 && c.is_power_of_two() => {
                    let by = self.k(ty, bits, u64::from(c.trailing_zeros()));
                    self.insts[i as usize].op = Op::Bin(Bin::Shl, x, by);
                    Step::Rewritten
                }
                _ => Step::Same,
            },
            Bin::UDiv | Bin::URem => match self.int_k(b) {
                Some((_, c)) if c > 1 && c.is_power_of_two() => {
                    self.insts[i as usize].op = if op == Bin::UDiv {
                        let by = self.k(ty, bits, u64::from(c.trailing_zeros()));
                        Op::Bin(Bin::LShr, a, by)
                    } else {
                        let low = self.k(ty, bits, c - 1);
                        Op::Bin(Bin::And, a, low)
                    };
                    Step::Rewritten
                }
                _ => Step::Same,
            },
            _ => Step::Same,
        }
    }

    /// An integer compare one side of which is a constant, decided by the other's known zero
    /// bits.
    fn int_cmp(&mut self, p: u8, a: V, b: V) -> Step {
        let Some(bits) = self.int_bits(self.type_of(a)) else { return Step::Same };
        let (p, x, k) = match (self.int_k(a), self.int_k(b)) {
            (None, Some((_, k))) => (p, a, k),
            (Some((_, k)), None) => (swapped(p), b, k),
            _ => return Step::Same,
        };
        let all = mask(bits);
        let zero = self.known_zero(x, bits, DEPTH);
        // The largest value `x` can have, unsigned.
        let most = !zero & all;
        let sign = 1u64 << (bits - 1);
        let p = match p {
            // `x` never negative: signed is unsigned, and a negative constant is below it.
            pred::SGT | pred::SGE | pred::SLT | pred::SLE if zero & sign != 0 => {
                if k & sign != 0 {
                    return Step::Value(self.bool(matches!(p, pred::SGT | pred::SGE)));
                }
                match p {
                    pred::SGT => pred::IUGT,
                    pred::SGE => pred::IUGE,
                    pred::SLT => pred::IULT,
                    _ => pred::IULE,
                }
            }
            p => p,
        };
        let holds = match p {
            pred::EQ if k & zero != 0 => Some(false),
            pred::NE if k & zero != 0 => Some(true),
            pred::IULT if most < k => Some(true),
            pred::IULT if k == 0 => Some(false),
            pred::IULE if most <= k => Some(true),
            pred::IUGT if most <= k => Some(false),
            pred::IUGE if most < k => Some(false),
            pred::IUGE if k == 0 => Some(true),
            _ => None,
        };
        match holds {
            Some(h) => Step::Value(self.bool(h)),
            None => Step::Same,
        }
    }

    /// The bits of `v`, an integer of `bits` bits, that are zero whatever the inputs, as a mask
    /// (none known: 0). Follows operands `depth` deep; a join's operands too, so a loop's join
    /// is known only from what is proven before `depth` runs out (where nothing is claimed).
    fn known_zero(&self, v: V, bits: u32, depth: u32) -> u64 {
        let all = mask(bits);
        if let Some((_, k)) = self.int_k(v) {
            return !k & all;
        }
        let V::Inst(j) = v else { return 0 };
        if depth == 0 {
            return 0;
        }
        let d = depth - 1;
        let zero = match &self.insts[j as usize].op {
            &Op::Bin(op, a, b) => {
                let by = self.int_k(b).map(|k| k.1).filter(|&s| s < u64::from(bits));
                match op {
                    Bin::And => self.known_zero(a, bits, d) | self.known_zero(b, bits, d),
                    Bin::Or | Bin::Xor => self.known_zero(a, bits, d) & self.known_zero(b, bits, d),
                    Bin::LShr => by.map_or(0, |s| self.known_zero(a, bits, d) >> s | !(all >> s)),
                    Bin::Shl => by.map_or(0, |s| self.known_zero(a, bits, d) << s | mask(s as u32)),
                    Bin::AShr => by.map_or(0, |s| {
                        let za = self.known_zero(a, bits, d);
                        let high = if za >> (bits - 1) & 1 != 0 { !(all >> s) } else { 0 };
                        za >> s & all >> s | high
                    }),
                    // The low bits both operands lack.
                    Bin::Add | Bin::Sub => {
                        let low = self.known_zero(a, bits, d).trailing_ones().min(self.known_zero(b, bits, d).trailing_ones());
                        mask(low.min(bits))
                    }
                    Bin::Mul => {
                        let low = self.known_zero(a, bits, d).trailing_ones() + self.known_zero(b, bits, d).trailing_ones();
                        mask(low.min(bits))
                    }
                    _ => 0,
                }
            }
            &Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(x)) {
                Some(from) if from < bits => !mask(from) | self.known_zero(x, from, d),
                _ => 0,
            },
            &Op::Cast(Cast::SExt, x) => match self.int_bits(self.type_of(x)) {
                Some(from) if from < bits => {
                    let zx = self.known_zero(x, from, d);
                    // A sign known zero extends as zeros.
                    if zx >> (from - 1) & 1 != 0 { zx | !mask(from) } else { zx }
                }
                _ => 0,
            },
            &Op::Cast(Cast::Trunc, x) => match self.int_bits(self.type_of(x)) {
                Some(from) if from > bits => self.known_zero(x, from, d),
                _ => 0,
            },
            &Op::Select(_, t, f) => self.known_zero(t, bits, d) & self.known_zero(f, bits, d),
            Op::Phi(inc) if !inc.is_empty() && inc.len() <= JOIN_WIDTH => {
                inc.iter().fold(all, |z, &(x, _)| z & self.known_zero(x, bits, d))
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let opcode = args.first().and_then(|&o| self.int_k(o)).map(|k| k.1);
                match (name, opcode) {
                    // IMax, IMin, UMax, UMin: one of the operands; UMin no more than either.
                    ("dx.op.binary.i32", Some(37..=40)) if bits == 32 && args.len() == 3 => {
                        let (za, zb) = (self.known_zero(args[1], bits, d), self.known_zero(args[2], bits, d));
                        let both = za & zb;
                        if opcode == Some(40) {
                            both | high_bits(high_zeros(za, bits).max(high_zeros(zb, bits)), bits)
                        } else {
                            both
                        }
                    }
                    // Countbits of 32 bits: at most 32.
                    ("dx.op.unaryBits.i32", Some(31)) if bits == 32 => !mask(6),
                    _ => 0,
                }
            }
            _ => 0,
        };
        zero & all
    }

    /// Whether an `i32` value `v` is provably in `[0, 2^24 - 1]` (upper 8 bits zero), so
    /// `((v << 8) >>l 8) == v` for every input.
    pub(crate) fn known_u24(&self, v: V) -> bool {
        self.known_u24_at(v, DEPTH)
    }

    fn known_u24_at(&self, v: V, depth: u32) -> bool {
        if let Some((_, k)) = self.int_k(v) {
            return (k as u32) < (1u32 << 24);
        }
        let V::Inst(j) = v else { return false };
        if depth == 0 {
            return false;
        }
        let d = depth - 1;
        match &self.insts[j as usize].op {
            &Op::Bin(op, a, b) => match op {
                Bin::And => self.known_u24_at(a, d) || self.known_u24_at(b, d),
                Bin::Or | Bin::Xor => self.known_u24_at(a, d) && self.known_u24_at(b, d),
                Bin::LShr => match self.int_k(b).map(|k| k.1) {
                    Some(s) if (8..32).contains(&s) => true,
                    Some(s) if s < 8 => {
                        let za = self.known_zero(a, 32, d);
                        let z = (za >> s) | !(mask(32) >> s);
                        (z & 0xFF00_0000) == 0xFF00_0000
                    }
                    _ => false,
                },
                Bin::URem => self.int_k(b).is_some_and(|(_, k)| {
                    let k = k as u32;
                    k > 0 && k <= (1u32 << 24)
                }),
                Bin::UDiv => self.int_k(b).is_some_and(|(_, k)| (k as u32) >= 256),
                _ => false,
            },
            &Op::Cast(Cast::ZExt, x) => self.int_bits(self.type_of(x)).is_some_and(|from| from <= 24),
            &Op::Select(_, t, f) => self.known_u24_at(t, d) && self.known_u24_at(f, d),
            Op::Phi(inc) if !inc.is_empty() && inc.len() <= JOIN_WIDTH => {
                inc.iter().all(|&(x, _)| self.known_u24_at(x, d))
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let opcode = args.first().and_then(|&o| self.int_k(o)).map(|k| k.1);
                match (name, opcode) {
                    // Metal / console compute bounds (all strictly < 2^23):
                    // groupId, threadIdInGroup < 1024, flattenedThreadIdInGroup < 1024,
                    // waveGetLaneIndex < 64, waveGetLaneCount <= 64, countbits <= 32.
                    ("dx.op.groupId.i32", Some(94))
                    | ("dx.op.threadIdInGroup.i32", Some(95))
                    | ("dx.op.flattenedThreadIdInGroup.i32", Some(96))
                    | ("dx.op.waveGetLaneIndex", Some(111))
                    | ("dx.op.waveGetLaneCount", Some(112))
                    | ("dx.op.unaryBits.i32", Some(31)) => true,
                    // UMin (40): at most either operand; UMax (39): at most max of both.
                    ("dx.op.binary.i32", Some(40)) if args.len() == 3 => {
                        self.known_u24_at(args[1], d) || self.known_u24_at(args[2], d)
                    }
                    ("dx.op.binary.i32", Some(39)) if args.len() == 3 => {
                        self.known_u24_at(args[1], d) && self.known_u24_at(args[2], d)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether an `i32` value `v` is provably sign-extended from 24 bits (in
    /// `[-2^23, 2^23 - 1]`), so `((v << 8) >>a 8) == v` for every input.
    pub(crate) fn known_i24(&self, v: V) -> bool {
        self.known_i24_at(v, DEPTH)
    }

    fn known_i24_at(&self, v: V, depth: u32) -> bool {
        if let Some((_, k)) = self.int_k(v) {
            let s = k as i32;
            return (-(1i32 << 23)..(1i32 << 23)).contains(&s);
        }
        let V::Inst(j) = v else { return false };
        if depth == 0 {
            return false;
        }
        let d = depth - 1;
        match &self.insts[j as usize].op {
            &Op::Bin(op, a, b) => match op {
                Bin::AShr => self.int_k(b).is_some_and(|(_, s)| (8..32).contains(&s)),
                Bin::LShr => self.int_k(b).is_some_and(|(_, s)| (9..32).contains(&s)),
                Bin::And => masked(self, a, b).is_some_and(|(_, m)| (m as u32) < (1u32 << 23)),
                _ => false,
            },
            &Op::Cast(Cast::SExt, x) => self.int_bits(self.type_of(x)).is_some_and(|from| from <= 24),
            &Op::Cast(Cast::ZExt, x) => self.int_bits(self.type_of(x)).is_some_and(|from| from <= 23),
            &Op::Select(_, t, f) => self.known_i24_at(t, d) && self.known_i24_at(f, d),
            Op::Phi(inc) if !inc.is_empty() && inc.len() <= JOIN_WIDTH => {
                inc.iter().all(|&(x, _)| self.known_i24_at(x, d))
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let opcode = args.first().and_then(|&o| self.int_k(o)).map(|k| k.1);
                match (name, opcode) {
                    // Metal / console compute bounds: all in [0, 2^23 - 1] subset of [-2^23, 2^23 - 1].
                    ("dx.op.groupId.i32", Some(94))
                    | ("dx.op.threadIdInGroup.i32", Some(95))
                    | ("dx.op.flattenedThreadIdInGroup.i32", Some(96))
                    | ("dx.op.waveGetLaneIndex", Some(111))
                    | ("dx.op.waveGetLaneCount", Some(112))
                    | ("dx.op.unaryBits.i32", Some(31)) => true,
                    // IMax (37), IMin (38): result is one of the operands.
                    ("dx.op.binary.i32", Some(37 | 38)) if args.len() == 3 => {
                        self.known_i24_at(args[1], d) && self.known_i24_at(args[2], d)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Elide a 24-bit shift-mask pair `(x << 8) >>l 8` or `(x << 8) >>a 8` on `i32` when
    /// known-bits analysis proves the upper 8 bits of `x` are already zero / sign-extended.
    pub(super) fn elide_mul24_shift(&self, i: u32) -> Option<V> {
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty) != Some(32) {
            return None;
        }
        let Op::Bin(op @ (Bin::LShr | Bin::AShr), V::Inst(j), by) = inst.op else {
            return None;
        };
        if self.int_k(by).map(|k| k.1) != Some(8) {
            return None;
        }
        let Op::Bin(Bin::Shl, x, sh) = self.insts[j as usize].op else {
            return None;
        };
        if self.int_k(sh).map(|k| k.1) != Some(8) {
            return None;
        }
        match op {
            Bin::LShr if self.known_u24(x) => Some(x),
            Bin::AShr if self.known_i24(x) => Some(x),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::FxHashMap;

    use super::super::super::{Attr, Bin, Cast, Const, Module, Op, Term, V, pred};
    use super::super::{DEAD, FOLD, INT_OPT, mask};

    /// `main` with one block, a lane input (`dx.op.threadIdInGroup.i32` of an axis: any value
    /// in [`eval`]) and a store.
    struct Kit {
        m: Module,
        b: usize,
        input: V,
        store: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let input = m.function("dx.op.threadIdInGroup.i32", fty, Some(Attr::ReadNone), false);
        let store = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit { m, b, input, store }
    }

    /// One lane's value of `v` for the inputs `inputs` (by axis). A shift by the width or more
    /// (poison) fails the test.
    fn eval(m: &Module, v: V, inputs: &[u64; 3], memo: &mut FxHashMap<u32, u64>) -> u64 {
        let i = match v {
            V::Const(c) => {
                let (ty, k) = &m.consts[c as usize];
                let Const::Int(n) = k else { panic!("an integer constant, not {k:?}") };
                return *n as u64 & mask(m.int_bits(*ty).expect("an integer"));
            }
            V::Inst(i) => i,
            v => panic!("an unexpected value {v:?}"),
        };
        if let Some(&x) = memo.get(&i) {
            return x;
        }
        let inst = &m.insts[i as usize];
        let bits = m.int_bits(inst.ty).expect("an integer result");
        let signed = |x: u64, n: u32| ((x << (64 - n)) as i64) >> (64 - n);
        let r = match &inst.op {
            Op::Bin(op, a, b) => {
                let (x, y) = (eval(m, *a, inputs, memo), eval(m, *b, inputs, memo));
                let shift = || {
                    assert!(y < u64::from(bits), "a poison shift by {y}");
                    y
                };
                match op {
                    Bin::Add => x.wrapping_add(y),
                    Bin::Sub => x.wrapping_sub(y),
                    Bin::Mul => x.wrapping_mul(y),
                    Bin::UDiv => x / y,
                    Bin::URem => x % y,
                    Bin::And => x & y,
                    Bin::Or => x | y,
                    Bin::Xor => x ^ y,
                    Bin::Shl => x << shift(),
                    Bin::LShr => x >> shift(),
                    Bin::AShr => (signed(x, bits) >> shift()) as u64,
                    op => panic!("an unexpected {op:?}"),
                }
            }
            Op::Cmp(p, a, b) => {
                let n = m.int_bits(m.type_of(*a)).expect("an integer compare");
                let (x, y) = (eval(m, *a, inputs, memo), eval(m, *b, inputs, memo));
                let (sx, sy) = (signed(x, n), signed(y, n));
                u64::from(match *p {
                    pred::EQ => x == y,
                    pred::NE => x != y,
                    pred::IUGT => x > y,
                    pred::IUGE => x >= y,
                    pred::IULT => x < y,
                    pred::IULE => x <= y,
                    pred::SGT => sx > sy,
                    pred::SGE => sx >= sy,
                    pred::SLT => sx < sy,
                    pred::SLE => sx <= sy,
                    p => panic!("an unexpected predicate {p}"),
                })
            }
            Op::Select(c, t, f) => {
                let pick = if eval(m, *c, inputs, memo) != 0 { *t } else { *f };
                eval(m, pick, inputs, memo)
            }
            Op::Cast(op, x) => {
                let from = m.int_bits(m.type_of(*x)).expect("an integer cast");
                let x = eval(m, *x, inputs, memo);
                match op {
                    Cast::ZExt | Cast::Trunc => x,
                    Cast::SExt => signed(x, from) as u64,
                    op => panic!("an unexpected {op:?}"),
                }
            }
            Op::Call(f, args) => {
                let a: Vec<u64> = args.iter().map(|&x| eval(m, x, inputs, memo)).collect();
                match (m.funcs[*f as usize].name.as_str(), a[0]) {
                    ("dx.op.threadIdInGroup.i32", 95) => inputs[a[1] as usize],
                    ("dx.op.binary.i32", 37) => signed(a[1], 32).max(signed(a[2], 32)) as u64,
                    ("dx.op.binary.i32", 38) => signed(a[1], 32).min(signed(a[2], 32)) as u64,
                    ("dx.op.binary.i32", 39) => a[1].max(a[2]),
                    ("dx.op.binary.i32", 40) => a[1].min(a[2]),
                    ("dx.op.unaryBits.i32", 31) => u64::from(a[1].count_ones()),
                    (name, op) => panic!("an unexpected call {name} {op}"),
                }
            }
            op => panic!("an unexpected {op:?}"),
        } & mask(bits);
        memo.insert(i, r);
        r
    }

    /// The values the module stores, in order.
    fn stored(m: &Module) -> Vec<V> {
        m.blocks[0]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => Some(args[1]),
                _ => None,
            })
            .collect()
    }

    /// Edge inputs: zero, one, the byte, word and sign edges, all ones.
    const EDGES: [u64; 14] = [
        0,
        1,
        2,
        3,
        0x7F,
        0x80,
        0xFF,
        0x100,
        0xFFFF,
        0x1_0000,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFF,
        0xDEAD_BEEF,
    ];

    /// What the module stores for every pair of edge inputs on axes 0 and 1, axis 2 taking
    /// three values.
    fn values(m: &Module) -> Vec<Vec<u64>> {
        let outs = stored(m);
        let mut rows = Vec::new();
        for &x in &EDGES {
            for &y in &EDGES {
                for z in [0, 5, 0xFFFF_FFFF] {
                    let mut memo = FxHashMap::default();
                    rows.push(outs.iter().map(|&o| eval(m, o, &[x, y, z], &mut memo)).collect());
                }
            }
        }
        rows
    }

    /// Instructions of the module's block that `pick` picks.
    fn count(m: &Module, pick: impl Fn(&Op) -> bool) -> usize {
        m.blocks[0].body.iter().filter(|&&i| pick(&m.insts[i as usize].op)).count()
    }

    fn is_bin(op: &Op, want: Bin) -> bool {
        matches!(op, Op::Bin(b, ..) if *b == want)
    }

    /// The module `build` makes of the three lane inputs (each value it gives stored), cleaned
    /// up with [`FOLD`] and [`DEAD`], and with [`INT_OPT`] too; both store the same values for
    /// every edge input.
    fn both(build: impl Fn(&mut Module, usize, [V; 3]) -> Vec<V>) -> (Module, Module) {
        let make = || {
            let Kit { mut m, b, input, store } = kit();
            let op = m.i32(95);
            let ins = [0u32, 1, 2].map(|axis| {
                let axis = m.i32(axis);
                m.call(b, input, vec![op, axis])
            });
            for (n, v) in build(&mut m, b, ins).into_iter().enumerate() {
                let at = m.i32(n as u32);
                m.call(b, store, vec![at, v]);
            }
            m.terminate(b, Term::Ret);
            m
        };
        let (mut base, mut lean) = (make(), make());
        let before = values(&base);
        crate::emit::with_agx_fp16_sat_opt(crate::emit::AgxFp16SatOpt::Off, || {
            base.optimise(FOLD | DEAD);
            lean.optimise(FOLD | DEAD | INT_OPT);
        });
        assert_eq!(values(&base), before, "the base clean-up keeps the values");
        assert_eq!(values(&lean), before, "INT_OPT keeps the values");
        (base, lean)
    }

    /// Masks of bits already known zero go: a byte masked again to a word, a top byte, a
    /// shift amount already below 32 (`v_lshlrev_b32`'s `& 31`), an unsigned minimum's high
    /// bits, `countbits`, a zero-extended byte; a mask of only known-zero bits is 0. A mask
    /// that clears a bit that may be set stays.
    #[test]
    fn masks_of_known_zero_bits_go() {
        let (base, lean) = both(|m, b, [x, y, _]| {
            let k = |m: &mut Module, v: u32| m.i32(v);
            let (ff, ffff, k31, k7, k63) = (k(m, 0xFF), k(m, 0xFFFF), k(m, 31), k(m, 7), k(m, 63));
            let byte = m.bin(b, Bin::And, x, ff);
            let word = m.bin(b, Bin::And, byte, ffff);
            let k24 = k(m, 24);
            let top = m.bin(b, Bin::LShr, x, k24);
            let top_byte = m.bin(b, Bin::And, top, ff);
            let amount = m.bin(b, Bin::And, y, k7);
            let amount = m.bin(b, Bin::And, amount, k31);
            let shifted = m.bin(b, Bin::Shl, x, amount);
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(fty);
            let umin = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
            let k40 = k(m, 40);
            let low = m.call(b, umin, vec![k40, x, k63]);
            let low_masked = m.bin(b, Bin::And, low, k63);
            let fty2 = m.func_ty(i32t, vec![i32t, i32t]);
            let countbits = m.function("dx.op.unaryBits.i32", fty2, Some(Attr::ReadNone), false);
            let ones = m.call(b, countbits, vec![k31, y]);
            let ones_masked = m.bin(b, Bin::And, ones, k63);
            let none = k(m, 0xF);
            let k4 = k(m, 4);
            let high = m.bin(b, Bin::Shl, y, k4);
            let nothing = m.bin(b, Bin::And, high, none);
            let i8t = m.int(8);
            let narrow = m.cast(b, Cast::Trunc, y, i8t);
            let wide = m.cast(b, Cast::ZExt, narrow, i32t);
            let wide_masked = m.bin(b, Bin::And, wide, ff);
            // Stays: bit 7 of `y` may be set.
            let k7f = k(m, 0x7F);
            let kept = m.bin(b, Bin::And, wide, k7f);
            vec![word, top_byte, shifted, low_masked, ones_masked, nothing, wide_masked, kept]
        });
        let ands = |m: &Module| count(m, |op| is_bin(op, Bin::And));
        assert_eq!(ands(&base), 10, "every mask without INT_OPT");
        assert_eq!(ands(&lean), 3, "x & 0xFF, y & 7 and the mask that clears a bit");
    }

    /// `(x << s) >> s` and `(x >> s) << s` are one mask: the 24-bit factors of `v_mul_u32_u24`
    /// and an SDWA byte; with the factor known below 2^24, no mask at all. An arithmetic shift
    /// pair (a sign extension) stays.
    #[test]
    fn shift_pairs_are_one_mask() {
        let (base, lean) = both(|m, b, [x, y, _]| {
            let (k8, k24, k4, kffff) = (m.i32(8), m.i32(24), m.i32(4), m.i32(0xFFFF));
            // v_mul_u32_u24 of `x` and a word of `y`.
            let xs = m.bin(b, Bin::Shl, x, k8);
            let xu24 = m.bin(b, Bin::LShr, xs, k8);
            let word = m.bin(b, Bin::And, y, kffff);
            let ws = m.bin(b, Bin::Shl, word, k8);
            let wu24 = m.bin(b, Bin::LShr, ws, k8);
            let product = m.bin(b, Bin::Mul, xu24, wu24);
            // SDWA byte 0, and the low nibble cleared.
            let bs = m.bin(b, Bin::Shl, x, k24);
            let byte = m.bin(b, Bin::LShr, bs, k24);
            let down = m.bin(b, Bin::LShr, y, k4);
            let aligned = m.bin(b, Bin::Shl, down, k4);
            let sdown = m.bin(b, Bin::AShr, y, k4);
            let saligned = m.bin(b, Bin::Shl, sdown, k4);
            // Stays: a sign extension of the low byte.
            let sx = m.bin(b, Bin::AShr, bs, k24);
            vec![product, byte, aligned, saligned, sx]
        });
        let shifts = |m: &Module| count(m, |op| is_bin(op, Bin::Shl) || is_bin(op, Bin::LShr) || is_bin(op, Bin::AShr));
        assert_eq!(shifts(&base), 11);
        assert_eq!(shifts(&lean), 2, "only the sign extension's pair");
        let ands = |m: &Module| count(m, |op| is_bin(op, Bin::And));
        // x & 0xFFFFFF, y & 0xFFFF (the word's pair and mask are one), x & 0xFF, y & ~0xF twice
        // (no REUSE here).
        assert_eq!(ands(&base), 1);
        assert_eq!(ands(&lean), 5);
    }

    /// A mask that keeps every bit a shift or a truncation reads is left out: the field of a
    /// signed `bfe` of constant width shifted to the top, a mask before a right shift, a mask
    /// before a truncation to a byte.
    #[test]
    fn masks_a_shift_or_truncation_does_not_read_go() {
        let (base, lean) = both(|m, b, [x, y, _]| {
            let (k4, k24, ff, high) = (m.i32(4), m.i32(24), m.i32(0xFF), m.i32(0xFFFF_0000));
            let field = m.bin(b, Bin::LShr, x, k4);
            let field = m.bin(b, Bin::And, field, ff);
            let up = m.bin(b, Bin::Shl, field, k24);
            let signed = m.bin(b, Bin::AShr, up, k24);
            let k16 = m.i32(16);
            let top = m.bin(b, Bin::And, y, high);
            let half = m.bin(b, Bin::LShr, top, k16);
            let i8t = m.int(8);
            let i32t = m.int(32);
            let low = m.bin(b, Bin::And, x, ff);
            let narrow = m.cast(b, Cast::Trunc, low, i8t);
            let back = m.cast(b, Cast::SExt, narrow, i32t);
            vec![signed, half, back]
        });
        let ands = |m: &Module| count(m, |op| is_bin(op, Bin::And));
        assert_eq!(ands(&base), 3);
        assert_eq!(ands(&lean), 0);
    }

    /// Bounds a masked index cannot break are decided: `(x & 0xFF) < 256`, `> 255`, `>= 0`
    /// signed, `== 0x100`, and with the constant on the left; a bound it can reach is kept, and
    /// so is a signed compare of a value whose sign may be set.
    #[test]
    fn bounds_a_masked_value_cannot_break_are_decided() {
        let (base, lean) = both(|m, b, [x, y, _]| {
            let ff = m.i32(0xFF);
            let index = m.bin(b, Bin::And, x, ff);
            let (k256, k255, k0, kbig, kneg) = (m.i32(256), m.i32(255), m.i32(0), m.i32(0x100), m.i32(u32::MAX));
            let i32t = m.int(32);
            let as_int = |m: &mut Module, c: V| m.cast(b, Cast::ZExt, c, i32t);
            let below = m.cmp(b, pred::IULT, index, k256);
            let above = m.cmp(b, pred::IUGT, index, k255);
            let nonneg = m.cmp(b, pred::SGE, index, k0);
            let over_minus_one = m.cmp(b, pred::SGT, index, kneg);
            let equal = m.cmp(b, pred::EQ, index, kbig);
            let left = m.cmp(b, pred::IUGT, k256, index);
            // Kept: the index reaches 255; `y` may be negative.
            let reach = m.cmp(b, pred::IULT, index, k255);
            let sign = m.cmp(b, pred::SGE, y, k0);
            [below, above, nonneg, over_minus_one, equal, left, reach, sign].map(|c| as_int(m, c)).to_vec()
        });
        let cmps = |m: &Module| count(m, |op| matches!(op, Op::Cmp(..)));
        assert_eq!(cmps(&base), 8);
        assert_eq!(cmps(&lean), 2);
    }

    /// Joins and selects of masked values are masked: a guarded write of a byte over a byte
    /// (`select(exec, new, old)` in a divergent block) needs no second mask, in the lanes that
    /// write and in those that keep the old value; a select with an arm that may have high bits
    /// keeps it.
    #[test]
    fn a_guarded_select_of_bytes_is_a_byte() {
        let (base, lean) = both(|m, b, [x, y, z]| {
            let ff = m.i32(0xFF);
            let k5 = m.i32(5);
            let lane = m.cmp(b, pred::EQ, z, k5);
            let new = m.bin(b, Bin::And, x, ff);
            let old = m.bin(b, Bin::And, y, ff);
            let written = m.bin(b, Bin::Xor, new, old);
            let guarded = m.select(b, lane, written, old);
            let again = m.bin(b, Bin::And, guarded, ff);
            let mixed = m.select(b, lane, new, y);
            let kept = m.bin(b, Bin::And, mixed, ff);
            vec![again, kept]
        });
        let ands = |m: &Module| count(m, |op| is_bin(op, Bin::And));
        assert_eq!(ands(&base), 4);
        assert_eq!(ands(&lean), 3, "the mask of the guarded byte goes");
    }

    /// Powers of two: a multiply (wrapping at the sign bit too) is a shift, an unsigned
    /// division a shift, an unsigned remainder a mask; a division by three stays.
    #[test]
    fn powers_of_two_are_shifts_and_masks() {
        let (base, lean) = both(|m, b, [x, y, _]| {
            let (k16, ksign, k3) = (m.i32(16), m.i32(0x8000_0000), m.i32(3));
            let scaled = m.bin(b, Bin::Mul, x, k16);
            let top = m.bin(b, Bin::Mul, ksign, y);
            let rows = m.bin(b, Bin::UDiv, x, k16);
            let col = m.bin(b, Bin::URem, y, k16);
            let third = m.bin(b, Bin::UDiv, x, k3);
            vec![scaled, top, rows, col, third]
        });
        let heavy = |m: &Module| count(m, |op| is_bin(op, Bin::Mul) || is_bin(op, Bin::UDiv) || is_bin(op, Bin::URem));
        assert_eq!(heavy(&base), 5);
        assert_eq!(heavy(&lean), 1, "the division by three");
    }

    /// A truncation and a zero extension back is the value when the truncation dropped only
    /// known zero bits (a word read as a half and widened again), and not otherwise.
    #[test]
    fn a_word_narrowed_and_widened_back_is_itself() {
        let (base, lean) = both(|m, b, [x, y, _]| {
            let kffff = m.i32(0xFFFF);
            let k16 = m.i32(16);
            let word = m.bin(b, Bin::LShr, x, k16);
            let i16t = m.int(16);
            let i32t = m.int(32);
            let half = m.cast(b, Cast::Trunc, word, i16t);
            let back = m.cast(b, Cast::ZExt, half, i32t);
            let low = m.bin(b, Bin::And, y, kffff);
            let any = m.cast(b, Cast::Trunc, y, i16t);
            let other = m.cast(b, Cast::ZExt, any, i32t);
            let sum = m.bin(b, Bin::Add, other, low);
            vec![back, sum]
        });
        let casts = |m: &Module| count(m, |op| matches!(op, Op::Cast(..)));
        assert_eq!(casts(&base), 4);
        assert_eq!(casts(&lean), 2, "the second pair stays");
    }

    /// Without [`FOLD`] the pass does nothing.
    #[test]
    fn nothing_without_fold() {
        let Kit { mut m, b, input, store } = kit();
        let (op, axis, ff) = (m.i32(95), m.i32(0), m.i32(0xFF));
        let x = m.call(b, input, vec![op, axis]);
        let byte = m.bin(b, Bin::And, x, ff);
        let again = m.bin(b, Bin::And, byte, ff);
        let at = m.i32(0);
        m.call(b, store, vec![at, again]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD | INT_OPT);
        assert_eq!(count(&m, |op| is_bin(op, Bin::And)), 2);
    }

    /// Random chains of the integer operations the lowering writes, every pair of edge inputs:
    /// the module with [`INT_OPT`] stores what it stored before.
    #[test]
    fn random_integer_chains_keep_their_values() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        const MASKS: [u32; 10] = [0xFF, 0xFFFF, 0xFF00, 0x7FFF_FFFF, 0xFFFF_FF00, 31, 7, 1, 0xF0, 0xFF_FFFF];
        for _ in 0..48 {
            let picks: Vec<u64> = (0..12 * 4).map(|_| next(1 << 20)).collect();
            both(|m, b, ins| {
                let i8t = m.int(8);
                let i32t = m.int(32);
                let mut vals: Vec<V> = ins.to_vec();
                for step in picks.chunks(4) {
                    let a = vals[step[1] as usize % vals.len()];
                    let c = vals[step[2] as usize % vals.len()];
                    let k = m.i32(MASKS[step[3] as usize % MASKS.len()]);
                    let s = m.i32((step[3] % 31 + 1) as u32);
                    let v = match step[0] % 14 {
                        0 => m.bin(b, Bin::And, a, k),
                        1 => m.bin(b, Bin::Or, a, c),
                        2 => m.bin(b, Bin::Xor, a, c),
                        3 => m.bin(b, Bin::Shl, a, s),
                        4 => m.bin(b, Bin::LShr, a, s),
                        5 => m.bin(b, Bin::AShr, a, s),
                        6 => m.bin(b, Bin::Add, a, c),
                        7 => {
                            let p = m.i32(1 << (step[3] % 32));
                            m.bin(b, Bin::Mul, a, p)
                        }
                        8 => {
                            let t = m.cast(b, Cast::Trunc, a, i8t);
                            m.cast(b, if step[3] % 2 == 0 { Cast::ZExt } else { Cast::SExt }, t, i32t)
                        }
                        9 => {
                            let lane = m.cmp(b, pred::IULT, c, k);
                            m.select(b, lane, a, c)
                        }
                        10 => {
                            let preds = [pred::EQ, pred::NE, pred::IULT, pred::IUGE, pred::SLT, pred::SGE];
                            let cmp = m.cmp(b, preds[step[3] as usize % preds.len()], a, k);
                            m.cast(b, Cast::ZExt, cmp, i32t)
                        }
                        11 => {
                            let t = m.bin(b, Bin::Shl, a, s);
                            m.bin(b, Bin::LShr, t, s)
                        }
                        12 => {
                            let t = m.bin(b, Bin::LShr, a, s);
                            m.bin(b, Bin::Shl, t, s)
                        }
                        _ => {
                            let p = m.i32(1 << (step[3] % 32));
                            m.bin(b, if step[3] % 2 == 0 { Bin::UDiv } else { Bin::URem }, a, p)
                        }
                    };
                    vals.push(v);
                }
                vals.split_off(3)
            });
        }
    }
}
