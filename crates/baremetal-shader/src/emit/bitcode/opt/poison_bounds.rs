//! [`POISON_BOUNDS`](super::POISON_BOUNDS) (`BAREMETAL_SHADER_POISON_BOUNDS=1`, default off, the
//! Metal host only): fewer false poison sources for EXEC-SSA, by the bits a value may have.
//!
//! [`Module::poison`] calls two kinds of instruction poison by an operand's range: a shift whose
//! amount is not a constant (or an `and` with one) below the width, and a lane read
//! (`waveReadLaneAt`, `quadReadLaneAt`) whose index is not one below the group's lanes. A store
//! of anything such a value reaches marks all memory possibly poison, and then every load, the
//! console wave ticket's atomics and every lane number made from them are too. In
//! `0a5ecfee6b79e13b` that is 26,266 of 37,153 instructions, and EXEC-SSA keeps about 2,100
//! guarded selects it would otherwise read through. The wave64 lowering makes both kinds with
//! indexes that are always in range on a SIMD group of 32:
//!
//! - a cross-row read (`v_permlanex16_b32`) shifts by `(lane & 32) << 0`: `lane <= 31`, so 0;
//! - a read of the first active lane (`v_readlane_b32` of `s_ff1_i32_b64`) reads at
//!   `any ? (lo != 0 ? firstbitlo(lo) : firstbitlo(hi) + 32) : lane` of the ballot `(lo, hi)`:
//!   `hi` is 0 on 32 lanes, so `any` is `lo != 0`, and `firstbitlo` of a value that is not 0 is
//!   at most 31.
//!
//! The bound ([`Module::may_set`]) is the set of bits a value may have, under facts about the
//! conditions of the selects it was reached through: a constant's bits; 31 for
//! `waveGetLaneIndex` and 0 for a ballot's words past the first (the host's 32 lanes); 31 for
//! `firstbitlo(x)` where `x != 0` holds; the exact transfer through `and`, `or`, `xor`, a shift
//! by a constant below the width, an `add` that cannot wrap and `zext`; and for `select(c, a,
//! b)` the bits of `a` where `c` holds and those of `b` where it does not (only the arm a known
//! condition picks). A condition is known from the facts, from a compare of a value whose bits
//! decide it, and through `and` and `or`. Anything else may have every bit. A value whose
//! possible bits are below `n` as a number is below `n`.
//!
//! Only the poison analysis reads the bound, and only for the range of an amount or an index:
//! an amount or index that is itself poison still taints through its operand, as before. The
//! bound holds for whichever arm a select takes, so EXEC-SSA's rewrites (each picks an arm of a
//! guarded select) cannot leave it, and the amounts and indexes keep their operands anyway
//! (they are not total readers). The translation changes only where EXEC-SSA reads a guarded
//! value through, where the old value is never seen. Proof: `scripts/formal/poison_bounds/check.py`.

use std::cell::Cell;

use super::super::{Bin, Cast, Module, Op, Ty, V, pred};

/// Most instructions one bound follows (past it: every bit).
const BUDGET: u32 = 512;
/// Most selects deep one bound splits on.
const DEPTH: u32 = 24;
/// Lanes of a host SIMD group (Metal: always 32).
const HOST_LANES: u64 = 32;
/// `dx.op.unaryBits` opcode of `FirstbitLo`.
const FIRSTBIT_LO: u64 = 32;

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
}

/// `f` with the bounds on (`on`) for [`Module::poison`] on this thread.
pub(super) fn with<R>(on: bool, f: impl FnOnce() -> R) -> R {
    // (restored on a budget unwind too: `crate::budget` leaves through `resume_unwind`)
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ON.set(self.0);
        }
    }
    let _restore = Restore(ON.replace(on));
    f()
}

/// Conditions known to hold (`true`) or not (`false`) where a value is read.
type Facts = Vec<(V, bool)>;

impl Module {
    /// With [`POISON_BOUNDS`](super::POISON_BOUNDS) on: whether the shift amount `by` of the
    /// integer type `ty` is below its width by the bits it may have.
    pub(super) fn bounded_shift(&self, ty: Ty, by: V) -> bool {
        ON.get()
            && self
                .int_bits(ty)
                .is_some_and(|bits| self.below(by, u64::from(bits)))
    }

    /// With [`POISON_BOUNDS`](super::POISON_BOUNDS) on: whether the lane read `f(args)` reads
    /// by an index below its group's lanes (32 for `waveReadLaneAt`, 4 for `quadReadLaneAt`).
    pub(super) fn bounded_lane_read(&self, f: u32, args: &[V]) -> bool {
        let name = &self.funcs[f as usize].name;
        let lanes = if name.starts_with("dx.op.waveReadLaneAt.") {
            HOST_LANES
        } else if name.starts_with("dx.op.quadReadLaneAt.") {
            4
        } else {
            return false;
        };
        ON.get() && args.get(2).is_some_and(|&index| self.below(index, lanes))
    }

    /// Whether `v` is below `n` (a power of two at most 2^63) by the bits it may have.
    fn below(&self, v: V, n: u64) -> bool {
        let mut budget = BUDGET;
        let set = self.may_set(v, &mut Facts::new(), DEPTH, &mut budget);
        set < n
    }

    /// The bits `v` may have set (a superset) where `facts` hold, within its width; every bit
    /// when unknown or past `budget`.
    pub(super) fn may_set(&self, v: V, facts: &mut Facts, depth: u32, budget: &mut u32) -> u64 {
        if let Some((_, k)) = self.int_k(v) {
            return k;
        }
        let V::Inst(i) = v else { return u64::MAX };
        let inst = &self.insts[i as usize];
        let Some(bits) = self.int_bits(inst.ty).filter(|&b| b <= 64) else {
            return u64::MAX;
        };
        let all = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let Some(left) = budget.checked_sub(1) else {
            return all;
        };
        *budget = left;
        let constant = |s: V| {
            self.int_k(s)
                .map(|(_, k)| k)
                .filter(|&k| k < u64::from(bits))
        };
        let set = match inst.op {
            Op::Call(f, ref args) => match self.funcs[f as usize].name.as_str() {
                "dx.op.waveGetLaneIndex" => HOST_LANES - 1,
                // (the 32-bit overload only: a 64-bit operand's first bit can be 63)
                "dx.op.unaryBits.i32"
                    if args.first().and_then(|&op| self.int_k(op)).map(|(_, k)| k)
                        == Some(FIRSTBIT_LO)
                    && bits == 32 =>
                {
                    match args.get(1) {
                        Some(&x) if self.nonzero(x, facts) => 31,
                        _ => all,
                    }
                }
                _ => all,
            },
            // A ballot's words past the first hold lanes 32 and up, which a SIMD group of 32
            // does not have.
            Op::Extract(V::Inst(j), k) if k >= 1 && self.is_call(j, "dx.op.waveActiveBallot") => 0,
            Op::Bin(Bin::And, a, b) => {
                self.may_set(a, facts, depth, budget) & self.may_set(b, facts, depth, budget)
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                self.may_set(a, facts, depth, budget) | self.may_set(b, facts, depth, budget)
            }
            Op::Bin(Bin::Shl, a, s) => match constant(s) {
                Some(k) => self.may_set(a, facts, depth, budget) << k,
                None => all,
            },
            Op::Bin(Bin::LShr, a, s) => match constant(s) {
                Some(k) => (self.may_set(a, facts, depth, budget) & all) >> k,
                None => all,
            },
            Op::Bin(Bin::Add, a, b) => {
                let x = self.may_set(a, facts, depth, budget) & all;
                let y = self.may_set(b, facts, depth, budget) & all;
                // (no wrap: the sum is at most `x + y`, so it has no bit above that one's top bit)
                match x.checked_add(y).filter(|&s| s <= all) {
                    Some(0) => 0,
                    Some(s) => u64::MAX >> s.leading_zeros(),
                    None => all,
                }
            }
            Op::Select(c, a, b) => match self.truth(c, facts, depth, budget) {
                Some(true) => self.may_set(a, facts, depth, budget),
                Some(false) => self.may_set(b, facts, depth, budget),
                None if depth == 0 => all,
                None => {
                    let mark = facts.len();
                    self.assume(c, true, facts, depth - 1, budget);
                    let x = self.may_set(a, facts, depth - 1, budget);
                    facts.truncate(mark);
                    self.assume(c, false, facts, depth - 1, budget);
                    let y = self.may_set(b, facts, depth - 1, budget);
                    facts.truncate(mark);
                    x | y
                }
            },
            Op::Cast(Cast::ZExt, a) => self.may_set(a, facts, depth, budget),
            _ => all,
        };
        set & all
    }

    fn is_call(&self, i: u32, name: &str) -> bool {
        matches!(self.insts[i as usize].op, Op::Call(f, _) if self.funcs[f as usize].name == name)
    }

    /// Whether `x != 0` where `facts` hold: a known `x != 0` (or `0 != x`, or a false `x == 0`).
    fn nonzero(&self, x: V, facts: &Facts) -> bool {
        let zero = |v: V| self.int_k(v).is_some_and(|(_, k)| k == 0);
        let says = |c: V| match c {
            V::Inst(j) => match self.insts[j as usize].op {
                Op::Cmp(p @ (pred::NE | pred::EQ), a, b)
                    if (a == x && zero(b)) || (b == x && zero(a)) =>
                {
                    Some(p == pred::NE)
                }
                _ => None,
            },
            _ => None,
        };
        facts.iter().any(|&(c, holds)| says(c) == Some(holds))
    }

    /// Whether the condition `c` holds where `facts` do: `Some` when known.
    fn truth(&self, c: V, facts: &mut Facts, depth: u32, budget: &mut u32) -> Option<bool> {
        if let Some(&(_, holds)) = facts.iter().find(|f| f.0 == c) {
            return Some(holds);
        }
        if let Some((1, k)) = self.int_k(c) {
            return Some(k == 1);
        }
        let V::Inst(j) = c else { return None };
        let left = budget.checked_sub(1)?;
        *budget = left;
        match self.insts[j as usize].op {
            Op::Cmp(p @ (pred::EQ | pred::NE), a, b) => {
                // equal is known false when one side has a bit the other cannot have, and known
                // true when both are the same constant (0 included: no bit possible)
                let (x, y) = (
                    self.may_set(a, facts, depth, budget),
                    self.may_set(b, facts, depth, budget),
                );
                let exact = |v: V, set: u64| self.int_k(v).map(|(_, k)| k) == Some(set) || set == 0;
                let equal = if exact(a, x) && exact(b, y) {
                    Some(x == y)
                } else if (x & !y) != 0 && exact(a, x) || (y & !x) != 0 && exact(b, y) {
                    Some(false)
                } else {
                    None
                };
                equal.map(|e| e == (p == pred::EQ))
            }
            Op::Bin(Bin::Or, a, b) if self.is_bool(c) => {
                match (
                    self.truth(a, facts, depth, budget),
                    self.truth(b, facts, depth, budget),
                ) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                }
            }
            Op::Bin(Bin::And, a, b) if self.is_bool(c) => {
                match (
                    self.truth(a, facts, depth, budget),
                    self.truth(b, facts, depth, budget),
                ) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn is_bool(&self, v: V) -> bool {
        matches!(v, V::Inst(j) if self.int_bits(self.insts[j as usize].ty) == Some(1))
    }

    /// Adds to `facts` that `c` is `holds`, and what follows through `and` and `or`: both terms
    /// of a true `and` or a false `or`, and the one term of a true `or` whose other is false.
    fn assume(&self, c: V, holds: bool, facts: &mut Facts, depth: u32, budget: &mut u32) {
        facts.push((c, holds));
        let V::Inst(j) = c else { return };
        if !self.is_bool(c) || depth == 0 {
            return;
        }
        match (&self.insts[j as usize].op, holds) {
            (&Op::Bin(Bin::And, a, b), true) | (&Op::Bin(Bin::Or, a, b), false) => {
                self.assume(a, holds, facts, depth - 1, budget);
                self.assume(b, holds, facts, depth - 1, budget);
            }
            (&Op::Bin(Bin::Or, a, b), true) => {
                if self.truth(b, facts, depth - 1, budget) == Some(false) {
                    self.assume(a, true, facts, depth - 1, budget);
                } else if self.truth(a, facts, depth - 1, budget) == Some(false) {
                    self.assume(b, true, facts, depth - 1, budget);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Module, Op, Term, V, pred};
    use super::super::{DEAD, EXEC_SSA, POISON_BOUNDS};
    use super::with;

    /// A module with a body block, the lane index and the functions the cases call.
    struct Kit {
        m: Module,
        b: usize,
        lane: V,
        reads: V,
        writes: V,
        ballot: V,
        bits: V,
        read_lane: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1 = m.int(1);
        let void = m.void();
        let two = m.func_ty(i32t, vec![i32t, i32t]);
        let three = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let one = m.func_ty(i32t, vec![i32t]);
        let four = m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);
        let vote = m.func_ty(four, vec![i32t, i1]);
        let reads = m.function("dx.op.bufferLoad.i32", two, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", two, Some(Attr::NoUnwind), false);
        let index = m.function("dx.op.waveGetLaneIndex", one, Some(Attr::ReadNone), false);
        let ballot = m.function("dx.op.waveActiveBallot", vote, Some(Attr::NoUnwind), false);
        let bits = m.function("dx.op.unaryBits.i32", two, Some(Attr::ReadNone), false);
        let read_lane = m.function(
            "dx.op.waveReadLaneAt.i32",
            three,
            Some(Attr::NoUnwind),
            false,
        );
        let main = m.func_ty(void, vec![]);
        m.function("main", main, None, true);
        let b = m.new_block();
        let op = m.i32(111);
        let lane = m.call(b, index, vec![op]);
        Kit {
            m,
            b,
            lane,
            reads,
            writes,
            ballot,
            bits,
            read_lane,
        }
    }

    /// `(lane & 32) << 0`, the cross-row amount of the wave64 lowering.
    fn cross_row(k: &mut Kit) -> V {
        let (k32, k0) = (k.m.i32(32), k.m.i32(0));
        let and = k.m.bin(k.b, Bin::And, k.lane, k32);
        k.m.bin(k.b, Bin::Shl, and, k0)
    }

    /// The first-lane index of the wave64 lowering over the ballot of `cond`:
    /// `any ? (lo != 0 ? firstbitlo(lo) : firstbitlo(hi) + 32) : lane`, with `hi` the ballot's
    /// second word, or `hi_from` in its place.
    fn first_lane(k: &mut Kit, hi_from: Option<V>) -> V {
        let b = k.b;
        let (zero, one, k32, op_ballot, op_lo) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(32),
            k.m.i32(116),
            k.m.i32(32),
        );
        let cond = k.m.call(b, k.reads, vec![one, one]);
        let cond = k.m.cmp(b, pred::NE, cond, zero);
        let vote = k.m.call(b, k.ballot, vec![op_ballot, cond]);
        let lo = k.m.extract(b, vote, 0);
        let hi = hi_from.unwrap_or_else(|| k.m.extract(b, vote, 1));
        let (lo_any, hi_any) = (
            k.m.cmp(b, pred::NE, lo, zero),
            k.m.cmp(b, pred::NE, hi, zero),
        );
        let any = k.m.bin(b, Bin::Or, lo_any, hi_any);
        let first_lo = k.m.call(b, k.bits, vec![op_lo, lo]);
        let first_hi = k.m.call(b, k.bits, vec![op_lo, hi]);
        let first_hi = k.m.bin(b, Bin::Add, first_hi, k32);
        let inner = k.m.select(b, lo_any, first_lo, first_hi);
        k.m.select(b, any, inner, k.lane)
    }

    fn shift_ok(k: &Kit, by: V) -> bool {
        let i32t = k.m.type_of(by);
        with(true, || k.m.bounded_shift(i32t, by))
    }

    fn lane_read_ok(k: &mut Kit, index: V) -> bool {
        let (b, one) = (k.b, k.m.i32(1));
        let x = k.m.call(b, k.reads, vec![one, one]);
        let op = k.m.i32(117);
        let read = k.m.call(b, k.read_lane, vec![op, x, index]);
        let V::Inst(i) = read else { unreachable!() };
        let Op::Call(f, args) = k.m.insts[i as usize].op.clone() else {
            unreachable!()
        };
        let on = with(true, || k.m.bounded_lane_read(f, &args));
        assert!(
            !k.m.bounded_lane_read(f, &args),
            "off unless the switch is on"
        );
        on
    }

    #[test]
    fn the_cross_row_amount_of_a_host_lane_is_zero() {
        let mut k = kit();
        let by = cross_row(&mut k);
        assert!(shift_ok(&k, by));
        assert!(!k.m.bounded_shift(k.m.type_of(by), by), "off by default");
    }

    #[test]
    fn amounts_out_of_range_stay_poison_sources() {
        let mut k = kit();
        let (b, one, k31, k32, k63) = (k.b, k.m.i32(1), k.m.i32(31), k.m.i32(32), k.m.i32(63));
        let lane = k.lane;
        let masked = k.m.bin(b, Bin::And, lane, k63);
        assert!(shift_ok(&k, masked), "lane & 63 is a lane, below 32");
        let doubled = k.m.bin(b, Bin::Shl, lane, one);
        assert!(!shift_ok(&k, doubled), "2 * lane reaches 62");
        let plus = k.m.bin(b, Bin::Add, lane, one);
        assert!(!shift_ok(&k, plus), "lane + 1 reaches 32");
        let minus = k.m.bin(b, Bin::Sub, lane, one);
        assert!(!shift_ok(&k, minus), "lane - 1 wraps");
        let or = k.m.bin(b, Bin::Or, lane, k32);
        assert!(!shift_ok(&k, or), "lane | 32");
        let read = k.m.call(b, k.reads, vec![one, one]);
        let anded = k.m.bin(b, Bin::And, read, k31);
        let sum = k.m.bin(b, Bin::Add, anded, lane);
        assert!(!shift_ok(&k, sum), "31 + 31 is 62");
    }

    #[test]
    fn the_first_lane_index_is_a_lane() {
        let mut k = kit();
        let index = first_lane(&mut k, None);
        assert!(lane_read_ok(&mut k, index));
        // a second word that may have bits: past the group
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let hi = k.m.call(k.b, k.reads, vec![two, one]);
        let index = first_lane(&mut k, Some(hi));
        assert!(!lane_read_ok(&mut k, index));
        // `firstbitlo(lo)` where `lo` may be 0 is -1
        let mut k = kit();
        let (zero, one, op_lo) = (k.m.i32(0), k.m.i32(1), k.m.i32(32));
        let cond = k.m.call(k.b, k.reads, vec![one, one]);
        let cond = k.m.cmp(k.b, pred::NE, cond, zero);
        let vote = k.m.call(k.b, k.ballot, vec![op_lo, cond]);
        let lo = k.m.extract(k.b, vote, 0);
        let first = k.m.call(k.b, k.bits, vec![op_lo, lo]);
        assert!(!lane_read_ok(&mut k, first));
    }

    /// EXEC-SSA reads `select(g, x + 1, old)` through for a reader under `g` with the switch on
    /// when `x` is shifted by a cross-row amount; without the switch the shift is a poison
    /// source and the select stays.
    fn reads_through(passes: u32) -> bool {
        let mut k = kit();
        let b = k.b;
        let (zero, one, two, ones) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(u32::MAX));
        let by = cross_row(&mut k);
        let x = k.m.bin(b, Bin::LShr, ones, by);
        let old = k.m.call(b, k.reads, vec![two, one]);
        let p = k.m.call(b, k.reads, vec![zero, zero]);
        let g = k.m.cmp(b, pred::NE, p, zero);
        let new1 = k.m.bin(b, Bin::Add, x, one);
        let r1 = k.m.select(b, g, new1, old);
        let new2 = k.m.bin(b, Bin::Mul, r1, two);
        let r2 = k.m.select(b, g, new2, old);
        k.m.call(b, k.writes, vec![r2, one]);
        k.m.terminate(b, Term::Ret);
        k.m.optimise(EXEC_SSA | DEAD | passes);
        let mul = k.m.blocks[b]
            .body
            .iter()
            .find_map(|&i| match k.m.insts[i as usize].op {
                Op::Bin(Bin::Mul, a, _) => Some(a),
                _ => None,
            });
        matches!(mul, Some(V::Inst(i)) if matches!(k.m.insts[i as usize].op, Op::Bin(Bin::Add, ..)))
    }

    #[test]
    fn exec_ssa_reads_through_a_value_shifted_by_a_lane_bound() {
        assert!(!reads_through(0));
        assert!(reads_through(POISON_BOUNDS));
    }
}
