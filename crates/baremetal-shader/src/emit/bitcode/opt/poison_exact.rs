//! [`POISON_EXACT`](super::POISON_EXACT) (Wave 12 W12-170, `BAREMETAL_SHADER_POISON_EXACT=1`,
//! default off, the Metal host only): fewer values that [`Module::poison`] calls possibly poison,
//! so [`EXEC_SSA`](super::EXEC_SSA) reads more guarded writes through.
//!
//! EXEC-SSA never rewrites a reader to a value that may be poison. The analysis is a taint, and
//! three of its sources are not poison:
//!
//! - **An `undef` placeholder of a resource call.** DXIL passes `undef` for an operand a call
//!   does not use: a raw buffer's element offset, a 2D texture's third coordinate, absent
//!   offsets, a buffer's mip level. Every texture, buffer and size read of a translated program
//!   has one, so each result was poison to the analysis, and so was all arithmetic on it. A
//!   resource call is opaque to the driver's optimiser: it gives memory or texel contents, never
//!   LLVM poison, whatever value the placeholder takes. The rule covers only `undef` literals
//!   of the calls in [`opaque_resource_call`]. A computed operand that may be poison still
//!   taints the result.
//! - **A float-to-integer conversion that the lowering bounds by its bits.** `v_cvt_i32_f32` and
//!   `v_cvt_u32_f32` convert `select(out, 0.0, a)`, where `out` is a disjunction of signed and
//!   unsigned compares of `a`'s bits against the edges of the range ("even the unselected cast
//!   must be defined"). Every leaf `cmp(p, b, k)` of `out` with `b` the bits of `a` (one is a
//!   bitcast of the other) and `p` one of `sge`, `sgt`, `uge` and `ugt` names a set of bits that
//!   `a` cannot have where the select reads it. The cast is defined when every bit pattern left
//!   converts in range ([`converts_in_range`]), and so is the literal. Other leaves only pick
//!   the literal more often.
//! - **A lane read by an index below 32.** `waveReadLaneAt` with an index that is a constant
//!   below 32 or an `and` with one stays inside the host's wave of 32 lanes. Metal SIMD groups
//!   always have 32 lanes, which is why the pass runs on the Metal host only
//!   ([`host_passes`](super::host_passes)). The value read from an inactive lane is unspecified
//!   but defined (Metal's `simd_shuffle` and DXIL give an undefined *value*, not undefined
//!   behaviour). The same holds for `quadReadLaneAt` with an index below 4.
//!
//! The second rule depends on how its instructions relate: the compares must test the very
//! bits that the select converts. EXEC-SSA rewrites a reader lane by lane, so a rewrite of
//! one of these instructions could break that link where its value is unseen. That would let
//! the cast make poison there. [`Module::range_anchors`] lists those instructions, and
//! EXEC-SSA leaves their operands as they are. Every other pass changes an instruction only
//! into one with the same value in every lane, which keeps the link. Proof:
//! `scripts/formal/poison_exact/check.py`.

use super::super::{Bin, Cast, Const, Module, Op, TypeDef, V, pred};

/// Inclusive ranges of 32-bit patterns.
type Set = Vec<(u32, u32)>;

/// The `f32` bit patterns whose conversion toward zero fits in `i32` (`fptosi` defined):
/// `-2^31 <= trunc(x) < 2^31`, NaN excluded. `0x4EFF_FFFF` is the largest float below 2^31;
/// `0xCF00_0000` is -2^31.
pub(crate) const SIGNED_IN_RANGE: [(u32, u32); 2] = [(0, 0x4EFF_FFFF), (0x8000_0000, 0xCF00_0000)];
/// The `f32` bit patterns whose conversion toward zero fits in `u32` (`fptoui` defined):
/// `-1 < x < 2^32`, NaN excluded. `0xBF7F_FFFF` is the float just above -1.
pub(crate) const UNSIGNED_IN_RANGE: [(u32, u32); 2] = [(0, 0x4F7F_FFFF), (0x8000_0000, 0xBF7F_FFFF)];

/// The bits `b` with `cmp(p, b, k)` true, for `p` one of `sge`, `sgt`, `uge` and `ugt`.
pub(crate) fn excluded(p: u8, k: u32) -> Option<Set> {
    let unsigned_from = |lo: u32| vec![(lo, u32::MAX)];
    let signed_from = |lo: u32| {
        if (lo as i32) >= 0 { vec![(lo, 0x7FFF_FFFF)] } else { vec![(0, 0x7FFF_FFFF), (lo, u32::MAX)] }
    };
    Some(match p {
        pred::IUGE => unsigned_from(k),
        pred::IUGT if k == u32::MAX => Vec::new(),
        pred::IUGT => unsigned_from(k + 1),
        pred::SGE => signed_from(k),
        pred::SGT if k == 0x7FFF_FFFF => Vec::new(),
        pred::SGT => signed_from(k.wrapping_add(1)),
        _ => return None,
    })
}

/// Whether every 32-bit pattern outside the union of `out` lies in `fits`.
pub(crate) fn converts_in_range(out: &[(u32, u32)], fits: &[(u32, u32)]) -> bool {
    let mut out = out.to_vec();
    out.sort_unstable();
    // Walk the gaps between the excluded ranges: each gap must fit.
    let mut next: u64 = 0;
    let gap_fits = |lo: u64, hi: u64| fits.iter().any(|&(a, b)| u64::from(a) <= lo && hi <= u64::from(b));
    for (lo, hi) in out {
        let (lo, hi) = (u64::from(lo), u64::from(hi));
        if lo > next && !gap_fits(next, lo - 1) {
            return false;
        }
        next = next.max(hi + 1);
    }
    next > u64::from(u32::MAX) || gap_fits(next, u64::from(u32::MAX))
}

/// Whether `name` is a resource access: a call the driver's optimiser cannot see into, whose
/// result is memory or texel contents (or nothing).
pub(crate) fn opaque_resource_call(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("dx.op.") else { return false };
    let class = rest.split('.').next().unwrap_or(rest);
    matches!(
        class,
        "rawBufferLoad"
            | "bufferLoad"
            | "textureLoad"
            | "rawBufferStore"
            | "bufferStore"
            | "textureStore"
            | "getDimensions"
            | "cbufferLoadLegacy"
            | "calculateLOD"
            | "atomicBinOp"
            | "atomicCompareExchange"
    ) || class.starts_with("sample")
        || class.starts_with("textureGather")
}

impl Module {
    /// Whether the operand `v` of the call `f` is an `undef` placeholder that leaves the result
    /// defined (see the module documentation).
    pub(super) fn placeholder(&self, f: u32, v: V) -> bool {
        let undef = matches!(v, V::Const(k) if matches!(self.consts[k as usize].1, Const::Undef));
        undef && opaque_resource_call(&self.funcs[f as usize].name)
    }

    /// Whether the lane read `f(args)` reads by an index inside a wave of 32 lanes (a quad
    /// read: of 4), so only an inactive source lane can leave its value unspecified.
    pub(super) fn lane_read_in_range(&self, f: u32, args: &[V]) -> bool {
        let name = &self.funcs[f as usize].name;
        let lanes = if name.starts_with("dx.op.waveReadLaneAt.") {
            32
        } else if name.starts_with("dx.op.quadReadLaneAt.") {
            4
        } else {
            return false;
        };
        let Some(&index) = args.get(2) else { return false };
        let small = |v: V| self.int_k(v).is_some_and(|(_, k)| k < lanes);
        small(index)
            || matches!(index, V::Inst(i) if matches!(self.insts[i as usize].op,
                Op::Bin(Bin::And, a, b) if small(a) || small(b)))
    }

    /// For the float-to-integer cast `op` of `src` to the type of instruction `cast`: the
    /// instructions of a bit-bounded operand (see the module documentation), or `None` when
    /// the bounds do not prove the conversion in range.
    pub(super) fn bounded_conversion(&self, cast: u32, op: Cast, src: V) -> Option<Vec<u32>> {
        if self.int_bits(self.insts[cast as usize].ty) != Some(32) {
            return None;
        }
        let fits: &[(u32, u32)] = match op {
            Cast::FpToSi => &SIGNED_IN_RANGE,
            Cast::FpToUi => &UNSIGNED_IN_RANGE,
            _ => return None,
        };
        let V::Inst(s) = src else { return None };
        let Op::Select(out, lit, a) = self.insts[s as usize].op else { return None };
        if !matches!(self.types[self.type_of(a).0 as usize], TypeDef::Float) {
            return None;
        }
        let V::Const(k) = lit else { return None };
        let Const::Float(z) = self.consts[k as usize].1 else { return None };
        if !fits.iter().any(|&(lo, hi)| lo <= z && z <= hi) {
            return None;
        }
        // The bits of `a`: `a` is a bitcast of them, or they are a bitcast of `a`.
        let bitcast_of = |v: V| match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => Some((i, x)),
                _ => None,
            },
            _ => None,
        };
        let mut anchors = vec![s];
        let a_bits = bitcast_of(a);
        // Leaves of `out` that compare the bits of `a` against a constant.
        let mut removed: Set = Vec::new();
        let mut stack = vec![out];
        let mut budget = 16u32;
        while let Some(c) = stack.pop() {
            budget = budget.checked_sub(1)?;
            let V::Inst(ci) = c else { continue };
            match self.insts[ci as usize].op {
                Op::Bin(Bin::Or, x, y) if self.int_bits(self.insts[ci as usize].ty) == Some(1) => {
                    anchors.push(ci);
                    stack.extend([x, y]);
                }
                Op::Cmp(p, b, k) => {
                    let Some((32, k)) = self.int_k(k) else { continue };
                    let tests_a = match (a_bits, bitcast_of(b)) {
                        (Some((_, x)), _) if x == b => a_bits.map(|(i, _)| i),
                        (_, Some((i, y))) if y == a => Some(i),
                        _ => None,
                    };
                    let (Some(link), Some(set)) = (tests_a, excluded(p, k as u32)) else { continue };
                    anchors.extend([ci, link]);
                    removed.extend(set);
                }
                _ => {}
            }
        }
        (!removed.is_empty() && converts_in_range(&removed, fits)).then_some(anchors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv_si(bits: u32) -> bool {
        let x = f32::from_bits(bits);
        !x.is_nan() && x.trunc() >= -2_147_483_648.0 && x < 2_147_483_648.0
    }
    fn conv_ui(bits: u32) -> bool {
        let x = f32::from_bits(bits);
        !x.is_nan() && x > -1.0 && x < 4_294_967_296.0
    }

    /// The range tables are exactly the patterns that convert (checked at every edge and a
    /// stride of the whole space).
    #[test]
    fn range_tables_match_the_conversions() {
        let within = |t: &[(u32, u32)], b: u32| t.iter().any(|&(lo, hi)| lo <= b && b <= hi);
        let mut probes: Vec<u32> = (0..=u32::MAX).step_by(65_521).collect();
        for &(lo, hi) in SIGNED_IN_RANGE.iter().chain(&UNSIGNED_IN_RANGE) {
            for e in [lo, hi] {
                probes.extend([e.wrapping_sub(1), e, e.wrapping_add(1)]);
            }
        }
        probes.extend([0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0000, 0x8000_0000]);
        for b in probes {
            assert_eq!(within(&SIGNED_IN_RANGE, b), conv_si(b), "si {b:#x}");
            assert_eq!(within(&UNSIGNED_IN_RANGE, b), conv_ui(b), "ui {b:#x}");
        }
    }

    /// The lowering's own bounds (`v_cvt_i32_f32`, `v_cvt_u32_f32`) prove the conversion; a
    /// bound one pattern looser, or a compare of the other signedness, does not.
    #[test]
    fn the_lowerings_bounds_prove_and_looser_ones_do_not() {
        let set = |a: (u8, u32), b: (u8, u32)| {
            let mut s = excluded(a.0, a.1).unwrap();
            s.extend(excluded(b.0, b.1).unwrap());
            s
        };
        let si = set((pred::SGE, 0x4f00_0000), (pred::IUGE, 0xcf00_0001));
        let ui = set((pred::SGE, 0x4f80_0000), (pred::IUGE, 0xbf80_0000));
        assert!(converts_in_range(&si, &SIGNED_IN_RANGE));
        assert!(converts_in_range(&ui, &UNSIGNED_IN_RANGE));
        assert!(!converts_in_range(&ui, &SIGNED_IN_RANGE));
        assert!(!converts_in_range(&si, &UNSIGNED_IN_RANGE));
        for bad in [
            set((pred::SGE, 0x4f00_0001), (pred::IUGE, 0xcf00_0001)),
            set((pred::SGE, 0x4f00_0000), (pred::IUGE, 0xcf00_0002)),
            set((pred::IUGE, 0xcf00_0001), (pred::IUGE, 0xcf00_0001)),
            set((pred::SGT, 0x4f00_0000), (pred::IUGE, 0xcf00_0001)),
            set((pred::SGE, 0x4f00_0000), (pred::IUGT, 0xcf00_0001)),
        ] {
            assert!(!converts_in_range(&bad, &SIGNED_IN_RANGE), "{bad:x?}");
        }
        // Wider exclusions only drop more patterns: an unsigned upper edge drops every
        // negative, a signed lower edge with the sign bit set every positive.
        assert!(converts_in_range(&set((pred::IUGE, 0x4f00_0000), (pred::IUGE, 0xcf00_0001)), &SIGNED_IN_RANGE));
        assert!(converts_in_range(&set((pred::SGE, 0x4f00_0000), (pred::SGE, 0xcf00_0001)), &SIGNED_IN_RANGE));
        assert!(converts_in_range(&set((pred::SGT, 0x4eff_ffff), (pred::IUGT, 0xcf00_0000)), &SIGNED_IN_RANGE));
        assert!(!converts_in_range(&excluded(pred::SGE, 0x4f00_0000).unwrap(), &SIGNED_IN_RANGE));
        assert!(converts_in_range(&excluded(pred::IUGE, 0).unwrap(), &[]));
    }

    #[test]
    fn resource_calls_only() {
        for yes in ["dx.op.rawBufferLoad.f32", "dx.op.sampleLevel.f32", "dx.op.textureGather.f32", "dx.op.getDimensions"] {
            assert!(opaque_resource_call(yes), "{yes}");
        }
        for no in ["dx.op.unary.f32", "dx.op.tertiary.i32", "dx.op.waveReadLaneFirst.i32", "dx.op.waveReadLaneAt.i32", "llvm.foo", "dx.op.quadOp.f32"] {
            assert!(!opaque_resource_call(no), "{no}");
        }
    }
}
