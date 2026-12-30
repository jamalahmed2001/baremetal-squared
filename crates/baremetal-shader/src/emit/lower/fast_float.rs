//! Exact shortcuts in the existing f32 lowering (`BAREMETAL_SHADER_OPT` bits 2048/4096/8192).
//! Keeps the host float operation wherever NaN, signed zero, or denormal behavior can differ.

use super::*;

const SIGN: u32 = 0x8000_0000;
const EXPONENT: u32 = 0x7f80_0000;

fn flush_bits(bits: u32) -> u32 {
    if bits & EXPONENT == 0 {
        bits & SIGN
    } else {
        bits
    }
}

fn beats_denormals(max: bool, bits: u32) -> bool {
    let magnitude = bits & !SIGN;
    (0x0080_0000..=EXPONENT).contains(&magnitude) && ((bits & SIGN == 0) == max)
}

impl Lower<'_> {
    pub(super) fn min_max3(&mut self, max: bool, a: V, b: V, third: V) -> V {
        let inputs = [a, b, third];
        if !shader_opt::on(shader_opt::MIN_MAX3)
            || inputs.iter().any(|&f| self.s.m.f32_bits(f).is_some())
        {
            let first = self.max_min(max, a, b);
            return self.max_min(max, first, third);
        }

        let [a, b, third] = inputs.map(|f| self.ftz(f));
        let op = if max { 35 } else { 36 };
        let first = self.binary(op, a, b);
        let result = self.binary(op, first, third);
        // DXIL min/max select the number when exactly one input is NaN. Preserve
        // the two operations' order for NaN bits, and correct zero only at the end.
        let [a, b, third, result] = [a, b, third, result].map(|f| self.as_int(f));
        let c = self.cur;
        let m = &mut self.s.m;
        let preferred = m.i32(if max { 0 } else { SIGN });
        let other = m.i32(if max { SIGN } else { 0 });
        let matches = [a, b, third].map(|bits| m.cmp(c, pred::EQ, bits, preferred));
        let either = m.bin(c, Bin::Or, matches[0], matches[1]);
        let any = m.bin(c, Bin::Or, either, matches[2]);
        let wrong_sign = m.cmp(c, pred::EQ, result, other);
        let fix = m.bin(c, Bin::And, wrong_sign, any);
        let result = m.select(c, fix, preferred, result);
        let result = self.as_float(result);
        self.mark_flushed(result)
    }

    pub(super) fn known_ftz(&mut self, f: V) -> Option<V> {
        if !shader_opt::on(shader_opt::FAST_FLUSH) {
            return None;
        }
        if self.flushed_floats.contains(&f) {
            return Some(f);
        }
        let bits = self.s.m.f32_bits(f)?;
        Some(self.s.m.f32(flush_bits(bits)))
    }

    pub(super) fn mark_flushed(&mut self, f: V) -> V {
        if shader_opt::on(shader_opt::FAST_FLUSH) {
            self.flushed_floats.insert(f);
        }
        f
    }

    pub(super) fn known_max_min(&mut self, max: bool, a: V, b: V) -> Option<V> {
        if !shader_opt::on(shader_opt::FAST_MATH) {
            return None;
        }
        let op = if max { 35 } else { 36 };
        if a == b {
            let f = self.ftz(a);
            let result = self.max_min_flushed(max, f, f);
            return Some(self.mark_flushed(result));
        }
        // A normal value or infinity can never activate the two-zero fixup. Keep the
        // operand order, and keep flushing the other input unless the constant always wins.
        for (constant, other, first) in [(a, b, true), (b, a, false)] {
            let Some(bits) = self
                .s
                .m
                .f32_bits(constant)
                .filter(|b| (0x0080_0000..=EXPONENT).contains(&(b & !SIGN)))
            else {
                continue;
            };
            let other = if beats_denormals(max, bits) {
                other
            } else {
                self.ftz(other)
            };
            let (a, b) = if first {
                (constant, other)
            } else {
                (other, constant)
            };
            let result = self.binary(op, a, b);
            return Some(self.mark_flushed(result));
        }
        None
    }

    pub(super) fn known_legacy_mul(&mut self, a: V, b: V) -> Option<V> {
        if !shader_opt::on(shader_opt::FAST_MATH) {
            return None;
        }
        // Zero and denormal operands (exponent bits all zero) always produce +0.0.
        let zero = |f| self.s.m.f32_bits(f).is_some_and(|bits| bits & EXPONENT == 0);
        if zero(a) || zero(b) {
            return Some(self.s.m.f32(0));
        }
        None
    }

    /// Median via DXIL FMin/FMax only (`Options::fast_minmax`).
    pub(super) fn med3_fast_minmax(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        let lo = self.binary(36, a, b);
        let hi = self.binary(35, a, b);
        let t = self.binary(36, hi, third);
        let median = self.binary(35, lo, t);
        let least = self.binary(36, lo, third);
        let ab = self.s.m.cmp(c, pred::UNO, a, b);
        let nan3 = self.s.m.cmp(c, pred::UNO, third, third);
        let nan = self.s.m.bin(c, Bin::Or, ab, nan3);
        self.s.m.select(c, nan, least, median)
    }
}

#[test]
fn flush_and_dominance_keep_the_signed_zero_and_nan_cases() {
    assert_eq!(flush_bits(0x0000_0001), 0);
    assert_eq!(flush_bits(0x807f_ffff), SIGN);
    for bits in [
        0x0080_0000,
        0x8080_0000,
        0x7f80_0000,
        0x7fc0_0001,
        0xff80_0001,
    ] {
        assert_eq!(flush_bits(bits), bits);
    }
    assert!(beats_denormals(true, 0x0080_0000));
    assert!(beats_denormals(false, 0x8080_0000));
    assert!(!beats_denormals(true, 0x8080_0000));
    for bits in [0, SIGN, 0x007f_ffff, 0x7fc0_0001, 0xff80_0001] {
        assert!(!beats_denormals(true, bits));
        assert!(!beats_denormals(false, bits));
    }
}
