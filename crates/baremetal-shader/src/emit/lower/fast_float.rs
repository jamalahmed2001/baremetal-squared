//! Exact shortcuts in the existing f32 lowering. Keep the host float operation where its
//! NaN result, signed zero, or treatment of a denormal can affect the output.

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
        // This lowering compares against zero as a float. Exponent-zero nonzero values
        // still depend on the host denormal mode, so only shortcut the two literal zeros.
        let zero = |f| self.s.m.f32_bits(f).is_some_and(|bits| bits & !SIGN == 0);
        if zero(a) || zero(b) {
            return Some(self.s.m.f32(0));
        }
        None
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
