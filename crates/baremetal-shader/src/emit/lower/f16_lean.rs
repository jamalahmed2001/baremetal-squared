//! Shorter exact f16 RNE narrowing (`Options::f16_lean`, `BAREMETAL_F16_LEAN=1`).

use super::*;

impl Lower<'_> {
    /// RNE f32→f16 via bias/odd for normals and an f32 add of 0.5 for subnormals.
    pub(super) fn narrow16_rne(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let m = &mut self.s.m;
        let abs_mask = m.i32(0x7FFF_FFFF);
        let magnitude = m.bin(c, Bin::And, bits, abs_mask);
        let shift = m.i32(13);
        let top = m.bin(c, Bin::LShr, magnitude, shift);
        let one = m.i32(1);
        let odd = m.bin(c, Bin::And, top, one);
        // Bias + half-ULP-minus-one; retained low bit rounds midpoints to even.
        let bias = m.i32(0x0FFFu32.wrapping_sub(0x3800_0000));
        let normal = m.bin(c, Bin::Add, magnitude, bias);
        let normal = m.bin(c, Bin::Add, normal, odd);
        let normal = m.bin(c, Bin::LShr, normal, shift);
        let overflow_midpoint = m.i32(65_520.0_f32.to_bits());
        let overflow = m.cmp(c, pred::IUGE, magnitude, overflow_midpoint);
        let infinity = m.i32(0x7C00);
        let normal = m.select(c, overflow, infinity, normal);

        let abs = self.as_float(magnitude);
        let half = self.s.m.f32(0.5_f32.to_bits());
        let den = self.s.m.bin(c, Bin::Add, abs, half);
        let den = self.as_int(den);
        let m = &mut self.s.m;
        let half_bits = m.i32(0.5_f32.to_bits());
        let den = m.bin(c, Bin::Sub, den, half_bits);
        let min_normal = m.i32(0x3880_0000);
        let small = m.cmp(c, pred::IULT, magnitude, min_normal);
        let finite_or_inf = m.select(c, small, den, normal);

        let f32_infinity = m.i32(0x7F80_0000);
        let is_nan = m.cmp(c, pred::IUGT, magnitude, f32_infinity);
        let payload_mask = m.i32(0x3FF);
        let payload = m.bin(c, Bin::And, top, payload_mask);
        let quiet_nan = m.i32(0x7E00);
        let nan = m.bin(c, Bin::Or, quiet_nan, payload);
        let result = m.select(c, is_nan, nan, finite_or_inf);
        let k16 = m.i32(16);
        let sign = m.bin(c, Bin::LShr, bits, k16);
        let sign_mask = m.i32(0x8000);
        let sign = m.bin(c, Bin::And, sign, sign_mask);
        m.bin(c, Bin::Or, sign, result)
    }
}
