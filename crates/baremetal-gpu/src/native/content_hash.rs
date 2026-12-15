//! A fast content hash for telling whether texture memory changed (not cryptographic).
//!
//! Texture sync hashes hundreds of MiB of title memory a second. Change detection needs no
//! collision resistance against an adversary, only a negligible chance of two different contents
//! hashing alike. On Apple Silicon (`target_feature = "aes"`), uses 4-lane ARMv8 crypto AES
//! rounds over 64-byte blocks; elsewhere falls back to four 64-bit multiply-rotate lanes over
//! 32-byte blocks.
//!
//! The result does not depend on how the input is split across `update` calls.

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;

/// A 128-bit content hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hash([u64; 2]);

impl Hash {
    #[cfg(test)]
    pub fn as_u64(&self) -> u64 {
        self.0[0]
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_aes() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static HAS: AtomicU8 = AtomicU8::new(0);
    match HAS.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let detected = std::arch::is_aarch64_feature_detected!("aes");
            HAS.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

/// The hash of `bytes` in one call.
pub fn hash(bytes: &[u8]) -> Hash {
    let mut h = Hasher::new();
    h.update(bytes);
    h.finalize()
}

#[derive(Clone)]
pub struct Hasher {
    lanes: [u64; 8],
    pending: [u8; 64],
    pending_len: usize,
    total: u64,
    aes: bool,
}

impl Default for Hasher {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn round(acc: u64, word: u64) -> u64 {
    acc.wrapping_add(word.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn aes_blocks(lanes: &mut [u64; 8], ptr: *const u8, count: usize) {
    use std::arch::aarch64::{vaeseq_u8, vaesmcq_u8, vld1q_u8, vst1q_u8};
    // SAFETY: `lanes` holds 8 `u64`s (64 bytes), and `ptr` has `count * 64` readable bytes.
    unsafe {
        let lp = lanes.as_mut_ptr().cast::<u8>();
        let mut s0 = vld1q_u8(lp);
        let mut s1 = vld1q_u8(lp.add(16));
        let mut s2 = vld1q_u8(lp.add(32));
        let mut s3 = vld1q_u8(lp.add(48));
        for i in 0..count {
            let p = ptr.add(i * 64);
            let d0 = vld1q_u8(p);
            let d1 = vld1q_u8(p.add(16));
            let d2 = vld1q_u8(p.add(32));
            let d3 = vld1q_u8(p.add(48));
            s0 = vaesmcq_u8(vaeseq_u8(s0, d0));
            s1 = vaesmcq_u8(vaeseq_u8(s1, d1));
            s2 = vaesmcq_u8(vaeseq_u8(s2, d2));
            s3 = vaesmcq_u8(vaeseq_u8(s3, d3));
        }
        vst1q_u8(lp, s0);
        vst1q_u8(lp.add(16), s1);
        vst1q_u8(lp.add(32), s2);
        vst1q_u8(lp.add(48), s3);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn aes_finalize(lanes: &[u64; 8], pending: &[u8; 64], pending_len: usize, total: u64) -> Hash {
    use std::arch::aarch64::{vaeseq_u8, vaesmcq_u8, veorq_u8, vld1q_u8, vreinterpretq_u64_u8, vgetq_lane_u64};
    // SAFETY: `lanes`, `pending` (64B) are aligned stack arrays of exact size.
    unsafe {
        let lp = lanes.as_ptr().cast::<u8>();
        let mut s0 = vld1q_u8(lp);
        let mut s1 = vld1q_u8(lp.add(16));
        let mut s2 = vld1q_u8(lp.add(32));
        let mut s3 = vld1q_u8(lp.add(48));

        let mut tail = [0u8; 64];
        tail[..pending_len].copy_from_slice(&pending[..pending_len]);
        let tweak = [
            total.wrapping_mul(P1),
            (pending_len as u64).wrapping_mul(P3) ^ P2,
        ];
        let tk = vld1q_u8(tweak.as_ptr().cast::<u8>());
        let tp = tail.as_ptr();
        let d0 = veorq_u8(vld1q_u8(tp), tk);
        let d1 = veorq_u8(vld1q_u8(tp.add(16)), tk);
        let d2 = veorq_u8(vld1q_u8(tp.add(32)), tk);
        let d3 = veorq_u8(vld1q_u8(tp.add(48)), tk);
        s0 = vaesmcq_u8(vaeseq_u8(s0, d0));
        s1 = vaesmcq_u8(vaeseq_u8(s1, d1));
        s2 = vaesmcq_u8(vaeseq_u8(s2, d2));
        s3 = vaesmcq_u8(vaeseq_u8(s3, d3));

        // Cross-lane fold with 2 extra AES rounds for full diffusion across all 512 bits of state.
        let mut acc = veorq_u8(s0, vaesmcq_u8(vaeseq_u8(s1, tk)));
        acc = vaesmcq_u8(vaeseq_u8(acc, s2));
        acc = vaesmcq_u8(vaeseq_u8(acc, s3));
        acc = vaesmcq_u8(vaeseq_u8(acc, tk));
        let q = vreinterpretq_u64_u8(acc);
        Hash([vgetq_lane_u64::<0>(q), vgetq_lane_u64::<1>(q)])
    }
}

impl Hasher {
    pub fn new() -> Self {
        #[cfg(target_arch = "aarch64")]
        let aes = has_aes();
        #[cfg(not(target_arch = "aarch64"))]
        let aes = false;
        let lanes = if aes {
            [
                P1.wrapping_add(P2), P2,
                P3, 0u64.wrapping_sub(P1),
                P4, P1 ^ P3,
                P2.wrapping_add(P4), P1 ^ P4,
            ]
        } else {
            [P1.wrapping_add(P2), P2, 0, 0u64.wrapping_sub(P1), 0, 0, 0, 0]
        };
        Hasher {
            lanes,
            pending: [0; 64],
            pending_len: 0,
            total: 0,
            aes,
        }
    }

    #[inline(always)]
    fn block32(&mut self, b: &[u8]) {
        let w = |i: usize| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
        self.lanes[0] = round(self.lanes[0], w(0));
        self.lanes[1] = round(self.lanes[1], w(1));
        self.lanes[2] = round(self.lanes[2], w(2));
        self.lanes[3] = round(self.lanes[3], w(3));
    }

    pub fn update(&mut self, mut bytes: &[u8]) -> &mut Self {
        self.total = self.total.wrapping_add(bytes.len() as u64);
        #[cfg(target_arch = "aarch64")]
        if self.aes {
            if self.pending_len > 0 {
                let take = (64 - self.pending_len).min(bytes.len());
                self.pending[self.pending_len..self.pending_len + take].copy_from_slice(&bytes[..take]);
                self.pending_len += take;
                bytes = &bytes[take..];
                if self.pending_len < 64 {
                    return self;
                }
                let p = self.pending;
                // SAFETY: `has_aes()` proved AES support, and `p` has 64 readable bytes.
                unsafe { aes_blocks(&mut self.lanes, p.as_ptr(), 1) };
                self.pending_len = 0;
            }
            let count = bytes.len() / 64;
            if count > 0 {
                // SAFETY: `has_aes()` proved AES support, and `bytes` has `count * 64` readable bytes.
                unsafe { aes_blocks(&mut self.lanes, bytes.as_ptr(), count) };
                bytes = &bytes[count * 64..];
            }
            self.pending[..bytes.len()].copy_from_slice(bytes);
            self.pending_len = bytes.len();
            return self;
        }
        if self.pending_len > 0 {
            let take = (32 - self.pending_len).min(bytes.len());
            self.pending[self.pending_len..self.pending_len + take].copy_from_slice(&bytes[..take]);
            self.pending_len += take;
            bytes = &bytes[take..];
            if self.pending_len < 32 {
                return self;
            }
            let p = self.pending;
            self.block32(&p[..32]);
            self.pending_len = 0;
        }
        let (chunks, rest) = bytes.as_chunks::<32>();
        for c in chunks {
            self.block32(c);
        }
        self.pending[..rest.len()].copy_from_slice(rest);
        self.pending_len = rest.len();
        self
    }

    pub fn finalize(&self) -> Hash {
        #[cfg(target_arch = "aarch64")]
        if self.aes {
            // SAFETY: `self.aes` is only set when `has_aes()` returned true.
            return unsafe { aes_finalize(&self.lanes, &self.pending, self.pending_len, self.total) };
        }
        let mut l = [self.lanes[0], self.lanes[1], self.lanes[2], self.lanes[3]];
        // The tail, zero-padded, with its length folded in below (so trailing zeros count).
        let mut tail = [0u8; 32];
        tail[..self.pending_len].copy_from_slice(&self.pending[..self.pending_len]);
        for (i, lane) in l.iter_mut().enumerate() {
            let w = u64::from_le_bytes(tail[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
            *lane = round(*lane, w ^ (self.pending_len as u64).wrapping_mul(P3));
        }
        let mix = |mut x: u64| {
            x ^= x >> 33;
            x = x.wrapping_mul(P2);
            x ^= x >> 29;
            x = x.wrapping_mul(P3);
            x ^ (x >> 32)
        };
        let a = l[0].rotate_left(1) ^ l[1].rotate_left(7) ^ l[2].rotate_left(12) ^ l[3].rotate_left(18);
        let b = l[0].wrapping_add(l[1].wrapping_mul(P4)) ^ l[2].wrapping_mul(P1) ^ l[3].rotate_left(29);
        let len = self.total.wrapping_mul(P4);
        Hash([mix(a ^ len), mix(b.wrapping_add(len) ^ P3)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hash_does_not_depend_on_how_the_input_is_split() {
        let bytes: Vec<u8> = (0..10_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let whole = hash(&bytes);
        for split in [1, 7, 31, 32, 33, 64, 999, 4096] {
            let mut h = Hasher::new();
            for c in bytes.chunks(split) {
                h.update(c);
            }
            assert_eq!(h.finalize(), whole, "split {split}");
        }
    }

    #[test]
    fn any_changed_byte_or_length_changes_the_hash() {
        let bytes = vec![0u8; 4096];
        let base = hash(&bytes);
        for at in [0, 1, 31, 32, 2047, 4095] {
            let mut b = bytes.clone();
            b[at] = 1;
            assert_ne!(hash(&b), base, "byte {at}");
        }
        assert_ne!(hash(&bytes[..4095]), base, "a shorter run of zeros");
        assert_ne!(hash(&[]), hash(&[0]));
    }

    /// `cargo test --release -p baremetal-gpu content_hash -- --ignored --nocapture`: throughput
    /// against BLAKE3.
    #[test]
    #[ignore = "manual throughput benchmark for texture change detection (#305)"]
    fn throughput_against_blake3() {
        let bytes = vec![0x5Au8; 64 << 20];
        let t = std::time::Instant::now();
        let mut x = 0;
        for _ in 0..8 {
            x ^= hash(&bytes).as_u64();
        }
        let fast = t.elapsed();
        let t = std::time::Instant::now();
        let mut y = 0u8;
        for _ in 0..8 {
            y ^= blake3::hash(&bytes).as_bytes()[0];
        }
        let slow = t.elapsed();
        let gbs = |d: std::time::Duration| 8.0 * 64.0 / 1024.0 / d.as_secs_f64();
        println!("content_hash {:.2} GB/s, blake3 {:.2} GB/s ({x:x} {y:x})", gbs(fast), gbs(slow));
    }
}
