//! `BAREMETAL_SHADER_OPT`: exact translator speed-ups, off by default (an experiment and a
//! translation switch, so part of the shader cache key). A bitmask, decimal or `0x` hex:
//!
//! - **64, wide loads** (64bitMango `759c4d6b`, carried by the Halfwave fork line,
//!   0xjohnnydev/VIctory-macOS-halfwave50, GPL-3.0): the dwords of one console load
//!   (`s_buffer_load_dwordx2` to `x16` from a raw view, `global_load_dwordx2` to `x4`) are read
//!   by one `rawBufferLoad` for every four of them instead of one each ([`Lower::wide_dwords`]).
//! - **128, quad swaps** (notmytempo's `quad_pick`, credit ryriiiigh, carried by the same fork
//!   as `VICTORY_QUAD_SWAP=1`): a quad permutation with a constant pattern that is the identity,
//!   a broadcast or a swap across X, Y or the diagonal is one quad operation instead of four
//!   `QuadReadLaneAt`s and four selects ([`Lower::quad_form_pick`]).
//! - **256, paired wave64**: try the existing paired translation first for two measured
//!   compute programs with many generated exchange barriers.
//!
//! - **8192, one wave in lockstep where it has fewer barriers** (#745, B3.3): a wave64 compute
//!   group of one console wave that uses LDS and no atomic ([`lockstep_first`]) is translated
//!   both in lockstep and as before, and lockstep's program is kept where it writes strictly
//!   fewer group barriers (`emit_kept`). On a 32-lane host the fast path runs the wave as two
//!   host waves whose exchanges meet at group barriers with UAV fences; lockstep, already the
//!   translation of such programs when the fast path refuses them, makes fewer for some programs
//!   and more for others (its guards and whole-mask branches cost barriers too). Over a corpus
//!   of 21,571 programs it is kept for 47: 2,769 group barriers become 1,794 and 1,571 fences
//!   586, with 1.5% more branches; the two hottest 8x8 programs of a world frame lose 56 of each.
//!
//! - **1024, fast math**: omit an operation on a known operand when that cannot change the result.
//! - **2048, fast flush**: fold constant flushes and omit flushes of values already known flushed.
//! - **16384, guarded scalar loads**: group a wave32 scalar raw load only when its complete span
//!   is aligned and inside one bound raw view. Use dword loads for partial or wrapping spans.
//! - **262144, native wave32** (#745, C3.1): a wave64 compute program proven not to need 64-lane
//!   waves runs as 32-lane host waves, each a wave of its own (`native32.rs`).

use super::{Lower, Tail};
use crate::emit::bitcode::{Attr, Bin, Cast, Term, V, pred};
use crate::ir::Program;
use crate::native::{NativeProgram, StageIo};

/// The bit of the wide loads.
pub(super) const WIDE_LOADS: u32 = 64;
/// The bit of the quad swaps.
pub(super) const QUAD_SWAP: u32 = 128;
/// The bit of one wave in lockstep first.
pub(super) const LOCKSTEP_FIRST: u32 = 8192;
/// Keep out-of-range floats away from LLVM integer casts.
pub(super) const SATURATING_CASTS: u32 = 32768;
/// Correct the sign of a ternary min/max result once.
pub(super) const MIN_MAX3: u32 = 65536;
/// Use one barrier for adjacent plain LDS reads in split console flow.
pub(super) const ADJACENT_LDS_READS: u32 = 131072;
/// Run proven wave64 compute as 32-lane waves (`native32.rs`).
pub(super) const NATIVE_WAVE32: u32 = 262144;

/// Whether `emit_kept` also translates `p` in lockstep, to keep the one of fewer group barriers
/// (bit 8192): wave64 compute
/// whose group is one console wave the host splits in two (33 to 64 threads), with LDS and no
/// atomic ([`super::atomic`]: buffer, global, image and LDS atomics, `ds_append`, GWS). Atomics
/// stay on the fast path: lockstep guards each vector instruction per thread, and no Metal test
/// covers its atomics against the fast path's yet.
pub(in crate::emit) fn lockstep_first(native: &NativeProgram, p: &Program) -> bool {
    on(LOCKSTEP_FIRST) && one_split_wave_with_lds(native, p)
}

/// [`lockstep_first`] without the switch. Pure, for testing.
fn one_split_wave_with_lds(native: &NativeProgram, p: &Program) -> bool {
    let StageIo::Cs(cs) = &native.io else { return false };
    let lanes = cs.threads.iter().product::<u32>();
    native.wave64
        && (33..=64).contains(&lanes)
        && cs.lds_bytes() != 0
        && !p.blocks.iter().flat_map(|b| &b.insts).any(super::atomic)
}

pub(super) const FAST_MATH: u32 = 1024;
pub(super) const FAST_FLUSH: u32 = 2048;
pub(super) const GUARDED_SCALAR_LOADS: u32 = 16384;
const PAIRED_HOT: u32 = 256;

/// Limit the experiment to the two profiled native programs and their original workgroup shapes.
/// Neither program declares LDS or uses a title barrier or atomic. The normal translation is
/// still available when the paired retry refuses.
pub(in crate::emit) fn prefer_paired_hot(native: &NativeProgram) -> bool {
    if !on(PAIRED_HOT) || !native.wave64 {
        return false;
    }
    let StageIo::Cs(cs) = &native.io else {
        return false;
    };
    if cs.lds_bytes() != 0
        || !matches!((cs.threads, native.code.len()), ([16, 16, 1], 16_896) | ([8, 16, 1], 40_000))
    {
        return false;
    }
    let digest = u128::from_be_bytes(crate::emit::container::md5(&native.code));
    paired_target(cs.threads, digest)
}

fn paired_target(threads: [u32; 3], digest: u128) -> bool {
    matches!(
        (threads, digest),
        ([16, 16, 1], 0x6377_27ae_9928_7d0d_5523_a481_5785_e909)
            | ([8, 16, 1], 0x3bdf_1c97_fd10_2fdf_a365_a316_af6d_a979)
    )
}

#[cfg(test)]
#[test]
fn paired_target_requires_the_profiled_workgroup_shape() {
    let wide = 0x6377_27ae_9928_7d0d_5523_a481_5785_e909;
    let narrow = 0x3bdf_1c97_fd10_2fdf_a365_a316_af6d_a979;
    assert!(paired_target([16, 16, 1], wide));
    assert!(paired_target([8, 16, 1], narrow));
    assert!(!paired_target([16, 8, 1], narrow));
    assert!(!paired_target([16, 16, 1], 0));
}

/// Whether `bit` of `BAREMETAL_SHADER_OPT` is set; the variable is read once.
pub(super) fn on(bit: u32) -> bool {
    #[cfg(test)]
    if let Some(bits) = BITS.get() {
        return bits & bit != 0;
    }
    static BITS_SET: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS_SET.get_or_init(|| bits(baremetal_core::switches::SHADER_OPT.var().ok().as_deref())) & bit
        != 0
}

#[cfg(test)]
thread_local! {
    /// [`on`]'s bits for the test running on this thread.
    pub(crate) static BITS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// `BAREMETAL_SHADER_OPT`'s bits; none when unset or unreadable. Pure, for testing.
pub(super) fn bits(value: Option<&str>) -> u32 {
    value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        })
        .unwrap_or(0)
}

/// What a constant quad permutation reads, where it is one quad operation or none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum QuadForm {
    /// Every lane its own value.
    Own,
    /// Every lane quad lane `n`'s.
    Lane(u8),
    /// Every lane its partner's across X (0), Y (1) or the diagonal (2): quad lane `n XOR (k + 1)`
    /// (DXIL's `QuadOpKind`).
    Swap(u8),
}

/// The quad form of `pattern` (two bits a lane, lane 0's lowest, naming the quad lane it reads:
/// DPP's `quad_perm`, the low byte of `ds_swizzle`'s quad mode); `None` for the other patterns.
pub(super) fn quad_form(pattern: u8) -> Option<QuadForm> {
    let pick = |n: u8| pattern >> (2 * n) & 3;
    if (0..4).all(|n| pick(n) == n) {
        return Some(QuadForm::Own);
    }
    if (0..4).all(|n| pick(n) == pick(0)) {
        return Some(QuadForm::Lane(pick(0)));
    }
    // A swap: lane 0's partner is 1, 2 or 3 (0 would be the identity).
    let x = pick(0);
    (x != 0 && (0..4).all(|n| pick(n) == n ^ x)).then(|| QuadForm::Swap(x - 1))
}

/// The quad permutation of `ds_swizzle_b32` with this offset, where it is one: its quad mode
/// (bit 15), or its bit-mask mode where the masks keep lane bits 2 to 4 (and-mask bits 2-4 set,
/// or- and xor-mask bits 2-4 clear), so that each lane reads `(n & and | or) ^ xor` of its own
/// quad. The same test as the lowering's `quad`.
pub(super) fn swizzle_pattern(offset: u32) -> Option<u8> {
    if offset & 0x8000 != 0 {
        return Some(offset as u8);
    }
    if offset & 0x1C != 0x1C || offset & 0x380 != 0 || offset >> 10 & 0x1F >= 4 {
        return None;
    }
    let (and, or, xor) = (offset & 3, offset >> 5 & 3, offset >> 10 & 3);
    Some((0..4).fold(0u8, |p, n| p | (((n & and | or) ^ xor) as u8) << (2 * n)))
}

impl Lower<'_> {
    /// Convert only floats in the representable interval. Ordered comparisons make
    /// a NaN take the zero path. The caller handles the sign rule for rounded casts.
    pub(super) fn saturating_float_cast(&mut self, op: Cast, value: V) -> V {
        let (lo, hi, signed) = match op {
            Cast::FpToSi => (-2_147_483_648.0f32, 2_147_483_648.0f32, true),
            Cast::FpToUi => (0.0, 4_294_967_296.0, false),
            _ => unreachable!(),
        };
        let m = &mut self.s.m;
        let c = self.cur;
        let lower = m.f32(lo.to_bits());
        let upper = m.f32(hi.to_bits());
        let above_low = m.cmp(c, pred::OGE, value, lower);
        let below_high = m.cmp(c, pred::OLT, value, upper);
        let valid = m.bin(c, Bin::And, above_low, below_high);
        let zero = m.f32(0);
        let safe = m.select(c, valid, value, zero);
        let converted = m.cast(c, op, safe, self.s.t.i32);
        let too_high = m.cmp(c, pred::OGE, value, upper);
        let max = m.i32(if signed { i32::MAX as u32 } else { u32::MAX });
        let result = m.select(c, too_high, max, converted);
        if signed {
            let too_low = m.cmp(c, pred::OLT, value, lower);
            let min = m.i32(i32::MIN as u32);
            m.select(c, too_low, min, result)
        } else {
            result
        }
    }

    /// `x` of the quad lane `pattern` names for this lane, as one quad operation or none, where
    /// bit 128 is set and the pattern has a [`QuadForm`]; else `None`, and the caller reads as
    /// before. Exact: quad lane `n XOR 1` is across X from `n`, `n XOR 2` across Y (D3D's quad:
    /// 0 top left, 1 top right, 2 bottom left, 3 bottom right), and the four reads name quad
    /// lanes as the select's lane index (lane AND 3) does.
    pub(super) fn quad_form_pick(&mut self, x: V, pattern: Option<u8>) -> Option<V> {
        if !on(QUAD_SWAP) {
            return None;
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        Some(match quad_form(pattern?)? {
            QuadForm::Own => x,
            QuadForm::Lane(n) => {
                let lane = self.s.m.i32(u32::from(n));
                self.s.op(
                    c,
                    "quadReadLaneAt.i32",
                    Attr::NoUnwind,
                    i32t,
                    122,
                    &[x, lane],
                )
            }
            QuadForm::Swap(k) => {
                let kind = self.s.m.i8(k);
                self.s
                    .op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, kind])
            }
        })
    }

    /// `count` dwords from byte `addr` on of the raw view `h`, as integers, read in the current
    /// block by one call for every four of them, each then taken from `tail`'s page where it lies
    /// there ([`Self::tail_pick`], per dword as without the switch). They are the dwords of ONE
    /// console load: the same bytes a call a dword reads. Loads of different console
    /// instructions are never joined.
    ///
    /// A call a dword reads dword `k` at `addr + 4k`, wrapping at 32 bits; the host's bounds
    /// check of a call of four adds in 64 bits, per channel. So each group of four is one call
    /// only where its offset, `addr + 4 * first` as the per-dword reads add it, is a constant
    /// whose bytes all lie below 2^32; anywhere else (an offset computed at run time, or one
    /// that wraps) its dwords are read a call each, as without the switch. Channels past a
    /// view's end read zero, as single dwords there do.
    pub(super) fn wide_dwords(&mut self, h: V, addr: V, count: u32, tail: Option<Tail>) -> Vec<V> {
        let c = self.cur;
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let base = self.s.m.int_value(addr).map(|x| x as u32);
        let mut out = Vec::with_capacity(count as usize);
        let read = |l: &mut Self, out: &mut Vec<V>, a: V, n: u32| {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                l.s.t.res_ret,
                139,
                &[h, a, u, mask, al],
            );
            for k in 0..n {
                let x = l.s.m.extract(c, r, k);
                out.push(l.as_int(x));
            }
        };
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let start = base.map(|b| b.wrapping_add(4 * first));
            if start.is_some_and(|s| u64::from(s) + u64::from(4 * n) <= 1 << 32) {
                let a = match first {
                    0 => addr,
                    _ => {
                        let off = self.s.m.i32(4 * first);
                        self.s.m.bin(c, Bin::Add, addr, off)
                    }
                };
                read(self, &mut out, a, n);
                continue;
            }
            for k in first..first + n {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                read(self, &mut out, a, 1);
            }
        }
        (0..count)
            .map(|k| self.tail_pick(tail, k, out[k as usize]))
            .collect()
    }

    /// Group words only after the bound raw view covers the entire byte range. A partial view
    /// can behave differently for a grouped Metal load than for individual dword reads.
    pub(super) fn guarded_scalar_dwords(&mut self, h: V, addr: V, count: u32) -> Vec<V> {
        let head = self.cur;
        let i32t = self.s.t.i32;
        let dims_t = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let mip = self.s.m.undef(i32t);
        let dims = self.s.op(head, "getDimensions", Attr::ReadOnly, dims_t, 72, &[h, mip]);
        let bytes = self.s.m.extract(head, dims, 0);
        let span = self.s.m.i32(4 * count);
        let has_span = self.s.m.cmp(head, pred::IUGE, bytes, span);
        let last_start = self.s.m.bin(head, Bin::Sub, bytes, span);
        let in_view = self.s.m.cmp(head, pred::IULE, addr, last_start);
        let low_mask = self.s.m.i32(3);
        let low = self.s.m.bin(head, Bin::And, addr, low_mask);
        let zero = self.s.m.i32(0);
        let aligned = self.s.m.cmp(head, pred::EQ, low, zero);
        let bounded = self.s.m.bin(head, Bin::And, has_span, in_view);
        let fits = self.s.m.bin(head, Bin::And, bounded, aligned);
        let fast = self.s.m.new_block();
        let slow = self.s.m.new_block();
        let join = self.s.m.new_block();
        self.s.m.terminate(head, Term::CondBr(fits, fast, slow));

        let mut grouped = Vec::with_capacity(count as usize);
        self.cur = fast;
        for first in (0..count).step_by(4) {
            let offset = self.s.m.i32(4 * first);
            let at = self.s.m.bin(fast, Bin::Add, addr, offset);
            self.append_dword_group(h, at, (count - first).min(4), &mut grouped);
        }
        self.s.m.terminate(fast, Term::Br(join));

        let mut per_word = Vec::with_capacity(count as usize);
        self.cur = slow;
        for k in 0..count {
            let offset = self.s.m.i32(4 * k);
            let at = self.s.m.bin(slow, Bin::Add, addr, offset);
            self.append_dword_group(h, at, 1, &mut per_word);
        }
        self.s.m.terminate(slow, Term::Br(join));

        self.cur = join;
        grouped.into_iter().zip(per_word).map(|(wide, narrow)| {
            let word = self.s.m.phi(join, self.s.t.i32);
            self.s.m.set_phi(word, vec![(wide, fast), (narrow, slow)]);
            word
        }).collect()
    }

    fn append_dword_group(&mut self, h: V, addr: V, count: u32, out: &mut Vec<V>) {
        let c = self.cur;
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mask = self.s.m.i8((1u8 << count) - 1);
        let raw = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, addr, u, mask, al],
        );
        for k in 0..count {
            let word = self.s.m.extract(c, raw, k);
            out.push(self.as_int(word));
        }
    }
}
