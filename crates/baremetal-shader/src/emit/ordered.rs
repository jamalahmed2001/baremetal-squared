//! Which image atomics of a pixel program address the pixel's own position, so that a
//! rasterizer-ordered view gives them the exclusion lock words give elsewhere ("Ordered atomics").

use std::collections::HashSet;

use crate::gfx10::{Fields, Operand};
use crate::io::{Barycentric, Input};
use crate::ir::{Inst, Program, Reg, Value};

/// What a value is of the pixel's position.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pos {
    /// The float position (the pixel's centre), or rounded down to the pixel.
    Float(u8),
    /// The pixel's integer coordinate.
    Int(u8),
    /// The fixed-point position: x in the low half, y in the high half.
    Packed,
}

/// Whether `inst`, an image instruction of a pixel program run once a pixel, addresses a 2D view
/// at the pixel's own position. Where the program runs once a sample, raster order is per sample.
pub(super) fn own_pixel(p: &Program, inputs: &[(Value, Input)], inst: &Inst) -> bool {
    let per_sample = inputs.iter().any(|(_, i)| {
        use Barycentric::{LinearSample, PerspectiveSample};
        matches!(
            i,
            Input::Ancillary
                | Input::SampleCoverage
                | Input::Barycentric {
                    kind: LinearSample | PerspectiveSample,
                    ..
                }
        )
    });
    let Fields::Image {
        addr, dim: 1, a16, ..
    } = &inst.fields
    else {
        return false;
    };
    let regs: Vec<u8> = addr
        .iter()
        .flat_map(|o| match *o {
            Operand::Vector { reg, dwords } => reg..reg + dwords,
            _ => 0..0,
        })
        .collect();
    let at = |k: usize| {
        pos(
            p,
            inputs,
            inst.read(Reg::V(*regs.get(k)?))?,
            &mut HashSet::new(),
        )
    };
    let own = if *a16 {
        at(0) == Some(Pos::Packed)
    } else {
        at(0) == Some(Pos::Int(0)) && at(1) == Some(Pos::Int(1))
    };
    !per_sample && own
}

fn pos(p: &Program, inputs: &[(Value, Input)], v: Value, seen: &mut HashSet<Value>) -> Option<Pos> {
    if let Some((_, i)) = inputs.iter().find(|i| i.0 == v) {
        return match *i {
            Input::Position(c @ 0..=1) => Some(Pos::Float(c)),
            Input::FixedPosition => Some(Pos::Packed),
            _ => None,
        };
    }
    if let Some(phi) = p.blocks.iter().flat_map(|b| &b.phis).find(|f| f.value == v) {
        if !seen.insert(v) {
            return None;
        }
        let mut all = phi
            .args
            .iter()
            .filter(|&&a| a != v)
            .map(|&a| pos(p, inputs, a, seen));
        let first = all.next()??;
        return all.all(|x| x == Some(first)).then_some(first);
    }
    let i = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.writes.iter().any(|w| w.1 == v))?;
    let Fields::Valu(f) = &i.fields else {
        return None;
    };
    if f.neg != 0
        || f.abs != 0
        || f.neg_hi != 0
        || f.clamp
        || f.omod != 0
        || f.opsel != 0
        || f.dpp.is_some()
    {
        return None;
    }
    let mut of = |k: usize| match *f.src.get(k)? {
        Operand::Vector { reg, dwords: 1 } => pos(p, inputs, i.read(Reg::V(reg))?, seen),
        Operand::Scalar { code, dwords: 1 } => pos(p, inputs, i.read(Reg::S(code))?, seen),
        _ => None,
    };
    let is = |k: usize, n: u32| match f.src.get(k) {
        Some(Operand::Const(c)) => u32::from(*c) == 128 + n,
        Some(Operand::Literal(l)) => *l == n,
        _ => false,
    };
    let half = f.sdwa.map(|s| (s.dst_sel, s.src_sel[0], s.sext));
    match (
        i.name().trim_end_matches("_e32").trim_end_matches("_e64"),
        half,
    ) {
        ("v_mov_b32", None) => of(0),
        ("v_mov_b32", Some((6, sel @ 4..=5, 0))) => {
            (of(0)? == Pos::Packed).then_some(Pos::Int(sel - 4))
        }
        ("v_floor_f32" | "v_trunc_f32", None) => of(0).filter(|x| matches!(x, Pos::Float(_))),
        ("v_cvt_u32_f32" | "v_cvt_i32_f32" | "v_cvt_flr_i32_f32", None) => match of(0)? {
            Pos::Float(c) => Some(Pos::Int(c)),
            _ => None,
        },
        ("v_and_b32", None) => {
            let k = if is(0, 0xFFFF) {
                1
            } else if is(1, 0xFFFF) {
                0
            } else {
                return None;
            };
            (of(k)? == Pos::Packed).then_some(Pos::Int(0))
        }
        ("v_lshrrev_b32", None) if is(0, 16) => (of(1)? == Pos::Packed).then_some(Pos::Int(1)),
        ("v_bfe_u32", None) if is(2, 16) && (is(1, 0) || is(1, 16)) => {
            (of(0)? == Pos::Packed).then_some(Pos::Int(u8::from(is(1, 16))))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::emit::{Options, graphics, translate_with};

    /// Whether the 64-bit umax of a pixel program is made without a lock. The program has the float
    /// position in v2, v3 and the fixed-point one in v4; `address` makes v0 and v1 (`a16`: v0's halves).
    fn unlocked(address: &[u32], a16: bool, zero_copy_memory: bool) -> bool {
        // PERSP_CENTER, POS_X, POS_Y, POS_FIXED_PT.
        unlocked_with(1 << 1 | 3 << 8 | 1 << 15, address, a16, zero_copy_memory)
    }

    /// [`unlocked`] with the input enables `ena`.
    fn unlocked_with(ena: u32, address: &[u32], a16: bool, zero_copy_memory: bool) -> bool {
        let mut w = vec![
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF40C_0101,
            0xFA00_0040, // s_load_dwordx8 s[4:11], s[2:3], 0x40
        ];
        w.extend(address);
        w.extend([
            0x7E0C_0285, // v_mov_b32 v6, 5
            0x7E0E_0281, // v_mov_b32 v7, 1
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF05C_1308,
            0x0001_0600 | u32::from(a16) << 30, // image_atomic_umax v[6:7], v[0:1], s[4:11] dmask:0x3 dim:2D
            0xF800_1890,
            0x0000_0000, // exp null, off, off, off, off done vm
            0xBF81_0000, // s_endpgm
        ]);
        let code: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut meta = [0; 0x10];
        meta[12] = 0x40;
        let c = graphics::container_with_inputs(crate::HwStage::Ps, &code, &meta, Some(ena), None)
            .unwrap();
        let o = Options {
            wave32_host: true,
            zero_copy_memory,
            atomic_locks: true,
            ..Default::default()
        };
        !translate_with(&c, o).unwrap().view_marks
    }

    const X: u32 = 0x7E00_0F02; // v_cvt_u32_f32 v0, v2
    const Y: u32 = 0x7E02_0F03; // v_cvt_u32_f32 v1, v3

    #[test]
    fn an_atomic_at_the_pixels_own_position_needs_no_lock() {
        assert!(unlocked(&[X, Y], false, true));
        // v_and_b32 v0, 0xffff, v4; v_lshrrev_b32 v1, 16, v4
        assert!(unlocked(&[0x3600_08FF, 0xFFFF, 0x2C02_0890], false, true));
        // v_mov_b32 v0, v4, at its halves
        assert!(unlocked(&[0x7E00_0304], true, true));
        // Only on the native host: D3DMetal's ordered views are not tested.
        assert!(!unlocked(&[X, Y], false, false));
    }

    #[test]
    fn an_atomic_anywhere_else_keeps_its_lock() {
        for (a, a16) in [
            (&[0x7E00_0F03, 0x7E02_0F02][..], false), // the axes swapped
            (&[X, 0x7E02_0F02], false),               // x twice
            (&[X, 0x4A00_0081, Y], false),            // one to the right: v_add_nc_u32 v0, 1, v0
            (&[X, 0x2C00_0081, Y], false),            // half resolution: v_lshrrev_b32 v0, 1, v0
            (&[0x7E00_0280, Y], false),               // a constant
            (&[0x3600_08FF, 0xFFF, 0x2C02_0890], false), // the fixed-point x with fewer bits
            (&[0x3600_08FF, 0xFFFF, 0x2C02_088F], false), // its y from a lower shift
            (&[0xC800_0000, 0xC801_0001, 0x7E00_0F00, Y], false), // interpolated
            (&[0x7E00_0304, Y], false),               // halves where it reads whole coordinates
            (&[X], true),                             // a whole coordinate where it reads halves
        ] {
            assert!(!unlocked(a, a16, true), "{a:08x?}");
        }
    }

    #[test]
    fn a_program_run_once_a_sample_keeps_its_lock() {
        // attr0.x interpolated with the barycentrics in v0 and v1, then x and y of the pixel.
        let interpolates = [0xC820_0000, 0xC821_0001, X, Y]; // v_interp_p1_f32, v_interp_p2_f32 v8
        for (ena, once_a_pixel) in [
            (1 << 1 | 3 << 8, true),  // PERSP_CENTER
            (1 << 0 | 3 << 8, false), // PERSP_SAMPLE
            (1 << 5 | 3 << 8, true),  // LINEAR_CENTER
            (1 << 4 | 3 << 8, false), // LINEAR_SAMPLE
        ] {
            assert_eq!(
                unlocked_with(ena, &interpolates, false, true),
                once_a_pixel,
                "{ena:#x}"
            );
        }
    }
}
