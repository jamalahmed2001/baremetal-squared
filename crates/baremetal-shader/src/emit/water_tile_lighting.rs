use crate::gfx10::{Encoding, instruction};
use crate::native::{HwStage, NativeProgram};
use std::ops::Range;

// Water tile rewrites ported from readmet3xt-lab/foxhound (GPL-3.0), commit 84c5514.
const TILE_LIST: u128 = 0xf5d1_0cde_7433_3782_f30f_9bb5_56c0_73d4;
const TILED: u128 = 0x2412_6c14_dc76_19b0_82ef_5712_9603_8890;
const LOCAL: u128 = 0x7099_a57f_ded1_4261_3b44_f410_463d_6be6;
const NOP: u32 = 0xbf80_0000;

pub(super) fn rewrite(digest: &[u8; 16], native: &mut NativeProgram) {
    if native.stage != HwStage::Cs || !native.wave64 {
        return;
    }
    let code = &mut native.code;
    match (u128::from_be_bytes(*digest), code.len()) {
        (TILE_LIST, 2112) if fingerprint(code) == 0x377a_8d97_4fb8_631f => {
            // Allocate independently per lane. Route local tiles through the plain lighting
            // pass, which gives up their local-light contribution to avoid dropping the tile.
            let Some(class) = plain_class(code, 0x6a0) else {
                return;
            };
            let Some(unit) = unit_move(code, 0x6c4) else {
                return;
            };
            append(code, 0x6a8..0x704, unit, &[0x6dc..0x6e4, 0x6f0..0x6f4]);
            append(
                code,
                0x70c..0x774,
                unit,
                &[0x740..0x748, 0x74c..0x754, 0x75c..0x760, 0x770..0x774],
            );
            code[0x6a0..0x6a4].copy_from_slice(&class.to_le_bytes());
        }
        (TILED, 14528) => all_write(code, [0x2da4, 0x31c0, 0x3644]),
        (LOCAL, 22592) => all_write(code, [0x4d20, 0x5128, 0x55a8]),
        _ => {}
    }
}

fn fingerprint(code: &[u8]) -> u64 {
    code.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn plain_class(code: &[u8], at: usize) -> Option<u32> {
    let cmp = instruction(code, at).ok()?;
    let w = cmp.words[0];
    if cmp.encoding != Encoding::Vopc || cmp.name()? != "v_cmpx_eq_u32" || w & 0x1ff != 128 {
        return None;
    }
    let vector_source = 256 + ((w >> 9) & 0xff);
    Some((w & !0x1ff) | vector_source)
}

fn unit_move(code: &[u8], at: usize) -> Option<u32> {
    let mov = instruction(code, at).ok()?;
    let w = mov.words[0];
    (mov.encoding == Encoding::Vop1 && mov.name()? == "v_mov_b32" && w & 0x1ff == 128)
        .then_some(w | 1)
}

fn append(code: &mut [u8], body: Range<usize>, unit: u32, kept: &[Range<usize>]) {
    let mut replacement = Vec::with_capacity(body.len());
    replacement.extend_from_slice(&unit.to_le_bytes());
    for range in kept {
        replacement.extend_from_slice(&code[range.clone()]);
    }
    while replacement.len() < body.len() {
        replacement.extend_from_slice(&NOP.to_le_bytes());
    }
    code[body].copy_from_slice(&replacement);
}

fn all_write(code: &mut [u8], sites: [usize; 3]) {
    let mut moves = [0; 3];
    for (&at, new) in sites.iter().zip(&mut moves) {
        let Ok(old) = instruction(code, at) else {
            return;
        };
        if old.encoding != Encoding::Sop1
            || old.name() != Some("s_and_saveexec_b64")
            || old.words.len() != 1
        {
            return;
        }
        // Save the current EXEC to the original destination without narrowing EXEC.
        let dest = old.words[0] & (0x7f << 16);
        *new = 0xbe80_0000 | dest | 4 << 8 | u32::from(crate::ir::EXEC);
    }
    for (at, new) in sites.into_iter().zip(moves) {
        code[at..at + 4].copy_from_slice(&new.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_lists_append_one_per_lane_and_use_the_plain_class() {
        let cmp = (0x3e << 25) | (0xd2 << 17) | (7 << 9) | 128u32;
        assert_eq!(plain_class(&cmp.to_le_bytes(), 0), Some(cmp + 135));
        let mv = (0x3f << 25) | (12 << 17) | (1 << 9) | 128u32;
        let unit = unit_move(&mv.to_le_bytes(), 0).unwrap();
        let code = [NOP, mv, 0xabcd, 0xef01, NOP, NOP];
        let mut bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
        #[allow(clippy::single_range_in_vec_init)] // one patched range, as a list
        append(&mut bytes, 4..20, unit, &[8..16]);
        assert_eq!(
            bytes,
            [NOP, mv + 1, 0xabcd, 0xef01, NOP, NOP]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn lighting_writers_keep_exec_and_validate_every_site_before_editing() {
        let save = |dest: u32| 0xbe80_0000 | (dest << 16) | (0x24 << 8) | 2;
        let words = [save(40), save(42), NOP];
        let mut bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        all_write(&mut bytes, [0, 4, 8]);
        assert_eq!(
            bytes,
            words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        bytes[8..].copy_from_slice(&save(44).to_le_bytes());
        all_write(&mut bytes, [0, 4, 8]);
        for (at, dst) in [(0, 40), (4, 42), (8, 44)] {
            let mov = instruction(&bytes, at).unwrap();
            assert_eq!(mov.name(), Some("s_mov_b64"));
            assert_eq!((mov.words[0] >> 16) & 0x7f, dst);
            assert_eq!(mov.words[0] & 0xff, u32::from(crate::ir::EXEC));
        }
    }
}
