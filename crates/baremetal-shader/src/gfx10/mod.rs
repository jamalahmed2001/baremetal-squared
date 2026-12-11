//! GFX10 machine code: instruction boundaries, encodings and opcodes.
//!
//! Instructions are found by following control flow from offset 0, not by a
//! linear sweep: compilers place data (constant tables) in the code region
//! after the end of the program. [`Instruction::fields`] decodes the operand
//! fields and [`Instruction::text`] prints them in AMD's SP3 syntax.
//!
//! Encodings by the top bits of the first dword:
//!
//! ```text
//! 0xxxxxxx  VOP2; 0111111 VOP1; 0111110 VOPC
//! 10        SOP2; 1011 SOPK; 101111101 SOP1; 101111110 SOPC; 101111111 SOPP
//! 110010 VINTRP  110011 VOP3P  110101 VOP3  110110 DS  110111 FLAT/GLOBAL/SCRATCH
//! 111000 MUBUF   111010 MTBUF  111100 MIMG  111101 SMEM  111110 EXP
//! ```

mod fields;
#[cfg(test)]
mod fields_tests;
mod opcodes;
mod sp3;

pub use fields::{Cache, Dpp, Fields, NULL, Operand, Sdwa, Valu};

use std::collections::{BTreeMap, BTreeSet};

use crate::ShaderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Encoding {
    Sop2,
    Sopk,
    Sop1,
    Sopc,
    Sopp,
    Smem,
    Vop2,
    Vop1,
    Vopc,
    Vop3,
    Vop3p,
    Vintrp,
    Ds,
    Mubuf,
    Mtbuf,
    Mimg,
    Exp,
    Flat,
    Global,
    Scratch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    /// Byte offset in the program.
    pub offset: usize,
    pub encoding: Encoding,
    pub opcode: u16,
    /// Every dword of the instruction, including literals and extra dwords.
    pub words: Vec<u32>,
    /// [`name`] of `encoding` and `opcode`, resolved once at decode time.
    /// The translator asks about every instruction eight times; the table is
    /// a binary search.
    name: Option<&'static str>,
}

impl Instruction {
    /// AMD's name for the opcode, if it is in our table.
    pub fn name(&self) -> Option<&'static str> {
        self.name
    }

    /// Probe an encoding/opcode pair for its table name (test/asm helpers).
    pub(crate) fn probe(encoding: Encoding, opcode: u16) -> Self {
        Self {
            offset: 0,
            encoding,
            opcode,
            words: vec![0, 0],
            name: name(encoding, opcode),
        }
    }
}

/// Decodes every instruction reachable from offset 0, sorted by offset.
pub fn decode(code: &[u8]) -> Result<Vec<Instruction>, ShaderError> {
    Ok(decode_flows(code)?.0)
}

/// [`decode`], with each instruction's [`Flow`]. A far jump that another edge
/// enters after its `s_getpc_b64` stays indirect ([`Flow::Stop`]): that edge
/// reaches the `s_setpc_b64` with other register values, so the folded target
/// is not the only one (#528, was #491). The entering branch may sit in code
/// that only a fold reaches, so the folds entered in a first decode are
/// refused in a second, which drops their targets' code. The first decode's
/// edges are a superset of any later one's, and a fold kept in the second has
/// the same add and carry as in the first, so one re-decode suffices. It may
/// refuse a fold whose only entering branch went with the dropped code:
/// conservative, as an indirect jump refuses the program, never misroutes it.
pub(crate) fn decode_flows(code: &[u8]) -> Result<(Vec<Instruction>, Vec<Flow>), ShaderError> {
    if !code.len().is_multiple_of(4) {
        return Err(isa(code.len(), "code size is not a multiple of 4"));
    }
    let decoded = |refused: &BTreeSet<usize>| {
        let list = reachable(code, refused)?;
        let flows = list
            .iter()
            .map(|inst| {
                control(inst, code.len(), refused, |at| {
                    list[..list.partition_point(|i| i.offset < at)].last()
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok::<_, ShaderError>((list, flows))
    };
    let (list, flows) = decoded(&BTreeSet::new())?;
    let entered = entered_far_jumps(&list, &flows);
    if entered.is_empty() {
        return Ok((list, flows));
    }
    let (list, flows) = decoded(&entered)?;
    // Refused folds are no longer Jumps, so a fold entered now would be a new one.
    debug_assert!(entered_far_jumps(&list, &flows).is_empty());
    Ok((list, flows))
}

/// The `s_setpc_b64` offsets of the folded far jumps in `list` that an edge
/// other than their own enters at the add, the carry or the setpc.
fn entered_far_jumps(list: &[Instruction], flows: &[Flow]) -> BTreeSet<usize> {
    // (target, index of the instruction that jumps or branches there)
    let edges: BTreeSet<(usize, usize)> = flows
        .iter()
        .enumerate()
        .filter_map(|(i, flow)| match *flow {
            Flow::Jump(t) | Flow::Branch(t) => Some((t, i)),
            Flow::Next | Flow::Stop => None,
        })
        .collect();
    let mut entered = BTreeSet::new();
    for (i, (setpc, flow)) in list.iter().zip(flows).enumerate() {
        // A fold is the only Jump of an s_setpc_b64; `far_jump` proved its add
        // and carry are the two instructions before it, contiguous.
        if !matches!(flow, Flow::Jump(_)) || setpc.name() != Some("s_setpc_b64") || i < 2 {
            continue;
        }
        let add = list[i - 2].offset;
        // A fold whose target is its own add, carry or setpc is exempt: that
        // degenerate loop recomputes the same target.
        if edges
            .range((add, 0)..=(setpc.offset, usize::MAX))
            .any(|&(_, from)| from != i)
        {
            entered.insert(setpc.offset);
        }
    }
    entered
}

/// Every instruction reachable from offset 0, sorted by offset, folding the far
/// jumps but those whose `s_setpc_b64` offset is in `refused`.
fn reachable(code: &[u8], refused: &BTreeSet<usize>) -> Result<Vec<Instruction>, ShaderError> {
    let mut found = BTreeMap::new();
    let mut pending = vec![0usize];
    while let Some(mut offset) = pending.pop() {
        while !found.contains_key(&offset) {
            let inst = instruction(code, offset)?;
            let next = offset + 4 * inst.words.len();
            let flow = control(&inst, code.len(), refused, |at| {
                found.range(..at).next_back().map(|(_, i)| i)
            })?;
            found.insert(offset, inst);
            match flow {
                Flow::Next => offset = next,
                Flow::Stop => break,
                Flow::Jump(target) => offset = target,
                Flow::Branch(target) => {
                    pending.push(target);
                    offset = next;
                }
            }
        }
    }
    let list: Vec<Instruction> = found.into_values().collect();
    if let Some(w) = list
        .windows(2)
        .find(|w| w[0].offset + 4 * w[0].words.len() > w[1].offset)
    {
        return Err(isa(w[1].offset, "a branch lands inside an instruction"));
    }
    Ok(list)
}

/// Where execution goes after an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flow {
    Next,
    /// End of the program, or an indirect jump that is not a far jump.
    Stop,
    Jump(usize),
    /// Conditional: to the target or the next instruction.
    Branch(usize),
}

/// Control flow after `inst`, resolving far jumps but those whose `s_setpc_b64`
/// offset is in `refused`. `before(at)` returns the decoded instruction with
/// the highest offset below `at`, if any.
fn control<'a>(
    inst: &Instruction,
    len: usize,
    refused: &BTreeSet<usize>,
    before: impl Fn(usize) -> Option<&'a Instruction>,
) -> Result<Flow, ShaderError> {
    Ok(match flow(inst, inst.offset + 4 * inst.words.len(), len)? {
        Flow::Stop if inst.name() == Some("s_setpc_b64") && !refused.contains(&inst.offset) => {
            far_jump(before, inst, len)?.map_or(Flow::Stop, Flow::Jump)
        }
        flow => flow,
    })
}

fn flow(inst: &Instruction, next: usize, len: usize) -> Result<Flow, ShaderError> {
    let target = || {
        let delta = 4 * i64::from(inst.words[0] as u16 as i16);
        usize::try_from(next as i64 + delta)
            .ok()
            .filter(|&t| t < len)
            .ok_or(isa(inst.offset, "branch target outside the code"))
    };
    Ok(match (inst.encoding, inst.name().unwrap_or("")) {
        (
            Encoding::Sopp,
            "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end",
        ) => Flow::Stop,
        (Encoding::Sopp, "s_branch") => Flow::Jump(target()?),
        (Encoding::Sopp, name) if name.starts_with("s_cbranch_") => Flow::Branch(target()?),
        (Encoding::Sopk, "s_call_b64") => Flow::Branch(target()?),
        // Indirect jump; `decode` resolves the compiler's far-jump form.
        (Encoding::Sop1, "s_setpc_b64") => Flow::Stop,
        _ => Flow::Next,
    })
}

/// Resolves the far jump compilers emit beyond the reach of a branch offset:
/// `s_getpc_b64 s[n:n+1]`, `s_add_u32|s_sub_u32 sn, sn, literal`, the matching carry
/// or borrow into s(n+1), then `s_setpc_b64 s[n:n+1]`, all contiguous.
/// Any other `s_setpc_b64` gives `None`.
fn far_jump<'a>(
    before: impl Fn(usize) -> Option<&'a Instruction>,
    setpc: &Instruction,
    len: usize,
) -> Result<Option<usize>, ShaderError> {
    let mut at = setpc.offset;
    let mut previous = || {
        let inst = before(at).filter(|i| i.offset + 4 * i.words.len() == at)?;
        at = inst.offset;
        Some(inst)
    };
    let (Some(high), Some(low), Some(getpc)) = (previous(), previous(), previous()) else {
        return Ok(None);
    };

    let n = setpc.words[0] & 0xFF;
    let dst = |i: &Instruction| (i.words[0] >> 16) & 0x7F;
    let src0 = |i: &Instruction| i.words[0] & 0xFF;
    let src1 = |i: &Instruction| (i.words[0] >> 8) & 0xFF;
    if n > 104
        || !n.is_multiple_of(2)
        || getpc.name() != Some("s_getpc_b64")
        || dst(getpc) != n
        || dst(low) != n
        || src0(low) != n
        || src1(low) != 0xFF
        || dst(high) != n + 1
        || src0(high) != n + 1
    {
        return Ok(None);
    }
    let [_, literal] = low.words[..] else {
        return Ok(None);
    };
    let literal = i64::from(literal as i32);
    // The high operand must sign-extend the low literal (0 or -1): inline, or as a literal
    // (a relocated `@rel32@hi` stays a 32-bit literal even when it resolves to 0 or -1).
    let (inline, extension) = if literal < 0 { (0xC1, u32::MAX) } else { (0x80, 0) };
    if src1(high) != inline && !(src1(high) == 0xFF && high.words.get(1) == Some(&extension)) {
        return Ok(None);
    }
    let delta = match (low.name(), high.name()) {
        (Some("s_add_u32"), Some("s_addc_u32")) => literal,
        (Some("s_sub_u32"), Some("s_subb_u32")) => -literal,
        _ => return Ok(None),
    };
    // getpc yields the address of the following instruction.
    usize::try_from(low.offset as i64 + delta)
        .ok()
        .filter(|&t| t < len)
        .map(Some)
        .ok_or(isa(setpc.offset, "far jump target outside the code"))
}

pub(crate) fn instruction(code: &[u8], offset: usize) -> Result<Instruction, ShaderError> {
    let word = |i: usize| {
        code.get(offset + 4 * i..offset + 4 * i + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or(isa(offset, "instruction runs past the end of the code"))
    };
    let w = word(0)?;
    let (encoding, opcode, len) = if w >> 31 == 0 {
        let src0 = w & 0x1FF;
        // Literal constant, SDWA, DPP16, DPP8, DPP8 with fetch-inactive.
        let extra = usize::from(matches!(src0, 0xFF | 0xF9 | 0xFA | 0xE9 | 0xEA));
        match w >> 25 {
            0x3F => (Encoding::Vop1, (w >> 9) & 0xFF, 1 + extra),
            0x3E => (Encoding::Vopc, (w >> 17) & 0xFF, 1 + extra),
            op => {
                let mk_ak = name(Encoding::Vop2, op as u16).is_some_and(|n| {
                    matches!(
                        n,
                        "v_madmk_f32"
                            | "v_madak_f32"
                            | "v_fmamk_f32"
                            | "v_fmaak_f32"
                            | "v_madmk_f16"
                            | "v_madak_f16"
                            | "v_fmamk_f16"
                            | "v_fmaak_f16"
                    )
                });
                (Encoding::Vop2, op, 1 + extra.max(usize::from(mk_ak)))
            }
        }
    } else if w >> 30 == 0b10 {
        let literal = |srcs: &[u32]| 1 + usize::from(srcs.contains(&0xFF));
        match w >> 23 {
            0x17D => (Encoding::Sop1, (w >> 8) & 0xFF, literal(&[w & 0xFF])),
            0x17E => (
                Encoding::Sopc,
                (w >> 16) & 0x7F,
                literal(&[w & 0xFF, (w >> 8) & 0xFF]),
            ),
            0x17F => (Encoding::Sopp, (w >> 16) & 0x7F, 1),
            _ if w >> 28 == 0b1011 => {
                let op = (w >> 23) & 0x1F;
                let imm32 = name(Encoding::Sopk, op as u16) == Some("s_setreg_imm32_b32");
                (Encoding::Sopk, op, 1 + usize::from(imm32))
            }
            _ => (
                Encoding::Sop2,
                (w >> 23) & 0x7F,
                literal(&[w & 0xFF, (w >> 8) & 0xFF]),
            ),
        }
    } else {
        let vop3 =
            |w1: u32| 2 + usize::from([w1, w1 >> 9, w1 >> 18].iter().any(|s| s & 0x1FF == 0xFF));
        match w >> 26 {
            0x32 => (Encoding::Vintrp, (w >> 16) & 0x3, 1),
            0x33 => (Encoding::Vop3p, (w >> 16) & 0x7F, vop3(word(1)?)),
            0x35 => (Encoding::Vop3, (w >> 16) & 0x3FF, vop3(word(1)?)),
            0x36 => (Encoding::Ds, (w >> 18) & 0xFF, 2),
            0x37 => {
                let encoding = match (w >> 14) & 3 {
                    0 => Encoding::Flat,
                    1 => Encoding::Scratch,
                    2 => Encoding::Global,
                    _ => return Err(isa(offset, "reserved FLAT segment")),
                };
                (encoding, (w >> 18) & 0x7F, 2)
            }
            0x38 => (Encoding::Mubuf, (w >> 18) & 0x7F | (w >> 25 & 1) << 7, 2),
            0x3A => (
                Encoding::Mtbuf,
                (w >> 16) & 0x7 | (word(1)? >> 21 & 1) << 3,
                2,
            ),
            // Bits 2:1 count extra dwords of non-sequential address registers.
            0x3C => (
                Encoding::Mimg,
                (w >> 18) & 0x7F | (w & 1) << 7,
                2 + (w as usize >> 1 & 3),
            ),
            0x3D => (Encoding::Smem, (w >> 18) & 0xFF, 2),
            0x3E => (Encoding::Exp, 0, 2),
            _ => return Err(isa(offset, "unknown encoding")),
        }
    };
    let opcode = opcode as u16;
    Ok(Instruction {
        offset,
        encoding,
        opcode,
        words: (0..len).map(word).collect::<Result<_, _>>()?,
        name: name(encoding, opcode),
    })
}

fn name(encoding: Encoding, opcode: u16) -> Option<&'static str> {
    use opcodes as t;
    let (table, op) = match encoding {
        Encoding::Sop2 => (t::SOP2, opcode),
        Encoding::Sopk => (t::SOPK, opcode),
        Encoding::Sop1 => (t::SOP1, opcode),
        Encoding::Sopc => (t::SOPC, opcode),
        Encoding::Sopp => (t::SOPP, opcode),
        Encoding::Smem => (t::SMEM, opcode),
        Encoding::Vop2 => (t::VOP2, opcode),
        Encoding::Vop1 => (t::VOP1, opcode),
        Encoding::Vopc => (t::VOPC, opcode),
        // VOP3 also encodes the VOPC, VOP2 and VOP1 opcodes at fixed bases.
        Encoding::Vop3 => match opcode {
            0x000..0x100 => (t::VOPC, opcode),
            0x100..0x140 => (t::VOP2, opcode - 0x100),
            0x180..0x200 => (t::VOP1, opcode - 0x180),
            _ => (t::VOP3, opcode),
        },
        Encoding::Vop3p => (t::VOP3P, opcode),
        Encoding::Vintrp => (t::VINTRP, opcode),
        Encoding::Ds => (t::DS, opcode),
        Encoding::Mubuf => (t::MUBUF, opcode),
        Encoding::Mtbuf => (t::MTBUF, opcode),
        Encoding::Mimg => (t::MIMG, opcode),
        Encoding::Exp => return Some("exp"),
        Encoding::Flat => (t::FLAT, opcode),
        Encoding::Global => (t::GLOBAL, opcode),
        Encoding::Scratch => (t::SCRATCH, opcode),
    };
    table
        .binary_search_by_key(&op, |&(o, _)| o)
        .ok()
        .map(|i| table[i].1)
}

fn isa(offset: usize, reason: &'static str) -> ShaderError {
    ShaderError::Isa { offset, reason }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::opcodes as t;

    /// Every encoding's table, so the resolution tests below cover all of them.
    const TABLES: &[(Encoding, &[(u16, &str)])] = &[
        (Encoding::Sop2, t::SOP2),
        (Encoding::Sopk, t::SOPK),
        (Encoding::Sop1, t::SOP1),
        (Encoding::Sopc, t::SOPC),
        (Encoding::Sopp, t::SOPP),
        (Encoding::Smem, t::SMEM),
        (Encoding::Vop2, t::VOP2),
        (Encoding::Vop1, t::VOP1),
        (Encoding::Vopc, t::VOPC),
        (Encoding::Vop3p, t::VOP3P),
        (Encoding::Vintrp, t::VINTRP),
        (Encoding::Ds, t::DS),
        (Encoding::Mubuf, t::MUBUF),
        (Encoding::Mtbuf, t::MTBUF),
        (Encoding::Mimg, t::MIMG),
        (Encoding::Flat, t::FLAT),
        (Encoding::Global, t::GLOBAL),
        (Encoding::Scratch, t::SCRATCH),
    ];

    #[test]
    fn tables_are_sorted_so_the_binary_search_finds_them() {
        for &(enc, table) in TABLES {
            assert!(!table.is_empty(), "{enc:?} table empty");
            for w in table.windows(2) {
                assert!(
                    w[0].0 < w[1].0,
                    "{enc:?} table out of order: {:#06x} then {:#06x}",
                    w[0].0,
                    w[1].0
                );
            }
        }
    }

    #[test]
    fn every_table_entry_resolves_to_its_own_name() {
        for &(enc, table) in TABLES {
            for &(op, nm) in table {
                assert_eq!(name(enc, op), Some(nm), "{enc:?} {op:#06x}");
            }
        }
    }

    #[test]
    fn an_opcode_past_the_end_of_a_table_has_no_name() {
        for &(enc, table) in TABLES {
            let past = table.last().map_or(0, |&(o, _)| o + 1);
            assert_eq!(name(enc, past), None, "{enc:?} {past:#06x}");
            assert_eq!(name(enc, u16::MAX), None, "{enc:?} max");
        }
        // EXP names itself whatever its opcode field holds.
        assert_eq!(name(Encoding::Exp, 0), Some("exp"));
        assert_eq!(name(Encoding::Exp, 0x2a), Some("exp"));
    }

    #[test]
    fn vop3_carries_vopc_vop2_and_vop1_at_their_bases_and_its_own_table_between() {
        // VOPC opcodes at 0x000..0x100 use the VOPC table as is.
        for &(op, nm) in t::VOPC {
            assert!(op < 0x100, "VOPC table out of the VOP3 base range: {op:#x}");
            assert_eq!(name(Encoding::Vop3, op), Some(nm), "vop3 vopc {op:#06x}");
        }
        // VOP2 opcodes at 0x100..0x140 index the VOP2 table from 0.
        for &(op, nm) in t::VOP2 {
            if op < 0x40 {
                assert_eq!(name(Encoding::Vop3, 0x100 + op), Some(nm), "vop3 vop2 {op:#06x}");
            }
        }
        // VOP1 opcodes at 0x180..0x200 index the VOP1 table from 0.
        for &(op, nm) in t::VOP1 {
            if op < 0x80 {
                assert_eq!(name(Encoding::Vop3, 0x180 + op), Some(nm), "vop3 vop1 {op:#06x}");
            }
        }
        // Everything else (0x140..0x180 and 0x200 on) is the VOP3 table: 0x140 is
        // RDNA2's v_fma_legacy_f32 (#321). The table holds only VOP3-only opcodes, so no
        // entry sits in the bases' ranges where another table would shadow it.
        assert_eq!(name(Encoding::Vop3, 0x140), Some("v_fma_legacy_f32"));
        for &(op, nm) in t::VOP3 {
            assert!(
                !(0x000..0x140).contains(&op) && !(0x180..0x200).contains(&op),
                "VOP3 table entry {op:#06x} is shadowed by a base range"
            );
            assert_eq!(name(Encoding::Vop3, op), Some(nm), "vop3 own {op:#06x}");
        }
    }

    const S_ENDPGM: u32 = 0xBF81_0000;
    /// s_branch / s_cbranch_scc0 with a dword offset relative to the next instruction.
    const fn sopp(op: u32, simm16: i16) -> u32 {
        0xBF80_0000 | op << 16 | simm16 as u16 as u32
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn summary(code: &[u32]) -> Vec<(usize, usize, &'static str)> {
        decode(&bytes(code))
            .unwrap()
            .iter()
            .map(|i| (i.offset, i.words.len(), i.name().unwrap_or("?")))
            .collect()
    }

    #[test]
    fn flat_offsets_ignore_bit_eleven() {
        let offset = |word0: u32| {
            let code = bytes(&[word0, 0x0000_0001, S_ENDPGM]);
            match decode(&code).unwrap()[0].fields(false) {
                Fields::Flat { offset, .. } => offset,
                fields => panic!("{fields:?}"),
            }
        };
        // flat_load_dword v0, v[1:2]: the FLAT offset is 11-bit and
        // unsigned, so bit 11 is ignored (0x800 -> 0, 0xfff -> 0x7ff).
        assert_eq!(offset(0xDC30_0800), 0);
        assert_eq!(offset(0xDC30_0FFF), 0x7FF);
    }

    #[test]
    fn tables_are_sorted() {
        for t in [
            opcodes::SOP2,
            opcodes::SOPK,
            opcodes::SOP1,
            opcodes::SOPC,
            opcodes::SOPP,
            opcodes::SMEM,
            opcodes::VOP2,
            opcodes::VOP1,
            opcodes::VOPC,
            opcodes::VOP3,
            opcodes::VOP3P,
            opcodes::VINTRP,
            opcodes::DS,
            opcodes::MUBUF,
            opcodes::MTBUF,
            opcodes::MIMG,
            opcodes::FLAT,
            opcodes::GLOBAL,
            opcodes::SCRATCH,
        ] {
            assert!(t.windows(2).all(|w| w[0].0 < w[1].0));
        }
    }

    #[test]
    fn lengths_and_names() {
        let code = [
            0xBE80_03FF,
            0x3F80_0000, // s_mov_b32 s0, literal
            0x0600_0000, // v_add_f32 v0, s0, v0
            0xD54B_0000,
            0x03FE_0000,
            0x4000_0000, // v_fma_f32 with a literal src2
            0xF080_0F0A,
            0,
            0, // image_sample (2D) with one extra address dword
            0xF800_080F,
            0, // exp
            S_ENDPGM,
        ];
        assert_eq!(
            summary(&code),
            [
                (0, 2, "s_mov_b32"),
                (8, 1, "v_add_f32"),
                (12, 3, "v_fma_f32"),
                (24, 3, "image_sample"),
                (36, 2, "exp"),
                (44, 1, "s_endpgm"),
            ]
        );
    }

    #[test]
    fn follows_branches_and_skips_data() {
        let code = [
            sopp(0x04, 1), // s_cbranch_scc0 -> 8
            sopp(0x02, 1), // s_branch -> 12
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM, // data follows the program end
            0xFFFF_FFFF,
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| i.0).collect();
        assert_eq!(found, [0, 4, 8, 12]);
    }

    #[test]
    fn follows_far_jumps() {
        let code = [
            0xBE88_1F00, // s_getpc_b64 s[8:9]
            0x8008_FF08,
            20,          // s_add_u32 s8, s8, 20  -> 4 + 20 = 24
            0x8209_8009, // s_addc_u32 s9, s9, 0
            0xBE80_2008, // s_setpc_b64 s[8:9]
            0xFFFF_FFFF, // not code
            S_ENDPGM,
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_getpc_b64"),
                (4, "s_add_u32"),
                (12, "s_addc_u32"),
                (16, "s_setpc_b64"),
                (24, "s_endpgm"),
            ]
        );
        // Through other registers (a handover to another stage): the path ends.
        assert_eq!(summary(&[0xBE80_2018, S_ENDPGM]).len(), 1);
    }

    #[test]
    fn follows_far_jumps_backward() {
        // The compiler's backward far jump adds a negative offset: the low
        // dword as a 32-bit literal, the high dword as -1 with the carry.
        let code = [
            sopp(0x02, 1), // s_branch -> 8, past the jump target
            S_ENDPGM,      // the far jump's target: only it reaches here
            0xBE88_1F00,   // s_getpc_b64 s[8:9]
            0x8008_FF08,
            0xFFFF_FFF8, // s_add_u32 s8, s8, -8 -> 12 - 8 = 4
            0x8209_C109, // s_addc_u32 s9, s9, -1
            0xBE80_2008, // s_setpc_b64 s[8:9]
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_branch"),
                (4, "s_endpgm"),
                (8, "s_getpc_b64"),
                (12, "s_add_u32"),
                (20, "s_addc_u32"),
                (24, "s_setpc_b64"),
            ]
        );
    }

    #[test]
    fn follows_far_jump_with_a_literal_high_dword() {
        let code = [
            0xBE88_1F00, // s_getpc_b64 s[8:9]
            0x8008_FF08,
            24,          // s_add_u32 s8, s8, 24  -> 4 + 24 = 28
            0x8209_FF09,
            0,           // s_addc_u32 s9, s9, 0 (as a literal)
            0xBE80_2008, // s_setpc_b64 s[8:9]
            0xFFFF_FFFF, // not code
            S_ENDPGM,
        ];
        assert!(summary(&code).iter().any(|i| i.0 == 28 && i.2 == "s_endpgm"));
        // A literal high dword that does not sign-extend the low one is not a far jump.
        let mut wrong = code;
        wrong[4] = 1;
        assert!(!summary(&wrong).iter().any(|i| i.0 == 28));
    }

    #[test]
    fn follows_far_jump_using_subtract_with_borrow() {
        let code = [
            sopp(0x02, 1), // s_branch -> 8
            S_ENDPGM,      // target at byte 4
            0xBE88_1F00,   // s_getpc_b64 s[8:9]
            0x8088_FF08,
            8,           // s_sub_u32 s8, s8, 8 -> 12 - 8 = 4
            0x8289_8009, // s_subb_u32 s9, s9, 0
            0xBE80_2008, // s_setpc_b64 s[8:9]
        ];
        assert!(summary(&code).iter().any(|i| i.0 == 4));
    }

    #[test]
    fn rejects_bad_code() {
        assert!(decode(&[0; 3]).is_err(), "size not a multiple of 4");
        assert!(
            decode(&bytes(&[sopp(0x02, 100)])).is_err(),
            "branch out of range"
        );
        assert!(
            decode(&bytes(&[0xBE80_03FF])).is_err(),
            "literal past the end"
        );
        assert!(
            decode(&bytes(&[0xE400_0000, 0])).is_err(),
            "unknown encoding"
        );
        // s_cbranch_scc0 into the literal of the s_mov_b32 at 4.
        assert!(decode(&bytes(&[sopp(0x04, 1), 0xBE80_03FF, S_ENDPGM, S_ENDPGM])).is_err());
    }

    /// Address VGPRs of samples with gradients, as `llvm-mc -mcpu=gfx1030` sizes them (gfx1010
    /// and gfx1013 alike): `a16` packs the coordinates, level and clamp but leaves the gradients
    /// 32-bit; only the `_g16` opcodes pack them, each direction from a new VGPR (#320).
    #[test]
    fn image_gradients_stay_32_bit_with_a16() {
        for (words, name, dwords) in [
            // image_sample_d v[10:13], v[2:6], s[8:15], s[16:19] dmask:0xf dim:2D a16
            ([0xF088_0F08, 0x4082_0A02], "image_sample_d", 5),
            // image_sample_d v[10:13], v[2:7], ... dim:2D
            ([0xF088_0F08, 0x0082_0A02], "image_sample_d", 6),
            // image_sample_d v[10:13], v[2:4], ... dim:1D a16
            ([0xF088_0F00, 0x4082_0A02], "image_sample_d", 3),
            // image_sample_d v[10:13], v[2:9], ... dim:3D a16
            ([0xF088_0F10, 0x4082_0A02], "image_sample_d", 8),
            // image_sample_d v[10:13], v[2:7], ... dim:CUBE a16
            ([0xF088_0F18, 0x4082_0A02], "image_sample_d", 6),
            // image_sample_d v[10:13], v[2:4], ... dim:1D_ARRAY a16: dx/dh, dx/dv, then x and
            // the slice as one f16 pair
            ([0xF088_0F20, 0x4082_0A02], "image_sample_d", 3),
            // image_sample_d v[10:13], v[2:5], ... dim:1D_ARRAY
            ([0xF088_0F20, 0x0082_0A02], "image_sample_d", 4),
            // image_sample_d v[10:13], v[2:7], ... dim:2D_ARRAY a16: four gradients, then x, y
            // and the slice in two VGPRs
            ([0xF088_0F28, 0x4082_0A02], "image_sample_d", 6),
            // image_sample_d v[10:13], v[2:8], ... dim:2D_ARRAY
            ([0xF088_0F28, 0x0082_0A02], "image_sample_d", 7),
            // image_sample_d_o v[10:13], v[1:6], ... dim:2D a16
            ([0xF0C8_0F08, 0x4082_0A01], "image_sample_d_o", 6),
            // image_sample_d_g16 v[10:13], v[2:4], ... dim:2D a16
            ([0xF088_0F09, 0x4082_0A02], "image_sample_d_g16", 3),
            // image_sample_d_g16 v[10:13], v[2:5], ... dim:2D
            ([0xF088_0F09, 0x0082_0A02], "image_sample_d_g16", 4),
            // image_sample_cd_g16 v[10:13], v[2:5], ... dim:2D
            ([0xF1A0_0F09, 0x0082_0A02], "image_sample_cd_g16", 4),
            // image_sample_c_cd_cl_o_g16 v[10:13], v[0:6], ... dim:2D
            ([0xF1BC_0F09, 0x0082_0A00], "image_sample_c_cd_cl_o_g16", 7),
        ] {
            let code = decode(&bytes(&[words[0], words[1], S_ENDPGM])).unwrap();
            assert_eq!(code[0].name(), Some(name), "{words:08x?}");
            let Fields::Image { addr, .. } = code[0].fields(false) else {
                panic!("{words:08x?}: not an image access");
            };
            assert_eq!(addr, [Operand::Vector { reg: (words[1] & 0xFF) as u8, dwords }], "{name}");
        }
    }
}
