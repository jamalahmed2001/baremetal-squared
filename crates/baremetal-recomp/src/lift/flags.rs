//! Dead-flag elimination (`BAREMETAL_LIFT_DEAD_FLAGS`). Default off → same C as before.
//! Cross-block liveness over CF/ZF/SF/OF/PF; materialise `Fl` only where a later read needs it.
//! `BAREMETAL_LIFT_FLAGS_TIGHT` uses bit-precise live sets and drops INC/DEC when only CF is live.

use std::collections::BTreeSet;

use iced_x86::{FlowControl, Instruction, Mnemonic, OpKind, RflagsBits};

/// Tracked EFLAGS bits our `Fl` models (AF is not stored).
const TRACKED: u32 =
    RflagsBits::CF | RflagsBits::ZF | RflagsBits::SF | RflagsBits::OF | RflagsBits::PF;

fn reads_flags(i: &Instruction) -> bool {
    i.rflags_read() & TRACKED != 0
}

fn writes_flags(i: &Instruction) -> bool {
    i.rflags_modified() & TRACKED != 0
}

fn read_bits(i: &Instruction) -> u32 {
    i.rflags_read() & TRACKED
}

fn write_bits(i: &Instruction) -> u32 {
    i.rflags_modified() & TRACKED
}

/// True when the insn redefines every tracked flag (so prior flag state dies).
fn kills_flags(i: &Instruction) -> bool {
    write_bits(i) == TRACKED
}

/// Call / return / interrupt: guest code must not rely on flags across them.
fn clobbers_flags(i: &Instruction) -> bool {
    matches!(
        i.flow_control(),
        FlowControl::Call
            | FlowControl::IndirectCall
            | FlowControl::Return
            | FlowControl::Interrupt
            | FlowControl::IndirectBranch
    )
}

/// INC/DEC preserve CF and rewrite ZF/SF/OF/PF. If only CF is live, skip the store.
fn preserves_only_cf(i: &Instruction) -> bool {
    matches!(i.mnemonic(), Mnemonic::Inc | Mnemonic::Dec)
}

/// Leaders: entry, branch targets in `labels`, and fallthrough after a conditional branch.
fn leaders(ins: &[Instruction], labels: &BTreeSet<u64>) -> Vec<usize> {
    let n = ins.len();
    let mut lead = BTreeSet::new();
    if n > 0 {
        lead.insert(0);
    }
    for (k, i) in ins.iter().enumerate() {
        if labels.contains(&i.ip()) {
            lead.insert(k);
        }
        if matches!(i.flow_control(), FlowControl::ConditionalBranch) && k + 1 < n {
            lead.insert(k + 1);
        }
    }
    lead.into_iter().collect()
}

fn block_of(lead: &[usize], idx: usize) -> usize {
    match lead.binary_search(&idx) {
        Ok(b) => b,
        Err(b) => b.saturating_sub(1),
    }
}

fn successors(
    ins: &[Instruction],
    lead: &[usize],
    ip_to_idx: &std::collections::HashMap<u64, usize>,
    bi: usize,
) -> Vec<usize> {
    let start = lead[bi];
    let end = lead.get(bi + 1).copied().unwrap_or(ins.len());
    let mut succs = BTreeSet::new();
    let mut fall = true;
    for i in &ins[start..end] {
        match i.flow_control() {
            FlowControl::ConditionalBranch if i.op0_kind() == OpKind::NearBranch64 => {
                if let Some(&t) = ip_to_idx.get(&i.near_branch_target()) {
                    succs.insert(block_of(lead, t));
                }
            }
            FlowControl::UnconditionalBranch if i.op0_kind() == OpKind::NearBranch64 => {
                if let Some(&t) = ip_to_idx.get(&i.near_branch_target()) {
                    succs.insert(block_of(lead, t));
                }
                fall = false;
            }
            FlowControl::UnconditionalBranch | FlowControl::IndirectBranch | FlowControl::Return => {
                fall = false;
            }
            FlowControl::Call | FlowControl::IndirectCall => {
                // Call continues in this function after return; fallthrough stays.
            }
            _ => {}
        }
    }
    if fall {
        if let Some(&next) = lead.get(bi + 1) {
            // Only if the last insn can fall into the next leader's ip.
            if end < ins.len() && next == end {
                succs.insert(bi + 1);
            }
        }
    }
    succs.into_iter().collect()
}

/// Per-instruction: emit flag writes only when a later reader (this block or a successor) needs them.
#[allow(dead_code)]
pub fn flags_needed(ins: &[Instruction], labels: &BTreeSet<u64>) -> Vec<bool> {
    flags_needed_ex(ins, labels, false)
}

/// Bit-precise liveness + INC/DEC CF-only skip when `tight`.
pub fn flags_needed_ex(ins: &[Instruction], labels: &BTreeSet<u64>, tight: bool) -> Vec<bool> {
    let n = ins.len();
    let mut need = vec![true; n];
    if n == 0 {
        return need;
    }
    let lead = leaders(ins, labels);
    let nb = lead.len();
    let ip_to_idx: std::collections::HashMap<u64, usize> =
        ins.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    let succs: Vec<Vec<usize>> = (0..nb)
        .map(|b| successors(ins, &lead, &ip_to_idx, b))
        .collect();

    if !tight {
        let mut live_in = vec![false; nb];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..nb).rev() {
                let start = lead[b];
                let end = lead.get(b + 1).copied().unwrap_or(n);
                let mut live = succs[b].iter().any(|&s| live_in[s]);
                for j in (start..end).rev() {
                    let i = &ins[j];
                    if reads_flags(i) {
                        live = true;
                    }
                    if clobbers_flags(i) {
                        live = false;
                    } else if kills_flags(i) {
                        live = false;
                    }
                }
                if live != live_in[b] {
                    live_in[b] = live;
                    changed = true;
                }
            }
        }
        for b in 0..nb {
            let start = lead[b];
            let end = lead.get(b + 1).copied().unwrap_or(n);
            let mut live = succs[b].iter().any(|&s| live_in[s]);
            for j in (start..end).rev() {
                let i = &ins[j];
                if reads_flags(i) {
                    live = true;
                }
                if writes_flags(i) {
                    need[j] = live;
                }
                if clobbers_flags(i) {
                    live = false;
                } else if kills_flags(i) {
                    live = false;
                }
            }
        }
        return need;
    }

    // tight: live bit sets
    let mut live_in = vec![0u32; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..nb).rev() {
            let start = lead[b];
            let end = lead.get(b + 1).copied().unwrap_or(n);
            let mut live = 0u32;
            for &s in &succs[b] {
                live |= live_in[s];
            }
            for j in (start..end).rev() {
                let i = &ins[j];
                if clobbers_flags(i) {
                    live = 0;
                } else {
                    live = (live & !write_bits(i)) | read_bits(i);
                }
            }
            if live != live_in[b] {
                live_in[b] = live;
                changed = true;
            }
        }
    }

    for b in 0..nb {
        let start = lead[b];
        let end = lead.get(b + 1).copied().unwrap_or(n);
        let mut live = 0u32;
        for &s in &succs[b] {
            live |= live_in[s];
        }
        for j in (start..end).rev() {
            let i = &ins[j];
            if writes_flags(i) {
                let w = write_bits(i);
                if preserves_only_cf(i) && live & !RflagsBits::CF as u32 == 0 {
                    need[j] = false;
                } else {
                    need[j] = w & live != 0;
                }
            }
            if clobbers_flags(i) {
                live = 0;
            } else {
                live = (live & !write_bits(i)) | read_bits(i);
            }
        }
    }
    need
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::*;
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};

    fn assemble(build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>) -> Vec<Instruction> {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a).unwrap();
        let at = 0x140001000u64;
        let bytes = a.assemble(at).unwrap();
        Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect()
    }

    #[test]
    fn dead_flags_skips_add_before_add_in_block() {
        let ins = assemble(|a| {
            a.mov(eax, 1)?;
            a.add(eax, 2)?;
            a.add(eax, 3)?;
            a.ret()?;
            Ok(())
        });
        let need = flags_needed(&ins, &BTreeSet::new());
        let adds: Vec<_> = ins
            .iter()
            .enumerate()
            .filter(|(_, i)| i.mnemonic() == Mnemonic::Add)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(adds.len(), 2);
        assert!(!need[adds[0]], "first add flags unused");
        assert!(!need[adds[1]], "second add flags unused before ret");
    }

    #[test]
    fn dead_flags_keeps_add_before_jcc() {
        let ins = assemble(|a| {
            let mut t = a.create_label();
            a.add(eax, 1)?;
            a.je(t)?;
            a.mov(ebx, 1)?;
            a.set_label(&mut t)?;
            a.ret()?;
            Ok(())
        });
        let mut labels = BTreeSet::new();
        for i in &ins {
            if i.op0_kind() == OpKind::NearBranch64 {
                labels.insert(i.near_branch_target());
            }
        }
        let need = flags_needed(&ins, &labels);
        let add_i = ins.iter().position(|i| i.mnemonic() == Mnemonic::Add).unwrap();
        assert!(need[add_i]);
    }

    #[test]
    fn dead_flags_keeps_cmp_across_block() {
        // cmp; jmp L; ...; L: je → flags live across the unconditional edge.
        let ins = assemble(|a| {
            let mut l = a.create_label();
            let mut done = a.create_label();
            a.cmp(eax, 1)?;
            a.jmp(l)?;
            a.mov(ebx, 2)?;
            a.set_label(&mut l)?;
            a.je(done)?;
            a.mov(ecx, 3)?;
            a.set_label(&mut done)?;
            a.ret()?;
            Ok(())
        });
        let mut labels = BTreeSet::new();
        for i in &ins {
            if i.op0_kind() == OpKind::NearBranch64 {
                labels.insert(i.near_branch_target());
            }
        }
        let need = flags_needed(&ins, &labels);
        let cmp_i = ins.iter().position(|i| i.mnemonic() == Mnemonic::Cmp).unwrap();
        assert!(need[cmp_i], "cmp flags must reach je across jmp");
    }
}
