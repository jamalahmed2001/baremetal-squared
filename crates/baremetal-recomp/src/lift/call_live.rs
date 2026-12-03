//! Call-site live spill: `BAREMETAL_LIFT_CALL_LIVE` (within-block) and `BAREMETAL_LIFT_CROSS_LIVE` (cross-block).
//! Live guest GPRs/XMMs stay in C locals across the call so clang can colour them into callee-saved arm64 regs.

use std::collections::{BTreeSet, HashMap};

use iced_x86::{FlowControl, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register};

fn mark_reg(r: Register, gpr: &mut u16, xmm: &mut u16, xh: &mut u16) {
    if r == Register::None {
        return;
    }
    if r.is_gpr() {
        let idx = r.full_register() as u32 - Register::RAX as u32;
        if idx < 16 {
            *gpr |= 1 << idx;
        }
        return;
    }
    let n = r.number();
    if n >= 16 {
        return;
    }
    if r.is_xmm() {
        *xmm |= 1 << n;
    } else if r.is_ymm() || r.is_zmm() {
        *xmm |= 1 << n;
        *xh |= 1 << n;
    }
}

fn reg_use_def(i: &Instruction, factory: &mut InstructionInfoFactory) -> ((u16, u16, u16), (u16, u16, u16)) {
    let mut use_g = 0u16;
    let mut use_x = 0u16;
    let mut use_h = 0u16;
    let mut def_g = 0u16;
    let mut def_x = 0u16;
    let mut def_h = 0u16;
    match i.flow_control() {
        FlowControl::Call | FlowControl::Return | FlowControl::Interrupt => {
            use_g |= 1 << 4;
            def_g |= 1 << 4;
        }
        _ => {}
    }
    let info = factory.info(i);
    for ru in info.used_registers() {
        let r = ru.register();
        match ru.access() {
            OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                mark_reg(r, &mut use_g, &mut use_x, &mut use_h);
            }
            _ => {}
        }
        match ru.access() {
            OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                mark_reg(r, &mut def_g, &mut def_x, &mut def_h);
            }
            _ => {}
        }
    }
    for m in info.used_memory() {
        mark_reg(m.base(), &mut use_g, &mut use_x, &mut use_h);
        mark_reg(m.index(), &mut use_g, &mut use_x, &mut use_h);
    }
    if i.code().encoding() == iced_x86::EncodingKind::VEX {
        for ru in info.used_registers() {
            let r = ru.register();
            if r.is_xmm() {
                let n = r.number();
                if n < 16 {
                    def_h |= 1 << n;
                }
            }
        }
    }
    ((use_g, use_x, use_h), (def_g, def_x, def_h))
}

/// Live regs across each call site (ip → masks). Within-block backward liveness; labels are barriers.
pub fn call_live_masks(
    ins: &[Instruction],
    labels: &BTreeSet<u64>,
    func: (u16, u16, u16),
) -> HashMap<u64, (u16, u16, u16)> {
    let mut out = HashMap::new();
    let mut factory = InstructionInfoFactory::new();
    let n = ins.len();
    let mut i = 0;
    while i < n {
        let start = i;
        i += 1;
        while i < n && !labels.contains(&ins[i].ip()) {
            i += 1;
        }
        let (mut lg, mut lx, mut lh) = func;
        for j in (start..i).rev() {
            let insn = &ins[j];
            if matches!(insn.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
                out.insert(insn.ip(), (lg & func.0, lx & func.1, lh & func.2));
            }
            let (u, d) = reg_use_def(insn, &mut factory);
            lg = u.0 | (lg & !d.0);
            lx = u.1 | (lx & !d.1);
            lh = u.2 | (lh & !d.2);
            if func.0 & (1 << 4) != 0 {
                lg |= 1 << 4;
            }
        }
    }
    out
}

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
    ip_to_idx: &HashMap<u64, usize>,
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
            FlowControl::Call | FlowControl::IndirectCall => {}
            _ => {}
        }
    }
    if fall {
        if let Some(&next) = lead.get(bi + 1) {
            if end < ins.len() && next == end {
                succs.insert(bi + 1);
            }
        }
    }
    succs.into_iter().collect()
}

fn transfer_back(
    insn: &Instruction,
    live: (u16, u16, u16),
    factory: &mut InstructionInfoFactory,
    keep_rsp: bool,
) -> (u16, u16, u16) {
    let (u, d) = reg_use_def(insn, factory);
    let mut lg = u.0 | (live.0 & !d.0);
    let lx = u.1 | (live.1 & !d.1);
    let lh = u.2 | (live.2 & !d.2);
    if keep_rsp {
        lg |= 1 << 4;
    }
    (lg, lx, lh)
}

/// Cross-block call-site live masks: iterative live-in over the CFG, then per-call live-across.
pub fn call_live_masks_cross(
    ins: &[Instruction],
    labels: &BTreeSet<u64>,
    func: (u16, u16, u16),
) -> HashMap<u64, (u16, u16, u16)> {
    let mut out = HashMap::new();
    let n = ins.len();
    if n == 0 {
        return out;
    }
    let lead = leaders(ins, labels);
    let nb = lead.len();
    let ip_to_idx: HashMap<u64, usize> = ins.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    let succs: Vec<Vec<usize>> = (0..nb).map(|b| successors(ins, &lead, &ip_to_idx, b)).collect();
    let keep_rsp = func.0 & (1 << 4) != 0;
    let mut factory = InstructionInfoFactory::new();

    // live_in[b] = regs live at start of block b (union over paths).
    let mut live_in = vec![(0u16, 0u16, 0u16); nb];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..nb).rev() {
            let start = lead[b];
            let end = lead.get(b + 1).copied().unwrap_or(n);
            // live_out: union of successor live_in; function exit uses `func` (may be returned via Cpu).
            let mut live = if succs[b].is_empty() {
                func
            } else {
                let mut g = 0u16;
                let mut x = 0u16;
                let mut h = 0u16;
                for &s in &succs[b] {
                    g |= live_in[s].0;
                    x |= live_in[s].1;
                    h |= live_in[s].2;
                }
                (g, x, h)
            };
            for j in (start..end).rev() {
                live = transfer_back(&ins[j], live, &mut factory, keep_rsp);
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
        let mut live = if succs[b].is_empty() {
            func
        } else {
            let mut g = 0u16;
            let mut x = 0u16;
            let mut h = 0u16;
            for &s in &succs[b] {
                g |= live_in[s].0;
                x |= live_in[s].1;
                h |= live_in[s].2;
            }
            (g, x, h)
        };
        for j in (start..end).rev() {
            let insn = &ins[j];
            if matches!(insn.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
                out.insert(insn.ip(), (live.0 & func.0, live.1 & func.1, live.2 & func.2));
            }
            live = transfer_back(insn, live, &mut factory, keep_rsp);
        }
    }
    out
}

pub fn spill_assigns(gpr: u16, xmm: u16, xh: u16) -> (String, String) {
    let mut sp = String::new();
    let mut rl = String::new();
    for i in 0..16u32 {
        if gpr & (1 << i) != 0 {
            sp.push_str(&format!("c->r[{i}]=r{i};"));
            rl.push_str(&format!("r{i}=c->r[{i}];"));
        }
    }
    for i in 0..16u32 {
        if xmm & (1 << i) != 0 {
            sp.push_str(&format!("c->x[{i}]=x{i};"));
            rl.push_str(&format!("x{i}=c->x[{i}];"));
        }
    }
    for i in 0..16u32 {
        if xh & (1 << i) != 0 {
            sp.push_str(&format!("c->xh[{i}]=xh{i};"));
            rl.push_str(&format!("xh{i}=c->xh[{i}];"));
        }
    }
    (sp, rl)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::*;
    use iced_x86::{Decoder, DecoderOptions};

    fn assemble(build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>) -> Vec<Instruction> {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a).unwrap();
        let at = 0x140001000u64;
        let bytes = a.assemble(at).unwrap();
        Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect()
    }

    fn labels_of(ins: &[Instruction]) -> BTreeSet<u64> {
        let mut labels = BTreeSet::new();
        for i in ins {
            if i.op0_kind() == OpKind::NearBranch64 {
                labels.insert(i.near_branch_target());
            }
        }
        labels
    }

    #[test]
    fn cross_live_keeps_reg_used_after_join() {
        // mov ebx,1; call; jmp L; ...; L: mov eax,ebx → rbx live across call via join.
        let ins = assemble(|a| {
            let mut l = a.create_label();
            let mut callee = a.create_label();
            a.mov(ebx, 1)?;
            a.call(callee)?;
            a.jmp(l)?;
            a.mov(ecx, 2)?;
            a.set_label(&mut l)?;
            a.mov(eax, ebx)?;
            a.ret()?;
            a.set_label(&mut callee)?;
            a.ret()?;
            Ok(())
        });
        let labels = labels_of(&ins);
        let func = (0xffff, 0, 0);
        let within = call_live_masks(&ins, &labels, func);
        let cross = call_live_masks_cross(&ins, &labels, func);
        let call_ip = ins
            .iter()
            .find(|i| matches!(i.flow_control(), FlowControl::Call))
            .unwrap()
            .ip();
        // Within-block resets at label barrier → may drop rbx; cross-block must keep bit 3 (rbx).
        assert!(cross[&call_ip].0 & (1 << 3) != 0, "cross={cross:?} within={within:?}");
    }
}
