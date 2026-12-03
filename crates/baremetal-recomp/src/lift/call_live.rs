//! `BAREMETAL_LIFT_CALL_LIVE=1`: at each call, spill/reload only regs live across that site.

use std::collections::{BTreeSet, HashMap};

use iced_x86::{FlowControl, Instruction, InstructionInfoFactory, OpAccess, Register};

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
