//! `BAREMETAL_LIFT_FUSE_CC`: cmp/test/alu + jcc/setcc/cmov → one C compare, no `Fl`.

use iced_x86::{ConditionCode, FlowControl, Instruction, Mnemonic, OpKind, RflagsBits};

const TRACKED: u32 =
    RflagsBits::CF | RflagsBits::ZF | RflagsBits::SF | RflagsBits::OF | RflagsBits::PF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuseKind {
    Sub,
    Add,
    Logic,
}

#[derive(Clone, Copy, Debug)]
pub struct FusePair {
    pub prod: usize,
    pub cons: usize,
    pub kind: FuseKind,
    pub bits: u32,
}

fn is_cond_consumer(i: &Instruction) -> bool {
    if i.condition_code() == ConditionCode::None {
        return false;
    }
    matches!(i.flow_control(), FlowControl::ConditionalBranch)
        || matches!(
            i.mnemonic(),
            Mnemonic::Setb
                | Mnemonic::Setae
                | Mnemonic::Sete
                | Mnemonic::Setne
                | Mnemonic::Setbe
                | Mnemonic::Seta
                | Mnemonic::Sets
                | Mnemonic::Setns
                | Mnemonic::Setp
                | Mnemonic::Setnp
                | Mnemonic::Setl
                | Mnemonic::Setge
                | Mnemonic::Setle
                | Mnemonic::Setg
                | Mnemonic::Seto
                | Mnemonic::Setno
                | Mnemonic::Cmovb
                | Mnemonic::Cmovae
                | Mnemonic::Cmove
                | Mnemonic::Cmovne
                | Mnemonic::Cmovbe
                | Mnemonic::Cmova
                | Mnemonic::Cmovs
                | Mnemonic::Cmovns
                | Mnemonic::Cmovp
                | Mnemonic::Cmovnp
                | Mnemonic::Cmovl
                | Mnemonic::Cmovge
                | Mnemonic::Cmovle
                | Mnemonic::Cmovg
                | Mnemonic::Cmovo
                | Mnemonic::Cmovno
        )
}

fn fuse_kind(i: &Instruction) -> Option<(FuseKind, u32)> {
    use Mnemonic as M;
    let bits = match i.op0_kind() {
        OpKind::Register if i.op0_register().is_gpr() => i.op0_register().size() as u32 * 8,
        OpKind::Memory => i.memory_size().size() as u32 * 8,
        _ => return None,
    };
    match i.mnemonic() {
        M::Cmp | M::Sub | M::Dec => Some((FuseKind::Sub, bits)),
        M::Add | M::Inc => Some((FuseKind::Add, bits)),
        M::Test | M::And | M::Or | M::Xor => Some((FuseKind::Logic, bits)),
        _ => None,
    }
}

fn next_real(ins: &[Instruction], labels: &std::collections::BTreeSet<u64>, i: usize) -> Option<usize> {
    let mut j = i + 1;
    while j < ins.len() {
        if labels.contains(&ins[j].ip()) {
            return None;
        }
        if ins[j].mnemonic() != Mnemonic::Nop {
            return Some(j);
        }
        j += 1;
    }
    None
}

fn flags_live_after(ins: &[Instruction], cons: usize) -> bool {
    for i in ins.iter().skip(cons + 1) {
        if i.rflags_read() & TRACKED != 0 {
            return true;
        }
        if matches!(
            i.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall | FlowControl::Return | FlowControl::Interrupt
        ) {
            return false;
        }
        if i.rflags_modified() & TRACKED == TRACKED {
            return false;
        }
    }
    false
}

pub fn plan(ins: &[Instruction], labels: &std::collections::BTreeSet<u64>) -> Vec<FusePair> {
    let mut out = Vec::new();
    let mut taken_cons = vec![false; ins.len()];
    for (pi, p) in ins.iter().enumerate() {
        let Some((kind, bits)) = fuse_kind(p) else {
            continue;
        };
        let Some(ci) = next_real(ins, labels, pi) else {
            continue;
        };
        let c = &ins[ci];
        if !is_cond_consumer(c) || taken_cons[ci] {
            continue;
        }
        if c.rflags_read() & RflagsBits::PF != 0 {
            continue;
        }
        if p.rflags_modified() & c.rflags_read() & TRACKED == 0 {
            continue;
        }
        if flags_live_after(ins, ci) {
            continue;
        }
        taken_cons[ci] = true;
        out.push(FusePair {
            prod: pi,
            cons: ci,
            kind,
            bits,
        });
    }
    out
}

fn mask(bits: u32) -> String {
    if bits == 64 {
        "~0ull".into()
    } else {
        format!("{:#x}ull", (1u64 << bits) - 1)
    }
}

/// Condition on truncated `a`,`b` for add/sub/and-style producers.
pub fn cond_ab(kind: FuseKind, bits: u32, cc: ConditionCode, a: &str, b: &str) -> Result<String, String> {
    let m = mask(bits);
    let r = match kind {
        FuseKind::Sub => format!("(({a}) - ({b})) & {m}"),
        FuseKind::Add => format!("(({a}) + ({b})) & {m}"),
        FuseKind::Logic => format!("(({a}) & ({b})) & {m}"),
    };
    let sf = format!("((({r}) >> {}) & 1)", bits - 1);
    match kind {
        FuseKind::Sub => match cc {
            ConditionCode::e => Ok(format!("({a}) == ({b})")),
            ConditionCode::ne => Ok(format!("({a}) != ({b})")),
            ConditionCode::b => Ok(format!("({a}) < ({b})")),
            ConditionCode::ae => Ok(format!("({a}) >= ({b})")),
            ConditionCode::be => Ok(format!("({a}) <= ({b})")),
            ConditionCode::a => Ok(format!("({a}) > ({b})")),
            ConditionCode::l => Ok(format!("(s64)sx({a}, {bits}) < (s64)sx({b}, {bits})")),
            ConditionCode::ge => Ok(format!("(s64)sx({a}, {bits}) >= (s64)sx({b}, {bits})")),
            ConditionCode::le => Ok(format!("(s64)sx({a}, {bits}) <= (s64)sx({b}, {bits})")),
            ConditionCode::g => Ok(format!("(s64)sx({a}, {bits}) > (s64)sx({b}, {bits})")),
            ConditionCode::s => Ok(sf),
            ConditionCode::ns => Ok(format!("!((({r}) >> {}) & 1)", bits - 1)),
            ConditionCode::o => Ok(format!(
                "(((({a}) ^ ({b})) & (({a}) ^ ({r}))) >> {}) & 1",
                bits - 1
            )),
            ConditionCode::no => Ok(format!(
                "!((((({a}) ^ ({b})) & (({a}) ^ ({r}))) >> {}) & 1)",
                bits - 1
            )),
            ConditionCode::p | ConditionCode::np => Err("fuse: PF".into()),
            ConditionCode::None => Err("fuse: no condition".into()),
        },
        FuseKind::Add => {
            let cf = format!("({r}) < ({a})");
            let of = format!("(((({a}) ^ ({r})) & (({b}) ^ ({r}))) >> {}) & 1", bits - 1);
            match cc {
                ConditionCode::e => Ok(format!("(({r}) == 0)")),
                ConditionCode::ne => Ok(format!("!(({r}) == 0)")),
                ConditionCode::b => Ok(cf.clone()),
                ConditionCode::ae => Ok(format!("!({cf})")),
                ConditionCode::be => Ok(format!("(({cf}) || (({r}) == 0))")),
                ConditionCode::a => Ok(format!("(!({cf}) && (({r}) != 0))")),
                ConditionCode::s => Ok(sf.clone()),
                ConditionCode::ns => Ok(format!("!({sf})")),
                ConditionCode::o => Ok(of.clone()),
                ConditionCode::no => Ok(format!("!({of})")),
                ConditionCode::l => Ok(format!("(({sf}) != ({of}))")),
                ConditionCode::ge => Ok(format!("(({sf}) == ({of}))")),
                ConditionCode::le => Ok(format!("((({r}) == 0) || ({sf}) != ({of}))")),
                ConditionCode::g => Ok(format!("((({r}) != 0) && ({sf}) == ({of}))")),
                ConditionCode::p | ConditionCode::np => Err("fuse: PF".into()),
                ConditionCode::None => Err("fuse: no condition".into()),
            }
        }
        FuseKind::Logic => cond_logic(bits, cc, &r),
    }
}

/// Condition from logic result `r` (and/or/xor/test); CF=OF=0.
pub fn cond_logic(bits: u32, cc: ConditionCode, r: &str) -> Result<String, String> {
    let zf = format!("(({r}) == 0)");
    let sf = format!("((({r}) >> {}) & 1)", bits - 1);
    match cc {
        ConditionCode::e => Ok(zf),
        ConditionCode::ne => Ok(format!("!(({r}) == 0)")),
        ConditionCode::s => Ok(sf.clone()),
        ConditionCode::ns => Ok(format!("!({sf})")),
        ConditionCode::b | ConditionCode::be => Ok("0".into()),
        ConditionCode::ae => Ok("1".into()),
        ConditionCode::a => Ok(format!("(({r}) != 0)")),
        ConditionCode::o | ConditionCode::l => Ok("0".into()),
        ConditionCode::no | ConditionCode::ge => Ok("1".into()),
        ConditionCode::le => Ok(format!("(({r}) == 0)")),
        ConditionCode::g => Ok(format!("((({r}) != 0) && !((({r}) >> {}) & 1))", bits - 1)),
        ConditionCode::p | ConditionCode::np => Err("fuse: PF".into()),
        ConditionCode::None => Err("fuse: no condition".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::*;
    use iced_x86::{Decoder, DecoderOptions};
    use std::collections::BTreeSet;

    fn assemble(build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>) -> Vec<Instruction> {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a).unwrap();
        let at = 0x140001000u64;
        let bytes = a.assemble(at).unwrap();
        Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect()
    }

    #[test]
    fn plans_cmp_je() {
        let ins = assemble(|a| {
            let mut t = a.create_label();
            a.cmp(eax, 1)?;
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
        let p = plan(&ins, &labels);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].kind, FuseKind::Sub);
    }

    #[test]
    fn no_fuse_when_second_jcc_reuses_flags() {
        let ins = assemble(|a| {
            let mut t = a.create_label();
            let mut u = a.create_label();
            a.cmp(eax, 1)?;
            a.je(t)?;
            a.set_label(&mut t)?;
            a.jne(u)?;
            a.set_label(&mut u)?;
            a.ret()?;
            Ok(())
        });
        let mut labels = BTreeSet::new();
        for i in &ins {
            if i.op0_kind() == OpKind::NearBranch64 {
                labels.insert(i.near_branch_target());
            }
        }
        assert!(plan(&ins, &labels).is_empty());
    }
}
