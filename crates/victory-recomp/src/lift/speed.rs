//! Opt-in speed passes for the C lifter (`VICTORY_LIFT_*`). Default off → same C as before.

use std::collections::BTreeSet;

use iced_x86::{FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, Register};

/// Lifter speed switches. Off keeps today's emission; on changes C (relift required).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiftOpts {
    /// Skip writing lazy `Fl` when no later reader uses the flags (within-block).
    pub dead_flags: bool,
    /// At each call, spill/reload only regs live across that site (not the whole function mask).
    pub call_live: bool,
    /// Emit hot SSE/AVX fp add/sub/mul/xor/and/or/min/max inline instead of `h_*` helpers.
    pub inline_fp: bool,
}

impl LiftOpts {
    pub fn from_env() -> Self {
        Self {
            dead_flags: env_on("VICTORY_LIFT_DEAD_FLAGS"),
            call_live: env_on("VICTORY_LIFT_CALL_LIVE"),
            inline_fp: env_on("VICTORY_LIFT_INLINE_FP"),
        }
    }

    pub fn any(self) -> bool {
        self.dead_flags || self.call_live || self.inline_fp
    }
}

fn env_on(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            !(v.is_empty() || v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no") || v.eq_ignore_ascii_case("off"))
        }
        Err(_) => false,
    }
}

fn reads_flags(i: &Instruction) -> bool {
    matches!(
        i.mnemonic(),
        Mnemonic::Jo
            | Mnemonic::Jno
            | Mnemonic::Jb
            | Mnemonic::Jae
            | Mnemonic::Je
            | Mnemonic::Jne
            | Mnemonic::Jbe
            | Mnemonic::Ja
            | Mnemonic::Js
            | Mnemonic::Jns
            | Mnemonic::Jp
            | Mnemonic::Jnp
            | Mnemonic::Jl
            | Mnemonic::Jge
            | Mnemonic::Jle
            | Mnemonic::Jg
            | Mnemonic::Seto
            | Mnemonic::Setno
            | Mnemonic::Setb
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
            | Mnemonic::Cmovo
            | Mnemonic::Cmovno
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
            | Mnemonic::Adc
            | Mnemonic::Sbb
            | Mnemonic::Adcx
            | Mnemonic::Adox
    )
}

fn writes_flags(i: &Instruction) -> bool {
    matches!(
        i.mnemonic(),
        Mnemonic::Add
            | Mnemonic::Sub
            | Mnemonic::Adc
            | Mnemonic::Sbb
            | Mnemonic::And
            | Mnemonic::Or
            | Mnemonic::Xor
            | Mnemonic::Cmp
            | Mnemonic::Test
            | Mnemonic::Inc
            | Mnemonic::Dec
            | Mnemonic::Neg
            | Mnemonic::Not
            | Mnemonic::Shl
            | Mnemonic::Shr
            | Mnemonic::Sar
            | Mnemonic::Rol
            | Mnemonic::Ror
            | Mnemonic::Rcl
            | Mnemonic::Rcr
            | Mnemonic::Shld
            | Mnemonic::Shrd
            | Mnemonic::Mul
            | Mnemonic::Imul
            | Mnemonic::Div
            | Mnemonic::Idiv
            | Mnemonic::Bt
            | Mnemonic::Bts
            | Mnemonic::Btr
            | Mnemonic::Btc
            | Mnemonic::Bsf
            | Mnemonic::Bsr
            | Mnemonic::Popcnt
            | Mnemonic::Lzcnt
            | Mnemonic::Tzcnt
            | Mnemonic::Andn
            | Mnemonic::Bextr
            | Mnemonic::Blsi
            | Mnemonic::Blsmsk
            | Mnemonic::Blsr
            | Mnemonic::Bzhi
            | Mnemonic::Pext
            | Mnemonic::Pdep
            | Mnemonic::Mulx
            | Mnemonic::Shlx
            | Mnemonic::Shrx
            | Mnemonic::Sarx
            | Mnemonic::Rorx
            | Mnemonic::Cmpxchg
            | Mnemonic::Cmpxchg8b
            | Mnemonic::Cmpxchg16b
            | Mnemonic::Xadd
            | Mnemonic::Ucomiss
            | Mnemonic::Ucomisd
            | Mnemonic::Comiss
            | Mnemonic::Comisd
            | Mnemonic::Vcomiss
            | Mnemonic::Vcomisd
            | Mnemonic::Vucomiss
            | Mnemonic::Vucomisd
            | Mnemonic::Vtestps
            | Mnemonic::Vtestpd
            | Mnemonic::Vptest
            | Mnemonic::Ptest
    )
}

/// Per-instruction: emit flag writes only when a later reader in the same block needs them.
/// Label starts are treated as barriers (flags assumed live), so this is a within-block pass.
pub fn flags_needed(ins: &[Instruction], labels: &BTreeSet<u64>) -> Vec<bool> {
    let n = ins.len();
    let mut need = vec![true; n];
    let mut i = 0;
    while i < n {
        let start = i;
        i += 1;
        while i < n && !labels.contains(&ins[i].ip()) {
            i += 1;
        }
        // block is [start, i)
        let mut live = false;
        for j in (start..i).rev() {
            if reads_flags(&ins[j]) {
                live = true;
            }
            if writes_flags(&ins[j]) {
                need[j] = live;
                live = false;
            }
        }
    }
    need
}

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

/// Live regs across each call site (ip → masks). Within-block backward liveness; labels are barriers
/// (everything in `func` considered live at the barrier).
pub fn call_live_masks(
    ins: &[Instruction],
    labels: &BTreeSet<u64>,
    func: (u16, u16, u16),
) -> std::collections::HashMap<u64, (u16, u16, u16)> {
    let mut out = std::collections::HashMap::new();
    let mut factory = InstructionInfoFactory::new();
    let n = ins.len();
    let mut i = 0;
    while i < n {
        let start = i;
        i += 1;
        while i < n && !labels.contains(&ins[i].ip()) {
            i += 1;
        }
        // live-out at block end = full function mask (join / unknown)
        let (mut lg, mut lx, mut lh) = func;
        for j in (start..i).rev() {
            let insn = &ins[j];
            if matches!(insn.flow_control(), FlowControl::Call) {
                // live across call = currently live (after call in forward = before in backward state)
                out.insert(insn.ip(), (lg & func.0, lx & func.1, lh & func.2));
            }
            let (u, d) = reg_use_def(insn, &mut factory);
            // backward: live = use ∪ (live − def)
            lg = u.0 | (lg & !d.0);
            lx = u.1 | (lx & !d.1);
            lh = u.2 | (lh & !d.2);
            // keep rsp live always when in func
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

/// Inline C for a hot fp helper name (`h_vmulss`, `h_vaddps`, …), or None to keep the call.
pub fn inline_fp_expr(helper: &str, args: &[String]) -> Option<String> {
    let op = match helper {
        "h_vaddss" | "h_vaddps" | "h_vaddsd" | "h_vaddpd" => "+",
        "h_vsubss" | "h_vsubps" | "h_vsubsd" | "h_vsubpd" => "-",
        "h_vmulss" | "h_vmulps" | "h_vmulsd" | "h_vmulpd" => "*",
        "h_vdivss" | "h_vdivps" | "h_vdivsd" | "h_vdivpd" => "/",
        "h_vxorps" | "h_vxorpd" | "h_vpxor" => "^",
        "h_vandps" | "h_vandpd" | "h_vpand" => "&",
        "h_vorps" | "h_vorpd" | "h_vpor" => "|",
        "h_vminss" | "h_vminps" | "h_vminsd" | "h_vminpd" => "<",
        "h_vmaxss" | "h_vmaxps" | "h_vmaxsd" | "h_vmaxpd" => ">",
        _ => return None,
    };
    if args.len() < 2 {
        return None;
    }
    let (a, b) = (&args[0], &args[1]);
    // bitwise
    if matches!(op, "^" | "&" | "|") {
        let lanes = if helper.ends_with("pd") || helper == "h_vpxor" && helper.contains("pd") {
            2
        } else if helper.ends_with("ps") || helper == "h_vpxor" || helper == "h_vpand" || helper == "h_vpor" {
            4
        } else if helper.ends_with("ss") {
            // scalar: keep upper from a
            return Some(format!(
                "({{ X128 _a={a}; X128 _b={b}; _a.d[0]=_a.d[0] {op} _b.d[0]; _a; }})"
            ));
        } else {
            return Some(format!(
                "({{ X128 _a={a}; X128 _b={b}; _a.q[0]=_a.q[0] {op} _b.q[0]; _a; }})"
            ));
        };
        if helper.ends_with("pd") {
            return Some(format!(
                "({{ X128 _a={a}; X128 _b={b}; X128 _r; for (int _k=0;_k<2;_k++) _r.q[_k]=_a.q[_k] {op} _b.q[_k]; _r; }})"
            ));
        }
        let _ = lanes;
        return Some(format!(
            "({{ X128 _a={a}; X128 _b={b}; X128 _r; for (int _k=0;_k<4;_k++) _r.d[_k]=_a.d[_k] {op} _b.d[_k]; _r; }})"
        ));
    }
    // min/max: x86 returns b when unordered or equal-ish via (a op b ? a : b)
    if op == "<" || op == ">" {
        if helper.ends_with("ss") {
            return Some(format!(
                "({{ X128 _a={a}; X128 _b={b}; _a.f[0]=_a.f[0] {op} _b.f[0] ? _a.f[0] : _b.f[0]; _a; }})"
            ));
        }
        if helper.ends_with("sd") {
            return Some(format!(
                "({{ X128 _a={a}; X128 _b={b}; _a.g[0]=_a.g[0] {op} _b.g[0] ? _a.g[0] : _b.g[0]; _a; }})"
            ));
        }
        if helper.ends_with("ps") {
            return Some(format!(
                "({{ X128 _a={a}; X128 _b={b}; X128 _r; for (int _k=0;_k<4;_k++) _r.f[_k]=_a.f[_k] {op} _b.f[_k] ? _a.f[_k] : _b.f[_k]; _r; }})"
            ));
        }
        return Some(format!(
            "({{ X128 _a={a}; X128 _b={b}; X128 _r; for (int _k=0;_k<2;_k++) _r.g[_k]=_a.g[_k] {op} _b.g[_k] ? _a.g[_k] : _b.g[_k]; _r; }})"
        ));
    }
    // arithmetic with nanfix
    if helper.ends_with("ss") {
        return Some(format!(
            "({{ X128 _a={a}; X128 _b={b}; _a.f[0]=nanfix_f(_a.f[0] {op} _b.f[0], _a.f[0], _b.f[0]); _a; }})"
        ));
    }
    if helper.ends_with("sd") {
        return Some(format!(
            "({{ X128 _a={a}; X128 _b={b}; _a.g[0]=nanfix_d(_a.g[0] {op} _b.g[0], _a.g[0], _b.g[0]); _a; }})"
        ));
    }
    if helper.ends_with("ps") {
        return Some(format!(
            "({{ X128 _a={a}; X128 _b={b}; X128 _r; for (int _k=0;_k<4;_k++) _r.f[_k]=nanfix_f(_a.f[_k] {op} _b.f[_k], _a.f[_k], _b.f[_k]); _r; }})"
        ));
    }
    Some(format!(
        "({{ X128 _a={a}; X128 _b={b}; X128 _r; for (int _k=0;_k<2;_k++) _r.g[_k]=nanfix_d(_a.g[_k] {op} _b.g[_k], _a.g[_k], _b.g[_k]); _r; }})"
    ))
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

    #[test]
    fn dead_flags_skips_add_before_add_in_block() {
        let ins = assemble(|a| {
            a.mov(eax, 1)?;
            a.add(eax, 2)?;
            a.add(eax, 3)?;
            a.ret()?;
            Ok(())
        });
        let labels = BTreeSet::new();
        let need = flags_needed(&ins, &labels);
        // find add instructions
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
        // labels: je target
        let mut labels = BTreeSet::new();
        for i in &ins {
            if i.op0_kind() == iced_x86::OpKind::NearBranch64 {
                labels.insert(i.near_branch_target());
            }
        }
        let need = flags_needed(&ins, &labels);
        let add_i = ins.iter().position(|i| i.mnemonic() == Mnemonic::Add).unwrap();
        assert!(need[add_i]);
    }

    #[test]
    fn inline_fp_matches_helper_shape() {
        let e = inline_fp_expr("h_vmulss", &["x0".into(), "x1".into()]).unwrap();
        assert!(e.contains("nanfix_f"));
        assert!(e.contains("*"));
        assert!(inline_fp_expr("h_fma_ps", &["x0".into(), "x1".into(), "x2".into()]).is_none());
    }

    #[test]
    fn opts_default_off() {
        assert_eq!(LiftOpts::default(), LiftOpts { dead_flags: false, call_live: false, inline_fp: false });
    }
}
