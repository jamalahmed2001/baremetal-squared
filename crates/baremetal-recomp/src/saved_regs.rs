//! BAREMETAL_LIFT_ABI_SPILL (#745): which callees need every register in the `Cpu` at a call.
//!
//! With the option, a call site writes only what the Windows x64 ABI lets a callee read or change (rax, rcx, rdx,
//! rsp, rbp, r8-r11, xmm0-5) and reads back only the volatile ones. The callee preserves rbx, rsi, rdi, r12-r15 and
//! xmm6-15, so the caller keeps them in its locals. That holds for code that follows the ABI. A callee that reads one
//! of those registers on entry as data (not to save it) breaks the shortcut: `setjmp` stores them in its buffer, and
//! hand-written code can take an argument in one. [`reads_saved`] finds such callees, and their call sites keep the
//! full spill. rbp stays in the spill because the unwinder needs each frame's frame pointer.

use iced_x86::{
    Decoder, DecoderOptions, FlowControl as FC, Instruction, InstructionInfoFactory, Mnemonic as M, OpAccess, OpKind,
    Register,
};

/// Instructions scanned from a callee's entry before it counts as following the ABI.
const LIMIT: usize = 64;

/// The bit of a register the ABI preserves: 0-15 for the 64-bit registers by number, 16 + n for xmm/ymm n (6-15).
fn saved_bit(r: Register) -> Option<u32> {
    if r.is_gpr() {
        let full = r.full_register();
        let saved = matches!(
            full,
            Register::RBX
                | Register::RBP
                | Register::RSI
                | Register::RDI
                | Register::R12
                | Register::R13
                | Register::R14
                | Register::R15
        );
        return saved.then(|| full as u32 - Register::RAX as u32);
    }
    if r.is_xmm() || r.is_ymm() {
        let n = r.number() as u32;
        return (6..16).contains(&n).then_some(16 + n);
    }
    None
}

fn gpr_bit(r: Register) -> Option<u32> {
    r.is_gpr64().then(|| r as u32 - Register::RAX as u32)
}

/// A store of a register to the stack: `push r`, or a move of `r` to `[base + d]` where the base holds the stack
/// pointer (rsp, or a copy such as `mov rax, rsp`). This is how a prologue saves what it will change.
fn saves(i: &Instruction, stack: u64) -> bool {
    if i.mnemonic() == M::Push {
        return i.op0_kind() == OpKind::Register;
    }
    let moves = matches!(
        i.mnemonic(),
        M::Mov | M::Movaps | M::Movups | M::Movdqa | M::Movdqu | M::Vmovaps | M::Vmovups | M::Vmovdqa | M::Vmovdqu
    );
    moves
        && i.op0_kind() == OpKind::Memory
        && i.op1_kind() == OpKind::Register
        && i.memory_index() == Register::None
        && gpr_bit(i.memory_base()).is_some_and(|b| stack >> b & 1 == 1)
}

/// `xor r, r` and its vector forms: a write, though the decoder lists a read.
fn zeroes(i: &Instruction) -> bool {
    let two = matches!(i.mnemonic(), M::Xor | M::Sub | M::Pxor | M::Xorps | M::Xorpd);
    let three = matches!(i.mnemonic(), M::Vpxor | M::Vxorps | M::Vxorpd);
    (two && i.op_count() == 2 && i.op0_kind() == OpKind::Register && i.op0_register() == i.op1_register())
        || (three && i.op_count() == 3 && i.op1_kind() == OpKind::Register && i.op1_register() == i.op2_register())
}

/// Whether the code at `entry` may read a register the ABI preserves before it writes it, other than to save it.
/// `code(va)` gives the bytes at a guest address (at least one instruction's worth, or what is left of the section).
/// Scans the straight-line path from the entry (falling through conditional branches, following direct jumps) for up
/// to [`LIMIT`] instructions. Unreadable or undecodable code, and an indirect jump (an import thunk, a dispatch), count
/// as reading: the call keeps the full spill.
pub fn reads_saved<'a>(code: &dyn Fn(u64) -> Option<&'a [u8]>, entry: u64) -> bool {
    let mut info = InstructionInfoFactory::new();
    let rsp = gpr_bit(Register::RSP).unwrap_or(4);
    let (mut written, mut stack) = (0u64, 1u64 << rsp);
    let mut va = entry;
    for _ in 0..LIMIT {
        let Some(bytes) = code(va) else { return true };
        let i = Decoder::with_ip(64, bytes, va, DecoderOptions::NONE).decode();
        if i.is_invalid() {
            return true;
        }
        let (save, zero) = (saves(&i, stack), zeroes(&i));
        let used = info.info(&i).used_registers().to_vec();
        for u in &used {
            let Some(bit) = saved_bit(u.register()) else { continue };
            let reads = matches!(u.access(), OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite);
            if reads && written >> bit & 1 == 0 && !save && !zero {
                return true;
            }
        }
        for u in &used {
            let writes = matches!(u.access(), OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite);
            if !writes {
                continue;
            }
            if let Some(bit) = saved_bit(u.register()) {
                written |= 1 << bit;
            }
            if let Some(b) = gpr_bit(u.register().full_register()).filter(|&b| b != rsp) {
                stack &= !(1 << b);
            }
        }
        // `mov r, rsp` or `lea r, [rsp + d]`: r now addresses the stack too.
        let from_rsp = (i.mnemonic() == M::Mov && i.op1_kind() == OpKind::Register && i.op1_register() == Register::RSP)
            || (i.mnemonic() == M::Lea && i.memory_base() == Register::RSP && i.memory_index() == Register::None);
        if from_rsp && let Some(b) = gpr_bit(i.op0_register()) {
            stack |= 1 << b;
        }
        match i.flow_control() {
            FC::Return | FC::Interrupt => return false,
            FC::UnconditionalBranch if i.op0_kind() == OpKind::NearBranch64 => {
                va = i.near_branch_target();
                continue;
            }
            FC::UnconditionalBranch | FC::IndirectBranch | FC::Exception => return true,
            _ => {}
        }
        va = i.next_ip();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::reads_saved;
    use iced_x86::code_asm::*;

    fn scan(build: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> bool {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a).unwrap();
        let code = a.assemble(0x1000).unwrap();
        reads_saved(&|va| code.get(va.checked_sub(0x1000)? as usize..).filter(|b| !b.is_empty()), 0x1000)
    }

    #[test]
    fn prologue_saves_and_writes_are_not_reads() {
        assert!(!scan(|a| {
            a.mov(r11, rsp)?;
            a.mov(qword_ptr(r11 + 8), rbx)?;
            a.push(rdi)?;
            a.sub(rsp, 0x40)?;
            a.movaps(xmmword_ptr(rsp + 0x20), xmm6)?;
            a.xor(ebx, ebx)?;
            a.mov(rdi, rcx)?;
            a.add(rbx, rdi)?;
            a.ret()
        }));
    }

    #[test]
    fn setjmp_and_arguments_in_saved_registers_are_reads() {
        // setjmp: stores the registers in the caller's buffer.
        assert!(scan(|a| {
            a.mov(qword_ptr(rcx + 8), rbx)?;
            a.ret()
        }));
        // Data in a saved register on entry.
        assert!(scan(|a| {
            a.lea(rax, qword_ptr(rsi + 16))?;
            a.ret()
        }));
        assert!(scan(|a| {
            a.addps(xmm0, xmm7)?;
            a.ret()
        }));
        // An import thunk: unknown host code.
        assert!(scan(|a| a.jmp(qword_ptr(0x2000))));
    }
}
