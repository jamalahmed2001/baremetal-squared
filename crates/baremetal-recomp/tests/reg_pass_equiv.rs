//! Offline equivalence: the same caller→callee chain with `BAREMETAL_LIFT_REG_PASS` off and on
//! must write the same `rax` / `xmm0` for a fixed Cpu input (hot-chain shape: Win64 rcx/rdx args).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::collections::BTreeMap;
use std::process::Command;

use baremetal_recomp::lift::{lift_function, Ctx, FuncIn};
use common::*;
use iced_x86::code_asm::*;
use iced_x86::{Decoder, DecoderOptions, Instruction};

const BASE: u64 = 0x1_4000_0000;

fn lift_pair(reg_pass: Option<&str>) -> (String, String) {
    let caller = BASE + 0x4e5f5e0;
    let callee = BASE + 0x4e5f640;
    let mut a = CodeAssembler::new(64).unwrap();
    // f_4e5f5e0 shape: touch rcx/rdx, call callee, return xmm0 low from rax bits.
    a.mov(rax, rcx).unwrap();
    a.add(rax, rdx).unwrap();
    a.call(callee).unwrap();
    a.movd(xmm0, eax).unwrap();
    a.ret().unwrap();
    let caller_bytes = a.assemble(caller).unwrap();

    let mut b = CodeAssembler::new(64).unwrap();
    // f_4e5f640 shape: lea rax, [rcx+rdx]; ret
    b.lea(rax, ptr(rcx + rdx)).unwrap();
    b.ret().unwrap();
    let callee_bytes = b.assemble(callee).unwrap();

    let caller_ins: Vec<Instruction> =
        Decoder::with_ip(64, &caller_bytes, caller, DecoderOptions::NONE).iter().collect();
    let callee_ins: Vec<Instruction> =
        Decoder::with_ip(64, &callee_bytes, callee, DecoderOptions::NONE).iter().collect();
    let is_func = move |va: u64| va == caller || va == callee;
    let ctx = Ctx { image_base: BASE, is_func: &is_func, saved_reads: None };
    let f_caller = FuncIn {
        begin_va: caller,
        end_va: caller + caller_bytes.len() as u64,
        ins: &caller_ins,
        tables: BTreeMap::new(),
        extra: vec![],
        landing_pads: vec![],
        entries: vec![],
    };
    let f_callee = FuncIn {
        begin_va: callee,
        end_va: callee + callee_bytes.len() as u64,
        ins: &callee_ins,
        tables: BTreeMap::new(),
        extra: vec![],
        landing_pads: vec![],
        entries: vec![],
    };
    match reg_pass {
        Some(v) => unsafe { std::env::set_var("BAREMETAL_LIFT_REG_PASS", v) },
        None => unsafe { std::env::remove_var("BAREMETAL_LIFT_REG_PASS") },
    }
    let c_caller = lift_function(&ctx, &f_caller).unwrap();
    let c_callee = lift_function(&ctx, &f_callee).unwrap();
    unsafe { std::env::remove_var("BAREMETAL_LIFT_REG_PASS") };
    (c_caller, c_callee)
}

fn run_unit(tag: &str, caller: &str, callee: &str) -> String {
    let dir = workdir(&format!("reg_pass_{tag}"));
    write_runtime(&dir);
    let mut unit = format!("#define IMAGE_BASE {BASE:#x}ull\n#include \"rt.h\"\n");
    if caller.contains("_r(c,") {
        unit.push_str(
            "void f_4e5f640_r(Cpu *c, u64 a_r1, u64 a_r2, u64 a_r8, u64 a_r9, X128 a_x0, X128 a_x1, X128 a_x2, X128 a_x3);\n",
        );
    } else {
        unit.push_str("void f_4e5f640(Cpu *c);\n");
    }
    unit.push_str(callee);
    unit.push('\n');
    unit.push_str(caller);
    unit.push('\n');
    std::fs::write(dir.join("unit.c"), unit).unwrap();
    std::fs::write(
        dir.join("driver.c"),
        r#"
#include "rt.h"
#include <stdio.h>
void f_4e5f5e0(Cpu *c);
/* rt_host.c owns IMG; we only supply the dispatch table it references. */
const RtEntry rt_table[] = {{0x4e5f5e0, f_4e5f5e0, 0}};
const unsigned rt_table_n = 1;
static u8 image[64];
int main(void) {
  IMG = image;
  Cpu c; memset(&c, 0, sizeof c);
  static _Alignas(16) u8 stack[1 << 16];
  c.r[4] = (u64)(stack + sizeof stack) - 0x48;
  st64((u8*)c.r[4], 0);
  c.r[1] = 0x1111; c.r[2] = 0x2222; c.r[8] = 0x8888; c.r[9] = 0x9999;
  c.x[0].q[0] = 0xaaaaaaaaaaaaaaaaull; c.x[1].q[0] = 0xbbbbbbbbbbbbbbbbull;
  f_4e5f5e0(&c);
  printf("%llx %llx\n", (unsigned long long)c.r[0], (unsigned long long)c.x[0].q[0]);
  return 0;
}
"#,
    )
    .unwrap();
    let exe = dir.join("drv");
    run(Command::new("clang")
        .args([
            "-arch",
            "arm64",
            "-O2",
            "-ffp-contract=off",
            "-DRT_TSO",
            "-Wno-unused",
            "-w",
            "-I",
        ])
        .arg(&dir)
        .arg(dir.join("driver.c"))
        .arg(dir.join("unit.c"))
        .arg(dir.join("rt_host.c"))
        .arg("-o")
        .arg(&exe));
    run(&mut Command::new(&exe))
}

#[test]
fn reg_pass_matches_cpu_abi_on_hot_call_shape() {
    if !have_tools() {
        eprintln!("skipped: needs clang");
        return;
    }
    let (off_caller, off_callee) = lift_pair(None);
    let (on_caller, on_callee) = lift_pair(Some("4"));
    assert!(on_caller.contains("f_4e5f640_r(c, r1, r2, r8, r9, x0, x1, x2, x3)"), "{on_caller}");
    assert!(on_callee.contains("r1=a_r1") && on_callee.contains("r2=a_r2"), "{on_callee}");
    let off = run_unit("off", &off_caller, &off_callee);
    let on = run_unit("on", &on_caller, &on_callee);
    let check_c = {
        let (c, d) = lift_pair(Some("check"));
        run_unit("check", &c, &d)
    };
    assert_eq!(off.trim(), on.trim(), "off={off:?} on={on:?}");
    assert_eq!(off.trim(), check_c.trim(), "off={off:?} check={check_c:?}");
    assert!(off.contains(' '), "{off}");
}
