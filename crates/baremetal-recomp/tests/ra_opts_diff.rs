//! Differential: baseline vs INLINE_LEAF / CROSS_LIVE emit (same guest exit rax where runnable).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::path::PathBuf;
use std::process::Command;

use baremetal_recomp::lift::{self, Ctx, FuncIn};
use iced_x86::code_asm::*;

const BASE: u64 = 0x1_4000_0000;
const AT: u64 = BASE + 0x1000;

fn clear_flags() {
    for k in [
        "BAREMETAL_LIFT_CROSS_LIVE",
        "BAREMETAL_LIFT_INLINE_LEAF",
        "BAREMETAL_LIFT_CALL_LIVE",
        "BAREMETAL_LIFT_LIVE_SPILL",
        "BAREMETAL_LIFT_ABI_SPILL",
        "BAREMETAL_LIFT_ABI_CHECK",
    ] {
        unsafe { std::env::remove_var(k) };
    }
}

fn run_pair(label: &str, base_c: &str, opt_c: &str) -> (u64, u64) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("ra_opts_{label}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("rt.h"), lift::RT_HEADER).unwrap();
    let wrap = |name: &str, body: &str| {
        let body = body.replace("f_1000", &format!("f_{name}"));
        format!(
            "#define IMAGE_BASE {BASE:#x}ull\n#include \"rt.h\"\n{body}\nvoid run_{name}(Cpu *c) {{ f_{name}(c); }}\n"
        )
    };
    std::fs::write(dir.join("base.c"), wrap("base", base_c)).unwrap();
    std::fs::write(dir.join("opt.c"), wrap("opt", opt_c)).unwrap();
    std::fs::write(
        dir.join("driver.c"),
        format!(
            r#"#define IMAGE_BASE {BASE:#x}ull
#include "rt.h"
#include <stdio.h>
#include <string.h>
u8 *IMG;
u8 arena[0x4000];
extern void run_base(Cpu *c);
extern void run_opt(Cpu *c);
int main(void) {{
  IMG = arena;
  memset(arena, 0, sizeof arena);
  Cpu cb = {{0}}, co = {{0}};
  cb.r[4] = co.r[4] = (u64)(arena + 0x3000);
  run_base(&cb);
  run_opt(&co);
  printf("%llu %llu\n", (unsigned long long)cb.r[0], (unsigned long long)co.r[0]);
  return cb.r[0] == co.r[0] ? 0 : 1;
}}
"#
        ),
    )
    .unwrap();
    let bin = dir.join("diff");
    assert!(
        Command::new("clang")
            .args(["-arch", "arm64", "-O2", "-ffp-contract=off", "-DRT_TSO", "-Wno-unused", "-I"])
            .arg(&dir)
            .args([dir.join("base.c"), dir.join("opt.c"), dir.join("driver.c")])
            .args(["-o", bin.to_str().unwrap()])
            .status()
            .unwrap()
            .success(),
        "compile {label}"
    );
    let out = Command::new(&bin).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut p = text.split_whitespace();
    (p.next().unwrap().parse().unwrap(), p.next().unwrap().parse().unwrap())
}

#[test]
fn inline_leaf_matches_baseline_rax() {
    clear_flags();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(eax, 7).unwrap();
    a.ret().unwrap();
    let bytes = a.assemble(AT).unwrap();
    let ins: Vec<_> = iced_x86::Decoder::with_ip(64, &bytes, AT, iced_x86::DecoderOptions::NONE)
        .iter()
        .collect();
    let f = FuncIn {
        begin_va: AT,
        end_va: AT + bytes.len() as u64,
        ins: &ins,
        tables: Default::default(),
        extra: vec![],
        landing_pads: vec![],
        entries: vec![],
    };
    let ctx = Ctx {
        image_base: BASE,
        is_func: &|va| va == AT,
        saved_reads: None,
    };
    let base = lift::lift_function(&ctx, &f).unwrap();
    unsafe { std::env::set_var("BAREMETAL_LIFT_INLINE_LEAF", "1") };
    let opt = lift::lift_function(&ctx, &f).unwrap();
    clear_flags();
    assert!(opt.contains("always_inline"), "{opt}");
    assert!(opt.contains("r0=c->r[0]"), "{opt}");
    let (x, y) = run_pair("leaf", &base, &opt);
    assert_eq!(x, y);
    assert_eq!(x, 7);
}

#[test]
fn cross_live_emits_thin_spill_not_full_macro() {
    clear_flags();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut callee = a.create_label();
    a.mov(ebx, 1).unwrap();
    a.call(callee).unwrap();
    a.mov(eax, ebx).unwrap();
    a.ret().unwrap();
    a.set_label(&mut callee).unwrap();
    a.ret().unwrap();
    let r = a
        .assemble_options(AT, iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)
        .unwrap();
    let callee = r.label_ip(&callee).unwrap();
    let bytes = r.inner.code_buffer;
    let ins: Vec<_> = iced_x86::Decoder::with_ip(64, &bytes, AT, iced_x86::DecoderOptions::NONE)
        .iter()
        .collect();
    let f = FuncIn {
        begin_va: AT,
        end_va: AT + bytes.len() as u64,
        ins: &ins,
        tables: Default::default(),
        extra: vec![],
        landing_pads: vec![],
        entries: vec![],
    };
    let is_func = move |va: u64| va == AT || va == callee;
    let ctx = Ctx {
        image_base: BASE,
        is_func: &is_func,
        saved_reads: None,
    };
    let base = lift::lift_function(&ctx, &f).unwrap();
    unsafe { std::env::set_var("BAREMETAL_LIFT_CROSS_LIVE", "1") };
    let opt = lift::lift_function(&ctx, &f).unwrap();
    clear_flags();
    assert!(base.contains("SPILL()"), "{base}");
    assert!(opt.contains("do {"), "{opt}");
    assert!(opt.contains("c->r[3]=r3"), "{opt}");
    assert!(!opt.contains("SPILL(); f_"), "{opt}");
}
