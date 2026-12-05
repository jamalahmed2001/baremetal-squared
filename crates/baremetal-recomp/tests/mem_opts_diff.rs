//! Differential: baseline vs MEM_RO_PLAIN / TSO_ALIGN / EA_SHIFT (same guest, same exit regs).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::path::PathBuf;
use std::process::Command;

use iced_x86::code_asm::*;
use baremetal_recomp::lift::{self, Ctx, FuncIn};

const BASE: u64 = 0x1_4000_0000;
const AT: u64 = BASE + 0x1000;

fn clear_flags() {
    for k in [
        "BAREMETAL_LIFT_MEM_RO_PLAIN",
        "BAREMETAL_LIFT_TSO_ALIGN",
        "BAREMETAL_LIFT_EA_SHIFT",
    ] {
        unsafe { std::env::remove_var(k) };
    }
    baremetal_recomp::set_ro_ranges(Vec::new());
}

fn lift_scaled(flag: Option<&str>) -> String {
    clear_flags();
    if let Some(f) = flag {
        unsafe { std::env::set_var(f, "1") };
    }
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(eax, dword_ptr(rsi + rcx * 4 + 8)).unwrap();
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
    let c = lift::lift_function(&ctx, &f).unwrap();
    clear_flags();
    c
}

fn lift_const(flag: Option<&str>, ro: bool) -> String {
    clear_flags();
    if let Some(f) = flag {
        unsafe { std::env::set_var(f, "1") };
    }
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(eax, dword_ptr(AT + 0x2000)).unwrap();
    a.ret().unwrap();
    let bytes = a.assemble(AT).unwrap();
    let ins: Vec<_> = iced_x86::Decoder::with_ip(64, &bytes, AT, iced_x86::DecoderOptions::NONE)
        .iter()
        .collect();
    let va = ins[0].memory_displacement64();
    if ro {
        baremetal_recomp::set_ro_ranges(vec![(va, va + 4)]);
    }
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
    let c = lift::lift_function(&ctx, &f).unwrap();
    clear_flags();
    c
}

fn run_scaled(label: &str, base_c: &str, opt_c: &str) -> (u64, u64) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("mem_opts_{label}"));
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
  cb.r[1] = co.r[1] = 3;
  cb.r[6] = co.r[6] = (u64)(arena + 0x100);
  *(u32 *)(arena + 0x100 + 3 * 4 + 8) = 11;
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
            .success()
    );
    let out = Command::new(&bin).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut p = text.split_whitespace();
    (p.next().unwrap().parse().unwrap(), p.next().unwrap().parse().unwrap())
}

fn run_const(label: &str, base_c: &str, opt_c: &str) -> (u64, u64) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("mem_opts_{label}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("rt.h"), lift::RT_HEADER).unwrap();
    let rewrite = |s: &str| {
        // Const EA from the assembler becomes a raw VA; point both at a buffer we own.
        let mut out = s.to_string();
        for needle in [
            "(u8*)((u64)(s64)5368725504ll)",
            "(u8*)((u64)(s64)5368721408ll)",
            "H(0x140003000ull)",
            "H(0x140002000ull)",
        ] {
            out = out.replace(needle, "(u8*)(arena + 0x200)");
        }
        out
    };
    let wrap = |name: &str, body: &str| {
        let body = rewrite(body).replace("f_1000", &format!("f_{name}"));
        format!(
            "#define IMAGE_BASE {BASE:#x}ull\n#include \"rt.h\"\nextern u8 arena[0x4000];\n{body}\nvoid run_{name}(Cpu *c) {{ f_{name}(c); }}\n"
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
  *(u32 *)(arena + 0x200) = 42;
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
            .success()
    );
    let out = Command::new(&bin).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut p = text.split_whitespace();
    (p.next().unwrap().parse().unwrap(), p.next().unwrap().parse().unwrap())
}

#[test]
fn ea_shift_matches_baseline() {
    let base = lift_scaled(None);
    let opt = lift_scaled(Some("BAREMETAL_LIFT_EA_SHIFT"));
    assert!(opt.contains("(r1<<2)"), "{opt}");
    let (a, b) = run_scaled("ea", &base, &opt);
    assert_eq!(a, b);
    assert_eq!(a, 11);
}

#[test]
fn tso_align_matches_baseline() {
    let base = lift_const(None, false);
    let opt = lift_const(Some("BAREMETAL_LIFT_TSO_ALIGN"), false);
    assert!(opt.contains("ald32("), "{opt}");
    let (a, b) = run_const("align", &base, &opt);
    assert_eq!(a, b);
    assert_eq!(a, 42);
}

#[test]
fn mem_ro_plain_matches_baseline() {
    let base = lift_const(None, false);
    let opt = lift_const(Some("BAREMETAL_LIFT_MEM_RO_PLAIN"), true);
    assert!(opt.contains("ld32(") && !opt.contains("sld32("), "{opt}");
    let (a, b) = run_const("ro", &base, &opt);
    assert_eq!(a, b);
    assert_eq!(a, 42);
}
