//! Differential: baseline lift vs BAREMETAL_LIFT_DEAD_FLAGS on the same guest ops.
#![cfg(target_os = "macos")]

use std::process::Command;

use iced_x86::code_asm::*;
use baremetal_recomp::lift::{self, Ctx, FuncIn};

fn lift_snippet(dead: bool, build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>) -> String {
    if dead {
        unsafe { std::env::set_var("BAREMETAL_LIFT_DEAD_FLAGS", "1") };
    } else {
        unsafe { std::env::remove_var("BAREMETAL_LIFT_DEAD_FLAGS") };
    }
    let at = 0x140001000u64;
    let mut a = CodeAssembler::new(64).unwrap();
    build(&mut a).unwrap();
    let bytes = a.assemble(at).unwrap();
    let mut dec = iced_x86::Decoder::with_ip(64, &bytes, at, iced_x86::DecoderOptions::NONE);
    let ins: Vec<_> = dec.iter().collect();
    let f = FuncIn {
        begin_va: at,
        end_va: at + bytes.len() as u64,
        ins: &ins,
        tables: Default::default(),
        extra: vec![],
        landing_pads: vec![],
        entries: vec![],
    };
    let ctx = Ctx {
        image_base: 0x140000000,
        is_func: &|_| false,
        saved_reads: None,
    };
    let s = lift::lift_function(&ctx, &f).unwrap();
    unsafe { std::env::remove_var("BAREMETAL_LIFT_DEAD_FLAGS") };
    s
}

fn rename_fn(body: &str, name: &str) -> String {
    let start = body.find("void f_").expect("fn");
    let rest = &body[start + 5..];
    let end = rest.find('(').expect("(");
    let old = &rest[..end];
    body.replacen(old, name, 1)
}

#[test]
fn dead_flags_matches_baseline_on_regs() {
    let base_dead = lift_snippet(false, |a| {
        a.mov(eax, ecx)?;
        a.add(eax, edx)?;
        a.add(eax, 3)?;
        a.ret()?;
        Ok(())
    });
    let opt_dead = lift_snippet(true, |a| {
        a.mov(eax, ecx)?;
        a.add(eax, edx)?;
        a.add(eax, 3)?;
        a.ret()?;
        Ok(())
    });
    let base_live = lift_snippet(false, |a| {
        let mut t = a.create_label();
        a.mov(eax, ecx)?;
        a.add(eax, edx)?;
        a.je(t)?;
        a.mov(ebx, 1)?;
        a.set_label(&mut t)?;
        a.ret()?;
        Ok(())
    });
    let opt_live = lift_snippet(true, |a| {
        let mut t = a.create_label();
        a.mov(eax, ecx)?;
        a.add(eax, edx)?;
        a.je(t)?;
        a.mov(ebx, 1)?;
        a.set_label(&mut t)?;
        a.ret()?;
        Ok(())
    });

    assert!(base_dead.contains("F.k ="), "{base_dead}");
    assert!(!opt_dead.contains("F.k ="), "{opt_dead}");
    assert!(opt_live.contains("F.k ="), "{opt_live}");

    let dir = std::env::temp_dir().join(format!("bm-dead-flags-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Minimal stubs: enough for FUNC_PROLOGUE bodies (no memory, no dispatch).
    let preamble = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
typedef int8_t s8; typedef int16_t s16; typedef int32_t s32; typedef int64_t s64;
typedef union { u8 b[16]; u16 w[8]; u32 d[4]; u64 q[2]; float f[4]; double g[2]; } X128;
typedef struct { u64 r[16]; X128 x[16]; X128 xh[16]; u64 gs_base; u64 rip; } Cpu;
enum { FK_RAW, FK_ADD, FK_ADC, FK_SUB, FK_SBB, FK_LOGIC, FK_INC, FK_DEC };
typedef struct { u8 k, sz; u64 a, b, r, c; } Fl;
static inline int fl_zf(const Fl *f) { return f->k == FK_RAW ? (f->c >> 1) & 1 : f->r == 0; }
static inline int fl_cf(const Fl *f) { return f->k == FK_RAW ? f->c & 1 : 0; }
static inline int fl_sf(const Fl *f) { return f->k == FK_RAW ? (f->c >> 2) & 1 : (f->r >> (f->sz - 1)) & 1; }
static inline int fl_of(const Fl *f) { return f->k == FK_RAW ? (f->c >> 3) & 1 : 0; }
static inline int fl_pf(const Fl *f) { return f->k == FK_RAW ? (f->c >> 4) & 1 : 0; }
u8 *IMG;
#define IMAGE_BASE 0x140000000ull
#define H(va) ((u8 *)(IMG + ((va) - IMAGE_BASE)))
static void rt_trap(const char *w) { (void)w; abort(); }
#define SPILL() do { c->r[0]=r0;c->r[1]=r1;c->r[2]=r2;c->r[3]=r3;c->r[4]=r4;c->r[5]=r5;c->r[6]=r6;c->r[7]=r7;c->r[8]=r8;c->r[9]=r9;c->r[10]=r10;c->r[11]=r11;c->r[12]=r12;c->r[13]=r13;c->r[14]=r14;c->r[15]=r15; } while(0)
#define RELOAD() do { r0=c->r[0];r1=c->r[1];r2=c->r[2];r3=c->r[3];r4=c->r[4];r5=c->r[5];r6=c->r[6];r7=c->r[7];r8=c->r[8];r9=c->r[9];r10=c->r[10];r11=c->r[11];r12=c->r[12];r13=c->r[13];r14=c->r[14];r15=c->r[15]; } while(0)
#define SPILLY() SPILL()
#define RELOADY() RELOAD()
#define FUNC_PROLOGUE() u64 r0=c->r[0],r1=c->r[1],r2=c->r[2],r3=c->r[3],r4=c->r[4],r5=c->r[5],r6=c->r[6],r7=c->r[7],r8=c->r[8],r9=c->r[9],r10=c->r[10],r11=c->r[11],r12=c->r[12],r13=c->r[13],r14=c->r[14],r15=c->r[15]; X128 x0=c->x[0],x1=c->x[1],x2=c->x[2],x3=c->x[3],x4=c->x[4],x5=c->x[5],x6=c->x[6],x7=c->x[7],x8=c->x[8],x9=c->x[9],x10=c->x[10],x11=c->x[11],x12=c->x[12],x13=c->x[13],x14=c->x[14],x15=c->x[15]; Fl F = {0}; (void)F
"#;

    // FUNC_PROLOGUE in real rt.h expands differently; strip to our stub by replacing the call.
    let fix = |s: &str, name: &str| {
        let mut b = rename_fn(s, name);
        b = b.replace("FUNC_PROLOGUE()", "FUNC_PROLOGUE()");
        b = b.replace("FUNC_PROLOGUE_Y()", "FUNC_PROLOGUE()");
        // Real prologue uses r0=c->r[0],... from macro; keep as-is if already expanded via live.
        b
    };

    let mut src = String::from(preamble);
    src.push_str(&fix(&base_dead, "dead_base"));
    src.push('\n');
    src.push_str(&fix(&opt_dead, "dead_opt"));
    src.push('\n');
    src.push_str(&fix(&base_live, "live_base"));
    src.push('\n');
    src.push_str(&fix(&opt_live, "live_opt"));
    src.push_str(
        r#"
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t next_u64(void) { rng ^= rng << 7; rng ^= rng >> 9; rng ^= rng << 8; return rng; }
int main(void) {
  unsigned long long n = 0;
  u8 img[4096]; IMG = img;
  for (int t = 0; t < 100000; t++) {
    Cpu a = {0}, b = {0};
    for (int i = 0; i < 16; i++) a.r[i] = b.r[i] = next_u64();
    dead_base(&a); dead_opt(&b);
    if (memcmp(a.r, b.r, sizeof a.r)) { printf("FAIL dead regs trial %d\n", t); return 1; }
    for (int i = 0; i < 16; i++) a.r[i] = b.r[i] = next_u64();
    live_base(&a); live_opt(&b);
    if (memcmp(a.r, b.r, sizeof a.r)) { printf("FAIL live regs trial %d\n", t); return 1; }
    n++;
  }
  printf("PASS comparisons=%llu dead_flags_vs_baseline\n", n);
  return 0;
}
"#,
    );
    std::fs::write(dir.join("diff.c"), &src).unwrap();
    let status = Command::new("clang")
        .args(["-arch", "arm64", "-O2", "-ffp-contract=off", "-Wno-unused"])
        .arg(dir.join("diff.c"))
        .arg("-o")
        .arg(dir.join("diff"))
        .status()
        .expect("clang");
    assert!(status.success(), "clang failed; src in {}", dir.display());
    let out = Command::new(dir.join("diff")).output().expect("run");
    let text = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed: {text}\n{err}");
    assert!(text.contains("PASS comparisons="), "{text}");
}
