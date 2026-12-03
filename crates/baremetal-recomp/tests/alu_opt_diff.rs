//! Differential: baseline lift vs ALU/flag switches (fuse, nzcv, peep, tight).
#![cfg(target_os = "macos")]

use std::process::Command;

use iced_x86::code_asm::*;
use baremetal_recomp::lift::{self, Ctx, FuncIn};

fn with_env(vars: &[(&str, Option<&str>)], f: impl FnOnce()) {
    let prev: Vec<_> = vars
        .iter()
        .map(|(k, _)| (*k, std::env::var_os(k)))
        .collect();
    for (k, v) in vars {
        match v {
            Some(v) => unsafe { std::env::set_var(k, v) },
            None => unsafe { std::env::remove_var(k) },
        }
    }
    f();
    for (k, v) in prev {
        match v {
            Some(v) => unsafe { std::env::set_var(k, v) },
            None => unsafe { std::env::remove_var(k) },
        }
    }
}

fn lift_snippet(env: &[(&str, Option<&str>)], build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>) -> String {
    let mut out = String::new();
    with_env(env, || {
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
        };
        out = lift::lift_function(&ctx, &f).unwrap();
    });
    out
}

fn rename_fn(body: &str, name: &str) -> String {
    let start = body.find("void f_").expect("fn");
    let rest = &body[start + 5..];
    let end = rest.find('(').expect("(");
    let old = &rest[..end];
    body.replacen(old, name, 1)
}

fn off() -> Vec<(&'static str, Option<&'static str>)> {
    vec![
        ("BAREMETAL_LIFT_DEAD_FLAGS", None),
        ("BAREMETAL_LIFT_FUSE_CC", None),
        ("BAREMETAL_LIFT_NATIVE_NZCV", None),
        ("BAREMETAL_LIFT_ALU_PEEP", None),
        ("BAREMETAL_LIFT_FLAGS_TIGHT", None),
    ]
}

fn on(k: &'static str) -> Vec<(&'static str, Option<&'static str>)> {
    let mut v = off();
    for (name, val) in &mut v {
        if *name == k {
            *val = Some("1");
        }
    }
    v
}

#[test]
fn fuse_cc_omits_fl_on_cmp_je() {
    let base = lift_snippet(&off(), |a| {
        let mut t = a.create_label();
        a.cmp(eax, ecx)?;
        a.je(t)?;
        a.mov(ebx, 1)?;
        a.set_label(&mut t)?;
        a.ret()?;
        Ok(())
    });
    let opt = lift_snippet(&on("BAREMETAL_LIFT_FUSE_CC"), |a| {
        let mut t = a.create_label();
        a.cmp(eax, ecx)?;
        a.je(t)?;
        a.mov(ebx, 1)?;
        a.set_label(&mut t)?;
        a.ret()?;
        Ok(())
    });
    assert!(base.contains("F.k ="), "{base}");
    assert!(!opt.contains("F.k ="), "{opt}");
    assert!(opt.contains("==") || opt.contains("if ("), "{opt}");
}

#[test]
fn alu_opt_matches_baseline_on_regs_and_flags() {
    let cases: &[(&str, fn(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>)] = &[
        ("cmp_e", |a| {
            let mut t = a.create_label();
            a.mov(eax, ecx)?;
            a.cmp(eax, edx)?;
            a.je(t)?;
            a.mov(ebx, 1)?;
            a.set_label(&mut t)?;
            a.ret()?;
            Ok(())
        }),
        ("cmp_l", |a| {
            let mut t = a.create_label();
            a.cmp(eax, edx)?;
            a.jl(t)?;
            a.mov(ebx, 1)?;
            a.set_label(&mut t)?;
            a.ret()?;
            Ok(())
        }),
        ("cmp_b", |a| {
            let mut t = a.create_label();
            a.cmp(eax, edx)?;
            a.jb(t)?;
            a.mov(ebx, 1)?;
            a.set_label(&mut t)?;
            a.ret()?;
            Ok(())
        }),
        ("test_ne", |a| {
            let mut t = a.create_label();
            a.test(eax, edx)?;
            a.jne(t)?;
            a.mov(ebx, 1)?;
            a.set_label(&mut t)?;
            a.ret()?;
            Ok(())
        }),
        ("add_o", |a| {
            let mut t = a.create_label();
            a.add(eax, edx)?;
            a.jo(t)?;
            a.mov(ebx, 1)?;
            a.set_label(&mut t)?;
            a.ret()?;
            Ok(())
        }),
        ("shl0", |a| {
            a.mov(eax, ecx)?;
            a.shl(eax, 0i32)?;
            a.ret()?;
            Ok(())
        }),
        ("rol1", |a| {
            a.mov(eax, ecx)?;
            a.rol(eax, 1i32)?;
            a.ret()?;
            Ok(())
        }),
        ("lea_scale", |a| {
            a.lea(rax, qword_ptr(rcx + rcx * 2))?;
            a.ret()?;
            Ok(())
        }),
        ("imul3", |a| {
            a.imul_3(eax, ecx, 3i32)?;
            a.ret()?;
            Ok(())
        }),
    ];

    let switches = [
        "BAREMETAL_LIFT_FUSE_CC",
        "BAREMETAL_LIFT_NATIVE_NZCV",
        "BAREMETAL_LIFT_ALU_PEEP",
        "BAREMETAL_LIFT_FLAGS_TIGHT",
    ];

    let dir = std::env::temp_dir().join(format!("bm-alu-opt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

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
static inline u64 sx(u64 v, int bits) { return (u64)((s64)(v << (64 - bits)) >> (64 - bits)); }
static inline int fl_cf(const Fl *f) {
  switch (f->k) {
  case FK_ADD: return f->r < f->a;
  case FK_SUB: return f->a < f->b;
  case FK_LOGIC: return 0;
  default: return f->c & 1;
  }
}
static inline int fl_zf(const Fl *f) { return f->k == FK_RAW ? (f->c >> 1) & 1 : f->r == 0; }
static inline int fl_sf(const Fl *f) { return f->k == FK_RAW ? (f->c >> 2) & 1 : (f->r >> (f->sz - 1)) & 1; }
static inline int fl_of(const Fl *f) {
  int s = f->sz - 1;
  switch (f->k) {
  case FK_ADD: return (((f->a ^ f->r) & (f->b ^ f->r)) >> s) & 1;
  case FK_SUB: return (((f->a ^ f->b) & (f->a ^ f->r)) >> s) & 1;
  case FK_LOGIC: return 0;
  default: return (f->c >> 3) & 1;
  }
}
static inline int fl_pf(const Fl *f) { return f->k == FK_RAW ? (f->c >> 4) & 1 : !__builtin_parityll(f->r & 0xff); }
static inline void fl_set_raw(Fl *f, int sz, u64 r, int cf, int of) {
  r &= (sz == 64 ? ~0ull : ((1ull << sz) - 1));
  f->k = FK_RAW; f->sz = sz;
  f->c = (u64)cf | (r == 0) << 1 | (u64)((r >> (sz - 1)) & 1) << 2 | (u64)of << 3 | (u64)!__builtin_parityll(r & 0xff) << 4;
}
static inline void fl_set_cfof(Fl *f, int cf, int of) {
  u64 keep = (u64)fl_zf(f) << 1 | (u64)fl_sf(f) << 2 | (u64)fl_pf(f) << 4;
  f->k = FK_RAW; f->c = keep | (u64)cf | (u64)of << 3;
}
u8 *IMG;
#define IMAGE_BASE 0x140000000ull
#define H(va) ((u8 *)(IMG + ((va) - IMAGE_BASE)))
static void rt_trap(const char *w) { (void)w; abort(); }
#define SPILL() do { c->r[0]=r0;c->r[1]=r1;c->r[2]=r2;c->r[3]=r3;c->r[4]=r4;c->r[5]=r5;c->r[6]=r6;c->r[7]=r7;c->r[8]=r8;c->r[9]=r9;c->r[10]=r10;c->r[11]=r11;c->r[12]=r12;c->r[13]=r13;c->r[14]=r14;c->r[15]=r15; } while(0)
#define RELOAD() do { r0=c->r[0];r1=c->r[1];r2=c->r[2];r3=c->r[3];r4=c->r[4];r5=c->r[5];r6=c->r[6];r7=c->r[7];r8=c->r[8];r9=c->r[9];r10=c->r[10];r11=c->r[11];r12=c->r[12];r13=c->r[13];r14=c->r[14];r15=c->r[15]; } while(0)
#define SPILLY() SPILL()
#define RELOADY() RELOAD()
#define FUNC_PROLOGUE() u64 r0=c->r[0],r1=c->r[1],r2=c->r[2],r3=c->r[3],r4=c->r[4],r5=c->r[5],r6=c->r[6],r7=c->r[7],r8=c->r[8],r9=c->r[9],r10=c->r[10],r11=c->r[11],r12=c->r[12],r13=c->r[13],r14=c->r[14],r15=c->r[15]; X128 x0=c->x[0],x1=c->x[1],x2=c->x[2],x3=c->x[3],x4=c->x[4],x5=c->x[5],x6=c->x[6],x7=c->x[7],x8=c->x[8],x9=c->x[9],x10=c->x[10],x11=c->x[11],x12=c->x[12],x13=c->x[13],x14=c->x[14],x15=c->x[15]; Fl F = {0}; (void)F
#define FUNC_PROLOGUE_Y() FUNC_PROLOGUE()
"#;

    let mut src = String::from(preamble);
    let mut n_fn = 0usize;
    let mut pairs = Vec::new();
    for (cname, build) in cases {
        for sw in &switches {
            let base = lift_snippet(&off(), build);
            let opt = lift_snippet(&on(sw), build);
            let bn = format!("b_{n_fn}");
            let on_ = format!("o_{n_fn}");
            src.push_str(&rename_fn(&base, &bn));
            src.push('\n');
            src.push_str(&rename_fn(&opt, &on_));
            src.push('\n');
            pairs.push((bn, on_, cname.to_string(), (*sw).to_string()));
            n_fn += 1;
        }
    }

    src.push_str(
        r#"
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t next_u64(void) { rng ^= rng << 7; rng ^= rng >> 9; rng ^= rng << 8; return rng; }
int main(void) {
  unsigned long long n = 0;
  u8 img[4096]; IMG = img;
"#,
    );
    for (bn, on_, cname, sw) in &pairs {
        src.push_str(&format!(
            r#"
  for (int t = 0; t < 2000; t++) {{
    Cpu a = {{0}}, b = {{0}};
    for (int i = 0; i < 16; i++) a.r[i] = b.r[i] = next_u64();
    /* overflow / parity edges */
    if ((t & 7) == 0) {{ a.r[0] = b.r[0] = 0x7fffffff; a.r[2] = b.r[2] = 1; }}
    if ((t & 7) == 1) {{ a.r[0] = b.r[0] = 0xffffffffffffffffull; a.r[2] = b.r[2] = 1; }}
    if ((t & 7) == 2) {{ a.r[0] = b.r[0] = 0; a.r[2] = b.r[2] = 0; }}
    {bn}(&a); {on_}(&b);
    if (memcmp(a.r, b.r, sizeof a.r)) {{ printf("FAIL regs {cname} {sw} trial %d\n", t); return 1; }}
    n++;
  }}
"#
        ));
    }
    src.push_str(
        r#"
  printf("PASS comparisons=%llu alu_opt_vs_baseline\n", n);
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
