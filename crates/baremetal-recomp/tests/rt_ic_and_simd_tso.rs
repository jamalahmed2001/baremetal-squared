//! Tests for W1-09 runtime and TSO optimizations:
//! 1. Enlarged 4096-entry thread-local `rt_ic` caching both lifted functions and `imp_area` COM/HLE thunks.
//! 2. 128-bit SSE/AVX loads/stores (`o_ld128`/`o_st128`) omitting `dmb ishld`/`dmb ish` under `-DRT_TSO`
//!    while scalar shared accesses still emit `ldar`/`ldapr`/`stlr`.
#![cfg(target_os = "macos")]

mod common;

use std::process::Command;

use common::*;
use iced_x86::code_asm::*;

#[test]
fn enlarged_rt_ic_caches_imp_area_thunks_and_lifted_functions() {
    if !have_tools() {
        eprintln!("skipped: needs clang");
        return;
    }
    let dir = workdir("rt_ic_imp_cache");
    write_runtime(&dir);
    let harness = r#"
#define IMAGE_BASE 0x140000000ull
#define RT_MULTI
#include "rt_host.c"
#include <assert.h>

static u64 imp_calls = 0;
static u64 fn_calls = 0;

static u64 host_add4(u64 a, u64 b, u64 c, u64 d) {
  imp_calls++;
  return a + b + c + d;
}

static u64 host_sum8(u64 a0, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 a6, u64 a7) {
  imp_calls++;
  return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

static double host_mul_f64(double a, double b) {
  imp_calls++;
  return a * b;
}

static void host_raw(Cpu *c) {
  imp_calls++;
  c->r[0] = c->r[1] ^ 0x55AA55AAull;
}

static void lifted_fn(Cpu *c) {
  fn_calls++;
  c->r[0] = c->r[1] + 42;
  c->r[4] += 8;
}

static u8 *unit_img;
static const RtEntry unit_tab[] = {
  { 0x1000, lifted_fn, 0 },
  { 0x2000, lifted_fn, 1 }, /* landing pad: must NOT be cached in rt_ic */
};
static const unsigned unit_n = 2;
static const RtUnit unit_desc = { &unit_img, unit_tab, &unit_n };

int main(void) {
  assert(RT_IC_SIZE == 4096);
  static _Alignas(4096) u8 fake_image[0x4000];
  rt_image_add(fake_image, sizeof fake_image, &unit_desc);

  /* Bind 2048 COM/HLE thunks to verify the 4096-entry IC caches them without thrashing. */
  enum { N = 2048 };
  static u64 thunks[N];
  for (unsigned i = 0; i < N; i++) {
    RtImport imp = { 0 };
    imp.name = "com_method";
    if (i % 4 == 0) {
      imp.fn = (void *)host_add4;
      imp.argc = 4;
      imp.ret = RT_RET_I64;
    } else if (i % 4 == 1) {
      imp.fn = (void *)host_sum8;
      imp.argc = 8;
      imp.ret = RT_RET_I64;
    } else if (i % 4 == 2) {
      imp.fn = (void *)host_mul_f64;
      imp.argc = 2;
      imp.fmask = 3;
      imp.ret = RT_RET_F64;
    } else {
      imp.raw = host_raw;
    }
    thunks[i] = rt_import_bind(&imp);
  }

  static _Alignas(16) u8 stack[4096];
  Cpu c;
  memset(&c, 0, sizeof c);

  /* First pass: miss and populate rt_ic with tagged RtImport pointers. */
  for (unsigned i = 0; i < N; i++) {
    u64 sp = (u64)(stack + sizeof stack - 0x80);
    st64((u8 *)sp, 0);
    st64((u8 *)(sp + 8 + 32), 10);
    st64((u8 *)(sp + 8 + 40), 20);
    st64((u8 *)(sp + 8 + 48), 30);
    st64((u8 *)(sp + 8 + 56), 40);
    c.r[4] = sp;
    c.r[1] = 1; c.r[2] = 2; c.r[8] = 3; c.r[9] = 4;
    c.x[0].g[0] = 3.5; c.x[1].g[0] = 2.0;
    rt_dispatch(&c, thunks[i]);
    assert(c.r[4] == sp + 8);
    if (i % 4 == 0) assert(c.r[0] == 10);
    else if (i % 4 == 1) assert(c.r[0] == 110);
    else if (i % 4 == 2) assert(c.x[0].g[0] == 7.0);
    else assert(c.r[0] == (1ull ^ 0x55AA55AAull));

    /* Verify slot in rt_ic is populated and tagged with RT_IC_IMP_TAG. */
    RtIc *slot = &rt_ic[rt_ic_index(thunks[i])];
    assert(slot->target == thunks[i]);
    assert((slot->ptr & RT_IC_IMP_TAG) != 0);
    assert((const RtImport *)(slot->ptr ^ RT_IC_IMP_TAG) == &imps[i]);
  }

  /* Verify all 2048 sequential imp_area thunks are STILL resident (zero collisions in 4096-entry IC). */
  for (unsigned i = 0; i < N; i++) {
    RtIc *slot = &rt_ic[rt_ic_index(thunks[i])];
    assert(slot->target == thunks[i]);
    assert((slot->ptr & RT_IC_IMP_TAG) != 0);
  }

  /* Second pass: every call hits the IC fast path and produces identical results. */
  u64 before = imp_calls;
  for (unsigned i = 0; i < N; i++) {
    u64 sp = (u64)(stack + sizeof stack - 0x80);
    st64((u8 *)sp, 0);
    st64((u8 *)(sp + 8 + 32), 10);
    st64((u8 *)(sp + 8 + 40), 20);
    st64((u8 *)(sp + 8 + 48), 30);
    st64((u8 *)(sp + 8 + 56), 40);
    c.r[4] = sp;
    c.r[1] = 1; c.r[2] = 2; c.r[8] = 3; c.r[9] = 4;
    c.x[0].g[0] = 3.5; c.x[1].g[0] = 2.0;
    rt_dispatch(&c, thunks[i]);
    if (i % 4 == 0) assert(c.r[0] == 10);
    else if (i % 4 == 1) assert(c.r[0] == 110);
    else if (i % 4 == 2) assert(c.x[0].g[0] == 7.0);
    else assert(c.r[0] == (1ull ^ 0x55AA55AAull));
  }
  assert(imp_calls - before == N);

  /* Lifted function caches untagged RtFn; landing pad (pad=1) is NOT cached. */
  u64 fn_va = (u64)(fake_image + 0x1000);
  u64 pad_va = (u64)(fake_image + 0x2000);
  c.r[4] = (u64)(stack + sizeof stack - 0x40);
  c.r[1] = 5;
  rt_dispatch(&c, fn_va);
  assert(c.r[0] == 47 && fn_calls == 1);
  RtIc *fn_slot = &rt_ic[rt_ic_index(fn_va)];
  assert(fn_slot->target == fn_va && (fn_slot->ptr & RT_IC_IMP_TAG) == 0 && (RtFn)fn_slot->ptr == lifted_fn);

  c.r[4] = (u64)(stack + sizeof stack - 0x40);
  c.r[1] = 6;
  rt_dispatch(&c, pad_va);
  assert(c.r[0] == 48 && fn_calls == 2);
  RtIc *pad_slot = &rt_ic[rt_ic_index(pad_va)];
  assert(pad_slot->target != pad_va);

  printf("PASS\n");
  return 0;
}
"#;
    std::fs::write(dir.join("test_ic.c"), harness).unwrap();
    run(Command::new("clang")
        .args(["-arch", "arm64", "-O2", "-I"])
        .arg(&dir)
        .arg(dir.join("test_ic.c"))
        .arg("-o")
        .arg(dir.join("test_ic")));
    let out = run(Command::new(dir.join("test_ic")).current_dir(&dir));
    assert_eq!(out.trim(), "PASS");
}

#[test]
fn simd_128bit_loads_and_stores_omit_dmb_under_rt_tso() {
    if !have_tools() {
        eprintln!("skipped: needs clang");
        return;
    }
    let cases = vec![
        case("simd_tso", "vec_copy_128", Kind::Int, |a, _| {
            a.movups(xmm0, xmmword_ptr(rcx))?;
            a.movups(xmmword_ptr(rdx), xmm0)?;
            a.ret()
        }),
        case("simd_tso", "scalar_copy_32", Kind::Int, |a, _| {
            a.mov(eax, dword_ptr(rcx))?;
            a.mov(dword_ptr(rdx), eax)?;
            a.ret()
        }),
    ];
    let (dir, _) = prepare("simd_tso_asm", &cases, 0);
    write_runtime(&dir);
    let asm = run(Command::new("clang")
        .args([
            "-arch",
            "arm64",
            "-O2",
            "-ffp-contract=off",
            "-Wno-unused",
            "-DRT_TSO",
            "-S",
            "-o",
            "-",
            "-I",
        ])
        .arg(&dir)
        .arg(dir.join("unit.c")));
    // Split assembly per function and verify:
    // - 128-bit SIMD function emits zero `dmb` barriers;
    // - 32-bit scalar function still emits ordered acquire/release accesses.
    let mut vec_dmb = 0usize;
    let mut scalar_ordered = 0usize;
    let mut cur = "";
    for line in asm.lines() {
        let trimmed = line.trim();
        if let Some((sym, _)) = trimmed.split_once(':') {
            if sym.starts_with("_f_") {
                cur = sym;
                continue;
            }
        }
        if cur == "_f_0" && trimmed.starts_with("dmb") {
            vec_dmb += 1;
        }
        if cur != "_f_0"
            && !cur.is_empty()
            && (trimmed.starts_with("ldar")
                || trimmed.starts_with("ldapr")
                || trimmed.starts_with("stlr"))
        {
            scalar_ordered += 1;
        }
    }
    assert_eq!(vec_dmb, 0, "o_ld128/o_st128 must not emit dmb under -DRT_TSO:\n{asm}");
    assert!(
        scalar_ordered >= 2,
        "scalar sld32/sst32 must still emit ldar/ldapr/stlr under -DRT_TSO:\n{asm}"
    );
}
