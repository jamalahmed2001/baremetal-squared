//! End-to-end L2 test: byte-signature matching, native (`On`), check mode (`Check`), and mismatch trapping.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::collections::HashMap;
use std::process::Command;

use baremetal_recomp::host_lib::{self, HostLibMode, Routine};
use baremetal_recomp::{image::Image, lift_image_with_host_lib};
use common::*;

const FIXTURE_C: &str = r#"
#define X __declspec(dllexport)
#define N __attribute__((naked))
typedef unsigned long long u64; typedef unsigned u32; typedef unsigned short u16;
X N void *hl_memcpy(void *d, const void *s, u64 n) { __asm__ volatile(".byte 0x57,0x56,0x48,0x8b,0xc1,0x48,0x8b,0xf9,0x48,0x8b,0xf2,0x49,0x8b,0xc8,0xf3,0xa4,0x5e,0x5f,0xc3"); }
X N void *hl_memset(void *d, int v, u64 n) { __asm__ volatile(".byte 0x57,0x4c,0x8b,0xd9,0x48,0x8b,0xf9,0x0f,0xb6,0xc2,0x49,0x8b,0xc8,0xf3,0xaa,0x4c,0x89,0xd8,0x5f,0xc3"); }
X N int hl_memcmp(const void *a, const void *b, u64 n) { __asm__ volatile(".byte 0x31,0xc0,0x4d,0x85,0xc0,0x74,0x17,0x0f,0xb6,0x01,0x44,0x0f,0xb6,0x0a,0x44,0x29,0xc8,0x75,0x0b,0x48,0xff,0xc1,0x48,0xff,0xc2,0x49,0xff,0xc8,0x75,0xe9,0xc3"); }
X N u64 hl_strlen(const char *s) { __asm__ volatile(".byte 0x57,0x48,0x8b,0xf9,0x48,0x83,0xc9,0xff,0x31,0xc0,0xf2,0xae,0x48,0xf7,0xd1,0x48,0x8d,0x41,0xff,0x5f,0xc3"); }
X N u64 hl_wcslen(const u16 *s) { __asm__ volatile(".byte 0x48,0x89,0xc8,0x66,0x83,0x38,0x00,0x74,0x06,0x48,0x83,0xc0,0x02,0xeb,0xf4,0x48,0x29,0xc8,0x48,0xd1,0xe8,0xc3"); }
X N int hl_strcmp(const char *a, const char *b) { __asm__ volatile(".byte 0x0f,0xb6,0x01,0x44,0x0f,0xb6,0x02,0x44,0x29,0xc0,0x75,0x0d,0x45,0x85,0xc0,0x74,0x08,0x48,0xff,0xc1,0x48,0xff,0xc2,0xeb,0xe7,0xc3"); }
X N const char *hl_strchr(const char *s, int c) { __asm__ volatile(".byte 0x0f,0xb6,0x01,0x38,0xd0,0x74,0x09,0x84,0xc0,0x74,0x09,0x48,0xff,0xc1,0xeb,0xf0,0x48,0x89,0xc8,0xc3,0x31,0xc0,0xc3"); }
X N double hl_sqrt(double x) { __asm__ volatile(".byte 0xf2,0x0f,0x51,0xc0,0xc3"); }
X N float hl_sqrtf(float x) { __asm__ volatile(".byte 0xf3,0x0f,0x51,0xc0,0xc3"); }
X N double hl_floor(double x) { __asm__ volatile(".byte 0xc4,0xe3,0x79,0x0b,0xc0,0x01,0xc3"); }
X N double hl_ceil(double x) { __asm__ volatile(".byte 0xc4,0xe3,0x79,0x0b,0xc0,0x02,0xc3"); }
X N double hl_trunc(double x) { __asm__ volatile(".byte 0xc4,0xe3,0x79,0x0b,0xc0,0x03,0xc3"); }
X N float hl_floorf(float x) { __asm__ volatile(".byte 0xc4,0xe3,0x79,0x0a,0xc0,0x01,0xc3"); }
X N float hl_ceilf(float x) { __asm__ volatile(".byte 0xc4,0xe3,0x79,0x0a,0xc0,0x02,0xc3"); }
X N float hl_truncf(float x) { __asm__ volatile(".byte 0xc4,0xe3,0x79,0x0a,0xc0,0x03,0xc3"); }
X N void hl_spin_lock(u32 *p) { __asm__ volatile(".byte 0xb8,0x01,0x00,0x00,0x00,0x87,0x01,0x85,0xc0,0x74,0x04,0xf3,0x90,0xeb,0xf1,0xc3"); }
X N void hl_spin_unlock(u32 *p) { __asm__ volatile(".byte 0xc7,0x01,0x00,0x00,0x00,0x00,0xc3"); }
X N u32 hl_atomic_inc(u32 *p) { __asm__ volatile(".byte 0xb8,0x01,0x00,0x00,0x00,0xf0,0x0f,0xc1,0x01,0xff,0xc0,0xc3"); }
X N u32 hl_atomic_dec(u32 *p) { __asm__ volatile(".byte 0xb8,0xff,0xff,0xff,0xff,0xf0,0x0f,0xc1,0x01,0xff,0xc8,0xc3"); }
X u64 hl_decoy(u64 x) { return x * 5 + 7; }
int DllMain(void *h, u32 r, void *x) { (void)h; (void)r; (void)x; return 1; }
"#;

const DRIVER_C: &str = r#"
#include "rt.h"
static u32 sym(const char *p, const char *w) {
  FILE *f = fopen(p, "r"); char n[64]; u32 r = 0;
  while (fscanf(f, "%63s %x", n, &r) == 2) if (!strcmp(n, w)) { fclose(f); return r; }
  fclose(f); exit(3);
}
static int sgn(s32 x) { return x < 0 ? -1 : x > 0 ? 1 : 0; }
int main(int argc, char **argv) {
  (void)argc; FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  u8 *img = calloc(1, (size_t)n); if (fread(img, 1, (size_t)n, f) != (size_t)n) return 2;
  fclose(f); rt_init(img, (u64)n); const char *e = argv[2];
  u8 src[32], dst[32]; for (int i = 0; i < 32; i++) src[i] = (u8)(i * 7 + 3);
  memset(dst, 0, sizeof dst);
  u64 r = rt_call_win64(sym(e, "hl_memcpy"), (u64)dst, (u64)src, 29, 0, 0, 0, 0, 0);
  printf("cp=%d,%d ", r == (u64)dst, memcmp(dst, src, 29) == 0);
  r = rt_call_win64(sym(e, "hl_memset"), (u64)dst, 0xab, 17, 0, 0, 0, 0, 0);
  printf("st=%d,%02x,%02x ", r == (u64)dst, dst[16], dst[17]);
  printf("mc=%d,%d,%d ", sgn((s32)rt_call_win64(sym(e, "hl_memcmp"), (u64)"abc", (u64)"abc", 3, 0, 0, 0, 0, 0)),
    sgn((s32)rt_call_win64(sym(e, "hl_memcmp"), (u64)"abb", (u64)"abc", 3, 0, 0, 0, 0, 0)),
    sgn((s32)rt_call_win64(sym(e, "hl_memcmp"), (u64)"\xff", (u64)"\x01", 1, 0, 0, 0, 0, 0)));
  u16 ws[] = { 'a', 'b', 'c', 0x2603, 0 }; const char *hay = "xyz!123";
  printf("sl=%llu,%llu wl=%llu sc=%d,%d ch=%lld,%llu\n",
    (unsigned long long)rt_call_win64(sym(e, "hl_strlen"), (u64)"", 0, 0, 0, 0, 0, 0, 0),
    (unsigned long long)rt_call_win64(sym(e, "hl_strlen"), (u64)"hello world", 0, 0, 0, 0, 0, 0, 0),
    (unsigned long long)rt_call_win64(sym(e, "hl_wcslen"), (u64)ws, 0, 0, 0, 0, 0, 0, 0),
    sgn((s32)rt_call_win64(sym(e, "hl_strcmp"), (u64)"alpha", (u64)"alpha", 0, 0, 0, 0, 0, 0)),
    sgn((s32)rt_call_win64(sym(e, "hl_strcmp"), (u64)"alpha", (u64)"beta", 0, 0, 0, 0, 0, 0)),
    (long long)(rt_call_win64(sym(e, "hl_strchr"), (u64)hay, '!', 0, 0, 0, 0, 0, 0) - (u64)hay),
    (unsigned long long)rt_call_win64(sym(e, "hl_strchr"), (u64)hay, '?', 0, 0, 0, 0, 0, 0));
  X128 x; float f1 = -2.25f, f2 = 16.0f; double d1 = 0, d2 = 0; memcpy(&d1, &f1, 4); memcpy(&d2, &f2, 4);
  rt_call_win64(sym(e, "hl_sqrt"), 0, 0, 0, 0, 9.0, 0, 0, &x); printf("m=%.1f,", x.g[0]);
  rt_call_win64(sym(e, "hl_sqrt"), 0, 0, 0, 0, -1.0, 0, 0, &x); printf("%016llx,", (unsigned long long)x.q[0]);
  rt_call_win64(sym(e, "hl_floor"), 0, 0, 0, 0, -2.25, 0, 0, &x); printf("%.1f,", x.g[0]);
  rt_call_win64(sym(e, "hl_ceil"), 0, 0, 0, 0, 2.25, 0, 0, &x); printf("%.1f,", x.g[0]);
  rt_call_win64(sym(e, "hl_trunc"), 0, 0, 0, 0, -2.75, 0, 0, &x); printf("%.1f,", x.g[0]);
  rt_call_win64(sym(e, "hl_floorf"), 0, 0, 0, 0, d1, 0, 0, &x); printf("%.1f,", x.f[0]);
  rt_call_win64(sym(e, "hl_ceilf"), 0, 0, 0, 0, d1, 0, 0, &x); printf("%.1f,", x.f[0]);
  rt_call_win64(sym(e, "hl_truncf"), 0, 0, 0, 0, d1, 0, 0, &x); printf("%.1f,", x.f[0]);
  rt_call_win64(sym(e, "hl_sqrtf"), 0, 0, 0, 0, d2, 0, 0, &x); printf("%.1f\n", x.f[0]);
  u32 lock = 0, cnt = 10;
  rt_call_win64(sym(e, "hl_spin_lock"), (u64)&lock, 0, 0, 0, 0, 0, 0, 0); u32 held = lock;
  rt_call_win64(sym(e, "hl_spin_unlock"), (u64)&lock, 0, 0, 0, 0, 0, 0, 0);
  printf("lk=%u,%u inc=%llu dec=%llu d=%llu\n", held, lock,
    (unsigned long long)rt_call_win64(sym(e, "hl_atomic_inc"), (u64)&cnt, 0, 0, 0, 0, 0, 0, 0),
    (unsigned long long)rt_call_win64(sym(e, "hl_atomic_dec"), (u64)&cnt, 0, 0, 0, 0, 0, 0, 0),
    (unsigned long long)rt_call_win64(sym(e, "hl_decoy"), 8, 0, 0, 0, 0, 0, 0, 0));
  return 0;
}
"#;

#[test]
fn host_lib_matches_executes_and_checks_routines() {
    let dir = workdir("host_lib");
    std::fs::write(dir.join("hl.c"), FIXTURE_C).unwrap();
    std::fs::write(dir.join("driver.c"), DRIVER_C).unwrap();
    std::fs::write(dir.join("rt.h"), baremetal_recomp::lift::RT_HEADER).unwrap();
    std::fs::write(dir.join("rt_host.c"), baremetal_recomp::RT_HOST_C).unwrap();
    let dll = dir.join("hl.dll");
    run(Command::new(repo_root().join("tools/macos/gnullvm-cc.sh"))
        .args(["-O1", "-funwind-tables", "-ffreestanding", "-nostdlib", "-shared", "-Wl,--entry=DllMain", "-o"])
        .arg(&dll).arg(dir.join("hl.c")));
    let data = std::fs::read(&dll).unwrap();
    let img = Image::parse(&data).unwrap();
    let matches = host_lib::scan(&img, &baremetal_recomp::groups(&img, &[]).unwrap(), &HashMap::new());
    let by_name: HashMap<&str, u32> = img.info.exports.iter().filter_map(|e| Some((e.name.as_deref()?, e.rva?))).collect();
    for (name, routine) in [
        ("hl_memcpy", Routine::Memcpy), ("hl_memset", Routine::Memset), ("hl_memcmp", Routine::Memcmp),
        ("hl_strlen", Routine::Strlen), ("hl_wcslen", Routine::Wcslen), ("hl_strcmp", Routine::Strcmp),
        ("hl_strchr", Routine::Strchr), ("hl_sqrt", Routine::Sqrt), ("hl_sqrtf", Routine::Sqrtf),
        ("hl_floor", Routine::Floor), ("hl_ceil", Routine::Ceil), ("hl_trunc", Routine::Trunc),
        ("hl_floorf", Routine::Floorf), ("hl_ceilf", Routine::Ceilf), ("hl_truncf", Routine::Truncf),
        ("hl_spin_lock", Routine::SpinLockU32), ("hl_spin_unlock", Routine::SpinUnlockU32),
        ("hl_atomic_inc", Routine::AtomicIncU32), ("hl_atomic_dec", Routine::AtomicDecU32),
    ] {
        assert_eq!(matches[&by_name[name]].sig.routine, routine, "{name}");
    }
    assert!(!matches.contains_key(&by_name["hl_decoy"]));
    let mut flat = vec![0u8; img.info.size_of_image as usize];
    for s in &img.info.sections {
        let raw = &data[s.file_offset as usize..(s.file_offset + s.file_size) as usize];
        flat[s.rva as usize..s.rva as usize + raw.len()].copy_from_slice(raw);
    }
    std::fs::write(dir.join("image.bin"), flat).unwrap();
    std::fs::write(dir.join("exports.txt"), by_name.iter().map(|(n, r)| format!("{n} {r:#x}\n")).collect::<String>()).unwrap();
    let build_run = |tag: &str, src: &str| {
        let (uc, bin) = (dir.join(format!("u_{tag}.c")), dir.join(format!("r_{tag}")));
        std::fs::write(&uc, src).unwrap();
        run(Command::new("clang").args(["-arch", "arm64", "-O2", "-ffp-contract=off", "-DRT_TSO", "-Wno-unused", "-I"])
            .arg(&dir).arg(&uc).arg(dir.join("rt_host.c")).arg(dir.join("driver.c")).args(["-o"]).arg(&bin));
        Command::new(&bin).arg(dir.join("image.bin")).arg(dir.join("exports.txt")).output().unwrap()
    };
    let (off, on, chk) = (
        lift_image_with_host_lib(&img, HostLibMode::Off).unwrap(),
        lift_image_with_host_lib(&img, HostLibMode::On).unwrap(),
        lift_image_with_host_lib(&img, HostLibMode::Check).unwrap(),
    );
    let (o_off, o_on, o_chk) = (build_run("off", &off.c), build_run("on", &on.c), build_run("chk", &chk.c));
    assert!(o_off.status.success() && o_on.status.success() && o_chk.status.success());
    assert_eq!(o_on.stdout, o_off.stdout, "On diverged from Off");
    assert_eq!(o_chk.stdout, o_off.stdout, "Check diverged from Off");
    // Deliberate mismatch must trap in Check mode.
    let rva = by_name["hl_strlen"];
    let bad = chk.c
        .replacen(&format!("rt_host_check_strlen(c, fl_{rva:x},"), "rt_host_check_strlen(c, bad_strlen,", 1)
        .replacen(&format!("static void fl_{rva:x}"), &format!("static void bad_strlen(Cpu *c) {{ c->r[0] = 999; c->r[4] += 8; }}\nstatic void fl_{rva:x}"), 1);
    let o_bad = build_run("bad", &bad);
    assert!(!o_bad.status.success() && String::from_utf8_lossy(&o_bad.stderr).contains("rt_host_lib mismatch"));
}
