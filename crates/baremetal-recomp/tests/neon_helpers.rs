//! Exactness of the NEON fast paths in `rt_vec.h` (`-DRT_NEON_HELPERS`, on by default in
//! `tools/macos/lift-all.sh`; `BAREMETAL_LIFT_NEON_HELPERS=0` disables it): `fixtures/neon_helpers.c` compares each fast path with its scalar
//! helper bit for bit over edge and random inputs and under several FPCR settings. It is
//! built with the flags `tools/macos/lift-all.sh` uses, once more at -O1, so the result does not depend
//! on one optimisation level, and with `-DRT_FPCR_AH` (`BAREMETAL_LIFT_FPCR_AH=1`) under FPCR.AH settings.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::process::Command;

use common::*;

fn build_and_run(opt: &str, extra: &[&str]) -> String {
    let dir = workdir(&format!("neon_helpers{opt}{}", extra.concat()));
    write_runtime(&dir);
    let src = dir.join("neon_helpers.c");
    let fixtures = repo_root().join("crates/baremetal-recomp/tests/fixtures");
    std::fs::copy(fixtures.join("neon_helpers.c"), &src).unwrap();
    std::fs::copy(fixtures.join("helper_inputs.h"), dir.join("helper_inputs.h")).unwrap();
    let exe = dir.join("neon_helpers");
    run(Command::new("clang")
        .args(["-arch", "arm64", opt, "-ffp-contract=off", "-mcpu=apple-m1"])
        .args(["-mllvm", "-disable-machine-sink", "-mllvm", "-enable-misched=false"])
        .args(["-DRT_TSO", "-DRT_NEON_HELPERS", "-Wno-unused", "-w"])
        .args(extra)
        .arg("-I")
        .arg(&dir)
        .arg(&src)
        .arg("-o")
        .arg(&exe));
    run(Command::new(&exe).arg("200000"))
}

#[test]
fn neon_fast_paths_match_scalar_bits() {
    for (opt, extra) in [("-O2", &[][..]), ("-O1", &[][..]), ("-O2", &["-DRT_FPCR_AH"][..])] {
        let out = build_and_run(opt, extra);
        eprintln!("{opt} {extra:?}:\n{out}");
        assert!(out.contains("PASS: 0 mismatches"), "{opt} {extra:?}:\n{out}");
    }
}

/// Without the define (`BAREMETAL_LIFT_NEON_HELPERS=0`), the scalar helpers keep their names.
#[test]
fn default_build_keeps_scalar_names() {
    let h = baremetal_recomp::lift::RT_HEADER;
    assert!(h.contains("#define RT_NH(n) n\n"));
    assert!(h.contains("static inline X128 RT_NH(h_fma_ps)(X128 a, X128 b, X128 c, int ng, int sc)"));
    assert!(h.contains("#if defined(RT_NEON_HELPERS) && defined(__aarch64__)"));
}
