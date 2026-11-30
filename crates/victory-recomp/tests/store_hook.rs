//! Store-hook litmus + microbench (aarch64). See `reports/arm-store-hook.md`.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::path::{Path, PathBuf};
use std::process::Command;

fn workdir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap_or_else(|e| panic!("spawn {cmd:?}: {e}"));
    assert!(
        out.status.success(),
        "{cmd:?} failed ({}):\n{}{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn build_driver(dir: &Path) {
    std::fs::write(dir.join("rt.h"), victory_recomp::lift::RT_HEADER).unwrap();
    std::fs::write(dir.join("rt_host.c"), victory_recomp::RT_HOST_C).unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store_hook_driver.c");
    std::fs::copy(&src, dir.join("store_hook_driver.c")).unwrap();
    run(Command::new("clang")
        .args(["-arch", "arm64", "-O2", "-Wno-unused", "-DRT_MULTI", "-I"])
        .arg(dir)
        .arg(dir.join("store_hook_driver.c"))
        .arg(dir.join("rt_host.c"))
        .arg("-o")
        .arg(dir.join("store_hook")));
}

#[test]
fn store_hook_litmus_every_shared_store_dirties() {
    let dir = workdir("store_hook_litmus");
    build_driver(&dir);
    let out = run(Command::new(dir.join("store_hook")).current_dir(&dir));
    assert!(out.contains("litmus ok"), "unexpected output: {out}");
}

#[test]
fn store_hook_bench_prints_ns_per_store() {
    let dir = workdir("store_hook_bench");
    build_driver(&dir);
    let out = run(Command::new(dir.join("store_hook"))
        .arg("bench")
        .current_dir(&dir));
    eprintln!("{out}");
    assert!(out.contains("bench ns/store"), "{out}");
    assert!(out.contains("prediction:"), "{out}");
    // Repeat armed hits must skip store_open_add (TLS added-page cache). Without the
    // cache, armed_hit ≈ armed_miss (~17 ns); with it, hit is a TLS compare (few ns).
    let hit = parse_bench_field(&out, "armed_hit=");
    let _miss = parse_bench_field(&out, "armed_miss=");
    // Miss also caches the last page in TLS, so hit≈miss in ns; bound the absolute cost.
    assert!(
        hit < 12.0,
        "armed_hit ({hit} ns) should stay near a TLS compare, got: {out}"
    );
    let plain = parse_bench_field(&out, "plain=");
    let disarmed = parse_bench_field(&out, "disarmed=");
    // Inline flag check: disarmed must stay near a plain store (not a far bl + frame).
    assert!(
        disarmed < plain + 3.0 || disarmed < 5.0,
        "disarmed ({disarmed} ns) should be near plain ({plain} ns): {out}"
    );
}

fn parse_bench_field(out: &str, key: &str) -> f64 {
    let line = out
        .lines()
        .find(|l| l.contains("bench ns/store"))
        .unwrap_or(out);
    let after = line
        .split(key)
        .nth(1)
        .unwrap_or_else(|| panic!("missing {key} in {out}"));
    let tok = after.split_whitespace().next().unwrap_or("");
    tok.parse::<f64>()
        .unwrap_or_else(|e| panic!("parse {key}{tok:?}: {e} in {out}"))
}
