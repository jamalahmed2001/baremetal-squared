//! Bit-exact check harness for the out-of-line vector helpers in `rt_vec.h` (#912 piece 1.4).
//!
//! Reads every `h_*` helper from the runtime as `-DRT_NEON_HELPERS` preprocesses it, writes a table for
//! `fixtures/helper_check.c` and runs it. A helper with an alternative path (`h_x` and `h_x_scalar`) is compared
//! with its scalar reference bit for bit; every other runnable helper is run against itself as a smoke check, so a
//! new fast path only has to keep its scalar body as `RT_NH(h_x)` to be checked. Prints the coverage list.
//!
//! Knobs: `RECOMP_TEST_HELPER_ITERS` (random cases per helper and FPCR setting, default 20000; use 1000000 before
//! merging a new fast path) and `RECOMP_TEST_HELPER_SEED` (default: the fixed seed of `helper_inputs.h`).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::process::Command;

use common::*;

const CFLAGS: &[&str] = &[
    "-arch",
    "arm64",
    "-ffp-contract=off",
    "-mcpu=apple-m1",
    "-DRT_TSO",
    "-DRT_NEON_HELPERS",
];

struct Helper {
    name: String,
    params: Vec<(String, String)>,
}

/// Every `<ret> h_name(<params>) {` definition in preprocessed C: (name, return type, params), in order.
fn definitions(src: &str) -> Vec<(String, String, Vec<(String, String)>)> {
    let b = src.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut out = Vec::new();
    for (i, _) in src.match_indices("h_") {
        if i > 0 && ident(b[i - 1]) {
            continue;
        }
        let end = i + src[i..].bytes().take_while(|&c| ident(c)).count();
        let Some(close) = src[end..].strip_prefix('(').and_then(|r| r.find(')')) else {
            continue;
        };
        let args = &src[end + 1..end + 1 + close];
        if !src[end + 2 + close..].trim_start().starts_with('{') {
            continue;
        }
        let ret = src[..i]
            .trim_end()
            .rsplit(|c: char| c.is_whitespace() || c == ')')
            .next()
            .unwrap_or("");
        let params = args
            .split(',')
            .map(|p| {
                let p = p.trim();
                let (ty, name) = p.rsplit_once(' ').unwrap_or((p, ""));
                (
                    ty.trim().to_string(),
                    name.trim_start_matches('*').to_string(),
                )
            })
            .collect();
        out.push((src[i..end].to_string(), ret.to_string(), params));
    }
    out
}

/// Range of an integer argument, by its name in the runtime: FMA negations and add/sub selectors are 0 or 1,
/// compare predicates 0..32, lane offsets only 0 (the helpers index `off + k` unchecked), imm8 otherwise.
fn int_range(name: &str) -> u32 {
    match name {
        "ng" | "sc" | "sub" => 2,
        "p" => 32,
        "off" => 1,
        _ => 256,
    }
}

fn gen_table(helpers: &[Helper], defined: &[String]) -> String {
    let mut fns = String::new();
    let mut rows = String::new();
    for h in helpers {
        let scalar = format!("{}_scalar", h.name);
        let alt = defined.contains(&scalar);
        let (mut xi, mut ni) = (0, 0);
        let mut args = Vec::new();
        let mut ranges = Vec::new();
        for (ty, name) in &h.params {
            if ty == "X128" {
                args.push(format!("v[{xi}]"));
                xi += 1;
            } else {
                args.push(format!("n[{ni}]"));
                ranges.push(int_range(name).to_string());
                ni += 1;
            }
        }
        let args = args.join(", ");
        let reference = if alt { &scalar } else { &h.name };
        fns += &format!(
            "static X128 f_{0}(const X128 *v, const int *n) {{ (void)v; (void)n; return {0}({args}); }}\n\
             static X128 r_{0}(const X128 *v, const int *n) {{ (void)v; (void)n; return {reference}({args}); }}\n",
            h.name
        );
        rows += &format!(
            "  {{ \"{0}\", {1}, {xi}, {ni}, {{ {2} }}, f_{0}, r_{0}, 0, 0 }},\n",
            h.name,
            alt as u8,
            if ranges.is_empty() {
                "0".into()
            } else {
                ranges.join(", ")
            }
        );
    }
    format!("{fns}static Helper helpers[] = {{\n{rows}}};\n")
}

#[test]
fn vector_helpers_bit_exact() {
    let dir = workdir("helper_check");
    write_runtime(&dir);
    let fixtures = repo_root().join("crates/baremetal-recomp/tests/fixtures");
    for f in ["helper_check.c", "helper_inputs.h"] {
        std::fs::copy(fixtures.join(f), dir.join(f)).unwrap();
    }
    std::fs::write(
        dir.join("pp.c"),
        "#define IMAGE_BASE 0x140000000ull\n#include \"rt.h\"\n",
    )
    .unwrap();
    let pp = run(Command::new("clang")
        .args(CFLAGS)
        .args(["-E", "-P", "-I"])
        .arg(&dir)
        .arg(dir.join("pp.c")));

    let defs = definitions(&pp);
    let defined: Vec<String> = defs.iter().map(|d| d.0.clone()).collect();
    let mut helpers = Vec::new();
    let mut skipped = Vec::new();
    for (name, ret, params) in defs {
        if name.ends_with("_scalar") || helpers.iter().any(|h: &Helper| h.name == name) {
            continue;
        }
        let simple =
            |(ty, _): &(String, String)| matches!(ty.as_str(), "X128" | "int" | "unsigned");
        let nx = params.iter().filter(|p| p.0 == "X128").count();
        if ret == "X128"
            && params.iter().all(simple)
            && (1..=4).contains(&nx)
            && params.len() - nx <= 4
        {
            helpers.push(Helper { name, params });
        } else {
            skipped.push(name);
        }
    }
    std::fs::write(dir.join("helpers_gen.h"), gen_table(&helpers, &defined)).unwrap();

    let exe = dir.join("helper_check");
    run(Command::new("clang")
        .args(CFLAGS)
        .args(["-O2", "-w", "-I"])
        .arg(&dir)
        .arg(dir.join("helper_check.c"))
        .arg("-o")
        .arg(&exe));
    let iters = std::env::var("RECOMP_TEST_HELPER_ITERS").unwrap_or_else(|_| "20000".into());
    let mut cmd = Command::new(&exe);
    cmd.arg(&iters);
    if let Ok(seed) = std::env::var("RECOMP_TEST_HELPER_SEED") {
        cmd.arg(seed);
    }
    let out = cmd.output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    eprintln!(
        "{text}not run (signature: pointers, 256-bit or scalar results): {}",
        skipped.join(" ")
    );
    assert!(out.status.success(), "helper mismatches:\n{text}");
    // Guards against a parser that silently finds nothing, and against losing the #894 fast paths.
    assert!(helpers.len() > 100, "only {} helpers found", helpers.len());
    for h in [
        "h_fma_ps",
        "h_vpshufb",
        "h_vaddps",
        "h_vcmpps",
        "h_vcvtps2ph",
    ] {
        assert!(
            text.contains(&format!("alt   {h} ")),
            "{h} not checked against its scalar helper"
        );
    }
}

#[test]
fn definitions_parses_runtime_shapes() {
    let src = "static inline X128 h_a(X128 a, int m) { }\nRT_NHI X128 h_b_scalar(X128 a) {}\n\
               static inline u64 h_c(X128 a, const u8 *p) { }\n#define x h_d(1)\nnh_e(X128 a) { }";
    let d = definitions(src);
    let names: Vec<_> = d.iter().map(|d| d.0.as_str()).collect();
    assert_eq!(names, ["h_a", "h_b_scalar", "h_c"]);
    assert_eq!(d[0].1, "X128");
    assert_eq!(
        d[0].2,
        [("X128".into(), "a".into()), ("int".into(), "m".into())]
    );
    assert_eq!(d[2].2[1], ("const u8".into(), "p".into()));
}
