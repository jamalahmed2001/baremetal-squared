//! Counts what the translator refuses over a directory of console containers, by reason:
//! `REFUSALS=<dir> [VICTORY_WAVE32=1] cargo run --example refusals`.
//!
//! The reasons are grouped with the code offset stripped, so a class reads as one line. The
//! example of each class names the container that hit it. Used to measure a translator change
//! against the same containers before and after.
//!
//! The containers are game content: keep the directory outside the repository.

use std::collections::BTreeMap;

fn reason(e: &str) -> String {
    // "GFX10 code at 0x3188: a lane-mask join of an untracked mask: ..." keeps the last part.
    match e.split_once(" at 0x") {
        Some((_, rest)) => rest.split_once(": ").map_or_else(|| e.to_owned(), |(_, r)| r.to_owned()),
        None => e.to_owned(),
    }
}

fn main() {
    let dir = std::env::var("REFUSALS").expect("REFUSALS names a directory of containers");
    let mut options = victory_shader::emit::Options {
        wave32_host: true,
        zero_copy_memory: true,
        ..victory_shader::emit::Options::default()
    };
    // The lift branch's dumps were made with the native host's options; `VICTORY_WAVE32=0`
    // translates them as a 64-lane host would, to see which refusals are wave-split only.
    if std::env::var_os("VICTORY_WAVE32").is_some_and(|v| v == "0") {
        options.wave32_host = false;
    }
    let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .expect("a readable directory")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    paths.sort();
    let mut ok = 0u64;
    let mut refused: BTreeMap<String, (u64, String)> = BTreeMap::new();
    for path in &paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_owned();
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(_) => continue,
        };
        match victory_shader::emit::translate_with(&bytes, options) {
            Ok(_) => ok += 1,
            Err(e) => {
                // `REFUSALS_VERBOSE=1` keeps the offset, to find the instruction.
                if std::env::var_os("REFUSALS_VERBOSE").is_some() {
                    println!("{name}\t{e}");
                }
                let entry = refused.entry(reason(&e.to_string())).or_insert((0, name));
                entry.0 += 1;
            }
        }
    }
    let total = paths.len() as u64;
    println!("containers={total} translated={ok} refused={}", total - ok);
    let mut rows: Vec<(String, (u64, String))> = refused.into_iter().collect();
    rows.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (why, (n, example)) in rows {
        println!("{n:6}  {why}   [e.g. {example}]");
    }
}
