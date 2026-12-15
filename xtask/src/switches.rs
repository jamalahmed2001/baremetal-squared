//! The switch registry's tools: `docs/switches.md` from the table in
//! `crates/baremetal-core/src/switches/list.rs`, and a check that code and docs agree with it.
//!
//! The check fails on any disagreement (#22): a name code or a script reads that the table lacks,
//! an entry nothing reads, or a stale page.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result};
use baremetal_core::switches::{self, Kind, Rule, Scope, Status, Switch};

/// The generated page.
const DOC: &str = "docs/switches.md";
/// Longer notes, one file per switch (`<NAME>.md`, with or without the `BAREMETAL_` prefix).
const NOTES: &str = "docs/switches/";
/// The table itself; its own names are not reads.
const TABLE: &str = "crates/baremetal-core/src/switches/";

/// `BAREMETAL_*` names in code that are not switches, with the reason. (The registry's own tests
/// invent names too; the check does not read the registry's files.)
const NOT_SWITCHES: &[(&str, &str)] = &[
    (
        "BAREMETAL_GIT_COMMIT",
        "build.rs passes it to env! at compile time",
    ),
    (
        "BAREMETAL_SHADER_SOURCE_HASH",
        "build.rs passes it to env! at compile time",
    ),
    (
        "BAREMETAL_GIT_BRANCH",
        "build.rs passes it to env! at compile time",
    ),
    (
        "BAREMETAL_EMBEDDED_SETTINGS",
        "a C preprocessor define build.rs passes to launcher_settings.m, not an environment variable",
    ),
    (
        "BAREMETAL_TEST_EXPLICIT_MUTE_CHILD",
        "a variable the CoreAudio mute test sets for its own child process",
    ),
    (
        "BAREMETAL_X",
        "a name the switch-parsing unit test passes, never read from the environment",
    ),
    (
        "BAREMETAL_Y",
        "a name the switch-parsing unit test passes, never read from the environment",
    ),
    (
        "BAREMETAL_TEST_ENV_ON_SWITCH",
        "a variable the env_on unit test sets and reads",
    ),
    (
        "BAREMETAL_DEBUG_ELSEWHERE",
        "a made-up name the translation-key unit test expects to be left out",
    ),
    (
        "BAREMETAL_UCRT_T",
        "a variable the C runtime environment test sets and reads",
    ),
    (
        "BAREMETAL_UCRT_MISSING",
        "a name the C runtime environment test expects to be unset",
    ),
    (
        "BAREMETAL_CASE_TEST",
        "a variable the C runtime environment test sets and reads",
    ),
    (
        "BAREMETAL_TEST_ENV_5E2B",
        "a variable the Win32 environment test sets and reads",
    ),
];

/// `cargo xtask switches`: writes `docs/switches.md`.
pub fn write(root: &Path) -> Result<()> {
    let text = page(root)?;
    std::fs::write(root.join(DOC), &text).with_context(|| format!("writing {DOC}"))?;
    println!("wrote {DOC}: {} switches", switches::ALL.len());
    Ok(())
}

/// Names of the approved default-on switches ([`switches::APPROVED`]), in its order.
fn seeded_names() -> impl Iterator<Item = &'static str> {
    switches::APPROVED.iter().map(|s| s.name)
}

/// `cargo xtask switches --seeded`: prints each default-on seeded switch name, one per line.
pub fn seeded() -> Result<()> {
    for name in seeded_names() {
        println!("{name}");
    }
    Ok(())
}

/// `cargo xtask switches --check`: prints a warning for each disagreement, and fails if there is one.
pub fn check(root: &Path, verbose: bool) -> Result<()> {
    let mut warnings = 0;
    let mut warn = |text: String| {
        println!("warning: {text}");
        warnings += 1;
    };

    let expected = page(root)?;
    match std::fs::read_to_string(root.join(DOC)) {
        Ok(text) if text == expected => {}
        Ok(_) => warn(format!("{DOC} is out of date: run `cargo xtask switches`")),
        Err(_) => warn(format!("{DOC} is missing: run `cargo xtask switches`")),
    }

    let known: BTreeSet<&str> = switches::ALL.iter().map(|s| s.name).collect();
    let not_switches: BTreeSet<&str> = NOT_SWITCHES.iter().map(|(n, _)| *n).collect();
    let code = scan_code(root)?;

    // Names code reads that the table lacks.
    for (name, sites) in &code.literals {
        if !known.contains(name.as_str()) && !not_switches.contains(name.as_str()) {
            warn(format!(
                "{name} is read but not in the registry ({})",
                sites.join(", ")
            ));
        }
    }
    // Entries nothing reads.
    for s in switches::ALL {
        let short = &s.name["BAREMETAL_".len()..];
        if !code.literals.contains_key(s.name)
            && !code.registry_uses.contains(short)
            && !code.script_reads.contains(s.name)
        {
            warn(format!(
                "{} is in the registry but no code reads it",
                s.name
            ));
        }
    }
    // Names in docs, scripts and launcher files that are neither switches nor known non-switches.
    // Other Markdown may name a retired switch in a history note, so it only gets a note.
    for (name, sites) in scan_text(root)? {
        if known.contains(name.as_str()) || not_switches.contains(name.as_str()) {
            continue;
        }
        if sites.iter().any(|file| must_name_switches(file)) {
            warn(format!(
                "{name} is named in {} but is not a switch",
                sites.join(", ")
            ));
        } else {
            println!(
                "note: {name} is named in {} but is not a switch",
                sites.join(", ")
            );
        }
    }

    // Reads that do not go through the registry yet.
    let direct: Vec<_> = code
        .literals
        .iter()
        .filter(|(name, _)| known.contains(name.as_str()))
        .flat_map(|(_, sites)| sites)
        .collect();
    if !direct.is_empty() {
        println!(
            "note: {} lines name a switch as a string instead of `switches::<NAME>` (--verbose lists them)",
            direct.len()
        );
        if verbose {
            for site in direct {
                println!("  {site}");
            }
        }
    }
    println!(
        "switch check: {warnings} warning(s), {} switches in the registry",
        switches::ALL.len()
    );
    anyhow::ensure!(
        warnings == 0,
        "the switch registry disagrees with the code or docs: register each name in {TABLE}list.rs \
         (or list a name that is not a switch in xtask/src/switches.rs), then run `cargo xtask switches`"
    );
    Ok(())
}

/// What the source files (`.rs`, `.c`, `.h`, `.m`) and scripts (`.sh`) say about switches.
struct Code {
    /// Each exact `"BAREMETAL_X"` string, with the `file:line`s that hold it.
    literals: BTreeMap<String, Vec<String>>,
    /// Each `NAME` that code reaches as `switches::NAME`.
    registry_uses: BTreeSet<String>,
    /// Each `$BAREMETAL_X` or `${BAREMETAL_X...}` a script expands.
    script_reads: BTreeSet<String>,
}

fn scan_code(root: &Path) -> Result<Code> {
    let mut code = Code {
        literals: BTreeMap::new(),
        registry_uses: BTreeSet::new(),
        script_reads: BTreeSet::new(),
    };
    for file in tracked(root, &["*.sh"])? {
        if let Ok(text) = std::fs::read_to_string(root.join(&file)) {
            code.script_reads.extend(shell_reads(&text));
        }
    }
    for file in tracked(root, &["*.rs", "*.c", "*.h", "*.m"])? {
        // The table, and this file, whose tests hold made-up names.
        if file.starts_with(TABLE) || file == "xtask/src/switches.rs" {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(root.join(&file)) else {
            continue;
        };
        for (n, line) in text.lines().enumerate() {
            let line = strip_comment(line);
            for name in exact_literals(line) {
                code.literals
                    .entry(name)
                    .or_default()
                    .push(format!("{file}:{}", n + 1));
            }
            for name in registry_uses(line) {
                code.registry_uses.insert(name);
            }
        }
    }
    Ok(code)
}

/// Whether every `BAREMETAL_*` name in `file` must be a switch: anything but Markdown, plus the
/// README, the skills (CONTRIBUTING.md, "Docs") and the switch notes.
fn must_name_switches(file: &str) -> bool {
    !file.ends_with(".md")
        || file == "README.md"
        || file.starts_with(".claude/skills/")
        || file.starts_with(NOTES)
}

/// `BAREMETAL_*` names in Markdown files, scripts, config, the launcher's Swift and its presets,
/// with the files that name them.
fn scan_text(root: &Path) -> Result<BTreeMap<String, Vec<String>>> {
    let mut names: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let specs = [
        "*.md",
        "*.sh",
        "*.toml",
        "*.yml",
        "*.swift",
        "apps/macos-launcher/presets/*.json",
    ];
    for file in tracked(root, &specs)? {
        if file == DOC {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(root.join(&file)) else {
            continue;
        };
        let mut here = BTreeSet::new();
        for name in names_in(&text) {
            here.insert(name);
        }
        for name in here {
            names.entry(name).or_default().push(file.clone());
        }
    }
    // A file name under docs/switches/ names its switch too.
    for file in tracked(root, &["docs/switches/*.md"])? {
        if let Some(name) = note_switch(&file) {
            names.entry(name).or_default().push(file);
        }
    }
    Ok(names)
}

/// Every `BAREMETAL_[A-Z0-9_]+` word in `text`, trailing underscores dropped (`BAREMETAL_TRACE_*`
/// names a family, not a switch, and is skipped).
fn names_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut at = 0;
    while let Some(found) = text[at..].find("BAREMETAL_") {
        let start = at + found;
        let mut end = start + "BAREMETAL_".len();
        while end < bytes.len()
            && (bytes[end].is_ascii_uppercase()
                || bytes[end].is_ascii_digit()
                || bytes[end] == b'_')
        {
            end += 1;
        }
        let before_ok =
            start == 0 || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
        let family = end < bytes.len() && bytes[end] == b'*';
        let name = text[start..end].trim_end_matches('_');
        if before_ok && !family && name.len() > "BAREMETAL".len() {
            out.push(name.to_owned());
        }
        at = end.max(start + 1);
    }
    out
}

/// Each `BAREMETAL_X` a script reads, outside `#` comments: `$BAREMETAL_X`, `${BAREMETAL_X...}`,
/// `${#BAREMETAL_X}`, `$((BAREMETAL_X))` and `[[ -v BAREMETAL_X ]]`.
fn shell_reads(text: &str) -> Vec<String> {
    text.lines()
        .flat_map(|line| shell_line_reads(shell_code(line)))
        .collect()
}

/// The line without its `#` comment: a `#` that starts a word (`${#X}` and `$#` stay).
/// shortcut: a ` #` inside quotes is taken for a comment; harmless, it only hides reads after it.
fn shell_code(line: &str) -> &str {
    let bytes = line.as_bytes();
    (0..bytes.len())
        .find(|&i| bytes[i] == b'#' && (i == 0 || bytes[i - 1].is_ascii_whitespace()))
        .map_or(line, |i| &line[..i])
}

fn shell_line_reads(line: &str) -> Vec<String> {
    line.match_indices("BAREMETAL_")
        .filter(|(at, _)| {
            let before = &line[..*at];
            ["$", "${", "${#", "-v "]
                .iter()
                .any(|p| before.ends_with(p))
                || before.trim_end().ends_with("$((")
        })
        .map(|(at, _)| {
            let rest = &line[at..];
            let len = rest
                .bytes()
                .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
                .count();
            rest[..len].trim_end_matches('_').to_owned()
        })
        .filter(|name| name.len() > "BAREMETAL_".len())
        .collect()
}

/// The exact string literals `"BAREMETAL_X"` (also `c"BAREMETAL_X"`) on one line of code.
fn exact_literals(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(at) = rest.find("\"BAREMETAL_") {
        let body = &rest[at + 1..];
        let len = body
            .bytes()
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
            .count();
        if body.as_bytes().get(len) == Some(&b'"') && len > "BAREMETAL_".len() {
            out.push(body[..len].to_owned());
        }
        rest = &body[len..];
    }
    out
}

/// Each `NAME` in `switches::NAME` on one line of code.
fn registry_uses(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(at) = rest.find("switches::") {
        let body = &rest[at + "switches::".len()..];
        let len = body
            .bytes()
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
            .count();
        let next = body.as_bytes().get(len);
        if len > 0 && !matches!(next, Some(b) if b.is_ascii_lowercase()) {
            out.push(body[..len].to_owned());
        }
        rest = &body[len..];
    }
    out
}

/// The line without a trailing `//` comment (a `//` inside a string literal is kept).
fn strip_comment(line: &str) -> &str {
    let mut in_string = false;
    let mut escaped = false;
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'\\' if in_string => {
                escaped = !escaped;
                continue;
            }
            b'"' if !escaped => in_string = !in_string,
            b'/' if !in_string && bytes.get(i + 1) == Some(&b'/') => return &line[..i],
            _ => {}
        }
        escaped = false;
    }
    line
}

/// The switch a note file under `docs/switches/` is about, if its name is one.
fn note_switch(file: &str) -> Option<String> {
    let stem = file.strip_prefix(NOTES)?.strip_suffix(".md")?;
    if stem == "README"
        || stem.contains('/')
        || stem.is_empty()
        || !stem
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        return None;
    }
    Some(if stem.starts_with("BAREMETAL_") {
        stem.to_owned()
    } else {
        format!("BAREMETAL_{stem}")
    })
}

/// Tracked files that match the pathspecs.
fn tracked(root: &Path, specs: &[&str]) -> Result<Vec<String>> {
    let out = Command::new("git")
        .arg("ls-files")
        .arg("--")
        .args(specs)
        .current_dir(root)
        .output()
        .context("running git ls-files")?;
    anyhow::ensure!(out.status.success(), "git ls-files failed");
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect())
}

/// The text of `docs/switches.md`.
fn page(root: &Path) -> Result<String> {
    let notes: BTreeMap<String, String> = tracked(root, &["docs/switches/*.md"])?
        .into_iter()
        .filter_map(|file| {
            let name = note_switch(&file)?;
            let text = std::fs::read_to_string(root.join(&file)).ok()?;
            Some((name, text))
        })
        .collect();
    let all = switches::ALL;
    let mut s = String::new();
    let _ = writeln!(s, "# `BAREMETAL_*` switches\n");
    let _ = writeln!(
        s,
        "Generated by `cargo xtask switches` from `crates/baremetal-core/src/switches/list.rs`: edit that \
         table, not this page, then run the command again. A longer note on one switch goes in \
         `docs/switches/<NAME>.md`; this page links to it and copies it under [Notes](#notes).\n"
    );
    let count = |st: Status| all.iter().filter(|s| s.status == st).count();
    let _ = writeln!(
        s,
        "{} switches: {} stable, {} experimental, {} kill switches, {} diagnostic, {} deprecated.\n",
        all.len(),
        count(Status::Stable),
        count(Status::Experimental),
        count(Status::KillSwitch),
        count(Status::Diagnostic),
        count(Status::Deprecated),
    );
    let _ = writeln!(s, "## How each switch is read\n");
    let _ = writeln!(
        s,
        "The \"Rule\" column says which values turn a switch on today. The rules differ from switch to \
         switch (#513); check the rule before you set `=0` to turn something off.\n"
    );
    let _ = writeln!(s, "| Rule | On when | Off when |\n| --- | --- | --- |");
    for rule in RULES {
        let (on, off) = rule_words(rule);
        let _ = writeln!(s, "| {} | {on} | {off} |", rule_name(rule));
    }
    let _ = writeln!(
        s,
        "\nStatus: **stable** is a supported setting; **experimental** an opt-in feature or tuning knob; \
         **kill switch** is on by default, and turning it off brings back the path a landed change replaced; \
         **diagnostic** a trace, dump or test input; **deprecated** is read only by the retired Windows host.\n"
    );
    for scope in SCOPES {
        let here: Vec<&Switch> = all.iter().filter(|s| s.scope == scope).collect();
        if here.is_empty() {
            continue;
        }
        let _ = writeln!(s, "## {} ({})\n", scope_title(scope), here.len());
        let _ = writeln!(
            s,
            "| Switch | Kind | Default | Rule | Status | What it does |\n| --- | --- | --- | --- | --- | --- |"
        );
        for sw in here {
            let name = if notes.contains_key(sw.name) {
                format!("[`{}`](#{})", sw.name, sw.name.to_lowercase())
            } else {
                format!("`{}`", sw.name)
            };
            let mut what = cell(sw.purpose);
            if let Some(req) = sw.requires {
                let _ = write!(what, " (needs `{req}`)");
            }
            let _ = writeln!(
                s,
                "| {name} | {} | {} | {} | {} | {what} |",
                kind_name(sw.kind),
                cell(sw.default),
                rule_name(sw.rule),
                status_name(sw.status),
            );
        }
        s.push('\n');
    }
    if !notes.is_empty() {
        let _ = writeln!(s, "## Notes\n");
        for (name, text) in &notes {
            let _ = writeln!(s, "### {name}\n");
            // The note's own title would repeat the heading above.
            let body = match text.split_once('\n') {
                Some((first, rest)) if first.starts_with("# ") => rest,
                _ => text.as_str(),
            };
            let _ = writeln!(s, "{}\n", body.trim());
        }
    }
    Ok(format!("{}\n", s.trim_end()))
}

/// A table cell: `|` escaped everywhere, `<` and `>` escaped outside code spans.
fn cell(text: &str) -> String {
    let mut out = String::new();
    for (i, part) in text.split('`').enumerate() {
        if i > 0 {
            out.push('`');
        }
        let part = part.replace('|', "\\|");
        if i % 2 == 0 {
            out.push_str(&part.replace('<', "&lt;").replace('>', "&gt;"));
        } else {
            out.push_str(&part);
        }
    }
    out
}

const RULES: [Rule; 7] = [
    Rule::Number,
    Rule::Set,
    Rule::SetNotZero,
    Rule::SetNotEmptyNotZero,
    Rule::UnlessZero,
    Rule::OnlyOne,
    Rule::Value,
];
const SCOPES: [Scope; 8] = [
    Scope::Host,
    Scope::App,
    Scope::Loader,
    Scope::Hle,
    Scope::Gpu,
    Scope::Metal,
    Scope::Shader,
    Scope::Diag,
];

fn rule_name(rule: Rule) -> &'static str {
    match rule {
        Rule::Number => "number",
        Rule::Set => "set",
        Rule::SetNotZero => "set, not 0",
        Rule::SetNotEmptyNotZero => "set, not empty, not 0",
        Rule::UnlessZero => "unless 0",
        Rule::OnlyOne => "only 1",
        Rule::Value => "value",
    }
}

fn rule_words(rule: Rule) -> (&'static str, &'static str) {
    match rule {
        Rule::Number => (
            "a non-zero number (`1`, `2`)",
            "empty or `0`; unset gives the default; other text warns and keeps the default",
        ),
        Rule::Set => ("set to anything, `0` and empty included", "unset"),
        Rule::SetNotZero => ("set to anything but `0`, empty included", "unset or `0`"),
        Rule::SetNotEmptyNotZero => ("set to anything but empty or `0`", "unset, empty or `0`"),
        Rule::UnlessZero => ("unset, or anything but `0`", "`0`"),
        Rule::OnlyOne => ("`1`", "anything else"),
        Rule::Value => ("the value parses (see What it does)", "unset"),
    }
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Bool => "bool",
        Kind::Int => "int",
        Kind::Float => "float",
        Kind::Enum => "enum",
        Kind::String => "string",
        Kind::List => "list",
    }
}

fn status_name(status: Status) -> &'static str {
    match status {
        Status::Stable => "stable",
        Status::Experimental => "experimental",
        Status::Diagnostic => "diagnostic",
        Status::Deprecated => "deprecated",
        Status::KillSwitch => "kill switch",
    }
}

fn scope_title(scope: Scope) -> &'static str {
    match scope {
        Scope::Host => "Process and paths",
        Scope::App => "Command-line front end (`apps/baremetal`)",
        Scope::Loader => "Loader (`baremetal-loader`)",
        Scope::Hle => "System calls (`baremetal-hle`)",
        Scope::Gpu => "GPU host (`baremetal-gpu`)",
        Scope::Metal => "Metal backend (`baremetal-metal`)",
        Scope::Shader => "Shader translator (`baremetal-shader`)",
        Scope::Diag => "Test and tool inputs",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_are_exact() {
        assert_eq!(
            exact_literals(r#"std::env::var("BAREMETAL_A_B")"#),
            ["BAREMETAL_A_B"]
        );
        assert_eq!(
            exact_literals(r#"getenv(c"BAREMETAL_C".as_ptr())"#),
            ["BAREMETAL_C"]
        );
        assert!(exact_literals(r#"warn!("BAREMETAL_A wants a number")"#).is_empty());
        assert!(exact_literals(r#"name.starts_with("BAREMETAL_")"#).is_empty());
        assert_eq!(
            exact_literals(r#"("BAREMETAL_A", 1), ("BAREMETAL_B", 2)"#),
            ["BAREMETAL_A", "BAREMETAL_B"]
        );
    }

    #[test]
    fn registry_uses_are_constants() {
        assert_eq!(
            registry_uses("switches::BUFFER_FAST.on() && switches::ALL.len()"),
            ["BUFFER_FAST", "ALL"]
        );
        assert!(registry_uses("baremetal_core::switches::find(name)").is_empty());
    }

    #[test]
    fn comments_are_dropped_but_strings_kept() {
        assert_eq!(strip_comment(r#"f("a//b") // c"#), r#"f("a//b") "#);
        assert_eq!(strip_comment(r#"f("\"") // c"#), r#"f("\"") "#);
        assert_eq!(strip_comment("// all"), "");
    }

    #[test]
    fn names_in_text_skip_families() {
        assert_eq!(
            names_in("`BAREMETAL_A=1` and BAREMETAL_B_, not BAREMETAL_TRACE_* or XBAREMETAL_C"),
            ["BAREMETAL_A", "BAREMETAL_B"]
        );
    }

    #[test]
    fn scripts_read_expansions_only() {
        assert_eq!(
            shell_reads(
                r#"if [[ ${BAREMETAL_A:-1} != 0 ]]; then f "$BAREMETAL_B"; fi; export BAREMETAL_C=1"#
            ),
            ["BAREMETAL_A", "BAREMETAL_B"]
        );
        assert_eq!(
            shell_reads("n=${#BAREMETAL_D} m=$(( BAREMETAL_E + 1 )); [[ -v BAREMETAL_F ]]\n"),
            ["BAREMETAL_D", "BAREMETAL_E", "BAREMETAL_F"]
        );
        assert!(shell_reads("# uses $BAREMETAL_G\nf # and ${BAREMETAL_H}").is_empty());
    }

    /// The check fails on a name that code reads but the registry lacks (#22): a throwaway git
    /// repository whose only file reads every registered switch passes, and one more read fails it.
    #[test]
    fn an_unregistered_read_fails_the_check() {
        /// Removes the throwaway repository even when an assert panics.
        struct TempRepo(std::path::PathBuf);
        impl Drop for TempRepo {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let repo =
            TempRepo(std::env::temp_dir().join(format!("xtask-switches-{}", std::process::id())));
        let root = repo.0.clone();
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("docs")).unwrap();
        let git = |args: &[&str]| {
            let ok = Command::new("git")
                .args(args)
                .current_dir(&root)
                .status()
                .unwrap()
                .success();
            assert!(ok, "git {args:?}");
        };
        git(&["init", "-q"]);
        let reads: String = switches::ALL
            .iter()
            .map(|s| format!("switches::{};\n", &s.name["BAREMETAL_".len()..]))
            .collect();
        std::fs::write(root.join("reads.rs"), &reads).unwrap();
        std::fs::write(root.join(DOC), page(&root).unwrap()).unwrap();
        git(&["add", "-A"]);
        assert!(check(&root, false).is_ok());

        // A history note in a doc may name a retired switch; the README may not (CONTRIBUTING.md).
        std::fs::write(
            root.join("docs/history.md"),
            "BAREMETAL_RETIRED was removed in #1\n",
        )
        .unwrap();
        git(&["add", "-A"]);
        assert!(check(&root, false).is_ok());
        std::fs::write(root.join("README.md"), "Set BAREMETAL_RETIRED=1\n").unwrap();
        git(&["add", "-A"]);
        assert!(check(&root, false).is_err());
        std::fs::remove_file(root.join("README.md")).unwrap();
        git(&["add", "-A"]);

        let unregistered = format!("{reads}std::env::var(\"BAREMETAL_NOT_IN_THE_REGISTRY\");\n");
        std::fs::write(root.join("reads.rs"), unregistered).unwrap();
        assert!(check(&root, false).is_err());
    }

    #[test]
    fn note_files_name_their_switch() {
        assert_eq!(
            note_switch("docs/switches/BUFFER_FAST.md").as_deref(),
            Some("BAREMETAL_BUFFER_FAST")
        );
        assert_eq!(
            note_switch("docs/switches/BAREMETAL_BUFFER_FAST.md").as_deref(),
            Some("BAREMETAL_BUFFER_FAST")
        );
        assert_eq!(note_switch("docs/switches/README.md"), None);
    }

    #[test]
    fn cells_escape_markup() {
        assert_eq!(cell("<dir>,a|b `<x>|y`"), "&lt;dir&gt;,a\\|b `<x>\\|y`");
    }

    #[test]
    fn the_names_that_are_not_switches_are_not_in_the_registry() {
        for (name, _) in NOT_SWITCHES {
            assert!(
                switches::find(name).is_none(),
                "{name} is both a switch and not one"
            );
        }
    }

    #[test]
    fn seeded_names_match_registry() {
        let names: Vec<&str> = seeded_names().collect();
        assert_eq!(names.len(), switches::APPROVED.len());
        for (name, sw) in names.iter().zip(switches::APPROVED) {
            assert_eq!(*name, sw.name);
            assert!(name.starts_with("BAREMETAL_"));
        }
    }
}
