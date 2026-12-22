//! Release launcher & environment visual-safety guard (`baremetal config --check-visual`).
//!
//! Fails closed when banned or rejected visual flags appear in the active environment or in a
//! launcher script:
//! - `BAREMETAL_SELECTIVE_F16_W32=denylist_cs_ps` (pixel-shader FP16 visual regressions)
//! - `BAREMETAL_PRESENT_INTERPOLATION=on|1|true|force` (optical-flow ghosting)
//! - `BAREMETAL_RTGI_HALF_RATE` != `0`/`off`/`false` (half-rate RTGI quality shortcut)
//! - `540p` / `rs50` / `BAREMETAL_RENDER_SCALE <= 0.5` on `quality` preset
//! - `BAREMETAL_AMBIENT`, `BAREMETAL_HW_RT_EMPTY_SCENE`, or `BAREMETAL_HW_RT_FORCE_OPAQUE` enabled

use std::collections::HashMap;

/// One rejected visual-safety setting found in an environment or launcher script.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub line: Option<usize>,
    pub flag: String,
    pub value: String,
    pub reason: String,
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(line) = self.line {
            write!(f, "line {line}: {}={} ({})", self.flag, self.value, self.reason)
        } else {
            write!(f, "{}={} ({})", self.flag, self.value, self.reason)
        }
    }
}

fn is_disabled(raw: &str) -> bool {
    let v = raw.trim();
    v.is_empty()
        || v == "0"
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("none")
}

fn is_enabled_interp(raw: &str) -> bool {
    let v = raw.trim();
    v.eq_ignore_ascii_case("on")
        || v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("force")
}

fn is_540p_scale(raw: &str) -> bool {
    raw.trim()
        .parse::<f64>()
        .ok()
        .is_some_and(|scale| scale > 0.0 && scale <= 0.5001)
}

fn is_540p_path_or_label(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    lower.contains("rs50") || lower.contains("540p")
}

/// Validates a map of resolved environment variables (e.g. current process env) against banned
/// visual flags.
pub fn check_env(vars: &HashMap<String, String>) -> Vec<Violation> {
    let mut out = Vec::new();
    let get = |name: &str| vars.get(name).map(|s| s.trim());

    if let Some(v) = get("BAREMETAL_SELECTIVE_F16_W32")
        && v.eq_ignore_ascii_case("denylist_cs_ps")
    {
        out.push(Violation {
            line: None,
            flag: "BAREMETAL_SELECTIVE_F16_W32".into(),
            value: v.into(),
            reason: "rejected: denylist_cs_ps applies native_f16 to pixel shaders".into(),
        });
    }
    if let Some(v) = get("BAREMETAL_PRESENT_INTERPOLATION")
        && is_enabled_interp(v)
    {
        out.push(Violation {
            line: None,
            flag: "BAREMETAL_PRESENT_INTERPOLATION".into(),
            value: v.into(),
            reason: "rejected: frame interpolation causes optical-flow ghosting".into(),
        });
    }
    for (flag, reason) in [
        ("BAREMETAL_RTGI_HALF_RATE", "rejected: RTGI must stay full-rate (0)"),
        ("BAREMETAL_AMBIENT", "rejected: ambient fallback disables full RTGI"),
        ("BAREMETAL_HW_RT_EMPTY_SCENE", "rejected: empty HW RT scene shortcut"),
        ("BAREMETAL_HW_RT_FORCE_OPAQUE", "rejected: force-opaque breaks alpha-tested foliage"),
    ] {
        if let Some(v) = get(flag)
            && !is_disabled(v)
        {
            out.push(Violation {
                line: None,
                flag: flag.into(),
                value: v.into(),
                reason: reason.into(),
            });
        }
    }

    let is_quality = get("PRESET").is_some_and(|p| p.eq_ignore_ascii_case("quality"));
    if is_quality {
        if let Some(v) = get("BAREMETAL_RENDER_SCALE")
            && is_540p_scale(v)
        {
            out.push(Violation {
                line: None,
                flag: "BAREMETAL_RENDER_SCALE".into(),
                value: v.into(),
                reason: "rejected: 540p (<=0.5 scale) is banned on quality preset".into(),
            });
        }
        if let Some(v) = get("BAREMETAL_LIFT_DIR")
            && is_540p_path_or_label(v)
        {
            out.push(Violation {
                line: None,
                flag: "BAREMETAL_LIFT_DIR".into(),
                value: v.into(),
                reason: "rejected: 540p/rs50 lift dir is banned on quality preset".into(),
            });
        }
    }
    out
}

/// Extracts the effective default value from a shell assignment RHS:
/// - `"foo"` / `'foo'` / `foo` -> `"foo"`
/// - `"${VAR:-default}"` / `"${VAR-default}"` -> `"default"`
fn extract_shell_default(rhs: &str) -> String {
    let s = rhs.trim();
    let s = s
        .strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .or_else(|| s.strip_prefix('\'').and_then(|t| t.strip_suffix('\'')))
        .unwrap_or(s)
        .trim();
    if let Some(inner) = s.strip_prefix("${").and_then(|t| t.strip_suffix('}')) {
        if let Some((_, default)) = inner.split_once(":-") {
            return default.trim().to_owned();
        }
        if let Some((_, default)) = inner.split_once('-') {
            return default.trim().to_owned();
        }
    }
    s.to_owned()
}

/// Strip inline `#` comments outside quotes.
fn strip_shell_comment(line: &str) -> &str {
    let (mut in_single, mut in_double) = (false, false);
    for (i, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_assignment(line: &str) -> Option<(&str, String)> {
    let code = strip_shell_comment(line).trim();
    if code.is_empty() {
        return None;
    }
    let body = code.strip_prefix("export ").map(str::trim_start).unwrap_or(code);
    let (name, rhs) = body.split_once('=')?;
    let name = name.trim();
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        return None;
    }
    Some((name, extract_shell_default(rhs)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Branch {
    Top,
    Quality,
    OtherPreset,
}

/// Statically validates a release launcher shell script for banned/rejected visual flags.
pub fn check_launcher_script(script: &str) -> Vec<Violation> {
    let mut violations = Vec::new();
    let mut branch = Branch::Top;
    let mut if_depth = 0usize;
    let mut preset_if_depth: Option<usize> = None;
    let mut default_preset = String::new();
    let mut top_scale: Option<(usize, String)> = None;
    let mut top_lift: Option<(usize, String)> = None;

    for (idx, raw_line) in script.lines().enumerate() {
        let lineno = idx + 1;
        let code = strip_shell_comment(raw_line).trim();
        if code.is_empty() {
            continue;
        }
        if code.starts_with("if ") {
            if_depth += 1;
            if code.contains("PRESET") {
                preset_if_depth = Some(if_depth);
                branch = if code.contains("quality") {
                    Branch::Quality
                } else {
                    Branch::OtherPreset
                };
            }
            continue;
        }
        if code.starts_with("elif ") && preset_if_depth == Some(if_depth) {
            branch = if code.contains("quality") {
                Branch::Quality
            } else {
                Branch::OtherPreset
            };
            continue;
        }
        if code == "else" && preset_if_depth == Some(if_depth) {
            branch = match branch {
                Branch::Quality => Branch::OtherPreset,
                Branch::OtherPreset => Branch::Quality,
                Branch::Top => Branch::Top,
            };
            continue;
        }
        if code == "fi" {
            if preset_if_depth == Some(if_depth) {
                preset_if_depth = None;
                branch = Branch::Top;
            }
            if_depth = if_depth.saturating_sub(1);
            continue;
        }

        let Some((name, val)) = parse_assignment(raw_line) else {
            continue;
        };
        if name == "PRESET" && branch == Branch::Top {
            default_preset = val;
            continue;
        }

        // Check unconditional banned flags on every assignment.
        let single: HashMap<String, String> = [(name.to_owned(), val.clone())].into_iter().collect();
        for mut v in check_env(&single) {
            v.line = Some(lineno);
            violations.push(v);
        }

        // Check quality-preset 540p bans inside quality branch or at top level when PRESET=quality.
        match branch {
            Branch::Quality => {
                if name == "BAREMETAL_RENDER_SCALE" && is_540p_scale(&val) {
                    violations.push(Violation {
                        line: Some(lineno),
                        flag: name.into(),
                        value: val,
                        reason: "rejected: 540p (<=0.5 scale) is banned on quality preset".into(),
                    });
                } else if matches!(name, "BAREMETAL_LIFT_DIR" | "RES_LABEL")
                    && is_540p_path_or_label(&val)
                {
                    violations.push(Violation {
                        line: Some(lineno),
                        flag: name.into(),
                        value: val,
                        reason: "rejected: 540p/rs50 target is banned on quality preset".into(),
                    });
                }
            }
            Branch::Top => {
                if name == "BAREMETAL_RENDER_SCALE" {
                    top_scale = Some((lineno, val));
                } else if name == "BAREMETAL_LIFT_DIR" {
                    top_lift = Some((lineno, val));
                }
            }
            Branch::OtherPreset => {}
        }
    }

    if default_preset.eq_ignore_ascii_case("quality") {
        if let Some((lineno, val)) = top_scale
            && is_540p_scale(&val)
        {
            violations.push(Violation {
                line: Some(lineno),
                flag: "BAREMETAL_RENDER_SCALE".into(),
                value: val,
                reason: "rejected: 540p (<=0.5 scale) is banned when default PRESET=quality".into(),
            });
        }
        if let Some((lineno, val)) = top_lift
            && is_540p_path_or_label(&val)
        {
            violations.push(Violation {
                line: Some(lineno),
                flag: "BAREMETAL_LIFT_DIR".into(),
                value: val,
                reason: "rejected: 540p/rs50 lift dir is banned when default PRESET=quality".into(),
            });
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_visual_control_launcher_passes() {
        let script = r#"#!/bin/zsh
# Optional override comment: BAREMETAL_PRESENT_INTERPOLATION=on
PRESET="${PRESET:-quality}"
if [[ "$PRESET" == "quality" ]]; then
  export BAREMETAL_LIFT_DIR="${BAREMETAL_LIFT_DIR:-$P/lift-1080p-rs67-m3pgo}"
  export BAREMETAL_RENDER_SCALE="${BAREMETAL_RENDER_SCALE:-0.666700006}"
  RES_LABEL="720p->1080p"
else
  export BAREMETAL_LIFT_DIR="${BAREMETAL_LIFT_DIR:-$P/lift-1080p-rs50-m3pgo}"
  export BAREMETAL_RENDER_SCALE="${BAREMETAL_RENDER_SCALE:-0.5}"
  RES_LABEL="540p->1080p"
fi
export BAREMETAL_SELECTIVE_F16_W32=denylist_cs
export BAREMETAL_PRESENT_INTERPOLATION="${BAREMETAL_PRESENT_INTERPOLATION:-off}"
export BAREMETAL_RTGI_HALF_RATE=0
export BAREMETAL_AMBIENT=0
export BAREMETAL_HW_RT_EMPTY_SCENE=0
export BAREMETAL_HW_RT_FORCE_OPAQUE=0
"#;
        assert_eq!(check_launcher_script(script), Vec::new());
    }

    #[test]
    fn rejects_banned_visual_flags_in_launcher_script() {
        let bad = r#"#!/bin/zsh
PRESET="${PRESET:-quality}"
if [[ "$PRESET" == "quality" ]]; then
  export BAREMETAL_LIFT_DIR="$P/lift-1080p-rs50-m3pgo"
  export BAREMETAL_RENDER_SCALE=0.5
fi
export BAREMETAL_SELECTIVE_F16_W32=denylist_cs_ps
export BAREMETAL_PRESENT_INTERPOLATION="${BAREMETAL_PRESENT_INTERPOLATION:-on}"
export BAREMETAL_RTGI_HALF_RATE=1
export BAREMETAL_AMBIENT=1
export BAREMETAL_HW_RT_FORCE_OPAQUE=1
"#;
        let v = check_launcher_script(bad);
        let flags: Vec<&str> = v.iter().map(|x| x.flag.as_str()).collect();
        assert!(flags.contains(&"BAREMETAL_LIFT_DIR"), "{v:?}");
        assert!(flags.contains(&"BAREMETAL_RENDER_SCALE"), "{v:?}");
        assert!(flags.contains(&"BAREMETAL_SELECTIVE_F16_W32"), "{v:?}");
        assert!(flags.contains(&"BAREMETAL_PRESENT_INTERPOLATION"), "{v:?}");
        assert!(flags.contains(&"BAREMETAL_RTGI_HALF_RATE"), "{v:?}");
        assert!(flags.contains(&"BAREMETAL_AMBIENT"), "{v:?}");
        assert!(flags.contains(&"BAREMETAL_HW_RT_FORCE_OPAQUE"), "{v:?}");
    }

    #[test]
    fn check_env_catches_540p_on_quality_and_allows_perf_540p() {
        let mut env = HashMap::new();
        env.insert("PRESET".into(), "quality".into());
        env.insert("BAREMETAL_RENDER_SCALE".into(), "0.5".into());
        env.insert("BAREMETAL_SELECTIVE_F16_W32".into(), "denylist_cs".into());
        let v = check_env(&env);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].flag, "BAREMETAL_RENDER_SCALE");

        env.insert("PRESET".into(), "perf".into());
        assert!(check_env(&env).is_empty(), "perf preset may use 0.5 scale");
    }
}
