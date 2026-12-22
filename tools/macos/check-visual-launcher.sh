#!/usr/bin/env bash
# check-visual-launcher.sh — Fail-closed visual-safety gate for release launchers & env.
#
# Checks a launcher shell script (or the current environment with --env) for banned/rejected
# visual flags:
#   - BAREMETAL_SELECTIVE_F16_W32=denylist_cs_ps
#   - BAREMETAL_PRESENT_INTERPOLATION=on|1|true|force
#   - BAREMETAL_RTGI_HALF_RATE != 0/off/false
#   - 540p / rs50 / BAREMETAL_RENDER_SCALE <= 0.5 on quality preset
#   - BAREMETAL_AMBIENT, BAREMETAL_HW_RT_EMPTY_SCENE, BAREMETAL_HW_RT_FORCE_OPAQUE != 0/off/false
#
# Usage:
#   tools/macos/check-visual-launcher.sh <launcher.sh> [<launcher2.sh> ...]
#   tools/macos/check-visual-launcher.sh --env
#   tools/macos/check-visual-launcher.sh --self-test
set -euo pipefail

python3 - "$@" <<'PY'
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

BANNED_NONZERO = [
    ("BAREMETAL_RTGI_HALF_RATE", "rejected: RTGI must stay full-rate (0)"),
    ("BAREMETAL_AMBIENT", "rejected: ambient fallback disables full RTGI"),
    ("BAREMETAL_HW_RT_EMPTY_SCENE", "rejected: empty HW RT scene shortcut"),
    ("BAREMETAL_HW_RT_FORCE_OPAQUE", "rejected: force-opaque breaks alpha-tested foliage"),
]

IDENT_RE = re.compile(r"^[A-Z0-9_]+$")


def is_disabled(raw: str) -> bool:
    v = raw.strip().lower()
    return v in ("", "0", "off", "false", "none")


def is_enabled_interp(raw: str) -> bool:
    return raw.strip().lower() in ("on", "1", "true", "force")


def is_540p_scale(raw: str) -> bool:
    try:
        v = float(raw.strip())
    except ValueError:
        return False
    return 0.0 < v <= 0.5001


def is_540p_label(raw: str) -> bool:
    low = raw.lower()
    return "rs50" in low or "540p" in low


def strip_comment(line: str) -> str:
    in_s = False
    in_d = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            return line[:i]
    return line


def extract_default(rhs: str) -> str:
    s = rhs.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    if s.startswith("${") and s.endswith("}"):
        inner = s[2:-1]
        if ":-" in inner:
            return inner.split(":-", 1)[1].strip()
        if "-" in inner:
            return inner.split("-", 1)[1].strip()
    return s


def parse_assignment(line: str) -> tuple[str, str] | None:
    code = strip_comment(line).strip()
    if not code:
        return None
    if code.startswith("export "):
        code = code[len("export "):].lstrip()
    if "=" not in code:
        return None
    name, rhs = code.split("=", 1)
    name = name.strip()
    if not IDENT_RE.match(name):
        return None
    return name, extract_default(rhs)


def check_env(vars_map: dict[str, str]) -> list[str]:
    out: list[str] = []
    sel = vars_map.get("BAREMETAL_SELECTIVE_F16_W32", "").strip()
    if sel.lower() == "denylist_cs_ps":
        out.append(f"BAREMETAL_SELECTIVE_F16_W32={sel} (rejected: applies native_f16 to pixel shaders)")
    interp = vars_map.get("BAREMETAL_PRESENT_INTERPOLATION", "").strip()
    if is_enabled_interp(interp):
        out.append(f"BAREMETAL_PRESENT_INTERPOLATION={interp} (rejected: optical-flow ghosting)")
    for flag, reason in BANNED_NONZERO:
        val = vars_map.get(flag)
        if val is not None and not is_disabled(val):
            out.append(f"{flag}={val.strip()} ({reason})")
    if vars_map.get("PRESET", "").strip().lower() == "quality":
        rs = vars_map.get("BAREMETAL_RENDER_SCALE", "")
        if rs and is_540p_scale(rs):
            out.append(f"BAREMETAL_RENDER_SCALE={rs.strip()} (rejected: 540p banned on quality preset)")
        ld = vars_map.get("BAREMETAL_LIFT_DIR", "")
        if ld and is_540p_label(ld):
            out.append(f"BAREMETAL_LIFT_DIR={ld.strip()} (rejected: 540p/rs50 lift dir banned on quality preset)")
    return out


def check_script(text: str) -> list[str]:
    out: list[str] = []
    branch = "top"
    if_depth = 0
    preset_depth: int | None = None
    default_preset = ""
    top_scale: tuple[int, str] | None = None
    top_lift: tuple[int, str] | None = None

    for lineno, raw in enumerate(text.splitlines(), 1):
        code = strip_comment(raw).strip()
        if not code:
            continue
        if code.startswith("if "):
            if_depth += 1
            if "PRESET" in code:
                preset_depth = if_depth
                branch = "quality" if "quality" in code else "other"
            continue
        if code.startswith("elif ") and preset_depth == if_depth:
            branch = "quality" if "quality" in code else "other"
            continue
        if code == "else" and preset_depth == if_depth:
            branch = "other" if branch == "quality" else ("quality" if branch == "other" else "top")
            continue
        if code == "fi":
            if preset_depth == if_depth:
                preset_depth = None
                branch = "top"
            if_depth = max(0, if_depth - 1)
            continue

        parsed = parse_assignment(raw)
        if parsed is None:
            continue
        name, val = parsed
        if name == "PRESET" and branch == "top":
            default_preset = val
            continue
        for msg in check_env({name: val}):
            out.append(f"line {lineno}: {msg}")
        if branch == "quality":
            if name == "BAREMETAL_RENDER_SCALE" and is_540p_scale(val):
                out.append(f"line {lineno}: {name}={val} (rejected: 540p banned on quality preset)")
            elif name in ("BAREMETAL_LIFT_DIR", "RES_LABEL") and is_540p_label(val):
                out.append(f"line {lineno}: {name}={val} (rejected: 540p/rs50 target banned on quality preset)")
        elif branch == "top":
            if name == "BAREMETAL_RENDER_SCALE":
                top_scale = (lineno, val)
            elif name == "BAREMETAL_LIFT_DIR":
                top_lift = (lineno, val)

    if default_preset.lower() == "quality":
        if top_scale and is_540p_scale(top_scale[1]):
            out.append(f"line {top_scale[0]}: BAREMETAL_RENDER_SCALE={top_scale[1]} (rejected: 540p banned when PRESET=quality)")
        if top_lift and is_540p_label(top_lift[1]):
            out.append(f"line {top_lift[0]}: BAREMETAL_LIFT_DIR={top_lift[1]} (rejected: 540p/rs50 banned when PRESET=quality)")
    return out


def self_test() -> int:
    clean = """#!/bin/zsh
# comment mentioning BAREMETAL_PRESENT_INTERPOLATION=on
PRESET="${PRESET:-quality}"
if [[ "$PRESET" == "quality" ]]; then
  export BAREMETAL_LIFT_DIR="${BAREMETAL_LIFT_DIR:-$P/lift-1080p-rs67-m3pgo}"
  export BAREMETAL_RENDER_SCALE="${BAREMETAL_RENDER_SCALE:-0.666700006}"
else
  export BAREMETAL_LIFT_DIR="${BAREMETAL_LIFT_DIR:-$P/lift-1080p-rs50-m3pgo}"
  export BAREMETAL_RENDER_SCALE="${BAREMETAL_RENDER_SCALE:-0.5}"
fi
export BAREMETAL_SELECTIVE_F16_W32=denylist_cs
export BAREMETAL_PRESENT_INTERPOLATION="${BAREMETAL_PRESENT_INTERPOLATION:-off}"
export BAREMETAL_RTGI_HALF_RATE=0
"""
    assert check_script(clean) == [], f"clean script should pass: {check_script(clean)}"

    bad = """#!/bin/zsh
PRESET="${PRESET:-quality}"
if [[ "$PRESET" == "quality" ]]; then
  export BAREMETAL_LIFT_DIR="$P/lift-1080p-rs50-m3pgo"
  export BAREMETAL_RENDER_SCALE=0.5
fi
export BAREMETAL_SELECTIVE_F16_W32=denylist_cs_ps
export BAREMETAL_PRESENT_INTERPOLATION="${BAREMETAL_PRESENT_INTERPOLATION:-on}"
export BAREMETAL_RTGI_HALF_RATE=1
"""
    got = check_script(bad)
    assert len(got) == 5, f"expected 5 violations, got {len(got)}: {got}"
    assert check_env({"PRESET": "quality", "BAREMETAL_RENDER_SCALE": "0.5"})
    assert not check_env({"PRESET": "perf", "BAREMETAL_RENDER_SCALE": "0.5"})
    print("check-visual-launcher.sh: self-test PASS")
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: check-visual-launcher.sh [--self-test | --env | <launcher.sh>...]", file=sys.stderr)
        return 2 if not argv else 0
    if argv[0] == "--self-test":
        return self_test()
    if argv[0] == "--env":
        bad = check_env(dict(os.environ))
        if bad:
            for item in bad:
                print(f"VIOLATION: {item}", file=sys.stderr)
            return 1
        print("PASS: environment")
        return 0

    failed = 0
    for arg in argv:
        p = Path(arg)
        if not p.is_file():
            print(f"ERROR: launcher not found: {p}", file=sys.stderr)
            failed += 1
            continue
        bad = check_script(p.read_text(encoding="utf-8", errors="replace"))
        if bad:
            failed += 1
            for item in bad:
                print(f"VIOLATION [{p}]: {item}", file=sys.stderr)
        else:
            print(f"PASS: {p}")
    return 1 if failed else 0


sys.exit(main(sys.argv[1:]))
PY
