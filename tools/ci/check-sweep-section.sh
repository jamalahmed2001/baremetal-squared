#!/usr/bin/env bash
# Gate: a pull request that changes non-test code under crates/baremetal-shader/ must carry a
# filled "Shader corpus sweep" section in its body, with "Regressions: 0".
# Usage: PR_BODY=<body> check-sweep-section.sh --diff RANGE   (git diff --name-only RANGE)
#        PR_BODY=<body> check-sweep-section.sh [--] FILE...   (the changed paths)
#        check-sweep-section.sh --self-test
# By hand before a PR:
#   PR_BODY="$(gh pr view N --json body -q .body)" tools/ci/check-sweep-section.sh --diff origin/main...HEAD
# The body comes through the environment, never interpolated into a shell script.
set -u

# Code that needs a sweep: not tests, not docs.
needs_sweep() {
  case "$1" in
    crates/baremetal-shader/tests/*|crates/baremetal-shader/*/tests/*|*_tests.rs|*/tests.rs|*.md|crates/baremetal-shader/docs/*) return 1 ;;
    crates/baremetal-shader/*) return 0 ;;
  esac
  return 1
}

check() {
  local body=$1 f touched=0 section n
  shift
  [ $# -gt 0 ] || { echo "FAIL: no changed files given (empty or failed diff)"; return 1; }
  for f in "$@"; do needs_sweep "$f" && touched=1; done
  [ "$touched" = 1 ] || { echo "no non-test change under crates/baremetal-shader/: no sweep needed"; return 0; }
  # Drop HTML comments (the template's hints, or a hidden line), then take the section: from
  # its heading to the next heading of the same level.
  section=$(printf '%s\n' "$body" | tr -d '\r' | perl -0pe 's/<!--.*?(-->|\z)//gs' | awk '
    /^## *Shader corpus sweep/ { on = 1; next }
    on && /^## / { exit }
    on { print }')
  [ -n "$section" ] || { echo "FAIL: crates/baremetal-shader/ changed; the PR body needs a '## Shader corpus sweep' section (see the template)"; return 1; }
  n=$(printf '%s\n' "$section" | sed -n 's/^[-* ]*\**Regressions\**:\** *\**\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -n "$n" ] || { echo "FAIL: the sweep section has no 'Regressions: <number>' line"; return 1; }
  [ "$n" = 0 ] || { echo "FAIL: the sweep reports $n regressions; the bar is 0"; return 1; }
  echo "sweep section present, Regressions: 0"
}

self_test() {
  local ok=1 good bad
  good=$'## What\nx\n\n## Shader corpus sweep\n\n- Shaders swept: 100\n- Regressions: 0\n\n## Switch\nnone'
  bad=${good/Regressions: 0/Regressions: 2}
  t() { local want=$1 body=$2; shift 2; check "$body" "$@" >/dev/null; [ $? = "$want" ] || { echo "self-test FAIL: $*"; ok=0; }; }
  t 0 "" README.md
  t 0 "" docs/a.md crates/other/x.rs
  t 1 "" crates/baremetal-shader/src/a.rs
  t 1 $'## What\nx' crates/baremetal-shader/src/a.rs
  t 0 "$good" docs/a.md crates/baremetal-shader/src/a.rs
  t 0 "${good//$'\n'/$'\r\n'}" crates/baremetal-shader/src/a.rs
  t 1 "$bad" crates/baremetal-shader/src/a.rs
  t 1 $'## Shader corpus sweep\n- Regressions: <n>' crates/baremetal-shader/src/a.rs
  t 1 $'## Shader corpus sweep\n## Switch\n- Regressions: 0' crates/baremetal-shader/src/a.rs
  t 1 $'## Shader corpus sweep\n<!--\n- Regressions: 0\n-->\n' crates/baremetal-shader/src/a.rs
  t 1 $'## Shader corpus sweep\n- Regressions: <n>\n<!-- Regressions: 0' crates/baremetal-shader/src/a.rs
  t 1 "$good"
  t 1 "" crates/baremetal-shader/src/a.rs --self-test
  t 0 "" crates/baremetal-shader/tests/a.rs crates/baremetal-shader/src/emit_tests.rs crates/baremetal-shader/README.md
  [ "$ok" = 1 ] && echo "self-test ok" || exit 1
}

case "${1:-}" in
  --self-test) self_test ;;
  --diff)
    [ $# = 2 ] || { echo "usage: --diff RANGE" >&2; exit 2; }
    files=$(git diff --name-only "$2" --) || { echo "FAIL: git diff $2 failed"; exit 1; }
    set --
    while IFS= read -r line; do [ -z "$line" ] || set -- "$@" "$line"; done <<<"$files"
    check "${PR_BODY:-}" "$@" ;;
  --) shift; check "${PR_BODY:-}" "$@" ;;
  *) check "${PR_BODY:-}" "$@" ;;
esac
