#!/bin/bash
# Regression gate (#58): build a commit, run it once through the run queue, compare it with the last
# PASS row of the ledger, append its own row. Run it after every merge to main, one merge at a time.
# Usage: tools/macos/gate.sh [--threshold PCT] [--p95-threshold PCT] [--post] <commit>
#        tools/macos/gate.sh [--threshold PCT] [--p95-threshold PCT] --bisect <good> <bad>
#        tools/macos/gate.sh [--threshold PCT] [--p95-threshold PCT] --verdict <base.kv> <new.kv>
#          (the compare step alone, on two `run-summary.sh --kv` outputs; the tests use it)
# Exit: 0 PASS, 1 FAIL, 3 INVALID or an infrastructure fault (no queue, no log, no hangs line, run never
#   finished within GATE_SECS + GATE_WAIT_EXTRA, too few world frames), 2 usage. Under --bisect-step every
#   infrastructure fault and a failed build exit 125 (git bisect skips the commit), never 1.
#   One gate at a time: data/gate.lock is held for the whole run (a second gate waits up to an hour).
# FAIL: median world frame time more than --threshold % worse (default 4; run-to-run noise is about
#   3.5%), p95 more than --p95-threshold % worse (default 10), any hang, a crash, no world frames, or more
#   unique refused shaders, GPU errors or kinds of dropped work than the base row (the "pending queue work"
#   held-wait warning is a diagnostic, not dropped work). INVALID, not PASS or FAIL: no world frame at all,
#   or under 80% of the base row's world frames (a freeze), or no hangs line in the runner's result. hold_sync, pump and
#   prep_remirror are printed for the reader; they do not decide the verdict.
# --post sends the one-line result to Discord (#staff) with discord-post.py. Off by default.
# --bisect drives `git bisect run` with the gate in data/gate-src, against <good>'s ledger row
#   (gated first when it has none). Bisect rows go into the ledger as bisect-PASS/bisect-FAIL, so they
#   never become the base of a later gate.
# Everything stays outside the repo (cargo xtask policy allows no .tsv, and none of it is source), under
# GATE_WORKSPACE (default: two folders above the repo root, the one that holds wt/, data/, run-queue/):
#   run-queue/             the shared run queue (run-queue.sh): one game at a time
#   data/gate-src/         a detached worktree the gate checks commits out into and builds (target/ inside)
#   data/gate-ledger.tsv   one row per gated commit (GATE_LEDGER to move it): numbers only, never game data
# GATE_ENV overrides the run's switches (default: README step 3 on Series X, headless, frame-time trace).
set -u
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
ws=${GATE_WORKSPACE:-$(cd "$root/../.." && pwd)}
queue=$ws/run-queue; src=$ws/data/gate-src; ledger=${GATE_LEDGER:-$ws/data/gate-ledger.tsv}
secs=${GATE_SECS:-240}; poll=${GATE_POLL:-30}; wait_extra=${GATE_WAIT_EXTRA:-1800}
# shortcut: the lift is the one stable/1202 runs on; a commit that changes the lifter needs its own lift (#7).
env_default="HEADLESS=1 BAREMETAL_TRACE_FRAME_TIME=1 LIFT_DIR=${LIFT_DIR:-$ws/data/recomp/lift-stable-1202} NATIVE=1 CONSOLE=series-x BAREMETAL_TEXTURE_DROP_TOP_MIP=0 BAREMETAL_OUTPUT=1920x1080 BAREMETAL_RENDER_SCALE=0.6667 BAREMETAL_UPSCALER=6 BAREMETAL_SETTINGS_WINDOW_MODE=fullscreen"
run_env=${GATE_ENV:-$env_default}
header="commit	date	verdict	frames	frame_ms_median	frame_ms_p95	hold_sync_ms	pump_ms	prep_remirror_ms	hangs	refused_unique	gpu_errors	drop_kinds	dropped	ended	log"

# One run's numbers in ledger column order (frames .. ended), from `run-summary.sh --kv` plus a "hangs" row.
flat() {
  awk -F'\t' '
    $1 == "row" { r[$2] = $3 } $1 == "gpu" { g += $3 } $1 == "drop" && $2 !~ /pending queue work/ { dk++; d += $3 }
    function v(k) { return (k in r) && r[k] != "" ? r[k] : "-" }
    END {
      printf "%s\t%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%s\n", v("world frames (frame time)"), v("frame ms median"),
        v("frame ms p95"), v("hold_sync ms median"), v("pump ms median"), v("prep_remirror ms median"), r["hangs"] + 0,
        r["refused (unique reason+shader)"] + 0, g + 0, dk + 0, d + 0, (r["ended"] == "time limit" ? "ok" : "bad")
    }' "$1"
}

# <base flat row or ""> <new flat row>: prints a table and the verdict line; returns 0 PASS, 1 FAIL.
verdict() {
  printf '%s\n%s\n' "$1" "$2" | awk -F'\t' -v t="$threshold" -v p="$p95_threshold" '
    NR == 1 { for (i = 1; i <= NF; i++) b[i] = $i; next }
    { for (i = 1; i <= NF; i++) a[i] = $i }
    function isnum(s) { return s ~ /^-?[0-9]+(\.[0-9]+)?$/ }
    function fail(why) { reasons = reasons (reasons == "" ? "" : "; ") why }
    function pct(i) { return isnum(b[i]) && isnum(a[i]) && b[i] > 0 ? 100 * (a[i] - b[i]) / b[i] : "" }
    function worse(i, lim, what,   d) { # time-like: higher is worse
      d = pct(i)
      if (d != "" && d > lim) fail(sprintf("%s %+.1f%% (limit %s%%)", what, d, lim))
    }
    END {
      n = split("world frames,frame ms median,frame ms p95,hold_sync ms,pump ms,prep_remirror ms,hangs,refused (unique),GPU errors,kinds of dropped work,dropped work,ended", name, ",")
      printf "%-22s %10s %10s %8s\n", "metric", "base", "this", "change"
      for (i = 1; i <= n; i++) {
        if (!(i in b) || b[i] == "") b[i] = "-"
        d = pct(i); printf "%-22s %10s %10s %8s\n", name[i], b[i], a[i], (d == "" ? "" : sprintf("%+.1f%%", d))
      }
      if (!isnum(a[2]) || a[1] + 0 == 0) { print "verdict INVALID: no world frames"; exit 3 }
      if (isnum(b[1]) && a[1] < 0.8 * b[1]) { printf "verdict INVALID: only %s world frames, base %s (floor 80%%)\n", a[1], b[1]; exit 3 }
      worse(2, t, "median frame time"); worse(3, p, "p95 frame time")
      if (a[12] != "ok") fail("the run did not reach its time limit")
      if (a[7] > 0) fail(a[7] " hangs")
      if (isnum(b[8]) && a[8] > b[8]) fail("new refused shaders")
      if (isnum(b[9]) && a[9] > b[9]) fail("new GPU errors")
      if (isnum(b[10]) && a[10] > b[10]) fail("new kinds of dropped work")
      print (reasons == "" ? "verdict PASS" : "verdict FAIL: " reasons)
      exit (reasons != "")
    }'
}

# One gate at a time: data/gate-src is shared. Re-exec under the lock; the nested calls inherit GATE_LOCKED.
case " $* " in *" --verdict "*|*" -h "*|*" --help "*) ;; *)
  # Linux CI has no /usr/bin/lockf; its runners are single-use, so no lock is needed there.
  [ "${GATE_LOCKED:-}" = 1 ] || [ ! -x /usr/bin/lockf ] || { mkdir -p "$ws/data" && GATE_LOCKED=1 exec /usr/bin/lockf -k -t 3600 "$ws/data/gate.lock" "$0" "$@"; exit 3; } ;;
esac
threshold=4; p95_threshold=10; post=0; mode=gate; step=0
while [ $# -gt 0 ]; do
  case "$1" in
    --threshold) threshold=${2:?}; shift 2 ;;
    --p95-threshold) p95_threshold=${2:?}; shift 2 ;;
    --post) post=1; shift ;;
    --verdict) mode=verdict; shift ;;
    --bisect) mode=bisect; shift ;;
    --bisect-step) step=1; shift ;; # internal: git bisect run, gate.sh's checkout already at the commit
    -h|--help) sed -n 2,21p "$0"; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
case "$threshold$p95_threshold" in *[!0-9.]*) echo "thresholds are percentages" >&2; exit 2 ;; esac

if [ "$mode" = verdict ]; then
  [ $# -eq 2 ] && [ -f "$1" ] && [ -f "$2" ] || { echo "usage: $0 --verdict <base.kv> <new.kv>" >&2; exit 2; }
  verdict "$(flat "$1")" "$(flat "$2")"; exit
fi

# The base: the given commit's row (bisect), else the last PASS row.
base_row() {
  [ -f "$ledger" ] || return 0
  if [ -n "${GATE_BASE:-}" ]; then awk -F'\t' -v c="$GATE_BASE" '$1 == c { r = $0 } END { if (r != "") print r }' "$ledger"
  else awk -F'\t' '$3 == "PASS" { r = $0 } END { if (r != "") print r }' "$ledger"; fi
}

# An infrastructure fault is not a verdict: 125 lets git bisect skip the commit.
infra() { echo "gate: infrastructure error: $1" >&2; exit "$([ "$step" = 1 ] && echo 125 || echo 3)"; }
stub_row() { # <status> <ended>
  printf '%s\t%s\t%s\t-\t-\t-\t-\t-\t-\t0\t0\t0\t0\t0\t%s\t-\n' "$sha" "$(date -u +%FT%TZ)" "$([ "$step" = 1 ] && echo bisect-)$1" "$2" >> "$ledger"
}

ensure_src() {
  [ -d "$src" ] || git -C "$root" worktree add -q --detach "$src" "$1" || exit 2
}

if [ "$mode" = bisect ]; then
  [ $# -eq 2 ] || { echo "usage: $0 --bisect <good> <bad>" >&2; exit 2; }
  good=$(git -C "$root" rev-parse --verify "$1^{commit}") || exit 2
  bad=$(git -C "$root" rev-parse --verify "$2^{commit}") || exit 2
  [ -n "$(GATE_BASE=$good base_row)" ] || "$here/gate.sh" --threshold "$threshold" --p95-threshold "$p95_threshold" "$good"
  [ -n "$(GATE_BASE=$good base_row)" ] || { echo "no ledger row for $good" >&2; exit 2; }
  ensure_src "$bad"
  git -C "$src" bisect start "$bad" "$good" || exit 2
  GATE_BASE=$good git -C "$src" bisect run "$here/gate.sh" --threshold "$threshold" --p95-threshold "$p95_threshold" --bisect-step
  rc=$?
  git -C "$src" bisect log | tail -3
  git -C "$src" bisect reset -q
  exit $rc
fi

if [ "$step" = 1 ]; then
  sha=$(git -C "$src" rev-parse HEAD) || infra "no gate source checkout in $src"
else
  [ $# -eq 1 ] || { echo "usage: $0 [--threshold PCT] [--p95-threshold PCT] [--post] <commit>" >&2; exit 2; }
  sha=$(git -C "$root" rev-parse --verify "$1^{commit}") || exit 2
  ensure_src "$sha"
  git -C "$src" checkout -q --detach "$sha" || exit 2
fi
short=${sha:0:9}
[ -f "$ledger" ] || printf '%s\n' "$header" > "$ledger"
[ -d "$queue/pending" ] || infra "no $queue/pending (GATE_WORKSPACE must hold run-queue/ with pending/ and done/)"
pgrep -f run-queue.sh >/dev/null || echo "warning: no run-queue.sh is running; the run waits until one starts" >&2

# Build at the commit, as the runner does (run-windowed.sh), so its own build finds nothing to do.
echo "== gate $short: building in $src"
export PATH="$(rustup run 1.98.1 rustc --print sysroot 2>/dev/null)/bin:$PATH"
if ! (cd "$src" && env -u CARGO_TARGET_DIR nice cargo build -j6 --release -p baremetal 2>&1 | tail -3; exit "${PIPESTATUS[0]}"); then
  stub_row FAIL build
  echo "verdict FAIL: the build failed"
  [ "$step" = 1 ] && exit 125 || exit 1
fi

name="$(date +%s)-gate-$short"
printf 'SRC=%s\nSECS=%s\nENV=%s\n' "$src" "$secs" "$run_env" > "$queue/pending/$name.tmp" || infra "cannot write to $queue/pending"
mv "$queue/pending/$name.tmp" "$queue/pending/$name.req"
echo "== queued $name (${secs}s); waiting for its result"
# The runner writes .result, then moves .out beside it: .out means .result is whole.
deadline=$(( $(date +%s) + secs + wait_extra ))
while [ ! -f "$queue/done/$name.out" ]; do
  [ "$(date +%s)" -lt "$deadline" ] || { stub_row INFRA timeout; rm -f "$queue/pending/$name.req"; infra "no result for $name after $((secs + wait_extra))s; is run-queue.sh running?"; }
  sleep "$poll"
done
log=$(sed -n 's/^log=//p' "$queue/done/$name.result")
hangs=$(awk '$1 == "hangs" { print $2 }' "$queue/done/$name.result")
[ -f "$log" ] || infra "the run left no log: $queue/done/$name.result"
[ -n "$hangs" ] || infra "no hangs line in $queue/done/$name.result"

kv=$(mktemp "${TMPDIR:-/tmp}/gate.XXXXXX") || infra "mktemp failed"
trap 'rm -f "$kv"' EXIT
"$here/run-summary.sh" --kv "$log" > "$kv"
printf 'row\thangs\t%s\n' "$hangs" >> "$kv"
row=$(flat "$kv")
base=$(base_row)
base_log=$(printf '%s' "$base" | awk -F'\t' '{ print $16 }')
[ -n "$base_log" ] && [ -f "$base_log" ] && "$here/run-summary.sh" --compare "$base_log" "$log" | sed -n '1,/^-- refusals/p'
echo "== base: $([ -n "$base" ] && printf '%s' "$base" | cut -f1,2 || echo "none (first row)")"
verdict "$(printf '%s' "$base" | cut -f4-15)" "$row" | tee "$kv.v"
v=$(tail -1 "$kv.v"); rm -f "$kv.v"
case $v in "verdict PASS") verdict=PASS ;; "verdict INVALID"*) verdict=INVALID ;; *) verdict=FAIL ;; esac
[ "$step" = 1 ] && verdict=bisect-$verdict
printf '%s\t%s\t%s\t%s\t%s\n' "$sha" "$(date -u +%FT%TZ)" "$verdict" "$row" "$log" >> "$ledger"
echo "== ledger: $ledger"
[ "$verdict" != INVALID ] && [ "$verdict" != bisect-INVALID ] || infra "invalid run: $v"

if [ "$post" = 1 ]; then
  msg=$(printf '%s' "$row" | awk -F'\t' -v c="$short" -v v="$verdict" -v b="$(printf '%s' "$base" | cut -f5)" '
    { d = ($2 ~ /^[0-9.]+$/ && b ~ /^[0-9.]+$/ && b > 0) ? sprintf(" (%+.1f%%)", 100 * ($2 - b) / b) : ""
      printf "gate %s %s: median frame %s ms%s, p95 %s ms, %s world frames, hangs %s, GPU errors %s", c, v, $2, d, $3, $1, $7, $9 }')
  "$ws/discord-post.py" --channel staff "$msg"
fi
case $verdict in *PASS) exit 0 ;; *) exit 1 ;; esac
