#!/usr/bin/env bash
# bench-diff.sh - print deltas between two bench-fast.json summaries.
#
# Usage:
#   bench-diff.sh <before.json|before-run-dir> <after.json|after-run-dir>
#
# Accepts either a bench_summary.json path or a run directory that contains one
# next to run_meta.txt.
set -euo pipefail

usage() {
  sed -n '2,10p' "$0"
  exit 2
}

[ $# -eq 2 ] || usage

resolve() {
  local p="$1"
  if [ -d "$p" ]; then
    p="$p/bench_summary.json"
  fi
  [ -f "$p" ] || { echo "REFUSING: no summary at $p" >&2; exit 4; }
  printf '%s\n' "$p"
}

BEFORE="$(resolve "$1")"
AFTER="$(resolve "$2")"

python3 - "$BEFORE" "$AFTER" <<'PY'
import json, sys

keys = [
    "FPS", "p50", "p95", "p99",
    "gpu_union", "cpu_union", "remirror", "prep", "execute",
    "cbs", "rP", "bufB", "scan", "mirrors", "miss_unc",
    "blas_live", "blas_unchanged_skipped",
    "put_off", "no_pipeline", "mesh_refused_no_pipeline", "faults",
]

def load(path):
    with open(path) as f:
        return json.load(f)

a, b = load(sys.argv[1]), load(sys.argv[2])
print(f"DIFF  {a.get('tag','?')} -> {b.get('tag','?')}  frames {a.get('lo')}..{a.get('hi')} vs {b.get('lo')}..{b.get('hi')}")
print(f"{'key':28s} {'before':>12s} {'after':>12s} {'delta':>12s}")
for k in keys:
    av, bv = a.get(k), b.get(k)
    if av is None and bv is None:
        continue
    try:
        af, bf = float(av), float(bv)
        d = bf - af
        print(f"{k:28s} {af:12.4f} {bf:12.4f} {d:+12.4f}")
    except (TypeError, ValueError):
        print(f"{k:28s} {str(av):>12s} {str(bv):>12s} {'':>12s}")
PY
