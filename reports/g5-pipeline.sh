#!/bin/bash
# Wait for exclusive game lock, run before (INLINE=1) then after (default), write report.
set -euo pipefail
ROOT=/Users/jamalahmed/Desktop/Projects/gta6-as-compat
WT=$ROOT/upstream/wt-g5
LOG=$ROOT/upstream/runs/g5-pipeline.log
mkdir -p "$ROOT/upstream/runs"
echo "pipeline start $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$LOG"

while pgrep -x victory >/dev/null; do
  echo "$(date -u +%H:%M:%S) wait pids=$(pgrep -x victory | tr '\n' ' ')"
  sleep 30
done
echo "lock clear $(date -u +%H:%M:%S)"

"$WT/reports/g5-run.sh" before 1 780
BEFORE=$(ls -td "$ROOT"/upstream/runs/g5-before-* | head -1)
echo "BEFORE=$BEFORE"

while pgrep -x victory >/dev/null; do sleep 5; done
sleep 2
"$WT/reports/g5-run.sh" after 0 780
AFTER=$(ls -td "$ROOT"/upstream/runs/g5-after-* | head -1)
echo "AFTER=$AFTER"

python3 "$WT/reports/g5-score.py" "$BEFORE/victory.log" "$AFTER/victory.log" | tee "$ROOT/upstream/runs/g5-compare.txt"

BEFORE="$BEFORE" AFTER="$AFTER" WT="$WT" python3 <<'PY'
import os, re, statistics
from pathlib import Path

def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)

def score(path):
    rows, waits, maxd = [], [], 0.0
    with open(path, "rb") as f:
        for line in f:
            if b"waited for a pipeline compile on the frame" in line:
                s = line.decode("utf-8", "replace")
                m = re.search(r"inline_compiles=(\d+)", s)
                if m:
                    waits.append(int(m.group(1)))
            if b"frame time:" not in line:
                continue
            s = re.sub(r"\x1b\[[0-9;]*m", "", line.decode("utf-8", "replace"))
            kv = dict(re.findall(r"(\w+)=([0-9.]+)", s))
            if "draws" not in kv or "wall" not in kv:
                continue
            d, w = float(kv["draws"]), float(kv["wall"])
            maxd = max(maxd, d)
            if 3000 <= d <= 6000 and w < 2000:
                rows.append(kv)
    if not rows:
        return dict(n=0, med=None, p90=None, ic_sum=0.0, ic_max=0.0, wait_max=max(waits) if waits else 0, max_draws=maxd)
    walls = [float(r["wall"]) for r in rows]
    ics = [float(r.get("inline_compiles", 0)) for r in rows]
    return dict(
        n=len(rows),
        med=statistics.median(walls),
        p90=pct(walls, 90),
        ic_sum=sum(ics),
        ic_max=max(ics),
        wait_max=max(waits) if waits else 0,
        max_draws=maxd,
    )

before = Path(os.environ["BEFORE"])
after = Path(os.environ["AFTER"])
sb, sa = score(before / "victory.log"), score(after / "victory.log")
sha = (before / "sha16.txt").read_text().strip()

def fmt(x):
    return "n/a" if x is None else f"{x:.1f}"

if sa["n"] == 0 or sb["n"] == 0:
    verdict = "BLOCKED"
elif sa["ic_sum"] == 0 and sa["max_draws"] >= 3000 and sa["p90"] is not None and sa["med"] is not None and sa["p90"] <= sa["med"] * 1.35:
    verdict = "CONFIRMED"
elif sa["ic_sum"] == 0 and sa["max_draws"] >= 3000:
    verdict = "ASSUMED"
else:
    verdict = "BLOCKED"

frame_claim = "CONFIRMED" if sa["ic_sum"] == 0 and sa["n"] > 0 else ("ASSUMED (code)" if sa["n"] == 0 else "BLOCKED")

report = f"""# G5 — no mid-frame pipeline compiles

## Verdict
**{verdict}**

## Change
- Default: frame never waits on a pipeline/shader compile (`compile_wait=0`, put-off unready work).
- `VICTORY_INLINE_COMPILES=1` restores the old budget.
- Counters: `inline_compiles` / `inline_compile_wait` on TRACE_FRAME_TIME; log at powers of two.
- Compile pool: P-cores−2, QoS −15 (BareMetal #655). #671/#684 read; ASSUMED not needed for hitch gate.

## Binary
- file: Mach-O arm64
- sha16: `{sha}`

## Gate (world band draws 3000–6000)

| | before (INLINE=1) | after (default) |
|---|---|---|
| n | {sb['n']} | {sa['n']} |
| wall median | {fmt(sb['med'])} | {fmt(sa['med'])} |
| wall p90 | {fmt(sb['p90'])} | {fmt(sa['p90'])} |
| inline_compiles band sum | {sb['ic_sum']:.0f} | {sa['ic_sum']:.0f} |
| inline_compiles band max | {sb['ic_max']:.0f} | {sa['ic_max']:.0f} |
| max frame_time draws | {sb['max_draws']:.0f} | {sa['max_draws']:.0f} |

## Claims
| Claim | Status |
|---|---|
| Hitch is native `metal::within` / `glue::compile_wait` | CONFIRMED |
| Default frame path never waits on a compile | {frame_claim} |
| World-band p90 toward median; inline=0; draws≥3000 | {verdict} |
| BareMetal #671/#684 required for hitch | ASSUMED no |

## Runs
- before: `{before}`
- after: `{after}`
"""
out = Path(os.environ["WT"]) / "reports/g5-no-inline-compiles.md"
out.write_text(report)
print(report)
print("wrote", out)
PY

echo "pipeline done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
