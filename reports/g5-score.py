#!/usr/bin/env python3
"""World-band wall median/p90 + inline_compiles sum for G5."""
import re, sys, statistics
from pathlib import Path

def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    if f == c:
        return xs[f]
    return xs[f] + (xs[c] - xs[f]) * (k - f)

def parse(path, draws_lo=3000, draws_hi=6000, wall_hi=2000.0):
    rows = []
    with open(path, "rb") as f:
        for line in f:
            if b"frame time:" not in line:
                continue
            s = re.sub(r"\x1b\[[0-9;]*m", "", line.decode("utf-8", "replace"))
            kv = dict(re.findall(r"(\w+)=([0-9.]+)", s))
            if "draws" not in kv or "wall" not in kv:
                continue
            d, w = float(kv["draws"]), float(kv["wall"])
            if draws_lo <= d <= draws_hi and w < wall_hi:
                rows.append(kv)
    return rows

def report(path):
    rows = parse(path)
    waits = []
    with open(path, "rb") as f:
        for line in f:
            if b"waited for a pipeline compile on the frame" in line:
                s = re.sub(r"\x1b\[[0-9;]*m", "", line.decode("utf-8", "replace"))
                m = re.search(r"inline_compiles=(\d+)", s)
                if m:
                    waits.append(int(m.group(1)))
    print(f"file={Path(path).name}")
    if not rows:
        print("no world rows (draws 3000-6000)")
        print(f"inline_compile_log_max={max(waits) if waits else 0}")
        return
    walls = [float(r["wall"]) for r in rows]
    inlines = [float(r.get("inline_compiles", 0)) for r in rows]
    print(f"n={len(rows)} draws_med={statistics.median([float(r['draws']) for r in rows]):.0f}")
    print(f"wall_med={statistics.median(walls):.1f} wall_p90={pct(walls, 90):.1f}")
    print(f"inline_compiles_band_sum={sum(inlines):.0f} inline_compiles_band_max={max(inlines):.0f}")
    print(f"inline_compile_log_max={max(waits) if waits else 0}")

for p in sys.argv[1:]:
    report(p)
