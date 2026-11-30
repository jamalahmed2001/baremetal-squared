#!/bin/sh
# Medians of VIctory logs' world frame-rate lines: tools/perf/world-report.sh <log>...
# Wine/D3DMetal lines ("ms/frame ... draws/frame") and native frame_time lines
# ("frame time: wall=... draws=...") both count. MIN draws (default 1000;
# 4700 for the settled prologue cell); first 60 s after the world appears skipped.
exec python3 - "$@" <<'VICTORY_PERF_PY'
"""For each log: the frame, preparing, GPU and copy-back milliseconds and the
draws of the frame-rate lines that count as the world (at least MIN draws a
frame, default 1000; set MIN=300 for runs that leave work out), from 60 s
after the first line with 30% of MIN, and the median GPU time per draw.
Native `frame time:` lines contribute wall/execute/gpu/prep (preparing ~=
execute+prep, back = 0). Single runs vary with the scene, so compare draws
as well as frame times (docs/m1-max.md / sibling m5-pro.md).
"""
import os
import re
import statistics
import sys
from datetime import datetime

MIN = float(os.environ.get("MIN", "1000"))
FRAME = re.compile(
    r"([0-9.]+) ms/frame \(([0-9.]+) preparing.*?; ([0-9.]+) on the GPU; "
    r"([0-9.]+) copying back.*?\), ([0-9]+) draws/frame"
)
KV = re.compile(r"(\w+)=([0-9.]+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# Sibling Wine logs use "YYYY-MM-DD HH:MM:SS"; native tracing uses "...THH:MM:SS..."
CLOCK = re.compile(r"(?:T| )(\d{2}:\d{2}:\d{2})")


def rows_of(path):
    rows, world = [], None
    with open(path, errors="replace") as f:
        for line in f:
            line = ANSI.sub("", line)
            mclock = CLOCK.search(line[:32])
            if not mclock:
                continue
            try:
                at = datetime.strptime(mclock.group(1), "%H:%M:%S")
            except ValueError:
                continue
            v = None
            if " fps, " in line and "ms/frame" in line:
                m = FRAME.search(line)
                if m:
                    v = [float(x) for x in m.groups()]
            elif "frame time:" in line and "draws=" in line:
                kv = dict(KV.findall(line))
                if all(k in kv for k in ("wall", "execute", "gpu", "prep", "draws")):
                    wall, execute, gpu, prep, draws = (
                        float(kv[k]) for k in ("wall", "execute", "gpu", "prep", "draws")
                    )
                    # preparing ~= host execute + prep; copy-back unused on native
                    v = [wall, execute + prep, gpu, 0.0, draws]
            if v is None:
                continue
            if world is None and v[4] >= MIN * 0.3:
                world = at
            if world and (at - world).total_seconds() >= 60 and v[4] >= MIN:
                rows.append(v)
    return rows


paths = sys.argv[1:]
if not paths:
    sys.exit("usage: tools/perf/world-report.sh <log>...")
for path in paths:
    name = os.path.basename(path).rsplit(".", 1)[0]
    rows = rows_of(path)
    if not rows:
        print(f"{name}: no world frame-rate lines")
        continue
    med = [statistics.median(c) for c in zip(*rows)]
    per_draw = statistics.median(r[2] / r[4] for r in rows if r[4]) * 1000
    print(
        f"{name:14s} n={len(rows):3d} frame {med[0]:5.0f} prep {med[1]:4.0f} "
        f"gpu {med[2]:4.0f} back {med[3]:3.0f} draws {med[4]:5.0f}  gpu/draw {per_draw:4.0f} us"
    )
VICTORY_PERF_PY
