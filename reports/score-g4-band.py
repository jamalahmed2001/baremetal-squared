#!/usr/bin/env python3
"""Score G4 packet-split world/prologue bands from a victory.log."""
import re, statistics, sys
from pathlib import Path

log = Path(sys.argv[1] if len(sys.argv) > 1 else "victory.log")
text = log.read_text(errors="replace")
rows = []
for line in text.splitlines():
    if "frame time:" not in line:
        continue
    kv = dict(re.findall(r"([A-Za-z_]+)=([0-9.]+)", line))
    if "wall" not in kv or "draws" not in kv:
        continue
    rows.append(kv)


def f(k, r):
    return float(r.get(k, "nan"))


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[i]


def report(name, band):
    print(f"{name}_n={len(band)}")
    if not band:
        return
    for k in [
        "wall",
        "lock_held",
        "lock_max_hold",
        "lock_wait",
        "hold_submit",
        "gpu",
        "gpu_idle",
        "frame_depth",
        "draws",
        "guest_host",
        "prep",
        "remirror",
        "mirrors",
    ]:
        xs = [f(k, r) for r in band if k in r]
        if not xs:
            continue
        print(
            f"  {k}: med={statistics.median(xs):.1f} p90={pct(xs, 90):.1f} max={max(xs):.1f}"
        )
    walls = [f("wall", r) for r in band]
    if walls and statistics.median(walls) > 0:
        print(f"  wall_med_fps={1000.0 / statistics.median(walls):.2f}")


world = [r for r in rows if 3000 <= f("draws", r) <= 6000 and f("wall", r) < 2000]
prologue = [r for r in rows if 700 <= f("draws", r) <= 2000 and f("wall", r) < 2000]
print(f"frame_time_lines={len(rows)}")
report("world_band_3000_6000", world)
report("prologue_band_700_2000", prologue)
holds = [f("lock_max_hold", r) for r in world if "lock_max_hold" in r]
if holds:
    med = statistics.median(holds)
    p90 = pct(holds, 90)
    print(
        f"gate_lock_max_hold_few_ms={'PASS' if p90 < 10 else 'FAIL'} (p90={p90:.1f} med={med:.1f})"
    )
depths = [f("frame_depth", r) for r in world if "frame_depth" in r]
if depths:
    print(
        f"gate_frame_depth_ge2={'PASS' if statistics.median(depths) >= 2 else 'FAIL'} (med={statistics.median(depths):.1f})"
    )
walls = [f("wall", r) for r in world]
if len(walls) >= 2:
    print(
        f"gate_p90_near_median={'PASS' if pct(walls, 90) < statistics.median(walls) * 1.5 else 'FAIL'} "
        f"(med={statistics.median(walls):.1f} p90={pct(walls, 90):.1f})"
    )
print(f"steady_world_n_gt_250={'PASS' if len(world) > 250 else 'FAIL'}")
