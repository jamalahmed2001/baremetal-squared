#!/usr/bin/env python3
"""Score world-band frame time + texture-sync detile split."""
import re, statistics, sys
from pathlib import Path

log = Path(sys.argv[1] if len(sys.argv) > 1 else "victory.log")
text = log.read_text(errors="replace")
rows = []
for line in text.splitlines():
    if "frame time:" not in line:
        continue
    kv = dict(re.findall(r"([A-Za-z_]+)=([0-9.]+)", line))
    if "wall" in kv and "draws" in kv:
        rows.append(kv)

def f(k, r):
    return float(r.get(k, "nan"))

def med(band, key):
    xs = [f(key, r) for r in band if key in r]
    return statistics.median(xs) if xs else float("nan")

def p90(band, key):
    xs = sorted(f(key, r) for r in band if key in r)
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, int(0.9 * (len(xs) - 1)))]

def report(name, band):
    print(f"{name}_n={len(band)}")
    if not band:
        return
    for k in [
        "wall", "lock_held", "prep", "sync_prepare", "hold_sync", "hold_submit",
        "gpu", "gpu_busy", "draws", "mirrors",
    ]:
        if any(k in r for r in band):
            print(f"  {k}_med {med(band,k):.1f}  p90 {p90(band,k):.1f}")
    w = med(band, "wall")
    if w == w and w > 0:
        print(f"  wall_med_fps {1000.0/w:.2f}")

world = [r for r in rows if 3000 <= f("draws", r) <= 6000 and f("wall", r) < 2000]
print(f"frame_time_lines={len(rows)} max_draws={max((f('draws',r) for r in rows), default=0)}")
report("world_band_3000_6000", world)
print(f"steady_bar_world_n_gt_250={'PASS' if len(world) > 250 else 'FAIL'}")
print(f"not_detiled={len(re.findall(r'was not detiled', text))}")

# texture sync: batches, textures, MiB, prepare/read/hash/detile ms per second window
sync = re.findall(
    r"texture sync in the last ([0-9.]+) s: ([0-9]+) batches, ([0-9]+) textures "
    r"\(([0-9]+) for the first time, ([0-9]+) unchanged, ([0-9]+) blank, ([0-9]+) partly unreadable\), "
    r"([0-9]+) MiB;.*?off it: ([0-9]+) ms \(on its threads: read ([0-9]+) ms, hash ([0-9]+) ms, detile ([0-9]+) ms\)",
    text,
)
print(f"texture_sync_windows={len(sync)}")
if sync:
    # last 5 windows that moved >1 MiB
    heavy = [s for s in sync if int(s[7]) >= 1]
    use = heavy[-5:] if heavy else sync[-5:]
    for s in use:
        secs, batches, tex, first, unch, blank, unread, mib, prep, rd, hh, det = s
        print(
            f"  sync {secs}s batches={batches} tex={tex} first={first} unchanged={unch} "
            f"blank={blank} MiB={mib} offlock_prep={prep}ms read={rd} hash={hh} detile={det}"
        )
