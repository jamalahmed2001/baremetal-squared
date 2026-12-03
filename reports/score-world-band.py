#!/usr/bin/env python3
"""Score frame-time bands: median / p90 / max (BareMetalVI #751/#755 gate shape)."""
import re, statistics, sys
from pathlib import Path

log = Path(sys.argv[1] if len(sys.argv) > 1 else 'victory.log')
text = log.read_text(errors='replace')
rows = []
for line in text.splitlines():
    if 'frame time:' not in line:
        continue
    kv = dict(re.findall(r'([A-Za-z_]+)=([0-9.]+)', line))
    if 'wall' not in kv or 'draws' not in kv:
        continue
    rows.append(kv)

def f(k, r):
    return float(r.get(k, 'nan'))

def pct(xs, p):
    if not xs:
        return float('nan')
    xs = sorted(xs)
    if p <= 0:
        return xs[0]
    if p >= 100:
        return xs[-1]
    k = (len(xs) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    frac = k - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac

def report(name, band):
    print(f'{name}_n={len(band)}')
    if not band:
        return
    keys = [
        'wall', 'lock_held', 'lock_wait', 'idle_starved', 'gpu_busy',
        'hold_sync', 'hold_submit', 'hold_mirror', 'hold_list', 'hold_fence',
        'hold_timer', 'timer_pump', 'execute', 'prep', 'remirror', 'mirror',
        'follow', 'sync_prepare', 'sync_probe', 'table_scan', 'cbs', 'submits',
        'mirrors', 'draws',
    ]
    for k in keys:
        xs = [f(k, r) for r in band if k in r]
        if not xs:
            continue
        print(f'  {k}_med    {statistics.median(xs):.1f}')
        print(f'  {k}_p90    {pct(xs, 90):.1f}')
        print(f'  {k}_max    {max(xs):.1f}')
    w = [f('wall', r) for r in band if 'wall' in r]
    if w:
        med = statistics.median(w)
        if med > 0:
            print(f'  wall_med_fps {1000.0 / med:.2f}')

# Band is draws 3000-12000 (NOT 3000-6000).
world = [r for r in rows if 3000 <= f('draws', r) <= 12000 and f('wall', r) < 2000]
heavy = [r for r in rows if 700 <= f('draws', r) <= 2000 and f('wall', r) < 2000]
timeouts = len(re.findall(r'kIOGPUCommandBufferCallbackErrorTimeout', text))
stopped = len(re.findall(r'stopped the GPU', text))
picture = len(re.findall(r'picture rendering|world rendering|presents a picture', text, flags=re.I))
rec = re.findall(r'recorded=([0-9]+).*?encoded=([0-9]+).*?no_pipeline=([0-9]+)', text)
last_rec = rec[-1] if rec else ('?', '?', '?')

print(f'frame_time_lines={len(rows)}')
report('world_band_3000_12000', world)
report('heavy_band_700_2000', heavy)
print(f'timeouts={timeouts}  stopped_the_GPU={stopped}  picture_hits={picture}')
print(f'last recorded/encoded/no_pipeline = {last_rec[0]}/{last_rec[1]}/{last_rec[2]}')
print(f'steady_bar_world_n_gt_250={"PASS" if len(world) > 250 else "FAIL"}')
print(f'steady_bar_heavy_n_gt_250={"PASS" if len(heavy) > 250 else "FAIL"}')
