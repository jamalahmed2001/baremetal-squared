#!/usr/bin/env python3
"""Score frame-time bands from baremetal logs."""
import re, statistics, sys
from pathlib import Path

log = Path(sys.argv[1] if len(sys.argv) > 1 else 'baremetal.log')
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

def med(band, key):
    xs = [f(key, r) for r in band if key in r]
    return statistics.median(xs) if xs else float('nan')

def report(name, band):
    print(f'{name}_n={len(band)}')
    if not band:
        return
    for k in ['wall','lock_held','lock_wait','idle_starved','gpu_busy','hold_submit','hold_sync','prep','remirror','mirror','execute','cbs','submits','mirrors','draws']:
        m = med(band, k)
        print(f'  {k}_med    {m:.1f}')
    w = med(band, 'wall')
    if w == w and w > 0:
        print(f'  wall_med_fps {1000.0/w:.2f}')

world = [r for r in rows if 3000 <= f('draws', r) <= 6000 and f('wall', r) < 2000]
heavy = [r for r in rows if 700 <= f('draws', r) <= 2000 and f('wall', r) < 2000]
timeouts = len(re.findall(r'kIOGPUCommandBufferCallbackErrorTimeout', text))
stopped = len(re.findall(r'stopped the GPU', text))
rec = re.findall(r'recorded=([0-9]+).*?encoded=([0-9]+).*?no_pipeline=([0-9]+)', text)
last_rec = rec[-1] if rec else ('?', '?', '?')

print(f'frame_time_lines={len(rows)}')
report('world_band_3000_6000', world)
report('heavy_band_700_2000', heavy)
print(f'timeouts={timeouts}  stopped_the_GPU={stopped}')
print(f'last recorded/encoded/no_pipeline = {last_rec[0]}/{last_rec[1]}/{last_rec[2]}')
print(f'steady_bar_world_n_gt_250={"PASS" if len(world) > 250 else "FAIL"}')
print(f'steady_bar_heavy_n_gt_250={"PASS" if len(heavy) > 250 else "FAIL"}')
