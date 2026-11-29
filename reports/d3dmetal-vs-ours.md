# D3DMetal vs ours — measured spike

Date: 2026-11-29  
Branch: `spike/d3dmetal-vs-ours` (from `vibe/console-budget-footprint-639` @ `e341c9cf`)  
Device: Apple Silicon; ours = arm64 native; D3DMetal = CrossOver GPTK **4.0b3** (user-supplied, not vendored)

## Quoted baselines (not re-measured)

| source | wall | host | notes |
|---|---:|---:|---|
| run **1300** | — | **137.1** | follow 55 + prep 42 + backend **19.6** |
| run **1030** | **268** | **158** | gpu 100 |

World-522 warm frame shape: **8965** commands (3369 dispatch + 4327 draw) on a sampled frame.

## Boundary (native port ↔ D3DMetal)

| check | result |
|---|---|
| Framework arch | Mach-O **x86_64** only (`file` on CrossOver `D3DMetal.framework`) |
| `dlopen` from arm64 victory-metal | **FAIL** — `incompatible architecture (have 'x86_64', need 'arm64…')` |
| `dlopen`+`dlsym(D3D12CreateDevice)` under Rosetta x86_64 | symbol resolves |
| `D3D12CreateDevice` from Mach-O without Wine | **FAIL** — `hr=0x1` with `libd3dshared` preloaded; SIGSEGV without |
| Working entry | Wine PE `d3d12.dll` (Win64 ABI) → unixlib → D3DMetal; needs `libd3dshared` Wine dispatch |

**What the native port would need to use D3DMetal at all:** leave arm64-native Metal, run an **x86_64 Wine/Rosetta** process, speak the full **Windows D3D12 API** (device, queues, allocators, lists, root signatures, PSOs, descriptor heaps) through GPTK’s PE overlay. That is the Halfwave/MacBox stack — incompatible with “game x86-64 → our HLE → our Metal” in-process.

Test: `VICTORY_D3DMETAL_FRAMEWORK=<framework> cargo test -p victory-metal --test d3dmetal_boundary`.

## Same-stream (world-522)

**Not isolated.** The capture is our Metal prep/dispatch substrate, not a D3D12 API trace. Replaying it through D3DMetal would require a D3D12 command-stream emitter + Wine host. Honest substitute below: per-call encode microbenches, scaled to ~9000 cmds.

### Ours — arm64 Metal (`encode_cost_benchmark`, release)

```
ours_one_dispatch_encode_us=15.432 n=2048
ours_multi256_encode_us=48.185 per_dispatch_us=0.188 iters=256
ours_scale_dense_ms_at_9000=1.694
```

Offline `--gpu` replay `captures/world-522` frames 3650–3652, iters 3:

```
replay host_ms=3.358  gpu_ms=105.550  dispatches=2821  submits=39
```

(Offline host is encode/submit only — no guest follow/prep.)

### D3DMetal — Wine PE spike (outside repo: `…/spikes/d3dmetal-vs-ours/`)

Minimal Direct list: Reset/Close/Execute; ClearRenderTargetView density. No title shaders.

```
D3D12CreateDevice ms=2916.929
empty_encode_us=1.142 empty_exec_us=7.188 empty_wait_us=80.338 n=2048
clear_encode_us=1.028 clear_exec_us=5.734 n=2048
multi256_encode_us=3.475 multi_exec_us=4.814 per_clear_us=0.014 iters=256
scale_dense_clear_ms_at_9000=0.122
```

## Comparison

| metric | ours (Metal) | D3DMetal (Wine) | note |
|---|---:|---:|---|
| Dense per-op encode | **0.188 µs**/dispatch | **0.014 µs**/clear | different ops; D3DMetal cheaper on this micro |
| Scale @ 9000 ops | **1.69 ms** | **0.12 ms** | both ≪ host 137 |
| Live backend (quoted) | **19.6 ms** | — | follow+prep still 97 ms either way |
| Usable in native arm64 process | **yes** | **no** | arch + Wine ABI |

## Verdict

**Do not pursue D3DMetal for the host’s 137 ms.**

1. **Unusable in-process** on the native arm64 port (x86_64 framework + Wine PE bridge).
2. Same-stream world-522 through D3DMetal **cannot be measured** without rebuilding a Wine D3D12 runtime over the capture.
3. On the measurable micro path, D3DMetal’s dense encode is faster, but even optimistic scale (~0.1–10 ms) is a small slice of 137 ms; follow (55) + prep (42) dominate and are outside Apple’s translator.

## Status

- **CONFIRMED:** arm64 `dlopen` refusal; Wine PE CreateDevice + encode/clear timings; ours dispatch encode timings; offline replay host_ms ≈ 3.4 on a 3-frame window.
- **ASSUMED:** clear≠dispatch absolute parity; live backend 19.6 mixes more than dense microbench.
- **BLOCKED:** full same-stream D3DMetal replay of world-522 (needs Wine D3D12 API surface over our capture).
