# Fat CB ~27× gap: real traffic vs stalls (offline)

## Measured target (given; do not re-derive)

Warm world, run 350, `VICTORY_TRACE_GPU_PASSES=1`: fat compute CB
**~59 ms**, `cmds=22 gates=2 pipes=22`, first-hash `08aeb5e5c0096fb6`.
Group counts are the title’s — **not** over-dispatch. Prior scratch
`--cost` at those shapes summed ~2.2 ms-class → **~27×** vs in-game.
`gpu` = `GPUEnd−GPUStart` (includes stalls).

Device for offline: **Apple M3 Max** (~400 GB/s peak memory; run 350 was
**M1** — treat absolute ms as ~2× optimistic). Format assumed
**RGBA16F** for `dw8` (containers expose descriptor width, not DXGI).

Full 22 from run 350 (hashes / tpg / groups only):

| hash | tpg | groups |
|---|---|---|
| `08aeb5e5c0096fb6` | 32×1×1 | 15×270×1 |
| `1a8df0d2a89d8502` | 32×1×1 | 47×1×1 |
| `1bad0b2cd627a617` | 8×8×1 | **indirect** (gated) → offline **240×135** ASSUMED |
| `2a9c3a0930911a90` | 64×1×1 | 507×1×1 |
| `394ca16944415931` | 256×1×1 | 20×12×1 |
| `39ef10815cb825a0` | 256×1×1 | 60×34×1 |
| `53ec7735f2310af8` | 64×1×1 | 507×1×1 |
| `6655a3522e84f9d2` | 256×1×1 | 120×68×1 |
| `6962fe252045c29a` | 64×1×1 | 507×1×1 |
| `6d057adb08fc61d0` | 32×1×1 | 15×270×1 |
| `760dc51da81464a8` | 32×1×1 | 47×1×1 |
| `7c216d5cb3638fb9` | 32×1×1 | 47×1×1 |
| `8696430e9d7dface` | 32×1×1 | 94×1×1 |
| `930673812f30c756` | 128×1×1 | 15×270×1 |
| `934f625602a56350` | 8×8×1 | **indirect** → offline **240×135** ASSUMED |
| `a58cc7eeb5ac532c` | 32×1×1 | 47×1×1 |
| `a5c970cce63a623f` | 64×1×1 | 15×540×1 |
| `aed4eaa06eb16007` | 32×1×1 | 24×1×1 |
| `af1d4ced219adb29` | 64×1×1 | 15×540×1 |
| `bb4bd8dabaeccc85` | 32×1×1 | 24×1×1 |
| `c26c45cd5d7c0381` | 128×1×1 | 1013×1×1 |
| `d95f558b98c9a026` | 32×1×1 | 15×270×1 |

---

## 1. Real resource shapes (from containers)

Decoded offline (`native.used` + `HostShader::table_entries`). Counts /
kinds only — no game bytes.

| hash | tables | used (kind@slot dw) | class |
|---|---|---|---|
| `08ae` / `6d05` / `9306` / `a5c9` / `af1d` / `c26c` / `d95f` | s0×12, s1×19 | UAV buf + SRV buf + root CBV | buffer-array |
| `2a9c` / `53ec` / `6962` | s0×12, s1×19 | same | buffer-array (**hangs** @ zero CBV) |
| `1a8d` / `760d` / `7c21` / `8696` / `a58c` / `aed4` / `bb4b` | s0×12 | UAV buf ×12 + root CBV | light UAV clear/fill |
| `1bad` | s0×9, s1×9 | tex SRV/UAV `dw8` + buf + CBVs + sampler | image (gated) |
| `934f` | s1×8 | tex SRV/UAV `dw8` + buf + CBVs | image (gated) |
| `394c` | s0×3, s1×1 | 2× tex UAV + 1× buf UAV + tex SRV + CBV | image tile |
| `39ef` | s0×12, s1×18 | 3× tex UAV + tex SRVs + buf + 2 CBV | image |
| `6655` | s0×12, s1×19 | 1× tex UAV + 5× tex SRV + buf + CBV | fullscreen-class |

`--cost --uav-tex auto` (this branch): RGBA16F texture from
`groups×tpg` (2D tpg or landscape 1D-tpg grids); buffer slices
`threads×16` B (min 64 KiB) for every `dw4` table entry; prints once-
through footprint + implied GB/s.

---

## 2. Real-traffic timings (M3 Max, iters=8)

| hash | groups | p50 ms | noop | read MiB | write MiB | GB/s @ p50 |
|---|---|---:|---:|---:|---:|---:|
| `08aeb5e5…` | 15×270 | 0.061 | 0.017 | 37.6 | 23.7 | 1057† |
| `1a8df0d2…` | 47×1 | 0.010 | 0.007 | 0.06 | 0.75 | 82 |
| `1bad0b2c…` | 240×135‡ | **0.425** | 0.098 | 95.1 | 63.3 | **390** |
| `2a9c3a09…` | 507×1 | **TIMEOUT** (>120 s; also @ 1×1×1) | — | — | — | — |
| `394ca169…` | 20×12 | **4.568** | 0.004 | 0.53 | 1.88 | **0.6** |
| `39ef1081…` | 60×34 | 0.016 | 0.007 | 16.1 | 19.9 | 2287† |
| `53ec7735…` | 507×1 | **TIMEOUT** (>120 s; also @ 1×1×1) | — | — | — | — |
| `6655a352…` | 120×68 | 0.032 | 0.020 | 143.5 | 47.8 | 6212† |
| `6962fe25…` | 507×1 | **TIMEOUT** (>120 s; also @ 1×1×1) | — | — | — | — |
| `6d057adb…` | 15×270 | **3.086** | 0.011 | 37.6 | 23.7 | **21** |
| `760dc51d…` | 47×1 | 0.007 | 0.006 | 0.06 | 0.75 | 122 |
| `7c216d5c…` | 47×1 | 0.007 | 0.003 | 0.06 | 0.75 | 121 |
| `8696430e…` | 94×1 | 0.004 | 0.005 | 0.06 | 0.75 | 213 |
| `93067381…` | 15×270 | 0.018 | 0.012 | 150.4 | 94.9 | 14388† |
| `934f6256…` | 240×135‡ | 0.079 | 0.047 | 63.4 | 63.3 | 1688† |
| `a58cc7ee…` | 47×1 | 0.007 | 0.005 | 0.06 | 0.75 | 124 |
| `a5c970cc…` | 15×540 | 0.029 | 0.014 | 150.4 | 94.9 | 9024† |
| `aed4eaa0…` | 24×1 | 0.007 | 0.003 | 0.06 | 0.75 | 120 |
| `af1d4ced…` | 15×540 | **15.100** | 0.016 | 150.3 | 94.9 | **17** |
| `bb4bd8da…` | 24×1 | 0.007 | 0.006 | 0.06 | 0.75 | 114 |
| `c26c45cd…` | 1013×1 | 0.021 | 0.010 | 37.7 | 23.7 | 3048† |
| `d95f558b…` | 15×270 | **15.505** | 0.011 | 37.6 | 23.7 | **4.1** |

† Implied GB/s ≫ ~400 peak → footprint **overstates** actual touch
(early-out / sparse index). ‡ Indirect: ASSUMED 240×135 (1080p/8).

**Sum of timed p50 ≈ 39.0 ms.** Three 507-group siblings hang with
**zero root CBV** even at `1×1×1` (same family as `08ae` bindings).

Scratch at the same shapes (no `--uav-tex`) for the multi-ms set:

| hash | scratch p50 | real-mem p50 |
|---|---:|---:|
| `d95f…` | 7.1 | 15.5 |
| `af1d…` | 4.4 | 15.1 |
| `6d05…` | 2.2 | 3.1 |
| `394c…` | 0.028 | 4.6 (min 0.09 / p99 55 — high variance) |

So the old “~0.1 ms each → 2.2 ms” scratch story was **wrong shape or
wrong members**; at labeled groups, scratch alone already owns tens of
ms on `d95f` / `af1d` / `6d05`.

---

## 3. Bandwidth or stalls? (arithmetic)

Peak reference: **~400 GB/s** (M3 Max).

Five pipes that dominate the offline sum:

| | p50 ms | footprint MiB |
|---|---:|---:|
| `1bad` + `394c` + `6d05` + `af1d` + `d95f` | **38.7** | **528.7** |

Bandwidth floor for that footprint:  
`528.7 MiB / 400 GB/s ≈ 1.3 ms`.  
Measured **38.7 ms ≈ 30×** that floor.

Per-pipe:

| hash | GB/s | verdict |
|---|---:|---|
| `1bad…` | ~390 | **bandwidth-class** (near peak) |
| `394c…` | 0.6 | **stalls** (tiny footprint, multi-ms; huge variance) |
| `6d05…` / `af1d…` / `d95f…` | 4–21 | **stalls / ALU / zero-CBV path** (≪ peak) |
| light buffer fills | — | ≪ 0.02 ms; not the bill |
| `2a9c` / `53ec` / `6962` | hang | **pathological with zero constants** |

**Verdict: stalls (and pathological zero-constant control flow), not
Mac bandwidth.** One image pass (`1bad`) is near-BW; it is only
~0.4 ms. The ~39 ms offline body is four buffer/texture kernels running
far below peak plus three siblings that never finish offline with zero
root CBV. In-game CB **~59 ms** vs offline timed sum **~39 ms** →
~20 ms residual for the three hangers-when-zeros completing under real
constants, CB gaps (`gates=2`), and M1↔M3.

---

## 4. Fix hypothesis (falsifiable)

**Claim:** Zero / wrong root CBV (and table bases) send the heavy
buffer-array kernels (`d95f`, `af1d`, `6d05`, and the 507-group trio)
down long or non-terminating loops. Real-sized buffers amplify that;
Mac bandwidth does not explain the ms. Sibling hashes with the **same**
table shape (`08ae`, `a5c9`, `c26c`) finish in ≤0.06 ms — the difference
is data-dependent control flow, not descriptor geometry.

**Change:** Feed representative root CBV bytes into `--cost` (new
`--cbv-fill` / captured constant dump, sizes+values from a warm
`VICTORY_TRACE_*` of root dwords only — no game assets in-repo).

**Predict:**

1. `2a9c` / `53ec` / `6962` finish in **&lt;1 ms** at `groups=507x1x1`
   (today: timeout at 1×1×1).
2. `d95f` / `af1d` drop toward the `08ae` / `a5c9` class (**≲0.1 ms**),
   not stay at ~15 ms.
3. Fat CB in-game moves from ~59 ms toward the sum of healthy offline
   bodies (**≲10 ms** on M3; ~2× on M1), once constants match.

**Confirm (offline first; no game required for 1–2):**

```bash
# After --cbv-fill lands:
cargo run --release -p victory-metal --target-dir target-rca -- --cost \
  ~/.cache/victory/cache/native-shaders/containers/2a9c3a0930911a90 \
  --groups 507x1x1 --uav-tex auto --cbv-fill <seed-or-dump> --iters 8
# Expect: finishes; p50 ≪ 1 ms.

cargo run --release -p victory-metal --target-dir target-rca -- --cost \
  ~/.cache/victory/cache/native-shaders/containers/d95f558b98c9a026 \
  --groups 15x270x1 --uav-tex auto --cbv-fill <seed-or-dump> --iters 8
# Expect: p50 toward 08ae (~0.06 ms), not ~15 ms.
```

**World confirm (optional):** `VICTORY_TRACE_GPU_PASSES=1` headless 90 s;
fat CB mean ms should fall if host ever rebound wrong/empty CBVs. If
offline with good CBVs is already fast but the CB stays ~59 ms, reject
this claim and chase **CB-internal gaps** (`gates=2` indirect pair) next.

---

## Harness

```bash
cargo run --release -p victory-metal --target-dir target-rca -- --cost \
  <container> --groups WxHxD --uav-tex auto --iters 8
```

`--uav-tex auto|WxH` now allocates real RGBA16F targets and per-thread
buffer slices; prints read/write MiB and GB/s. Tests:
`cost::tests::*` in `victory-metal` bin.

## Tests

```
cargo test -p victory-metal --target-dir target-rca   # green (incl. cost::tests)
cargo test -p victory-gpu --target-dir target-rca     # 576 ok
cargo test -p victory-shader --lib --target-dir target-rca
# 492 ok; 1 failed pre-existing:
#   emit::wave32_tests::a_branch_on_a_first_lane_read_is_not_uniform_across_the_halves
```

## Status

- **CONFIRMED (offline):**
  - Run 350 full 22-pipe list with tpg/groups; bindings decoded for all 22.
  - `--uav-tex auto` real-traffic table above (output in session
    `/tmp/fat-cb-mem-cost.txt`); timed sum ≈ **39 ms**.
  - Multi-ms set runs at **4–21 GB/s** (and `394c` at **0.6**) vs
    ~400 peak → **stalls**, not bandwidth; `1bad` alone is BW-class
    (~0.4 ms).
  - `2a9c` / `53ec` / `6962` **timeout** even at `1×1×1` with zero CBV.
  - Footprint×30 vs BW floor on the multi-ms set (528 MiB → 1.3 ms floor
    vs 38.7 ms measured).
- **ASSUMED:** RGBA16F; indirect groups `240×135`; M1 absolute ms ~2×;
  hangers complete in-game via non-zero root CBV; ~20 ms CB residual is
  hangers + `gates=2` gaps.
- **BLOCKED:** none for offline. Exact root CBV bytes for a `--cbv-fill`
  confirm need a warm constant dump (sizes/values only) or a synthetic
  seed experiment — next harness step.
