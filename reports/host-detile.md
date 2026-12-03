# HOST-DETILE — GPU detile / residual CPU plan

Branch: `perf/detile-packet` @ `a6e1d5c6`  
Binary: `target-detile-arm/aarch64-apple-darwin/release/victory` **arm64** sha16 `0796ab9d9251901d`  
DIDNT-WORK: `upstream/wt-consol2/reports/DIDNT-WORK.md` (OFFLOCK_PREP / TABLE_REUSE / LIST_FAST / upload arena / FLAT IC / TITLE yield / #457 / per-worker APPLY — not re-tried).  
Keys held: comma-list `2:Enter` … `779:Enter`; `VICTORY_METAL_PHYSICAL_HEAPS=1`, `VICTORY_TRACE_FRAME_TIME=1`, `VICTORY_TRACE_TEXTURE_SYNC=1`.

## Cost breakdown (named)

| Counter | What it is |
|---|---|
| `prep` (frame time) | Submission prep under execute (follow + remirror + …). **Not** texture texel detile. ARCH-30-v2 `prep 134.3` is this bucket. |
| `sync_prepare` | Of-lock texture prepare wall on the submit path (`textures::prepare`). |
| TEXTURE_SYNC `read` / `hash` / `detile` | Thread-summed ms inside prepare. With GPU detile + dirty skip, **`detile` is mostly `Layout::runs` planning**, not CPU texel memcpy. |
| `hold_sync` | TITLE bookkeep for texture jobs / apply (blit wait folded into title CBs). |

### Path today (CONFIRMED in tree)

1. Default **`VICTORY_GPU_DETILE` on** — `Job::read` → `detile_gpu_plan` → `upload_texture_runs` → Metal blit of `Layout::runs` from a NoCopy wrap of pool pages → host `MTLTexture`.
2. Dirty-proven wraps skip CPU read+hash (`VICTORY_TEXTURE_DIRTY` on).
3. CPU floor remains: DXGI **115**, no single-pool resolve, wrap/blit refusal, non-addressable layouts.
4. `VICTORY_METAL_PHYSICAL_HEAPS=1` shares XMem as Shared MTLBuffers and **RENDERS**; GPU detile still NoCopy-wraps pool bytes (object churn, not CPU memcpy). Preferring the physical heap buffer is optional follow-up (cuts Metal allocs, not prep).

### Load / stream windows (A `CACHE=0`, early run)

Peak windows show the ~110 MiB class bill when many textures are first-seen (hash + plan, not steady world):

| window | tex | first | MiB | read ms | hash ms | detile ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0s | 644 | 164 | 1000 | 266 | 127 | 191 |
| 1.0s | 426 | 247 | 772 | 317 | 153 | 238 |
| 2.7s | 112 | 16 | 109 | 34 | 13 | 31 |

Split: **read** (pool gather) ≈ **hash** (must-hash floor / first) ≈ **detile** (`Layout::runs` plan under GPU path). Texel CPU memcpy is not the steady bill once GPU blit is on.

### Quoted residual (mac-texture-path run **1024** quiet world)

| leg | sync_prepare | hold_sync | wall | note |
|---|---:|---:|---:|---|
| before hash-skip / blit-wait fold (**1013**) | 95.9 | 124.4 | 466.9 | CPU hash + CPU blit wait |
| after (**1024**) | **34.8** | **29.1** | **229.8** | GPU blit default; residual plan + must-hash + bookkeep |

## Classes landed

| # | Commit | Class | Gate |
|---|---|---|---|
| 1 | `a6e1d5c6` | `VICTORY_DETILE_RUN_CACHE` (default on): cache `Layout::runs` by layout fingerprint; honor `uploaded_mips` zero-fine skips when tiled bytes exist; count undetilable once per key without stalling | A `CACHE=0` vs B default — A died before steady world (see band) |

Not landed here (VOID / sibling / blocked):

- CPU levers in DIDNT-WORK.
- Packet off-title prepare (`VICTORY_PACKET_SPLIT` on `wt-g4`): worker prepare/encode exists; prove stuck at `draws≈11` (n world=0) — **BLOCKED** for this tip until packet sustains world.
- Compute detile writing the texture directly (drops linear gather buffer) — not required for correctness; blit path already GPU.

## World band (draws 3000–6000, wall &lt; 2000)

Score: `reports/score-host-detile.py <victory.log>`. TASKS band 3000–12000 is essentially the same on B (n=1034, wall med 279.4).

| | wall med | wall p90 | prep med | sync_prepare med | hold_sync med | TEXTURE_SYNC late detile | picture |
|---|---:|---:|---:|---:|---:|---|---|
| A CACHE=0 (`…/host-detile-cacheoff-20261201`, rc=70 ~6 min) | — (n=0; 2 world frames wall 3401 / 5163) | — | — | uncapped med **102.4** (n=2) | — | load windows tens–hundreds ms | exited early (GPU Timeout then audio-only) |
| B CACHE on (`…/host-detile-cacheon-20261201`, rc=124 timeout 780s) | **279.1** | **506.9** | **47.8** | **1.3** | **7.5** | late windows ≈0–33 ms / ≤41 MiB | **RENDERS** (`no_texture=0` every 64-frame counter; presents; headless) |

B: `world_band_n=1028`, `steady_bar_world_n_gt_250=PASS`, `not_detiled=1` (warn-once Unsupported; no stall).  
Overall title fps ~5.3; world wall-med fps ~3.6. GPU Timeout/Other present late but draws keep encoding.

### B wall composition (why detile cannot move wall)

| leg | med ms | share of wall med |
|---|---:|---:|
| wall | 279.1 | 100% |
| lock_held | 158.9 | **57%** |
| hold_submit | 79.5 | **28%** |
| prep | 47.8 | 17% |
| gpu | 31.3 | 11% |
| hold_sync | 7.5 | 3% |
| sync_prepare | **1.3** | **0.5%** |

Texture prepare/detile is already off the critical path for world median wall.

### Gate vs named baselines

| Metric | Baseline | B world | Verdict |
|---|---|---|---|
| `prep` | ARCH-30-v2 **134.3** | **47.8** (~2.8×) | **CONFIRMED** factor DOWN |
| `sync_prepare` / detile plan | mac-texture **1024** **34.8** | **1.3** (~27×) | **CONFIRMED** factor DOWN |
| wall med | **1024** **229.8** | **279.1** | **FLAT** (not DOWN; slightly worse) |
| wall p90 | (1024 quiet p90 not in that quote) | **506.9** | measured; no factor claim |
| A/B run-cache attribution | need paired world | A n=0 | **BLOCKED** — cannot credit `DETILE_RUN_CACHE` alone |
| Packet off TITLE | g4 design | — | **BLOCKED** (`draws≈11`) |

## Verdict

| Claim | Status |
|---|---|
| GPU blit detile already default-on; texel copy is not the remaining CPU bill | **CONFIRMED** |
| Residual TEXTURE_SYNC `detile` is largely `Layout::runs` plan (+ must-hash on first/dirty) | **CONFIRMED** (code + load windows + world sync_prepare collapse) |
| `prep` 134 ms is remirror/execute prep, not texture detile | **CONFIRMED** |
| World `sync_prepare` / plan cost down by a factor on B | **CONFIRMED** (1.3 vs 34.8) |
| World `prep` down by a factor vs ARCH 134 | **CONFIRMED** (47.8) |
| World wall med **and** p90 DOWN | **FLAT** for wall med vs 1024; p90 not shown down |
| Run-cache class is the cause of the factor | **BLOCKED** (A no world band; B = default stack) |
| Packet split moves prepare off TITLE record path | **ASSUMED** on `wt-g4`; **BLOCKED** world prove |
| Undetilable textures stall the frame | **CONFIRMED** they do not (stamp `last`, count, warn once; n=1) |
| Physical-heap buffer reuse cuts CPU prep/detile | **ASSUMED** FLAT for CPU (Metal object churn only) |
| Picture / textures correct (not black) | **CONFIRMED** for binding (`no_texture=0`); visual **ASSUMED** headless |

**Bottom line:** texel detile is already on the GPU. Remaining title-side texture bill is plan + rare must-hash; B world shows that bill collapsed (`sync_prepare` 1.3 = 0.5% of wall). Wall did not improve vs mac-texture quiet world (**FLAT**) — lock_held + hold_submit dominate. Next leverage is packet off-title (blocked on g4) or remirror/`prep` / lock — not another CPU detile lever.

## Offline gate (world-522, no game)

Harness: `T/opencode/offline-gate.sh` → `victory replay-host captures/world-522`.  
Binary: `target-detile-arm/aarch64-apple-darwin/release/victory` **arm64** sha16 `0796ab9d9251901d` (class `VICTORY_DETILE_RUN_CACHE`, tip `a6e1d5c6`).  
Not TITLE-held (plan cache on prepare) — replay can gate it. Capture census: `host=214.9` `prep=41.4` `hold_submit=91.0` `cb_count=51`.

| term | BEFORE `CACHE=0` (3 runs) | AFTER default (3 runs) | factor? |
|---|---|---|---|
| mirrors / remirror / table_scan | *(not emitted — census/submit stand-in)* | same | n/a |
| prep | 445.9 / 345.6 / 307.5 | 419.5 / 289.0 / 338.0 | **FLAT** (overlap / noise) |
| detile | *(not emitted)* | same | n/a |
| imports / import_wait | *(not emitted)* | same | n/a |
| host_ms | 446.0 / 345.7 / 307.5 | 419.5 / 289.0 / 338.0 | **FLAT** |
| submit_ms | 189.3 / 142.1 / 139.8 | 182.2 / 164.3 / 145.7 | **FLAT** |
| cbs | 51 MATCH | 51 MATCH | — |
| band / picture | host+submit **OUT_OF_BAND** (known dense legacy); no picture line | same | — |

Logs: `/tmp/offline-gate-detile-before{,2,3}.log`, `/tmp/offline-gate-detile-after{,2,3}.log`.

### Offline verdict

**FLAT** — no host term moved by a factor. Stand-ins do not exercise `Layout::runs` / GPU-detile plan, so the run-cache class is invisible here.

**Box this turn:** **no** (stopped on FLAT; no additional game).  
Prior world A/B in the section above was taken before this offline gate; offline protocol would have rejected another box run. That world band stays historical evidence only — it does not overturn the offline FLAT for attributing `DETILE_RUN_CACHE`.
