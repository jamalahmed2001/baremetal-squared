# HOST-DETILE — GPU detile / residual CPU plan

Branch: `perf/detile-packet` @ `a6e1d5c6`  
Binary: `target-detile-arm/aarch64-apple-darwin/release/victory` **arm64** sha16 `0796ab9d9251901d`  
DIDNT-WORK: `upstream/wt-consol2/reports/DIDNT-WORK.md` (OFFLOCK_PREP / TABLE_REUSE / LIST_FAST / upload arena / FLAT IC / TITLE yield / #457 / per-worker APPLY — not re-tried).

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

### Quoted residual (mac-texture-path run **1024** quiet world)

| leg | sync_prepare | hold_sync | wall | note |
|---|---:|---:|---:|---|
| before hash-skip / blit-wait fold (**1013**) | 95.9 | 124.4 | 466.9 | CPU hash + CPU blit wait |
| after (**1024**) | **34.8** | **29.1** | **229.8** | GPU blit default; residual plan + must-hash + bookkeep |

~110 MiB hash+layout/frame is the **pre–hash-skip / change-proportional** quote (ARCH-30 / `change-proportional.md`). After dirty skip, that MiB is no longer the steady-state default.

## Classes landed

| # | Commit | Class | Gate |
|---|---|---|---|
| 1 | `a6e1d5c6` | `VICTORY_DETILE_RUN_CACHE` (default on): cache `Layout::runs` by layout fingerprint; honor `uploaded_mips` zero-fine skips when tiled bytes exist; count undetilable once per key without stalling | world A/B `CACHE=0` vs default (queued) |

Not landed here (VOID / sibling / blocked):

- CPU levers in DIDNT-WORK.
- Packet off-title prepare (`VICTORY_PACKET_SPLIT` on `wt-g4`): worker prepare/encode exists; prove stuck at `draws≈11` (n world=0) — **BLOCKED** for this tip until packet sustains world.
- Compute detile writing the texture directly (drops linear gather buffer) — not required for correctness; blit path already GPU.

## World band (draws 3000–6000)

Queued under `game.lock` (after concurrent agents):

| run | dir | flags |
|---|---|---|
| A | `upstream/runs/host-detile-cacheoff-20261201` | `DETILE_RUN_CACHE=0`, `METAL_PHYSICAL_HEAPS=1`, `TRACE_FRAME_TIME=1`, `TRACE_TEXTURE_SYNC=1` |
| B | `upstream/runs/host-detile-cacheon-20261201` | cache default on, same traces |

Score with `reports/score-host-detile.py <victory.log>`.

**Status while lock waits:** band numbers **BLOCKED** until A/B finish. Fill table below when scored.

| | wall med | wall p90 | prep med | sync_prepare med | TEXTURE_SYNC detile ms | MiB/s window | picture |
|---|---:|---:|---:|---:|---:|---:|---|
| A CACHE=0 | — | — | — | — | — | — | — |
| B CACHE on | — | — | — | — | — | — | — |

## Verdict

| Claim | Status |
|---|---|
| GPU blit detile already default-on; texel copy is not the remaining CPU bill | **CONFIRMED** |
| Residual `sync_prepare` "detile" time is largely `Layout::runs` plan (+ must-hash floor) | **CONFIRMED** (code + mac-texture-path) |
| `prep` 134 ms is remirror/execute prep, not texture detile | **CONFIRMED** |
| Run-cache class cuts plan cost by a factor on world band | **BLOCKED** (A/B queued; fill when scored) |
| Packet split moves prepare off TITLE record path | **ASSUMED** design on `wt-g4`; **BLOCKED** world prove (`draws≈11`) |
| Undetilable textures stall the frame | **CONFIRMED** they do not (stamp `last`, count, warn once) |
| Physical-heap buffer reuse cuts CPU prep/detile | **ASSUMED** FLAT for CPU (Metal object churn only) |
