# GPU clock span: inter-pump gaps are title-bound prep

Date: 2026-11-29  
Branch: `perf/gpu-clock-span` @ `perf/wall` tip `5af3a6ca` (prep-ahead-2 already merged via `6ac32141`)  
Device: Apple M3 Max

## Quoted baselines (not re-measured)

| source | wall | host | gpu | idle_frac | notes |
|---|---:|---:|---:|---:|---|
| **1040** last (prep-ahead lead+burst) | **312.5** | — | **226.2** | **0.28** | cbs 55, burst_cbs 21, dep_stall 0.3 |
| **1030** | **268** | **158** | **100** | — | quote |
| **gpu-33** probe | — | — | **~33** clock-held | — | warm tax × wave 1.27 |

## 1. Mechanism — CONFIRMED (run 1040 TRACE)

World filter `draws≥1500`, `wall<2000`, **last half** n=186 (`runs/1040/victory.log`):

| meter | med | meaning |
|---|---:|---|
| `gpu_idle` / `gpu_span` | 88.5 / 308.9 | **idle_frac 0.28** |
| `gpu_idle_gaps` | **44** | → **~2.0 ms/gap** (88.5/44) |
| `dep_stall` | **0.30** | title wait floor (~0.3% of idle) |
| `hold_submit` ≈ `pump` ≈ `execute` | **81** / 81 / 80 | TITLE hold around `host.execute` |
| `prep` (inside execute) | **46.4** | remirror+args under TITLE |
| `remirror` | **28.5** | descriptor table walk/mirror |
| `follow` | **12.8** | `follow_title_pages` |
| `backend` | **13.6** | Metal encode+commit |
| `hold_sync` | **18.6** | already build-under / do-after |
| `sync_prepare` | **66.0** | **already offlock** (texture prepare) |
| `feed_gap` | ≈ wall | sum of wall between commits (includes busy prep, not idle alone) |

**Where the ~2 ms/gap is produced**

| class | share | file / function |
|---|---|---|
| Host prep between commits | **~99.7%** of residual idle | `crates/victory-gpu/src/native/host.rs` → `NativeHost::execute` (`follow_title_pages` + `prep` / `remirror_tables`) called from `Title::pump` / `pump_held` under `glue::submit` **`HoldSubmit`** (`crates/victory-gpu/src/native/glue.rs`) |
| Title dependency | **~0.3%** | `Title::pump_budget` `DepStall` when held work cannot promote |

`feed_gap` names the host wall between `MTLCommandBuffer::commit` calls (`victory-metal` `Gfx::commit`). After lead+burst, in-pump commit clustering improved idle_frac 0.65→0.28; the remaining gaps are the **prep of the next piece under TITLE** before the next real commit (inter-pump / inter-piece), not `dep_stall`.

## 2. Can that prep leave TITLE? — NEGATIVE (title-bound)

Existing offlock pattern (`sync_jobs` → `textures::prepare` → `sync_apply_bookkeep` + `PendingUploads::run_offlock` with `BLOCK_TITLE_PUMP`; `resources_named` → `keep_named_keys`) applies to **guest-read-only** work that builds owned buffers, then a short TITLE apply.

`NativeHost::execute` prep is not that class:

- `follow_title_pages` mutates heap title-view stamps and may remirror views.
- `remirror_tables` / `prep` write host heap entries and residency.
- Concurrent `with_list` / `HoldMirror` also mutate the same `NativeHost` under TITLE.

`BLOCK_TITLE_PUMP` only skips `Title::pump`; it does **not** stop recording threads from taking TITLE and racing those maps. Extending exclusion to all TITLE takes would be a **new** synchronisation scheme (forbidden here). The lock-holds cut already named this invariant: execute follow+prep+encode stays under TITLE (`reports/lock-holds.md`, HoldSubmit).

Guest-read work on this path is already outside TITLE (`sync_prepare` 66, probe reads, `resources_named`). The residual 46 ms `prep` + 13 ms `follow` under `hold_submit` is the title-bound core.

## 3. Change

No behavioural change. Prep-ahead lead+burst (`9ce01187`) remains the landed feed fix. This report only names the remaining floor.

## 4. Bar vs negative

| claim | status |
|---|---|
| Residual idle is host `feed_gap` / execute prep, not `dep_stall` | **CONFIRMED** (1040: dep_stall 0.3 vs idle 88.5; gaps≈44×~2 ms) |
| `idle_frac`→0 with `gpu`→~33 and `wall`↓ by moving prep offlock | **BLOCKED** — prep is title-bound; offlock pattern does not cover `NativeHost` mutation |
| Pixel / counts | unchanged (no code path change); offline present **320/320** cited from prep-ahead |

## Final line

**CONFIRMED** inter-pump gap site: `hold_submit`/`Title::pump` → `NativeHost::execute` prep (`host.rs`), ~2 ms × ~44 gaps; `dep_stall` negligible; 1040 idle_frac **0.28**, gpu **226**, wall **312**.  
**ASSUMED** clock-held live gpu still ~33 once a future host redesign can prep without TITLE (gpu-33 probe).  
**BLOCKED** offlock move — gaps are **title-bound** (NativeHost follow/remirror/prep must exclude concurrent mirror/record); existing `BLOCK_TITLE_PUMP` / sync offlock pattern cannot hold that invariant without a new scheme.
