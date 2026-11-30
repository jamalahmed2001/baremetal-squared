# Track B → 30 fps: host budget, then cut

Date: 2026-11-30  
Branch: `perf/trackB-30`  
Base: `fix/intro-draw-queue` @ `fae31e03`  
Checkout: `wt-trackb`  
Device: Apple M3 Max  

**Bar:** host ≤ 33 ms/frame, counters unchanged, present pixel-identical. Never claim 30 without the band.  
**Mandatory:** `VICTORY_PASSES_PER_BUFFER=8`. Shared lock `…/gta6-as-compat/game.lock`.

## Step 1 — complete per-frame host budget (CONFIRMED)

Source: run **4008** (`next-004008.log`, introfix tip, arm64, STEADY world band
`draws` 3000–6000, `wall` < 2000, **n=498**). No new game run for the arithmetic — the
meters were already on the log; the missing piece was the **exclusive** identity.

### Why `execute + gpu` does not explain `wall`

| Wrong model | 4008 med | Gap |
|---|---:|---:|
| `execute + gpu` | 88.8 + 27.0 = 115.8 | **wall − that ≈ 89** “unexplained” |
| `guest_host` as a second pile | 112.0 | looks like another 112 ms |

**CONFIRMED category errors:**

1. `gpu` **overlaps** CPU — do not add it into `wall`. `wall ≈ gpu_span` (205.2 ≈ 204.9);
   `gpu + gpu_idle ≈ gpu_span` (27.0 + 175.8).
2. `guest_host` **⊆ `lock_held`** (112.0 of 114.5) — TITLE holds on the guest thread, not a
   second exclusive term. Non-guest TITLE (timer etc.) is only ~1.7 ms.
3. `execute` / `prep` / `device_mirror` / `remirror` **nest** under holds or sit offlock;
   summing them with `wall` double-counts.

### Exclusive identity (parts add to `wall`)

Per frame (and on the band median within ~2 ms of sum-of-medians noise):

```
wall = guest_max + Σ hold_* + residual
residual = wall − guest_max − lock_held
lock_held = Σ hold_*     (hold kinds are mutually exclusive on TITLE)
```

| Exclusive part | 4008 med (ms) | What |
|---|---:|---|
| **wall** | **205.2** | present→present |
| guest_max | 1.0 | hottest pure guest (ex-TITLE, ex-import) |
| hold_submit | 64.6 | `ExecuteCommandLists` / pump under TITLE |
| hold_fence | 25.6 | queue/fence signal·wait under TITLE |
| hold_mirror | 9.2 | Create*/CopyDescriptors apply under TITLE |
| hold_list | 8.5 | list recording that still needs TITLE |
| hold_sync | 6.5 | texture sync bookkeep / apply under TITLE |
| hold_timer | 1.7 | timer refresh under TITLE |
| hold_resource / hold_other | ~0 | — |
| **residual** | **88.3** | wall outside guest_max + lock_held |
| **sum** | **≈205** | closes |

`hold_*` sum equals `lock_held` per frame (median delta 0.0 on n=498).

### Residual named (closes the old “116 ms” hole)

On **4008**, `device_mirror` still nested TITLE wait/apply inside the timer (flush ran under
the Create*View `DeviceMirror` scope). Estimated offlock as `device_mirror − hold_mirror`:

| Residual piece | 4008 med (ms) |
|---|---:|
| offlock_mirror (`device_mirror − hold_mirror`) | **69.8** |
| sync_prepare | **14.5** |
| residual_named | **84.3** |
| residual_other (slop / waits / snap noise) | **~4** |
| residual | **88.3** |

**ASSUMED (pre-split):** that 69.8 mixes **plan CPU + TITLE wait-to-apply**. A flush that
blocks on `HoldSubmit` would inflate `device_mirror` without being offlock CPU.

**Instrumentation fix (this branch):** `device_mirror` times **offlock `mirror_plan` only**;
TITLE wait stays on `lock_wait`, apply on `hold_mirror`. Re-measure before cutting “parallel
plan” — if plan-only `device_mirror` collapses and `residual_other` rises, the top term is
**waiter blocked on hold_submit**, not plan CPU.

So the old “unexplained” band after `execute+gpu` is residual = offlock host work and/or
TITLE wait on the critical path — not a missing third subsystem.

### Nested counters (do **not** add into wall)

| Nested | 4008 med | Sits inside |
|---|---:|---|
| execute / pump | 88.8 / 89.7 | mostly hold_submit (+ fence/timer pump executes) |
| device_mirror | 79.1 | offlock_mirror + hold_mirror |
| prep | 35.7 | execute |
| remirror | 14.3 | prep |
| follow | 13.1 | execute |
| backend | 11.5 | execute |
| gpu | 27.0 | overlaps; idle 175.8 of span |

### By TITLE take site (top of `frame lock takes:` / `waits:`)

| Site (4008 lines) | Role | hold med | wait med | n med |
|---|---|---:|---:|---:|
| `glue.rs:1009` class | HoldFence (queue/fence path) | **25.7** | 0.7 | 17 |
| `glue.rs:928` class | HoldSubmit (`submit` / pump) | **37.7** | 0 | 21 |
| `glue.rs:5397` | `wait_value` → `with_list` | 0.8 | **23.3** | 205 |
| `timer refresh:0` | host timer | 2.0 | 0 | 21 |

Wait sum (`lock_wait` med **228**) is multi-thread and **must not** be added into wall.

### By thread

| Thread class | 4008 med | Note |
|---|---:|---|
| guest TITLE (`guest_host`) | 112.0 | ≈ lock_held |
| non-guest TITLE | ~1.7 | timer / etc. |
| pure guest (`guest_max`) | 1.0 | not the floor |
| import_max | **205.2** (= wall) | some thread has an outermost import open all interval (wait-class); does not by itself name the residual CPU |

### Top three exclusive terms (4008, pre-split meter)

1. **offlock_mirror ≈ 70 ms** — may include TITLE wait (see ASSUMED above)  
2. **hold_submit ≈ 65 ms** — execute / prep / follow / backend under TITLE  
3. **hold_fence ≈ 26 ms** — fence/queue path under TITLE  

(Runner-up: **sync_prepare ≈ 15 ms**.)

### Instrumentation

- `frame budget:` exclusive partition + `top=a,b,c` (`frame_budget_parts_sum_to_wall`).
- `device_mirror` = offlock plan only (no TITLE wait nested).

Pasted identity check (4008 band script):

```
wall             med=   205.2 n=498
lock_held        med=   114.5
guest_max        med=     1.0
residual         med=    88.3
hold_submit      med=    64.6
hold_fence       med=    25.6
hold_mirror      med=     9.2
device_mirror    med=    79.1
offlock_mirror   med=    69.8
sync_prepare     med=    14.5
residual_named   med≈    84.3
gpu / gpu_idle   med= 27.0 / 175.8
gpu_span         med=   204.9
guest_host       med=   112.0
execute          med=    88.8
hold_sum − lock_held med= 0.0
```

## Step 2 — attack top terms

**BLOCKED** on a quiet re-measure with plan-only `device_mirror` (game.lock busy / load ≫ 20
at write time). Decision gate after that band:

| If plan-only `device_mirror` … | Then attack |
|---|---|
| stays ≫ 30 ms | parallelise `mirror_plan` (prior art lock-shard / arm-parallel); offline first |
| collapses, residual stays ~88 | TITLE wait / **hold_submit** — cut execute prep under TITLE |
| collapses with residual | re-rank from new `frame budget: top=` |

Do not parallelise plan until the split meter names plan CPU as the top term.

## Band before any cut (STEADY 4008)

| wall | host (`execute`) | lock_held | gpu | device_mirror | prep | remirror | host vs 33 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 205.2 | 88.8 | 114.5 | 27.0 | 79.1 | 35.7 | 14.3 | **2.7×** |

`wall/max(execute,gpu) = 2.31` (additive frame). **30 fps not claimed.**

## Status

| Item | State |
|---|---|
| Step-1 exclusive budget (sums to wall) | **CONFIRMED** on 4008 |
| Top 3 named | **CONFIRMED** offlock_mirror, hold_submit, hold_fence |
| `guest_host` second pile | **CONFIRMED no** — overlaps lock_held |
| Step-2 cuts | **pending** |
| 30 fps | **not claimed** |
