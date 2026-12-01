# GRAPHICS — make the picture show gameplay

Branch `perf/graphics-packet` @ tip below. Worktree `wt-gfx2`.
`DIDNT-WORK.md` was **not on disk**; bans taken from `LESSONS.md` + Status
(no TITLE yield, no 4-way dispatch IC re-run, no per-worker mirror APPLY,
no offline-artifact FPS claims, kill by PID only, `draws>=3000` for picture).

Binary after classes: arm64 `target-gfx-base/release/victory`
sha16 `663e6cd6d17bf761` (`file` = arm64). No push.

## 1. On-screen fault list (catalogue)

Sources: tip corpus sweep `rca/graphics-sweeps/baseline-tip.tsv`
(ok **4821** / refused **1320** of 6141), live world log
`runs/lsfix-bisect-locksplit-20261201-003129` (18 unique refusal lines at
world bind storm), and prior picture notes (`visuals-landed.md`,
`debug-graphics`).

| Fault (what the user sees) | Evidence | Class |
|---|---|---|
| Flat / beige / washed world | Geometry draws (`recorded` 4k–8k) with missing lighting/ambient; RT off | missing ambient stand-in (`ambient.rs` **absent** on tip); refused lighting computes |
| Blurry / wrong surfaces | Format / sampler / mip / UAV clear wrong | `#690` formats/samplers/mips **not** ancestor; `#587` uint clear was `v as f32` |
| Glimpses of recognisable geometry only | Shading passes dropped (`no_pipeline` / refused) | top refusals below |
| Missing effects / local light | Refused compute + barrier/order races | `#556` fills after order event; `#419` RENDER_BARRIERS closed upstream |
| Depth / shadow wrong | Twin / UAV clear bits | depth twins present; uint clear was wrong (`#587`) |

### Tip corpus refusal classes (largest first)

| n | reason |
|--:|---|
| 326 | a lane mask read as data |
| 282 | other-width scalar (lane mask holding lanes elsewhere) |
| 174 | lane-mask join: data, several edges |
| 143 | not written by a scalar ALU |
| 92 | register joining a lane mask and data |
| 87 | first half of an interpolation |
| 62 | lane-mask join: data, on the host's lanes |
| … | smaller (CB descriptor-as-data, view swizzle #407, root UAV, …) |

Live world (warm cache, 18 unique): other-width, host-lanes join, view
swizzle, root UAV, compressed integer export, dword outside descriptor.

### Picture gate status

**BLOCKED** — shared `game.lock` held by other agents (`wt-g4` then
`wt-g5`) for the whole session after triage. No new `draws>=3000`
screenshot on this tip yet. Catalogue above is from corpus + prior world
log counters. Baseline dump dir prepared:
`rca/graphics-baseline-20261201-180041/` (empty pending run).

## 2. Community PRs (read before writing)

| PR | State on BareMetal | On tip before this branch? | Action |
|---|---|---|---|
| **#556** fills before order event | CLOSED (#478) | **No** — signalled order event then encoded fills | **Ported** `33b652e3` |
| **#587** uint UAV clear bits | MERGED | **No** — `values.map(\|v\| v as f32)` | **Ported** `ab94ce3c` |
| **#678** ambient for active profile | MERGED | **N/A** — `ambient.rs` missing entirely | **BLOCKED** — needs ambient stack first |
| **#690** formats/samplers/mips/twins/UAV | MERGED | **No** | Next host class (large) |
| **#703** texture write / dirty rows | MERGED | **No** | Next host class |
| **#415** depth twins part 1 | CLOSED | DepthTwin already on tip | Skip / later planner parts |
| **#419** render barriers | CLOSED | Not present as `RENDER_BARRIERS` | Candidate after picture baseline |

Also harvested BareMetal `44400a0b` lighting mask fixes (not a numbered PR
in the list; same lighting family as the top refusal classes).

## 3. Classes fixed (one commit each)

| Commit | Class | Gate |
|---|---|---|
| `33b652e3` | `#556` refused-pass fills **before** queue order event | unit order rationale; picture **BLOCKED** (no exclusive run) |
| `ab94ce3c` | `#587` uint UAV clear preserves channel bits (f64 exact clear) | port + module tests in commit; picture **BLOCKED** |
| `e44b14cf` | lane-mask/data **pair XOR swap** → data stays a number | unit `a_pair_swap_of_a_mask_and_data_gives_the_data_back_as_a_number` **ok** |
| `782522b0` | wave64 **bitreplicate EXEC** → mask number (not other-width) | unit `a_replicated_constant_exec_guards_by_its_constant_in_lockstep` **ok** |

### Corpus after shader classes (`baseline-tip.tsv` → `after-mask-classes.tsv`)

| | before | after |
|---|---:|---:|
| ok | 4821 | **4838** |
| refused | 1320 | 1303 |
| Newly translated | — | **17** (all compute; were other-width) |
| REGRESSIONS | — | **0** |
| Other reason now | — | 13 |

Top class deltas: lane-mask-as-data 326→317; other-width 282→267 (17 fully
translated off other-width; some former as-data advanced to the next wall).

## 4. Frame cost

**BLOCKED** — no same-tree A/B wall/gpu with `draws>=3000` while lock busy.
Expectation (ASSUMED): `#556`/`#587` are correctness-only on the default
path (no extra work when nothing refused / zero clears); shader classes
add translated draws/dispatches that should not raise wall if GPU-bound
the same way `visuals-landed` recovered ~11 draws/frame cheaply.

## 5. Verdicts

- **CONFIRMED** — tip corpus 4821 ok / 1320 refused; top class was lane-mask
  as data (326) and other-width (282).
- **CONFIRMED** — `#556` order bug present; fixed.
- **CONFIRMED** — `#587` uint clear cast bug present; fixed.
- **CONFIRMED** — two lighting refusal subclasses unit-green
  (XOR swap + bitreplicate).
- **ASSUMED** — those two subclasses move world lighting/compute back on
  screen once pipelines bind (BareMetal lighting family +95 on a 333 set).
- **BLOCKED** — picture screenshots at `draws>=3000`, refusal-count delta
  from a live run, and frame-cost A/B (game.lock).
- **BLOCKED** — `#678` ambient (module absent); `#690`/`#703` not started.

## What's next

1. Exclusive catalogue run: `VICTORY_FRAME_DUMP=f2800`, keys comma-list full
   duration, record sha16, compare refusals vs baseline.
2. Corpus compare `baseline-tip.tsv` → `after-mask-classes.tsv`.
3. Port `#690` formats (highest remaining host correctness for washed/wrong
   surfaces) or land ambient (`#678`) if picture still beige after shaders.
