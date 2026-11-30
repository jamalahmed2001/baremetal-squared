# Upstream harvest: `origin/main` → `perf/wall` (`victory-shader` + wait-path)

Date: 2026-11-29  
Branch: `harvest/upstream-shader` @ `5af3a6ca` (`perf/wall`)  
Upstream tip: `origin/main` @ `26817285`  
Offline. No game. No push.

## Verdict

**Nothing left to port in `victory-shader`.** The 9,655-line delta is already an ancestor of this tip; remaining tip↔upstream diffs are arm64 *extensions* (we have more), not missing translator fixes. Wait-path (`WaitOnAddress` / `WakeByAddress*`, wait-all / timer rearm) is already on this tip — do not redo.

| | |
|---|---|
| Ports made this harvest | **0** (no applicable class) |
| Corpus bar | tip baseline: **3740 ok / 388 refused / 0 regressions** (self-compare) |

## How the 9,655 was measured

```
git merge-base harvest/upstream-fixes origin/main   # 2a3b03d1
git diff --stat 2a3b03d1 origin/main -- crates/victory-hle crates/victory-shader
# → 51 files, 9655 insertions, 637 deletions
```

At `perf/wall` @ `5af3a6ca`, `origin/main` is a **strict ancestor** (`git rev-list HEAD..origin/main` = 0). Every commit in that range is reachable from HEAD. The tip then *extends* many of those files (paired waves, console CF, communicating halves, mesh fit, etc.).

## Corpus proof (no ports → tip health)

Corpus: `dumps/first-binds-corpus` (outside repo), 4128 shaders.  
Sweep: `dumps/upstream-harvest-sweeps/tip-5af3a6ca.tsv` (outside repo).

```
cargo run --release -p victory-shader --example sweep -- <corpus> -j 4
# sweep: 4128 shaders: ok 3740 refused 388
tools/corpus/compare.sh tip.tsv tip.tsv
# newly translated: 0; output changed: 0; REGRESSIONS: 0
```

Top refusal classes (counts only; no game bytes):

| n | reason (truncated) |
|--:|---|
| 168 | buffer dword 1 read as data |
| 62 | lane-mask join of untracked mask (several edges) |
| 34 | lane mask other-width scalar |
| 34 | lane-mask join on host lanes |
| 13 | view address field table gives as 0 |

Sample refused hashes: `01153ad1fc5776e9`, `0195750ff6e22997`, `01c88b39e89ecf52`, `02824924f51520f7`.

## Commit buckets in `2a3b03d1..origin/main` (174 commits touching hle\|shader)

| n | bucket | action |
|--:|---|---|
| 43 | translator fix | already absorbed |
| 29 | pure test/doc | already absorbed (identical or extended) |
| 9 | HLE | absorbed; tip then arm64-diverged |
| 2 | wait-path | already ours — skip |
| 69 | merge glue | n/a |
| 22 | other (gfx/hle/tools mixed) | absorbed |

Wait-path commits (skip):

- `14ec9b75` `hle(host_posix): implement WaitOnAddress and WakeByAddress*`
- `313c3fab` `hle(posix): fix wait-all rollbacks, waitable timer rearms, and work cancellation`

## File triage (51 files)

Class key: **(a)** pure test/doc → cheap · **(b)** real translator fix → port · **(c)** already ours / superseded / not applicable.

| file | mb→origin | tip vs origin | class | note |
|---|---:|---|---|---|
| `victory-shader/Cargo.toml` | +5 | identical | (c) already ours | |
| `victory-shader/build.rs` | +13/−9 | identical | (c) already ours | |
| `victory-shader/lock.rs` | +76 | identical | (c) already ours | |
| `victory-shader/examples/guess.rs` | +1 | identical | (c) already ours | |
| `victory-shader/examples/disasm.rs` | +18/−5 | we ahead | (c) superseded | |
| `victory-shader/examples/sweep.rs` | +309 | we ahead | (c) superseded | corpus tool already here |
| `victory-shader/src/dxbc.rs` | +65 | identical | (c) already ours | |
| `victory-shader/src/dxil.rs` | +108 | identical | (c) already ours | |
| `victory-shader/src/lib.rs` | +9/−1 | identical | (c) already ours | |
| `victory-shader/src/io.rs` | +45 | identical | (c) already ours | resource/io raise |
| `victory-shader/src/ir_tests.rs` | +120 | identical | (a)/(c) | tests identical |
| `victory-shader/src/lock_tests.rs` | +91 | identical | (a)/(c) | tests identical |
| `victory-shader/src/range_tests.rs` | +146 | identical | (a)/(c) | tests identical |
| `victory-shader/src/gfx10/fields.rs` | +7/−6 | identical | (c) already ours | |
| `victory-shader/src/gfx10/fields_tests.rs` | +575 | identical | (a)/(c) | tests identical |
| `victory-shader/src/gfx10/mod.rs` | +139 | identical | (c) already ours | |
| `victory-shader/src/gfx10/opcodes.rs` | +10/−2 | identical | (c) already ours | |
| `victory-shader/src/resource.rs` | +246/−19 | we +189 | (c) superseded | tip keeps cancel_xor / fold_scalar*; upstream is shorter match |
| `victory-shader/src/structure.rs` | +90/−14 | we +34 | (c) superseded | tip has `structure_console` / console CF |
| `victory-shader/src/native.rs` | +53 | we +523 | (c) superseded | tip grew native path + tests |
| `victory-shader/src/emit/bitcode.rs` | +53 | we +113 | (c) superseded | |
| `victory-shader/src/emit/container.rs` | +105 | identical | (c) already ours | |
| `victory-shader/src/emit/container_tests.rs` | +121 | identical | (a)/(c) | |
| `victory-shader/src/emit/export_tests.rs` | +367 | we ahead | (c) superseded | |
| `victory-shader/src/emit/graphics.rs` | +379/−16 | identical | (c) already ours | |
| `victory-shader/src/emit/lockstep_tests.rs` | +104 | identical | (a)/(c) | |
| `victory-shader/src/emit/lower.rs` | +1808/−241 | we +1551 | (c) superseded | tip: paired / console_cf / keep / mesh_fit; upstream-only hunks are the *older* `Lower::new` shape |
| `victory-shader/src/emit/lower/halves.rs` | +46 | we +203 | (c) superseded | tip: communicating / synchronized / console_cf exchanges |
| `victory-shader/src/emit/lower/rect.rs` | +356 | tiny diverge | (c) absorbed | |
| `victory-shader/src/emit/mod.rs` | +141/−12 | we +258 | (c) superseded | tip: `emit_kept`, paired fallback, mesh fit |
| `victory-shader/src/emit/shader.rs` | +10 | we ahead | (c) superseded | tip: `host_threads` |
| `victory-shader/src/emit/wave.rs` | +426/−50 | we ahead | (c) superseded | |
| `victory-shader/src/emit/gfx_refusal_tests.rs` | +446/−4 | we +460 | (c) superseded | tip asserts console_flow / if-conversion; upstream expects older refusals |
| `victory-shader/src/emit/mask_tests.rs` | +557 | we ahead | (c) superseded | |
| `victory-shader/src/emit/memory_tests.rs` | +6 | we ahead | (c) superseded | |
| `victory-shader/src/emit/sample_tests.rs` | +30/−3 | we ahead | (c) superseded | |
| `victory-shader/src/emit/semantics_tests.rs` | +15/−4 | we ahead | (c) superseded | |
| `victory-shader/src/emit/wave32_tests.rs` | +137 | tip expects console_flow | (c) superseded | upstream still expects refuse-on-divergent-exchange |

### `victory-hle` (same 9655 window)

| file | tip vs origin | class | note |
|---|---|---|---|
| `host_posix/coreaudio.rs` | identical | (c) already ours | |
| `modules/read_cache.rs` | identical | (c) already ours | |
| `host_posix/sync.rs` | WaitOnAddress present; 1-line lookup style differ | (c) wait-path already ours | `fn_addr!` vs cast — keep ours |
| `host_posix.rs` / `system.rs` / `ucrt.rs` | arm64-diverged | (c) absorbed then diverged | not translator |
| `modules/dsp.rs` | tiny | (c) absorbed | |
| `modules/d3d12x.rs` | tiny | (c) absorbed | |
| `modules/dstorage.rs` | tip diverged | (c) absorbed; optional leftover | tip lacks a few `out.is_null()` / `TRACE_DSTORAGE_FILES` / `checked_add` hunks still on origin; tip *keeps* worker cap + soft poll sleep. **Not wait-path. Out of translator harvest.** |
| `modules/xmem*.rs` | tip much larger | (c) superseded by arm64 xmem | deferred-commit etc. already ancestral |

## What was *not* done (and why)

- No cherry-picks of translator commits: all 43 are ancestors; tip semantics are a strict extension.
- No re-application of upstream test expectations that refuse what tip now lowers via console flow / lockstep.
- No WaitOnAddress redo (`14ec9b75` ancestor; symbols + tests live in `host_posix/sync.rs`).
- No dstorage null-guard micro-port in this harvest (HLE leftover; separate from shader corpus bar).

## CONFIRMED / ASSUMED / BLOCKED

**CONFIRMED**

- `origin/main` (`26817285`) is an ancestor of `perf/wall` (`5af3a6ca`).
- `2a3b03d1..origin/main` over hle\|shader = 51 files / +9655 / −637.
- Tip blobs for the named resource/gfx10/test files are identical to origin or strictly ahead.
- WaitOnAddress / WakeByAddress* present and tested on tip.
- Corpus tip sweep: 4128 / ok 3740 / refused 388 / self-compare regressions 0.

**ASSUMED**

- Arm64 tip extensions that diverge from origin (paired waves, console CF, communicating halves) remain the intended Mac line; reverting toward origin would be a regression for this tree.
- Sibling `harvest/upstream-wait-path` worktree covers any deeper wait-path write-up; this report only confirms skip.

**BLOCKED**

- None for this offline harvest. (Optional follow-up: decide whether to re-add dstorage `out.is_null` / overflow / `VICTORY_TRACE_DSTORAGE_FILES` without undoing tip worker policy.)
