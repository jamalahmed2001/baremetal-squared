# CONVERGE — BareMetalVI ↔ integ/v3 port map

Date: 2026-11-30  
Ours: `upstream/wt-converge` @ `integ/v3` (`c52a1174`) branch tip also checked out as `perf/converge`  
Theirs: `refs/baremetal` @ `f0657bb4` (local); GitHub `baremetal/main` is one merge ahead (`935f6b30`, ancestor-includes local tip)  
Method: feature presence + commit evidence. Git histories are **unrelated at SHA level** (same early messages, different hashes after the BareMetal rename rewrite) — there is **no merge-base**. Ports are cherry-pick / hand-apply with the rename, not a rebase.

Verdict legend: **CONFIRMED** (present one side, absent the other, with commit/file evidence) · **ASSUMED** (exists on a sibling branch of ours, not on `integ/v3` tip) · **BLOCKED** (cannot verify further without a shared object graph or a live prove)

---

## Base decision

**Canonical base: BareMetalVI (`https://github.com/BareMetalVI/BareMetalVI`, GPL-3.0, public, active).**

One-line reason: it is the public GPL-3.0 trunk with ongoing merges (incl. from `LakshanSivakumar`), while our tree is a private diverged sibling piled with local perf experiments.

Convergence direction: **port our unique work into BareMetalVI**, then retire the victory-named tip as a source of patches — not the other way around.

### Rename cost (CONFIRMED)

| Item | Evidence |
|---|---|
| Project rename commit | `3066ed4d` *Rename the project to baremetal* (2026-11-28) |
| Scale | **463 files**, ~3355 / 3336 lines (mostly `R` renames) |
| Crates / app | `victory-*` → `baremetal-*`, `apps/victory` → `apps/baremetal` |
| Env / docs | `VICTORY_*` → `BAREMETAL_*`; `.victory-root` → `.baremetal-root`; `victory.example.toml` → `baremetal.example.toml` |
| Every port either way | Must rename symbols, Cargo package names, switch stems, and doc prefixes in the same patch |

---

## 1. Ours → BareMetalVI (ordered carry list)

Things **we have and `refs/baremetal` lacks**. Order is apply order on top of BareMetalVI (rename `victory`→`baremetal` / `VICTORY_`→`BAREMETAL_` as you go).

| # | Item | Status | Tip commits (ours) | Size (approx) | Files to carry |
|---|---|---|---|---|---|
| 1 | Offline host harness: `host_replay`, `victory replay-host`, `VICTORY_RECORD` census/remirror | **CONFIRMED** | `c521888e3` *gpu: offline host-cost record + replay* | 13 files, **+1683 / −14** | `crates/victory-gpu/src/native/host_replay.rs` (new), `host_replay_remirror.rs` (new), `bin/victory-host-replay.rs` (new); edits: `host.rs`, `frame_trace.rs`, `glue.rs`, `descriptors.rs`, `textures.rs`, `change_proportional.rs`, `mod.rs`; `apps/victory/src/main.rs` (`replay-host`); metal `frame_replay.rs`, `frame_time.rs` |
| 2 | Submit-structure census on the same harness | **ASSUMED** | `aea18523` *gpu: record/replay submit structure for offline hold_submit* — on `perf/offline-submits`, **not** an ancestor of `integ/v3` | 6 files, **+553 / −19** | `frame_trace.rs`, `host_replay.rs`, `host.rs`, `glue.rs`, `frame_time.rs`, `reports/offline-submits.md` |
| 3 | `VICTORY_SLOT_GROUP` | **CONFIRMED** | `49caf3b50` *remirror each heap's table spans once per submit* | 6 files, **+415 / −182** | `slot_group.rs` (new); `glue.rs`, `host.rs`, `mirror_tests.rs`, `mod.rs`; `docs/native-host.md` |
| 4 | `VICTORY_PERSISTENT_DESC` (dirty-range remirror) | **CONFIRMED** | Core: `e8771ab4c` *remirror only dirty descriptor ranges under VICTORY_PERSISTENT_DESC* (builds on `change_proportional` / `table_clean` already on tip) | 4 files, **+296 / −78** | `change_proportional.rs`, `table_clean.rs`, `host.rs`, `glue.rs` |
| 5 | `VICTORY_PASS_GROUP` (one CB per submission) | **ASSUMED** | `7356455e4` on `arch/host-model` — **`pass_group.rs` not in `integ/v3`** | 9 files, **+276 / −52** | `crates/victory-metal/src/pass_group.rs` (new); `metal.rs`, `lib.rs`; small defaults in `offlock_prep.rs` / `change_proportional.rs` / `host_replay.rs`; `reports/arch-host-model.md` |
| 6 | Crash fail-closed (`device_failed`) | **CONFIRMED** | `350393733` *fail closed after non-timeout command-buffer errors*; follow-up `ccf5ec6a8` *isolate device_failed latch from parallel heap tests* | 4 + 1 files, ~**+111 / −11** | `crates/victory-metal/src/gfx.rs` (`device_failed`, `note_command_buffer_failed`); `lib.rs` re-export; gate in `victory-gpu/.../host.rs`; `docs/native-host.md`. **Absent** from BM (`rg device_failed` → empty). |
| 7 | Freeze fix: hide presents only when miniaturised | **CONFIRMED** | `b281bcbba` *hide presents only when miniaturised* | 4 files, **+137 / −7** | `apps/victory/src/window.rs` (`presents_hidden` — occlusion ignored); `victory-metal/src/present.rs` mid-acquire drain test; `docs/metal-backend.md`; `reports/present-hidden.md`. BM still does `minimized \|\| occlusion & 2 == 0` (`apps/baremetal/src/window.rs:812`). |
| 8 | Bench settled-world hooks (`VICTORY_BENCH_*`) | **CONFIRMED** | `303771343` *VICTORY_BENCH_* settled world-frame measure and exit* | 7 files, **+1116 / −2** | `crates/victory-gpu/src/bench.rs` (new) — `world_frame()`, warm-up / loading-run latch, JSON out, exit; hooks in `native/glue.rs` + `queue.rs`; `lib.rs` / Cargo |

### Ours→theirs size rollup

| Scope | Files (unique paths, rough) | Lines |
|---|---|---|
| On `integ/v3` tip only (#1,3,4,6,7,8) | ~35 | ~**+3.7k / −0.3k** |
| Plus sibling branches (#2, #5) | +~15 | ~**+0.8k** |
| **Total if both siblings included** | ~50 | ~**+4.5k** |

**CONFIRMED:** BM has no `host_replay.rs`, no `slot_group.rs`, no `bench.rs`, no `device_failed`, and still uses occlusion-based hide.  
**ASSUMED:** #2 and #5 must be pulled from their branch tips (`perf/offline-submits`, `arch/host-model`), not from `integ/v3` alone.  
**BLOCKED:** no shared merge-base — expect conflict density around `host.rs` / `glue.rs` / `gfx.rs` when stacking onto BM tip; not measured here.

---

## 2. Theirs → ours (ordered port list)

Things **BareMetalVI has and `integ/v3` lacks**. If BareMetalVI is the base, these **stay for free**; the list is what we would otherwise hand-port onto victory, and what we must not drop when carrying our patches onto BM.

| # | Item | Status | Tip commits (BM) | Size (approx) | Files |
|---|---|---|---|---|---|
| 1 | Concurrent compute + barrier waves (`BAREMETAL_CONCURRENT_COMPUTE`, batch gates, fence-on-barrier) | **CONFIRMED** | `c64b5a80b` *run compute passes concurrently with barrier-wave indirect gating* (#129) | 15 files, **+755 / −123** | `baremetal-metal/src/gfx.rs`, `pass_timing.rs`; `baremetal-gpu` `list.rs` / `native/{list,host,glue}.rs`; backend resources; docs `native-host-2.md`, `metal-backend.md`; tests |
| 2 | `BAREMETAL_COMPUTE_BUFFER_BARRIERS` default-on (#526) | **CONFIRMED** | `237124ff` (also `4a68b630` duplicate on history) | 2 files, **+2 / −2** | `gfx.rs` default; `docs/native-host-2.md`. **No** `COMPUTE_BUFFER_BARRIERS` / `MTLDispatchType::Concurrent` path on our metal encode. |
| 3 | Table-indexed texture prep (`BAREMETAL_TABLE_TEXTURE_INDICES`) | **CONFIRMED** | `34754a79` *Prepare table-indexed textures before draw submission*; `ced65591` *…by default* | 8 + 3 files, **+387/−41** then **+321/−5** | `textures/bake.rs` (BM 1038 lines vs our 170), `textures.rs` (`TABLE_TEXTURE_INDICES = 64` in `DEFAULT_ON`), `list.rs` / tests, `switches/list.rs`, `docs/switches.md`. We already have `VICTORY_BAKE_SOURCES` only. |
| 4 | Interior ambient lighting (`BAREMETAL_AMBIENT_*`, #544) | **CONFIRMED** | `9901a8a5` *port Metal ambient lighting for RT-off interiors*; `d890c75a` *ambient light on by default while the BVH builder is off* | 27 files **+1843/−4**, then 2 files **+45/−7** | `baremetal-metal/src/gfx/ambient.rs`, `ambient_shader.rs`; `baremetal-gpu/src/native/ambient.rs` + glue/host/list hooks; full `docs/switches/BAREMETAL_AMBIENT*.md`. Ours only mentions `VICTORY_AMBIENT` inside `ray_skip.rs` commentary — **no** `gfx/ambient.rs`. |
| 5 | Descriptor relays (`BAREMETAL_PROVE_DESCRIPTOR_RELAYS`) | **CONFIRMED** | `d43d7e3d` *Prove descriptor dwords dead through lockstep jump blocks*; `217bcdd9` *prove descriptor relays by default* | 5 files **+78/−14**, then 2 files **+2/−2** | `baremetal-shader/src/emit/lower.rs`, `emit/mod.rs`; `switches/list.rs`; `docs/switches/BAREMETAL_PROVE_DESCRIPTOR_RELAYS.md` |

### Other BM switches with **no** victory stem match (CONFIRMED count)

From env-stem diff (`VICTORY_*` vs `BAREMETAL_*` across docs/crates/apps/tools):

- **~100** BM-only stems; **~70** after dropping pure `TRACE_`/`DUMP_`/`DEBUG_` noise.
- Named above are the user-called set. Additional **kill / experimental** stems we lack that are worth tracking in a later harvest (not expanded to commits here):  
  `COMPUTE_BATCH_GATES`, `FENCE_ON_BARRIER`, `BARRIER_OWNERSHIP`, `BARRIER_FENCE`, `COLD_HEAP_EVICT`, `LIST_BINDS_LOCAL`, `MIRROR_DEFER`, `MSC_UNALIGNED_TYPED`, `PASS_TIMING` (+`_BY_PROGRAM`), `PROBES_ASYNC`, `PROBE_PER_FRAME`, `PREWARM_FIRST`, `TIMER_NONBLOCK`, `STATS_HUD`, `NO_PIPELINE_ARCHIVE`, `NO_ORDERED_ATOMICS`, `PATCH_ROSETTA_LOOPS`, `LOOKUP_EXIT`, …

### Theirs→ours size rollup (named set only)

| Scope | Files | Lines |
|---|---|---|
| #1–#5 as listed | ~55 | ~**+3.4k / −0.2k** |
| Full unmatched kill/experimental harvest | **BLOCKED** (needs per-switch blame pass) | — |

---

## 3. Direction summary

```
                    ┌─────────────────────────┐
   carry list §1    │  BareMetalVI (canonical) │   already has §2
  ───────────────►  │  GPL-3.0 / public/active │ ◄───────────────
   + rename cost    │  tip f0657bb4 (refs)     │
                    └─────────────────────────┘
                              ▲
                              │ do not treat as base
                    ┌─────────┴───────────────┐
                    │  integ/v3 (victory)     │
                    │  c52a1174               │
                    └─────────────────────────┘
```

| Direction | Ordered commits | Rough size | When |
|---|---|---|---|
| **Ours → BM** | `c521888e3` → (`aea18523`) → `49caf3b50` → `e8771ab4c` → (`7356455e4`) → `350393733`+`ccf5ec6a8` → `b281bcbba` → `303771343` | ~+4.5k lines / ~50 files if siblings included | **Do this** |
| **Theirs → ours** | `c64b5a80b` → `237124ff` → `34754a79` → `ced65591` → `9901a8a5` → `d890c75a` → `d43d7e3d` → `217bcdd9` | ~+3.4k lines / ~55 files (named set) | Only if base were reversed; with BM as base these are already present |

---

## 4. Evidence notes

| Claim | Status | Note |
|---|---|---|
| Diverged siblings, shared contributors | **CONFIRMED** | BM log shows merges from `LakshanSivakumar/*`; early commit *messages* match, SHAs do not (`victory-metal: load MSC…` BM `c2f33523` vs ours `77054b12`) |
| No git merge-base | **CONFIRMED** | `git merge-base integ/v3 baremetal/main` fails after full fetch |
| Switch inventory | **CONFIRMED** | Ours documents switches in `docs/native-host.md` (no `docs/switches.md`); BM has generated `docs/switches.md` + per-switch pages |
| `pass_group` / submit census on integ tip | **ASSUMED** | Present on sibling branches only; listed so they are not forgotten in the carry |
| Full BM-only switch commit map | **BLOCKED** | Beyond the named five clusters; needs a dedicated blame sweep |

---

## 5. Next step (out of scope here)

1. Open a BM-based worktree; apply §1 in order with the rename.  
2. Pull `aea18523` and `7356455e4` explicitly if those levers are wanted on day one.  
3. Re-prove ambient + concurrent-compute defaults still hold after our host/mirror patches land on the same `host.rs`/`gfx.rs` seams.
