# Steals 3: Hydra/Awe CPU + barrier transfers (no visual cuts)

Branch: `perf/steals3` (from `perf/steals2` @ `fcb97709`)  
Worktree: `upstream/wt-steals3`  
Device: Apple Silicon; Spotlight indexing disabled  
Hydra clone: `refs/hydra` → `gta6-as-compat/refs/hydra` (read-only)  
Harness: `T/opencode/arm-capture.sh` + world medians draws∈[3000,6000]  
Bands: queued `runs/steals3-bands.sh` (waiter behind steals2 / `game.lock`)

## Commits

| | hash | steal |
|---|---|---|
| 1 | `e4c97042` | `VICTORY_LDS_DISJOINT=1` — DisjointConst-style lockstep barrier coalesce |
| 2 | `8c838c46` | `VICTORY_AUTOTUNE=1` — core-tier host workers / sync width |
| 3 | — | Scoped per-buffer UAV barriers — **already cheap** (no commit) |
| 4a | `72893a17` | `VICTORY_FLIGHT_DEDUP=1` — pipeline cache Flight gate |
| 4b | `f72b6bb4` | `VICTORY_PENDING_FAST=1` — lock-free empty pending check |
| 5 | — | `VICTORY_GPU_RO_SKIP` — **BLOCKED** on native (no commit) |
| docs | `4fbcf238` | `docs/native-host.md` switches |

---

## 1. Shader barrier elision (`DisjointConst` / `DisjointStride`)

**What (Hydra `cf698fa`):** under `opt::BARRIERS` (`VICTORY_SHADER_OPT`), `split_lds` meeting barriers between writes to disjoint constant dword slots (`DisjointConst`) or proven stride residues (`DisjointStride`) are elided. Proven bit-exact on their RTX 3060 Wave32 path.

**Already present?** **No.** This tree has no `emit/lds.rs` SplitLdsPhase, no `bitcode/opt.rs`, no `VICTORY_SHADER_OPT`, and no `split_lds` meeting path. Lockstep places barriers via `lockstep::lds_barriers` (wrap every LDS write).

**Adaptation:** `VICTORY_LDS_DISJOINT=1` coalesces consecutive lockstep barriers when writes resolve to disjoint constant dword masks (addr from `v_mov` imm / inline const, or missing addr → base 0). **`DisjointStride` not ported** (needs Module `known_u32_stride`). Off by default. Test: `lds_disjoint_coalesces_constant_slot_writes` (CONFIRMED ok).

**Corpus:** sample / full sweep queued with `victory-shader --example sweep` before/after the flag on the same binary (expect few DXIL changes — only lockstep+LDS writers). Status at report time: **ASSUMED** pending sweep artefact under `dumps/corpus-sweeps/steals3-*.tsv`.

**Band:** pending `lds` leg (`SLOT_GROUP=1` + `LDS_DISJOINT=1`). Realistic size: fewer barriers in split-wave LDS shaders only — likely **flat wall** unless those shaders dominate GPU time.

**Moved the frame?** **BLOCKED** — band not scored yet.

---

## 2. Thread autotune / worker balance

**What (Hydra `autotune.ps1`, `eb10c24` / `d8bdb44`):** logical cores → `VICTORY_THIN/LAND/VIEW/UNDER_THREADS` and `PIPELINE_WORKERS` (Windows thin recording).

**Already present?** **Partial.** Native has `VICTORY_SYNC_THREADS=1` (cores−2 prepare) and `VICTORY_PARALLEL_HOST` / `_WORKERS` (default 6). No THIN/LAND/VIEW on Metal — those are Wine/D3D12 submission pools (**N/A**).

**Adaptation:** `VICTORY_AUTOTUNE=1` — when overrides unset, PARALLEL_HOST width follows Hydra core tiers (2/3/4/5/6) and SYNC_THREADS cores−2 is implied. Off by default. Test: `autotune_workers_follow_hydra_core_tiers` (CONFIRMED ok).

**Band:** pending `autotune` leg (`PARALLEL_HOST=1` + `AUTOTUNE=1` + `SLOT_GROUP=1`). Expectation: modest prep/sync change vs fixed 6; wall move only if prepare was under-width.

**Moved the frame?** **BLOCKED** — band not scored yet.

---

## 3. Scoped per-buffer UAV barriers (1,368 shadow lookups)

**What (Hydra `2e89ed3`):** Enhanced `BARRIER_TYPE_BUFFER` scoped to host shadow buffers caused ~1,368 mutex+GetDesc lookups/frame; made **opt-in** (`VICTORY_SCOPED_BUF_BARRIERS=1`, `VICTORY_SCOPED_INDIRECT_UAV=1`) so default stays coalesced global UAV.

**Already present?** **Yes (CONFIRMED) — the cheap default.** Our `list.rs` still maps buffer enhanced barriers to `global_uav = true` (no scoped buffer path, no GetDesc storm). We never landed the expensive scoped-buffer feature Hydra then gated.

**Native Metal:** Enhanced Barriers / shadow GetDesc lookups do not exist on the remirror/prep path. Closest prior work: `VICTORY_CENSUS_FAST` (Wine bindless UAV census) — already opt-in.

**Band:** n/a (no behaviour change).

**Moved the frame?** **No** — already on the cheap side; nothing to flip.

---

## 4. Flight dedup / lock-free pending check

### 4a. Flight dedup

**What (Hydra `68ab149`):** `victory-pipeline` cache — concurrent misses for the same key share one conversion behind a per-path gate.

**Already present?** **No.**

**Adaptation:** `VICTORY_FLIGHT_DEDUP=1` in `crates/victory-pipeline/src/cache.rs` (keeps Wine-safe `published()` open). Off by default. Test: `flight_dedup_shares_one_conversion_across_threads` (CONFIRMED ok).

**Band:** pending `flight` leg. Expectation: helps **shader compile storms** (load / first binds), not steady world `wall` once the MSC cache is warm.

**Moved the frame?** **BLOCKED** — band not scored; world-band move **ASSUMED unlikely**.

### 4b. Lock-free pending check

**What (Hydra `eb10c24`):** `Shadow.pending_nonempty` AtomicBool so `writes_pending` / refresh skip the mutex when empty.

**Already present?** **No.**

**Adaptation:** `VICTORY_PENDING_FAST=1` on Wine `crates/victory-gpu/src/shadow.rs` `update()` empty path. Off by default. Native Metal texture pending is a different structure — unchanged.

**Band:** pending `pending` leg. On arm64 native host this path is largely idle → **ASSUMED flat**.

**Moved the frame?** **BLOCKED** — band not scored; native impact **ASSUMED none**.

---

## 5. `VICTORY_GPU_RO_SKIP`

**What (Hydra `68ab149` + `xmem.rs`):** track `PAGE_GRAPHICS_READONLY` (etc.) title ranges; clip UAV write declarations / copy-back for those ranges (on by default there; `=0` disables).

**Already present?** **No.**

**Fit?** **BLOCKED.** Needs Xbox `XMem` GPU protection bits feeding `title_memory_gpu_readonly`. Native macOS HLE does not surface those protection classes into a shadow clip list today; porting the tracker without the allocator signal would be a no-op. Wine/D3D12-only until xmem wires it.

**Band:** n/a.

**Moved the frame?** **No** — not landed.

---

## World band (before / after)

| leg | switch | n | wall | lock_held | execute | prep | gpu | draws | timeouts | status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | `SLOT_GROUP=1` | | | | | | | | | **BLOCKED** (queued) |
| lds | +`LDS_DISJOINT=1` | | | | | | | | | queued |
| autotune | +`AUTOTUNE=1` `PARALLEL_HOST=1` | | | | | | | | | queued |
| flight | +`FLIGHT_DEDUP=1` | | | | | | | | | queued |
| pending | +`PENDING_FAST=1` | | | | | | | | | queued |

Quoted prior world tip (steals SLOT_GROUP on, prove 4705, CONFIRMED):

```
wall=226.3 lock_held=129.8 execute=88.7 prep=19.6 remirror=24.4 gpu=28.4
table_scan=866 mirrors=83209 follow_skip=1744409 draws=4418
```

Picture: **ASSUMED** (no `VICTORY_TRACE_PICTURE` / replay-host this pass).  
`kIOGPUCommandBufferCallbackErrorTimeout`: scored per leg when bands finish.

---

## Which actually moved the frame?

| steal | landed | expected world move | scored |
|---|---|---|---|
| LDS_DISJOINT | yes | small / flat | pending |
| AUTOTUNE | yes | small on prep if width was wrong | pending |
| SCOPED_BUF | already cheap | none | n/a |
| FLIGHT_DEDUP | yes | load-time, not world | pending |
| PENDING_FAST | yes | Wine-only; native flat | pending |
| GPU_RO_SKIP | no | — | BLOCKED |

Honest size: **10–30% is optimistic here**; these are CPU micro-cuts around an already SLOT_GROUP’d prep path. Steals1 SLOT_GROUP already took the large prep win (−59%). Report will update the table when `runs/steals3-bands.out` fills.
