# Halfwave harvest (native ARM64)

Date: 2026-11-29  
Source: `halfwave50/VIctory-macOS-halfwave50` @ `0351832a` (cloned read-only outside this repo)  
Branch: `harvest/halfwave-fixes` @ `vibe/console-budget-footprint-639` tip  
Quoted baselines (not re-measured): **1030** wall 268 host 158 gpu 100; **994** hold_submit 125.1; **gpu33** clock-held ~33.

## Verdict

None of the four highest-value Halfwave switches ports as a native win today. Mechanisms either already exist under different names, or are Wine/D3DMetal/Shadow-path only. One regression guard landed: VisHair-shape Metal timing proves our path does **not** hit the Wine `LOOP_ENTRY_EXIT` spin.

| switch | Halfwave claim | Native status | Mechanism |
|---|---|---|---|
| `VICTORY_CENSUS_FAST` | ~20% prison (batch census / barrier) | **not-applicable** | Wine `bindless::Viewed` + Shadow census lock. `shadow` is `#[cfg(windows)]`; native uses zero-copy pools, no Shadow census. Native TITLE/mirror batching already targets the same *class* of lock churn (`docs/host-lock-second-pass.md`). |
| `VICTORY_ALIAS_BUFFERS` | ~11% (share, don't copy) | **already-have** | Wine `mach_vm_remap` onto D3DMetal buffers. Native: `Options::zero_copy_memory` + `MTLBuffer` over pool mappings (`native/memory.rs`, `victory-metal`). |
| `VICTORY_LOOP_ENTRY_EXIT` | CS_VisHair spin → LOOP_LIMIT | **already-have / N/A** | Fixes Wine *predicated* 32-lane halves (`pred` + `active`). Our model is paired waves / console-flow / exchange halves — different. Metal probe: 32 768 groups **10.1 ms** paired / **3.8 ms** unpaired (Wine spin was ~120 ms). Early-exited lanes leave no store. |
| `VICTORY_HALVES_WHOLE_WAVE` | ray bin sums / tile counters | **already-have (better)** | Their fix: open whole-wave regions + barriers between Wine halves. Ours: **paired waves** (2 console lanes / host thread, ratio **1.27** on gpu-33). Residual unpaired floors are LDS EXEC-narrow / multi-wave atomics / cyclic mask-joins — not their walk switch. |
| `VICTORY_DESCRIPTOR_AS_DATA` | water sim reads descriptor dwords | **partial / deferred** | Visual/correctness for Wine water. Native still refuses some descriptor-as-data shapes; paired gap retries halves (`58491a0a`). Not a host/gpu wall lever for this pass. |
| `VICTORY_PLACED_TWIN` / `PLACED_AT_ONCE` | reflection / slot keep | **partial / deferred** | Visual. Native has depth/colour twins (`native/twin.rs`); placed-slot keep is Wine heap-census territory. |
| `VICTORY_UAV_SIZE_LEVEL0` / `AMBIENT` / `NO_DEPTH_WRITE` | visual stand-ins | **not this pass** | Picture fixes, not feed/wall. Ambient estimate is a Wine GPU stand-in for missing rays. |

## Wired-memory slow-run (309 vs 538 walls)

Halfwave named the run-to-run slow state: macOS GPU submit waits 3–4× while the GPU is idle; driver counters show **GBs of allocated-but-unwired** GPU memory in slow runs (vs &lt;1 GB fast). Kernel stacks: submit path **frees/wires** repeatedly; log **"FAILED To Free"** only in slow runs. Trigger: submission needs more unwired bytes than room under `vm.global_user_wire_limit`. Their `VICTORY_GPU_BUDGET_MB=4096` stayed fast (3/3); sysctl floor/limit knobs did **not**.

Our tree already documents related behaviour (`docs/native-host.md` residency / wired flips; `VICTORY_TRACE_RESIDENCY`; texture `evict_unused` at 90%/85% of card budget). Native has **no** `VICTORY_GPU_BUDGET_MB` switch yet. Mitigation direction to try on a free machine: tighten host-texture budget / residency set pressure so a submit’s newly-needed wired bytes stay under the system wire limit; log IOAccelerator unwired GB beside frame_time to classify 309 vs 538 runs.

## Pixel / counts

No translation or host-path behaviour change shipped for the game. Corpus / present / pixel: **unchanged by construction**. Guard test: `vis_hair_early_exit_loop_does_not_spin` (victory-gpu lib).

## host / gpu / wall

| | host | gpu | wall |
|---|---:|---:|---:|
| quoted **1030** | 158 | 100 | 268 |
| after this harvest | *(no game prove — `victory` held by another agent)* | | |

Expect **no** host/gpu/wall movement from this harvest alone: no applicable mechanism was enabled.

## Commits

1. `test(gpu): VisHair-shape proves no LOOP_ENTRY_EXIT spin on native` — evidence for the LOOP_ENTRY_EXIT row.
2. `reports: halfwave-harvest evaluation` — this file.

## Game prove

**BLOCKED**: `pgrep -x victory` non-empty at harvest time; shared `game.lock` in use. Queue a high run id with `lockf` when clear if a no-op confirm prove is wanted.
