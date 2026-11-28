# Arm ICB coalescing: why run 349 did not engage, and the port

Date: 2026-11-28  
Branch: `perf/arm-icb` (from `perf/arm-gpu-attr` @ `bcad5329`)  
Game: not run (offline port + harness only).

## Why it did not engage (measured)

Rosetta confirm run **349** turned `VICTORY_INDIRECT_COMMANDS=1` on the first ICB
design (`7d25df7b`: `inheritBuffers=true`, identical `root.0` required). Compute
cmds went **3,386 → 3,500** and GPU moved ~4% — no coalescing.

Offline diagnosis (not a second warm run):

| Check | Result |
|---|---|
| Are same-pipeline directs consecutive? | **Yes.** Pass labels carry `hash×N` (e.g. `983e…×331`, `5498…×587`). That N is consecutive in one compute encoder. |
| Do `gate_run_compute` runs explain the bulk? | **No.** Gates ≪ cmds on those frames (`cmds≈3798` with a few hundred gates). Bulk volume is **direct** `Dispatch` (CPU-known `groups=`), not gated EI. |
| What interrupts an ICB run under the first design? | **Different root bytes** between consecutive same-pipeline directs. `same_direct_compute_run` required `a.root.0 == b.root.0`. Bulk title loops reuse one PSO with fresh constants / table bases each dispatch. |
| Offline count of that gate | `icb::count_runs` on an 8-cmd stream with alternating roots: **equal-roots → (0 runs, 0 cmds)**; pipeline+tpg only → **(1 run, 8 cmds)**. |

So the stream *does* contain long consecutive same-pipeline runs; the first
compatibility gate threw them away. The ICB half of `98c9f97a` (per-command
binds) fixed that on Rosetta RCA but was **never ported** to the arm dense host
(`arm-gpu-attr` took only the uncapped `gpu pass pipes:` dump).

## Fix (this branch)

Port onto the arm host's dense `encode_compute` / `use_heaps_encoder` /
`commit_piece` path (no wholesale RCA `gfx.rs`):

1. `icb.rs`: `inheritPipelineState=true`, **`inheritBuffers=false`**; per-slot
   `setKernelBuffer` for heaps + staged root bytes.
2. Compatibility: same pipeline pointer + `tpg`, both direct — roots/heaps may
   differ.
3. Gated EI unchanged (Metal-tracked gate buffers; readers still wait).
4. Compute PSOs always set `supportIndirectCommandBuffers`.
5. Counters: `Metal::icb_stats()` → `(icb_runs, icb_cmds)`; with
   `VICTORY_TRACE_FRAME_TIME=1`, `icb_runs` / `icb_cmds` on the frame line.
6. Flag `VICTORY_INDIRECT_COMMANDS=1`, default off.

What still ends a run: a different pipeline, different `tpg`, or an indirect
(gated) record between directs. Grouping cannot merge across those without
changing semantics; the world's bulk `hash×N` passes do not need that.

## Offline prove

```
cargo test -p victory-metal --lib -- --test-threads=4
# 79 passed; 0 failed; 1 ignored  (incl. icb::count_runs diagnosis tests)

cargo test -p victory-metal --test resources -- --test-threads=4
# 25 passed  (incl. icb_direct_* ; per-command roots → icb_stats (1, 8))

cargo test -p victory-metal --test render -- a_count_buffer_limits an_indirect
# 2 passed

cargo test -p victory-gpu -- --test-threads=4
# 605 passed; 0 failed; 15 ignored
```

## Falsifiable prediction (warm world, arm64)

Switch: `VICTORY_INDIRECT_COMMANDS=1`  
Also: `VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1`  
Compare a warm window to the same build with the switch off.

| Signal | Off (baseline class) | On (expected) |
|---|---|---|
| `dispatches` / compute cmds per world frame | ~3,400–3,800 | drop by ~`icb_cmds − icb_runs` (≈ 3,000–3,500 if bulk runs form) |
| `icb_runs` / `icb_cmds` | 0 / 0 | `icb_runs` ≫ 0; `icb_cmds` ≈ coalesced bulk (hundreds–thousands) |
| Pass labels `hash×N` | large N | N collapses toward pipe count in that encoder |
| GPU ms (compute / `total_gpu`) | ~100 ms class of the GPU half | down by ~`commands_saved × ~30 µs` ≈ **90–100 ms** if the pass-trace floor holds |

Confirm command (coordinator runs it; not taken here):

```bash
VICTORY_INDIRECT_COMMANDS=1 VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Compare to switch-off warm window; tools/macos/run-summary.sh --compare <off.log> <on.log>
```

Fail condition: `icb_runs=0` with bulk `hash×N` still in tops → engagement still broken
(then inspect what sits between same-hash directs). `icb_cmds` large but GPU ms
flat → floor assumption wrong.

## Status

- **CONFIRMED (offline):** equal-roots gate forms zero runs on an alternating-root
  stream; per-command binds form one run; arm encode path + tests green; flag
  default off; gate equivalence tests untouched in behaviour.
- **ASSUMED:** warm-world cmd/GPU drop bands above (~30 µs floor from run 348).
- **BLOCKED:** none offline. Warm confirm needs the switch-on run above.
