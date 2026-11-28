# Fewer compute commands: dispatch floor × command count

## Finding this acts on (given; not re-derived)

Offline `--cost` (`reports/gpu-cost-remaining.md`): a top compute hash at the
world's common shape costs ≈ a no-op of the same group shape
(`983e955837be6c7b` 0.011 vs 0.009 ms at `groups=5x5x33`). So the world's
compute GPU bill is **Metal's per-dispatch floor × the number of compute
commands**, not shader ALU:

```
~3,798 compute cmds/frame  ×  ~30 µs dispatch floor  ≈  114 ms
```

## Where the frame's compute commands come from

Warm world, run 348, `VICTORY_TRACE_GPU_PASSES=1` (counts/hashes only).

Representative frame (`total_gpu` 241.4 ms, compute 196.1 / 81%, **cmds=3798**):

| Kind of compute work | Approx cmds | Notes |
|---|---:|---|
| Fat multi-ms (memory/volume) | ~44 | e.g. 22+22 cmds, different pipes, ~2.7–5.9 ms/cmd — not this lever |
| Bulk same-pipeline runs | ~3,700 | tens of µs/cmd; labels carry `hash×N` |

Largest single pass in that run (cmds=2593, one CB):

| pipeline hash | cmds in that pass |
|---|---:|
| `549846898e1daad2` | **587** |
| `59d5a7c9d0e8475c` | **571** |
| `bb8b8330b9aa5f00` | **571** |
| (35 other pipes) | rest of 2593 |

Another heavy pass (cmds=1878): `983e955837be6c7b×502`, `c6f6953bcc9ee1e0×200`,
`9708d4b79d6c030e×160`, …

Largest attributed frame (`total_gpu` 309.7, compute cmds=**3778**):
`983e955837be6c7b×331` in a 1241-cmd pass; fat 22-cmd passes sit beside it.

### Direct vs `ExecuteIndirect` records

Kind totals on the same run show **gates ≪ cmds** for compute (e.g.
`cmds=4172 gates=306`, `cmds=3798` class frames with a few hundred gates).
Per-pass labels on the bulk `hash×N` passes omit `gates=` / `indirect` — those
N are **direct** `Dispatch` encodings (CPU-known `groups=`), not gated
indirect records.

`ExecuteIndirect` still expands to one Metal command per record
(`NativeHost::more_records` → `Pass::Compute` with `indirect: Some`); those
are the gated minority. Mesh/render carry most of the gate count. The host
doc's "one Metal command per record" story remains true for EI; the world's
**compute** volume is mostly long runs of the **same pipeline with direct
group counts** (title loops / EI already resolved earlier), which pay the
same dispatch floor.

### Ceiling of this lever

Coalesce each consecutive run of length `L` that shares pipeline + bindings +
`tpg` into **one** Metal execute:

| Source (run 348 examples) | L | cmds after | saved |
|---|---:|---:|---:|
| `549846898e1daad2` in 2593-cmd pass | 587 | 1 | 586 |
| `59d5a7c9d0e8475c` | 571 | 1 | 570 |
| `983e955837be6c7b` in 1241-cmd pass | 331 | 1 | 330 |
| Frame cmds≈3798, ~24–38 pipes in the bulk passes | — | ~pipes + fat | **~3,000–3,500** |

Predicted GPU drop if the floor is ~30 µs and body ≈ noop:

```
~3,200 commands saved × 30 µs  ≈  96 ms
```

(Fat multi-ms cmds are unchanged; residual floor is one execute + one encode
per run + remaining singleton cmds.)

## Mechanism: Metal indirect command buffer

### Why the earlier rejection does not hold now

`docs/native-host.md` ("ExecuteIndirect on the native host"): an ICB was
considered and rejected because "the converted shaders' argument-buffer
bindings make encoding them there larger than a gate per record."

That compared **per-command argument binds inside the ICB** to a gate.
Re-evaluate with the dispatch-floor finding:

1. Set `inheritPipelineState = true` and `inheritBuffers = true` on the ICB
   descriptor. Bind pipeline + root argument buffer + heap slots **once** on
   the parent compute encoder. Each ICB slot is only a
   `concurrentDispatchThreadgroups` (direct sizes) — far smaller than a gate
   and far cheaper than a full host dispatch.
2. Pipelines need `supportIndirectCommandBuffers = true` at create time
   (always set for compute; unused when the switch is off).
3. Metal's `MTLIndirectComputeCommand` has **no**
   `concurrentDispatchThreadgroupsWithIndirectBuffer`. Gated sizes that exist
   only in a Metal-tracked gate buffer cannot be CPU-encoded into the ICB.
   For those runs: keep the gate (same clamps), then a small **GPU encode**
   kernel writes `compute_command` entries from the gate output, then one
   `executeCommandsInBuffer`.

So: the rejection assumed per-slot binding cost. With inheritance, that cost
is paid once per run; the remaining work is N tiny dispatch records (CPU- or
GPU-encoded) + one execute — which is the point of cutting the floor.

### Direct runs (majority of compute cmds)

1. Find longest consecutive compatible run (same pipeline pointer, same
   `threads_per_group`, equal root bytes, same heap pointers; all
   `indirect.is_none()`).
2. CPU-encode ICB slots with each record's `groups`.
3. Bind once; `executeCommandsInBuffer(icb, 0..L)`.

### `ExecuteIndirect` runs (gated minority; semantics preserved)

1. Same compatibility rule, all `indirect.is_some()`, fixed record stride /
   consecutive count indices (or all uncounted).
2. Existing gate path (one or many): zeros a garbage / over-limit record;
   `index < count` for a count buffer; Metal-tracked output so later readers
   wait (`memoryBarrier` / resource tracking). Unchanged clamps:
   `a_count_buffer_limits_*`, `an_indirect_*_past_the_most_*`.
3. GPU encode kernel: thread `tid` reads gated words, encodes
   `concurrent_dispatch_threadgroups` into ICB slot `tid` (zeros → empty
   dispatch).
4. One `executeCommandsInBuffer`.

Flag: `VICTORY_INDIRECT_COMMANDS=1` (default off). Draws/mesh left for a
follow-up.

## Implementation (landed)

- Flag `VICTORY_INDIRECT_COMMANDS=1` (default off); `Metal::with_indirect_commands` for tests.
- Direct compute runs: CPU-encode ICB with `inheritPipelineState` / `inheritBuffers`, one
  `executeCommandsInBuffer` (`icb.rs`, `encode_compute`).
- Gated indirect: unchanged gate + per-record `dispatchThreadgroupsWithIndirectBuffer`
  (preserves `a_count_buffer_limits_*` / `an_indirect_*_past_the_most_*`).
- Compute PSOs always set `supportIndirectCommandBuffers`.
- Offline: `victory-metal --icb-cost --n N [--groups WxHxD] [--tpg XxYxZ]`.

## Offline measure (M3 Max)

```
# World-shaped groups, N = one run length from the 1241-cmd pass (983e…×331):
cargo run --release -p victory-metal -- --icb-cost --n 331 --iters 16
# separate x331  p50 1.285 ms   icb x331  p50 1.017 ms
# ratio 1.26  saved≈0.27 ms  per-cmd floor≈3.9 us

# Tiny groups (floor-dominated), N = 549846…×587:
cargo run --release -p victory-metal -- --icb-cost --n 587 --groups 1x1x1 --tpg 1x1x1
# separate x587  p50 1.592 ms   icb x587  p50 0.329 ms
# ratio 4.85  saved≈1.26 ms  per-cmd floor≈2.7 us
```

Command count before/after for a modelled run of length `L`: **L → 1** host execute
(plus the same binds once). Equivalence:
`icb_direct_run_writes_what_one_by_one_ones_do`.

### Predicted GPU drop (world)

Using the pass-trace floor (~30 µs/cmd from run 348 bulk passes) and the ceiling
(~3,200 cmds coalescable on a ~3798-cmd frame):

```
~3,200 × 30 µs  ≈  96 ms
```

Offline microbench on M3 with a no-op in one CB shows a smaller per-cmd floor
(~2–4 µs once many share an encoder; body at `5x5x33` shrinks the ratio). The
30 µs figure remains the in-game pass-attribution estimate (real pipelines,
binds, barriers). **Warm confirm required** for the 96 ms claim.

Confirm:

```bash
VICTORY_INDIRECT_COMMANDS=1 VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Compare compute cmds and compute ms to a switch-off warm window.
```

## Tests

```
cargo test -p victory-metal -p victory-gpu
# victory-gpu lib:     576 passed; 0 failed; 12 ignored
# victory-metal lib:    76 passed; 0 failed; 1 ignored
# victory-metal tests:  resources 22 (incl. icb_direct_*), render 13, mesh 9
# Named bar: a_count_buffer_limits_the_indirect_{draws,dispatches}_that_run,
#   an_indirect_dispatch_past_the_most_groups_runs_nothing,
#   an_indirect_draw_past_the_most_instances_draws_nothing — ok
```

## Status

- **CONFIRMED (offline):** command breakdown + ceiling from run 348; ICB path cuts
  modelled command count L→1 and is faster than N separate dispatches (`--icb-cost`
  output above); gate equivalence tests green with flag default off.
- **ASSUMED:** world GPU drop ≈ `commands_saved × 30 µs` (~96 ms on a 3798-cmd
  frame if ~3200 coalesce); fat multi-ms cmds unchanged; gated EI remains a
  follow-up for GPU-encoded ICB.
- **BLOCKED:** none for offline. Warm confirm of cmd/ms drop needs the switch-on
  run above (not taken here).
