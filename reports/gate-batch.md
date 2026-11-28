# Gate batch: one gate dispatch per ExecuteIndirect run

## Motive

A world frame (`VICTORY_TRACE_FRAME_TIME=1`) showed `dispatches = 6,906` beside
`draws = 4,293`. Gate dispatches (one per indirect record) are counted in
`dispatches`. At ~190 `ExecuteIndirect` executions/s and ~2 fps, records expand to
one draw/dispatch plus one gate each; a large share of ~11,200 GPU commands are
gates the console never runs (~16 µs GPU each).

## Measurement (unit test)

Counter: `victory_metal::with_gate_count` (thread-local; also `Metric::Gates` when
`VICTORY_TRACE_FRAME_TIME=1`).

| Shape | Records | Count buffer | Gates (`GATE_BATCH=0`) | Gates (default batch) |
|---|---:|---|---:|---:|
| Compute dispatch | 64 | no | 64 | 1 |
| Compute dispatch | 64 | yes (`max/2`) | 64 | 1 |
| Array draw | 32 | no | 32 | 1 |
| Array draw | 32 | yes | 32 | 1 |
| Indexed + array (different shapes) | 2 | yes | 2 | 2 |

Test: `victory-metal` `gate_dispatches_for_many_indirect_records`,
`gate_dispatches_for_many_indirect_draws`. Different words/kind still split runs
(indexed 5-word vs arrays 4-word in one pass → 2 gates).

## Design

- Extend `GATE` with `thread_position_in_grid`: thread `tid` gates record
  `first_index + tid` at `record + tid * stride_uints` into
  `out + tid * words * 2`.
- `encode_gate(..., n, stride)` allocates `n * words * 8` bytes, one
  `dispatchThreadgroups(n,1,1)`.
- `encode_compute` / `encode_render` find longest consecutive compatible runs
  (same buffer, fixed stride, consecutive count indices or both uncounted, same
  words/kind for draws). Never batch across a direct dispatch (it may write the
  next records or count).
- Buffer stays Metal-tracked (not a title pool); barriers before/after the batch
  keep later indirect commands waiting on the write.
- `VICTORY_GATE_BATCH=0` (or `Metal::with_gate_batch(false)`): run length 1.
  Default on.

## Equivalence

Same clamp, same count test, same per-record zeros. Existing tests green
unchanged; new tests run batched vs per-record over the same records:

- dispatch (counted / not): `a_batched_gate_runs_the_same_indirect_dispatches_as_one_per_record`
- mesh dispatch: `a_batched_gate_runs_the_same_indirect_mesh_dispatches_as_one_per_record`
- rectangle list: `a_batched_gate_runs_the_same_indirect_rectangle_lists_as_one_per_record`
- draws: `a_batched_gate_runs_the_same_indirect_draws_as_one_per_record`

Plus the named regression suite listed in the task (all ok; see Test output).

## What would falsify it

- A run where batched and per-record gate disagree on which records run (count,
  oversized groups/instances, rectangle rewrite).
- A compute pass where a direct dispatch writes records/count for a later
  `ExecuteIndirect` in the same encoder, and batching crossed that boundary
  (guard: runs break on a non-indirect).
- World `dispatches` still ~one gate per record with batching on (batching not
  taking effect, or runs of length 1 because strides/shapes never match).

## Test output

```
cargo test -p victory-metal -p victory-gpu
# victory-gpu lib:  579 passed; 0 failed; 12 ignored
# victory-metal lib: 70 passed; 0 failed; 1 ignored
# victory-metal tests/render: 15 passed
# victory-metal tests/resources: 23 passed
# victory-metal tests/mesh: 9 passed
```

Named regressions: `a_count_buffer_limits_the_indirect_{draws,dispatches}_that_run`,
`an_indirect_dispatch_past_the_most_groups_runs_nothing`,
`an_indirect_draw_past_the_most_instances_draws_nothing`,
`a_count_written_earlier_on_the_gpu_limits_the_indirect_dispatches`,
`batched_indirect_{dispatches,mesh_dispatches,rectangle_lists}_*`,
`an_indirect_mesh_dispatch_past_the_most_groups_draws_nothing` — all ok.
