# Offline encode: close the heap / indirect skip gap

## Status: CONFIRMED (skips→0 + encode A/B offline) / BLOCKED (fresh game dump)

Base: `fix/offline-host-replay` @ `a235b513` on branch `fix/offline-encode`.
Tree: `wt-encode`.

## Gap (measured on `captures/world-522`)

```
mode=gpu dispatches=492672 … skipped_heap=486542 skipped_indirect=40090 skipped_shader=0
```

Capture holds 1,019,304 dispatches; offline ran only the non-heap half because
`frame_replay` skipped every `heap` / `indirect` line (no bindless records or
`ExecuteIndirect` bytes in the dump).

## What landed

| Commit | Change |
|---|---|
| `80bf9764` | TRACE dumps `heaps[]` + `ei` on each dispatch (HostTableRec-shaped blobs, VIEW_CAP) |
| `1362e217` | Replay binds heaps + EI args; skip only when dumps missing |
| `a59baa4c` | Offline root layout: ROOT_CBV_SPACE + memory/view-address SRVs (MSC) |

### New capture fields (`commands.jsonl` dispatch line)

- `heaps:[{heap,start,heap_kind,count,at,end,blob}]` — same content-addressed
  shape as `VICTORY_TRACE_HOST` table records; record bytes capped at `VIEW_CAP`.
- `ei:{stride,n,index,len,blob,count_blob}` — ExecuteIndirect argument (+ optional
  count) bytes in `resources/`.

Older captures without these fields still skip (compat).

### Replay

`dispatch_runnable`: run when `heap`⇒non-empty `heaps[]`, `indirect`⇒`ei` with
blob/len. Creates Metal heaps (sized to dumped span), loads EI buffers, sets
`Dispatch::{heaps,indirect,count}`.

Unit tests: `heap_indirect_run_when_dumps_present`, `parse_dispatch_heaps_and_ei`,
`dispatch_line_includes_heaps_and_ei_blobs`.

## Skipped → 0 (CONFIRMED)

Synthetic injection of `heaps`/`ei` onto world-522 frame-3600 lines
(`captures/encode-synth-heap-ei`, outside the repo — not game bytes committed):

```
mode=cpu dispatches=2342 … skipped_heap=0 skipped_indirect=0 skipped_shader=627 …
mode=gpu dispatches=2342 … skipped_heap=0 skipped_indirect=0 skipped_shader=627 …
             submits=15 reused_blobs=95 wall_ms≈36s host_ms≈6 gpu_ms≈183
```

Old capture still skips (control):

```
world-522 --frames 3700: skipped_heap=1615 skipped_indirect=130 dispatches=1477
```

## Encode-change A/B: `VICTORY_GATE_BATCH` (CONFIRMED offline)

Same synth capture, two env settings (indirect now encoded):

| GATE_BATCH | gpu_ms | dispatches | skipped_heap/indirect |
|---|---:|---:|---|
| **1** (default) | **183.246** | 2342 | 0 / 0 |
| **0** | **193.319** | 2342 | 0 / 0 |

Direction: off → higher gpu_ms (+10.1). Matches the intended Metal gate-batch
behaviour (one gate dispatch per EI run vs one per record).

Control on old world-522 (indirect still skipped) shows almost no move
(105.0 → 106.3), so the A/B only appears once EI is in the offline stream —
which is the gap this work closes.

### Game direction

**ASSUMED** same direction in-game (`VICTORY_GATE_BATCH=0` costs more encode on
EI-heavy frames). **BLOCKED** for a paired game measure: shared `game.lock` is
held by a continuous stalls/picture queue; a `lockf` waiter is queued for

`VICTORY_TRACE_RUN=3600,48,$CAP` with `VICTORY_PASSES_PER_BUFFER=8`
(`captures/world-encode-20261130-143306`, `runs/offline-encode/`). Did not kill
a game we did not start. When the waiter runs, re-replay that capture and expect
`skipped_heap`/`skipped_indirect` ~0 with dispatch count matching the manifest.

## Layout fix note

Without `a59baa4c`, MSC refused most PSOs (`SRV space 1 reg 255` / `space 2
reg 1` missing from the offline root signature) and `skipped_shader` ate the
stream even after heaps/ei were present. Root SRVs/UAVs now use
`ROOT_CBV_SPACE`; memory + view-address SRVs match `Binding::layout`.
