# Wave64 → 2× wave32 cost (offline)

## Quantify (kept containers, Lowered probe)

Probe: `emit::wave_cost_tests::corpus_wave32_exchange_counts` with
`VICTORY_WAVE_COST_CORPUS` pointing at kept containers (outside the repo). Counts are
from the translator's `Lowered` (`barriers`, `exchanges`, `wave_size`, `console_flow`) —
not DXIL string search (bitcode has no reliable ASCII for these).

| hash (prefix) | threads | wave64 | console_flow | barriers | xchg | WaveSize |
|---|---|---|---|---|---|---|
| `983e955837be6c7b` | 64×1×1 | true | false | 0 | false | none |
| `549846898e1daad2` | 64×1×1 | true | false | 0 | false | none |
| `34046961ba5a083e` | 256×1×1 | false | false | 5 | false | 32 |
| `c6f6953bcc9ee1e0` | 4×64×1 | true | false | 6 | false | none |
| `9708d4b79d6c030e` | 64×1×1 | true | false | 0 | false | none |

`exchanges=false` means the lowered program has **no** cross-half TGSM `xchg` sites
(ballot / named-lane / reduce / prefix that join the two host halves). Barriers that
remain are the title's own (`s_barrier` / LDS ordering), not half-join traffic.

So for these instrumented top hashes the measured GPU cost is **not** `xchg` round-trips.
Wave64 groups still run as two Metal simdgroups (`wave32_host`); that alone is ~2× issue
width versus a true wave64 host, without the barrier+TGSM multiplier.

## Unnecessary `xchg` the translator was emitting

Cross-half named-lane reads (`v_readlane` with a constant lane) always took the full
exchange path (2 group barriers + TGSM), even when live reach / constant EXEC only
covers the source half. In that case every live lane already sits in the half that owns
the named lane, so a halves-local `WaveReadLaneAt(lane & 31)` is enough.

### Change

In `emit/lower/halves.rs` `wide_read_lane`: when the lane index is a constant and
`lane_read_stays_in_half` proves reach (or, under console flow, constant EXEC) is a
subset of that lane's half, emit only `WaveReadLaneAt` — no `exchange_site`, no barriers,
no TGSM.

When the op genuinely spans both halves, keep the existing exchange shape:

| Mode | Cheapest correct encoding |
|---|---|
| Communicating schedule | Half-slot store of `WaveReadLaneAt(x, lane&31)` + 2 barriers + load other half (`communicating` path already) |
| Synchronized / non-communicating | Same exchange IR as a computed-lane read (64-slot or communicating form) so invariant-exchange hoisting still matches |

A separate constant-lane exchange shape that used half slots but a different load index
broke `an_invariant_exchange_runs_once_even_with_different_wave_trip_counts`; that path
was not kept.

Tests: `wave_cost_tests::constant_exec_half_makes_same_half_readlane_local` (0 barriers),
`constant_readlane_over_full_exec_still_exchanges` (still 2 barriers when both halves live).

## Falsifiable prediction

**This emit change on the named top hashes:** expect **~0%** change in those passes'
GPU ms under `VICTORY_TRACE_GPU_PASSES=1` (they already lower with `exchanges=false`).

**Where the change should fire:** any warm-world compute whose lowered form previously
had `exchanges=true` only from constant same-half `v_readlane` under half-only EXEC /
reach. Each elided site removes **2 group barriers + one TGSM round-trip** from that
shader. Frame-level factor is “number of such sites × dispatch rate”, not a fixed ×N
on the current top hash list.

**Confirm / reject (human run; not done offline):**

```bash
# Before and after this branch, warm world, same window:
VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Compare warm-window top= lines for hashes above: ms and cmds.
# Reject “xchg was the top-hash bill” if those hashes stay within noise and still dominate.
# Accept “halves-local readlane helps elsewhere” only if a previously xchg-heavy hash
# drops barriers in an offline Lowered probe and its pass ms fall in proportion.
```

**Separate, still open:** large `groups=` dispatches (e.g. 256×256×1) costing several ms
each — volume under wave32 host, not `xchg` on these five hashes. Wave-count ~2× is the
ceiling without a WaveSize(64) host (unavailable on Metal).

## Tests (native arm64, `CARGO_TARGET_DIR=…/target-rca`)

```
cargo test -p victory-shader --lib   → 492 passed; 1 failed; 3 ignored
cargo test -p victory-metal --lib    → 75 passed; 0 failed; 1 ignored
cargo test -p victory-gpu --lib      → 576 passed; 0 failed; 12 ignored
```

The single `victory-shader` failure is pre-existing on this branch tip without the
halves-local change:

`emit::wave32_tests::a_branch_on_a_first_lane_read_is_not_uniform_across_the_halves`
(expects `(0, false)` barriers/exchanges, gets `(6, true)`). Not introduced here.

## Verdict

- **CONFIRMED (offline):** top listed hashes lower with **0 `xchg`**; halves-local constant
  readlane elision is correct per unit tests; metal/gpu green.
- **ASSUMED:** this change does not cut the current top compute passes' GPU ms (prediction
  ~0% on those hashes); remaining gap vs console is wave split + other work, not TGSM
  half-joins on these programs.
