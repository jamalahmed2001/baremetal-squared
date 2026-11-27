# Fence-rewind port (#483 → arm64 lift tree)

## What #483 does

PR #483 (`fix/non-monotonic-metal-fences`, `0744d1a0` / harvested as `42fcd409` in `../wt-h2`) fixes D3D12 fences that **rewind or repeat** when hosted on Metal.

`MTLSharedEvent` ignores any CPU `setSignaledValue` or GPU `encodeSignalEvent` at or below its current `signaledValue`. D3D12 allows the opposite (binary `0 → 1 → 0 → 1` fences are normal). Without epochs, a rewind left the shared event at the old high-water mark, so:

- background refreshes raised the title's fence word back up,
- `SetEventOnCompletion` / `Queue::Wait` stopped waiting,
- repeated GPU signals became no-ops.

#483 tracks **MTLSharedEvent epochs** per `Fence`: monotonic advances reuse the current event; a rewind or repeat starts a fresh shared event; unsatisfied waiters are carried across epochs. Title-side `raise` becomes `sync_host` (may lower), and CPU `Signal` / host poll updates serialise under the title lock.

## How this tree differs from main / `wt-h2`

| Piece | main / `wt-h2` | this tree |
|---|---|---|
| `Fence` | epoch state + `Mutex` | was bare `Fence(Retained<MTLSharedEvent>)` |
| submit path | `new_command_buffer` / `next_piece` / multi-piece `Owed::of` | single command buffer in `submit_passes`; no piece split |
| event tracking | `gfx::track_event` for recovery wake | no `track_event`; new epochs use `dev.newSharedEvent()` directly |
| flight lock in tests | `FLIGHTS_IN_TESTS` | absent; rewind test omits it |

Cherry-pick conflicts on `metal.rs` / `gfx.rs` for those structural reasons; behaviour was ported by hand.

## What was ported

**`victory-metal`**

- `Fence` holds Epoch-0 event + `FenceState` (`epochs`, `carry_waiters`).
- `Fence::new(event, initial)`, `encode_signal`, `encode_wait`.
- CPU `signal` / `completed` / `wait` use epoch state.
- `submit_passes` waits via `encode_wait`, signals via `encode_signal`, and builds `Owed` from the encoded `(event, raw)` pairs (`Owed::of`). `Owed::new` remains a test-only helper that still recovers through Epoch-0 (`Fence.0`).

**`victory-gpu`**

- `raise` → `sync_host` (`now != value`).
- `fence_signal` returns whether the title lock ran, and `set`s under that lock.
- `fence_poll` syncs the host value (no longer returns a raised-only high-water).
- `Title::fence_value` drops `.max(initial)` so a rewind below `initial` is visible.

**Tests**

- Ported `rewound_and_repeated_fence_signals_order_work_across_cycles` (metal; no `FLIGHTS_IN_TESTS`).
- Ported `rewound_title_fences_stay_low_until_the_new_gpu_signal_completes` (gpu title_tests; helpers already present).

## Verify

```bash
export PATH="/opt/homebrew/bin:$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin:$PATH"
cargo test -p victory-metal -p victory-gpu
```

Results on this branch (native arm64):

- `victory-metal`: **all green**, including `rewound_and_repeated_fence_signals_order_work_across_cycles`.
- Fence-related gpu: `rewound_title_fences_stay_low_until_the_new_gpu_signal_completes` **ok**.
- `cargo test -p victory-gpu --lib -- --skip streams_yield_their_shaders`: **234 passed**, 1 ignored.
- Pre-existing (unrelated) failure on base `a3c2209d` as well: `pipeline::tests::streams_yield_their_shaders` (mesh/pixel stream bytes). Confirmed by stashing this port and re-running that test alone — still fails. Not part of this change.
- Under full parallel load, `texture_tests::a_texture_rewritten_whole_is_read_whole_only_now_and_then` sometimes flakes; alone it passes. Unrelated to fences.

## What would falsify it

1. CPU rewind `Signal(0)` after a higher completed value, then GPU `Signal(1)`: waiter for 1 never wakes, or `GetCompletedValue` / in-memory word snap back to the old high-water before the new GPU signal lands.
2. GPU `Queue::Signal(f, 0)` then gated `Signal(f, 1)`: consumer that waited for 1 runs before the producer, or never runs.
3. Consumer encodes `Wait(1)` before producer queues `Signal(0)` then `Signal(1)`: `Signal(0)` wakes the waiter early, or `Signal(1)` never wakes the carried waiter.
4. World run still shows ~2 s late event waits with fences that rewind/repeat — then the late waits are not this Metal swallowing bug (or another fence path bypasses epochs).
