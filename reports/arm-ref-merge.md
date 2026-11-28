# Arm64 reference-host merge: `pr437real` into `parity/main-merge`

Date: 2026-11-28  
Branch: `parity/main-merge` (worktree `../arm-merge`)  
HEAD before: `c5fd140d` (main host already merged)  
Merged: `pr437real` @ `5bd3b769` ("the code behind the lit world … to be split")

## Goal

Land the newest host from `pr437real` (~9.3k lines into `victory-gpu/src/native`, ~2.1k into `victory-metal`) on top of the arm64 lift tree, without losing lift/TEB/no-Rosetta paths.

## Conflict list and resolutions (9)

Rule: **pr437real wins for host**; **this branch wins for arm64/lift**; loader = arm64 path + pr437real change on top.

### `victory-gpu` (6) — took pr437real (then full-crate reset)

| File | Side | Why |
|---|---|---|
| `src/native/glue.rs` | pr437real + arm `hud()` | Newest host glue; re-export HUD for arm64 window title (`gpu_us = 0`) |
| `src/native/host.rs` | pr437real | Newest host |
| `src/native/list.rs` | pr437real | Newest host Binding / list |
| `src/native/memory.rs` | pr437real | Newest host |
| `src/native/mirror_tests.rs` | pr437real | Newest host tests |
| `src/native/textures.rs` | pr437real | Newest host textures |

After resolving conflicts, auto-merged non-conflict host files were still API-skewed (HEAD's `heap_access` / `ps_heap_access` vs pr437real Binding; fence/index_buffer sig drift). **Reset entire** `victory-gpu`, `victory-metal`, `victory-backend`, `victory-formats` to `pr437real`, then re-applied arm adaptations below.

### `victory-metal` (1) — took pr437real

| File | Side | Why |
|---|---|---|
| `src/gfx.rs` | pr437real | Newest metal backend (`frame_time`, dense residency hooks, etc.) |

### `victory-loader` (2) — combined

| File | Side | Why |
|---|---|---|
| `src/native/seh/mod.rs` | combined | Take pr437real `step_over` module; keep unconditional `mod dispatch` + aarch64 `raise_record_continuable` / `api` exports (pr437real gates dispatch to x86_64 only) |
| `src/native/seh/dispatch.rs` | pr437real call + cfg | Gate `step_over::step_over` call to `x86_64` so aarch64 dispatch still builds |
| `src/resolution.rs` | pr437real + arm | Take pr437real macOS-writable-before-finalize `write_together`; keep `OWN_SCALE_FLOOR` + aarch64+`VICTORY_LIFT_DIR` caveat |

## Arm64 adaptations re-applied on pr437real host

1. **`list.rs` / `object.rs` `method_sigs`**: `"iiifiii>v"` for `clear_dsv` (arm64 float-by-value COM).
2. **`glue::hud` + `native::mod` re-export**: window-title HUD; GPU µs left at 0 (`frame_time` Metric::Gpu is ns under `VICTORY_TRACE_FRAME_TIME`, not a HUD counter).
3. **Shader extras kept from this branch**: GFX10 opcode-name unit tests in `gfx10/mod.rs`; `emit/lockstep_tests.rs` wired under `cfg(test)`.

Lift crates left intact: `victory-recomp`, `victory-rt`, and arm64 `victory-hle` / loader outside the resolutions above. `host_posix/sync.rs` kept at pre-merge HEAD (pr437real's shorter WaitOnAddress fails the stripe wake test here; HEAD's is flaky only under load).

## Host land check

| Path | Present | Lines (approx) |
|---|---|---|
| `crates/victory-metal/src/frame_time.rs` | yes | 365 |
| `crates/victory-metal/src/dense.rs` | yes | 401 |
| `crates/victory-gpu/src/native/entries.rs` | yes | 165 |
| `crates/victory-gpu/src/native/**/*.rs` | yes | **39 578** total |

Also landed: `mirror_cache.rs`, `table_clean.rs`, `twin.rs`, `textures/bake.rs`, `victory-metal/residency.rs`, etc.

## Prove

```bash
export PATH="/opt/homebrew/bin:$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin:$PATH"
cargo build --release -p victory -j 6
# → Finished `release` profile … (warnings only)
```

```bash
cargo test -p victory-gpu -p victory-metal -p victory-hle -p victory-shader -p victory-platform -- --test-threads=4
```

| Package | Result |
|---|---|
| victory-gpu | **ok** (576 lib + metal/gpu integration suites green; twin flake not seen) |
| victory-metal | **ok** |
| victory-platform | **ok** |
| victory-hle | **ok with `--test-threads=1`**; under `--test-threads=4`, `host_posix::sync::tests::wait_on_address_handles_sizes_timeouts_and_isolated_wakes` sometimes times out (flake; same on HEAD sync) |
| victory-shader | **1 deterministic fail** (see below) |

### Pre-existing on `pr437real` (not introduced by conflict resolution)

`emit::wave32_tests::a_branch_on_a_first_lane_read_is_not_uniform_across_the_halves`  
expects `(barriers, exchanges) == (0, false)`, gets `(6, true)`. Reproduced on a clean `git checkout pr437real -- crates/victory-shader` tree (debug and release). Sibling wave32 tests pass.

### Not run

Game / headless title run (per brief).

## Uncertainties

- HUD still reports GPU µs as 0; wiring to `frame_time` would need a monotonic µs reader (prior macOS work used `gpu_us_total`, absent on pr437real).
- Wave32 first-lane uniformity looks like a reference-branch gap after the lit-world halves/lockstep work (`7badeaa7`); fix belongs upstream of this merge.
- `../Native-Victory-arm64-recomp` was not touched (uncommitted work preserved).
