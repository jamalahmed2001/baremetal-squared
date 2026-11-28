# Port offline `--cost` GPU harness onto arm64 (`perf/arm-cost-harness`)

Date: 2026-11-28  
Branch: `perf/arm-cost-harness` (from `perf/arm-gpu-attr` @ `bcad5329`)  
Tip: `c0591bbe` (+ this report commit)  
Binary: `target/release/victory` / `target/release/victory-metal` arm64  
SHA-256 (`victory`): `3b139b7bdde215eea1e8a9a8c5fca65fdbcc6e6d7b06012ddb1e7330c2e0f0f4`  
Device for harness: Apple M3 Max (native arm64)

## Why

Rosetta RCA trees already had `victory-metal --cost` (and `--cost --uav-tex`) for offline
compute dispatch vs no-op timing and assumed traffic. The arm64 host had GPU-pass attribution
(`gpu_passes`) but not this harness, so arm could not take the same offline measurements.
This branch ports the harness only; it does not run the game.

## Port list

| Commit | Origin | How |
|---|---|---|
| `3e53ece4` ← `61e923f8` | `rca/gpu-cost` (etc.) | Cherry-pick clean. Adds `crates/victory-metal/src/cost.rs`, wires `--cost` in `main.rs`, docs. |
| `a6d599b1` ← `5667dcdb` | same line | Cherry-pick clean. Prints root/table/used bindings in `--cost`. |
| `c0591bbe` ← `210fb12b` | same line | Cherry-pick with conflict in `cost.rs`. **Took harness `--uav-tex` / traffic accounting; left ICB behind** (see below). Docs auto-merged. |

Files touched by the port: `crates/victory-metal/src/cost.rs`, `crates/victory-metal/src/main.rs`,
`docs/metal-backend.md`, `docs/native-host.md`. No `victory-gpu` host / `gfx.rs` / dense heap /
`frame_time` / `gpu_passes` / `entries` changes.

## Conflict / design decisions

### Keep arm host; harness is additive

The three source commits do not rewrite the arm Metal host. Arm markers stay:

- dense `Heap`, `frame_time`, `gpu_passes`, `entries`
- `commit_piece(..., pass_ids) -> Arc<Owed>` from `perf/arm-gpu-attr`

No wholesale take of Rosetta `gfx.rs` / ICB host path.

### `210fb12b` conflict: strip ICB from `cost.rs`

`210fb12b` sits on a Rosetta line that already included `7d25df7b` / `98c9f97a` ICB work
(`victory_metal::icb`, `--icb-cost`, `run_icb` / `probe_icb`). Arm has no `icb.rs`.

**Resolution:** finish the third cherry-pick with the final `--uav-tex` / traffic probe from
`210fb12b`, but delete the offline ICB cost helpers (`run_icb`, `probe_icb`, `noop_pso_icb`) so
the binary does not reference a missing module. `main.rs` on arm still has no `--icb-cost`
branch (never added; that lived in the ICB commits we did not port).

Left behind on purpose (same spirit as `arm-gpu-attr` leaving ICB out of the uncapped-dump
port): `icb.rs`, host ICB coalesce, `--icb-cost`, `tests/resources.rs` ICB pieces.

## Host markers after port

```
$ rg -c rewound crates/victory-metal/src/metal.rs
3

$ ls crates/victory-metal/src/{frame_time,dense,gpu_passes}.rs crates/victory-gpu/src/native/entries.rs
crates/victory-gpu/src/native/entries.rs
crates/victory-metal/src/dense.rs
crates/victory-metal/src/frame_time.rs
crates/victory-metal/src/gpu_passes.rs
```

## Prove

```
export PATH="/opt/homebrew/bin:$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin:$PATH"
cargo build --release -p victory -j 6
# Finished `release` profile [optimized + debuginfo] target(s) in ~37s
# target/release/victory: Mach-O 64-bit executable arm64

cargo test -p victory-metal -p victory-gpu -p victory-shader -- --test-threads=4
# victory-metal lib:           76 passed; 0 failed; 1 ignored
# victory-metal integrations:  7 + 9 + 15 + 23 passed
# victory-metal --bin cost::*: 4 passed (tex_extent / buf_bytes / traffic_*)
# victory-gpu:                 green (same run)
# victory-shader:              498 passed; 1 failed (see Uncertainty) — pre-existing on base
```

Game was not run. Nothing from the game landed in the repo.

## Harness on arm (kept container)

Container: `~/.cache/victory/cache/native-shaders/containers/bd7e11bfdf6e832b`  
(build-key cache sibling `2b9b0ee492e63b5c` / shared `containers/`; counts/hashes only below.)  
Command shape: `cargo run --release -p victory-metal -- --cost <container> [--uav-tex auto] --iters 8`

### Without `--uav-tex`

```
hash=bd7e11bfdf6e832b
  container_bytes=20432 dxil_bytes=39472 native_code_dwords=3088 vgprs=40 wave64=true
  native_threads=8x8x1 dxil_tpg=8x8x1 product=64
  flow: branches=22 back_edges=7 native_s_barrier≈0
  host: memory=false heap=false heap_writes=false view_addresses=false view_marks=false root_cbvs=0 root_srvs=0 root_uavs=0 user_data_dwords=8 table_slots=1
  native_cs: user_sgprs=6 thread_id_vgprs=2 lds_bytes=0
  table_entries: slot1×4
  layout: root1:Table:reg108:sgprs1:ud5
  used: Srv@slot1:lb108:str0:dw8:Table Uav@slot1:lb6:str0:dw8:Table Cbv@slot1:lb7:str0:dw4:Table Cbv@slot1:lb6:str0:dw4:Table
  user_data: i5:slot1:Table:d0
  msc: stage=8 metallib_bytes=32304
  device=Apple M3 Max
  pso: maxTotalThreadsPerThreadgroup=64 staticThreadgroupMemoryLength=0 occupancy_slots≈1
  shape groups=1x1x1 (1 groups, 64 threads)
  real 1x1x1                               min    0.051  p50    0.052  p99    0.053  mean    0.052 ms  (n=8)
  noop 1x1x1                               min    0.006  p50    0.007  p99    0.007  mean    0.007 ms  (n=8)
  shape groups=5x5x33 (825 groups, 52800 threads)
  real 5x5x33                              min    0.052  p50    0.053  p99    0.056  mean    0.053 ms  (n=8)
  noop 5x5x33                              min    0.009  p50    0.009  p99    0.011  mean    0.009 ms  (n=8)
  shape groups=32x32x1 (1024 groups, 65536 threads)
  real 32x32x1                             min    0.053  p50    0.054  p99    0.058  mean    0.055 ms  (n=8)
  noop 32x32x1                             min    0.009  p50    0.009  p99    0.009  mean    0.009 ms  (n=8)
  shape groups=128x128x1 (16384 groups, 1048576 threads)
  real 128x128x1                           min    0.126  p50    0.129  p99    0.132  mean    0.129 ms  (n=8)
  noop 128x128x1                           min    0.053  p50    0.053  p99    0.056  mean    0.053 ms  (n=8)
  shape groups=256x256x1 (65536 groups, 4194304 threads)
  real 256x256x1                           min    0.359  p50    0.360  p99    0.363  mean    0.360 ms  (n=8)
  noop 256x256x1                           min    0.190  p50    0.192  p99    0.194  mean    0.192 ms  (n=8)
```

### With `--uav-tex auto`

Same header; additionally:

```
  uav_tex=8x8 (RGBA16F) buf_slice=65536B heap_entries≈112 real_bufs=1 traffic: read≈0.13MiB write≈0.00MiB (tex_srv=1 tex_uav=1 buf_srv=0 buf_uav=0 cbv=2)
```

Per-shape traffic lines (footprint once @ p50), same iters:

| groups | real p50 ms | traffic total | implied GB/s |
|---|---:|---:|---:|
| 1×1×1 | 0.052 | ≈0.13 MiB | 2.5 |
| 5×5×33 | 0.052 | ≈0.15 MiB | 3.0 |
| 32×32×1 | 0.053 | ≈1.12 MiB | 22.1 |
| 128×128×1 | 0.127 | ≈16.12 MiB | 133.7 |
| 256×256×1 | 0.359 | ≈64.12 MiB | 187.2 |

Bindings / root / used lines match the scratch path; timings stay counts-only (no game bytes).

## Uncertainty

- **`victory-shader` lib test** `emit::wave32_tests::a_branch_on_a_first_lane_read_is_not_uniform_across_the_halves` fails on this branch tip **and** on parent `bcad5329` (zero diff under `crates/victory-shader`). Not introduced by the harness port. Rest of that lib: 498 passed with that test skipped.
- Absolute ms are M3 Max; Rosetta RCA reports used other machines — compare ratios (real/noop, traffic GB/s), not raw ms.
- `--uav-tex` traffic is an assumed once-through footprint (RGBA16F / 16 B per thread), not measured counter hardware.
- ICB offline probe (`--icb-cost`) remains Rosetta-only until a separate arm ICB port.
