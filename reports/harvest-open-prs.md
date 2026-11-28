# Harvest: unmerged upstream texture-sync / loader PRs into the arm64 tree

Date: 2026-11-28  
Branch: `harvest/open-prs` (from `perf/arm-gpu-attr` / `bcad5329`)  
Refs: `pr603` `pr604` `pr605` `pr610` `pr608` `pr595` `pr609` (already fetched)

World-frame host CPU is dominated by texture sync (~200 ms reading/hashing/detiling ~110 MiB). These open PRs parallelise that work on rayon (and cut a double-read). Brought in as **one commit per PR**, keeping arm host design: dense `Heap`, `frame_time`, `gpu_passes`, scalar `ContentHash`, `VICTORY_PARALLEL_HOST` / change-proportional, `scan_pace`.

## Per PR

### pr603 — hash big texture syncs on the rayon pool
- **Does:** Upstream hashed ≥1 MiB textures with `blake3::Hasher::update_rayon`.
- **Resolution:** Keep scalar `ContentHash` (Rosetta BLAKE3 was ~24% of a world frame — `reports/rosetta-hash.md`). Introduce `hash_of` at whole-texture call sites; scanner buffers big reads the same way so later ports align. Fingerprint unchanged.
- **Saves:** Upstream: multi-core blake3. Here: structural alignment; hashing already cheap via ContentHash.
- **Tests:** `hash_of_matches_content_hash_across_the_parallel_threshold`.
- **Commit:** `d4ce70af`

### pr604 — detile big textures on the rayon pool
- **Does:** `detile_changed` / `is_all_zero` for ≥1 MiB on rayon (mip/slice independent); smaller stay serial; results sorted for upload order.
- **Resolution:** Ported as-is onto our tree; added workspace `rayon`.
- **Saves:** Detile wall time across cores (~0.24 s thread-time in published TRACE).
- **Tests:** `detile_changed_parallel_path_matches_serial_level_by_level`.
- **Commit:** `65b8cad1`

### pr605 — read big texture memory chunk-parallel on the rayon pool
- **Does:** `read_into` splits >1 MiB across `par_chunks_mut`; scanner big path uses one parallel read + hash.
- **Resolution:** Ported; scanner keeps `scan_pace` and ContentHash.
- **Saves:** Read wall time of large textures (~0.5 s thread-time in TRACE).
- **Tests:** `read_into_parallel_chunks_match_the_source_byte_for_byte`.
- **Commit:** `802df373`

### pr610 — read big whole probes chunk-parallel on the rayon pool
- **Does:** Whole probes >1 MiB read chunk-parallel then one `seen()`.
- **Resolution:** Ported; test compares to `content_hash` (not blake3).
- **Saves:** Hot whole-probe copies of large textures.
- **Tests:** `probe_hash_whole_matches_content_hash_for_big_buffers`.
- **Commit:** `d3f0ca62`

### pr608 — run scanner rounds over the rayon pool
- **Does:** `scan_round` maps entries on rayon; apply under lock in one pass.
- **Resolution:** Ported with `scan_one` using ContentHash, big `read_into`, and `scan_pace`.
- **Saves:** Scanner round wall time over hundreds of watched textures (was one serial chain every 5 ms).
- **Tests:** Existing scanner/dirty tests; no new exclusive unit beyond stack.
- **Commit:** `88a8ec2d`

### pr595 — scanner hands its reads to submissions; adaptive sync threads
- **Does:** Stash scanner-read bytes (≤64 MiB/tex, 512 MiB total) for `Job::read`; adaptive sync thread count (cores−2).
- **Resolution:** Stash ported onto ContentHash + parallel `scan_one`. Adaptive count folded into `parallel_host::workers` (still gated by `VICTORY_PARALLEL_HOST`; flag-off keeps historical six).
- **Saves:** Halves reads of scanner-found changes; more prepare workers when parallel host is on.
- **Tests:** stash / eviction / job-from-stash suite; docs in `native-host.md`.
- **Commit:** `b2e0f8a6`

### pr609 — loader: bind current thread/process functions with no bridge swap
- **Does:** Direct `_victory_*` for GetLastError/SetLastError, TlsGet/SetValue, GetCurrentThread/Process(Id); lookup intercept before module tables.
- **Resolution:** Squashed the PR tip **plus** its two earlier commits on the same branch (GetLastError, Tls) into one commit. Asm + lookup + GS/registry tests are `cfg(target_arch = "x86_64")` so arm64 builds.
- **Saves:** ~370 ns GS swap each way on those hot calls under Rosetta (not a texture-sync win; independent).
- **Tests:** `direct_last_error_reads_and_writes_the_callers_gs_base`, `teb_only_functions_are_bound_direct_so_the_title_needs_no_bridge_stub` (x86_64).
- **Commit:** `86439c5d`
- **Note:** No extra open PR fetched; deps were earlier commits on `pr609` itself.

## Prove

```
export PATH="/opt/homebrew/bin:$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin:$PATH"
cargo build --release -p victory -j 6
# → Finished release in 49.72s, EXIT 0

cargo test -p victory-gpu -p victory-metal -p victory-platform -p victory-hle -- --test-threads=4
# → all ok (victory-gpu lib 615 passed / 15 ignored; victory-hle 301 + extras; victory-metal 76; platform suites)
# → EXIT 0

grep -c rewound crates/victory-metal/src/metal.rs
# → 3

ls crates/victory-metal/src/{frame_time,dense,gpu_passes}.rs crates/victory-gpu/src/native/entries.rs
# → all four present
```

**Arm binary sha256:** `30b05995799907cadef0be0c7403672a2a5993d527099d6b12a2acd26c336b0d` (`target/release/victory`)

## Pre-existing

`victory-shader`'s `wave32_tests::a_branch_on_a_first_lane_read…` fails on parent `bcad5329` too; not part of this prove set.
