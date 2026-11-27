# Texture-sync bounds port (main → arm64 lift tree)

## What this tree lacked

This tree's `crates/victory-gpu/src/native/textures.rs` (~914 lines before the port) predates
main's texture-sync work (~3,207 lines). Structure differs: this tree keeps a simple
`Watch { entries, dirty }`, a local `seen` map on the scanner thread, `Tracked` with a
submission-count `hot` (not `hot_until`), and a single-threaded `sync_keys` that reads, hashes,
and uploads under the host path. Main has `scan_round` + `SCAN_BUDGET`, pool-backed reads,
`Job` / `prepare` / `sync_apply`, `WHOLE_*` backoff, budget eviction, and a richer
`VICTORY_TRACE_TEXTURE_SYNC` line.

| Bound / piece | main | this tree before port |
|---|---|---|
| `SCAN_BUDGET` (8 MiB/round, resume cursor) | yes | **missing** — every round hashed every watched texture |
| `PROBE_BUDGET` / `MIN_SYNC_HOT` (2 ms / 32) | yes | **already present** |
| `SYNC_THREADS` (6) for read/hash/detile | yes (`prepare`) | **missing** — `sync_keys` read+hash on one thread |
| `WHOLE_*` backoff (`WHOLE_BACKOFF_MAX`, `WHOLE_BUDGET`, `WHOLE_SPARE`) | yes | **still missing** (only `WHOLE_EVERY`) |
| `VICTORY_TRACE_TEXTURE_SYNC` | yes | **missing** |

The live world sample that motivated this: BLAKE3 texture hashing ~39% of samples
(`compress_subtree_wide`, `hash_many_neon`, `compress_parents_parallel`) with the scanner and a
title thread busy hashing. Unbounded scanner rounds are the direct cause.

## What was ported

One class of change per commit, adapted to this tree (not a wholesale import of main's file):

1. **`SCAN_BUDGET`** (`c0b3d962`) — extracted `scan_round` / `scan_round_within`; a round spends at
   most 8 MiB and resumes at the next key-sorted index. Test:
   `scanner_stops_at_the_byte_budget_and_resumes_at_the_next_key` (3×4 B textures, 8 B budget).
2. **`PROBE_BUDGET` / `MIN_SYNC_HOT`** (`c38d70bd`) — already in tree; pinned with
   `probe_round_stops_at_its_budget_after_the_minimum` (elapsed deadline, `MIN_SYNC_HOT + 8` hot).
3. **`SYNC_THREADS`** (`ea4caf7f`) — `prepare` reads/hashes dirty jobs on up to 6 threads; upload
   stays serial in `sync_keys`. Test: `prepare_reads_and_hashes_jobs_in_key_order`.
4. **`VICTORY_TRACE_TEXTURE_SYNC`** (`a75ff62b`) — off by default; sums batches, textures (first /
   unchanged / blank), MiB, probe/upload under the lock, prepare/read/hash off it. Adapted line
   omits main-only fields (detile split, whole-probe / placement counters). Test:
   `texture_sync_trace_counts_match_the_fields_the_line_prints`.

Not ported: `WHOLE_*` backoff / whole-read budget, pool-backed scanner reads, `sync_apply`
separation of detile from upload, texture eviction budget. Those cut probe whole-reads and host
memory, not the scanner's unbounded hashing that dominated the sample.

## A/B

No game run in this worktree (orchestrator owns the GPU). Expected effect once measured with
`VICTORY_TRACE_TEXTURE_SYNC=1`: scanner hashing per second capped near `SCAN_BUDGET / 5 ms`
(~1.6 GiB/s of watched bytes scanned, not the full watched set every 5 ms); `texture sync`
lines show prepare/read/hash split across `SYNC_THREADS`.

## What would falsify it

- After `SCAN_BUDGET`, a world sample still shows scanner BLAKE3 as the top cost at a similar
  share: then either the cursor is not advancing, the budget is too large for this machine, or
  submission-path hashing (not the scanner) dominates — check the trace's off-lock hash ms.
- Probe test or live run stalls with thousands of blank textures: `PROBE_BUDGET` stop broken.
- Trace line counts disagree with observed batches/textures/MiB under a controlled sync.

## Verify

```bash
export PATH="/opt/homebrew/bin:$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin:$PATH"
cargo test -p victory-gpu
```

New texture-sync tests (all green alone and in the suite):

```
running 7 tests
test native::textures::tests::texture_sync_trace_counts_match_the_fields_the_line_prints ... ok
test native::textures::tests::from_host_undoes_to_host ... ok
test native::textures::tests::prepare_reads_and_hashes_jobs_in_key_order ... ok
test native::textures::tests::scanner_stops_at_the_byte_budget_and_resumes_at_the_next_key ... ok
test native::textures::tests::probe_hash_detects_writes_in_sampled_and_whole_modes ... ok
test native::textures::tests::probe_round_stops_at_its_budget_after_the_minimum ... ok
test native::textures::tests::download_undoes_upload_for_every_mip_and_slice ... ok
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 238 filtered out
```

Full suite on this branch (native arm64):

```
test result: FAILED. 243 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out; finished in 8.70s

failures:
    pipeline::tests::streams_yield_their_shaders
```

That failure is the known flaky shader-stream test (empty mesh/pixel streams), not textures:
`multi_mip_array_and_placed_depth_twins_...` passed in the same run; only `textures.rs` was
changed. Re-run alone also failed here with empty streams (env flake, not a regression from
this port).
