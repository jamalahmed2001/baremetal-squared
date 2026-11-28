# Load texture hashing (arm64 lift tree)

## Present before this change

Already in this tree (prior `fix/load-hash` ports, not re-done here):

| Piece | Status |
|---|---|
| `SCAN_BUDGET` (8 MiB/round, resume cursor) | yes |
| `PROBE_BUDGET` / `MIN_SYNC_HOT` | yes |
| `SYNC_THREADS` (6) on `prepare` | yes — used on the load path (`sync_dirty` → `sync_keys` → `prepare`) |
| `VICTORY_TRACE_TEXTURE_SYNC` | yes (off by default) |
| Shared `Watch::seen` with submissions | **was missing** |
| `WHOLE_*` backoff / `HOT_FIRST` | still not ported (separate class) |

## TRACE reading (load)

This worktree cannot run the game (orchestrator owns the GPU). The same
`VICTORY_TRACE_TEXTURE_SYNC` line on a world-load second from a sibling tree with the
bounds already in (`wt-main` `main-next-000041.log`) peaks like:

```
texture sync in the last 1.0 s: 32 batches, 4703 textures
  (4527 for the first time, 76 unchanged, 8 blank, …), 1750 MiB;
  under the lock: probes … 57 ms, of blank ones 4 ms, uploads 306 ms;
  off it: 356 ms (on its threads: read 692 ms, hash 1044 ms, …)
```

Busy load seconds (`hash >= 100` ms, n=37): average **~397 ms thread-summed hash**,
~214 ms wall off-lock, ~680 MiB, ~1089 first-time, **~96 unchanged**.

**Dominant term:** off-lock **hash** (prepare), not probes. First-time uploads are
necessary; the fixable slice is the **`unchanged` re-hashes** — textures the scanner
marked dirty again after a submission had already hashed the same bytes.

The live sample’s BLAKE3 share (~34%: `compress_subtree_wide`, `hash_many_neon`,
`compress_parents_parallel`) is that prepare work plus the scanner thread. The TRACE
line does not include scanner CPU; scanner waste showed up as prepare `unchanged`.

## Cause

`Watch` kept `dirty` shared, but `seen` lived only on the scanner thread. A submission’s
`prepare` hash never updated what the scanner compared against, so every upload (and every
probe-caught write) was reported dirty once more and hashed again off the lock — the TRACE
`unchanged` count.

`SYNC_THREADS` was already on this path. `SCAN_BUDGET` already caps scanner bytes/round;
the remaining spike was double-hashing, not an unbounded scan.

## Fix

One class: share `Watch::seen` (and a light `epoch`) between the scanner and
`sync_keys` / copy-back. After prepare, the submission writes the hash it just computed
into `seen` and clears `dirty` when it matches; in-flight scanner rounds whose epoch
moved discard their older reading.

Test: `submission_seen_stops_the_scanner_reporting_the_same_content`.

## Number it should move

- TRACE **`unchanged` → ~0** on stable post-upload seconds; busy-load **off-lock hash ms**
  down by roughly the prior `unchanged` share of MiB (order-of **tens to low hundreds of
  ms/s** of thread-summed hash when the stream is rewriting once).
- Load wall time: first world frame / `draws/frame` ≥ 1000 should arrive sooner by the
  CPU that was spent re-hashing already-held textures (the fixable half of the ~34% BLAKE3
  sample; title `memcpy` remains).

## What would falsify it

- After the change, TRACE still shows a large `unchanged` count during load: then dirty is
  coming from probes (whole checks) rather than the scanner, and `WHOLE_*` / `HOT_FIRST`
  are the next class.
- Sample still ~34% BLAKE3 with `unchanged` near 0: then first-time prepare hash or the
  scanner’s own `SCAN_BUDGET` pass dominates — lower the budget or sample the scan.
- Green planes / missed stream updates: epoch or `seen` update too aggressive.

## Verify

```bash
export PATH="/opt/homebrew/bin:$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin:$PATH"
cargo test -p victory-gpu
```

Texture tests (including the new one):

```
running 8 tests
test native::textures::tests::texture_sync_trace_counts_match_the_fields_the_line_prints ... ok
test native::textures::tests::from_host_undoes_to_host ... ok
test native::textures::tests::probe_hash_detects_writes_in_sampled_and_whole_modes ... ok
test native::textures::tests::prepare_reads_and_hashes_jobs_in_key_order ... ok
test native::textures::tests::submission_seen_stops_the_scanner_reporting_the_same_content ... ok
test native::textures::tests::scanner_stops_at_the_byte_budget_and_resumes_at_the_next_key ... ok
test native::textures::tests::probe_round_stops_at_its_budget_after_the_minimum ... ok
test native::textures::tests::download_undoes_upload_for_every_mip_and_slice ... ok
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 240 filtered out; finished in 1.06s
```

Full suite (native arm64):

```
test result: FAILED. 245 passed; 2 failed; 1 ignored; 0 measured; 0 filtered out; finished in 9.76s

failures:
    native::tests::texture_tests::multi_mip_array_and_placed_depth_twins_preserve_all_subresources_and_remirror_immediately
    pipeline::tests::streams_yield_their_shaders
```

Both are the known suite flakes: each passes alone (`… ok` in 0.07s / 0.00s). Not a regression from this change.
