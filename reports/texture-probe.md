# Hot-texture probe cost (world streaming)

## Problem

After `1f551ff3` (first contentful upload is hot — green flicker gone), a world run's
`VICTORY_TRACE_TEXTURE_SYNC` showed:

| | max textures/s | hot textures | hashing ms/s |
|---|---:|---:|---:|
| before | 107 | 27 | 93 |
| after | 9,324 | 15,040 | 1,454 |

Under the host lock, `probes of N hot textures T ms` reached **385 ms/s**. `PROBE_BUDGET` is
2 ms but a round always does at least `MIN_SYNC_HOT` (32) probes; in the world those 32 took
~300 ms. Every first contentful upload was hot for `HOT` (600) submissions.

## Offline measurement

`native::textures::tests::probe_round_cost_is_mostly_sample_reads` (arm64 debug, contiguous
backing, 5,000 hot 256 KiB textures):

```
PROBE COST (5000 hot 262144 B textures, budget 2 ms, MIN_SYNC_HOT=32):
- 32 sample reads alone: 0.252 ms (0.008 ms/probe)
- probe_round still-hot: 2.006 ms (probed 214, dirty 0)
- probe_round all-expired: 1.098 ms (keys left 0)
- probe_round 16 hot (< MIN_SYNC_HOT): 0.149 ms (probed 16)
- HashMap+Instant walk of 5000: 1.394 ms (hits 5000)
```

Where the time goes:

1. **Sample reads dominate the live round** when the hot set is above `MIN_SYNC_HOT`: the
   budgeted round hits the 2 ms wall probing ~200 textures; 32 sample hashes alone are
   ~0.25 ms offline. (`release_placed` / `keep_to_budget` / `give_up_covered` are not on this
   path when nothing is placed or over budget.)
2. **Expiry walk of 5,000** is ~1.1 ms — real, but not the live-round cost.
3. **HashMap + `Instant::now` walk** of 5,000 is ~1.4 ms — the post-`MIN_SYNC_HOT` budget
   checks are noticeable, but still secondary to samples once probes run.
4. **Hot set of 16** (below `MIN_SYNC_HOT`): **0.149 ms** — about **13×** cheaper than the
   2 ms floor. Escaping the floor is the lever.

World's ~9 ms/probe (300 ms / 32) is Rosetta + sparse title memory; the same floor applies
there. Cutting the steady hot set below 32 cuts probes per submission in proportion.

## Fix

`HOT_FIRST = 2`: a first contentful upload (`Tracked::uploads == 0` at `sync_apply`) is hot
for 2 submissions, not 600. A rewrite (or blank-then-content, where `uploads >= 1` already)
still takes full `HOT`.

Why 2 (from the numbers, not taste):

- World after the flicker fix: ~9,324 textures/s into the hot set. At ~900 submissions/s
  that is ~10 first-contentful uploads a submission.
- Steady hot set ≈ `10 × HOT_FIRST`. For `HOT_FIRST = 2` → ~20, **below `MIN_SYNC_HOT` (32)**.
- Offline, 16 hot probes in 0.149 ms vs the 2 ms floor; at world probe cost, 20 × ~9 ms ≈
  180 ms/s of submissions vs 385 ms/s at the floor — and after a streaming burst the set
  drains in 2 submissions instead of 600.
- `HOT_FIRST = 1` would also stay under 32 at R≈10, but leaves no margin if the next rewrite
  lands on the submission after the upload; 2 matches “probed soon after” for deferred
  planes without undoing the flicker fix.

Flicker path preserved:

- Deferred first-contentful plane → hot for 2 → next whole rewrite re-read (test).
- Blank-then-content → `uploads >= 1` on the contentful upload → full `HOT` (unchanged).
- Rewrite inside the short window → full `HOT` from that upload (test).

## Tests

- `a_plane_first_uploaded_with_content_is_hot_for_the_next_rewrite` (existing)
- `a_blank_plane_stays_probed_until_content_uploads` (existing)
- `a_first_contentful_upload_is_probed_inside_hot_first`
- `a_first_contentful_upload_never_rewritten_leaves_the_hot_set`
- `a_rewrite_inside_hot_first_takes_the_full_hot_window`
- `probe_round_cost_is_mostly_sample_reads`

```
cargo test -p victory-gpu
# test result: ok. 421 passed; 0 failed; 6 ignored
```

## What would falsify this

- `VICTORY_COUNT_GREEN=1` shows green through the boot movie (short window missed a deferred
  plane's next rewrite among a large hot set).
- `VICTORY_TRACE_TEXTURE_SYNC=1` in the world still shows ~15,000 hot textures or probe time
  stuck near 385 ms/s after this change (first-contentful path not taking `HOT_FIRST`, or
  almost every streamed texture is rewritten and takes full `HOT`).
- Offline: `probe_round` of 16 hot no longer cheaper than the 5,000-hot budgeted round
  (`probe_round_cost_is_mostly_sample_reads` fails).
