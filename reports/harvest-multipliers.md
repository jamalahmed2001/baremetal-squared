# Harvest: measurable macOS multipliers from pragyaangaur/VIctory-macOS

Date: 2026-11-30  
Branch: `harvest/mac-multipliers` @ `ship/v2` base `2b5f904e`  
Fork source: shallow clone at `/private/var/folders/.../T/opencode/fork-src` (tip `ac81d1a`); class origin on GitHub `pragyaangaur/VIctory-macOS` **#689** `75fa4b88` (`perf(gpu): compose quick descriptor sync with disjoint spans`) and `ray_skip.rs` (cool_fox lineage noted in their module docs). Licence: GPL-3.0 (same as ours).

Verdict key: **CONFIRMED** (ported + tests / measured), **ASSUMED** (already here / equivalent), **BLOCKED** (not measured or missing path).

---

## Their claimed gain (quoted)

From their `docs/m5-pro.md` round A on an M5 Pro (Wine + D3DMetal, Series X, settled cell):

```
QUICK_SYNC + DISJOINT_SPANS + CENSUS_FAST   -5.4% frame (297.6/292.5 -> 281.9/276.5 ms)
    from shorter heap syncs: the slots' "noting it" step 18.8 -> 14.7 ms, the loop 8.7 -> 7.0 ms
    draws/dropped/warnings unchanged; no black/zero-draw frame
```

Heap sync + list steps: 38.5/35.5 → 33.2/28.5 ms.

---

## 1. `VICTORY_QUICK_SYNC` (off by default)

**Upstream:** `crates/victory-gpu/src/census_maps.rs`, `descriptor/host/quick.rs`, bindless Hashing/`RangesMap`; #689 `75fa4b88`.

**Port:** `census_maps.rs` (fold hasher + `maps`/`views` parse); bindless slots/ranges use `Hashing`/`RangesMap` when `maps`; `HostHeap::sync_slots` prepare-ahead when `views` (full per-page Create*View dedupe / StagingHeap path **not** ported — our HostHeap has no that batch).

**Our band:** **BLOCKED** — another agent's `victory` held the machine (`wt-parenc`); did not start a second game. Native Metal `hold_sync`/`sync_prepare` are texture sync, not Wine bindless heap sync → expect **no-gain** on a native band even when free.

**Tests:**

```
test census_maps::tests::quick_sync_env_parsing ... ok
test census_maps::tests::standard_hashing_matches_random_state ... ok
test census_maps::tests::fold_hasher_avalanche_and_uniqueness ... ok
test census_maps::tests::ranges_map_hash_matches_tree_under_randomized_workload ... ok
```

**Verdict: CONFIRMED** (maps + prepare-ahead wired, unit tests green). **BLOCKED** (in-game band). Views dedupe class **ASSUMED** partial.

---

## 2. `VICTORY_DISJOINT_SPANS=1` (off by default)

**Upstream:** `ranges.rs` `coalesce_intervals` / `MERGE_GAP_BYTES=256KiB` / `MAX_INTERVALS_PER_COPY=16`; bindless `CopySpans`; #689.

**Port:** same helpers on our `ranges.rs`; bindless refresh spans coalesce when on (envelope when off). Kept their Mac-oriented gap rationale in comments.

**Our band:** **BLOCKED** (same exclusive). Native path does not use bindless → expect **no-gain** on native `hold_sync`/`sync_prepare`.

**Tests:**

```
test ranges::tests::disjoint_spans_switch_is_off_unless_exact_one ... ok
test ranges::tests::coalesce_keeps_wide_gaps_and_caps_interval_count ... ok
```

**Verdict: CONFIRMED** (module + bindless spans). **BLOCKED** (band).

---

## 3. `VICTORY_CENSUS_FAST=1` (off by default)

**Upstream:** `census_fast.rs` (`UnorderedIndex` + `SnapshotCache`); bindless `widened_writes_into`; #689.

**Port:** `census_fast.rs`; bindless maintains UAV index + `widened_writes_into` with generation cache. Our tree has no Wine three-channel widening barrier consumer on the hot native path — API ready for the Windows/Wine build.

**Our band:** **BLOCKED**. Expect **no-gain** on native texture band.

**Tests:**

```
test census_fast::tests::tracks_added_replaced_cleared_empty_and_high_slots ... ok
test census_fast::tests::invalidation_releases_removed_copies_immediately ... ok
test census_fast::tests::missing_invalidation_is_detected_by_equivalence_check ... ok
test census_fast::tests::random_mutations_match_full_scan_and_hit_cache ... ok
test census_fast::tests::concurrent_readers_observe_linearizable_snapshots ... ok
```

**Verdict: CONFIRMED** (module + registry wiring). **BLOCKED** (band / no native widening consumer).

---

## 4. `VICTORY_RAY_SKIP` (unset = activate+shadow)

**Upstream:** `ray_skip.rs` (cool_fox idea; their own code). Fixes white ray flashes when BVH is held back; also a speed dial.

**Port:** `ray_skip.rs`; `pipeline::shader` notes containers; native `dispatch` / `DispatchX` / indirect compute skip when builder is off and the pipeline matches. Announce beside `VICTORY_BVH_BUILDER`. Ambient cross-tests dropped (we have no `ambient_set`); name-prefix check kept.

**Our band:** **BLOCKED** (exclusive). Picture / speed A/B not run. Default matches theirs (unset leaves activate+shadow out while builder is held — our default).

**Tests:**

```
test ray_skip::tests::the_switch_names_its_parts ... ok
test ray_skip::tests::unset_is_the_activation_and_the_shadow_rays ... ok
test ray_skip::tests::the_default_line_says_how_to_turn_it_off ... ok
test ray_skip::tests::programs_are_known_by_name ... ok
test ray_skip::tests::ambient_program_names_are_never_left_out ... ok
test ray_skip::tests::the_lines_say_what_is_left_out ... ok
```

**Verdict: CONFIRMED** (class on native dispatch path, tests green). **BLOCKED** (band + picture arbiter).

---

## 5. `docs/macos.md` bug list (after the switches)

| Their item | Ours | Verdict |
|---|---|---|
| Masked / 256-bit stores → Rosetta hang | `victory-loader` `masked.rs` / wide-stores; `docs/macos.md` | **ASSUMED** already here |
| Host view heaps + `Host::quiet` | `descriptor/host.rs` `fill_null` + quiet | **ASSUMED** already here |
| Mesh > 32 KiB hangs queue | `VICTORY_MESH_FIT` / `MESH_OVER_LIMIT`; native-host.md | **ASSUMED** already here |
| Deferred UAV→SRV prelude | Wine/D3DMetal `VICTORY_GPU_SPLIT_UAV_SRV_PRELUDE` | **BLOCKED** (Wine path; not native) |
| `clwb` write-back loops | `seh/signal.rs` `clwb_loop` | **ASSUMED** already here |
| `WINEMSYNC` / D3DMetal cache / `NtReadVirtualMemory` | Wine | skipped (not ours) |

No new shared-crate bug ported in this harvest.

---

## Summary

| Class | Their claim | Our band | Tests | Verdict |
|---|---|---|---|---|
| QUICK_SYNC | part of −5.4 % | BLOCKED (exclusive; native likely no-gain) | 4 ok | CONFIRMED port / BLOCKED band |
| DISJOINT_SPANS | part of −5.4 % | BLOCKED | 2 ok | CONFIRMED port / BLOCKED band |
| CENSUS_FAST | part of −5.4 % | BLOCKED | 5 ok | CONFIRMED port / BLOCKED band |
| RAY_SKIP | M1 Max: no gain (speed); flash fix | BLOCKED | 6 ok | CONFIRMED port / BLOCKED band |
| macos.md bugs | — | — | — | ASSUMED already / Wine skipped |

`cargo test -p victory-gpu --lib -- census_maps census_fast ray_skip ranges::` → **22 passed; 0 failed**.

No push. No game killed.
