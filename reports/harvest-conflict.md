# Harvest conflict: nested texture fan-out blew `sync_prepare` ~80×

Date: 2026-11-28  
Branch: `harvest/open-prs`  
Prior: `reports/harvest-open-prs.md`, `reports/arm-parallel.md`, `docs/native-host.md` ("Texture sync without the host's lock")

## Measured failure (game; not re-run here)

| | wall | sync_prepare | hold_sync | fps |
|---|---:|---:|---:|---:|
| baseline (351) | 509 | 74 | 42 | 1.96 |
| harvest (360) | 7567 | 5986 | 841 | 0.13 |

`sync_prepare` 74 → 5,986 ms (n=46 world frames). Direction solid; magnitude soft.

## Mechanism (with numbers)

**Duplicate nested fan-out — not CHANGE_PROPORTIONAL, not a bad `ContentHash`.**

Two independent schemes were both live after the harvest:

| Scheme | Where | Fan-out |
|---|---|---|
| Across-texture (this tree) | `textures::prepare` / probe reads | up to 6 std workers (or `VICTORY_PARALLEL_HOST` → cores−2) |
| Within-texture (harvest #604/#605/#610) | `read_into`, `is_all_zero`, `detile_changed`, whole `probe_read` | rayon `par_chunks` / `par_iter` for ≥1 MiB |

`Job::read` on each prepare worker called `read_into` → `par_chunks_mut(1 MiB)`. Each chunk takes `PoolTable::read_mapped_with`, which briefly holds the **shared** pool-map mutex, then copies. Nesting schedules ~`prepare_threads × rayon_pool` concurrent chunk tasks onto one map lock (and, in-game, onto the same cold title pages / compressor).

Offline model (`native::parallel_host::tests::harvest_nested_fanout_loses_to_one_scheme`), release, 16×~1.5 MiB jobs + map-lock/chunk:

```
across=… peak=0   within=… peak=3..4   nested=… peak=4..13
within/across wall ≈ 5–6×
```

Evidence:

1. **Peak concurrency:** across has 0 within-rayon tasks; nested peak exceeds within-only peak (oversubscription of chunk tasks).
2. **Wall shape:** for many mid-size jobs, across-texture workers beat single-worker+rayon (~5–6× in the model). Matches the pre-harvest design that held `sync_prepare` at ~74 ms.
3. **Warm-memcpy-only** (no map lock) did *not* reproduce nested losing — nested even looked slightly faster. The lock (and in-game VM/compressor) is what makes nesting toxic; pure CPU memcpy hides it.

Not the cause:

- **`VICTORY_CHANGE_PROPORTIONAL`:** only shrinks the job set; does not introduce a second pool. Same flags on baseline vs harvest.
- **`hash_of` / ContentHash:** harvest #603 correctly routes through scalar `ContentHash` (not blake3 rayon). Fingerprint tests pass. Four-lane ContentHash (~15 GiB/s) lives on `perf/fast-hash` / `3e22be9d`, not on this harvest parent (`bcad5329`); not part of the regression.
- **Scanner `par_iter` across textures:** one level of rayon, nest-aware with within-rayon when that mode is chosen; kept. The blow-up is std prepare workers × within-rayon.

`hold_sync` 42 → 841 ms rides along: oversubscription stalls the submit path and stretches apply; not a separate apply bug.

## Fix

One scheme at a time, switchable:

| `VICTORY_TEXTURE_PARALLEL` | Owner | Behaviour |
|---|---|---|
| unset / other (default) | **AcrossTextures** | prepare keeps 6 / `PARALLEL_HOST` workers; within-texture rayon paths inert |
| `within` or `rayon` | **WithinTexture** | prepare uses 1 worker; within-texture rayon (and probe rayon) on |

Code: `parallel_host::texture_parallel` / `within_texture_rayon` / `prepare_threads`; gates in `read_into`, `is_all_zero`, `detile_changed`, whole `probe_read`; probe std fan-out only in across mode.

Default is **AcrossTextures**: offline across beats within on the world-shaped job mix, and it restores the pre-harvest prepare shape that measured ~74 ms `sync_prepare`. Harvest rayon remains available behind the switch (and its unit tests force `within`).

Stash / adaptive worker count / scanner across-texture rayon / TEB binds stay.

## Prediction (falsifiable)

On the same arm world path as the table above, with default env (no `VICTORY_TEXTURE_PARALLEL`):

- `sync_prepare` returns to the same order as baseline (**tens of ms**, not thousands) — specifically **&lt; 3× baseline’s 74 ms** on a comparable n≈46 world-frame sample.
- `hold_sync` likewise back near baseline order (**&lt; 3× 42 ms**).
- World fps back above **1.0** (baseline 1.96).

Confirm with the same TRACE / frame_time aggregation used for the 351 vs 360 table (no game bytes in the log quote — ms and counts only).

If default-across is still bad, try `VICTORY_TEXTURE_PARALLEL=within` once; if both single schemes stay near the harvested nested numbers, the harvest texture PRs do not pay on this tree and should be dropped (revert #604/#605/#608/#610 within-texture bits; keep stash/TEB as desired). That is a valid outcome — not claimed from offline data alone.

## Prove (offline)

```
cargo test -p victory-gpu -p victory-platform -p victory-hle -- --test-threads=4
# harvest_nested_fanout_loses_to_one_scheme, within_mode_forces_one_prepare_worker,
# read_into / detile / probe_hash rayon path tests (forced within) — ok
```
