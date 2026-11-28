# Execute group: change-proportional follow / pass build

Date: 2026-11-28  
Branch: `perf/execute-group` (from `perf/execute-gap`)  
Offline only (no game run). World medians from existing logs with the
`follow` / `group` / `resident` timers (`next-000357`, arm) and the given
run-351 residual target.

## Target (given; not re-derived)

```
execute ~201 ms  = prep 51 · gap 130 · backend 27
   gap 130 = refresh_spans 17.3 · twin 2.1 · residual 110
```

The residual is weakly tied to `cmds` — structure rebuild, not per-command alloc
(offline: owned Vec 0.13 ms vs arena 0.02 ms at 6608 cmds).

## Split of the residual (CONFIRMED from logs with the new timers)

World-ish = `execute > 150`, `cmds > 2000`, `wall < 2000`.

| Part | Run 357 med (ms) | Run 351 (no timers) | Notes |
|---|---:|---:|---|
| `follow` | **164.0** | — | **~99% of residual** |
| `group` | **3.5** | — | Pass build after twin; already cut by prep/RootArgs move + pass arena |
| `resident` | **0.1** | — | Negligible |
| `exec_drop` | (not in 357) | — | Added on `perf/execute-gap`; expect small |
| residual `gap−refresh−twin` | **165.3** | **110.0** | Run 351 lacked the split; 357 confirms residual ≈ `follow` |

Dominance rule from `reports/execute-gap.md`:

- `follow` ≥ 40 ms → change-only follow walks (**this branch**)
- `group` ≥ 40 ms → cross-frame pass fingerprint / RootArgs share (still done; `group` is already ~3.5 ms)

`corr(follow, cmds) ≈ 0.25`, `corr(follow, refresh_spans) ≈ 0.66`: generation/churn, not command count.

## Cut

### 1. `VICTORY_FOLLOW_CHANGED` (default on; `=0` full walk)

`PoolTable` records coalesced dirty title ranges on map/unmap/release (`take_dirty` /
`dirty`). `follow_title_pages` signature-checks only views overlapping those ranges;
`pool_created` alone (empty dirty) skips all views. `refresh_spans` peeks the same dirty
set and skips `covering()` for spans outside it.

Counters (`VICTORY_TRACE_FRAME_TIME=1`): `follow_check`, `follow_skip`.

Test: `follow_changed_only_resigns_views_over_dirty_ranges` — remap under one of two
views; change-only checks 1 / skips 1; full walk checks 2; same remirror outcome.

### 2. `VICTORY_PASS_FINGER` + `VICTORY_ROOT_SHARE` (default on)

- Fingerprint the kept-command cut/`same()` sequence (kinds + draw target identity). On
  match with the previous execute, reuse cached group bounds (`pass_finger`).
- `RootArgs` holds `Rc<Vec<u8>>`; equal bytes share the allocation with the previous
  frame's slot or the previous command (`root_share`).

Counters: `pass_finger`, `root_share`.

Test: `repeated_identical_list_reuses_pass_fingerprint_and_root_args` — second identical
list increments both counters; GPU words match.

## Falsifiable predictions (coordinator run)

| Change | Predicted off `execute` (world med, arm) | Confirm |
|---|---|---|
| `VICTORY_FOLLOW_CHANGED` | **60–120 ms** off `follow` (and matching drop in `execute`) when dirty pages ≪ followed views; `follow_skip` ≫ `follow_check` on warm frames | A/B default vs `=0`, same window, `VICTORY_TRACE_FRAME_TIME=1` |
| `PASS_FINGER` + `ROOT_SHARE` | **0–5 ms** off `group`/`exec_drop` (group already ~3.5 ms) | `pass_finger` / `root_share` non-zero on repeated lists |
| Combined vs run-351 residual | **~70–110 ms** off the 110 ms residual if follow was the bulk there too | World med `follow` after this branch vs 357 / residual vs 351 |

Reject if `follow_skip` stays near 0 on warm world frames (every mapping touches every
view's range, or dirty log floods to `Full` every submission).

## Prove (offline)

```
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
cargo test -p victory-gpu -p victory-metal -p victory-platform -p victory-hle -j6 -- --test-threads=4
```

```
victory-hle:      610 passed; 0 failed; 15 ignored
victory-gpu:      301 passed; 0 failed; 1 ignored
  (+ follow_changed_only_resigns_views_over_dirty_ranges ok)
  (+ repeated_identical_list_reuses_pass_fingerprint_and_root_args ok)
  (+ take_dirty_coalesces_maps_and_reports_empty_after_pool_created_alone ok)
victory-metal:     76 passed; 0 failed; 1 ignored
victory-platform:  10 + 12 passed
victory-backend:   root_share_with_reuses_the_allocation_when_bytes_match ok
```

Game was not run.
