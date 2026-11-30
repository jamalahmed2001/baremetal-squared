# The world-host regression: `remirror` 32 -> 312, and its fix

## Symptom

The world's host cost was ~10x the good state, with the same work. Measured, one machine, one
window, draws 3000-6000 (median):

| build | remirror ms | wall ms | fps |
|---|---:|---:|---:|
| `4a9559a4` (the good state, run 1030) | 32 | 316 | 3.16 |
| `+gpu-33` | 31 | 270 | 3.71 |
| `+prep-ahead-2` | 33 | 290 | 3.45 |
| `prep+ICB` (`f6c3bc54` alone) | 39 | 350 | 2.86 |
| `prep+follow` (`329c100a` alone) | 296 | 542 | 1.84 |
| `perf/wall` tip | 312 | 572 | 1.75 |
| **fixed (`1bdfb0dc`)** | **14** | **205** | **4.87** |

Every work count is unchanged across the range (`remirrors` ~7 800, `device_mirrors` ~19 000,
`mirror_batches` ~10 000, `table_scan` ~8 800, `table_cleaned`, `table_entries_skipped`). Only the
**time** moves. So it is a per-operation cost, not more work.

## Cause

`329c100a` ("skip follow walk when dirty misses every title view") added a page-keyed index
(`title_view_pages`, later plus `title_view_owners`) so `follow_title_pages` could early-out when
dirty misses every followed view. `set_title_view` maintains that index, and **`set_title_view`
runs on the mirror hot path** (a call per remirror, from `mirror_record`/`mirror_quick`). Its
`cover_title_view_pages` walks `len / 4 KiB` pages on every call:

```rust
for at in (start..stop).step_by(0x1000) { *pages.entry(key).or_insert(0) += 1; ... }
```

The #258 G-buffer views are hundreds of MB, so one call is thousands of map operations, twice
(remove + add) — tens of millions per frame. The commit's aim (avoid a ~55 ms per-frame follow
walk) was right; the index's maintenance cost dwarfed it by ~10x.

## Fix (`1bdfb0dc`)

`set_title_view` is O(1) again — no per-page index. The dirty-overlap question is answered by
scanning the (few) followed views' 16 KiB ranges (`dirty_title_view_candidates` on the trees that
carry it; `dirty_hits_title_views` scanning ranges elsewhere). That runs once per follow / submit,
not per mirror. Behaviour is unchanged: both `mirror_tests` oracles still pass
(`follow_skips_walk_when_dirty_misses_every_title_view`,
`follow_checks_only_owners_of_dirty_pages`).

Fixed tree: `remirror` 14 ms, `wall` 205 ms, **4.87 fps** — below the old 32 ms, because the old
code still paid the maintenance on some paths.

## Intro

Verified clean on the fixed build, offline metrics: `green_total = 0` for every second of the intro
(no green flicker), and consecutive-present MAD 0.0-1.9 with `changed_frac = 0.0000` over frames
1700-1900 (no tear).

## Still open

`kIOGPUCommandBufferCallbackErrorTimeout` at ~frame 3100 (the base dies the same way at ~4300) —
a GPU command-buffer timeout despite `VICTORY_PASSES_PER_BUFFER=8`. A stability item.
