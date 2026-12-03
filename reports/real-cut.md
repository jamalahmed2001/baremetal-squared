# Real cut (post-lock-fix frame)

Branch: `perf/real-cut` (from `vibe/console-budget-footprint-639`)  
Tip before change: `475b06d4`  
Change: `5e3d6409` `VICTORY_FOLLOW_CHANGED` (default on)

## Term traced

`follow` (~71 ms on the given post-lock window; ~47–56 ms on nearby world medians):
`NativeHost::follow_title_pages` re-signs every followed heap buffer view whenever
`PoolTable::generation` bumps. Generation also bumps on `pool_created` with no mapping
edit. Signature walks and view iteration are host translation the console does not pay.

Texture path (219 MB changed / frame): still CPU read → hash → detile → `replaceRegion`.
GPU detile from the wrapped pool is the documented next cut (`docs/metal-backend.md`);
not landed here. Prep / ~89k mirrors are real title record rewrites (audit); no correct
subset without a dirty oracle (L3 out).

## What was removed (not reshuffled)

Host re-sign / remirror of followed views whose title range does **not** overlap a
`PoolTable` mapping change since the last look. Dirty ranges are recorded on
map / unmap / cut / pool release (exact host table mutations). `pool_created` alone
leaves dirty empty → skip. `VICTORY_FOLLOW_CHANGED=0` restores the full walk.
Fail-open: dirty log overflow → `DirtyRanges::Full` (walk every view).

Not a store-hook / page-write oracle (L2/L3 class).

## Offline proof

```
cargo test -p victory-gpu --lib follow_changed_only_resigns
cargo test -p victory-gpu --lib take_dirty_coalesces
cargo test -p victory-gpu --lib copied_wraps_follow
cargo test -p victory-gpu --lib copies_of_a_wrapped_view_are_followed
```

All four ok. `follow_changed_only_resigns_views_over_dirty_ranges` fails without the filter
(expects one checked / one skipped on a near remap with a far view).

## Whole-frame measure (fill after harness)

Harness: `arm-fast.sh`, budget `VICTORY_METAL_TEXTURE_BUDGET_MB=4348`,
`VICTORY_TEXTURE_DROP_TOP_MIP=1`, `VICTORY_TRACE_FRAME_TIME=1`, >150 world frames
(`draws≥1500`), quarantine (build then run).

| leg | run | n | wall | follow | follow_check | follow_skip | prep | cmds | draws | passes_c | gpu |
|-----|-----|---|------|--------|--------------|-------------|------|------|-------|----------|-----|
| before (`FOLLOW_CHANGED=0`) | TBD | | | | | | | | | | |
| after (default on) | TBD | | | | | | | | | | |

Given post-lock reference (run 404): wall **336**, draws **4549**, cmds **9163**, passes_c **107**, gpu **151**.

## Frame-aligned pixels

`VICTORY_FRAME_DUMP=f250,<ppm>` (same present index).

| pair | sha256 | bytes | byte_diffs |
|------|--------|-------|------------|
| before vs after | TBD | | |

## Status

- CONFIRMED: (fill)
- ASSUMED: (fill)
- BLOCKED: (fill)
