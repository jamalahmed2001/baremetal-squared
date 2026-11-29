# Host follow + prep: skip unchanged (host &lt; 33)

Branch: `perf/host-follow-prep-2`  
Device: Apple Silicon (arm64 host build)

## Quoted baselines (not re-measured)

| source | wall | host | follow | prep | backend | notes |
|---|---:|---:|---:|---:|---:|---|
| run **1300** (parenc) | 333.7 | **137.1** | **55.0**† | **42.1**† | 19.6† / 12.9 | †split from run 994 prove inside hold_submit |
| run **1030** | **268** | **158** | — | — | — | — |
| run **600** | **282.5** | **224.3** | — | — | — | gpu 95.5 |
| run **994** prove | — | 182.9 | **55.0** | **42.1** | **19.6** (enc_* 13.1) | hold_submit 125.1 |

Guest scale quoted in the task: **1.7 ms**. Bar: **host &lt; 33**.

## Why follow/prep still paid (994 / 1300 class)

| term | ms (994 prove / heavy median) | What the log showed | Why the skip rule missed |
|---|---:|---|---|
| **follow** | **55.0** prove; heavy median **37.2** (n=77, hold_submit&gt;40) | `follow_check=0` with `follow_skip≈0.96M` on 58 frames (median follow **17.4**); heavy median `check=94` / `skip=620k` | `VICTORY_FOLLOW_CHANGED` skipped signature work but still **walked every title_view** to classify; miss-all page-cover (`329c100a`) helps only when dirty hits nothing; when dirty hits a few pages, classify stayed O(views) |
| **prep** | **42.1** prove; heavy median **11.1** | `encode_replay=0` on heavy world frames; `remirror` median only **0.8** inside prep | `VICTORY_ENCODE_REPLAY` required `dirty().is_empty()`; any unrelated pool map missed the Prep cache even when no followed buffer view covered dirty |

Frame lock waits: per-callsite `frame lock waits:` lines in the trace; world window for 1400 fills counts below.

## Skip rules (exact dirty ranges, not a heuristic)

### Commit 1 — `01d8a087` follow owner index

Keep `title_view_owners`: 4 KiB page → `(heap.start, view index)`. Change-only follow:

1. miss-all (page cover) → bulk `follow_skip += n`, return;
2. else signature-check **only owner candidates** of dirty pages;
3. `follow_skip += title_view_n − candidates`.

Full walk only when dirty is `Full` or `VICTORY_FOLLOW_CHANGED=0`.

Test: `follow_checks_only_owners_of_dirty_pages` (+ existing miss-all / change-only tests).

### Commit 2 — `581a8c74` encode-replay on dirty-miss-views

Encode-replay when `dirty` is empty **or** (follow-changed and not `Full` and `!dirty_hits_title_views`). Remirror still runs. Same stream fingerprint / direct-list gates as before.

Test: `encode_replay_survives_dirty_that_misses_title_views` (+ existing identical-list replay).

## Offline proof

```
cargo test -p victory-gpu --lib follow_checks_only_owners_of_dirty_pages
cargo test -p victory-gpu --lib follow_skips_walk_when_dirty_misses_every_title_view
cargo test -p victory-gpu --lib follow_changed_only_resigns_views_over_dirty_ranges
cargo test -p victory-gpu --lib encode_replay_survives_dirty_that_misses_title_views
cargo test -p victory-gpu --lib identical_list_replays_encode_prep_across_executes
```

All ok on this tip.

## Whole-frame measure (run **1400**)

arm64 `target-hostfp2-arm/.../victory`; `VICTORY_TRACE_FRAME_TIME=1`; lockf on shared `game.lock`; 360s headless. World median gate: `hold_submit>40` or `cmds>2000` when present.

| leg | run | wall | host | follow | prep | backend | encode_replay | follow_check | follow_skip | idle_frac | notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| quoted 1300 | 1300 | 333.7 | 137.1 | 55.0† | 42.1† | 12.9 | — | — | — | — | quote |
| quoted 1030 | 1030 | 268 | 158 | — | — | — | — | — | — | — | quote |
| after | **1400** | | | | | | | | | | queued |

### Pixel proof

Offline present **320/320** cited from `reports/frame-trace-replay.md` (not re-captured).  
Game f250: `runs/1400/pixels/f250.ppm` vs run 940 / 1300 when 1400 finishes.

| pair | sha256 (16) | byte_diffs |
|---|---|---:|
| 1300 vs 1400 f250 | TBD | TBD |

## Honest floor

Even with follow classify gone and prep replay on miss-dirty:

| residual under TITLE | ~ms (994 class) | Required for host &lt; 33 |
|---|---:|---|
| remirror inside prep / encode-replay | part of ~42 | change-only descriptors (store-hook / `CHANGE_PROPORTIONAL`) |
| backend encode | ~13–20 | cross-frame ICB re-execute |
| hold_sync | ~39 | change-proportional textures |
| hold_mirror | ~15 | persistent IR heaps |

If host stays ≫ 33 after 1400, name the dominant residual as the floor — follow/prep skip rules alone cannot close guest-scale.

## Status

- **CONFIRMED:** 994/1300 follow+prep diagnosis (heavy median follow 37.2 / prep 11.1 / encode_replay 0; check=0 frames still paid follow classify); commits `01d8a087` / `581a8c74` / report; unit tests green; arm64 `victory` sha16 `1ac3b32cbcca9e47`.
- **ASSUMED:** world `follow` falls when dirty≪views; `encode_replay` nonzero when dirty misses title views; host/wall fall with counts stable and f250 pixel-identical to 1300 (`a8aaf2a0a91b2ff2`).
- **BLOCKED:** after wall/host/follow/prep + f250 — run **1400** queued (`runs/1400/queue.sh`, lockf on shared `game.lock`); shared machine load1m was **20–55** with other agents' `cargo`/`victory` (2026-11-29T21:59Z). Queue still polling for load&lt;5 and no cargo/victory.
