# Offline host-mirror replay arbiter

## Status: BLOCKED (game capture) / CONFIRMED (stress A/B)

Base: `integ/consolidated` tip (`fae31e03`) on branch `fix/offline-host-replay`.
Bad A/B tree: `fix/offline-host-replay-bad` = same substrate + revert of `1bdfb0dc`
(restores `cover_title_view_pages` / per-page title-view index from `329c100a`).

## Capture command (when lock free)

```bash
CAP=/Users/jamalahmed/Desktop/Projects/gta6-as-compat/captures/world-host-<stamp>
BIN=target-host-replay/x86_64-apple-darwin/release/victory
/usr/bin/lockf -k /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock env \
  VICTORY_PASSES_PER_BUFFER=8 VICTORY_CHANGE_PROPORTIONAL=1 VICTORY_PERSISTENT_DESC=1 \
  VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_HOST=1 \
  VICTORY_TRACE_RUN=3600,48,$CAP \
  $BIN run --execute --console series-s --headless --unimplemented zero \
  /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game/drop-in/game_scarlett_master.exe
```

Replay: `victory replay-host <cap-dir>`

## Blocker (game world capture)

Shared `game.lock` held by continuous `wt-30` track-30 proves
(`target-track30-base` / `target-track30-base-arm`, no `--seconds`). Waiter queued
at `runs/host-cap-20261130-125522`; capture dir
`captures/world-host-20261130-125448` still empty. Did not kill a game we did not start.

## Stress A/B (same capture, two trees) — CONFIRMED

Capture (outside repo, synthetic large Constant views with decoded `buffers[]`):
`/Users/jamalahmed/Desktop/Projects/gta6-as-compat/captures/host-stress-large`

| tree | remirror ms | remirrors | mirrors | mirrored_hash |
|---|---:|---:|---:|---|
| GOOD (`1bdfb0dc` O(1) `set_title_view`) | **0.841** | 64 | 1024 | `7be54623816d2b80e8a18c7ba8f79e43f0077239fdc1b558ff8cd20091b85e6e` |
| BAD (revert → `cover_title_view_pages`) | **5344.430** | 64 | 1024 | `7be54623816d2b80e8a18c7ba8f79e43f0077239fdc1b558ff8cd20091b85e6e` |

Pasted:

```
host-replay: dir=.../host-stress-large cmds=64 remirror_calls=64 remirror=0.841 remirrors=64 mirrors=1024 mirror_batches=72 table_entries_skipped=0 table_scan=64 table_clean=0 mirrored_hash=7be54623816d2b80e8a18c7ba8f79e43f0077239fdc1b558ff8cd20091b85e6e
host-replay: dir=.../host-stress-large cmds=64 remirror_calls=64 remirror=5344.430 remirrors=64 mirrors=1024 mirror_batches=72 table_entries_skipped=0 table_scan=64 table_clean=0 mirrored_hash=7be54623816d2b80e8a18c7ba8f79e43f0077239fdc1b558ff8cd20091b85e6e
```

Direction matches the game (bad ≫ good). Ratio is larger than the live ~10× because
the stress fixture remirrors eight 174 MiB views × 64 times with cache/clean forced off;
live world frames pay the tax once per remirror on the hot #258 view amid other work.

## Commits

1. `gpu: expose frame_time::value and replay dirty inject for host-mirror A/B`
2. `gpu: VICTORY_TRACE_HOST dumps remirror table records, dirty, and marks`
3. `gpu: victory replay-host drives remirror_tables offline`
4. `docs: document VICTORY_TRACE_HOST and victory replay-host`
5. `gpu: TRACE_HOST dumps decoded buffer views for offline remirror`

## What was missing before view dump

Dumped heap record bytes are `VIEW_TAG` + process-local view index. Without decoded
`(index, addr, size)` in `host.jsonl`, offline remirror never reached `set_title_view`
with a large len — counters looked live but the page-index tax was invisible.
