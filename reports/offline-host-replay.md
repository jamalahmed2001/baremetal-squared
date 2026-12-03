# Offline host-mirror replay arbiter

## Status: CONFIRMED (stress A/B + real world capture A/B)

Base: `integ/consolidated` tip (`fae31e03`) on branch `fix/offline-host-replay`
(tip includes `425d109a` decoded buffer views).
Bad A/B tree: `fix/offline-host-replay-bad` = same substrate + restore of
`cover_title_view_pages` / per-page title-view index from `329c100a`
(`8e8d6fdc`), plus cherry-pick of `425d109a`. Only `host.rs` differs.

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

## World capture A/B — CONFIRMED

Capture: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/captures/world-host-141833`
(279541 `host.jsonl` lines, frames 2400–2667). Binaries: arm64 release
`target-host-replay-good` (branch tip) vs `wt-mirror-bad/target-host-replay-bad`
(`fix/offline-host-replay-bad` @ `c472c8e1`).

| tree | remirror ms | remirrors | mirrors | mirror_batches | table_scan | table_clean | mirrored_hash |
|---|---:|---:|---:|---:|---:|---:|---|
| GOOD (O(1) `set_title_view`) | **3122.169** | 279541 | 10476334 | 355545 | 406707 | 0 | `3888ef159c346adde3026f692c1d3c64b0fe98bf50cc3b9f8512f586e3c9d690` |
| BAD (per-page `cover_title_view_pages`) | **144242.914** | 279541 | 10476334 | 355545 | 406707 | 0 | `3888ef159c346adde3026f692c1d3c64b0fe98bf50cc3b9f8512f586e3c9d690` |

Pasted:

```
host-replay: dir=.../world-host-141833 cmds=279541 remirror_calls=279541 remirror=3122.169 remirrors=279541 mirrors=10476334 mirror_batches=355545 table_entries_skipped=0 table_scan=406707 table_clean=0 mirrored_hash=3888ef159c346adde3026f692c1d3c64b0fe98bf50cc3b9f8512f586e3c9d690
host-replay: dir=.../world-host-141833 cmds=279541 remirror_calls=279541 remirror=144242.914 remirrors=279541 mirrors=10476334 mirror_batches=355545 table_entries_skipped=0 table_scan=406707 table_clean=0 mirrored_hash=3888ef159c346adde3026f692c1d3c64b0fe98bf50cc3b9f8512f586e3c9d690
```

Direction matches the game (bad higher). Offline ratio ≈ **46×** (vs live ~10×):
replay forces cold state (`table_clean=0`, mirror cache off, pending_mirror reset
every command), so the page-index tax is paid fully each remirror. Same
`mirrored_hash` / mirrors / batches proves the trees remirror the same work;
only the `set_title_view` cost differs.

### Relative arbiter caveat (honest)

`table_clean=0` / `table_entries_skipped=0` means the replay reconstructs **cold**
state. It is a **relative** A/B arbiter, not an absolute match to the game's
counters.

- May conclude: direction (bad remirror ≫ good) and that mirrored payload is
  identical (`mirrored_hash` equal).
- May **not** conclude: absolute remirror ms, or that offline remirror equals the
  live `VICTORY_TRACE_FRAME_TIME` remirror on the same window (live pays cache /
  clean / warm title-view index state the replay deliberately clears).

## Prior blocker (game world capture) — resolved by capture elsewhere

Earlier waiter on shared `game.lock` (`runs/host-cap-20261130-125522`) was
superseded; this prove used the existing `world-host-141833` capture (no new
game run).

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
