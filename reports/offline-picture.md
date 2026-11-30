# Offline PICTURE arbiter

## Status

| Claim | Verdict |
|---|---|
| Present A/B flags intro-black vs fixed | **CONFIRMED** |
| Capture dumps draw/RT state (`VICTORY_TRACE_PICTURE`) | **CONFIRMED** |
| Fixture offline encode (`picture:solid-green`) matches present | **CONFIRMED** |
| Game-shader offline encode ≈ present | **BLOCKED** (no offline render PSO yet) |

Base: `fix/offline-picture` on host-mirror tip. Intro-black bar: capture without `29347a14` flush vs with it.

## Why

`check_presents` re-hashed captured `.bgra` against itself; `--replay` skipped every draw
(`skipped_non_compute`). Offline metrics (`green_total`, consecutive MAD) were blind to black
intro frames.

## Capture

```bash
CAP=.../captures/picture-<label>
VICTORY_PASSES_PER_BUFFER=8 VICTORY_TRACE_PICTURE=1 VICTORY_TRACE_RUN_PRESENT=1 \
VICTORY_TRACE_RUN=1700,32,$CAP VICTORY_GUESS_GRAPHICS=1 VICTORY_PRESENT_DRAW_TARGET=force \
# victory binary under lockf; kill after wall seconds (run-native --seconds pattern)
```

Dumps (outside repo): draw call/topology/state, root args + views, colour RT meta + ≤8 MiB
texels, vertex/index buffers. `heap=true` draws stay unrenderable offline (bindless not dumped).

## Replay

```bash
victory-metal --replay <dir> --picture [--frames A-B] [--compare-presents other] [--no-encode-draws]
```

- `--compare-presents`: per-frame MAD of two present dumps (no GPU encode).
- `--picture`: `submit_passes` for drawable draws, read back colour target, MAD vs `presents/`.
- Today only the fixture pipe `picture:solid-green` encodes; real `vertex … pixel …` lines are
  counted `skipped_shader` until offline graphics PSO creation from containers is wired.

## Bar: intro-black (`97623091` queue) vs flush fix (`29347a14`)

Captures (outside repo):

| | path | draws | indexed calls | mid present |
|---|---|---:|---:|---|
| AFTER (with flush) | `captures/picture-after-late-20261130-140232` | **288** | **256** | meanG≈69, nonzero |
| BEFORE (revert flush) | `captures/picture-before-late-20261130-140232` | **101** | **5** | meanG=0, black |

Pasted present compare (before vs after):

```
present compare: a=.../picture-before-late-20261130-140232 b=.../picture-after-late-20261130-140232
  frame=1700 mad=38.201 max=49 changed_frac=1.0000
  ...
  frame=1731 mad=107.187 max=205 changed_frac=1.0000
  summary: frames=32 mad_mean=71.881 strong_mad_gt5=32/32
```

After vs after: `mad_mean=0.000 strong_mad_gt5=0/32`.

Draw drop matches the bug (~187 fewer draws / ~251 fewer indexed in the window).

## Fixture encode (unit + CLI)

```
picture replay: draws=1 rendered=1 ... frame=1 mad=0.000 ... near_identical_lt1=1/1
--no-encode-draws: mad=85.000 strong_mad_gt5=1/1
```

Tests: `picture_replay_matches_green_present_when_draws_encoded`,
`picture_replay_flags_black_when_draws_not_encoded`,
`present_compare_flags_black_vs_green`,
`picture_draw_line_includes_rt_blob`.

## Game `--picture` on after capture (honest partial)

```
frames 1700-1702: rendered=0 skipped_shader=27
  note=no offline PSO for vertex c250a116300d1cac pixel aae8a92ad0794db5
  mad≈38 vs present (black readback vs content) — not a pass
```

**BLOCKED:** cannot claim pixel-correct offline re-encode of intro pipes yet. Capture holds RT +
draw metadata (`heap=0` for this window); missing piece is building Metal render PSOs from
shader containers + dumped formats offline.

## Commits

1. `gpu: VICTORY_TRACE_PICTURE dumps draw/RT/vertex state for offline picture`
2. `metal: victory-metal --replay --picture present MAD arbiter`
3. `docs: document VICTORY_TRACE_PICTURE and --picture replay`
4. `reports: offline picture arbiter black-vs-fixed present A/B`
