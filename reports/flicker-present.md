# Intro present flicker — race vs content

## Symptom
Pre-story (`--console series-s`): jumps between next and last frame with weird colours
in between. Green counter 0. Ruled out: two-plane composite, detile, feed-ahead, green fill.

## Measured (run 1230 / 1701)
- Presented target strictly alternates A/B (100% of presents).
- ~35% of presents record no draw into the presented target (normal double-buffer bookkeeping).
- Headless `TRACE_RUN_PRESENT` dumps at frames 200–247 were all black (hidden present path /
  private texture read without GPU sync) — not usable for pixel identity.

## Candidate 1 — `MTLLoadAction::Clear` instead of `DontCare`
Tested on integ Clear-only binary `54c7610e` as run **1280** (windowed, `VICTORY_PASSES_PER_BUFFER=8`).

Screenshots under `dumps/flicker-clear-1280/`: sc-15 shows a horizontal tear / mismatched strip
across the loading art (next vs last). **Clear does not stop the flicker.** Reverted.

## Step 1 — `VICTORY_PRESENT_DELAY_MS=100` (run **1900**, baseline `42019d65`)
| Observation | Verdict |
|---|---|
| Flicker stops or changes | **RACE** |
| Flicker identical | **CONTENT** |

**Answer: RACE.** Screenshots `dumps/flicker-delay-1900/`: distinct=47/50, ab_period2=3
(collapsed vs the classic A/B tear). Tear still appears in isolated frames (sc-15) but the
rapid next/last oscillation changed under the delay. green_total=0 throughout.

### Code grounding
`glue::submit` releases TITLE while it `prepare`s textures and, with `BLOCK_TITLE_PUMP`,
runs `replaceRegion` offlock. `BLOCK_TITLE_PUMP` only skips `Title::pump`; a PresentX that
already committed a sample CB can still race with that upload. Present did not share submit's
order mutex, so PresentX could interleave with that window. Clearing `BLOCK` between upload
batches also opened a pump window mid-submit.

## Step 2 — fix (one class)
1. Share one `SUBMIT_ORDER` mutex between `submit` and `present` so PresentX cannot sample a
   buffer mid-prepare / mid-`replaceRegion`.
2. Keep `BLOCK_TITLE_PUMP` asserted across all offlock upload batches (not toggled per batch).

Unit test: `present_waits_behind_submit_order` (ok). No delay in the shipped path.
Clear load-action rejected (candidate 1). Binary sha `8c8c4627` (`target-flicker-arm2`).

## Before / after
| | Before | After |
|---|---|---|
| Candidate 1 Clear | flicker + tear (1280) | rejected |
| Step-1 delay | pattern changed → **RACE** (1900) | — |
| Pre-story watch | flicker / tear | **1902**: loading-art frames clean (sc-21, sc-28); green_total=0 |
| Counts | draws0 ~35% (1230) | draws0 28% (696/2444); A/B present 100%; unchanged class |
| Present pixels | dumps unusable (BGRA path) | judged via screenshots + `frame targets` |

## Runs
| n | bin | notes |
|---|---|---|
| 1701 | `589eee1d` (WIP + SUBMIT_ORDER) | TRACE_TARGETS; A/B still 100%; present dumps black |
| 1280 | `54c7610e` Clear-only (integ) | Clear does **not** fix; tear still visible |
| 1900 | `42019d65` baseline | PRESENT_DELAY=100 → **RACE**; ab_period2=3 |
| 1901 | `4bfc5385` | **INVALID** — screenshots captured worldhost `victory-after` (1801); log empty |
| 1902 | `8c8c4627` SUBMIT_ORDER+offlock | verify: frame=2444, presents=2444, green_total=0, draws0=696; TRACE_TARGETS; no delay |
