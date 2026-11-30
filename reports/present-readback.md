# Present readback — objective flicker/tear metric

## Verdict
**CONFIRMED** present dumps are non-empty and colour-correct.  
**ASSUMED** layer format in-game is `BGRA8Unorm` (Metal raw `80`); sRGB/10-bit paths are covered by unit tests.  
**ASSUMED** consecutive-frame MAD at presents 1800–1847 (boot movie) shows no tear spikes before or after `c0ee60e3` — that phase is smooth content change, not the loading-art flicker window. Early window 400–447 is uniformly black (pre-content), so it cannot judge tear.

## Format fix
`Surface::read_last` no longer refuses non-`BGRA8Unorm` drawables.

1. **Convert** BGRA/RGBA 8-bit (linear or sRGB) and packed `BGR10A2` / `RGB10A2` to SDR BGRA8 (10-bit uses the same Reinhard+sqrt shape as target dumps). Unknown formats log once and return `None`.
2. **Stage before `presentDrawable`**: Core Animation owns the drawable afterward; a post-present blit was always black. The present CB blits the drawable into a shared buffer first; `read_last` waits on that CB.
3. Unit tests: solid red on `BGRA8Unorm_sRGB`; solid blue on `BGR10A2Unorm`; unpack helpers; existing blend test still green.

Commits on `fix/present-readback`:
- `f16ef9ea` convert sRGB / 10-bit
- `57d6a74d` wait present CB (insufficient alone)
- `0b30f5e1` stage before `presentDrawable` (the real black-dump fix)

In-game log: `present readback: drawable format format=80` (= `BGRA8Unorm`).

## Runs (same phase, quiet lock)
| n | label | bin sha16 | window | presents | notes |
|---|---|---|---|---|---|
| 2530/2531 | before3/after3 | `0548451759bf2a3c` / `677b44ccfb38fc0d` | 400–447 | 48/48 | all black, unique=1 |
| 2540/2541 | before-1800/after-1800 | same bins | 1800–1847 | 48/48 | non-black, unique=48 |

`before*` = readback + **no** `SUBMIT_ORDER` / offlock hold (revert of `c0ee60e3` race fix).  
`after*` = readback + flicker fix. Intro: 240 s killer, `VICTORY_TRACE_RUN_PRESENT=1`.

## Consecutive-frame delta (1800–1847)
Subsampled MAD (every 16th pixel); `large_gt5` = pairs with mean abs channel delta > 5.

| | before (no SUBMIT_ORDER) | after (`c0ee60e3`) |
|---|---|---|
| unique hashes | 48 | 48 |
| transitions | 47 | 47 |
| mad_mean | 0.597 | 0.661 |
| mad_p50 / p90 / p99 | 0.599 / 0.639 / 0.672 | 0.661 / 0.692 / 0.702 |
| mad_max | 0.690 | 0.715 |
| large_gt5 | **0/47 (0%)** | **0/47 (0%)** |
| changed_frac_mean | 0.013 | 0.020 |

Both sides look like a coherent movie: every frame distinct, small consecutive deltas, **no** tear-sized spikes. That neither confirms nor disproves the loading-art flicker fix; it confirms the metric is live.

Window 400–447: mad_mean 0, all zeros — not usable (black presents).

## Bar check
| bar | result |
|---|---|
| Dumps non-empty | **CONFIRMED** (48× 1920×1080 BGRA) |
| Solid colour correct | **CONFIRMED** (unit tests) |
| Before/after delta shows flicker fix | **ASSUMED blocked on phase** — movie window has no large_gt5 on either side; loading-art window not yet pixel-scored |

## How to re-run
```bash
# after binary: target-present-after/release/victory
# before: wt-present-before without SUBMIT_ORDER, same readback
VICTORY_TRACE_RUN=1800,48,<dir> VICTORY_TRACE_RUN_PRESENT=1
# then: dumps/present-readback/consec_delta.py <dir>/presents
```
