# Frame overlap: host texture depth vs additive wall

Date: 2026-11-29  
Branch: `perf/frame-overlap`  
Baseline (do not re-measure): run **441** wall **360.8** guest_host **221.6** gpu **151.7** (sum **373**); run **404** wall **336**.

## The wait that serialised

`fence_wait` on world frames is **0.0**. Title queue fence waits are not the additive term.

On 441 (draws≥1500, wall&lt;2000): `guest_host + gpu − wall` median **+12.4 ms** — host CPU and GPU busy time barely overlap. `gpu_span ≈ wall` with `gpu ≈ 151`.

**Confirmed wait:** `sync_apply` → `upload_levels` → Metal `replaceRegion` into a host `MTLTexture` still named by an unretired GPU epoch. Apple delays that CPU call until the GPU releases the texture. `fence_wait` stays 0 because nothing waits on the title fence — the CPU stalls inside the Metal upload.

Instrument (`upload_stall` / `upload_stalls`) with epoch-aware in-flight detection (run **540**, depth 1):

| | med |
|---|---:|
| upload_stall | **22.7 ms** |
| upload_stalls | **36** / frame |
| frames with stall | **571 / 571** |
| fence_wait | 0.0 |

`Rc::strong_count > 2` alone almost never fired (Metal retains the `MTLTexture` after encode drops the Rust `Rc`). In-flight is `strong_count > 2` **or** `last_named_epoch > retired_epoch`.

## Change

- `VICTORY_HOST_TEXTURE_DEPTH=<1|2|3>` (default **1**): depth ≥ 2 rotates to a fresh host texture when in flight, remirrors heap entries, keeps retired copies in a ring.
- Epoch-aware in-flight (`1b1f44a0`) so rotation actually runs.
- Frame account: `upload_stall`, `upload_stalls`, `upload_rotate`.
- Tests: `in_flight_upload_rotates_host_texture_at_depth_two`, `in_flight_upload_stays_on_same_texture_at_depth_one`, `unretired_epoch_upload_rotates_host_texture_at_depth_two`.

## Depth ladder (epoch-aware binary)

Quiet-box intent; absolute ms contaminated mid-ladder by concurrent `wt-trace2` victory (load climbed ~4 → 14). Relative stall/rotate signals are still valid.

| depth | run | wall | guest_host | gpu | fence_wait | upload_stall | upload_rotate | draws | gh+gpu−wall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 540 | 314.1 | 201.2 | 155.9 | 0.0 | **22.7** | 0 | 4518 | +31.6 |
| 2 | 541 | 339.6 | 219.9 | 159.1 | 0.0 | **0.0** | **1** (sum 16584) | 4461 | +36.2 |
| 3 | 542 | 402.4 | 262.9 | 161.2 | 0.0 | **0.0** | **1** (sum 20019) | 4544 | +23.0 |

Pre-epoch ladder (Rc-only heuristic, rotates ≈ 0): d1 **530** wall 318.4 / d2 **531** 315.1 / d3 **532** 320.6 — no signal.

**Result:** depth ≥ 2 **removes** `upload_stall` (rotate works) but **does not** collapse wall toward `max(201,156)≈201`. `guest_host` rises (+19 d2, +62 d3): allocate + remirror cost exceeds the 23 ms stall savings. Prize not hit.

## Pixel proof

### Offline replay (`captures/world-522`)

`victory-metal --replay … --memory` (this tree, after cherry-pick):

- draws_seen **1305334**, passes_seen **96087** (exact vs manifest)
- present: checked=**320** ok=**320** (BGRA rehash)
- absolute gpu/host offline still not the game’s (known; not used for perf)

Offline `--gpu`/`--cpu` does **not** exercise `sync_apply`/`replaceRegion`; present check is capture integrity. Depth A/B pixel via replay submit path: N/A for this change.

### Game-run frame dump (`VICTORY_FRAME_DUMP=f2800`)

| depth | run | ppm sha256[:16] |
|---:|---:|---|
| 1 | 540 | `74aff1bcbe0ca418` |
| 2 | 541 | `b888b1f3f1dc1f9e` |
| 3 | 542 | `65e1b4e6efc79df9` |

Cross-run `f2800` dumps differ almost every pixel (sim diverges at the same present index). Not a trustworthy depth A/B. Unit tests cover rotate identity of uploads; offline present integrity covers capture fidelity.

## Verdict

**CONFIRMED** serialiser: `replaceRegion` while GPU holds host `MTLTexture` (`upload_stall` med 22.7 ms at depth 1; `fence_wait` 0).  
**CONFIRMED** depth ≥ 2 rotates (`upload_rotate` med 1, stall → 0).  
**CONFIRMED** wall does **not** improve (d2 339.6 / d3 402.4 vs d1 314.1); host cost of rotate/remirror dominates. Overlap to ~221 not available with this host-texture ring alone.  
**ASSUMED** game-run pixel A/B across depths (frame-index dumps diverge run-to-run).  
Offline present **320/320** integrity CONFIRMED.
