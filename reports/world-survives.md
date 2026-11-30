# World survives — assertion queue through the world band

Branch: `fix/world-survives`  
Base: `integ/consolidated` @ `76125e7e` + `fix/dual-source-blend` @ `013a36eb`  
Binary: `target-survive/release/victory` sha `adcffc2ec40e7770`

## Assertion queue

| # | Word / assert | Fix | Cleared past | Prove |
|---|---|---|---|---|
| 1 | `CB_TARGET_MASK` → Metal `writeMask(0xe)` on `RGB9E5Float` | `Format::metal_color_write_mask` clamps partial → All for RGB9E5 only (`db9dd9d6` / integ via `fix/guessed-write-mask`) | frame 2375 (run 2000 death) | CONFIRMED — 2701/2702/2800/2801: zero `writeMask(0xe)` |
| 2 | `CB_BLEND*_CONTROL` = `f1010f01` → `Src1Color`/`Src1Alpha` on RT1+ / MRT | `Blend::without_second_source` + single-attachment `needs_dual_source` (`6a777662`) | frame ~2220 | CONFIRMED — 2701 Abort on Source1; 2702/2801: zero Source1 / Dual-source |
| 3 | *(no further Metal pipeline assert)* | — | — | CONFIRMED on 2801: zero `MTLRenderPipelineDescriptor` / `validateWithDevice` hits through frame 2624 |

Unit tests already on tree: `rgb9e5_write_mask_clamps_partial_to_all`, `dual_source_factors_demote_to_first_source`.

## Survive prove (this branch)

| Field | 2800 | **2801** |
|---|---|---|
| env | `PASSES_PER_BUFFER=8` `COUNT_GREEN=1` | same |
| load at launch | ~19 (Spotlight storm; mds STOP'd) | ~16 decaying → ~6 |
| last frame | 2493 | **2624** |
| rc | 3 (title Breakpad after GPU timeout cascade) | **143** (900 s TERM) |
| Metal pipeline asserts | 0 | **0** |
| GPU Timeout lines | many | 5 |
| world frames (`draws≥3000`) | 15 (then title exit) | **61** (held to TERM) |

2800 is a noisy false death under load; 2801 is the quiet-enough survive.

## World band (run 2801)

Definition: `frame time` rows with `draws≥3000`. First such row is before the first `kIOGPUCommandBufferCallbackErrorTimeout`; the rest are after.

### First world frame (pre-timeout) — cleanest sample

| metric | value |
|---|---:|
| wall | **632.4** ms |
| host (`lock_held`) | 587.7 |
| gpu | 97.0 |
| prep | 242.1 |
| remirror | 208.0 |
| encode_replay | 0 |
| draws | **3242** |
| miss_cold / stale / uncacheable / empty / foreign | 863 / 1876 / 11522 / 9 / 3189 |

`wall ≈ host` here (`max(host, gpu) = host`); far above 33 ms. Do **not** read this as 30 fps.

### Held band after first GPU timeout (n=60, to TERM)

| metric | median |
|---|---:|
| wall | **7157.8** ms |
| host | 6545.9 |
| gpu | 57.8 |
| prep | 6345.1 |
| remirror | 6311.1 |
| encode_replay | 0 |
| draws | **4003** |
| miss_cold / stale / uncacheable / empty / foreign | 1100 / 1518 / 17438 / 392 / 4372 |

Draws stay in the heavy band; wall is remirror-dominated after GPU timeouts poison the frame (host ≫ gpu). Cadence under `VICTORY_COUNT_GREEN=1`: `green=0` / `partly_green=0` / `green_total=0` for every `present pacing` line; late `longest_ms` 9–23 s.

### All world rows (n=61)

| metric | median |
|---|---:|
| wall | 7145.9 |
| host | 6494.1 |
| gpu | 59.7 |
| prep | 6270.5 |
| remirror | 6233.9 |
| encode_replay | 0 |
| draws | 3997 |

## Status

- CONFIRMED: Metal write-mask and SRC1/MRT asserts fixed and absent through a 900 s TERM at frame 2624 with `draws` med ~4000; queue items 1–2 are done; no third Metal pipeline assert appeared.
- CONFIRMED: world band is reachable and the process keeps going (2801 rc=143). Measured first-world wall 632 ms; held-band wall ~7 s after GPU timeouts.
- ASSUMED: remapping SRC1→SRC and RGB9E5 partial→All are Metal-legal stand-ins for title intent (no paired pixel A/B this session).
- ASSUMED: post-timeout remirror inflation is fallout from `kIOGPUCommandBufferCallbackErrorTimeout` (fence/memory waits), not a new guessed register word.
- BLOCKED: a steady sub-second world band like historical run 1030 (wall ~270) — GPU timeouts still punch holes; that is the next performance/correctness problem, not another Metal `validateWithDevice` assert.
