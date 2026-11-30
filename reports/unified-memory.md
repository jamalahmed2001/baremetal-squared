# Unified memory default

Branch: `perf/unified-memory-default`  
Base: `perf/wall` @ `5af3a6ca`  
Commits: `3e563f69` (metal Shared flips) · `d037a554` (docs) · _(this report)_  
Binaries: before sha16 `ada207b054a0f524` · after sha16 `1e442502b15b64e7`  
Harness: `runs/unified-memory/` (outside repo) · logs `next-001914` / `next-001915`

## Mac fact

On Apple Silicon, `MTLStorageModeShared` **is** unified memory: CPU and GPU read the same bytes, no copy.
`MTLStorageModePrivate` is GPU-only and needs a staging copy to get data in or out.
Policy: anything we can share, we share by default; every remaining copy is removed or justified.

## Audit table (resource → class → why)

| Resource | Site | Class | Why |
|---|---|---|---|
| Title pool wrap | `metal.rs:814`, `:843`, `gfx.rs:1577` | **shared (zero-copy)** | `newBufferWithBytesNoCopy` + Shared over title pages |
| Stitch span wrap | `metal.rs:843` | **shared (zero-copy)** | remap aliases then NoCopy; no byte copy |
| Host / recovery buffer | `metal.rs:871` | **shared** | CPU fills, GPU reads |
| Descriptor heap | `gfx.rs:1012` | **shared** | CPU mirrors IR entries |
| Static sampler table | `gfx.rs:1292` | **shared** | CPU writes sampler IDs |
| GPU-detile linear gather | `gfx.rs:1589` | **shared + copy** | ephemeral linear buffer; GPU blit tiled→linear→texture |
| Buffer texture view | `gfx.rs:1791` | **shared** | view over Shared buffer |
| Host `MTLTexture` (create) | `gfx.rs:1918` | **shared** | may get `replaceRegion` / GPU detile |
| Texture-over-memory | `gfx.rs:2000` | **shared** | buffer-backed |
| Depth debug readback | `gfx.rs:2622` | **shared** | CPU reads after blit |
| Gate stats | `metal.rs:520` | **shared** | CPU zeros / reads |
| Present green probe | `present.rs:459` | **shared** | CPU reads pixel samples |
| Efficiency probe | `efficiency.rs:178` | **shared** | offline tool |
| ICB root staging | `gfx.rs:4637` | **shared** | CPU writes roots |
| Format-conversion blit scratch | `gfx.rs:3876` | **shared** (was Private) | GPU-only rows; Shared is the default |
| Gate output buffer | `gfx.rs:4394` | **shared** (was Private unless fails-trace) | GPU writes gated records; Shared always |
| Residency unit-test buffer | `gfx.rs:6152` | **shared** (was Private) | mode-agnostic test |
| Rectangular-clear RT scratch | `gfx.rs:4817` | **private (justified)** | GPU-only render target; no CPU map |
| Compute ICB | `icb.rs:89` | **private (justified)** | Metal ICB command storage; no CPU map |
| Sampled tiled → host texture | `upload_texture_runs` | **copy (structural)** | GFX10 swizzle ≠ Metal; linear host texture required |
| CPU detile fallback | `VICTORY_GPU_DETILE=0` / wrap fail | **copy** | gather + `replaceRegion`; default is GPU blit |
| Alias BC↔plain | `Title::alias_copy_list` | **copy (justified)** | one Metal texture cannot show both |

## Gaps made Shared

| Change | Commit |
|---|---|
| Gate output buffer always Shared | `3e563f69` |
| Format-conversion blit scratch Shared | `3e563f69` |
| Residency test buffer Shared | `3e563f69` |

Unit: `gfx::owed_tests::a_stop_empties_the_residency_sets` ok.

## Switches (not StorageMode)

| Switch | Default | Keep? | Notes |
|---|---|---|---|
| `VICTORY_COPY_FULL` | **on** (`=0` off) | **keep on** | Remakes host textures with all mips when a GPU copy names a missing level. Picture (T1). Documented in `docs/native-host.md` + `docs/outfit-notes.md`. |
| `VICTORY_PLACED_SHARE` | **off** (`=1` on) | **keep off** | Would share one host texture across placed views of GPU-written memory (cuts duplicate `metal_mb`). T2 crashed the title. Documented; enable only after a crash-free prove. |

## Texture path (structural copy)

Console tiled layout cannot be sampled as a Metal texture. Cheapest correct form already exists:

1. Wrap title pages (`NoCopy` Shared) — no byte copy of the pool.
2. GPU blit `Layout::runs` into a linear Shared buffer.
3. GPU blit linear → host `MTLTexture` (Shared).
4. Commit blit CB; title CB GPU-waits (`MTLSharedEvent`).

Redundant if re-enabled: CPU `Layout::detile` + `replaceRegion` (`VICTORY_GPU_DETILE=0`).  
Not redundant: the linear Metal-side texture. A future compute detile writing the texture directly could drop the intermediate linear buffer; not done here.

## Before / after (intro, `VICTORY_PASSES_PER_BUFFER=8`)

Env: `victory-manual.env` + `VICTORY_TRACE_FRAME_TIME=1` + `VICTORY_TRACE_MEMORY=10` + `VICTORY_METAL_TEXTURE_BUDGET_MB=4348` + `VICTORY_SHOTS=<dump>,30,4`. Lock held. Storepatch foreign victory cleared before start (`QUEUE3 quiet 23:48:22Z`).

| | before (`ada207b0…`) | after (`1e442502…`) |
|---|---|---|
| log | `next-001914.log` | `next-001915.log` |
| run length | 156.1 s (rc=3, GPU timeouts) | 240.7 s (timer TERM) |
| last frame | 2322 | 2638 |
| fps median | 29.9 | 29.9 |

### `metal_mb` / `copies_recorded` at matched frames

| frame | before metal_mb | after metal_mb | before copies | after copies |
|---:|---:|---:|---:|---:|
| 64 | 3140 | 3140 | 0 | 0 |
| 128 | 3140 | 3140 | 0 | 0 |
| 256 | 3140 | 3140 | 0 | 0 |
| 512 | 3140 | 3140 | 0 | 0 |
| 1024 | 10077 | 10077 | 0 | 0 |
| 1536 | 10141 | 10143 | 0 | 0 |
| 2048 | 11440 | 11585 | 11 | 11 |

Early frames: **identical**. Late frames drift once GPU timeouts hit the before leg (rc=3); not a StorageMode signal. Title wraps remain the zero-copy path (`0 stitched` on before; after later had `3` stitch pieces / `954` title wraps as the run went further).

Flipping short-lived Private→Shared was never expected to cut world `metal_mb` — those scratch buffers are tiny vs host texture copies (~4 GiB). The real duplicate-texture lever remains `VICTORY_PLACED_SHARE` (blocked on T2 crash).

### Pixel proof

| shot | result |
|---|---|
| `s0000.ppm` (480×270) | **identical** |
| `s0030` / `s0060` / `s0090` / `s0120` | DIFF (timing / before GPU-timeout death) |
| screencapture `sc-20`… | DIFF (same) |

`s0000` matches. Later presents diverge because before died on GPU timeouts at 156 s while after ran the full 240 s — not attributed to Shared flips (those buffers are never present-sampled). Clean same-length A/B not obtained on this box tonight.

## Verdict

| Claim | Status |
|---|---|
| Audit complete; Shared is the default everywhere the Mac can share | **CONFIRMED** |
| Gate + format scratch flipped Private→Shared; RT clear + ICB stay Private with justification | **CONFIRMED** |
| `VICTORY_COPY_FULL` on / `VICTORY_PLACED_SHARE` off, documented | **CONFIRMED** |
| Texture path: structural linear copy; GPU detile is the cheapest correct form; CPU path redundant when detile works | **CONFIRMED** |
| `metal_mb` / `copies_recorded` flat at matched early frames | **CONFIRMED** |
| World `metal_mb` down from this change | **ASSUMED** flat (scratch ≪ texture host); not a win lever |
| Present pixel-identical across full intro | **BLOCKED** (before GPU-timeout death; `s0000` identical only) |
| Default-on `VICTORY_PLACED_SHARE` | **BLOCKED** (T2 crash) |
