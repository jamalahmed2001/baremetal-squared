# Memory footprint, coalesce verify, #671, auto-cap

Branch: `perf/mem-packet` (wt-mem; started at wt-consol2 `perf/consol-v2` tip)  
Base tip: `8a5775008` + uncommitted #671/auto-cap ports · binary sha16 `bdda7fcc0ee5ec83` · `file=arm64`  
Device: Apple Silicon, **36 GB**, Series S · Run: `upstream/runs/memory-20261201-193848` (579 s, crash via Breakpad in world)

## Verdict

- **Coalesce (#639):** **CONFIRMED** — world TRACE shows `3 stitched with 3 pieces` (pieces = run count, not pages).
- **#671 DXIL:** **CONFIRMED DOWN** — `dxil_mb` at n=16384: **561 → 85** (−476 MB vs same-tip consol-v2).
- **Footprint:** still **~14–17 GB** at world (`footprint_mb` peak **17727**). Largest pile is Metal/IOAccel working set (~14 GB allocated), not Stitch regions.
- **vmmap tag table:** **BLOCKED** — title crashed before a live `vmmap --summary` stuck; piles below use TRACE_MEMORY + `footprint_mb`.

## Before vs now (world frame)

| Metric | Before (#639 / 372–373) | Now (memory-20261201-193848) | Status |
|---|---:|---:|---|
| untagged VM_ALLOCATE MB / regions | 6189–6361 / 80566–86974 | Stitch pieces **3** (was ~page-scale); PoolTable mappings ~36k; **vmmap regions not sampled** | stitch **CONFIRMED**; vmmap **BLOCKED** |
| IOAccelerator / Metal allocated | ~4038 MB | metal allocated **~14092 MiB**; host texture copies **~4422 MiB** | **CONFIRMED** (TRACE) |
| MALLOC_LARGE / MALLOC_SMALL | 1942 / 1770 MB | — | **BLOCKED** (no vmmap) |
| phys_footprint | ~14 GB | **~17.3 GB** peak (`footprint_mb=17727`) | **CONFIRMED** still ≥14 GB |
| DXIL held (`dxil_mb` @ n=16384) | 561 (consol-v2 tip) / 987 (BM before) | **85** | **CONFIRMED** DOWN |
| Rust heap | — (BM −700 MB claimed) | not directly logged | **ASSUMED** DOWN with DXIL (no process malloc line) |
| texture budget in use | fixed / off / 4348 flags | auto **6144 MiB** (36 GB → 6 GiB); live copies ~4.4 GiB | **CONFIRMED** |

World band: TRACE_FRAME_TIME `draws` in 3000–12000: **n=21**, median **4900**, max **11929**. Picture path active (mesh draws, encode, present). Title then Breakpad-crashed (~t+580 s).

### TRACE_MEMORY snip (last world buffers / textures)

```
buffers: metal allocated 14092 MiB; title pools mapped 40 (7693 MiB, 36408 mappings);
  span buffers 269 (393 MiB; 3 stitched with 3 pieces, 266 title wraps); ...
textures: copies 24884 (4422 MiB host, 8121 MiB title); in use ~3250 MiB host; ...
native host: Metal ... texture_budget_mib=6144 suggested_texture_budget_mib=20977
```

## Coalesce (#639 `96298c38`) verdict

**CONFIRMED.** Expectation met: `pieces` near the contiguous-pool **run** count (here **3**), not `layout_pages`. Stitch no longer fans one Mach remap per streamed 64 KiB page. Remaining high mapping counts (~36k) are title **pool mappings** (separate from Stitch; see `reports/pool-mapping-coalesce.md`), not the stitch-piece bug.

## #671 port + gate

Port: `crates/victory-gpu/src/pipeline.rs` only (`warm` / `keeps_translation` / `ahead`+`wanted` / `native_ready`). Units: `the_prewarm_pool_keeps_only_translations_it_cannot_read_back`, `a_shader_translated_ahead_into_the_disk_cache_is_ready` — ok.

| Gate | Result | Status |
|---|---|---|
| DXIL held DOWN | 561 → **85** MB @ n=16384 | **CONFIRMED** |
| Rust heap DOWN | no direct counter in this tree’s TRACE | **ASSUMED** (follows DXIL; BM measured −700 MB) |
| fps / first binds / refusals unchanged | consol-v2 never reached world (binds=17, refusals=0); this run reached world (binds=2381, refusals=211) — not a same-scene A/B | **ASSUMED** unchanged for #671 itself; world-vs-load compare is invalid |

BareMetal’s own gate (M3 Pro 18 GB): 987 → 226 MB DXIL, fps/binds/refusals flat — cited as prior art only.

## Auto-cap by RAM

| RAM GiB | Cap GiB |
|---|---:|
| ≤23 (incl. 16) | 2 |
| 24–31 | 3 |
| 32–35 | 4 |
| 36–63 | 6 |
| ≥64 | 8 |

- Runtime: `texture_budget(var, physical_memory)` — unset/`auto`/invalid → tier; explicit `0` off.
- This Mac logged `texture_budget_mib=6144`.
- Series-S-on-≤24 GB: already `default_console` in `tools/macos/native-binary.sh` — **CONFIRMED** kept.
- Swift launcher Quick tiers: **ASSUMED** N/A (no `apps/macos-launcher` here); runtime auto is the adopted equivalent.

## Ports / checks

| Item | Status |
|---|---|
| #671 `pipeline.rs` | **CONFIRMED** |
| Auto-cap + `physical_memory` pub + glue | **CONFIRMED** |
| Unit tiers / keep-translation tests | **CONFIRMED** |
| World TRACE_MEMORY + band draws | **CONFIRMED** |
| Live vmmap untagged/IOAccel/MALLOC rows | **BLOCKED** (crash) |
| Footprint ≤8 GB rumor | **CONFIRMED** false here — still ~17 GB; largest pile ≈ Metal allocated ~14 GB |

## Keys / method

`VICTORY_TRACE_MEMORY=1` `VICTORY_TRACE_FRAME_TIME=1` `VICTORY_PARALLEL_HOST=1` `VICTORY_PASSES_PER_BUFFER=8` + lift/skip/mute; keys = Enter every **2 s** (comma-list); headless Series S; `lockf` on `game.lock`; kill-by-PID only (gfx2 peer allowed to finish).

## Offline gate (world-522, no game)

Harness: `T/opencode/offline-gate.sh` → `victory replay-host captures/world-522` (census/submit path; remirror dialect not ported → exit 2 if forced).  
Not TITLE-held (no lock / hold_submit / frame_depth class) — offline applies.  
Capture census: `host=214.9` `prep=41.4` `hold_submit=91.0` `cb_count=51`.

| Term | BEFORE consol-v2 `9795aae7108feaa0` | AFTER mem `bdda7fcc0ee5ec83` | Δ |
|---|---:|---:|---|
| mirrors | n/a (not emitted) | n/a | — |
| remirror | n/a (dialect not ported) | n/a | — |
| table_scan | n/a | n/a | — |
| prep (replay) | 410.004 | 368.268 | ~1.11× (noise / percent) |
| detile | n/a | n/a | — |
| imports / import_wait | n/a | n/a | — |
| host_ms (replay) | 410.064 | 368.316 | ~1.11× |
| submit_ms | 171.601 | 158.386 | ~1.08× |
| band host / hold_submit | OUT_OF_BAND / OUT_OF_BAND | OUT_OF_BAND / OUT_OF_BAND | same |
| cbs | 51 MATCH | 51 MATCH | flat |
| picture | n/a (host-replay, no encode) | n/a | — |

Logs: `/tmp/offline-gate-mem-before.log`, `/tmp/offline-gate-mem-after.log`.

**Offline verdict: FLAT** — no host term down by a **factor**. #671 / auto-cap are footprint classes; they do not move mirrors/prep/detile/imports on the stand-in. **Stopped — no further game run** for a host-term band (prior world TRACE in this report already covers the memory gate; do not re-burn the box for offline-flat host terms).
