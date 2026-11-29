# Why fat compute costs ~2.6 ms/cmd on arm (GPU ~4.6× vs console)

## Verdict

**CONFIRMED:** On arm the fat CB (~60 ms / 22 cmds ≈ **2.7 ms/cmd**) is **real title work**, not a zero root-CBV spin. `VICTORY_TRACE_ROOT_VALUES` on warm world (run 441) shows healthy non-zero trip dwords (mip-chain resolutions). Offline `--cost` with that captured pattern puts the three hangers alone at **~60 ms** at the title’s `507×1×1` — matching the in-game fat CB. No host producer fix is indicated; inventing constants would be wrong.

## Arm reproduction (run 441)

Harness: `arm-fast.sh`, bin `target-gpu4x/release/victory`, budget 4348, `DROP_TOP_MIP`, `TRACE_GPU_PASSES=1`, `TRACE_ROOT_VALUES=…`, `FRAME_DUMP=f250`. Warm window **n=1535** frames with `gpu>80`.

| metric | p50 (warm) |
|---|---:|
| wall | **360.8 ms** |
| gpu | **151.7 ms** |
| host (`guest_host`) | **221.6 ms** |
| fat CB `cmds=22` | **60.3 ms** → **2.74 ms/cmd** |

Fat membership (unchanged vs run 375): first-hash `08aeb5e5…`, hangers `2a9c` / `53ec` / `6962` at `tpg=64 groups=507×1×1`, `d95f`/`6d05` at `15×270`, `af1d` at `15×540`, etc.

`VICTORY_PASS_TIMING` unused (no counter boundary on this device).

## Root CBV on arm (rejects Rosetta zero-spin as the arm cause)

Sample `root CBV values` (slot 2, `readable=true`, `nonzero_u32=24`) — trip fields only:

| hash | trip dwords | values (hex) | meaning |
|---|---|---|---|
| `d95f` | 20–21 | `1e0`, `10e` | 480×270 |
| `08ae` | 44–45 | `1e0`, `10e` | 480×270 (not early-out) |
| `2a9c` / `6962` | 36–37 | `f0`, `87` | 240×135; dword **42 = 0** |
| `53ec` | 32–33 | `f0`, `87` | 240×135; dword **42 = 0** |
| `6d05` | 36–37 | `f0`, `87` | prelude only |

Run 358’s “inline constants non-zero” did **not** dump these Descriptor CBVs; that left arm unexplained. This dump closes it: **not all-zero pages**.

## Candidate mechanisms (predictions → results)

### A. Descriptor / zero-CBV stall

**Predict:** if trip dwords were 0, fat drops from ~2.6 → ~0.5 ms/cmd and frame GPU 151 → ~100 after fill (Rosetta-class).

**Result: REJECTED on arm.** Trip dwords non-zero; fat stays **60.3 ms**. Offline captured-CBV hangers still **~16–22 ms** each @ **0.7 GB/s**.

### B. Table ready-flag spin (`buffer_load` until dword == 1)

Hanger ISA: 64K-capped loop waiting for a table buffer word `== 1`, then large `s_buffer_load_dwordx16` body. Extent from CBV is `A×B−1` with A,B = 240×135.

**Predict:** if zero table flags owned the bill, `--buf-fill u32:1` drops hanger 507 from ~22 → ≪2 ms.

**Result: REJECTED as dominant.** Captured CBV + `buf-fill zero` vs `u32:1`: **21.8 vs 21.5 ms** (`2a9c`); same for `53ec` / `6962`.

### C. Wave64 emulation (2 host simdgroups / console wave)

Hangers report `wave64=true`; `08ae`/`d95f`/`6d05`/`af1d` are native wave32. Prior top-hash check: no `xchg` tax.

**Predict:** at most ~2× on hangers → fat 60 → ~30, GPU 151 → ~121 — still ≫33.

**Result: NOT primary.** Even a perfect wave64 host leaves ~3.7× vs console on this CB.

### D. Occupancy / tpg

PSO: hangers `maxTotalThreadsPerThreadgroup=64`, `occupancy_slots≈1`; title `tpg=64` matches. No over-tpg.

**Result: contributing ceiling, not a discrete bug.**

### E. Redundant translated reads

Many `s_buffer_load_dwordx16` in the hanger body; offline traffic floor only **~15 MiB** while burning **~20 ms** → **ALU/loop bound**, not Mac bandwidth.

**Result: signature of real (expensive) shader work on this GPU, not a missing cache fix with a measured lever.**

## Proven cause

The title’s fat compute CB spends ~60 ms on arm because the three wave64 hangers at **507 groups** with **240×135** CBV dims each take **~16–22 ms** offline under the captured constant pattern (sum ≈ fat CB). Sibling buffer-array pipes add a few ms (`d95f` ~1.8, `08ae` ~8.5 with captured words, `6d05` ~3.4, `af1d` ~5.2) but hangers dominate. Root CBVs are populated; the Mac runs this work ~4.6× slower than the console’s GPU budget for the same scene.

**No whole-frame fix** of the “gpu+wall down, draws/cmds/passes unchanged, pixel-identical” form was proven — there is no false-zero producer to repair. A valid outcome per the brief.

## Offline captured-CBV table (M3 Max)

| hash | groups | cbv | buf | p50 ms | GB/s |
|---|---|---|---|---:|---:|
| `2a9c` | 507×1×1 | captured | zero | 21.8 | 0.7 |
| `2a9c` | 507×1×1 | captured | u32:1 | 21.5 | 0.8 |
| `53ec` | 507×1×1 | captured | zero | 21.8 | 0.7 |
| `6962` | 507×1×1 | captured | zero | 16.0 | 1.0 |
| `d95f` | 15×270×1 | captured | zero | 1.8 | 36.5 |
| `08ae` | 15×270×1 | captured | u32:1 | 8.5 | 7.5 |
| `6d05` | 15×270×1 | captured | u32:1 | 3.4 | 18.9 |
| `af1d` | 15×540×1 | captured | u32:1 | 5.2 | 49.3 |

Contrast (prior): `d95f` `--cbv-fill zero` → 6.8 ms @ 9.4 GB/s; `u32:1` → 0.16 ms @ 405 GB/s. That lever is real offline but **does not describe arm in-game CBVs**.

## Whole-frame / pixel

- **Before/after fix:** N/A — no producer change. Baseline warm gpu p50 **151.7**, wall **360.8**, fat **60.3**.
- Frame dump `f250` fired during boot (`frames=250`, early present); not used as a warm pixel oracle. No A/B pixel delta without a code change.

## Harness note

`victory-metal --cost` gained `--cbv-fill words:hex,…` (replay TRACE lines) and `--buf-fill zero|u32:N` (table scratch). Tests: `cbv_fill_parses_and_writes_dword_patterns`.

## Status line

**CONFIRMED:** arm fat ≈60 ms/22 with non-zero root CBV trip dwords; hangers @507 + captured 240×135 dominate (~60 ms offline); zero-CBV and table `buf-fill` levers rejected for arm; GPU 151.7 / wall 360.8 / 2.74 ms/cmd; cause = title compute running slow on this Metal GPU (wave64 hangers, occupancy≈1, stall-class loops), not a missing constant producer.
