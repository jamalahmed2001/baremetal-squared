# Execute gap: split the 130 ms, then stop rebuilding passes

Date: 2026-11-28  
Branch: `perf/execute-gap` (from `perf/execute-cost`)  
Offline only (no game run). World medians below are from existing logs
`main-next-000348` / `next-000351` (same window as `reports/execute-cost.md`).

## Target (given; not re-derived)

```
execute ~200 ms (arm):
  prep      51
  gap      130   <- execute - prep - backend
  backend   27
```

Gap is 63% of arm `execute`, weakly correlated with `cmds` (r ≈ 0.14).

## Split of the 130 ms (world med, arm run 351)

World-ish = `execute > 150`, `cmds > 2000`, `wall < 2000` (n = 877).

| Part | ms (med) | Source | Notes |
|---|---:|---|---|
| `refresh_spans` | **17.3** | log | Already timed |
| `twin` | **2.1** | log | Need/walk only; `Twin::copy` blit build sits in `group` after this branch |
| **residual** `gap − refresh − twin` | **110.0** | log | Was opaque |
| `follow` | **ASSUMED** | timers new | Early-outs on unchanged pool generation; signature walks ~60–90 µs when deduped (`memory.rs`). Residual↔`refresh_spans` r ≈ 0.59 when churn is high |
| `group` (pass build, after twin) | **ASSUMED** | timers new | Grouping + `Dispatch`/`Draw`/`Pass` (+ twin blit ops) |
| `resident` | **ASSUMED** | timers new | `make_resident` over prep buffer refs |
| `exec_drop` | **ASSUMED** | timers new | Drop of prep/pass/`RootArgs` still inside `execute` |

Offline release microbench (arm, `rustc -O`, 6608 cmds × 3 buffer refs): building + dropping
**owned** `Vec` resources med **0.13 ms**; one **arena + slices** med **0.02 ms**. So pure
allocator traffic for `resources` Vecs is **≪ 1 ms** of the 110 ms residual — the gap is not
“malloc of empty Vecs”. The new `follow` / `group` / `resident` / `exec_drop` fields on
`VICTORY_TRACE_FRAME_TIME=1` are what a coordinator world run must read to replace ASSUMED.

Why residual tracks `cmds` only weakly: world `cmds` already sit in a narrow band (med 6608,
σ ≈ 2300) while generation/churn moves `refresh`/`follow`, and pass rebuild is a large
near-fixed walk of structures that mostly did not change.

## Cut: `VICTORY_PASS_REUSE` (default on; `=0` restores per-command `Vec`)

Evaluated, not assumed: stop allocating a fresh `resources: Vec<&Buffer>` per kept command.

1. `BufRefs<'a, B>` — `Owned(Vec)` for tests / one-offs, `Slice(&[...])` for the host.
2. `NativeHost::execute` fills one `res_arena` and hands each `Dispatch`/`Draw` a slice;
   `pass_reuse` counts them.
3. `group` starts **after** twin; `exec_drop` times end-of-execute drops.
4. Equivalence: `identical_dispatches_borrow_pass_arena` — 64 identical affine dispatches,
   `pass_reused ≥ 64`, GPU words match the owned-`Vec` path.

Cross-frame pass fingerprint reuse and change-only `follow` walks are **not** in this change
(next levers once the new timers name the ASSUMED bands).

## Falsifiable predictions (coordinator run)

| Change | Predicted off `execute` (world med) | Confirm |
|---|---|---|
| Pass arena (`VICTORY_PASS_REUSE`) | **0–5 ms** off `group`+`exec_drop` (allocator only; offline ~0.1 ms at 6608 cmds) | A/B default vs `=0`; `pass_reuse` ≈ kept cmds |
| If `group` ≥ 40 ms with reuse on | Gap is not Vec-per-cmd — next: twin blit build, RootArgs drop, or cross-frame pass fingerprint | Read `group` / `exec_drop` |
| If `follow` ≥ 40 ms on warm world frames | Next: follow only ranges the pool table changed (shortcut in `follow_title_pages`) | Read `follow` |

## Prove (offline)

```
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
cargo test -p victory-gpu -p victory-metal -p victory-platform -p victory-hle -j6 -- --test-threads=4
```

```
victory-hle:      606 passed; 0 failed; 15 ignored
victory-gpu:      301+ passed; 0 failed (+ identical_dispatches_borrow_pass_arena ok)
victory-metal:     76 passed; 0 failed; 1 ignored
victory-platform:  10 + 12 passed
```

Game was not run.
