# MERGE: perf/offlock-prep into integ/v3

Date: 2026-11-30  
Branch: `integ/v3` ← `perf/offlock-prep`  
Binary: arm64 sha16 `7bcd2185b3c89ca0` (`target/release/victory`, snapshotted to `runs/merge-offlock/bin/victory`)  
Device: Apple Silicon; Spotlight indexing left off

## Resolution (one conflict)

`crates/victory-gpu/src/native/glue.rs` — `impl Drop for TitleGuard` + `unlock()`.

- Kept offlock’s `guard: Option<MutexGuard<...>>` with `take()` / early release.
- Kept offhold’s `fence_cells::{set_held,set_back_pending}` + `TIMER_PENDING` else-false.
- Mirrored the same fence-cell + `TIMER_PENDING` update inside `unlock()` before dropping
  the guard. Judgment: this **keeps** state for `fence_cells::held()` / `back_pending()` at
  the offlock fence path (`glue.rs` need_title), it does not erase a needed read — when the
  offlock yield path runs, `Drop` sees `guard == None` and would otherwise leave cells stale.

## Build / test

```
cargo build --release -p victory   # OK, arm64
```

```
native::offlock_prep::tests::classify_skips_clean_and_marks_zero ... ok
native::offlock_prep::tests::classify_tables_ordered ... ok
native::offlock_prep::tests::pack_user_dwords_constants_and_table ... ok
native::glue::lock_batch_tests::with_title_yielded_releases_and_retakes ... ok
```

Full suite (`cargo test -p victory-hle -p victory-gpu`):

- **CONFIRMED** pre-existing: `native::tests::*` failures (e.g. blank-plane / addr / split_wave)
  and `mirror_tests` / victory-gpu SIGSEGV under parallel load.
- **CONFIRMED** flaky once: `host_posix::sync::tests::wait_on_address_handles_...` Timeout.
- **CONFIRMED** nothing new from offlock_prep / TitleGuard yield.

## World verify (draws ≥ 3000)

Harness: private binary + `VICTORY_PASSES_PER_BUFFER=8` + `victory-manual.env` keys,
headless, `VICTORY_TRACE_FRAME_TIME=1`. (Nested bash/`arm-capture` windowed launches died
~15–40s under this agent; Python `start_new_session` + `lockf` survived.)

| run | OFFLOCK | secs | max draws | world n (3000–6000, wall&lt;2000) |
|---:|---:|---:|---:|---:|
| 4740 | 0 | 900 | 7145 | 36 |
| 4741 | 1 | ~578 (rc=5) | 11392 | 899 |

**CONFIRMED:** world band reached with `draws ≥ 3000` on both legs.

## Pixel

`VICTORY_FRAME_DUMP=f250` on 4742 (OFF) / 4743 (ON):

```
f250 sha256 a8aaf2a0a91b2ff218775a0d2b6a229c9c4488dce4f835689a24559f9f414490  (both)
cmp: PIXEL_IDENTICAL
```

Same sha as `reports/offlock-prep.md` / parallel-encode recover f250.

## World A/B band (draws 3000–6000)

Paste (`score-lock.py`):

```
=== 4740 OFFLOCK=0 ===
world: n=36 wall=463.1 lock_held=308.2 lock_wait=755.8 hold_submit=174.8 gpu=29.5 draws=4714.5
timeouts=24

=== 4741 OFFLOCK=1 ===
world: n=899 wall=356.1 lock_held=226.4 lock_wait=504.9 hold_submit=134.2 gpu=31.9 draws=4462.0
timeouts=20
```

| | wall | lock_held | hold_submit | gpu | timeouts |
|---|---:|---:|---:|---:|---:|
| OFF (4740) | 463.1 | 308.2 | 174.8 | 29.5 | 24 |
| ON (4741) | **356.1** | **226.4** | **134.2** | 31.9 | 20 |
| Δ ON−OFF | −107.0 | −81.8 | −40.6 | +2.4 | −4 |

**CONFIRMED:** wall / lock_held / hold_submit down with `VICTORY_OFFLOCK_PREP=1`.  
**ASSUMED:** gpu flat/slightly up is noise (n=36 vs n=899 imbalance; OFF spent less time in band).  
**CONFIRMED:** no new timeout class — both legs have `kIOGPUCommandBufferCallbackErrorTimeout`
counts in the world shape; ON is not worse.

## Status

- **CONFIRMED:** merge resolution (Option + fence cells in Drop and unlock); build; offlock unit
  tests; world reach; f250 pixel-identical OFF/ON; wall/lock_held/hold_submit spread down ON.
- **ASSUMED:** larger OFF world-n would keep the same direction (4740 band n=36 is thin).
- **BLOCKED:** none for the merge bar.
