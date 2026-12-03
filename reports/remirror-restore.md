# Remirror restore — merge `arch/change-proportional`

Date: 2026-11-30  
Branch: `fix/restore-remirror` (from `integ/consolidated`)  
Merge: `arch/change-proportional` @ `c5c2c1ab` → hand-resolved (17 hunks)  
Follow-up: `dirty_only_ok` gated on `descriptor_signal()` so `VICTORY_CHANGE_PROPORTIONAL` visits dirty index ranges

## Why

Bisect (draws 3000–6000 medians):

| run | wall | prep | remirror |
|---|---:|---:|---:|
| 1030 (yesterday, remembered good) | 267 | 47 | **27** |
| 2300 (SHIPPING) | ~680 / med 520 | ~353 / med 313 | **~318 / med 287** |
| 2200 (integ+merges) | ~3511 / med 2585 | ~2556 / med 2139 | **~2523 / med 2107** |

The branch that wrote dirty-page remirror was never landed as that tip; integ already carried a later rewrite (`dirty_only` / `skip_clean_record` / stamps / store-hook) that left `dirty_only_ok` requiring **`VICTORY_PERSISTENT_DESC` only**. With only `VICTORY_CHANGE_PROPORTIONAL`, remirror still walked the full bound span.

## Per-hunk resolve (17)

Fail-safe rule: unclear → keep HEAD (full scan = correct, slow).

### `crates/victory-platform/src/watch.rs` (5)

| # | Kept | Why |
|---|---|---|
| 1 | **HEAD** — `StoreHookBridge` / `prefer_store_hook` | Newer arm64 store-hook path; ARCH had none. |
| 2 | **HEAD** — `watch()` store-hook arm + `clear_dirty` | Same dirty clear as ARCH, plus hook publish; ARCH was mprotect-only. |
| 3 | **HEAD** — `dirty_overflowed` includes store-hook overflow | Fail toward full scan if either oracle overflows. |
| 4 | **HEAD** — `WATCH_TEST` mutex around dirty-page unit test | Test isolation added after ARCH. |
| 5 | **HEAD** — `range_armable` / fault-reopen litmus tests | Arm64 safety from `reports/arm-cp-crash.md`; ARCH had none. |

### `crates/victory-gpu/src/native/change_proportional.rs` (8)

| # | Kept | Why |
|---|---|---|
| 1 | **HEAD** module docs + `Mutex` import | Covers PERSISTENT_DESC / store-hook / textures. |
| 2 | **HEAD** — `persistent_enabled` / `descriptor_signal` / `textures_ok` / `ARMED_TEXTURES` | Later era; ARCH was CHANGE_PROPORTIONAL-only. |
| 3 | **HEAD** — `dirty_index_ranges` / `sorted_dirty_pages` / `dirty_only_ok` | Visit-range planner; intentional follow-up widens the gate (below). |
| 4 | **HEAD** — texture skip / `TextureSkip` / `arm` | Arm64 texture dirty skip; ARCH measured only. |
| 5–8 | **HEAD** tests (key-level, TextureSkip, arm64 16 KiB, offline) | Superset of ARCH’s two unit tests + ignored offline. |

### `crates/victory-gpu/src/native/host.rs` (2)

| # | Kept | Why |
|---|---|---|
| 1 | **HEAD** — visit-range quick loop with `!dirty_only && skip_clean_record` | Newer structure (`visit`, `dirty_only`, `epoch_broke`). ARCH’s plain `*at..end` + `skip_clean_record` is the same skip when `dirty_only` is false. |
| 2 | **HEAD** — `exact_start` / `exact_end` / `exact_visit` | Epoch-break remainder; ARCH’s `exact_from..end` is the older shape of the same idea. |

### `crates/victory-gpu/src/native/glue.rs` (1)

| # | Kept | Why |
|---|---|---|
| 1 | **HEAD** — deferred `descriptor_signal` arm (heaps + textures) after submit / feed-ahead | ARCH’s inline `watch(heap_ranges)` when `enabled() \|\| sites`; HEAD arms the same heaps plus textures under either descriptor flag. |

### `docs/native-host.md` (1)

| # | Kept | Why |
|---|---|---|
| 1 | **HEAD** — CHANGE_PROPORTIONAL + PERSISTENT_DESC + PARALLEL_HOST paragraphs | ARCH’s one-liner is covered; HEAD documents store-hook and texture skip. |

`mod.rs` auto-merged (module already present on both sides).

## Intentional fix (not a blind take of either side)

After the merge tree matched HEAD, one behavioural restore:

```text
dirty_only_ok: persistent_enabled()  →  descriptor_signal()
```

So `VICTORY_CHANGE_PROPORTIONAL=1` (without `PERSISTENT_DESC`) uses dirty index ranges once table deps are stamped — the branch’s dirty-page-only intent on HEAD’s visit planner. Unarmed / overflow / first interval still full-scan.

## A/B measure (one variable)

Protocol: `T/opencode/arm-capture.sh` (900 s), `VICTORY_PASSES_PER_BUFFER=8`, shared `game.lock`, load noted. Band: draws 3000–6000, `wall < 5000`. Binary: `target-remirror-arm/release/victory`.

| case | env | run | wall med | prep med | remirror med | status |
|---|---|---:|---:|---:|---:|---|
| OFF | (flag unset) | _pending_ | | | | |
| ON | `VICTORY_CHANGE_PROPORTIONAL=1` | _pending_ | | | | |

Reference (not re-run): next-001030 remirror med **27.0**, wall **266.9**, prep **47.3** (n=458 in band).

## Counts / present / tests

- Unit: `cargo test -p victory-gpu --lib change_proportional` → 10 passed, 1 ignored.  
- Pre-existing fail (do not chase): `mirror_tests::a_description_placed_again_over_other_bytes_is_read_again_at_once`.  
- Present pixel-identical / draw counts: _pending game A/B_.

## Verdict

| Claim | Status |
|---|---|
| Hand-merge kept HEAD structure, restored dirty-page-only under CHANGE_PROPORTIONAL | **CONFIRMED** (code) |
| Remirror ~27 ms at draws 3–6k with flag ON | **BLOCKED** — awaiting A/B behind shared game lock (another victory held the lock at measure start; load ~15) |
| Flag OFF stays full-scan expensive (real A/B) | **BLOCKED** — same |
| Present pixel-identical, counts unchanged | **ASSUMED** until ON/OFF presents compared |

No PR. No push.
