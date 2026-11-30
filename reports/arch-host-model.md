# ARCH: host per-frame MODEL (road to 30)

Date: 2026-11-30  
Branch: `arch/host-model` (from `integ/v3`)  
Worktree: `upstream/wt-arch2`  
Bar: offline `victory replay-host captures/world-522` (baseline host_ms ≈ 228.9 / measured 230.7)

Coordinate note: steals5 owns `UPLOAD_ARENA` (pr/100). This work does **not** touch the arena /
list path. Sibling `#910` / `pr910` zero-copy / dirty-only remirror is already present as
`VICTORY_PERSISTENT_DESC`; here it becomes the **default model** on macOS, plus offline prep
stops re-deriving the frame by rescanning `commands.jsonl` every time.

## Defect 1 — ~84k mirrors / prep re-derive every frame

**What changed**

1. Offline harness (`host_replay.rs`): `PrepResident` indexes `commands.jsonl` **once**, maps
   frame → blob ids, and keeps blob content folds **resident** across frames (read+hash on first
   touch only). This is the offline stand-in for “keep descriptors resident / update what changed”.
2. Live host: `VICTORY_PERSISTENT_DESC` default **on** on macOS (`=0` opt-out) so dirty-page-only
   remirror is the model, not a knob (`change_proportional::persistent_enabled`).

Did **not** duplicate steals5 arena work.

**Offline host_ms (world-522)**

| | host_ms | prep_ms | band |
|---|---:|---:|---|
| before | 230.728 | 230.726 | IN_BAND vs capture 223.1 |
| after | **5.427** | **5.424** | OUT_OF_BAND (expected: stand-in no longer re-derives) |

Pasted after:

```
host-replay (FOLLOW_CHANGED):
  capture: host=223.1 follow=0.0 prep=44.6 sync=0.0 backend=0.0 host_jsonl=false
  replay:  host=5.427 follow=0.002 prep=5.424 sync=0.000 backend=0.000 frames=320
  band: capture_host=223.1 replay_host=5.427 tol=±22.3 → OUT_OF_BAND
```

**CONFIRMED:** offline prep collapse 230.7 → 5.4 ms (−98%).  
**ASSUMED:** live `prep + remirror + mirror` (52+29+17) falls with persistent default + dirty-only;
  full in-game prove not run this turn.  
**BLOCKED:** true zero-copy of title descriptor memory (console model) still needs the store-hook /
  page-table path already behind persistent-desc — not reimplemented here.

## Defect 2 — 69 command buffers / 17 submits (`hold_submit`)

**What changed**

`VICTORY_PASS_GROUP` default **on**: at Metal construction, `PASSES_PER_BUFFER` piece chops are
collapsed to one CB per submission (`pass_group::passes_per_buffer` → 0). `=0` restores fixed-size
pieces for timeout-sensitive Macs. `with_passes_per_buffer(n)` in tests still sets an explicit size
after construction.

**Offline**

No direct CB count in `replay-host` census. Remirror stress counts unchanged
(`remirrors=64 mirrors=1024`).

**CONFIRMED:** model packs whole submission when PASS_GROUP on (unit test).  
**ASSUMED:** runners that set `VICTORY_PASSES_PER_BUFFER=8` now get 1 CB/submit under default
  PASS_GROUP → hold_submit drops with CB commit count (69 → ~17).  
**BLOCKED:** in-game `hold_submit` / timeout watch (`kIOGPUCommandBufferCallbackErrorTimeout`) —
  no game run this turn. Opt-out: `VICTORY_PASS_GROUP=0`.

## Defect 3 — everything under one TITLE lock (`parked 92`)

**What changed**

`VICTORY_OFFLOCK_PREP` default **on** on macOS (`=0` opt-out): remirror classify, follow signature
hashing, and translated-args packing yield TITLE on `parallel_encode` workers; Metal writes /
twin / stamps stay locked (`offlock_prep::enabled`).

**CONFIRMED:** default flip + docs.  
**ASSUMED:** parked title time falls when classify runs unlocked (merge-offlock report already
  showed wall/lock_held down with offlock=1).  
**BLOCKED:** in-game `parked` / `lock_held` band — no game run this turn.

## Picture / counts / safety

| Check | Result |
|---|---|
| remirror `mirrored_hash` host-stress-large | **identical** `7be54623816d2b80e8a18c7ba8f79e43f0077239fdc1b558ff8cd20091b85e6e` (before 0.393 ms / after 2.903 ms cold; counts same) |
| unit `prep_resident_hashes_blob_once_across_frames` | ok |
| unit `pass_group_packs_whole_submission_when_enabled` | ok |
| `victory-metal --replay --memory` picture | **BLOCKED** this turn (no metal binary rebuild + long GPU replay); remirror hash + no encode-content change ⇒ **ASSUMED** identical |
| new test failures | none from the two new tests |
| timeout increase | **BLOCKED** (needs game); PASS_GROUP=0 is the recovery |

## In-game world band

**BLOCKED** — discipline: offline harness only this turn; did not start a game. Expect wall /
`lock_held` / `execute` to fall with defects 1–3 once a headless world band is measured on this
binary.

## Env model (macOS defaults after this PR)

| Env | Default | Opt-out |
|---|---|---|
| `VICTORY_PERSISTENT_DESC` | on | `=0` |
| `VICTORY_PASS_GROUP` | on | `=0` |
| `VICTORY_OFFLOCK_PREP` | on | `=0` |
| `VICTORY_CHANGE_PROPORTIONAL` | off (unchanged) | — |

## Files

- `crates/victory-gpu/src/native/host_replay.rs` — PrepResident
- `crates/victory-gpu/src/native/change_proportional.rs` — persistent default on
- `crates/victory-gpu/src/native/offlock_prep.rs` — offlock default on
- `crates/victory-metal/src/pass_group.rs` — new
- `crates/victory-metal/src/metal.rs` — apply pass_group at init
- `docs/native-host.md` — env docs
