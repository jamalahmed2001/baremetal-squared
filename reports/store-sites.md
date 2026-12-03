# Descriptor store sites (#43) — mark slots instead of remirroring

Date: 2026-11-29 / 2026-11-30  
Branch: `perf/descriptor-store-sites` (from `perf/wall` @ `5af3a6ca`)  
Checkout: `wt-storepatch`  
Device: Apple Silicon (arm64 host + lift)  
PR: https://github.com/LakshanSivakumar/Native-Victory-macOS/pull/659 (draft)

## Why

Run **1030** world band (`draws≥1500`, `wall<2000`, n=478): `wall` p50 **267.7**, `lock_held` **158.1**,
`remirror` **27.0**, `mirror` **18.1**, `execute` **81.8**, `prep` **47.0**, `gpu` **99.7**. The title
rewrites ~40k descriptor records/frame with plain stores; remirror rescans bound tables.

## Step 1 — store sites

### Run **2500** (pre-fix binary `f798b41fd7c84adb`) — diagnostic blind

GO load1=**7.13**. EXIT frame=3520. Remirror ~**65k changed/frame**; **`distinct=0` every line**.

**CONFIRMED:** under `VICTORY_LIFT_DIR`, write-fault `pc` is a host instruction in the unit dylib.
`watch::classify` only counts sites when `rip` is in the title image → every fault was `Open`, never
`Count`.

### Fix + run **2503** (binary `5305c8351bc3e8ad`)

`on_watch_fault` maps host `pc` → guest **function** start (`rt_image_of_pc` + `f_<rva>`/`fb_<rva>`).
Grain under the lift: one site per lifted function (not exact x86 store offsets).

GO load1=**7.49**. EXIT frame=4096 rc=143. `distinct=26`, `overflow=0`. First-fault counts (cumulative,
most first):

| Site (function start) | Count | Share of listed |
|---|---:|---:|
| `image+0x4d9efd0` | 130943 | 32.8% |
| `image+0x325b4f0` | 83950 | 21.1% |
| `image+0x188430` | 67872 | 17.0% |
| `image+0x4d9f200` | 48791 | 12.2% |
| `image+0x4fb0580` | 23309 | 5.8% |
| `image+0x4e9b480` | 19772 | 5.0% |
| `image+0x2474a90` | 8963 | 2.2% |
| `image+0x399be0` | 7352 | 1.8% |
| `image+0x4eec8e0` | 5735 | 1.4% |
| `image+0x3368240` | 1092 | 0.3% |
| (+16 more) | ≤454 each | <0.2% |

Top site **`+0x4d9efd0`** is Belobug's graphics table-fill; **`+0x4eec8e0`** is the compute fill. Top 4
functions ≈ **83%** of first-faults; top 9 ≈ **99%**. Remirror still ~65k changed/frame (identity run;
ms not for A/B — load1≈7.5).

### Prior (issue #43, derz92, world-entry ~1600) — exact x86 offsets

`distinct=9`: `+0x124a4f`, `+0x18849c`, `+0x4fb05b8`, `+0x4d9f059`, `+0x3a18377`, `+0x3a1b9c0`,
`+0x4d9f117`, `+0x4d9f25f`, `+0x4e9b4e2`. Three fall inside `+0x4d9efd0`.

## Step 2 — mechanism (honest for this host)

| Option | On aarch64 + `VICTORY_LIFT_DIR` |
|---|---|
| PE jump patch at Belobug's six stores | **No** — PE patches do not execute under the lift. |
| Write-watch PC sites alone | Diagnostic only (function grain after the fix); page-granularity dirties; cannot mark every slot. |
| **Copied-write hook (chosen)** | Destination slot marks via `rt_note_store` + HLE memcpy. Independent of PC list. |

**Decision:** `VICTORY_STORE_SITES=1`. `librt` slot symbol `305adebdf074ef8a` in `lift-arm64/rt/`.

## Implementation

| Commit / state | What |
|---|---|
| `1bf5882c` | `store_sites` module, remirror visit, glue arm, HLE memcpy note, rt slot callback, docs |
| `76a781f2` | empty marks → full remirror |
| `91975cf8` | `take_span` keeps marks outside the bound span |
| *uncommitted* | lift `on_watch_fault` guest function RVA for sites diagnostic |

Flag: `VICTORY_STORE_SITES=1|check`, fallback every `VICTORY_STORE_SITES_EVERY` (default 8). Off by
default. Unit: `store_sites::note_store_marks_overlapping_slots_and_take_clears_runs` ok.

## Step 3 — bar (pending quiet A/B)

| Check | Status |
|---|---|
| Sites concentration under lift | **done** (2503): few functions, Belobug fills dominate |
| World `remirror`/`mirror`/`execute`/`wall` down | **queued** 2501=off / 2502=on, `load1<4` |
| Counts unchanged; present pixel-identical | pending |
| Pre-existing mirror_tests fail | not chased |

## Final

- **CONFIRMED:** remirror ~65k records/frame in world; lift forbids PE patches; sites diagnostic was
  blind until guest-function map; after fix, `+0x4d9efd0` / `+0x4eec8e0` dominate; store-hook mark
  path is the right mechanism on this host.
- **ASSUMED:** destination marks cut remirror when told slots ⊂ bound spans.
- **BLOCKED (prove):** quiet A/B 2501/2502 daemons alive; lock held by present-readback rebuild+runs
  (2520/2521); box load1 often >4 between games.
