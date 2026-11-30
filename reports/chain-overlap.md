# CHAIN: overlap submissions (one in flight at a time)

Date: 2026-11-30  
Branch: `perf/chain-overlap`  
Base: `integ/v3` @ `5ca92f3a`  
Device: Apple Silicon; Spotlight off  
World quote: run **4071** (encode ON, `draws∈[3000,6000]`, `wall<2000`, n=2380)

## 1. Exact wait (named)

| candidate | file:line | world meter | verdict |
|---|---|---|---|
| `SUBMIT_ORDER` acquire | `glue.rs` ~903 (`Metric::OrderWait`) | **order_wait = 0.0** (med/p95/max) | **not a wait** — mutex never contended on the world path |
| `SUBMIT_ORDER` hold | same lock through prepare+`pump` | hold covers sync+`HoldSubmit`; new `order_hold` | policy serialiser for Present mid-prepare; **released after `pump`, not after GPU land** |
| `Flight` / `Owed` landing | `gfx.rs` `landed` / `Flight` | `submit` never waits on `flying_count()` | **not the prepare gate** |
| `hold_segments` / `pump` CPU dep | `title.rs` ~516 / ~667 | **dep_stall = 0.3 ms** | negligible vs wall |
| `HoldSubmit` → `host.execute` | `glue.rs` ~1026; `title.rs` ~796 | **hold_submit 88.9**, **execute 101.2** | **the serial work that fills `gpu_span`** |

### Proof (run 4071 medians)

```
wall=239.9  lock_held=143.6  parked(wall−lock)=96.3
order_wait=0.0  present=0.0  fence_wait=0.0  dep_stall=0.3
hold_submit=88.9  execute=101.2  prep=44.6  sync_prepare=17.8
gpu=27.5  gpu_span=239.9  gpu_idle=211.1  idle/span=0.884
feed_gap=240.0  submits=17  executes=35  cbs=125  cb_latency=132.3
```

**CONFIRMED:** prepare does **not** wait on the previous submission's landing. `order_wait` is identically zero across 2380 world frames; `dep_stall` ≪ 1 ms; `submit` drops `SUBMIT_ORDER` when `pump` returns, while `Flight` entries can still be in flight (`cb_latency` 132 ms ≫ per-CB GPU work). Unit: `submit_order_is_independent_of_flights`.

New meters (this branch @ `dbf11581`, under `VICTORY_TRACE_FRAME_TIME=1`): `order_hold`, `prep_flying`.

### Meter prove (run **4710**, 180 s TERM, arm64 sha this branch)

Loading-shaped frames (n=2237, draws med 4, submits med 2):

| meter | median | note |
|---|---:|---|
| order_wait | **0.0** | 0 nonzero frames |
| order_hold | 0.8 | short holds on load |
| prep_flying | **2.0** | ≈ submits |
| prep_flying / submits (sums) | **0.872** | 4217 / 4835 |

**CONFIRMED:** 87% of `ExecuteCommandLists` begin prepare while a prior Metal CB is still in `Flight`.

## 2. Split prepare from commit?

Goal was: prep of N+1 once N is **committed**, only commit order stays serial.

**Already true across `ExecuteCommandLists`:** after submit N returns, its CBs are committed; submit N+1's offlock prepare can run while those `Flight`s have not landed. The missing overlap is **not** ORDER-vs-landing.

**What still serialises the GPU feed:** inside `HoldSubmit` / `Title::pump`, each piece still does `host.execute` (follow/remirror/prep/group/resident) **before** its `cb.commit`. With ~0.2 ms GPU/CB and continuous host prep between commits, `feed_gap ≈ wall` and `gpu_idle/span ≈ 0.88`. That is the feed-rate / prep-ahead residual (`reports/feed-rate.md`, `reports/prep-ahead.md`), not a Flight land wait.

**STOP — do not split `SUBMIT_ORDER` for this bar.** Releasing it earlier cannot create a wait the meter does not see. Touching remirror/execute offlock is owned by offlock/decouple (`reports/offlock-prep.md` / `arch-decouple.md`).

### If someone forced prep ahead of landing for *execute* apply

Named hard deps (do not ship around them here):

1. twin create → `resources_epoch` → later remirror stamp (`host.rs` remirror / twin path)  
2. Metal descriptor writes into one shared title heap  
3. `copy_back` only when `backend.completed(fence)` (`textures.rs` ~1794) — CPU read of GPU-written bytes  
4. Present mid-upload: `SUBMIT_ORDER` + `BLOCK_TITLE_PUMP` (`c0ee60e3` / flicker-present)

## 3. World band

| | wall | gpu_idle | idle/span | order_wait | notes |
|---|---:|---:|---:|---:|---|
| **4071 baseline** | **239.9** | **211.1** | **0.884** | **0.0** | no ORDER split |
| after ORDER split | — | — | — | — | **not shipped** |

GPU still idles ~85%. Counts/pixel: unchanged (no behavioural change beyond meters). No new timeout surface from this branch.

## 4. Status

- **CONFIRMED:** exact wait is **not** `SUBMIT_ORDER` landing, **not** `Flight`/`Owed` land in `submit`, **not** `hold_segments`/`pump` dep stall. Serial GPU-idle driver is **`host.execute` under `HoldSubmit`** (`glue.rs` HoldSubmit + `title.rs` pump → execute) with `feed_gap≈wall`. World output above from run **4071**.  
- **CONFIRMED:** `prep_flying/submits = 0.872` on run **4710** (prepare already overlaps prior Flight); `order_wait` still 0.  
- **CONFIRMED:** unit tests `present_waits_behind_submit_order`, `submit_order_is_independent_of_flights`; `frame_time` lib tests green.  
- **BLOCKED:** wall↓ / gpu_idle↓ via chain ORDER split — wrong lever. GPU still idles ~85% on world **4071**. Next lever remains host prep cost / true prep-ahead of execute (offlock-prep owns TITLE yield for classify/args; deeper owned-CB prep-ahead still open).
