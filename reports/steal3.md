# STEAL3 — #625 idle breakdown · #659 typed-buffer window · #772 Series X memory limit

Date: 2026-12-01  
Branch: `perf/steal3-driver` (wt-steal3)  
Base: `perf/consol-all` tip `bbf237ba8` (consall code tip; its world band run was mid-flight / earlier lift-ABI miss — not injected mid-merge)  
Tip: `43675d4730ff608e`  
Binary: `target-steal3/release/victory` → **Mach-O 64-bit executable arm64** · sha16 `f57ec9d943d4d62b`  
**Do not push.**

`DIDNT-WORK.md` respected (no OFFLOCK / TABLE_REUSE / LIST_FAST / upload arena / 4-way IC / TITLE yield / #457 / per-worker APPLY / SLOT_GROUP default).

Offline: `T/opencode/offline-gate.sh` on `captures/world-522` → **OUT_OF_BAND** (replay host 528 vs capture 214.9; submit 370 vs 91). Harness track has not made replay in-band yet. No box band this turn: consall victory already owns the game (PIDs on `wt-consall`).

---

## #625 — opt-in GPU IDLE BREAKDOWN (`VICTORY_TRACE_FRAME_TIME=2`)

| | |
|---|---|
| **BareMetal** | `04a2a967` *Add an opt-in GPU idle breakdown to the frame trace (#625)* |
| **Replaces** | Coarse `gpu_idle` / `gpu_idle_gaps` only — `crates/victory-metal/src/frame_time.rs` `gpu_idle_from_intervals` (~L253) and `report` (~L967). Commit latency was Instant-only (`gfx.rs` OnceLock\<Instant\>). |
| **Class** | Measurement: split GPU idle by cause on the frame line (host-prep vs GPU-own vs CPU waits). |
| **Port** | `idle_enabled` / `idle_split` / `LatencyStamp` + `commit_host_time` (`CACurrentMediaTime`); append `gpu_busy` / `idle_starved` / `idle_sched` / `sched_lat` / `in_flight_max` / `held_value` / `held_fence` / `held_action` / `event_wait` / `origin_wait`. Hooks: `fence.rs` Event, `frame.rs` Origin, `title.rs` segment `done.waited` → HeldValue. (Full HoldKind fence/action release tracking is not on this tree’s `hold.rs`.) |
| **Commit** | `6938f4da9` |
| **Gate** | Unit `idle_gaps_are_split_into_waiting_for_the_cpu_and_the_gpus_own` **ok**. Live `frame time:` print with `=2` **ASSUMED** (wired in `report`; no free game for TRACE=2 smoke). World band **BLOCKED** (game held by consall). Offline N/A (not a host-term class). |
| **Status** | **CONFIRMED** unit + port · print **ASSUMED** · band **BLOCKED** |

Cause map for later gates: `idle_starved` ≈ host prep feed gap; `idle_sched` ≈ fence/event/scheduling; read with existing `lock_held`, `fence_wait`, `feed_gap` on the same line.

---

## #659 — Share typed buffer textures behind an opt-in window

| | |
|---|---|
| **BareMetal** | `530ded88` *Share typed buffer textures behind an opt-in window (#659)* (+ unaligned typed `ff901afc` as prerequisite) |
| **Would replace** | Exact-offset `MTLTextureTypeTextureBuffer` per view in `crates/victory-metal/src/gfx.rs` `write_typed_buffer` **L1814–~1910** (key `(offset, width, pf, writable)`; `BUFFER_VIEWS` cache bound 8192). BM measured ~2.3k texbuf creates/frame on ring views. |
| **Class** | Delete per-view Metal texture objects for read-only ring views by sharing one window texture (skip in metadata). |
| **THE PRINCIPLE** | One copy: delete the exact per-view texture, do not keep a second windowed copy beside it. A clip/cache of descriptor bytes is the wrong shape (not this PR’s intent). |
| **Port** | **Not ported.** This tree has no MSC `IRCompilerSupportUnAlignedTypedBuffers` wiring and no skip-in-metadata path; windowing without that ignores element offsets and reads the wrong texels. Symbol exists in local `libmetalirconverter.dylib`, but convert + disk-key + `write_typed_buffer` rewrite is a larger prerequisite class than the window alone. |
| **Gate** | texture/descriptor copy DELETED + `mirrors`/`prep` down — **not run**. Offline OUT_OF_BAND anyway. |
| **Status** | **BLOCKED** (missing unaligned-typed host+MSC path) |

---

## #772 — launcher: honor Series X memory limit before launch

| | |
|---|---|
| **BareMetal** | `0abd88ab` *launcher: honor the Series X memory limit before launch (#772)* |
| **Replaces** | `tools/macos/run-native.sh` L36–59: RAM read + console choice with no force-down for explicit `--console series-x` on &lt;24 GiB. Pairs with auto-cap by RAM already on consol-all (`64fca48ad`, `reports/memory.md`). |
| **Class** | Launcher refuse/downgrade: Series X → Series S when physical RAM &lt; 24 GiB unless `VICTORY_ALLOW_SERIES_X_LOW_MEMORY=1`. |
| **Port** | Shell force + log line; `sysctl` fixture + `test_low_memory_console` in `tools/macos/tests/target-directory.sh`. No ObjC launcher in this tree (BM `launcher_settings.m` N/A). |
| **Commit** | `43675d473` |
| **Gate** | Script tests **PASS** (16 GB / just-below-24 / exactly-24 / override). This Mac is 36 GB → Series X still allowed; thrash refusal is for &lt;24 GiB. World thrash A/B **N/A** here. |
| **Status** | **CONFIRMED** (launcher tests) |

---

## Lower priority (not this turn)

| Issue | Note | Status |
|---|---|---|
| #754 converter target / check mode | deferred | **ASSUMED** skip |
| #767 compute root view tracing | deferred | **ASSUMED** skip |

---

## Offline / band

| Check | Result | Status |
|---|---|---|
| `file` arm64 | yes | **CONFIRMED** |
| sha16 | `f57ec9d943d4d62b` @ tip `43675d4730ff608e` | **CONFIRMED** |
| offline-gate world-522 | host/submit **OUT_OF_BAND** | **CONFIRMED** invalid for host gates |
| world band draws 3000–12000 | not run (consall holds game) | **BLOCKED** |
