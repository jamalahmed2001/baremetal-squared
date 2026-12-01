# STEAL1 — Johnny `87102a0` mid-frame stall classes (offline)

Branch: `perf/steal-AF` (from `ship/v2` @ `2b5f904e`)  
Worktree: `upstream/wt-steal`  
Device: Apple Silicon; Spotlight off on worktree  
**Do not push.** No game this session.

Named term (world band, cleanfind PH): `hold_sync + hold_submit` ≈ 127 ms under TITLE.  
Offline harness: `victory-host-replay` / `victory replay-host` on `captures/world-522` (stand-ins; **cannot** show a TITLE-term win).

---

## 1. Ranked steal table

| rank | steal | commit / tip | `--stat` (headline) | what | our term | new vs have |
|---:|---|---|---|---|---|---|
| 1 | **JOHNNY mid-frame stalls** | `refs/johnny` `87102a0` | 5 files, +443/−149 | residency defer to present; RO barrier expand; stride `write`; binary-archive read shards | **hold_submit** (mid-execute residency commit); prep/combat PSO wait; barrier encode | **NEW** (ported below) |
| 2 | SIBLING MetalHost stack | `refs/sibling` `4cad752` + #910/#986/#999/#1005/#1003/#903/#1004/#1008 | MetalHost scaffold + zero-copy | `VICTORY_GPU_BACKEND` MetalHost; present/route; bindless/span/readback; Wine shm | hold_submit / remirror / upload (backend swap) | **PARTIAL** — pr910 class already noted steals5; full MetalHost **not** on arm64 tip (`no crates/victory-gpu/src/metal.rs`). Collides with **portarm** zero-copy |
| 3 | HYDRA wave-2 | `refs/hydra` `64f4cb9` | 13 files, +1222/−162 | descriptor/host, host/rec, list, queue/behind, shadow, watch latency/barrier knobs | hold_sync / hold_submit / remirror | **PARTIAL** — LIST_FAST / ASYNC_PRESENT / TABLE_REUSE / FLIGHT_DEDUP already landed prior steals; residual opt-in knobs **NEW** |
| 4 | BAREMETAL recent | `refs/baremetal` tip incl. `#674` arm64-main, `#673` facial, `#689/#585/#556/#587/#678` | 20+ merges | arm64 lifts + GPU first-upload / fence hold / refused fills / UAV clear / ambient | execute / upload / hold_submit | **PARTIAL** — ambient `#678` / arm64-main class already in tree lineage; GPU queue-order items **NEW** to audit |
| 5a | **BM `#681` perf/cpu-side** | `refs/baremetal` `pr681` @ `3a17a5da` | 25 files, +2120/−162 | SUBMIT_THREAD, TABLE_CLEAN_RANGES, HANDLES_RWLOCK, RENDER_COMPILE_OFFLOCK, ambient-fast, fence block | **hold_submit / hold_sync / remirror** (exact named term) | **NEW** vs tip; **overlaps portarm** `VICTORY_SYNC_MODEL` submit worker |
| 5b | BM `#644` submit-prep | pull tip not in local clone | — | decode written views in place; page-table last pair | hold_submit | **UNKNOWN locally** (ref missing); rank high if fetchable |
| 5c | BM `#650` residency pool default | pull tip missing | — | pool residency on from 48 GiB | hold_submit (residency) | pairs with Johnny residency; **UNKNOWN locally** |
| 5d | BM `#671` prewarm-dxil | missing | — | keep only soon-needed translations | prep / execute | **UNKNOWN locally** |
| 5e | BM `#521` zero-copy textures | `pr521` @ `5b43f62d` | — | linear single-mip zero-copy | upload / remirror | **portarm class-2** territory — **do not steal here** |
| 5f | dexnom / halfwave open | various | — | shader fps / pool MB / COPY_BACK_SPANS / HEAP_SYNC_FAST | execute / remirror | lower for TITLE CPU term; halfwave `#10/#11` already-adjacent |

### Johnny `87102a0` cites (`refs/johnny`)

| piece | cite |
|---|---|
| commit | `87102a09ba3b37570a6671c3fb3db51ab1d48bb3` — "fix binary archive stall, reduce Metal barrier/residency/combat load" |
| residency defer | `tools/macos/metal-bridge.sh` ~72–73 (`residency_added` / `residency_removed`), ~779–782 (present commit), ~871–876 (skip view removals), ~3241–3244 (submit only if added) |
| RO barrier | `crates/victory-gpu/src/list/metal.rs` ~2102–2122 (`READ_ONLY` incl. `0x1\|0x2\|0x200`) |
| stride write | `crates/victory-gpu/src/descriptor/metal.rs` ~567 / ~667 (`write` not `write_volatile`) |
| archive shards | `tools/macos/metal-bridge.sh` ~84–94 (`read_archives`, `ARCHIVE_SHARD_MAX_BYTES = 32MiB`), ~159+ |

### Hydra `64f4cb9` cite

`refs/hydra` `64f4cb96` — `descriptor/host.rs`, `host.rs`, `host/rec.rs`, `list.rs`, `queue/behind.rs`, `shadow.rs`, `watch.rs` (+ DSP convolve).

### Sibling `4cad752` cite

`refs/sibling` `4cad7526866e` — `crates/victory-gpu/src/metal.rs` (+393) MetalHost scaffold.

---

## 2. Johnny classes ported (one commit each)

| # | class | commit | status |
|---|---|---|---|
| 0 | offline harness | `72d6d172` | CONFIRMED — `victory-host-replay` / `replay-host` |
| 1 | residency skip + defer to present | `b3f98d4b` | CONFIRMED landed |
| 2 | RO buffer transition skip | `c46d4cf9` | CONFIRMED helper; macOS barriers already no-op |
| 3 | descriptor-stride `write_volatile` → `write` | `bae623dc` | CONFIRMED |
| 4 | MTLBinaryArchive read list + 32 MiB shards | `9f005edc` | CONFIRMED |

### Class 1 — residency (`b3f98d4b`)

- `Heap::publish_set_changes`: adds → `set.commit()` immediately; **removal-only** → `Metal::defer_residency_remove` (`victory-metal/src/gfx.rs` ~297, `metal.rs` ~598).
- `Metal::flush_deferred_residency`: present path when removes ≥ 64 or every 32 frames (`metal.rs` ~626; `present.rs` ~371 / ~433).
- View allocations were already not separate residency members (buffer-backed views share parent) — Johnny's "bogus view removal" is **already-have** in our heap model.
- Tests: `victory-metal` `heap_set_tests` 19 ok.

**ASSUMED (world):** cuts mid-`use_heap_cb` / execute residency `set.commit` under TITLE `hold_submit`. Confirm with world band `hold_submit` / `SetCommit` counters.

### Class 2 — RO skip (`c46d4cf9`)

- `pure_read_state` in `list.rs` ~626 with Johnny's expanded mask; unit test `johnny_pure_read_includes_vertex_index_indirect`.
- macOS `barrier()` body remains windows-only → title barriers are already a full no-op on native (⊃ RO skip). When `Cmd::Barrier` / BareMetal-style recording lands, use `pure_read_state`.

**CONFIRMED** helper; **ASSUMED** live Metal barrier savings only if/when native records barriers.

### Class 3 — stride write (`bae623dc`)

- `descriptor/host.rs` ~505: `write(stride)` instead of `write_volatile`.

**ASSUMED:** small host CPU cut on remirror/descriptor hot path; offline stand-in may not show it.

### Class 4 — archive shards (`9f005edc`)

- `victory-metal/src/archive.rs`: immutable read `list` (no RwLock on lookup); background `write_lock` only on adds/serialize; 32 MiB shard rotate (`SHARD_MAX_BYTES`).
- Tests: `archive::tests` 4 ok.

**ASSUMED (world):** less pipeline-worker stall on large caches (Johnny's 15 s screen-pass claim). Offline replay does not exercise archive.

---

## 3. Build / tests

```
$ file target-steal/release/victory
target-steal/release/victory: Mach-O 64-bit executable arm64

$ cargo test -p victory-metal --lib heap_set_tests
ok (19 passed; 1 ignored)

$ cargo test -p victory-metal --lib archive::tests::
ok (4 passed)

$ cargo test -p victory-gpu --lib johnny_pure_read
ok (1 passed)
```

---

## 4. Offline replay (labelled **replay**) — FLAT

Capture: `captures/world-522` (outside repo). Census: `host_ms=214.9`, `hold_submit_ms=91.0`, `cb_count=51`.

| | BEFORE (tip+harness) | AFTER (all 4 classes) |
|---|---|---|
| **replay** host_ms (warm 2–3) | 220.2 / 223.0 | 283.8 / 260.7 (noisy; later runs contended) |
| **replay** submit_ms | 122.1 / 120.0 / 119.8 | 162.4 / 137.8 / 132.5 |
| **replay** cb_count | 51 MATCH | 51 MATCH |
| **TITLE** hold_submit / hold_sync / wall | **BLOCKED** — no game | **BLOCKED** |

**FLAT** on the offline stand-in (cannot encode mid-frame residency commit or archive lock under TITLE). Say so plainly: this is **not** a TITLE-term win. World A/B required for confirmation.

---

## 5. Open PR ranking (item 5) — stop after rank; `#681` not ported

| rank | PR | term attack | note |
|---:|---|---|---|
| 1 | **`#681` perf/cpu-side** (`pr681` / `3a17a5da`) | hold_submit + hold_sync + remirror | Exact named term. SUBMIT_THREAD ≈ portarm `VICTORY_SYNC_MODEL`; TABLE_CLEAN_RANGES replaces exact-table marks with ranges (`table_clean.rs` rewrite, +205). HANDLES_RWLOCK / ambient-fast / off-lock compile also in bag |
| 2 | `#644` submit-prep | hold_submit | tip not fetched locally |
| 3 | `#650` residency pool default | hold_submit / residency | pairs Johnny class 1; tip missing |
| 4 | `#671` prewarm-dxil | prep | tip missing |
| 5 | `#521` zero-copy textures | upload | **leave to portarm** |

**Why `#681` not landed this session:** class-1 Johnny residency finished cleanly, but full `#681` is +2.1k LOC and **half-collides** with `perf/portarm-AF` (async submit worker + descriptor/remirror path). Bite-sized follow-up is `TABLE_CLEAN_RANGES` alone on a steal2 branch after portarm merges — not a silent dual-write.

---

## 6. Merge note vs `perf/portarm-AF`

portarm tip (do not redo): `bcdcb7c4` sync model, `53675a5c` HEAP_MIRROR, `d0c22f87` METAL_PHYSICAL.

| area | steal1 (`perf/steal-AF`) | portarm (`perf/portarm-AF`) | merge order |
|---|---|---|---|
| `victory-metal/src/gfx.rs` | residency publish defer | fence always-on under SYNC_MODEL | **rebase steal1 after portarm**; keep both — defer removals + fence |
| `victory-metal/src/present.rs` | flush deferred residency | (unchanged / minor) | combine flush with present |
| `victory-metal/src/archive.rs` | read shards / no read RwLock | untouched | **steal1 wins** archive |
| `victory-gpu` descriptors / host remirror | stride `write` only | HEAP_MIRROR + ahead sync | portarm first; then stride write if still present |
| `host_replay` harness | landed `72d6d172` | already had | either; prefer one copy |
| MetalHost / zero-copy XMem | **not** stolen | physical heaps | portarm only |
| `#681` SUBMIT_THREAD | not landed | SYNC_MODEL submit worker | pick **one** submit-offload design |

Suggested integrate order: **portarm-AF → steal1 residency/archive/stride → optional TABLE_CLEAN_RANGES**.

---

## 7. Verdict

| claim | status |
|---|---|
| Ranked steal table with cites + terms | **CONFIRMED** |
| Johnny four classes committed (1/commit) | **CONFIRMED** (`b3f98d4b`…`9f005edc`) |
| arm64 `file` | **CONFIRMED** |
| Class unit tests green | **CONFIRMED** |
| Offline replay before/after | **CONFIRMED FLAT** (**replay**; not TITLE) |
| World hold_* / wall | **BLOCKED** — no game |
| `#681` ported | **BLOCKED** — collide with portarm; ranked only |
| Spotlight off | **CONFIRMED** (mdutil invalid-op / unknown) |

Tip: `9f005edc`.
