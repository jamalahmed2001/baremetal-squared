# Track C: move the descriptor mirror off the CPU and onto the idle GPU

Date: 2026-11-30  
Branch: `perf/trackC-gpu-mirror`  
Base: **`ship/v1` @ `b54707b5`** (`fix/intro-draw-queue` is an ancestor; no extra intro commits on this tip)  
Checkout: `upstream/wt-trackc`  
Device: Apple M3 Max (unified memory)

**Bar:** `device_mirror` (CPU ms) DOWN in the world band; `device_mirrors` / `mirrors` / `remirrors` unchanged; present pixel-identical; `mirrored_hash` identical offline; no new test failures; no `kIOGPUCommandBufferCallbackErrorTimeout` increase.

**Mandatory:** `VICTORY_PASSES_PER_BUFFER=8`. Shared lock
`/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock`. No push / no PR.

---

## Verdict

**BLOCKED** on the Track C bar: the GPU-write split **does not pay** for the claimed
`device_mirror` cost. The ~19.5 k/frame IR entry stores are already ~0.3 ms of CPU on
this machine; moving them to a blit/compute pass cannot cut the ~79 ms `device_mirror`
term (most of that term is not the write).

No hot-path code change landed. Counts, pixels, and `mirrored_hash` are unchanged by
construction (identity).

---

## The split (what stays on the CPU)

Call chain (Create\*View / CopyDescriptors):

```
glue::mirror / mirror_ranges
  ├─ mirror_plan          OFFLOCK (view table + placed_info)
  └─ mirror_apply         under TITLE
        ├─ realize / placed_view
        └─ host::mirror
              ├─ record load, stamp early-out, classify
              ├─ resolve_pool_followed / alias_signature   ← decide
              └─ write_buffer / heap_entry                 ← write (24 B IR)
                    + dense/refs residency bookkeeping
```

| Piece | Where | GPU? |
|---|---|---|
| View decode / `classify` / stamp | CPU | no |
| `resolve_pool*` / `alias_signature` / pool wrap lookup | CPU | no — host `PoolTable`, not a GPU buffer |
| `realize` / texture·sampler·typed view create | CPU | no — Metal object creation |
| Residency `dense` / `refs` / `alloc_counts` / `commit_set` | CPU | no — retains + set membership |
| IR words `[gpuVA, viewID, meta]` (24 B) into heap `MTLBuffer` | CPU `write_volatile` today | **could** blit/compute after CPU builds the words, but see ROI |
| Title descriptor **records** (12/32 B at title VA) | CPU / `safe_read` | GPU could read only where pages are mapped Shared; that is the **record**, not the IR entry. Remirror/device mirror still need host resolve to build IR |

**Title ranges a GPU pass cannot use for this job**

- Host-only: view table, pool metadata, resource map, stamps, `title_views`.
- Descriptor **records** in title VA: readable only if the heap range is mapped/readable
  (`records_readable` / `safe_read`); even then they are not Metal IR — the host must
  resolve them.
- Pool **payload** is already Shared `NoCopy` where wrapped; mirroring needs
  `gpuAddress + offset`, not a GPU load of title bytes into the IR slot.

**First class considered:** decide stays on CPU → list of `(dest_offset, words[3])` →
one GPU blit/compute scatter into the Shared descriptor heap. **Does not pay** (below).

---

## Why the write is not the 79 ms (CONFIRMED)

### Microbench (this tree, release, M3 Max)

```text
$ nice cargo test -p victory-metal typed_buffer_view_cost_benchmark --release -j6 -- --ignored --nocapture
40,000 write_buffer (lazy mirror): 0.58 ms
```

| Quantity | Value |
|---|---:|
| 40 000 `write_buffer` | **0.58 ms** |
| per entry | **~14.5 ns** |
| scaled to ~19 500 device mirrors | **~0.28 ms** |
| claimed “~4 µs each” × 19 498 | ~79 ms |

So the IR store is **~0.4 %** of the quoted `device_mirror` band. A GPU pass that only
replaces those stores saves at most ~0.3 ms of CPU, and on `StorageModeShared` it still
needs the CPU to materialise the words (plus CB encode / sync). Staging for a blit is an
extra CPU write of the same 24 B.

### World-band kind mix (local log, not a Track C cut)

`next-004019.log` STEADY (`draws` 3000–6000, `wall` < 2000, n=220):

| | med |
|---|---:|
| `device_mirrors` | 19392 |
| `buffer_fast` | 19063 |
| `hold_mirror` | 21.9 |
| `device_mirror` | 53.5 |
| `mirror_buffer` (device **and** remirror) | 40580 |

Almost every device mirror already takes the raw `buffer_fast` path (same pool
allocation, three-word store only). Residency is not the per-entry cost there; resolve +
stamp + host maps under TITLE are. GPU cannot do those.

### Accounting caveat (ASSUMED for the 79 ms figure)

On **`ship/v1`**, `glue::mirror` still wraps `Timer::counted(DeviceMirror, …)` around the
queue push **and** any flush that trip runs — so TITLE **wait** while flushing can nest
under `device_mirror`. Track B (`23cbcd8f`, not on this tip) recharges `device_mirror` to
**offlock `mirror_plan` only**; their Step-1 exclusive budget on run **4008** then names
`device_mirror − hold_mirror ≈ 70 ms` as possibly wait-inflated offlock. Either way, the
**write** is not the pile.

---

## Arbiter (`victory replay-host`)

`fix/offline-host-replay` drives `remirror_tables` offline and prints
`remirror` / `mirror_batches` / `table_scan` / `table_entries_skipped` + `mirrored_hash`.

**Explicit:** that arbiter covers the mirror **scan**, not the device Create\*/CopyDescriptors
**writes**. It would not show a GPU-write win directly. It remains the correctness bar for
mirrored entry identity after a remirror change. **No remirror/device-write code changed
here → `mirrored_hash` not re-run (identity).**

---

## Band before / after

Exclusive `game.lock` was held by **trackB-4045** for this whole session; Track C did
**not** kill that game and did **not** measure beside it.

### Before (quoted / local — no Track C binary)

| Source | wall | device_mirror | execute | lock_held | gpu | device_mirrors | notes |
|---|---:|---:|---:|---:|---:|---:|---|
| trackB-30 / **4008** STEADY (report) | 205.2 | 79.1 | 88.8 | 114.5 | 27.0 | ~19.5k | **ASSUMED** lineage near introfix; pre plan-only meter |
| local **4019** STEADY n=220 | 323.7 | 53.5 | 137.8 | 206.8 | 30.0 | 19392 | **CONFIRMED** log on disk; different tip/load |

`gpu_idle` on 4008 quote: ~175.8 (GPU busy ~27 of ~205). Idle GPU is real; it does not
make 24 B Shared stores cheaper on the GPU.

### After

| | wall | device_mirror | execute | lock_held | gpu |
|---|---:|---:|---:|---:|---:|
| Track C GPU-write cut | — | — | — | — | — |

**No after band** — no cut to measure. Landing a GPU scatter behind a flag would be
negative ROI (extra encode path, sync risk, timeout surface) for ≤0.3 ms CPU.

---

## Status table

| Item | State | Evidence |
|---|---|---|
| Split named (decide vs write) | **CONFIRMED** | call chain above |
| IR write cost ≪ `device_mirror` | **CONFIRMED** | 40k `write_buffer` = 0.58 ms |
| GPU blit/compute of resolved words pays | **CONFIRMED no** | max save ~0.28 ms; Shared already coherent |
| `device_mirrors` preserved under a cut | N/A | no cut |
| `mirrored_hash` identical | **ASSUMED** identity (no code change); arbiter is scan-only |
| World band after | **BLOCKED** | no paying cut; exclusive lock held by another agent |
| `kIOGPUCommandBufferCallbackErrorTimeout` | N/A | no GPU mirror path shipped |

---

## What would pay instead (out of Track C class)

1. **Re-meter** with plan-only `device_mirror` (Track B `23cbcd8f`) so TITLE wait is not
   charged as mirror CPU.
2. Attack the real top exclusive term that band names (`hold_submit` / wait-on-submit /
   offlock plan CPU) — not IR stores.
3. If decide CPU remains high after the split meter: offlock more of resolve under a pool
   snapshot, or parallel `mirror_plan` — still CPU decide; still not GPU writes.

---

## Pasted microbench output

```text
40,000 write_buffer (lazy mirror): 0.58 ms, phys_footprint delta = 1584.02 KiB
materialize     64 write_typed_buffer:    0.24 ms (3.68 us/view)
materialize    512 write_typed_buffer:    0.68 ms (1.33 us/view)
materialize   1000 write_typed_buffer:    0.81 ms (0.81 us/view)
materialize  10000 write_typed_buffer:   14.01 ms (1.40 us/view)
materialize  40000 write_typed_buffer:   57.27 ms (1.43 us/view)
test gfx::heap_set_tests::typed_buffer_view_cost_benchmark ... ok
```
