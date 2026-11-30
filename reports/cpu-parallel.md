# CPU parallel host: one pool for every per-item term

Date: 2026-11-28  
Branch: `perf/cpu-parallel-everything` (from `perf/cpu-lock-contention` / `ed14bc7e`)  
Prior: `reports/arm-parallel.md`, `reports/harvest-conflict.md`, lock batch on base (`3f0aa49d`…)

## Rules kept

1. **One pool.** `VICTORY_PARALLEL_HOST` std workers only. Harvested within-texture rayon stays unmerged (`ed14bc7e`).
2. **No shared map lock per chunk.** Follow takes one `PoolTable::map_snap`, then hashes ranges lock-free. Remirror snapshots stamps/records then classifies without `Cell` mutation on workers.
3. **Width from measurement**, not core count (table below → **6**).

## Per term

| term | item | mechanism |
|---|---|---|
| sync | one texture (read/hash/detile) | existing `prepare` / probe fan-out via `parallel_host::prepare_threads` / `workers` |
| prep | one descriptor record (stamp/record dirtiness) | `classify_remirror_batches` then serial mirror + stamp revalidate |
| follow | one distinct page range | `signatures_over_snap` over `map_snap`; serial `mirror` apply |
| execute | composition of follow+prep+group+backend | follow+prep parallelised; group stays cheap/serial |
| backend | one pass / command | **serial** — Metal encoders share host `RefCell` state + commit order |

## Offline scaling (modelled frame, release)

`cargo test -p victory-gpu --release --lib parallel_host_offline_measurement -- --ignored --nocapture`

| workers | wall | speedup vs 1 |
|---:|---:|---:|
| 1 | 2.381 ms | 1.00× |
| 2 | 1.406 ms | 1.69× |
| 4 | 0.769 ms | 3.10× |
| 6 | 0.679 ms | 3.51× |
| 8 | 0.608 ms | 3.92× |

Chosen width: **6** (returns flatten after 4–6; 8 adds little).

## World medians (draw count attached)

Quarantine: build finished before run; no cargo/rustc/other game during measure; `VICTORY_METAL_TEXTURE_BUDGET_MB=4348`; no `DROP_TOP_MIP`; L2/L3 off; >150 world frames.

| run | flag | wall | execute | prep | follow | sync_prepare | backend | gpu | draws | lock_takes | lock_wait |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 376 | (baseline pre-fan-out tree) | 461.7 | 173.2 | 73.5 | 71.2 | 73.8 | 18.3 | 169.5 | 5964 | 52147 | 1798.9 |
| TBD | off | | | | | | | | | | |
| TBD | `PARALLEL_HOST=1` workers=6 | | | | | | | | | | |

Site table / `frame account:` overlap: filled after quarantined A/B.

## Pixel-identical

PPM dumps with/without `VICTORY_PARALLEL_HOST` at the same world frame (budget 4348). Diff counts TBD after prove.
