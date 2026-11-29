# CPU parallel host: one pool for every per-item term

Date: 2026-11-28/29  
Branch: tip `84857165` on `perf/cpu-parallel-everything` (from `perf/cpu-lock-contention` / `ed14bc7e`)  
Prior: `reports/arm-parallel.md`, `reports/harvest-conflict.md`

## Rules kept

1. **One pool.** `VICTORY_PARALLEL_HOST` std workers only. Harvested within-texture rayon stays unmerged (`ed14bc7e`).
2. **No shared map lock per chunk.** Remirror snapshots stamps/records then classifies without `Cell` mutation on workers.
3. **Width from measurement**, not core count → **6**.

## Per term

| term | item | shipped | note |
|---|---|---|---|
| sync | one texture | yes | `prepare` / probe via `parallel_host::workers` (sole texture fan-out) |
| prep | descriptor record | gated | parallel classify only if ≥2 tables **and** ≥2048 records (spawn storm otherwise: run 392 prep 51→973) |
| follow | page/view | **serial** | second title_view pass doubled follow 85→183 (runs 394–398); iteration dominates |
| execute | composition | partial | gated remirror + sync; group stays cheap |
| backend | pass/command | **serial** | Metal encoders share host `RefCell` + commit order |

## Offline scaling (modelled frame, release)

| workers | wall | speedup vs 1 |
|---:|---:|---:|
| 1 | 2.381 ms | 1.00× |
| 2 | 1.406 ms | 1.69× |
| 4 | 0.769 ms | 3.10× |
| 6 | 0.679 ms | 3.51× |
| 8 | 0.608 ms | 3.92× |

Chosen width: **6**.

## World medians (draw count attached)

Quarantine: build then run; no cargo during measure; budget **4348**; no `DROP_TOP_MIP`; L2/L3 off.  
World-ish = `execute≥150`, `cmds≥2000`, `wall<2000`.  
`gpu` on this lock-batch base is elevated (~650–770) vs clean ~170 (known pending-list drain starvation; separate lockcont fix).

| run | flag | n | wall | execute | prep | follow | sync_prepare | backend | gpu | draws | lock_takes | lock_wait |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 376 | prior (ref) | 397 | 461.7 | 173.2 | 73.5 | 71.2 | 73.8 | 18.3 | 169.5 | 5964 | 52147 | 1798.9 |
| 397 | off | 25 | 797.2 | 177.3 | 50.7 | 89.7 | 88.9 | 20.6 | 672.6 | 4672 | 12539 | 1179.4 |
| 399 | on w=6 | 37 | 893.5 | 186.6 | 58.9 | 91.9 | 88.6 | 19.1 | 774.4 | 4802 | 12348 | 1288.1 |
| 400 | off | 27 | 771.0 | 181.3 | 52.6 | 88.9 | 88.2 | 18.1 | 652.8 | 4594 | 12450 | 1042.0 |
| 392 | on (bad remirror) | 109 | 1553.4 | 1158.3 | 972.6 | 180.2 | 53.5 | 12.1 | 764.7 | 4527 | 11869 | 3857.9 |

`draws>3000` looser window (more samples): 397 follow 40.9 / sync 54.2; 399 follow 40.5 / sync 51.4 — follow no longer regresses after dropping the pre-pass.

### Site table (397 off)

Top wait: `glue.rs:2412` (n≈3.7k, wait hundreds of ms); `mirror` not among top sites (lock batch). Worst `max_wait` on those lines ~20–30 ms.

### Frame account

Account lines show small `cpu_guest_plus_held` (~1) and `residual_wall_minus_cpu` (~31) vs large wall `gpu` — present-interval accounting; wall frames still show CPU+GPU both large on this base (drain starvation). Overlap ceiling not unlocked here.

## Pixel proof

`VICTORY_FRAME_DUMP=60` on 399 (ON) vs 400 (OFF): dump frames **1722** vs **1725** (near-matched progress).  
Payload diff **5 520 147 / 6 220 800 bytes (88.7%)**; sha16 off `e0c9fb5a444521f1` on `ddea0aa3e66beeed`.  
Not pixel-identical at present (load/intro content moves between those three frames). Offline: remirror classify and model_frame assert serial==parallel byte/index identity.

## Commits

- `bace1851` map_snap + `signatures`  
- `a5820f54` remirror stamp classify  
- `896cb985` workers=6 + report  
- `2205642b` remirror ≥2 tables & ≥2048 records  
- `84857165` follow stays single serial pass
