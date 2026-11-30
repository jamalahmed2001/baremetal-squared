# Steals 4: skip-compile + defer-record + write guards

Branch: `perf/steals4` (from `integ/v3` @ `512130ef`)  
Worktree: `upstream/wt-steals4`  
Device: Apple Silicon; Spotlight indexing disabled  
Harness: `T/opencode/arm-capture.sh` + world medians draws∈[3000,6000], wall&lt;500  
Binary sha16 after: `97221f0ec9b999da` (`target-steals4/.../victory` @ `59c90930`)  
Binary sha16 baseline: `44fb8e1c39063814` (`target-steals4-base/.../victory` @ `512130ef`)  
Bands: `runs/steals4-bands.sh` → next-004801 / next-004802

## Commits

| | hash | steal |
|---|---|---|
| 1 | `59c90930` | #926 — omit builder/ray compile while `VICTORY_BVH_BUILDER` off |
| 2 | — | #924 DEFER_RECORD — **BLOCKED** (Wine-only) |
| 3 | — | #921/#922 write guards / inplace marked — **BLOCKED** (Wine-only) |
| 4 | — | pr/536 + pr/359 — **already present** (no commit) |

---

## 1. Sibling `#926` — avoid compiling disabled builder and ray pipelines

**What:** While `VICTORY_BVH_BUILDER` is unset/`0`, do not prewarm-translate or Metal-compile builder-origin pipelines, nor ray passes `VICTORY_RAY_SKIP` leaves out. Sibling marks Wine `Pending` with `CompileOmission` before early/first-use queues.

**Already present?** **Partial.** Dispatch already skipped (`skip_builder_dispatches` / `skip_ray_dispatches` before `pipe()`), but prewarm still translated those containers.

**Adaptation:** Native `compile_omission` in `native/shaders.rs`; gate `pipeline::prewarm`, `make_host_pipe`, and `thread_pipe`. Frame line adds `compile_omissions`. Ray-skip start lines say pipelines are not compiled unless `VICTORY_BVH_BUILDER=1`. No new switch (sibling: none needed). Tests: `compile_omission_requires_builder_to_be_permanently_disabled`, updated ray_skip line asserts (9/9 ok).

**Pipeline-compile count (CONFIRMED):**

| | baseline 4801 | omit 4802 |
|---|---:|---:|
| `compile_omissions` | absent (0) | **52** |
| omission reason logged | — | `BVH builder disabled` (once) |
| prewarm log peak `n=` | 16384 | 16384 |

52 builder-origin shaders skipped from prewarm/first-use. RayPassSkipped bit not observed this run (few named ray programs vs spilled builders).

**Band (CONFIRMED)** — same machine, tip vs tip+#926:

| | 4801 baseline n=234 | 4802 omit n=717 | Δ |
|---|---:|---:|---:|
| wall | 251.7 | 281.3 | +11.8% |
| lock_held | 156.9 | 155.4 | −1.0% |
| execute | 103.8 | 98.2 | −5.4% |
| prep | 51.1 | 48.2 | −5.7% |
| gpu | 24.6 | 131.6 | (phase noise; see note) |
| remirror | 28.9 | 29.0 | flat |
| mirrors | 87759 | 84770 | −3.4% |
| draws | 4623 | 4511 | −2.4% |
| cmds | 9242 | 8954 | −3.1% |
| timeouts | 9 | 11 | +2 |

Note: baseline exited at frame 2688 (rc=143 TERM, ~4.5 min); omit reached frame 3136 (rc=70). Sample counts differ (234 vs 717). GPU median swing is not attributed to omit-compile (dispatch already skipped builders). Counts within a few percent.

**Moved the frame?** **No (CONFIRMED)** — wall/lock_held did not improve; omit-compile is load/prewarm waste removal, not a settled-frame cut. Picture: **ASSUMED** (no TRACE_PICTURE).

Paste:

```
BEFORE 4801 tip 512130ef n=234
  wall=251.7 lock_held=156.9 execute=103.8 prep=51.1 remirror=28.9 gpu=24.6
  mirrors=87759.5 draws=4623.0 cmds=9242.0 timeouts=9 compile_omissions=absent

AFTER 4802 59c90930 omit-compile n=717
  wall=281.3 lock_held=155.4 execute=98.2 prep=48.2 remirror=29.0 gpu=131.6
  mirrors=84770.0 draws=4511.0 cmds=8954.0 timeouts=11 compile_omissions=52
```

---

## 2. Sibling `#924` — `VICTORY_DEFER_RECORD`

**What:** Title list calls written down in a few words on the title thread; translated at Close on a `victory-translate` pool (`list/defer.rs` ~1250 lines, `windows::Win32`).

**Already present?** **No.** Native already records `Cmd`s at the COM call into `NativeList` and remirrors/preps/encodes at Execute / held pump.

**Adaptation:** **BLOCKED** — Wine-only; not a one-commit native port (same as steals2).

**Moved the frame?** **BLOCKED.**

---

## 3. Sibling `#921` / `#922` — write guards + inplace marked

**What:** `VICTORY_GPU_WRITES_GUARDED=1` leaves page guards on at landing. `VICTORY_INPLACE_MARKED_ONLY` / `VICTORY_INPLACE_MARKED_WIDENED` leave declared in-place ranges to shader page marks.

**Already present?** **No.** `watch.rs` / `host.rs` / `alias.rs` landing path are `#[cfg(windows)]`. Native copy-back is `Title::copy_back` — no VirtualProtect guard storm.

**Adaptation:** **BLOCKED** for native world band.

**Moved the frame?** **BLOCKED.**

---

## 4. Our `pr/536` + `pr/359`

### `pr/536` / mesh-limit constant + queue reuse

**Already present?** **Yes (CONFIRMED).** Ancestor `3fd3e034` — shader crate `METAL_MESH_OUTPUT_BYTES`; native uses it.

### `pr/359` / one host texture per range of title memory

**Already present?** **Yes (CONFIRMED).** Ancestor `69d0038a` — still the textures/`alias_placed` path.

**Moved the frame?** n/a — already on integ/v3 tip.

---

## Band table

| leg | run | n | wall | lock_held | execute | prep | gpu | compile_omissions | draws | timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tip baseline | 4801 | 234 | 251.7 | 156.9 | 103.8 | 51.1 | 24.6 | absent | 4623 | 9 |
| #926 omit-compile | 4802 | 717 | 281.3 | 155.4 | 98.2 | 48.2 | 131.6 | **52** | 4511 | 11 |

## Which moved the frame?

| steal | moved frame? |
|---|---|
| #926 omit-compile | **No** — compile_omissions 0→52 CONFIRMED; settled wall not down |
| #924 DEFER_RECORD | **BLOCKED** — Wine-only |
| #921/#922 guards | **BLOCKED** — Wine-only |
| pr/536 + pr/359 | already present |
