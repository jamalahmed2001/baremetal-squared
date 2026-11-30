# Console graphics parity — fork ports onto `ship/v2`

Branch: `graphics/console-parity` (base `ship/v2` @ `2b5f904e`).  
Source: pragyaangaur/VIctory-macOS (`docs/macos.md` graphics switches; GPL-3.0).  
No push.

Verdict key: **CONFIRMED** / **ASSUMED** / **BLOCKED**.

---

## 1. Refusal measurement (before ports)

**CONFIRMED** — tip binary (`wt-ship2` @ `2b5f904e`, same as `ship/v2`), log
`Native-Victory-arm64-recomp/runs/next-004051-1796054864-97673.log`.

- `VICTORY_TRACE_FRAME_TIME=1` (arm-green short check, ~240 s wall).
- Reached world load: `core_restofworld` opened; last `frame=3076`;
  `native draws so far frame=3072 recorded=14412 encoded=14412`.
- **182** `title shader refused` lines, **12** unique reason classes:

```
  74  translation: a lane mask holding lanes elsewhere read as data: written by a scalar instruction of the other width is not supported
  43  translation: a lane-mask join of an untracked mask: data, at a join of several edges is not supported
  25  translation: a lane mask holding lanes elsewhere read as data: not written by a scalar ALU instruction is not supported
  19  translation: a register joining a lane mask and data, read as data is not supported
   8  translation: a lane-mask join of an untracked mask: data, on the host's lanes is not supported
   3  translation: a descriptor's address or format read as data: a dword outside the descriptor is not supported
   3  translation: a lane mask read as data is not supported
   2  translation: an s_barrier the console waves of a lockstep group may reach unevenly is not supported
   2  translation: a lane-mask join of an untracked mask: a value the translation could not make is not supported
   1  translation: a constant buffer's descriptor read as data is not supported
   1  translation: a root UAV or typed root view is not supported
   1  translation: a view address field the table gives as 0: a buffer's swizzle (or a texture's dword 1, #407) is not supported
```

Special classes asked for by this task:

| Pattern | Count |
|---|---:|
| first-lane / 32-lane halves | **0** |
| `left the program early` / iteration-limit barrier | **0** |
| Temporal / TAA / ScreenProbe / Raytrac in reason | **0** |

So: we do **not** refuse TAA via the fork's cap-barrier string; we do **not** refuse
first-lane cross-half reads by that name. Remaining refusals are lane-mask /
descriptor classes (separate from this port list).

Longer world baseline (older tip `666aa6fb`, run `1010`, frame 2368): **307** refusals,
same class shape; still **0** first-lane / cap-barrier / named TAA-ray strings.

---

## 2. Per-class ports

### A. `VICTORY_RAY_SKIP` — `5e04c576`

| | |
|---|---|
| Console effect we lacked | Shadow-ray / probe-activation work against unbuilt BVH → white radial flashes, probe noise |
| Port | `crates/victory-gpu/src/ray_skip.rs` + `pipeline` note + `glue` early-out next to BVH skip |
| Default | **unset/off = no change** (differs from fork's activate+shadow default) |
| Refusal count | N/A (dispatch skip, not translation). Before/after refusals unchanged when unset |
| Picture | **BLOCKED** live A/B — exclusive world slot busy; offline picture arbiter not on `ship/v2` tip (`fix/offline-picture`). Unit tests **CONFIRMED** |
| Attribution | fork `ray_skip.rs` / cool_fox `8cc31ab3` |

```
test ray_skip::tests::… 4 passed
```

### B. `VICTORY_AMBIENT=estimate` — `5e1a6066`

| | |
|---|---|
| Console effect we lacked | Ray-traced screen-probe indirect light (dark interiors / wrong bounce) |
| Port | `ambient_set` + `ambient_estimate_set` + thin `ambient` announce/classify |
| Default | unset/off |
| Refusal count | unchanged (stand-in, not translator) |
| Picture | **BLOCKED** — Metal inject of the HLSL passes not wired (fork is D3D12 `ambient*.rs`). Policy/tests **CONFIRMED**; picture **no-change** until inject lands |
| Attribution | Belobug `4f62c2a`; avatarmanz `9576c45f` |

```
test ambient* … 30 passed
```

### C. `VICTORY_BARRIER_AFTER_CAP` / `VICTORY_CAP_BARRIERS` — `8127a5bd`

| | |
|---|---|
| Console effect | TAA resolve / lighting / tile-list must translate (black screen when refused) |
| Measurement | **0** cap-barrier refusals on tip — we already keep `s_barrier` after capped loops |
| Port | `emit::cap_barriers_refused` + cache key; `=1` hang-hunt only. Old name `BARRIER_AFTER_CAP=1` ≡ our default |
| Refusal before/after | before 0 of that class; after (default) still 0 |
| Picture | **ASSUMED** already correct for black-screen; hang-hunt analysis (`step_and_cap`) not ported — `=1` does not yet refuse |
| Attribution | fork `emit::cap_barriers_refused` / #497 |

### D. `VICTORY_HALVES_FIRST_MEET` — `291bd0c5`

| | |
|---|---|
| Console effect | Divergent first-lane reads match console-wide first active lane |
| Measurement | **0** `FIRST_ACROSS` refusals; we use lockstep / `mesh_first_lane` / per-half reads |
| Port | `emit::halves_first_meet` + cache key (`=0` would keep refusal when that path exists) |
| Picture | **ASSUMED** no-change today (meet lowering not imported; no refusal gap to close) |
| Attribution | fork `halves_first_meet` / `lower::meet` |

---

## 3. Offline picture

`VICTORY_TRACE_PICTURE` + `victory-metal --replay --picture` / `--compare-presents` live on
`fix/offline-picture` (`reports/offline-picture.md` there), **not** merged into this
`ship/v2` tip. Present MAD A/B for RAY_SKIP / AMBIENT therefore **BLOCKED** here.

When that arbiter is available: capture with switch unset vs
`VICTORY_RAY_SKIP=activate,shadow` (and later `VICTORY_AMBIENT=estimate` once Metal inject
exists); expect fewer white flashes / more fill light, MAD > 0 in the intended direction.

---

## 4. Still missing vs console / fork headline

| Gap | Status |
|---|---|
| White ray flashes (activate/shadow on unbuilt BVH) | Switch ported; **needs measured on-run** with `VICTORY_RAY_SKIP=activate,shadow` |
| Ray-traced indirect light | Policy ported; **Metal inject open** |
| ~dozen compute shaders for 32-lane waves (lane-mask / descriptor) | Still refused (182 on tip) — not these five switches |
| Cap-barrier hang-hunt analysis | Switch only; no `step_and_cap` |
| First-lane meet lowering | Switch only; no `meet.rs` |
| Offline picture arbiter on `ship/v2` | Not present |

---

## 5. Commits (no push)

```
291bd0c5 shader: VICTORY_HALVES_FIRST_MEET cache-keyed switch
8127a5bd shader: VICTORY_CAP_BARRIERS hang-hunt switch (default off)
5e1a6066 gpu: VICTORY_AMBIENT / =estimate policy (Metal inject still open)
5e04c576 gpu: VICTORY_RAY_SKIP leaves named ray passes out while BVH is held back
```

Tests run: `cargo test -p victory-gpu --lib ray_skip` (4 ok);
`cargo test -p victory-gpu --lib ambient` (30 ok);
`cargo test -p victory-shader --lib every_environment_switch_the_translator_reads_is_keyed` (ok).
