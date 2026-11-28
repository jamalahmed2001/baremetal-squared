# Why the world's GPU passes stall (22–43% busy; 0.6–21 GB/s)

## Measured target (given; do not re-derive)

Warm world: GPU busy only **22–43%** of `GPUEnd−GPUStart` (`gpu_span` =
wall). Fat CB multi-ms pipes run at **0.6–21 GB/s** vs ~400 GB/s peak
while their footprint floor is **~1.3 ms** (measured ~39 ms offline) —
**stalled**, not band-limited. Three `507×1` siblings
(`2a9c3a0930911a90`, `53ec7735f2310af8`, `6962fe252045c29a`) time out
even at `1×1×1` with a zero root constant. Prior RCA:
`reports/fat-cb-mem.md`, `reports/fat-cb.md`, `reports/three-shaders.md`.

Device for offline `--cost`: **Apple M3 Max**. Harness extended here:
`--cbv-fill`, `--timeout-ms`, `--serial N[,barrier]`.

---

## 1. What the passes wait on (with numbers)

| Hypothesis | Offline test | Result |
|---|---|---|
| **A. Shader spinning on CBV-derived control flow** | `--cbv-fill zero` vs `u32:N` on hangers + multi-ms set | **CONFIRMED** (primary) |
| **B. `memoryBarrierWithScope(Buffers)` / gate serialisation** | `--serial 22,barrier` on a light pipe | **REJECTED** |
| **C. Inter-encoder fence / resource hazard between the 22** | Code + structure of one fat compute CB | **REJECTED** as the multi-ms term |
| **D. Mac bandwidth** | Footprint vs p50 (prior + this run) | **REJECTED** (except `1bad` / filled `d95f`) |

### A — spinning (CONFIRMED)

Hangers share the same root/table shape as the healthy first-hash
`08aeb5e5…` (`slot0×12` UAV + `slot1×19` SRV + Descriptor CBV) but
**0 native `s_barrier`**, **69–111 back-edges**. Single-dispatch
`GPUEnd−GPUStart` (no prior pass, no fence):

| hash | groups | `--cbv-fill` | p50 ms | note |
|---|---|---|---:|---|
| `2a9c…` | 1×1×1 | `zero` | **TIMEOUT >5 s** (prior full wait **~84.5 s**) | non-terminating / huge trip |
| `53ec…` | 1×1×1 | `zero` | **TIMEOUT >5 s** | same |
| `6962…` | 1×1×1 | `zero` | **TIMEOUT >5 s** | same |
| `2a9c…` | 1×1×1 | `u32:1` | **11.7** | terminates |
| `2a9c…` | 1×1×1 | `u32:16` | **12.9** | |
| `2a9c…` | 1×1×1 | `u32:256` | **31.7** | scales with fill |
| `2a9c…` | 507×1×1 | `u32:1` | **15.2** @ **1.1 GB/s** | still stall-class BW |
| `08ae…` | 1×1×1 | `zero` | **0.045** (prior) | same bindings; early-out |

Multi-ms buffer-array pipe `d95f558b…` at labeled `15×270×1` + `--uav-tex auto`:

| `--cbv-fill` | p50 ms | GB/s @ p50 |
|---|---:|---:|
| `zero` | **7.1** | **9.0** |
| `u32:1` | **0.150** | **428** (≈ peak) |
| `u32:16` | **0.164** | **392** |

So the multi-ms / low-GB/s body is **data-dependent loop work inside the
kernel**, not a wait inserted around it. Filling the root CBV collapses
`d95f` onto the bandwidth floor (~47×).

Sibling controls at the same shapes:

| hash | root_cbvs | zero p50 | `u32:1` p50 | verdict |
|---|---:|---:|---:|---|
| `08ae…` | 1 | 0.024 | 0.544 | zero **early-outs**; fill makes it heavier |
| `6d05…` | 1 | 2.07 | 2.08 | fill **no effect** → not root-CBV trip |
| `af1d…` | **0** (no Cbv in `used`) | 3.92 | 4.04 | no root CBV to fill; residual elsewhere |

### B — gate / `Buffers` barriers (REJECTED)

Host `encode_gate` sandwiches the 1×1 gate dispatch in
`memoryBarrierWithScope(Buffers)` (twice per gate). Fat CB has
`gates=2` → four such points. Offline:

```
serial noop x22 (no barrier)        p50 0.063 ms
serial noop x22 (+Buffers barrier)  p50 0.062 ms
barrier tax≈ −0.001 ms over 22 cmds (−0.025 µs/cmd)
```

Barrier tax is **noise**, not tens of ms. Gates cannot explain the ~39 ms
offline body or the in-game ~59 ms CB.

### C — fence / hazard between the 22 (REJECTED as multi-ms cause)

The fat compute CB is **one** Metal compute encoder (`encode_compute`):
inter-encoder fences (`waitForFence` / `updateFence`) sit on pass
boundaries, not between the 22 cmds inside it. Between ordinary
dispatches the host inserts **no** barrier; only gates do. Metal may
still hazard-track `useResource`'d buffers, but a **single** offline
dispatch of `d95f` / a hanger already owns the multi-ms (and the hang) —
no producer exists to wait on.

Frame-level **22–43% busy** (GPU queued the whole span, idle most of it)
is consistent with **kernels that burn wall time while delivering little
useful bandwidth** (spin / sparse touch) plus ordinary cross-pass gaps;
it is **not** explained by gate barriers.

### D — bandwidth (REJECTED for the multi-ms set)

Unchanged from `fat-cb-mem.md`: 528 MiB footprint → **~1.3 ms** at 400
GB/s vs **~39 ms** measured. `1bad…` alone is BW-class (~390 GB/s,
~0.4 ms). After `--cbv-fill u32:1`, `d95f` joins that class (~428 GB/s).

**Verdict:** the passes wait on **themselves** — CBV-driven (and, for
`af1d`/`6d05`, likely SRV-buffer-driven) control flow — not on a host
fence, gate barrier, or Mac bandwidth ceiling.

---

## 2. Zero-CBV pathology

### What hangs

At `groups=1×1×1`, one wave of 64 threads, scratch root CBV all zeros:

- All three 507-siblings **do not finish** within 5 s (full wait previously
  **~84.5 s** for `2a9c` — finite but pathological).
- Flow: **0** native `s_barrier`, **dozens to >100 back-edges**.
- Same descriptor geometry as `08ae…`, which finishes in **~0.05 ms** on
  zeros → difference is **shader body**, not host table layout.

### Mechanism (best fit)

Not a barrier inside divergent control flow (no `s_barrier`). Not a
Metal encoder stall (single dispatch).

**Best fit: loop trip count(s) loaded from the root CBV**, with a zero
path that either:

1. **Wraps** a decrementing counter (`do { … } while (--n)` with `n=0` →
   ~2³² iterations), or
2. Takes a **huge nested** walk when count/flag fields are zeroed.

Evidence for (1)/(2) over a pure infinite `while(true)`:

- Prior full wait of `2a9c` **returned** after ~84.5 s (finite).
- Non-zero uniform fills **terminate**; time **scales** with the fill
  (`u32:1` ~12 ms → `u32:256` ~32 ms at 1×1×1).

`08ae…` on the same zeros **early-outs** (0.024 ms at 15×270) — so a
zero constant is only fatal for some programs in the family. If the
in-game root CBV is ever unbound or left zero for a hanger, that dispatch
alone can own tens of seconds of GPU time (shader/host defect).

`d95f…` is the non-hanging cousin of the same bug class: zeros send it
down a **long** path (7 ms @ 9 GB/s); a small non-zero fill puts it on
the BW floor (0.15 ms @ 428 GB/s).

---

## 3. Fix hypothesis (falsifiable)

**Claim:** Wrong or zero root CBV (and, for `af1d`/`6d05`, likely zeroed
SRV buffer words used as counts) is the dominant stall inside the fat
CB's multi-ms members. Host gate barriers and Mac bandwidth are not.

**Harness (landed, offline only — no game behaviour change):**

```bash
cargo run --release -p victory-metal --target-dir target-rca -- --cost \
  ~/.cache/victory/cache/native-shaders/containers/<hash> \
  --groups … --uav-tex auto --cbv-fill u32:1 --timeout-ms 30000 --iters 4
```

**Predict:**

1. Hangers **finish** with any non-zero `--cbv-fill` (CONFIRMED: `u32:1`
   at 1×1×1 and at 507×1×1). Expectation vs fat-cb-mem's "&lt;1 ms" was
   **too optimistic** for a uniform `u32:1` flood — measured **~12–15 ms**
   even at one group; real constants may do better or worse.
2. `d95f…` at `15×270` with a small non-zero CBV → **≲0.2 ms**, ~peak
   GB/s (**CONFIRMED** with `u32:1`: 0.150 ms, 428 GB/s).
3. `af1d…` / `6d05…` **unchanged** by root `--cbv-fill` (CONFIRMED) →
   next lever is **buffer content** (`--buf-fill` / captured SRV words),
   not root CBV.
4. In-game fat CB (~59 ms): if a warm CBV dump shows zeros/empty binds on
   hangers or `d95f`, fixing the host bind drops those pipes toward the
   filled offline bodies (hangers ~15 ms-class under `u32:1`, `d95f`
   ~0.15 ms). If in-game CBVs are already healthy, reject "empty bind"
   and chase **real trip counts** + SRV buffer fills next.

**Confirm run (we take it; offline first):**

```bash
# Already green offline for (1)–(3); re-check after any bind fix:
cargo run --release -p victory-metal --target-dir target-rca -- --cost \
  ~/.cache/victory/cache/native-shaders/containers/d95f558b98c9a026 \
  --groups 15x270x1 --uav-tex auto --cbv-fill u32:1 --iters 8
# Expect: p50 ≲ 0.2 ms, GB/s near ~400.

cargo run --release -p victory-metal --target-dir target-rca -- --cost \
  ~/.cache/victory/cache/native-shaders/containers/2a9c3a0930911a90 \
  --groups 1x1x1 --cbv-fill u32:1 --timeout-ms 30000 --iters 2
# Expect: finishes (not TIMEOUT); p50 tens of ms or less — not hang.
```

Optional world A/B (human): dump root CBV dword counts only from a warm
`VICTORY_TRACE_*` (sizes/values outside the repo); replay with
`--cbv-fill` from that dump. Fat CB mean should fall only if in-game
constants were wrong/empty.

---

## Harness

```bash
cargo run --release -p victory-metal --target-dir target-rca -- --cost \
  <container> --groups WxHxD --uav-tex auto \
  --cbv-fill zero|inc|u32:N --timeout-ms N --serial N,barrier --iters 8
```

`--cbv-fill` / `--timeout-ms` / `--serial` are **offline probe flags**
(no `VICTORY_*`; they do not change title behaviour). Documented in
`docs/metal-backend.md`.

## Tests

```
cargo test -p victory-metal --target-dir target-rca   # green (incl. cost::tests)
cargo test -p victory-gpu --target-dir target-rca     # 576 ok (1 flaky retry)
cargo test -p victory-shader --lib --target-dir target-rca
# 492 ok; 1 failed pre-existing:
#   emit::wave32_tests::a_branch_on_a_first_lane_read_is_not_uniform_across_the_halves
```

## Status

- **CONFIRMED (offline):**
  - Gate/`Buffers` barrier tax over 22 cmds ≈ **0** → not the stall.
  - Fat CB is one encoder → inter-encoder fences are not inside the 59 ms.
  - Hangers: **TIMEOUT** on zero CBV at 1×1×1; finish with `u32:1/16/256`
    and scale with fill; 0 native barriers; same bindings as fast `08ae`.
  - `d95f`: zero → 7.1 ms @ 9 GB/s; `u32:1` → **0.150 ms @ 428 GB/s**.
  - `af1d` has **no** root CBV; `6d05` ignores root fill → residual is
    not root-CBV (buffer-content ASSUMED).
- **ASSUMED:** zero-path is decrement-wrap or equivalent huge trip;
  `af1d`/`6d05`/`394c` trip counts live in SRV/UAV buffer words; M1
  absolute ms ~2× these M3 numbers; frame 22–43% busy is mostly
  spin/sparse kernels + cross-pass gaps.
- **BLOCKED:** none for offline. Exact in-game root CBV dword values
  (for a dump replay) need a warm constant capture outside the repo.
