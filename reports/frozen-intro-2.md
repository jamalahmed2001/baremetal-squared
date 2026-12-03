# Frozen intro part 2 — what gates the frame-done release

Read-only follow-on to `reports/frozen-intro.md` (and `upstream/wt-frozen/reports/frozen-intro.md`).
Lifted C only: `lift-arm64/game_scarlett_master/`. Addresses and file:line; no game bytes.

## 1. What `param+168` and `param+184` are

Worker param is the global object at `image+0x14a210cb8` (thread arg from
`f_23ceed0`, `tu_00097.c:71482`). Offsets alias absolute globals:

| Field | Struct offset | Absolute | Role |
|-------|---------------|----------|------|
| staging id word 0 | +104 | `image+0x14a210d20` | pending present-target identity qword 0 |
| staging id word 1 | +120 | `image+0x14a210d30` | pending identity qword 1 (16 bytes after word 0) |
| **active id word 0** | **+168** | **`image+0x14a210d60`** | **OR-gate input; first qword of active 32-byte identity** |
| **active id word 1** | **+184** | **`image+0x14a210d70`** | **OR-gate input; second primary qword of that identity** |
| staging-dirty | +204 | `image+0x14a210d84` | set when staging changes; drives promote |
| process callback | +192 | `image+0x14a210d78` | `rt_dispatch` target with `&param+168` on the full path |
| wake event | +72 | `image+0x14a210d00` | `CreateEventW` from `f_5ca7b50`; full path waits via `f_433420` |

The 32-byte blob is a retained present-target / resource identity (shared_ptr-shaped:
payload at +0/+16, type tag at +24). `f_5227dc0` (`tu_00224.c:136341`) is equality
of the two primary qwords. Name used below: **active present-target identity**
(`+168` / `+184`), with staging twins at `+104` / `+120`.

### Writers

1. **Init zero** — `f_5bc9de0` (`tu_00260.c:14401`–`14404`) stores 0 to
   `d60`/`d70`/`d20`/`d30` (and clears `d80`/`d84`).
2. **Staging publish** — `f_1b507a0` (`tu_00073.c:58094`–`58096`): if the new
   32-byte identity ≠ staging (`f_5227dc0`), `sst128` into `image+0x14a210d20`
   (covers `+104`…`+135`) and sets `image+0x14a210d84` (= `param+204`).
3. **Promote staging → active** — `f_23cf3f0` (`tu_00097.c:71864`–`71866`):
   `sst128(param+168) = sld128(param+104)` when `+204` is set (copies the first
   16 bytes of the blob into the active slot; gate passes once `+168` is non-zero).
4. **No other absolute stores** to `d60`/`d70` exist in the lift. Relative
   `+168`/`+184` stores elsewhere are other structs.

Publish callers that build an identity then call `f_1b507a0` include
`f_22571e0` / `f_2257da0` / `f_2257e00` / `f_1b50740` (`tu_00091.c`, `tu_00073.c`)
via `f_4dd57c0` (`tu_00214.c:95121`). Empty/`r2==0` path stores
`(r8_factory_or_tag, 0)` into the blob (`tu_00214.c:95132`–`95135`).

## 2. Why they are zero — stuck state

**Init leaves them zero.** They become non-zero only after staging publish +
promote. Until then every `f_23cf210` entry takes the early branch.

Worker start: `f_23ceed0` → `f_5ca7b50` (semaphores) → `f_1ad0ef0` with entry
`f_23cefb0` → `f_23cefe0` loop → `f_23cf210` (`tu_00097.c:71616`).

Gate (`tu_00097.c:71693`–`71696`):

```
r0 = *(param+184) | *(param+168);
if (r0 == 0) goto L_1423cf2cb;   // f_23cf4c0 — no primary release at 71732
```

Main frame path `f_23cf6a0` (`tu_00097.c:72025`, `72039`–`72051`):

1. Always kicks frame-kick `+0xcf0` via `f_1f6e540`.
2. If `d60|d70 == 0` → **`f_23ceeb0`**: `WaitForSingleObject(+0xcf8, INFINITE)`.
3. If non-zero → spin try-wait on `+0xcf8`.

**Stuck state (CONFIRMED from control flow):** active identity still zero;
main has taken the **no-identity / blocking** arm after the frame-kick; worker
is on the **early / idle** arm (`f_23cf4c0`), not the kicked full-frame arm that
try-waits `+0xcf0` at `71705` and releases at `71732`. The part-1 “no-kick return
at `71749`” is the *other* arm (identity non-zero but try-wait failed); with
zero identity that arm is never entered.

## 3. Single most likely cause

**Branch at `tu_00097.c:71696` is taken (identity zero), and `f_23cf4c0` does
not reach its own `f_1f6e8e0(+0xcf8)` releases because it first waits forever
on another handle.**

Evidence:

- `f_23cf4c0` (`tu_00097.c:71885`–`71888`):
  `r1 = *(*(image+0x149c3b740) + 1216); f_17bd6e0(r1)` → `f_2a1be0` →
  `f_569f0` → `WaitForSingleObject(..., INFINITE)`.
- Only after that wait returns does it reach the conditional releases at
  `tu_00097.c:71916` and `71933`.
- Part 1’s claim that the early path “never reaches the release” is therefore
  true **in practice** whenever that `+1216` waitable stays unsignaled — even
  though the release calls exist later in the same function.
- Root of the branch: active identity still 0 because promote
  (`f_23cf3f0`) has not yet run on a published non-empty staging blob before
  this handshake (publish lives in `f_1b507a0` / `f_22571e0` cluster; init
  only zeros).

Not a missing `ReleaseSemaphore` in the lift, and not a host `SetEvent`-on-
semaphore mixup for `+0xcf8` (same as part 1). This is a **title-side ordering /
secondary wait** on the zero-identity idle path.

---

## CONFIRMED

- `param+168` = `image+0x14a210d60`, `param+184` = `image+0x14a210d70`; gate at
  `tu_00097.c:71693`–`71696`.
- Staging twins `+104`/`+120` = `d20`/`d30`; dirty `+204` = `d84`.
- Writers: zero in `f_5bc9de0` (`tu_00260.c:14401`–`14404`); staging in
  `f_1b507a0` (`tu_00073.c:58094`); promote in `f_23cf3f0` (`tu_00097.c:71864`).
- Zero identity → early path `f_23cf4c0`; main with zero identity blocks in
  `f_23ceeb0` after kicking `+0xcf0` (`tu_00097.c:72039`–`72051`).
- `f_23cf4c0` begins with infinite wait on `*(image+0x149c3b740+1216)`
  (`tu_00097.c:71887`–`71888`) before any `+0xcf8` release in that function.

## ASSUMED

- Live freeze has active identity still zero (gate taken); worker is inside
  that `+1216` wait (or otherwise before `71916`/`71933`), not on the
  non-zero/`71749` arm.
- Present-target publish/promote (`f_22571e0` → `f_1b507a0` → worker
  `f_23cf3f0`) has not completed a non-empty active identity before this
  `f_23cf6a0` handshake.

## BLOCKED

- No worker-thread sample proving the IP is at `71888` vs later in
  `f_23cf4c0` vs still in the `f_23cefe0` try-wait loop.
- No dump of `image+0x14a210d60/d70/d84` or `*(image+0x149c3b740+1216)` from
  the frozen run to confirm zero identity and the secondary waitable’s state.
- Exact producer that should `SetEvent`/`Release` the `+1216` handle on this
  idle path is not fully mapped (separate from the `+0xcf8` handshake).
