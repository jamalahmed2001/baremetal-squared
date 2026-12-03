# Frozen intro part 3 — present-target identity and the early-path wait

Read-only follow-on to `upstream/wt-frozen/reports/frozen-intro.md` and
`upstream/wt-frozen2/reports/frozen-intro-2.md`. Lifted C only:
`lift-arm64/game_scarlett_master/`. Addresses and file:line; no game bytes.

## 1. Missing write to staging `d20` / `d30`

### `f_5227dc0` (`tu_00224.c:136341`)

Equality of two primary qwords: `(r1^r8)|(r2^r9)`; returns the ZF as a
byte in `r0` (1 = equal, 0 = unequal).

### `f_1b507a0` publish gate (`tu_00073.c:58063`–`58096`)

Compares argument blob `(r6+0, r6+16)` to staging
`image+0x14a210d20` / `d30`. On **unequal** (`r0==0` → ZF after `r0&r0`):
`sst128` into `image+0x14a210d20` and `image+0x14a210d84 = 1`. On equal:
no staging write.

### Callers of `f_1b507a0`

| Caller | Site | What it stages |
|--------|------|----------------|
| `f_22571e0` | `tu_00091.c:10892` | via `f_4dd57c0` with `r2=0`, `r8=image+0x144fd1ad0` → blob `(tag, 0)` |
| `f_2257da0` | `tu_00091.c:11586` | `f_4dd57c0`, `r8=image+0x142257860` |
| `f_2257e00` | `tu_00091.c:11614` | `f_4dd57c0`, `r8=image+0x142257e80` |
| `f_1b50740` | `tu_00073.c:58052` | same empty-tag shape as `f_22571e0` |
| `f_2258c70` | `tu_00091.c:12388` | republish from `image+0x147453ee8` if non-zero |
| `f_2258db0` | `tu_00091.c:12462` | republish from `image+0x147453ee8` |
| `f_5a1d5f0` | `tu_00252.c:4275` | explicit `(0,0)` clear |

`f_4dd57c0` empty arm (`tu_00214.c:95132`–`95135`): `*(r1+0)=r8`,
`*(r1+16)=0`. So the init/empty publishers write a **non-zero** primary
qword (the factory/tag), not a zero blob.

### Intro-frame caller

Boot path `f_21b8960` (`tu_00088.c:94814`) calls **`f_22571e0`** after the
graphics bring-up cluster. That is the present-target identity write that
should run before the first `f_23cf6a0` handshake: it publishes staging
`(image+0x144fd1ad0, 0)`, sets dirty `d84`, then flushes via `f_23ca960`
(`tu_00091.c:10895`). Sibling setters `f_2257e00` / `f_2257da0` (from
`f_81b270` / mode switches) publish real targets the same way.

### Why staging / active stay zero

`f_5227dc0` does **not** reject the empty-tag publish: `(tag,0)` ≠
`(0,0)` → unequal → write. A lift-branch difference in the compare is not
indicated. The missing write is therefore that **`f_22571e0` (or a later
real-target publisher) has not completed a non-equal publish before the
freeze** — caller not reached / not finished for the intro frame. Active
`d60`/`d70` stay zero until worker `f_23cf3f0` promotes dirty staging
(`tu_00097.c:71864`); with no staging publish, promote has nothing to copy.

---

## 2. `*(image+0x149c3b740) + 1216`

### Object

`image+0x149c3b740` holds a heap object allocated `0x540` bytes in
`f_22406f0` (`tu_00090.c:56403`–`56409`), constructed by `f_5bfa530` →
`f_1df3c70` (`tu_00079.c:100012`), then further filled by `f_355b800`.
Zeroed on worker teardown at `tu_00097.c:71636`. It is the **GPU/present
command ring / submit controller** for this cluster (vtable at
`image+0x1465f6860`, ring counters at `+1104`/`+1112`, slots from `+80`).

### Field `+1216`

**HANDLE to a semaphore**, not a float/counter at this offset on this
object.

- Create: `f_1df3c70` calls `f_1662430` (`tu_00059.c:37535`) → IAT
  `image+0x146793ac8` (`CreateSemaphore*`, initial count **0**, max
  `0x7fff`), stores the handle at `obj+1216` (`tu_00079.c:100053`–
  `100054`).
- Wait: `f_17bd6e0` (`tu_00063.c:67768`) → `f_2a1be0` → `f_569f0`
  (`WaitForSingleObject`). Used from early idle `f_23cf4c0`
  (`tu_00097.c:71887`–`71888`) and from full-path `f_43c4690`
  (`tu_00183.c:72485`–`72486`).
- Other `+1216` float uses in the lift are **different** structs.

### Writers of the qword / signals of the handle

| Site | Role |
|------|------|
| `tu_00079.c:100054` (`f_1df3c70`) | **create** — store new semaphore HANDLE |
| `tu_00011.c:137063`–`137065` (`f_511b10`) | **signal** — `ReleaseSemaphore` via `f_4daa220` → `f_7330` → IAT `image+0x146793b08`; also sets `obj+8 = 3` |
| `tu_00183.c:71249` (`f_43c3300`) | teardown path loads handle into `f_1534710` (close), not a signal |

No other store to this object's `+1216` after create. The signal wrapper
is reached only through `f_511a80` (`tu_00011.c:137015`):

- `f_23cf6a0` (`tu_00097.c:72018`–`72023`) — if `*(obj+8) != 3`
- `f_23ca960` (`tu_00097.c:66072`–`66076` and later phase sites)
- `f_511a40` (`tu_00011.c:137002`)

When `*(obj+8) == 3`, `f_23cf6a0` **skips** the signal, then still kicks
`+0xcf0` and blocks on `+0xcf8`.

---

## 3. True blocker

**The zero present-target identity** is the true blocker for this freeze
shape (`tu_00097.c:71693`–`71696`).

`+1216` is a real semaphore with a title-side `ReleaseSemaphore` signaler
(`f_511b10`), so it is not “a handle nothing signals.” Zero identity is
what forces the early path `f_23cf4c0`, whose first act is the `+1216`
wait (`tu_00097.c:71887`–`71888`) and which only then can release
`+0xcf8`. The missing intro staging publish is `f_22571e0` at
`tu_00091.c:10892` (caller `f_21b8960` / `tu_00088.c:94814`): that is the
code path that can change the stuck state.

(Immediate worker IP under the early path is still the `+1216` wait; the
signal at `f_23cf6a0`:`72023` is gated on `obj+8 != 3`. Identity is the
root selector; the semaphore skip is a secondary hazard on the same
handshake.)

---

## CONFIRMED

- `f_5227dc0` = primary-qword equality (`tu_00224.c:136341`); unequal →
  staging publish in `f_1b507a0` (`tu_00073.c:58094`–`58096`).
- Intro staging publisher: `f_22571e0` (`tu_00091.c:10892`) from
  `f_21b8960` (`tu_00088.c:94814`); empty blob via `f_4dd57c0` with tag
  `image+0x144fd1ad0`.
- `*(image+0x149c3b740)` = `0x540`-byte present/submit object
  (`tu_00090.c:56409`); `+1216` = semaphore HANDLE created in
  `f_1df3c70` (`tu_00079.c:100054`).
- Signal: `f_511b10` (`tu_00011.c:137065`) `ReleaseSemaphore`; callers
  `f_511a80` from `f_23cf6a0` / `f_23ca960` when `obj+8 != 3`.
- Early-path wait: `tu_00097.c:71887`–`71888`.

## ASSUMED

- Live freeze still has active `d60|d70 == 0` and has not completed
  `f_22571e0`’s non-equal staging publish (or promote) before
  `f_23cf6a0`.
- Worker sits in `f_23cf4c0`’s `+1216` wait (or before its `+0xcf8`
  releases at `71916`/`71933`).

## BLOCKED

- No dump of `image+0x14a210d20/d30/d60/d70/d84`, `*(obj+8)`, or the
  `+1216` semaphore count from the frozen run.
- No worker IP sample to separate “waiting on `+1216`” from “stuck in a
  dispatch after the wait.”
