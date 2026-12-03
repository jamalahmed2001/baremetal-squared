# Frozen intro — main waits forever on `image+0x14a210cf8`

Read-only analysis of the lifted title at
`lift-arm64/game_scarlett_master/` and the POSIX waitables in
`Native-Victory-arm64-recomp`. Addresses only; no game bytes.

## 1. What the four semaphores are for

`f_5ca7b50` (`tu_00262.c:21950`) creates four `CreateSemaphoreExW` handles
(initial count 0) and stores them at `image+0x14a210ce0`, `+0xce8`, `+0xcf0`,
`+0xcf8`, then one event at `+0xd00`. Caller is `f_23ceed0`
(`tu_00097.c:71477`), which also starts the worker thread
(`f_1ad0ef0` with entry `f_23cefb0`, param `image+0x14a210cb8`).

Those four slots are fields of that param struct (`cb8+40/48/56/64`):

| Slot | Address | Role |
|------|---------|------|
| +40 | `image+0x14a210ce0` | stop/shutdown kick → worker |
| +48 | `image+0x14a210ce8` | worker-ready → init |
| +56 | `image+0x14a210cf0` | frame-kick → worker |
| +64 | `image+0x14a210cf8` | frame-done → main |

Cluster:

- `f_23ceeb0` (`tu_00097.c:71472`): blocking wait on `+0xcf8` (count 1 → `f_2a1be0` → `f_569f0` → `WaitForSingleObject(..., INFINITE)`).
- `f_23ceed0` (`tu_00097.c:71500`): init spin try-waits `+0xce8` via `f_5441be0` (timeout 0).
- `f_23cb280` (`tu_00097.c:66730`): try-wait on `+0xcf8`.
- `f_23ceea0` (`tu_00097.c:71469`): thin try-wait wrapper (used on `+0xcf0` from the worker).

In one line: they are a **CPU render/present worker frame handshake**, not GPU fence objects.

## 2. Who should signal `+0xcf8`

A naive grep of the four globals for `ReleaseSemaphore` only sees creates and
waits. The release is **indirect**: handle in `r1`, then `f_1f6e8e0`.

`f_1f6e8e0` (`tu_00082.c:42232`): `r2 = 1; f_4daa220` → `f_7330`
(`tu_00000.c:10553`) → IAT `image+0x146793b08` (`ReleaseSemaphore`).

Call sites that load `struct+64` (= `image+0x14a210cf8`) then call it:

- `tu_00097.c:71731`–`71732` — normal frame-done path inside `f_23cf210` (primary).
- `tu_00097.c:71624`–`71625` — worker exit when `+0xce0` try-wait succeeds.
- `tu_00097.c:71916`–`71917` and `71933`–`71937` — other paths in the same worker cluster (`f_23cf4c0` region).

Related releases of the siblings (for the ledger):

- `+0xce8`: worker startup `f_23cefe0` `tu_00097.c:71603`–`71606` (`sld64(r6+48)` → `f_4daa220`).
- `+0xce0`: `f_23cf5d0` `tu_00097.c:71964`–`71967`.
- `+0xcf0`: `f_1f6e540` `tu_00082.c:41939`–`41942` (main frame path `f_23cf6a0` at `tu_00097.c:72025`).

**Not D3D12:** none of the four handles are passed to `SetEventOnCompletion` /
queue `Signal`/`Wait`. The closest “host signals the handle” story does not
apply here; the title itself is supposed to `ReleaseSemaphore` via `f_1f6e8e0`.

## 3. Why it is not signalled (single most likely)

**The title never reaches the release for the pending frame** — the worker does
not hit `f_1f6e8e0` at `tu_00097.c:71732` while main sits in `f_23ceeb0`.

Handshake in `f_23cf6a0` (`tu_00097.c:72025` then `72051`): main
`ReleaseSemaphore(+0xcf0)`, then `WaitForSingleObject(+0xcf8, INFINITE)`. The
worker’s matching path is `f_23cf210`: try-wait `+0xcf0` (`tu_00097.c:71705`),
do frame work, then `f_1f6e8e0(+0xcf8)` at `71732`. If try-wait fails, control
goes to `L_1423cf2ec` (`tu_00097.c:71749`) and **returns without releasing
`+0xcf8`**. If try-wait succeeds but work before `71732` never finishes, same
symptom.

Not the “host `SetEvent` on a semaphore” failure mode for these four: they are
signalled with `ReleaseSemaphore`, not `SetEventOnCompletion`.

## 4. Rust cross-check (`SetEvent` vs semaphore)

- `SetEvent` (`host_posix.rs` ~526): `event_of` accepts only `Object::Event`;
  otherwise `ERROR_INVALID_HANDLE` and return 0.
- `ReleaseSemaphore` (`host_posix.rs` ~569): requires `Object::Semaphore`.
- `posix::set_event` (`lib.rs:29`): calls `SetEvent` — what fence completion
  uses via `set_event_hook` → `signal_event`.

**Reachable for these four?** No, on the paths above. They are created as
semaphores and released with `ReleaseSemaphore`. Handing one to `SetEvent` /
`set_event` would be a no-op (`ERROR_INVALID_HANDLE`), but the lifted frame
handshake does not do that. (A separate event is stored at `image+0x14a210d00`
in `f_5ca7b50`; the lift never loads that global again.)

---

## CONFIRMED

- Four semaphores created in `f_5ca7b50` (`tu_00262.c:21950`–`21963`); init +
  worker start in `f_23ceed0` (`tu_00097.c:71477`–`71501`).
- Main freeze wait: `f_23ceeb0` (`tu_00097.c:71472`) → `f_2a1be0`
  (`tu_00006.c:70556`) → `f_569f0` (`tu_00000.c:91916`) on `image+0x14a210cf8`.
- `+0xcf8` release wrapper: `f_1f6e8e0` (`tu_00082.c:42232`); primary caller
  `tu_00097.c:71732` inside `f_23cf210`.
- `+0xcf0` kick from main: `f_1f6e540` (`tu_00082.c:41939`) at
  `tu_00097.c:72025` in `f_23cf6a0`.
- Struct layout: `image+0x14a210cb8 + {40,48,56,64}` = `ce0/ce8/cf0/cf8`.
- `SetEvent` rejects non-events (`host_posix.rs:526`–`529`); fence hook is
  `posix::set_event` (`lib.rs:29`).

## ASSUMED

- Live freeze is the main↔worker frame handshake deadlocked because the worker
  has not executed `tu_00097.c:71732` for the current kick (stuck earlier in
  `f_23cf210`, or looping the no-`cf0` path at `71749`), not a host object-type
  mixup on these handles.
- Run-time release ledger `0,1,0,2` is create order `ce0,ce8,cf0,cf8` (worker
  ready once; some earlier `cf8` releases already consumed).

## BLOCKED

- No worker-thread sample for the same run, so the exact stall inside
  `f_23cf210` (which call before `71732`) is not pinned.
- Whether a prior `cf8` release was lost to an unmatched wait vs never produced
  for this frame is not separable from the given stack alone.
