# Upscaler lift 2 — In / Outsb / Fbld

Date: 2026-11-28  
Branch: `perf/arm-store-hook`  
Commits: `8e4667a3` (lifter) + this report  
Lift dir: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/lift-arm64/amd_fidelityfx_upscaler_xbox`

## Goal

Unblock the last three unsupported mnemonics in the AMD FidelityFX upscaler
image (`Fbld`, `In`, `Outsb`) so `f_19fb0` / `f_26d50` lift and run 365’s
`rt_trap: unlifted function 0x19fb0: … Fbld` goes away. Only this image.

## Fbld — is ST(0) observed?

**No.** Evidence (disassembly of the PE, RVAs only):

| Fact | Detail |
|---|---|
| Site | RVA `0x1a10c` inside `.pdata` range `[0x19fb0, 0x1a144)` (`f_19fb0`) |
| Real end of code | `ret` at `0x1a0fb`; noreturn `call` + `int3` + `nop` at `0x1a103`–`0x1a10b` |
| What `0x1a10c` is | Jump-table base for `mov eax,[r8+rcx*4+1A10Ch]; add rax,r8; jmp rax` at `0x19ff0` |
| Table contents | 14× u32 RVAs: `0x1a0df`, `0x1a000`, `0x1a011`, … `0x1a0cd` (case handlers) |
| “Fbld” decode | First table dword `0x1a0df` as little-endian starts `df a0 …` → iced names it `Fbld` |
| Other x87 in `f_19fb0` | **None** — no `Fld`/`Fstp`/`Fild`/`Fistp`/`Fxch`/… that would read ST(0) |

So the only “Fbld” is jump-table **data** after `int3`, kept reachable by the lifter
because `reachable()` does not stop on `int3` (only on `ud2`/`ret`). No lifted path
loads a BCD into an x87 stack and later reads it: the Cpu has no x87 file
(`rt.h`: `u64 r[16]; X128 x[16]; X128 xh[16]`). Adding one would force a full
relift of every image; not needed here.

## In / Outsb — also table data

Same pattern in `f_26d50` (`.pdata` `[0x26d50, 0x26f29)`):

| Fact | Detail |
|---|---|
| Real end | Tail `jmp` to another function; noreturn `call` + `int3` + `nop` at `0x26eed`–`0x26ef3` |
| Table base | `0x26ef4` (`mov ecx,[rbp+rax*4+26EF4h]; jmp rcx`) |
| False decodes | `Outsb` ×5 and `In eax, dx` over the table dwords |

No host port model exists; these are not live I/O.

## Instructions added (state written)

| Insn | Where | Writes |
|---|---|---|
| `In` | `lift/bits.rs` (next to `Cli` / `Rdtsc`) | dest register ← **0** (AL/AX/EAX form via `wr`) |
| `Outsb` | `lift/bits.rs` | **nothing** (drop) |
| `Fbld` | `lift/legacy.rs` (next to `Fldcw` / `Fninit`) | **nothing** (x87 not modelled; value unobserved) |

## Rebuild (upscaler only)

```bash
# Lifter (side target)
cargo build --release -p victory-recomp --target-dir target-lift-ups
cargo test -p victory-recomp   # green

# Re-lift
./target-lift-ups/release/victory-recomp lift-split \
  …/game/drop-in/amd_fidelityfx_upscaler_xbox.dll \
  …/lift-arm64/amd_fidelityfx_upscaler_xbox 2000
# → 330 functions, 330 lifted, 0 stubbed, 1 units

# Backup + compile (Homebrew clang 23.1.6, documented flags)
cp -c $UPS/libamd_fidelityfx_upscaler_xbox.dylib \
     $UPS/libamd_fidelityfx_upscaler_xbox.dylib.bak-20261128-201003
# clang -arch arm64 -O2 -ffp-contract=off -mcpu=apple-m1 \
#   -mllvm -disable-machine-sink -mllvm -enable-misched=false -DRT_TSO -fPIC -c
# then dynamiclib link with -undefined dynamic_lookup, absolute install_name, -lrt
```

`victory-recomp unsupported` on this PE after the lifter change: **empty**.  
Coverage: 308 / 330 fully lifted in the static sense; remaining first-blockers are
**decode failure** only (22), not instruction gaps. Lift-split still emitted bodies
for all 330 (0 stubs).

## Dylib

| | |
|---|---|
| Backup | `libamd_fidelityfx_upscaler_xbox.dylib.bak-20261128-201003` |
| New sha256 | `c6e905d04cb05aa7fae270247c09e419dbd43e22071bfc690d890936baac5f59` |
| Size | 1 732 104 bytes (was 1 715 592) |
| `unlifted function` strings | **none** |
| `f_19fb0` / `f_26d50` | real `FUNC_PROLOGUE` bodies; switch recovered for the `0x1a10c` table; `In` emits `r0 = (u32)(0);` in the post-`int3` junk of `f_26d50` |

`game_scarlett_master` and other images were not touched.

## Remaining stubs

**Empty** — no `rt_trap("unlifted function …")` left in this image’s unit.

## Verdict

**CONFIRMED** — Fbld’s “value” is jump-table data (never an x87 ST(0) read);
In/Outsb are the same class of post-`int3` table bytes. All three lifted as
documented no-ops; upscaler dylib rebuilt with 0 stubs.
