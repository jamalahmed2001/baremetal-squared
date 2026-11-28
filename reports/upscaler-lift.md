# Upscaler lift — trivial instructions (Cli and friends)

Date: 2026-11-28  
Branch: `perf/arm-store-hook`  
Lift dir: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/lift-arm64/amd_fidelityfx_upscaler_xbox`

## Goal

Run 364 trapped on `f_ed10` in the AMD FidelityFX upscaler image (`Cli`). Lift the
trivial blockers so that function is callable; rebuild only this image's dylib.

## Instructions added (state written)

| Insn | Where | Writes |
|---|---|---|
| `Cli` / `Sti` | `lift/bits.rs` (next to `Cld`) | **nothing** (IF not modelled) |
| `Clc` | `lift/bits.rs` | `F` only: CF ← 0 via `fl_set_cf` (other flags kept) |
| `Leave` | `lift/legacy.rs` (next to `Enter`) | `r4` (RSP), `r5` (RBP); stack pop of saved RBP |
| `Mov` with ES/CS/SS/DS/FS/GS | `lift.rs` `Mov` arm | **nothing** (selector moves are no-ops; `gs_base` stays host-managed) |
| `Stosd` (and unprefixed string `Movsd`/`Cmpsd`) | route into existing `string_op` | `stos`: `[RDI]←EAX`, `RDI+=4` (+ `rt_note_store_n`); `cmps`: flags via `FK_SUB`, `RSI`/`RDI` += 4 |
| `Retf` | `lift.rs` next to `Ret` | `r4` (RSP) += 16 + imm16; then C `return` (CS discarded) |

`rep`/`repe`/`repne` forms were already handled; the gap was unprefixed `Stosd` and
string `Cmpsd`/`Movsd` (gated on an `MemoryESRDI` operand so SSE forms stay on the SSE path).

## Not lifted (remaining stubs)

| RVA | Blocker | Why left |
|---|---|---|
| `0x19fb0` | `Fbld` | x87 BCD load; only `Fldcw`/`Fninit`/… are no-ops today — no x87 stack |
| `0x26d50` | `Outsb` | port I/O; no host port model (same class as `in`/`out`) |

Before: 10 stubs. After: **2 stubs**. `f_ed10` is lifted (no `unlifted function 0xed10`).

## Commands

```bash
# Lifter
cargo build --release -p victory-recomp
cargo test -p victory-recomp

# Re-lift only the upscaler image
./target/release/victory-recomp lift-split \
  /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game/drop-in/amd_fidelityfx_upscaler_xbox.dll \
  /Users/jamalahmed/Desktop/Projects/gta6-as-compat/lift-arm64/amd_fidelityfx_upscaler_xbox \
  2000
# → 330 functions, 328 lifted, 2 stubbed, 1 units

# Backup + rebuild (Homebrew clang 23.1.6)
LIFT=.../lift-arm64
UPS=$LIFT/amd_fidelityfx_upscaler_xbox
cp -c $UPS/libamd_fidelityfx_upscaler_xbox.dylib \
     $UPS/libamd_fidelityfx_upscaler_xbox.dylib.bak-20261128-194721

CLANG=/opt/homebrew/opt/llvm/bin/clang
cd $UPS
for src in tu_*.c table.c rt_unit.c; do
  $CLANG -arch arm64 -O2 -ffp-contract=off -mcpu=apple-m1 \
    -mllvm -disable-machine-sink -mllvm -enable-misched=false \
    -DRT_TSO -fPIC -c -I. "$src" -o "obj/${src%.c}.o"
done
$CLANG -arch arm64 -dynamiclib -o libamd_fidelityfx_upscaler_xbox.dylib \
  obj/*.o -Wl,-undefined,dynamic_lookup \
  -Wl,-install_name,$UPS/libamd_fidelityfx_upscaler_xbox.dylib \
  -Wl,-headerpad_max_install_names -L$LIFT/rt -lrt
```

## Dylib

| | |
|---|---|
| Backup | `libamd_fidelityfx_upscaler_xbox.dylib.bak-20261128-194721` |
| New sha256 | `314337775563b102c71aa4269e4cbbb71e366f4e80a5c82a443498754ae16e0d` |
| Size | 1 715 592 bytes (was 1 352 328) |
| Trap strings left | `0x19fb0` Fbld, `0x26d50` Outsb only |

`game_scarlett_master` and other images were not touched.

## Note on “register ES/GS”

Those stubs were `mov r/m, Sreg` / `mov Sreg, r/m` (opcodes `8c` / `8e`), not segment-override
prefixes. Prefixes on memory ops already treat ES/DS/SS/CS as flat; the new path no-ops the
selector `Mov` forms that previously failed in `gpr()`.
