# Relift — store-hook runtime + lifted units

Date: 2026-11-28  
Branch: `perf/arm-store-hook`  
Lift: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/lift-arm64`  
Stamp: `20261128-184313`

## Why

The store-hook inlines live in `rt.h` (`sst*` → `rt_note_store_n`). Lifted units bake that
header at compile time, so a runtime-only `librt.dylib` refresh is not enough. This pass copies
the new `rt.h` / `rt_host.c`, rebuilds `librt.dylib`, recompiles every unit that includes `rt.h`,
and relinks the image dylibs.

## Backup

| File | Backup |
|---|---|
| `rt/librt.dylib` | `rt/librt.dylib.bak-relift-20261128-184313` (52 KiB) |
| `game_scarlett_master/libgame_scarlett_master.dylib` | `game_scarlett_master/libgame_scarlett_master.dylib.bak-relift-20261128-184313` (3.0 GiB) |

APFS clone (`cp -c`). Free space before start was tight (~14 GiB reported); after clones/purge the
volume had tens of GiB free and stayed comfortable through the relink.

## Sources copied

From `crates/victory-recomp/src/`:

```bash
# Shared runtime dir (plain header + host)
cp crates/victory-recomp/src/rt.h crates/victory-recomp/src/rt_host.c "$LIFT/rt/"

# Image dirs: the lifter writes RT_HEADER = rt.h ‖ rt_vec.h (see lift.rs).
# Copying only rt.h omits xz / h_* helpers and does not compile. game_scarlett_master/rt.h
# on disk was already truncated to plain rt.h (19 555 B, no xz); other images still had
# the 52 402 B concatenation. All image dirs refreshed to the new concat (54 118 B).
cat crates/victory-recomp/src/rt.h crates/victory-recomp/src/rt_vec.h > "$LIFT/<stem>/rt.h"
```

Image dirs updated: `game_scarlett_master`, `amd_fidelityfx_loader_xbox`,
`amd_fidelityfx_upscaler_xbox`, `bink2scarlett`, `libhttpclient.gdk`, `msvcp140`,
`vcruntime140`, `vcruntime140_1`, `xboxbvhbuilder`.

## Runtime rebuild

```bash
cd "$LIFT"
clang -arch arm64 -O2 -ffp-contract=off -DRT_MULTI -dynamiclib \
  -I rt rt/rt_host.c -o rt/librt.dylib
# later relinked with absolute -install_name and -headerpad_max_install_names
```

One benign `noreturn` warning from `rt_host.c`.

### `librt.dylib` symbols (confirmed)

```text
_rt_note_store_n
_rt_store_hook_arm
_rt_store_hook_armed
_rt_store_hook_clear
_rt_store_hook_install
_rt_store_hook_overflowed
_rt_watch_install
```

Size: **54 456** bytes (was 53 600 before this pass).

## Unit compile flags — verification

Documented ship line (`docs/recompiler.md`, `reports/scratch-2026-11-25/arm64-pr115-bringup.md`,
`clang-lift-unit.sh`):

```text
clang -arch arm64 -O2 -ffp-contract=off -mcpu=apple-m1 \
  -mllvm -disable-machine-sink -mllvm -enable-misched=false -DRT_TSO -fPIC -c
```

**How verified** (unchanged unit, old header still on disk for that image): rebuild
`vcruntime140/tu_00000.c` against the existing `vcruntime140/rt.h` and compare to
`vcruntime140/obj/tu_00000.o`.

| Probe | Flags delta | Object size | vs orig 970 304 |
|---|---|---|---|
| Homebrew clang 23.1.6 + ship line | — | **970 024** | **Δ 280 B** |
| Apple clang 21 + ship line | — | 956 712 | Δ 13 592 |
| Ship line **without** `-DRT_TSO` | no TSO | 833 232 | Δ 137 072 |
| Without `-mllvm -enable-misched=false` | — | 957 584 | (Apple) |

Global symbol count stayed **317** for ship-line vs original. Exact byte identity failed only by
toolchain micro-drift (Homebrew clang ≈ original; Apple clang farther). Dropping `-DRT_TSO`
shrinks the object by ~14%, so **`-DRT_TSO` was used**. Sink/misched disables and
`-ffp-contract=off` / `-O2` / `-mcpu=apple-m1` match the documented line and the closest size.

Toolchain used for the relift: **Homebrew clang 23.1.6** (same as the closest match).

`rt_unit.o` is too small (592 B) to discriminate flags — all variants matched it bit-for-bit.

## Unit rebuild + link

```bash
# 281 sources (279 tu_*.c + table.c + rt_unit.c), -j10 under nice
find game_scarlett_master -maxdepth 1 \( -name 'tu_*.c' -o -name 'table.c' -o -name 'rt_unit.c' \) -print0 \
  | nice xargs -0 -n1 -P 10 /tmp/relift-cc-one.sh
# → ok=281 fail=0, wall ~23 min, err log empty

clang -arch arm64 -dynamiclib -o game_scarlett_master/libgame_scarlett_master.dylib \
  obj/*.o -Wl,-undefined,dynamic_lookup \
  -Wl,-install_name,$LIFT/game_scarlett_master/libgame_scarlett_master.dylib \
  -Wl,-headerpad_max_install_names -L$LIFT/rt -lrt
```

- **276 / 279** `tu_*.o` reference `_rt_note_store_n` (three units have no shared stores).
- Small DLL images rebuilt and relinked the same way (8 stems).

### Dylib sizes

| Dylib | Before (bak) | After |
|---|---|---|
| `rt/librt.dylib` | 53 600 | **54 456** |
| `libgame_scarlett_master.dylib` | 3 184 340 672 (~3.0 GiB) | **1 474 285 728** (~1.4 GiB) |

The game dylib shrink tracks the new header/codegen (a probe rebuild of `tu_00000` with the new
concat header was ~8.0 MiB vs the old 17.0 MiB object under the same flags) — not a flag miss.
Undefined from the game dylib: `_rt_note_store_n` → resolved via absolute `librt.dylib` dependency.

## Headless load verify

```bash
export VICTORY_LIFT_DIR=$LIFT
export VICTORY_GUESS_GRAPHICS=1 VICTORY_NO_HANG_WATCHDOG=1
# arm64 victory built from this branch into target-relift-arm/
nice $BIN run --execute --headless --console series-s --unimplemented zero <game>/game_scarlett_master.exe
# killed after 45 s
```

Log: `runs/20261128-190945-relift-wtcO9s/victory.log`

| Check | Result |
|---|---|
| Missing / undefined symbol / dyld | **none** (0 matches) |
| Frames presented | 1 → 2 → 4 → … → **512** (glue also logged frame=704 before stop) |
| Audio / DStorage | WASAPI releasing frames; DStorage throughput lines present |
| How it ended | `# stopped by --seconds` then clean SIGTERM drain |

Title booted and presented frames with the new lift; no symbol load failure.

## Verdict

**CONFIRMED** — runtime and lifted units rebuilt with the store-hook; headless arm load presents
frames with no missing-symbol error. Flag set verified against an unchanged unit (Homebrew clang
ship line; `-DRT_TSO` required).
