#!/usr/bin/env bash
# Rebuild already-lifted translation units in a lift tree (does not re-lift).
# Default flags match docs/recompiler.md title build line (apple-m1). Opt-in:
#   VICTORY_LIFT_MCPU=apple-m3   — retarget codegen (default apple-m1)
#   VICTORY_LIFT_LTO=thin        — compile+link with -flto=thin (default off)
#   VICTORY_LIFT_PGO=generate|use — Clang instrumentation PGO (default off)
#   VICTORY_LIFT_PROFDATA=<path> — required when VICTORY_LIFT_PGO=use
# Correctness / buildability flags stay: -ffp-contract=off, -DRT_TSO,
# -mllvm -disable-machine-sink, -mllvm -enable-misched=false.
#
# Usage:
#   tools/macos/rebuild-lift-units.sh <lift-dir> [stem] [jobs]
#   tools/macos/rebuild-lift-units.sh --sample N <lift-dir> [stem] [jobs]
#   tools/macos/rebuild-lift-units.sh --self-test
# Sample mode is argv-only (--sample); ambient SAMPLE_N is ignored so a prior
# timing run cannot leak into a full rebuild.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
# Never inherit ambient SAMPLE_N from a prior timing shell (s13 leak).
unset SAMPLE_N || true
SAMPLE_N=

self_test() {
  local script=$ROOT/tools/macos/rebuild-lift-units.sh
  # Default path must keep correctness and compile-time flags; mcpu stays apple-m1.
  grep -q -- '-ffp-contract=off' "$script"
  grep -q -- '-mllvm -disable-machine-sink' "$script"
  grep -q -- '-mllvm -enable-misched=false' "$script"
  grep -q -- '-DRT_TSO' "$script"
  grep -q 'MCPU:-apple-m1' "$script"
  # New retarget is opt-in via VICTORY_LIFT_MCPU (not the default).
  grep -q 'VICTORY_LIFT_MCPU' "$script"
  grep -q -- '--sample' "$script"
  # Ambient SAMPLE_N must be cleared; only --sample sets it (no ${SAMPLE_N:-} env read).
  grep -q 'unset SAMPLE_N' "$script"
  ! grep -qE 'SAMPLE_N=\$\{SAMPLE_N' "$script"
  # Runtime-only rt.h (no rt_vec.h) must be restored from the crate before compile.
  grep -q 'restoring RT_HEADER' "$script"
  grep -q 'rt_vec.h' "$script"
  # Rebuilding librt must keep LC_ID_DYLIB (sibling units still LC_LOAD that path).
  grep -q 'install_name' "$script"
  grep -q 'otool -D' "$script"
  # Live check: exported SAMPLE_N must not flip a no-arg parse into sample mode.
  local out
  out=$(SAMPLE_N=999 bash -c '
    unset SAMPLE_N || true
    SAMPLE_N=
    if [[ ${1:-} == --sample ]]; then SAMPLE_N=${2:?}; shift 2; fi
    if [[ -n $SAMPLE_N ]]; then echo LEAK; else echo NO_LEAK; fi
  ' bash)
  [[ "$out" == NO_LEAK ]] || { echo "ambient SAMPLE_N leak: got $out" >&2; exit 1; }
  echo "rebuild-lift-units self-test ok"
}

if [[ ${1:-} == --self-test ]]; then
  self_test
  exit 0
fi

if [[ ${1:-} == --sample ]]; then
  SAMPLE_N=${2:?--sample needs N}
  [[ "$SAMPLE_N" =~ ^[1-9][0-9]*$ ]] || { echo "--sample N must be a positive integer" >&2; exit 2; }
  shift 2
fi

[[ $# -ge 1 && $# -le 3 ]] || {
  echo "Usage: $0 <lift-dir> [stem] [jobs]" >&2
  echo "       $0 --sample N <lift-dir> [stem] [jobs]" >&2
  echo "       $0 --self-test" >&2
  exit 2
}

LIFT=$(cd "$1" && pwd -P)
STEM=${2:-game_scarlett_master}
JOBS=${3:-4}
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "jobs must be a positive integer" >&2; exit 2; }

DIR=$LIFT/$STEM
[[ -d "$DIR" ]] || { echo "missing $DIR" >&2; exit 2; }
mkdir -p "$DIR/obj" "$LIFT/rt"

# Some lift checkouts (e.g. lift-arm64-frozen) keep a runtime-only rt.h that
# dropped rt_vec.h. Do NOT replace the tree's rt.h with the crate copy: frozen's
# header still declares RtImageId that table.c needs, which the current crate
# rt.h no longer has. Append rt_vec.h (and rt_note_store_n if missing).
if ! grep -q 'xz(void)' "$DIR/rt.h" 2>/dev/null; then
  vec=$ROOT/crates/victory-recomp/src/rt_vec.h
  [[ -f $vec ]] || {
    echo "rt.h lacks xz(void) and $vec missing — cannot restore RT_HEADER" >&2
    exit 1
  }
  echo "$(date +%H:%M:%S) restoring RT_HEADER (append rt_vec.h to runtime-only rt.h)" >&2
  tmp=$(mktemp)
  cat "$DIR/rt.h" > "$tmp"
  if ! grep -q 'rt_note_store_n' "$tmp"; then
    printf '\nvoid rt_note_store_n(u8 *p, u64 n);\nstatic inline void rt_note_store(u8 *p) { rt_note_store_n(p, 1); }\n' >> "$tmp"
  fi
  cat "$vec" >> "$tmp"
  mv "$tmp" "$DIR/rt.h"
fi

MCPU=${VICTORY_LIFT_MCPU:-apple-m1}
LTO=${VICTORY_LIFT_LTO:-}
PGO=${VICTORY_LIFT_PGO:-}
PROFDATA=${VICTORY_LIFT_PROFDATA:-}

CFLAGS=(-arch arm64 -O2 -ffp-contract=off -mcpu="$MCPU"
  -mllvm -disable-machine-sink -mllvm -enable-misched=false -DRT_TSO -fPIC -Wno-unused -w)
LFLAGS=(-arch arm64 -dynamiclib -Wl,-undefined,dynamic_lookup)

case "$LTO" in
  "" ) ;;
  thin )
    CFLAGS+=(-flto=thin)
    LFLAGS+=(-flto=thin)
    ;;
  * )
    echo "VICTORY_LIFT_LTO must be empty or thin (got: $LTO)" >&2
    exit 2
    ;;
esac

case "$PGO" in
  "" ) ;;
  generate )
    CFLAGS+=(-fprofile-generate)
    LFLAGS+=(-fprofile-generate)
    ;;
  use )
    [[ -n "$PROFDATA" && -f "$PROFDATA" ]] || {
      echo "VICTORY_LIFT_PGO=use needs VICTORY_LIFT_PROFDATA pointing at a .profdata" >&2
      exit 2
    }
    CFLAGS+=(-fprofile-use="$PROFDATA")
    LFLAGS+=(-fprofile-use="$PROFDATA")
    ;;
  * )
    echo "VICTORY_LIFT_PGO must be empty, generate, or use (got: $PGO)" >&2
    exit 2
    ;;
esac

compiler_key=$({
  clang --version
  printf '%s\n' "${CFLAGS[@]}"
  printf 'LFLAGS %s\n' "${LFLAGS[@]}"
} | shasum -a 256 | awk '{print $1}')
stamp=$DIR/obj/.rebuild-flags
force=false
if [[ ! -f "$stamp" || $(cat "$stamp") != "$compiler_key" ]]; then
  force=true
fi

log() { echo "$(date +%H:%M:%S) $*"; }
log "rebuild $STEM mcpu=$MCPU lto=${LTO:-off} pgo=${PGO:-off} jobs=$JOBS force=$force"

# Runtime with the same -mcpu (no machine-sink flags needed for the small file).
# Keep LC_ID_DYLIB: title-DLL units in this tree were linked against a stable
# install name (often …/lift-arm64-fix/rt/librt.dylib). A fresh clang
# -dynamiclib would retitle librt to $LIFT/rt/librt.dylib; those DLLs then
# load a second, empty runtime and every dispatch is "outside every image".
RT_CFLAGS=(-arch arm64 -O2 -ffp-contract=off -mcpu="$MCPU" -DRT_TSO -DRT_MULTI -fPIC -Wno-unused -w)
case "$LTO" in thin) RT_CFLAGS+=(-flto=thin) ;; esac
case "$PGO" in
  generate) RT_CFLAGS+=(-fprofile-generate) ;;
  use) RT_CFLAGS+=(-fprofile-use="$PROFDATA") ;;
esac
rt_install_name() {
  local dylib=$1
  if [[ -f $dylib ]]; then
    otool -D "$dylib" 2>/dev/null | awk 'NR==2{print; exit}'
  fi
}
if [[ -f "$LIFT/rt/rt_host.c" ]]; then
  log "librt.dylib"
  rt_id=$(rt_install_name "$LIFT/rt/librt.dylib")
  rt_id=${rt_id:-$LIFT/rt/librt.dylib}
  clang "${RT_CFLAGS[@]}" -dynamiclib "$LIFT/rt/rt_host.c" -o "$LIFT/rt/librt.dylib" \
    -install_name "$rt_id" -Wl,-undefined,dynamic_lookup
elif [[ -f "$DIR/rt_host.c" ]]; then
  log "librt.dylib (from $STEM/rt_host.c)"
  rt_id=$(rt_install_name "$LIFT/rt/librt.dylib")
  rt_id=${rt_id:-$LIFT/rt/librt.dylib}
  clang "${RT_CFLAGS[@]}" -dynamiclib "$DIR/rt_host.c" -o "$LIFT/rt/librt.dylib" \
    -install_name "$rt_id" -Wl,-undefined,dynamic_lookup
fi

sources=()
if [[ -n $SAMPLE_N ]]; then
  while IFS= read -r c; do sources+=("$c"); done < <(ls "$DIR"/tu_*.c | head -n "$SAMPLE_N")
  [[ -f "$DIR/table.c" ]] && sources+=("$DIR/table.c")
  [[ -f "$DIR/rt_unit.c" ]] && sources+=("$DIR/rt_unit.c")
  log "--sample $SAMPLE_N → ${#sources[@]} sources (no full link)"
else
  for c in "$DIR"/tu_*.c "$DIR/table.c" "$DIR/rt_unit.c"; do
    [[ -f "$c" ]] && sources+=("$c")
  done
fi

export CF="${CFLAGS[*]}"
export DIR FORCE=$force
printf '%s\0' "${sources[@]}" | xargs -0 -P "$JOBS" -n 1 sh -c '
  [ "$#" -gt 0 ] || exit 0
  src=$1
  base=$(basename "$src" .c)
  obj="$DIR/obj/${base}.o"
  if [[ "$FORCE" != true && -f "$obj" && "$obj" -nt "$src" ]]; then
    exit 0
  fi
  clang $CF -I "$DIR" -c "$src" -o "$obj" || {
    rm -f "$obj"
    echo "COMPILE FAILED $src" >&2
    exit 255
  }
' sh

if [[ -n $SAMPLE_N ]]; then
  printf '%s\n' "$compiler_key" > "$stamp.sample"
  log "sample compile done (${#sources[@]} sources)"
  exit 0
fi

objects=()
for c in "$DIR"/tu_*.c "$DIR/table.c" "$DIR/rt_unit.c"; do
  [[ -f "$c" ]] || continue
  objects+=("$DIR/obj/$(basename "$c" .c).o")
done
for o in "${objects[@]}"; do
  [[ -f "$o" ]] || { echo "missing object $o" >&2; exit 1; }
done

log "link lib${STEM}.dylib (${#objects[@]} objs)"
game_dylib=$DIR/lib${STEM}.dylib
game_id=$(rt_install_name "$game_dylib")
game_id=${game_id:-$game_dylib}
clang "${LFLAGS[@]}" "${objects[@]}" -o "$game_dylib" -install_name "$game_id"
printf '%s\n' "$compiler_key" > "$stamp"
log "done $game_dylib"
