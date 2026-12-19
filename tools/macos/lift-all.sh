#!/bin/bash
# Builds the lifted title for the arm64 host (docs/recompiler.md, "Running the lifted title on dev"):
# every image of the game folder lifted with lift-split into <lift dir>/<stem>/, the runtime built once as
# <lift dir>/rt/librt.dylib (-DRT_MULTI), and each image as <lift dir>/<stem>/lib<stem>.dylib with rt_unit.c.
# The main executable is lifted from a patched copy (examples/lift_input, "Lifting what the title runs"),
# made with the same BAREMETAL_* switches as the runs (default BAREMETAL_UPSCALER=6 BAREMETAL_OUTPUT=1280x720),
# which it records in <lift dir>/.settings for run-native.sh to check (native-binary.sh, lift_settings).
# Incremental: lift-split rewrites only changed units, and only changed units recompile.
# Usage: tools/macos/lift-all.sh <game folder> <lift dir> [jobs]
# The lift dir holds game-derived code: keep it outside the repository, never share it.
set -euo pipefail
[[ $# -ge 2 && $# -le 3 ]] || { echo "Usage: $0 <game folder> <lift dir> [jobs]" >&2; exit 2; }
GAME=$(cd "$1" && pwd -P)
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
JOBS=${3:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 8)}
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "jobs must be a positive integer" >&2; exit 2; }
LIFT=$(python3 - "$2" "$GAME" "$ROOT" <<'CHECK_PATH'
import sys
from pathlib import Path

path, game, repo = (Path(arg).resolve() for arg in sys.argv[1:])
if any(path == root or root in path.parents or path in root.parents for root in (game, repo)):
    sys.exit("The lift directory must be separate from the input and repository.")
print(path)
CHECK_PATH
)
mkdir -p "$LIFT"

# Hold the lock from input preparation to the last successful link.
if [[ ${BMVI_LIFT_LOCKED:-} != "$LIFT" ]]; then
  exec /usr/bin/lockf -k "$LIFT/.lock" env BMVI_LIFT_LOCKED="$LIFT" "$0" "$GAME" "$LIFT" "$JOBS"
fi

LIFT_MCPU=${BAREMETAL_LIFT_MCPU:-apple-m1}
[[ "$LIFT_MCPU" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "BAREMETAL_LIFT_MCPU must be a valid CPU name (e.g. apple-m1, apple-m3, native): $LIFT_MCPU" >&2; exit 2; }
# Re-enable LLVM MI scheduling for normal TUs; fall back to false only on TUs above this size
# (default 4 MiB; 0 disables the cap and enables misched on all TUs).
MISCHED_MAX_BYTES=${BAREMETAL_LIFT_MISCHED_MAX_BYTES:-4194304}
[[ "$MISCHED_MAX_BYTES" =~ ^[0-9]+$ ]] || { echo "BAREMETAL_LIFT_MISCHED_MAX_BYTES must be a non-negative integer (0 = unbounded): $MISCHED_MAX_BYTES" >&2; exit 2; }
MISCHED_MAX_BYTES=$((10#$MISCHED_MAX_BYTES))
# BAREMETAL_LIFT_PGO: 'generate' instruments TUs + dylibs; a readable .profdata path optimizes with it.
# Keys compiler_key by mode / content hash (never by path).
LIFT_PGO_MODE=off
LIFT_PGO_PATH=""
LIFT_PGO_SHA=""
pgo=${BAREMETAL_LIFT_PGO:-}
if [[ -n $pgo && $pgo != 0 && $pgo != off ]]; then
  if [[ $pgo == generate ]]; then
    LIFT_PGO_MODE=generate
  else
    [[ -f $pgo && -r $pgo && -s $pgo ]] || { echo "BAREMETAL_LIFT_PGO must be 'generate' or an existing readable .profdata file: $pgo" >&2; exit 2; }
    LIFT_PGO_MODE=use
    LIFT_PGO_PATH=$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$pgo")
    LIFT_PGO_SHA=$(shasum -a 256 "$LIFT_PGO_PATH" | awk '{print $1}')
  fi
fi

export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
export BAREMETAL_LIFT_JOBS="$JOBS"
export BAREMETAL_UPSCALER=${BAREMETAL_UPSCALER:-6}
export BAREMETAL_OUTPUT=${BAREMETAL_OUTPUT:-1280x720}
source "$ROOT/tools/macos/native-binary.sh"
cargo build --release --locked -j "$JOBS" --manifest-path "$ROOT/Cargo.toml" -p baremetal-recomp >&2
cargo build --release --locked -j "$JOBS" --manifest-path "$ROOT/Cargo.toml" -p baremetal --example lift_input >&2
TARGET=$(cargo metadata --manifest-path "$ROOT/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
RECOMP=$TARGET/release/baremetal-recomp
CFLAGS_BASE=(-arch arm64 -O2 -ffp-contract=off "-mcpu=$LIFT_MCPU" -mllvm -disable-machine-sink -DRT_TSO -Wno-unused -w)
# BAREMETAL_LIFT_NEON_HELPERS (#894, #912): bit-exact NEON fast paths for the hottest vector helpers
# (rt_vec.h), on by default; 0 keeps the scalar helpers. Being in CFLAGS, it keys compiler_key.
if [[ ${BAREMETAL_LIFT_NEON_HELPERS:-1} != 0 ]]; then CFLAGS_BASE+=(-DRT_NEON_HELPERS); fi
CFLAGS=("${CFLAGS_BASE[@]}" -mllvm -enable-misched=true)
log() { echo "$(date +%H:%M:%S) $*"; }
mkdir -p "$LIFT/rt" "$LIFT/input"
shopt -s nullglob
images=("$GAME"/*.exe "$GAME"/*.dll)
(( ${#images[@]} > 0 )) || { echo "No input images in $GAME" >&2; exit 2; }
runtime="$ROOT/crates/baremetal-recomp/src"
# Match lift_input's code patches to the current launcher switches. The patched
# bytes are the input, so unrelated changes to the host do not invalidate the lift.
inputs=()
known_files=()
stems=()
for pe in "${images[@]}"; do
  name=$(basename "$pe")
  stems+=("$(echo "${name%.*}" | tr '[:upper:]' '[:lower:]')")
  if [[ $name == *.exe ]]; then
    "$TARGET/release/examples/lift_input" "$pe" "$LIFT/input/$name" | sed 's/^/  /'
    pe=$LIFT/input/$name
    known_files+=("$pe.known")
  fi
  inputs+=("$pe")
done
compiler_key=$({
  clang --version
  printf '%s\n' "${CFLAGS[@]}" "misched_max=$MISCHED_MAX_BYTES"
  if [[ $LIFT_PGO_MODE == generate ]]; then printf 'pgo=generate\n'; fi
  if [[ $LIFT_PGO_MODE == use ]]; then printf 'pgo-use=%s\n' "$LIFT_PGO_SHA"; fi
} | shasum -a 256 | awk '{print $1}')
stamp=$(mktemp "$LIFT/.inputs.XXXXXX")
trap 'rm -f "$stamp"' EXIT
{
  printf '%s\n' "$compiler_key"
  shasum -a 256 "$ROOT/tools/macos/lift-all.sh" "$RECOMP" "$runtime/rt_host.c" "$runtime/rt_unit.c" "${inputs[@]}" ${known_files[@]+"${known_files[@]}"}
  if [[ -f "$LIFT/runtime-seeds.txt" ]]; then
    awk 'NF >= 2 { print $1, $2 }' "$LIFT/runtime-seeds.txt" | sort -u
  fi
} > "$stamp"
complete=true
for stem in rt "${stems[@]}"; do
  [[ -s "$LIFT/$stem/lib$stem.dylib" ]] || complete=false
done
if $complete && cmp -s "$stamp" "$LIFT/.inputs"; then
  # The patched inputs are in the stamp, so a current lift has these settings baked in.
  lift_settings > "$LIFT/.settings"
  log "lift is current"
  exit 0
fi
# An interrupted attempt must not leave a valid stamp for partially replaced libraries.
rm -f "$LIFT/.inputs"

for i in "${!inputs[@]}"; do
  pe=${inputs[i]}
  stem=${stems[i]}
  dir="$LIFT/$stem"
  mkdir -p "$dir"
  args=()
  if [[ -f "$LIFT/runtime-seeds.txt" ]]; then
    awk -v stem="$stem" '$1 == stem { print $2 }' "$LIFT/runtime-seeds.txt" | sort -u > "$dir/seeds.txt"
    args+=("$dir/seeds.txt")
  fi
  if [[ $pe == "$LIFT/input/"* ]]; then args+=(--known "$pe.known"); fi
  log "lift $stem"
  "$RECOMP" lift-split "$pe" "$dir" 2000 ${args[@]+"${args[@]}"} > "$dir/lift.log" 2>&1     || { log "lift FAILED $stem (see $dir/lift.log)"; exit 1; }
  # Only the shared runtime defines rt_host.c.
  rm -f "$dir/rt_host.c"
done

log "runtime"
cp "$runtime/rt_host.c" "$LIFT/rt/rt_host.c"
cp "$LIFT/${stems[0]}/rt.h" "$LIFT/rt/rt.h"
rt_pgo_flags=()
if [[ $LIFT_PGO_MODE == generate ]]; then
  rt_pgo_flags+=(-fprofile-instr-generate)
elif [[ $LIFT_PGO_MODE == use ]]; then
  rt_pgo_flags+=("-fprofile-instr-use=$LIFT_PGO_PATH" -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date)
fi
clang "${CFLAGS[@]}" ${rt_pgo_flags[@]+"${rt_pgo_flags[@]}"} -DRT_MULTI -dynamiclib "$LIFT/rt/rt_host.c" -o "$LIFT/rt/librt.dylib"

log "compile with $JOBS jobs"
export CF_BASE="${CFLAGS_BASE[*]}"
export MISCHED_MAX_BYTES LIFT_PGO_MODE LIFT_PGO_PATH
# A changed compiler invalidates the objects, including after an interrupted
# rebuild. Earlier lifts without a compiler stamp also need this one-time rebuild.
reuse=false
if [[ -f "$LIFT/.compiler" && $(cat "$LIFT/.compiler") == "$compiler_key" ]]; then reuse=true; fi
if ! $reuse; then rm -f "$LIFT/.compiler"; fi
{
  for stem in "${stems[@]}"; do
    dir="$LIFT/$stem"
    for c in "$dir"/tu_*.c "$dir/table.c" "$dir/rt_unit.c"; do
      o=${c%.c}.o
      if ! $reuse || [[ ! -f "$o" || ! "$o" -nt "$c" || ! "$o" -nt "$dir/rt.h" ]]; then
        printf '%s\0' "$c"
      fi
    done
  done
} | xargs -0 -P "$JOBS" -n 1 sh -c '
  [ "$#" -gt 0 ] || exit 0
  src=$1
  # shellcheck disable=SC2086
  set -- $CF_BASE
  if [ "$MISCHED_MAX_BYTES" -gt 0 ]; then
    sz=$(wc -c < "$src")
    if [ "$sz" -gt "$MISCHED_MAX_BYTES" ]; then
      set -- "$@" -mllvm -enable-misched=false
    else
      set -- "$@" -mllvm -enable-misched=true
    fi
  else
    set -- "$@" -mllvm -enable-misched=true
  fi
  if [ "$LIFT_PGO_MODE" = generate ]; then
    set -- "$@" -fprofile-instr-generate
  elif [ "$LIFT_PGO_MODE" = use ]; then
    set -- "$@" "-fprofile-instr-use=$LIFT_PGO_PATH" -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date
  fi
  clang "$@" -I "$(dirname "$src")" -c "$src" -o "${src%.c}.o" ||
    { rm -f "${src%.c}.o"; echo "COMPILE FAILED $src" >&2; exit 255; }
' sh

link_flags=()
if [[ $LIFT_PGO_MODE == generate ]]; then link_flags+=(-fprofile-instr-generate); fi
for stem in "${stems[@]}"; do
  dir="$LIFT/$stem"
  objects=()
  for c in "$dir"/tu_*.c "$dir/table.c" "$dir/rt_unit.c"; do objects+=("${c%.c}.o"); done
  log "link $stem"
  clang -arch arm64 -dynamiclib -Wl,-undefined,dynamic_lookup ${link_flags[@]+"${link_flags[@]}"} "${objects[@]}" -o "$dir/lib$stem.dylib"
done
printf '%s\n' "$compiler_key" > "$LIFT/.compiler"
lift_settings > "$LIFT/.settings"
mv -f "$stamp" "$LIFT/.inputs"
log "done: tools/macos/run-native.sh --lifted $LIFT $GAME"
