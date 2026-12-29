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

export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
export BAREMETAL_LIFT_JOBS="$JOBS"
export BAREMETAL_UPSCALER=${BAREMETAL_UPSCALER:-6}
export BAREMETAL_OUTPUT=${BAREMETAL_OUTPUT:-1280x720}
source "$ROOT/tools/macos/native-binary.sh"
cargo build --release --locked -j "$JOBS" --manifest-path "$ROOT/Cargo.toml" -p baremetal-recomp >&2
cargo build --release --locked -j "$JOBS" --manifest-path "$ROOT/Cargo.toml" -p baremetal --example lift_input >&2
TARGET=$(cargo metadata --manifest-path "$ROOT/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
RECOMP=$TARGET/release/baremetal-recomp
LIFT_MCPU=${BAREMETAL_LIFT_MCPU:-apple-m1}
# BAREMETAL_LIFT_TSO (#745, D1.1 / L4): strict orders every access (-DRT_TSO_ALL); relaxed makes
# 128-bit shared accesses plain and fences only where x86 TSO requires it.
case ${BAREMETAL_LIFT_TSO:-default} in
  default | relaxed) TSO_DEF=-DRT_TSO ;;
  strict) TSO_DEF=-DRT_TSO_ALL ;;
  *) echo "BAREMETAL_LIFT_TSO must be default, strict or relaxed" >&2; exit 2 ;;
esac
case ${BAREMETAL_LIFT_WRITE_SPILL:-0} in
  0 | 1 | check) ;;
  *) echo "BAREMETAL_LIFT_WRITE_SPILL must be 0, 1 or check" >&2; exit 2 ;;
esac
CFLAGS_BASE=(-arch arm64 -O2 -ffp-contract=off "-mcpu=$LIFT_MCPU" -mllvm -disable-machine-sink "$TSO_DEF" -Wno-unused -w)
# BAREMETAL_LIFT_NEON_HELPERS (#894, #912): bit-exact NEON fast paths for the hottest vector helpers
# (rt_vec.h), on by default; 0 keeps the scalar helpers. Being in CFLAGS, it keys compiler_key.
if [[ ${BAREMETAL_LIFT_NEON_HELPERS:-1} != 0 ]]; then CFLAGS_BASE+=(-DRT_NEON_HELPERS); fi
LDFLAGS_EXTRA=()
PGO_USE_DIGEST=
# Opt-in PGO generate: flag-off leaves CFLAGS/compiler_key identical to today.
if [[ -n ${BAREMETAL_LIFT_PGO_GEN:-} ]]; then
  mkdir -p "$BAREMETAL_LIFT_PGO_GEN"
  PGO_GEN_FLAG="-fprofile-instr-generate=${BAREMETAL_LIFT_PGO_GEN}/lift-%p-%m.profraw"
  CFLAGS_BASE+=("$PGO_GEN_FLAG")
  LDFLAGS_EXTRA+=("$PGO_GEN_FLAG")
fi
# Opt-in PGO use: compile flags + profdata content digest in compiler_key (path alone is not enough).
if [[ -n ${BAREMETAL_LIFT_PGO_USE:-} ]]; then
  [[ -f $BAREMETAL_LIFT_PGO_USE ]] || { echo "BAREMETAL_LIFT_PGO_USE is not a file: $BAREMETAL_LIFT_PGO_USE" >&2; exit 2; }
  CFLAGS_BASE+=("-fprofile-instr-use=$BAREMETAL_LIFT_PGO_USE" -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled)
  PGO_USE_DIGEST=$(shasum -a 256 "$BAREMETAL_LIFT_PGO_USE" | awk '{print $1}')
fi
# Opt-in ThinLTO: compile + link; LTO object cache keeps incremental relinks cheap.
if [[ ${BAREMETAL_LIFT_LTO:-} == thin ]]; then
  mkdir -p "$LIFT/.lto-cache"
  CFLAGS_BASE+=(-flto=thin)
  LDFLAGS_EXTRA+=(-flto=thin "-Wl,-cache_path_lto,$LIFT/.lto-cache")
fi
# Re-enable LLVM MI scheduling for normal TUs; fall back to false only on giant TUs (>4 MiB) to bound compile time.
MISCHED_MAX_BYTES=4194304
CFLAGS=("${CFLAGS_BASE[@]}" -mllvm -enable-misched=true)
log() { echo "$(date +%H:%M:%S) $*"; }
mkdir -p "$LIFT/rt" "$LIFT/input"
shopt -s nullglob
images=("$GAME"/*.exe "$GAME"/*.dll)
(( ${#images[@]} > 0 )) || { echo "No input images in $GAME" >&2; exit 2; }
runtime="$ROOT/crates/baremetal-recomp/src"
# Marks artifacts (from prepare_marks_lift_dir): emit notes while lifting and link the stub.
# Absent → today's path (no BAREMETAL_MARKS_LIFT, no marks_stub.o).
MARKS_STUB=
if [[ -f "$LIFT/marks_stub.c" ]]; then
  MARKS_STUB="$LIFT/marks_stub.c"
  export BAREMETAL_MARKS_LIFT=1
  log "marks lift: BAREMETAL_MARKS_LIFT=1 (stub present)"
fi
# Fail closed: a marks-prepared lift with zero note calls is the known inert failure mode.
marks_assert_notes_emitted() {
  local stem notes=0 n
  for stem in "${stems[@]}"; do
    n=$(grep -h -o baremetal_marks_note_store "$LIFT/$stem"/*.c 2>/dev/null | wc -l | tr -d ' ')
    notes=$((notes + ${n:-0}))
  done
  if (( notes <= 0 )); then
    echo "marks lift: zero baremetal_marks_note_store in lifted C (inert emission)" >&2
    return 1
  fi
  log "marks lift: $notes baremetal_marks_note_store occurrence(s) in lifted C"
}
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
  if [[ -n $PGO_USE_DIGEST ]]; then printf 'pgo_use=%s\n' "$PGO_USE_DIGEST"; fi
  if [[ ${BAREMETAL_LIFT_WRITE_SPILL:-0} != 0 ]]; then printf 'write-spill=%s\n' "$BAREMETAL_LIFT_WRITE_SPILL"; fi
  if [[ ${BAREMETAL_LIFT_TSO:-default} == relaxed ]]; then printf 'tso=relaxed\n'; fi
  if [[ -n $MARKS_STUB ]]; then printf 'marks_lift=1\n'; fi
} | shasum -a 256 | awk '{print $1}')
stamp=$(mktemp "$LIFT/.inputs.XXXXXX")
trap 'rm -f "$stamp"' EXIT
{
  printf '%s\n' "$compiler_key"
  shasum -a 256 "$ROOT/tools/macos/lift-all.sh" "$RECOMP" "$runtime/rt_host.c" "$runtime/rt_unit.c" "${inputs[@]}" ${known_files[@]+"${known_files[@]}"}
  if [[ -n $MARKS_STUB ]]; then shasum -a 256 "$MARKS_STUB"; fi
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
  if [[ -n $MARKS_STUB ]]; then marks_assert_notes_emitted || exit 1; fi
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
if [[ -n $MARKS_STUB ]]; then marks_assert_notes_emitted || exit 1; fi

log "runtime"
cp "$runtime/rt_host.c" "$LIFT/rt/rt_host.c"
cp "$LIFT/${stems[0]}/rt.h" "$LIFT/rt/rt.h"
clang "${CFLAGS[@]}" ${LDFLAGS_EXTRA[@]+"${LDFLAGS_EXTRA[@]}"} -DRT_MULTI -dynamiclib "$LIFT/rt/rt_host.c" -o "$LIFT/rt/librt.dylib"

log "compile with $JOBS jobs"
export CF_BASE="${CFLAGS_BASE[*]}"
export MISCHED_MAX_BYTES
# A changed compiler invalidates the objects, including after an interrupted
# rebuild. Earlier lifts without a compiler stamp also need this one-time rebuild.
reuse=false
if [[ -f "$LIFT/.compiler" && $(cat "$LIFT/.compiler") == "$compiler_key" ]]; then reuse=true; fi
if ! $reuse; then rm -f "$LIFT/.compiler"; fi
MARKS_OBJ=
if [[ -n $MARKS_STUB ]]; then
  MARKS_OBJ="$LIFT/marks_stub.o"
  if ! $reuse || [[ ! -f "$MARKS_OBJ" || ! "$MARKS_OBJ" -nt "$MARKS_STUB" ]]; then
    log "compile marks_stub"
    clang "${CFLAGS[@]}" -c "$MARKS_STUB" -o "$MARKS_OBJ" ||
      { rm -f "$MARKS_OBJ"; echo "COMPILE FAILED $MARKS_STUB" >&2; exit 1; }
  fi
else
  rm -f "$LIFT/marks_stub.o"
fi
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
  sz=$(wc -c < "$1")
  if [ "$sz" -gt "$MISCHED_MAX_BYTES" ]; then
    ms="-mllvm -enable-misched=false"
  else
    ms="-mllvm -enable-misched=true"
  fi
  clang $CF_BASE $ms -I "$(dirname "$1")" -c "$1" -o "${1%.c}.o" ||
    { rm -f "${1%.c}.o"; echo "COMPILE FAILED $1" >&2; exit 255; }
' sh

for stem in "${stems[@]}"; do
  dir="$LIFT/$stem"
  objects=()
  for c in "$dir"/tu_*.c "$dir/table.c" "$dir/rt_unit.c"; do objects+=("${c%.c}.o"); done
  if [[ -n $MARKS_OBJ ]]; then objects+=("$MARKS_OBJ"); fi
  log "link $stem"
  clang -arch arm64 -dynamiclib -Wl,-undefined,dynamic_lookup ${LDFLAGS_EXTRA[@]+"${LDFLAGS_EXTRA[@]}"} "${objects[@]}" -o "$dir/lib$stem.dylib"
done
printf '%s\n' "$compiler_key" > "$LIFT/.compiler"
lift_settings > "$LIFT/.settings"
mv -f "$stamp" "$LIFT/.inputs"
log "done: tools/macos/run-native.sh --lifted $LIFT $GAME"
