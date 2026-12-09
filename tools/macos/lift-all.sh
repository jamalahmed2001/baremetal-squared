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
# BAREMETAL_LIFT_TSO (#745, D1.1): strict orders every access, the guest stack included (-DRT_TSO_ALL), for the
# long-run check against the default lift (docs/recompiler.md, "Checking the TSO lift"). relaxed (L4): the
# recompiler makes 128-bit accesses plain and fences only where x86 ordering needs it ("Relaxed TSO lift").
case ${BAREMETAL_LIFT_TSO:-default} in
  default | relaxed) defs=(-DRT_TSO) ;;
  strict) defs=(-DRT_TSO_ALL) ;;
  *) echo "BAREMETAL_LIFT_TSO must be default, strict or relaxed" >&2; exit 2 ;;
esac
# BAREMETAL_LIFT_FPCR_AH (#745, L5): hardware FPCR.AH (x86 NaN semantics, zero software nanfix_*).
case ${BAREMETAL_LIFT_FPCR_AH:-0} in
  0 | off) ;;
  1 | check)
    if [[ $(sysctl -n hw.optional.arm.FEAT_AFP 2>/dev/null) == 1 ]]; then
      defs+=(-DRT_FPCR_AH)
      if [[ $BAREMETAL_LIFT_FPCR_AH == check ]]; then defs+=(-DRT_FPCR_AH_CHECK); fi
    else
      echo "This Mac has no FEAT_AFP: BAREMETAL_LIFT_FPCR_AH is ignored." >&2
    fi
    ;;
  *) echo "BAREMETAL_LIFT_FPCR_AH must be 0, 1 or check" >&2; exit 2 ;;
esac
# BAREMETAL_LIFT_HOST_CPU (#745, L6): tune for the running Apple Silicon core (e.g. apple-m3).
cpu=apple-m1
if [[ ${BAREMETAL_LIFT_HOST_CPU:-0} == 1 ]]; then
  host_cpu=$(clang -### -arch arm64 -mcpu=native -x c -c /dev/null 2>&1 | awk -F '"' '
    { for (i = 2; i + 2 < NF; i += 2) if ($i == "-target-cpu") print $(i+2) }
  ') || host_cpu=
  if [[ $host_cpu =~ ^apple-[a-z0-9][a-z0-9-]*$ ]]; then
    cpu=$host_cpu
  fi
fi
CFLAGS=(-arch arm64 -O2 -ffp-contract=off "-mcpu=$cpu" -mllvm -disable-machine-sink -mllvm -enable-misched=false "${defs[@]}" -Wno-unused -w)
# BAREMETAL_LIFT_NEON_HELPERS (#894, #912): bit-exact NEON fast paths for the hottest vector helpers
# (rt_vec.h), on by default; 0 keeps the scalar helpers. Being in CFLAGS, it keys compiler_key.
if [[ ${BAREMETAL_LIFT_NEON_HELPERS:-1} != 0 ]]; then CFLAGS+=(-DRT_NEON_HELPERS); fi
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
desc_files=()
stems=()
for pe in "${images[@]}"; do
  name=$(basename "$pe")
  stems+=("$(echo "${name%.*}" | tr '[:upper:]' '[:lower:]')")
  if [[ $name == *.exe ]]; then
    "$TARGET/release/examples/lift_input" "$pe" "$LIFT/input/$name" | sed 's/^/  /'
    pe=$LIFT/input/$name
    known_files+=("$pe.known")
    # BAREMETAL_DESC_SITES (#536): the store-site map the lift compiles the announce notes from.
    # lift_input leaves the file empty when the switch is off or the build's map does not verify.
    desc_files+=("$pe.desc-sites")
  fi
  inputs+=("$pe")
done
compiler_key=$({
  clang --version && printf '%s\n' "${CFLAGS[@]}"
  # BAREMETAL_LIFT_HOST_CPU (#745, L6): named in the key so another CPU's objects are not reused.
  if [[ ${BAREMETAL_LIFT_HOST_CPU:-0} == 1 ]]; then printf 'host-cpu=%s\n' "$cpu"; fi
  # BAREMETAL_LIFT_TSO=relaxed: the recompiler reads it as well (the CFLAGS are those of the default).
  if [[ ${BAREMETAL_LIFT_TSO:-default} == relaxed ]]; then printf 'tso=relaxed\n'; fi
  # BAREMETAL_LIFT_ABI_SPILL (#745): the recompiler reads it (only the ABI's registers at calls).
  if [[ ${BAREMETAL_LIFT_ABI_SPILL:-0} == 1 ]]; then printf 'abi-spill=1\n'; fi
  # BAREMETAL_LIFT_WRITE_SPILL (#745): the recompiler reads it too (spills store only what each function writes).
  if [[ ${BAREMETAL_LIFT_WRITE_SPILL:-0} != 0 ]]; then printf 'write-spill=%s\n' "$BAREMETAL_LIFT_WRITE_SPILL"; fi
} | shasum -a 256 | awk '{print $1}')
case ${BAREMETAL_LIFT_ABI_SPILL:-0} in
  0 | 1) ;;
  *) echo "BAREMETAL_LIFT_ABI_SPILL must be 0 or 1" >&2; exit 2 ;;
esac
case ${BAREMETAL_LIFT_WRITE_SPILL:-0} in
  0 | 1 | check) ;;
  *) echo "BAREMETAL_LIFT_WRITE_SPILL must be 0, 1 or check" >&2; exit 2 ;;
esac
stamp=$(mktemp "$LIFT/.inputs.XXXXXX")
trap 'rm -f "$stamp"' EXIT
{
  printf '%s\n' "$compiler_key"
  shasum -a 256 "$ROOT/tools/macos/lift-all.sh" "$RECOMP" "$runtime/rt_host.c" "$runtime/rt_unit.c" "${inputs[@]}" ${known_files[@]+"${known_files[@]}"} ${desc_files[@]+"${desc_files[@]}"}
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
  if [[ $pe == "$LIFT/input/"* ]]; then
    args+=(--known "$pe.known")
    # Only a non-empty map instruments the lift: an empty file is the switch off.
    if [[ -s "$pe.desc-sites" ]]; then args+=(--desc-sites "$pe.desc-sites"); fi
  fi
  log "lift $stem"
  "$RECOMP" lift-split "$pe" "$dir" 2000 ${args[@]+"${args[@]}"} > "$dir/lift.log" 2>&1     || { log "lift FAILED $stem (see $dir/lift.log)"; exit 1; }
  # Only the shared runtime defines rt_host.c.
  rm -f "$dir/rt_host.c"
done

log "runtime"
cp "$runtime/rt_host.c" "$LIFT/rt/rt_host.c"
cp "$LIFT/${stems[0]}/rt.h" "$LIFT/rt/rt.h"
clang "${CFLAGS[@]}" -DRT_MULTI -dynamiclib "$LIFT/rt/rt_host.c" -o "$LIFT/rt/librt.dylib"

log "compile with $JOBS jobs"
export CF="${CFLAGS[*]}"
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
  clang $CF -I "$(dirname "$1")" -c "$1" -o "${1%.c}.o" ||
    { rm -f "${1%.c}.o"; echo "COMPILE FAILED $1" >&2; exit 255; }
' sh

for stem in "${stems[@]}"; do
  dir="$LIFT/$stem"
  objects=()
  for c in "$dir"/tu_*.c "$dir/table.c" "$dir/rt_unit.c"; do objects+=("${c%.c}.o"); done
  log "link $stem"
  clang -arch arm64 -dynamiclib -Wl,-undefined,dynamic_lookup "${objects[@]}" -o "$dir/lib$stem.dylib"
done
printf '%s\n' "$compiler_key" > "$LIFT/.compiler"
lift_settings > "$LIFT/.settings"
mv -f "$stamp" "$LIFT/.inputs"
log "done: tools/macos/run-native.sh --lifted $LIFT $GAME"
