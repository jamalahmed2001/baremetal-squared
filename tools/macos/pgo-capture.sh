#!/bin/bash
# Capture a world-run LLVM profile for BAREMETAL_LIFT_PGO=.profdata rebuilds.
# Usage: tools/macos/pgo-capture.sh <instrumented-lift-dir> <game-folder> <seconds> <out.profdata>
# Requires a lift built with BAREMETAL_LIFT_PGO=generate. Does not hold game.lock itself:
# orchestrators should wrap with lockf / qrun-remote. Writes raw profiles under
# <out.profdata>.raw/ then merges with llvm-profdata.
set -euo pipefail
[[ $# -eq 4 ]] || { echo "Usage: $0 <instrumented-lift-dir> <game-folder> <seconds> <out.profdata>" >&2; exit 2; }
LIFT=$(cd "$1" && pwd -P)
GAME=$(cd "$2" && pwd -P)
SECS=$3
OUT=$4
[[ "$SECS" =~ ^[1-9][0-9]*$ ]] || { echo "seconds must be a positive integer" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
RAW="${OUT}.raw"
rm -rf "$RAW"
mkdir -p "$RAW" "$(dirname "$OUT")"
export LLVM_PROFILE_FILE="$RAW/baremetal-%p.profraw"
export BAREMETAL_LIFT_DIR="$LIFT"
echo "pgo-capture: LLVM_PROFILE_FILE=$LLVM_PROFILE_FILE lift=$LIFT seconds=$SECS"
"$ROOT/tools/macos/run-native.sh" --headless --seconds "$SECS" --lifted "$LIFT" "$GAME"
shopt -s nullglob
raws=("$RAW"/*.profraw)
(( ${#raws[@]} > 0 )) || { echo "pgo-capture: no .profraw under $RAW" >&2; exit 1; }
MERGE=$(command -v llvm-profdata || true)
if [[ -z $MERGE ]]; then
  MERGE=$(xcrun --find llvm-profdata 2>/dev/null || true)
fi
[[ -n $MERGE ]] || { echo "pgo-capture: llvm-profdata not found (clang/llvm package or xcrun)" >&2; exit 1; }
"$MERGE" merge -o "$OUT" "${raws[@]}"
echo "pgo-capture: wrote $OUT ($(wc -c <"$OUT") bytes from ${#raws[@]} raw)"
echo "Rebuild: BAREMETAL_LIFT_PGO=$OUT tools/macos/lift-all.sh <game> <lift-s355-pgo-use> 4"
