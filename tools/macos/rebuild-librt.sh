#!/bin/bash
# Rebuild only <lift>/rt/librt.dylib from this tree's runtime sources (capture, etc.).
# Usage: tools/macos/rebuild-librt.sh <lift dir>
set -euo pipefail
[[ $# -eq 1 ]] || { echo "Usage: $0 <lift dir>" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
LIFT=$(cd "$1" && pwd -P)
runtime="$ROOT/crates/baremetal-recomp/src"
cp "$runtime/rt_host.c" "$runtime/rt_fma.c" "$runtime/rt_lift_capture.c" "$LIFT/rt/"
# Keep the lift's rt.h (IMAGE_BASE); ensure capture decls exist for rt_lift_capture.c.
if ! grep -q rt_lift_capture_note "$LIFT/rt/rt.h"; then
  printf '%s\n' 'void rt_lift_capture_note(u8 *base, u64 size);' 'void rt_lift_capture_image(u8 *base, u64 size);' 'int rt_lift_capture_try(Cpu *c, u64 target, RtFn fn);' >> "$LIFT/rt/rt.h"
fi
cpu=apple-m1
CFLAGS=(-arch arm64 -O2 -ffp-contract=off "-mcpu=$cpu" -mllvm -disable-machine-sink -mllvm -enable-misched=false -DRT_TSO -DRT_MULTI -Wno-unused -w)
clang "${CFLAGS[@]}" -dynamiclib "$LIFT/rt/rt_host.c" "$LIFT/rt/rt_fma.c" "$LIFT/rt/rt_lift_capture.c" -o "$LIFT/rt/librt.dylib"
echo "rebuilt $LIFT/rt/librt.dylib"