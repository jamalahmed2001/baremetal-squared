#!/bin/bash
# Exercise cache invalidation and seed routing without title data or a compiler.
set -euo pipefail
script=${1:-$(cd "$(dirname "$0")/.." && pwd -P)/lift-all.sh}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/lift-test.XXXXXX")
tmp=$(cd "$tmp" && pwd -P)
trap 'rm -rf "$tmp"' EXIT
repo="$tmp/repo"
dump="$tmp/input files"
lift="$tmp/lift files"
export fixture="$tmp" PATH="$tmp/bin:$PATH"
mkdir -p "$repo/tools/macos" "$repo/crates/baremetal-recomp/src" "$dump" "$tmp/bin" "$tmp/target/release/examples"
cp "$script" "$repo/tools/macos/lift-all.sh"
cp "$(dirname "$script")/native-binary.sh" "$repo/tools/macos/"
touch "$repo/crates/baremetal-recomp/src/"{rt_host.c,rt_unit.c}
touch "$dump"/sample.exe "$dump"/helper.dll

cat > "$tmp/bin/rustup" <<'FIXTURE'
#!/bin/bash
printf '%s\n' "$fixture"
FIXTURE
cat > "$tmp/bin/cargo" <<'FIXTURE'
#!/bin/bash
if [[ $1 == metadata ]]; then printf '{"target_directory":"%s/target"}\n' "$fixture"; fi
FIXTURE
cat > "$tmp/target/release/examples/lift_input" <<'FIXTURE'
#!/bin/bash
cat "$1" > "$2"
: > "$2.known"
FIXTURE
cat > "$tmp/target/release/baremetal-recomp" <<'FIXTURE'
#!/bin/bash
set -eu
printf '%s\n' "$*" >> "$fixture/recomp.log"
header="$3/rt.h"
cmp -s "$fixture/header" "$header" || cp "$fixture/header" "$header"
for file in tu_00000.c table.c rt_unit.c; do
  [[ -f "$3/$file" ]] || touch "$3/$file"
done
if [[ "${5:-}" == *.txt ]]; then cat "$5" > "$fixture/$(basename "$3").seeds"; fi
FIXTURE
cat > "$tmp/bin/clang" <<'FIXTURE'
#!/bin/bash
set -eu
if [[ $1 == --version ]]; then echo "fixture clang"; exit; fi
printf '%s\n' "$*" >> "$fixture/clang.log"
for arg in "$@"; do
  [[ "$arg" != */obsolete.o ]] || exit 9
  if [[ ${output:-} == next ]]; then printf 'dylib or object\n' > "$arg"; exit; fi
  if [[ "$arg" == -o ]]; then output=next; fi
done
exit 1
FIXTURE
chmod +x "$tmp/bin/"* "$tmp/target/release/baremetal-recomp" "$tmp/target/release/examples/lift_input"
printf 'initial header\n' > "$tmp/header"

run_lift() {
  "$repo/tools/macos/lift-all.sh" "$dump" "$lift" 1 > "$tmp/output" 2>&1 ||
    { cat "$tmp/output" >&2; return 1; }
}

# Reject an output inside the read-only input before making directories.
if "$repo/tools/macos/lift-all.sh" "$dump" "$dump/lift" 1 >/dev/null 2>&1; then
  echo 'lift output inside the input was accepted' >&2
  exit 1
fi
[[ ! -e "$dump/lift" ]]

BAREMETAL_OUTPUT=1920x1080 run_lift
# The baked switches are recorded for run-native.sh (#7).
grep -qx 'BAREMETAL_OUTPUT=1920x1080' "$lift/.settings"
grep -qx 'BAREMETAL_UPSCALER=6' "$lift/.settings"
rm "$tmp/clang.log" "$lift/.settings"
BAREMETAL_OUTPUT=1920x1080 run_lift
grep -qF 'lift is current' "$tmp/output"
[[ ! -f "$tmp/clang.log" ]]
grep -qx 'BAREMETAL_OUTPUT=1920x1080' "$lift/.settings"

# Only the relevant unit gets a seed. Do not link abandoned objects.
touch "$lift/sample/obsolete.o"
printf '%s\n' 'sample 0x128 caller helper+0x12' 'sample 0x128 caller sample+0x30' > "$lift/runtime-seeds.txt"
sleep 1
printf 'updated header\n' > "$tmp/header"
printf '# translator update\n' >> "$tmp/target/release/baremetal-recomp"
run_lift
[[ $(cat "$tmp/sample.seeds") == 0x128 && ! -s "$tmp/helper.seeds" ]]
grep -F -- "-c $lift/sample/tu_00000.c" "$tmp/clang.log" >/dev/null

rm "$tmp/clang.log" "$lift/sample/libsample.dylib"
run_lift
[[ -s "$lift/sample/libsample.dylib" ]]

# Fail the fixture when a negative cache assertion does not hold.
refute() { if "$@"; then echo "unexpected: $*" >&2; exit 1; fi; }

cp "$lift/.inputs" "$tmp/default.inputs"
cp "$lift/.compiler" "$tmp/default.compiler"

# BAREMETAL_LIFT_FPCR_AH: its defines reach every compile and the compiler key; a bad value is refused.
rm -f "$tmp/clang.log"
if [[ $(sysctl -n hw.optional.arm.FEAT_AFP 2>/dev/null) == 1 ]]; then
  BAREMETAL_LIFT_FPCR_AH=check run_lift
  grep -F -- '-DRT_FPCR_AH -DRT_FPCR_AH_CHECK' "$tmp/clang.log" >/dev/null
  refute cmp -s "$tmp/default.compiler" "$lift/.compiler"
else
  BAREMETAL_LIFT_FPCR_AH=1 run_lift
  grep -qF 'no FEAT_AFP' "$tmp/output"
fi
if BAREMETAL_LIFT_FPCR_AH=yes run_lift; then echo "unexpected: a bad BAREMETAL_LIFT_FPCR_AH was accepted" >&2; exit 1; fi
BAREMETAL_LIFT_FPCR_AH=off run_lift
cmp -s "$tmp/default.compiler" "$lift/.compiler"

# L2: BAREMETAL_LIFT_HOST_LIB passes --host-lib to baremetal-recomp and separates cache keys.
rm -f "$tmp/recomp.log" "$tmp/clang.log"
BAREMETAL_LIFT_HOST_LIB=1 run_lift
grep -F -- "--host-lib on" "$tmp/recomp.log" >/dev/null
refute cmp -s "$tmp/default.compiler" "$lift/.compiler"
hl_on_compiler=$(cat "$lift/.compiler")
rm -f "$tmp/recomp.log" "$tmp/clang.log"
BAREMETAL_LIFT_HOST_LIB=1 run_lift
grep -qF 'lift is current' "$tmp/output"
[[ ! -f "$tmp/clang.log" ]]
cmp -s <(printf '%s\n' "$hl_on_compiler") "$lift/.compiler"
rm -f "$tmp/recomp.log" "$tmp/clang.log"
BAREMETAL_LIFT_HOST_LIB=check run_lift
grep -F -- "--host-lib check" "$tmp/recomp.log" >/dev/null
refute cmp -s <(printf '%s\n' "$hl_on_compiler") "$lift/.compiler"
refute env BAREMETAL_LIFT_HOST_LIB=bogus "$repo/tools/macos/lift-all.sh" "$dump" "$lift" 1 >/dev/null 2>&1

echo 'lift-all fixture passed'
