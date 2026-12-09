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
cat "$fixture/map.txt" > "$2.desc-sites"
FIXTURE
cat > "$tmp/target/release/baremetal-recomp" <<'FIXTURE'
#!/bin/bash
set -eu
printf '%s\n' "$*" >> "${fixture}/recomp.args"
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
printf '0x4f6e257 8 1 0\n' > "$tmp/map.txt"

run_lift() {
  "$repo/tools/macos/lift-all.sh" "$dump" "$lift" 1 > "$tmp/output" 2>&1 ||
    { cat "$tmp/output" >&2; return 1; }
}
refute() { if "$@"; then echo "unexpected: $*" >&2; exit 1; fi; }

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

# The site map reaches only the main executable's lift, and changing it relifts (BAREMETAL_DESC_SITES, #536).
sample=$(grep -- '--desc-sites' "$tmp/recomp.args" | head -1)
[[ $sample == *"lift-split $lift/input/sample.exe"* ]]
[[ $sample == *"--desc-sites $lift/input/sample.exe.desc-sites"* ]]
while IFS= read -r line; do [[ $line != *"helper.dll"* || $line != *--desc-sites* ]]; done < "$tmp/recomp.args"
rm "$tmp/recomp.args"
printf '0x4f6e262 2 1 0\n' > "$tmp/map.txt"
run_lift
[[ -f "$tmp/recomp.args" ]] && grep -qF -- "--desc-sites $lift/input/sample.exe.desc-sites" "$tmp/recomp.args"
rm "$tmp/clang.log" "$tmp/recomp.args"
# An empty map is the switch off: no --desc-sites, and a relift (the stamp changed).
: > "$tmp/map.txt"
run_lift
[[ -f "$tmp/clang.log" ]] && ! grep -q -- '--desc-sites' "$tmp/recomp.args"
rm "$tmp/clang.log" "$tmp/recomp.args"
run_lift
grep -qF 'lift is current' "$tmp/output"
[[ ! -f "$tmp/recomp.args" ]]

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
# BAREMETAL_LIFT_TSO: default and relaxed keep -DRT_TSO; strict uses -DRT_TSO_ALL; each has its own compiler key.
cp "$lift/.compiler" "$tmp/default.compiler"
rm -f "$tmp/clang.log"
BAREMETAL_LIFT_TSO=strict run_lift
grep -F -- '-DRT_TSO_ALL' "$tmp/clang.log" >/dev/null
refute grep -F -- '-DRT_TSO ' "$tmp/clang.log"
refute cmp -s "$tmp/default.compiler" "$lift/.compiler"
cp "$lift/.compiler" "$tmp/strict.compiler"
if BAREMETAL_LIFT_TSO=loose run_lift; then echo "unexpected: a bad BAREMETAL_LIFT_TSO was accepted" >&2; exit 1; fi
# BAREMETAL_LIFT_TSO=relaxed: the default's -DRT_TSO, but its own compiler key (the recompiler reads the switch).
rm -f "$tmp/clang.log"
BAREMETAL_LIFT_TSO=relaxed run_lift
grep -F -- '-DRT_TSO ' "$tmp/clang.log" >/dev/null
refute grep -F -- '-DRT_TSO_ALL' "$tmp/clang.log"
refute cmp -s "$tmp/default.compiler" "$lift/.compiler"
refute cmp -s "$tmp/strict.compiler" "$lift/.compiler"
BAREMETAL_LIFT_TSO=default run_lift
cmp -s "$tmp/default.compiler" "$lift/.compiler"
# BAREMETAL_LIFT_ABI_SPILL: a separate compiler key (the recompiler reads the switch itself); a bad value is refused.
BAREMETAL_LIFT_ABI_SPILL=1 run_lift
refute cmp -s "$tmp/default.compiler" "$lift/.compiler"
if BAREMETAL_LIFT_ABI_SPILL=yes run_lift; then echo "unexpected: a bad BAREMETAL_LIFT_ABI_SPILL was accepted" >&2; exit 1; fi
BAREMETAL_LIFT_ABI_SPILL=0 run_lift
cmp -s "$tmp/default.compiler" "$lift/.compiler"
# BAREMETAL_LIFT_WRITE_SPILL: 1 and check are two more compiler keys; a bad value is refused.
BAREMETAL_LIFT_WRITE_SPILL=1 run_lift
refute cmp -s "$tmp/default.compiler" "$lift/.compiler"
cp "$lift/.compiler" "$tmp/write-spill.compiler"
BAREMETAL_LIFT_WRITE_SPILL=check run_lift
refute cmp -s "$tmp/write-spill.compiler" "$lift/.compiler"
if BAREMETAL_LIFT_WRITE_SPILL=yes run_lift; then echo "unexpected: a bad BAREMETAL_LIFT_WRITE_SPILL was accepted" >&2; exit 1; fi
BAREMETAL_LIFT_WRITE_SPILL=0 run_lift
cmp -s "$tmp/default.compiler" "$lift/.compiler"
echo 'lift-all fixture passed'
