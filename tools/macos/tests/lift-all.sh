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
touch "$repo/crates/baremetal-recomp/src/"{rt_host.c,rt_fma.c,rt_simd.c,rt_unit.c}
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
# The patch bakes the output size into the executable, as the real one does.
{ cat "$1"; printf 'output %s\n' "$BAREMETAL_OUTPUT"; } > "$2"
: > "$2.known"
FIXTURE
cat > "$tmp/target/release/baremetal-recomp" <<'FIXTURE'
#!/bin/bash
set -eu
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
if [[ $1 == -\#\#\# ]]; then
  printf ' "clang" "-target-cpu" "%s" "-x" "c"\n' "${fixture_cpu:-apple-m4}" >&2
  exit
fi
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

run_lift
rm "$tmp/clang.log"
run_lift
grep -qF 'lift is current' "$tmp/output"
[[ ! -f "$tmp/clang.log" ]]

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
rm "$tmp/clang.log"
BAREMETAL_LIFT_HOST_CPU=1 run_lift
grep -F -- '-mcpu=apple-m4' "$tmp/clang.log" >/dev/null
refute cmp -s "$tmp/default.inputs" "$lift/.inputs"
refute cmp -s "$tmp/default.compiler" "$lift/.compiler"
rm "$tmp/clang.log"
BAREMETAL_LIFT_HOST_CPU=1 run_lift
grep -qF 'lift is current' "$tmp/output"
[[ ! -e "$tmp/clang.log" ]]

fixture_cpu=unknown BAREMETAL_LIFT_HOST_CPU=1 run_lift
grep -qF 'clang did not resolve the host CPU' "$tmp/output"
grep -F -- '-mcpu=apple-m1' "$tmp/clang.log" >/dev/null
refute cmp -s "$tmp/default.compiler" "$lift/.compiler"
BAREMETAL_LIFT_HOST_CPU=0 run_lift
cmp -s "$tmp/default.inputs" "$lift/.inputs"
cmp -s "$tmp/default.compiler" "$lift/.compiler"

# Store mode (#816): the lift is keyed by its inputs, not by the checkout or lift path.
store="$tmp/lift store"
links="$tmp/links"
run_store() { # <repo> <link>
  "$1/tools/macos/lift-all.sh" "$dump" --store "$store" --link "$2" 1 > "$tmp/output" 2>&1 ||
    { cat "$tmp/output" >&2; return 1; }
}
lifts() { find "$store" -mindepth 1 -maxdepth 1 -type d ! -name '.*' | sort; }
compiles() { [[ -f "$tmp/clang.log" ]] || { echo 0; return; }; grep -c -- ' -c ' "$tmp/clang.log" || true; }

# Usage and path checks: a store inside the input is refused before anything is made.
if "$repo/tools/macos/lift-all.sh" "$dump" --store "$store" 1 >/dev/null 2>&1; then
  echo '--store without --link was accepted' >&2; exit 1
fi
if "$repo/tools/macos/lift-all.sh" "$dump" --store "$dump/store" --link "$links/x" 1 >/dev/null 2>&1; then
  echo 'a store inside the input was accepted' >&2; exit 1
fi
[[ ! -e "$dump/store" ]]

# A real lift folder at the link moves into the store as a legacy clone source, not under a key:
# its stamp is the path-bearing one of the plain mode.
mkdir -p "$links"
mv "$lift" "$links/legacy checkout"
rm -f "$tmp/clang.log"
run_store "$repo" "$links/legacy checkout"
[[ -L "$links/legacy checkout" ]]
first=$(readlink "$links/legacy checkout")
key=$(basename "$first")
[[ $key =~ ^[0-9a-f]{16}$ && $(cat "$first/.key") == "$key" ]]
ls -d "$store"/legacy-* >/dev/null
grep -qF 'cloned from legacy-' "$tmp/output"
# The clone keeps file times, so no unit recompiles.
[[ $(compiles) == 0 && -s "$first/sample/libsample.dylib" ]]

# Another checkout of the same sources, at another path and with its own recompiler binary,
# reuses that lift without lifting.
cp -R "$repo" "$tmp/repo two"
printf '# rebuilt in another checkout\n' >> "$tmp/target/release/baremetal-recomp"
rm -f "$tmp/clang.log"
run_store "$tmp/repo two" "$links/two"
grep -qF 'lift is current' "$tmp/output"
[[ $(readlink "$links/two") == "$first" && ! -f "$tmp/clang.log" ]]

# Runtime seeds change the stamp, not the key: the same folder lifts again.
printf '%s\n' 'sample 0x200 caller sample+0x40' >> "$first/runtime-seeds.txt"
run_store "$tmp/repo two" "$links/two"
refute grep -qF 'lift is current' "$tmp/output"
[[ $(readlink "$links/two") == "$first" && $(cat "$tmp/sample.seeds") == *0x200* ]]

# A recompiler source change is a new key, cloned from the most recent lift.
printf '/* changed */\n' >> "$tmp/repo two/crates/baremetal-recomp/src/rt_unit.c"
run_store "$tmp/repo two" "$links/two"
second=$(readlink "$links/two")
[[ $second != "$first" && $(readlink "$links/legacy checkout") == "$first" ]]
grep -qF "cloned from $key" "$tmp/output"

# The patched executable is part of the key: another baked output size is another lift.
BAREMETAL_OUTPUT=1920x1080 run_store "$repo" "$links/legacy checkout"
third=$(readlink "$links/legacy checkout")
[[ $third != "$first" && $third != "$second" ]]

# Four lifts: the store keeps the 3 most recently used. The oldest is the legacy folder.
[[ $(lifts | wc -l) -eq 3 ]]
refute ls -d "$store"/legacy-* >/dev/null 2>&1

# A lift that a run holds is never removed, even when it is the oldest.
/usr/bin/lockf -k "$first/.lock" sleep 6 &
holder=$!
sleep 1
BAREMETAL_OUTPUT=2560x1440 run_store "$repo" "$links/legacy checkout"
[[ -d "$first" && $(lifts | wc -l) -eq 4 ]]
wait "$holder"
# Once it is free, the next store run removes it.
BAREMETAL_OUTPUT=2560x1440 run_store "$repo" "$links/legacy checkout"
grep -qF 'lift is current' "$tmp/output"
[[ ! -e "$first" && $(lifts | wc -l) -eq 3 ]]

# hold <folder>...: stands for runs lifting into those folders, until release.
hold() {
  : > "$tmp/hold"
  rm -f "$tmp/held"
  local command=(sh -c 'touch "$1/held"; while [ -e "$1/hold" ]; do sleep 0.1; done' sh "$tmp")
  for folder in "$@"; do command=(/usr/bin/lockf -k "$folder/.lock" "${command[@]}"); done
  "${command[@]}" &
  holder=$!
  while [[ ! -e "$tmp/held" ]]; do sleep 0.1; done
}
release() { rm -f "$tmp/hold"; wait "$holder"; }

# A new key never clones a lift that a run is lifting (it may hold half-written units): it takes the
# next most recent one instead.
fourth=$(readlink "$links/legacy checkout")
hold "$fourth"
BAREMETAL_OUTPUT=3840x2160 run_store "$repo" "$links/legacy checkout"
release
fifth=$(readlink "$links/legacy checkout")
[[ $fifth != "$fourth" && $fifth != "$third" ]]
grep -qF "skipped $(basename "$fourth") as a clone source" "$tmp/output"
grep -qF "cloned from $(basename "$third")" "$tmp/output"

# When every lift is being lifted, the new one starts empty and lifts everything.
hold "$fifth" "$fourth" "$third"
rm -f "$tmp/clang.log"
BAREMETAL_OUTPUT=5120x2880 run_store "$repo" "$links/legacy checkout"
release
[[ $(grep -c 'as a clone source: it is being lifted' "$tmp/output") -eq 3 ]]
grep -qE '^new lift [0-9a-f]{16}, empty$' "$tmp/output"
sixth=$(readlink "$links/legacy checkout")
[[ $(compiles) -gt 0 && -s "$sixth/sample/libsample.dylib" ]]
# The selected compiler CPU also separates store directories.
BAREMETAL_OUTPUT=5120x2880 BAREMETAL_LIFT_HOST_CPU=1 run_store "$repo" "$links/host cpu"
tuned=$(readlink "$links/host cpu")
[[ $tuned != "$sixth" ]]
rm -f "$tmp/clang.log"
BAREMETAL_OUTPUT=5120x2880 BAREMETAL_LIFT_HOST_CPU=1 run_store "$repo" "$links/host cpu reuse"
[[ $(readlink "$links/host cpu reuse") == "$tuned" && ! -e "$tmp/clang.log" ]]

echo 'lift-all fixture passed'
