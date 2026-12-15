#!/bin/bash
# bench.sh hands a scene's keys file to the run as BAREMETAL_KEYS, and runs without one (#656).
# No game: a stub run-native.sh next to a copy of bench.sh records what it was given.
# Run: /bin/bash tools/macos/tests/bench-keys.sh
set -eu
scripts=$(cd "$(dirname "$0")/.." && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/bench keys.XXXXXX")
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/tools/macos" "$root/game" "$root/profiles/s/data.clean"
cp "$scripts/bench.sh" "$root/tools/macos/"
cat > "$root/tools/macos/run-native.sh" <<'STUB'
#!/bin/bash
echo "keys=${BAREMETAL_KEYS-unset}" > "$(dirname "$0")/../../seen"
echo "Log: none"
STUB
chmod +x "$root/tools/macos/run-native.sh"
run() { BENCH_PROFILES="$root/profiles" /bin/bash "$root/tools/macos/bench.sh" s "$root/game" --runs 1 --seconds 1 >/dev/null 2>&1 || true; }

echo "4:Enter, 9:Enter" > "$root/profiles/s/keys"
run
grep -qx 'keys=4:Enter,9:Enter' "$root/seen" || { echo "FAIL: keys file not passed: $(cat "$root/seen" 2>/dev/null)"; exit 1; }

rm -f "$root/profiles/s/keys" "$root/seen"
run
grep -qx 'keys=unset' "$root/seen" || { echo "FAIL: run without a keys file: $(cat "$root/seen" 2>/dev/null)"; exit 1; }
echo "bench-keys ok"
