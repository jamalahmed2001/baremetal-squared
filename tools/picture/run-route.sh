#!/bin/bash
# Picture harness (#59): run a scene's route headless and dump its frames (tools/picture/README.md).
# Usage: BENCH_PROFILES=<dir> tools/picture/run-route.sh <scene> <route file> <game folder> <out dir>
set -uf
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd -P)

usage() { sed -n 2,3p "$0" >&2; exit 2; }
case "${1:-}" in -h|--help|"") usage ;; esac
[ $# -eq 4 ] || usage
scene=$1; route=$2; game=$3; out=$4
[ -f "$route" ] || { echo "not a route file: $route" >&2; exit 2; }
[ -d "$game" ] || { echo "not a game folder: $game" >&2; exit 2; }
[ -d "${BENCH_PROFILES:-}/$scene/data.clean" ] || { echo "BENCH_PROFILES=<dir> must hold $scene/data.clean" >&2; exit 2; }

secs=150; dump_at=""; dump_every=""; keys=""; n=0
press='^[0-9]+(\.[0-9]+)?:[A-Za-z0-9]+$'
while IFS= read -r line || [ -n "$line" ]; do
  n=$((n + 1)); line=${line%%#*}
  # shellcheck disable=SC2086 # split into words on purpose; set -f stops globbing
  set -- $line
  [ $# -gt 0 ] || continue
  case "$1" in
    seconds) [ $# -eq 2 ] && [[ "$2" =~ ^[0-9]+$ ]] || { echo "$route:$n: seconds <N>" >&2; exit 2; }
      secs=$2 ;;
    dump) [ -z "$dump_at" ] || { echo "$route:$n: duplicate dump line" >&2; exit 2; }
      [ $# -ge 2 ] && [ $# -le 3 ] && [[ "$2${3:-1}" =~ ^[0-9]+$ ]] && [ "${3:-1}" -gt 0 ] || { echo "$route:$n: dump <second> [<every, 1 or more>]" >&2; exit 2; }
      dump_at=$2; dump_every=${3:-} ;;
    *) [ $# -eq 1 ] && [[ "$1" =~ $press ]] || { echo "$route:$n: not a <second>:<key> press: $line" >&2; exit 2; }
      keys=${keys:+$keys,}$1 ;;
  esac
done < "$route"
[ -n "$dump_at" ] || { echo "$route: no dump line" >&2; exit 2; }
[ "$dump_at" -lt "$secs" ] || { echo "$route: dump at ${dump_at} s is not before the end (${secs} s)" >&2; exit 2; }
[ -n "$keys" ] || { [ -f "$BENCH_PROFILES/$scene/keys" ] && keys=$(tr -d '[:space:]' < "$BENCH_PROFILES/$scene/keys"); }

# Check outside-repo before mkdir so inside-repo paths never create empty directories.
probe=$out
case "$probe" in /*) ;; *) probe="$PWD/$probe" ;; esac
while [ ! -d "$probe" ] && [ "$probe" != "/" ] && [ "$probe" != "." ]; do probe=$(dirname "$probe"); done
real_probe=$(cd "$probe" && pwd -P) || exit 1
case "$real_probe/" in "$repo/"*) echo "the out dir is inside the repository: frames are game data, keep them outside" >&2; exit 2 ;; esac
mkdir -p "$out" || exit 1
out=$(cd "$out" && pwd -P) || exit 1
case "$out/" in "$repo/"*) echo "the out dir is inside the repository: frames are game data, keep them outside" >&2; exit 2 ;; esac
[ -z "$(ls -A "$out")" ] || { echo "the out dir is not empty: $out" >&2; exit 2; }

data=$(mktemp -d) || exit 1
trap 'rm -rf "$data"' EXIT
cp -R "$BENCH_PROFILES/$scene/data.clean/." "$data/" || exit 1
env_keys=(-u BAREMETAL_KEYS); [ -z "$keys" ] || env_keys=("BAREMETAL_KEYS=$keys")
run_rc=0
run=$(env BAREMETAL_DATA_DIR="$data" BAREMETAL_TRACE_TARGETS=1 \
  BAREMETAL_DUMP_TARGETS="$out,$dump_at${dump_every:+,$dump_every}" "${env_keys[@]}" \
  /usr/bin/lockf -k /tmp/baremetal-game.lock nice "$repo/tools/macos/run-native.sh" --headless --seconds "$secs" "$game") || run_rc=$?
log=$(printf '%s\n' "$run" | sed -n 's/^Log: //p' | tail -1)
[ -n "$log" ] && [ -f "$repo/$log" ] || { printf '%s\n' "$run" | tail -15 >&2; echo "the run left no log (exit $run_rc)" >&2; exit 1; }
[ "$run_rc" -eq 0 ] || { [ "$run_rc" -eq 143 ] && grep -q '^# stopped by --seconds$' "$repo/$log"; } || {
  printf '%s\n' "$run" | tail -15 >&2; echo "run-native.sh failed (exit $run_rc); Log: $log" >&2; exit 1; }

esc=$(printf '\033')
{
  echo "# picture run: scene=$scene route=$(basename "$route") seconds=$secs dump=$dump_at${dump_every:+ every $dump_every}"
  echo "# commit $(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "# log $repo/$log"
  echo "# keys ${keys:-run-native.sh default}"
  sed "s/${esc}\\[[0-9;]*m//g" "$repo/$log" | awk '/targets dumped of this frame/ {
      p = s = "?"
      if (match($0, /present=[0-9]+/)) p = substr($0, RSTART + 8, RLENGTH - 8)
      if (match($0, /secs=[0-9]+/)) s = substr($0, RSTART + 5, RLENGTH - 5)
      print "dump second=" s " present=" p }'
} > "$out/manifest.txt"
images=$(find "$out" -name '*.ppm' | wc -l | tr -d ' ')
dumps=$(grep -c '^dump ' "$out/manifest.txt")
echo "$images images from $dumps dumps in $out"
echo "Log: $log"
[ "$images" -gt 0 ] || { echo "no frames dumped: did the run reach ${dump_at} s after its first present?" >&2; exit 1; }
