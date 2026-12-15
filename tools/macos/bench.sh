#!/bin/bash
# Measurement harness v0: run a scene headless a few times, print one Markdown row per run.
# Usage: tools/macos/bench.sh <scene> <game folder> [--runs N] [--seconds S]
#          BENCH_PROFILES=<dir> holds <scene>/data.clean (copied fresh per run, passed as
#          BAREMETAL_DATA_DIR) and optionally <scene>/keys (its content is passed as BAREMETAL_KEYS).
#          Runs use run-native.sh --headless with its default switches. Defaults: 3 runs, 280 s.
#        tools/macos/bench.sh --rows <scene> <headless|windowed> <log> [<log> ...]   rows from existing logs
#        tools/macos/bench.sh --self-test
# Every number comes from run-summary.sh (--compare of a log with itself, and its frame-rate
# block), except draws recorded and peak memory, which only the log's "native draws so far" lines hold.
# World start: the first "native draws so far" report (one per 64 frames) whose draw count grew by
#   at least 1000 since the previous report. Menus and loading draw about 1 to 11 per frame (64 to 704
#   per report); the world draws thousands. Median fps, p10 fps and seconds to world count from that
#   report on; a run that never gets there prints "no world" in those three columns.
# shortcut: the threshold of 1000 draws per report was read off three runs of one scene, not proven
#   for others; check it again when a new scene is added.
# shortcut: fps comes from run-summary.sh's frame-rate rows, which cover one report each, or several
#   when the run is long (it keeps about 40 rows), so the first row after the start may begin a little
#   before it; p10 is the 10th percentile of those rows, not of every 64-frame window.
# shortcut: peak memory is the largest footprint_mb (process footprint) on those lines, sampled
#   every 64 frames, not a continuous reading; n/a when the log has none.
set -u
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)

row() { # <scene> <mode> <log>: one table row; appends the median fps to $meds
  local cmp fps esc nopipe med p10 world wf wsec
  cmp=$("$here/run-summary.sh" --compare "$3" "$3") || return 1
  # The "before" column is the third field from the end; names may hold spaces.
  get() { printf '%s\n' "$cmp" | awk -v k="$1" 'substr($0, 1, length(k) + 1) == k " " { print $(NF - 2); exit }'; }
  # World start: frame and seconds since the first timestamp. Timestamps give the time of day, so a
  # run that crosses midnight gets a day added back (a run is shorter than a day; #51).
  wf=$(sed "s/$(printf '\033')\\[[0-9;]*m//g" "$3" | awk '
    function tod(ts) { return substr(ts, 12, 2) * 3600 + substr(ts, 15, 2) * 60 + substr(ts, 18, 9) }
    /^20[0-9][0-9]-[0-9][0-9]-[0-9][0-9]T/ && !s0 { s0 = 1; t0 = tod($1) }
    /native draws so far/ && match($0, / recorded=[0-9]+/) {
      r = substr($0, RSTART + 10, RLENGTH - 10) + 0
      if (r - p >= 1000 && match($0, /frame=[0-9]+/)) {
        dt = tod($1) - t0; if (dt < 0) dt += 86400
        printf "%d %.1f", substr($0, RSTART + 6, RLENGTH - 6), dt; exit }
      p = r }')
  wsec=${wf#* }; wf=${wf% *}
  # median and p10 of the frame-rate rows at or after the world start
  fps=$([ -n "$wf" ] && "$here/run-summary.sh" "$3" | awk -v wf="$wf" -v w="$wsec" '/^  frame .* fps$/ && $2 + 0 >= wf { v[++n] = $(NF - 1) + 0 }
    END { if (!n) exit
      for (i = 2; i <= n; i++) { x = v[i]; for (j = i - 1; j >= 1 && v[j] > x; j--) v[j + 1] = v[j]; v[j + 1] = x }
      printf "%.1f %.1f %s", (v[int((n + 1) / 2)] + v[int(n / 2) + 1]) / 2, v[int(0.1 * (n - 1)) + 1], w }')
  read -r med p10 world <<< "${fps:-no_world no_world no_world}"
  esc=$(printf '\033')
  # recorded, no_pipeline and footprint_mb from the "native draws so far" lines (peak = largest).
  nopipe=$(sed "s/${esc}\\[[0-9;]*m//g" "$3" | awk '/native draws so far/ {
      if (match($0, / recorded=[0-9]+/)) rec = substr($0, RSTART + 10, RLENGTH - 10)
      if (match($0, / no_pipeline=[0-9]+/)) np = substr($0, RSTART + 13, RLENGTH - 13)
      if (match($0, / footprint_mb=[0-9]+/)) { m = substr($0, RSTART + 14, RLENGTH - 14) + 0; if (m > peak) peak = m }
    } END { printf "%s %s %s", rec + 0, np + 0, peak ? peak " MB" : "n/a" }')
  set -- "$1" "$2" "$3" $nopipe # $4 recorded, $5 no_pipeline, $6.. peak memory
  local refused gpu ended pct
  refused=$(get "refused (unique reason+shader)")
  gpu=$(printf '%s\n' "$cmp" | awk '/^GPU errors: / { n += $(NF - 2) } END { print n + 0 }')
  ended=$(printf '%s\n' "$cmp" | awk '/^ended / { sub(/^ended +/, ""); sub(/ +(same|changed)$/, ""); L = length($0); for (k = 1; 2 * k < L; k++) if (substr($0, 1, k) == substr($0, L - k + 1) && substr($0, k + 1, L - 2 * k) ~ /^ +$/) { print substr($0, 1, k); exit } }')
  pct=$(awk -v a="$5" -v b="$4" 'BEGIN { printf "%.1f", b ? 100 * a / b : 0 }')
  printf '| %s | %s | %s | %s | %s | %s | %s | %s (%s%%) | %s | %s | %s %s |\n' "$(get commit)" "$1" "$2" "${med//_/ }" "${p10//_/ }" \
    "${world//_/ }" "${refused:--}" "$5" "$pct" "$gpu" "${ended:--}" "$6" "${7:-}" | sed 's/ n\/a  *|$/ n\/a |/; s/-  *|/- |/'
  meds="$meds $med"
}

table() { # <scene> <mode> <log>...: header, a row per log, then the spread of the medians
  local scene=$1 mode=$2 log
  shift 2
  meds=""
  echo '| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |'
  echo '|---|---|---|---|---|---|---|---|---|---|---|'
  for log in "$@"; do row "$scene" "$mode" "$log" || return 1; done
  # shellcheck disable=SC2086
  printf '\nspread: median fps %s\n' "$(printf '%s\n' $meds | awk '$1 ~ /^[0-9]/ { if (!n++ || $1 < lo) lo = $1; if (!m++ || $1 > hi) hi = $1 } END { if (n) print lo "-" hi; else print "n/a" }')"
}

self_test() {
  local f out
  f=$(mktemp) || exit 1
  ts() { # <seconds since 00:00 of the first day> <fraction>: a log timestamp, on the next day past midnight
    local s=$1 d=1
    [ "$s" -ge 86400 ] && { s=$((s - 86400)); d=2; }
    printf '2026-01-%02dT%02d:%02d:%02d.%sZ' "$d" $((s / 3600)) $((s % 3600 / 60)) $((s % 60)) "$2"
  }
  fake() { # <last menu point, 0 = no world> [start second of the day]: 9 reports 64 frames apart;
    # menu ones add 64 draws, the others 2000
    local i=0 t rec=0 start=${2:-0}
    echo "# fake header"; echo "# commit abc1234"
    for t in 0 2 4 6 8 10 12 14 18; do
      i=$((i + 1)); [ "$i" -le "$1" ] && rec=$((rec + 64)) || rec=$((rec + 2000))
      printf '%s  INFO baremetal_gpu::native::glue: native draws so far frame=%d recorded=%d encoded=%d no_pipeline=%d footprint_mb=%d\n' \
        "$(ts $((start + t)) 000000)" $((i * 64)) "$rec" "$rec" $((i * 2)) $((300 + i))
    done
    echo "$(ts $((start + 18)) 300000)  WARN baremetal_gpu::native::shaders: title shader refused; its work is dropped shader=\"v1\" reason=nope"
    echo "# stopped by --seconds"; echo "# exit code 143"
  }
  # Reports 1-4 are menu (frames 64-256, 6 s to the 4th), the world starts at report 5 (frame 320, t=8 s):
  # its windows run 32 fps four times and 16 fps once.
  fake 4 > "$f"; out=$(table house headless "$f")
  echo "$out" | grep -qF '| abc1234 | house | headless | 32.0 | 16.0 | 8.0 | 1 | 18 (0.2%) | 0 | time limit | 309 MB |' || { echo "$out"; echo "self-test FAIL: world row"; rm -f "$f"; exit 1; }
  echo "$out" | grep -qF 'spread: median fps 32.0-32.0' || { echo "$out"; echo "self-test FAIL: spread"; rm -f "$f"; exit 1; }
  # The same run starting at 23:59:52: the world starts at 00:00:00 the next day, still 8 s in (#51).
  fake 4 86392 > "$f"; out=$(table house headless "$f")
  echo "$out" | grep -qF '| abc1234 | house | headless | 32.0 | 16.0 | 8.0 | 1 | 18 (0.2%) | 0 | time limit | 309 MB |' || { echo "$out"; echo "self-test FAIL: run across midnight"; rm -f "$f"; exit 1; }
  fake 9 > "$f"; out=$(table house headless "$f"); rm -f "$f"
  echo "$out" | grep -qF '| house | headless | no world | no world | no world |' || { echo "$out"; echo "self-test FAIL: menu only"; exit 1; }
  echo "$out" | grep -qF 'spread: median fps n/a' || { echo "$out"; echo "self-test FAIL: menu spread"; exit 1; }
  echo "self-test ok"
}

case "${1:-}" in
  --self-test) self_test; exit ;;
  --rows)
    [ $# -ge 4 ] || { echo "usage: $0 --rows <scene> <headless|windowed> <log> [<log> ...]" >&2; exit 2; }
    shift; table "$@"; exit ;;
  -h|--help|"") sed -n 2,7p "$0"; exit 0 ;;
esac

usage="usage: $0 <scene> <game folder> [--runs N] [--seconds S]"
[ $# -ge 2 ] || { echo "$usage" >&2; exit 2; }
scene=$1; game=$2; shift 2
runs=3; secs=280
while [ $# -gt 0 ]; do
  case "$1" in
    --runs) runs=${2:?}; shift 2 ;;
    --seconds) secs=${2:?}; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -d "$game" ] || { echo "$usage" >&2; exit 2; }
[ -d "${BENCH_PROFILES:-}/$scene/data.clean" ] || { echo "BENCH_PROFILES=<dir> must hold $scene/data.clean" >&2; exit 2; }
logs=()
for i in $(seq 1 "$runs"); do
  tmp=$(mktemp -d) || exit 1
  cp -R "$BENCH_PROFILES/$scene/data.clean/." "$tmp/"
  keys=""; [ -f "$BENCH_PROFILES/$scene/keys" ] && keys=$(tr -d '[:space:]' < "$BENCH_PROFILES/$scene/keys")
  # env: a word that comes out of an expansion is never an assignment, so without it the key list ran as a command (#656).
  out=$(BAREMETAL_DATA_DIR="$tmp" env ${keys:+"BAREMETAL_KEYS=$keys"} "$here/run-native.sh" --headless --seconds "$secs" "$game")
  rm -rf "$tmp"
  log=$(printf '%s\n' "$out" | sed -n 's/^Log: //p' | tail -1)
  [ -f "$here/../../$log" ] || { echo "run $i left no log" >&2; exit 1; }
  logs+=("$here/../../$log")
done
table "$scene" headless "${logs[@]}"
