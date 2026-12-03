#!/bin/bash
# STEAL-2 world-band gate. Kill by OUR victory PID only. One game via lockf.
set -euo pipefail
ROOT=/Users/jamalahmed/Desktop/Projects/gta6-as-compat
WT=$ROOT/upstream/wt-steal2
BIN=$WT/target-steal2-arm64/aarch64-apple-darwin/release/victory
GAME=$ROOT/game/drop-in/game_scarlett_master.exe
LABEL=${1:?label}
COALESCE=${2:-0}
SECONDS_RUN=${3:-780}

file "$BIN" | grep -q 'arm64' || { echo "not arm64: $(file "$BIN")"; exit 1; }
SHA=$(shasum -a 256 "$BIN" | awk '{print substr($1,1,16)}')
STAMP=$(date -u +%Y%m%d-%H%M%S)
OUT=$ROOT/upstream/runs/steal2-${LABEL}-${STAMP}
mkdir -p "$OUT"
echo "$SHA" >"$OUT/sha16.txt"
{
  echo "label=$LABEL"
  echo "sha16=$SHA"
  echo "coalesce=$COALESCE"
  echo "file=$(file "$BIN")"
  echo "seconds=$SECONDS_RUN"
  tip=$(cd "$WT" && git rev-parse --short=16 HEAD)
  echo "tip=$tip"
} >"$OUT/meta.txt"

KEYS=$(python3 - <<PY
secs=int("$SECONDS_RUN")
keys=[f"{t}:Enter" for t in range(4, 40, 2)]
for t in (42, 52, 62, 72, 82, 92, 102, 112):
    keys += [f"{t}:Down", f"{t+2}:Enter"]
keys += [f"{t}:Enter" for t in range(120, secs+1, 2)]
print(",".join(keys))
PY
)

ENV=(
  VICTORY_LIFT_DIR=$ROOT/lift-arm64
  VICTORY_CONSOLE=series-s
  VICTORY_TRACE_FRAME_TIME=1
  VICTORY_GUESS_GRAPHICS=1
  VICTORY_MUTE=1
  VICTORY_PREFETCH=6
  VICTORY_SKIP_NULL_WRITE=1
  VICTORY_SKIP_DIV0=1
  VICTORY_SKIP_INT3=1
  VICTORY_SKIP_UNRESOLVED=1
  VICTORY_SKIP_BAD_ADDR=1
  VICTORY_SKIP_UNHANDLED=1
  VICTORY_METAL_PHYSICAL_HEAPS=1
  VICTORY_NO_HANG_WATCHDOG=1
  VICTORY_KEYS="$KEYS"
)
if [[ "$COALESCE" == "1" ]]; then
  ENV+=(VICTORY_TIMER_COALESCE_PUMP=1)
fi

echo "OUT=$OUT sha16=$SHA coalesce=$COALESCE"

find_our_game() {
  # argv0 == our binary (wrappers put their own argv0 first).
  ps -ax -o pid=,args= | awk -v bin="$BIN" '
    $2 == bin && / run --execute / { print $1; exit }
  '
}

/usr/bin/lockf -k "$ROOT/game.lock" /usr/bin/env "${ENV[@]}" \
  caffeinate -dims timeout "$SECONDS_RUN" nice "$BIN" run --execute --console series-s --headless \
  --unimplemented zero "$GAME" >"$OUT/victory.log" 2>&1 &
LOCKF_PID=$!

OUR_PID=""
for _ in $(seq 1 900); do
  sleep 1
  if ! kill -0 "$LOCKF_PID" 2>/dev/null; then
    break
  fi
  CAND=$(find_our_game || true)
  if [[ -n "${CAND:-}" ]]; then
    OUR_PID=$CAND
    echo "$OUR_PID" >"$OUT/victory.pid"
    echo "our victory pid=$OUR_PID"
    break
  fi
done

# Title-band watchdog: only OUR pid. No nested heredoc inside ( ).
WATCH_LOG="$OUT/victory.log"
(
  for _ in $(seq 1 30); do
    sleep 10
    [[ -n "$OUR_PID" ]] || exit 0
    kill -0 "$OUR_PID" 2>/dev/null || exit 0
    if python3 -c '
import re, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.exists() or p.stat().st_size < 1000:
    raise SystemExit(1)
maxd = 0
with p.open("rb") as f:
    for line in f:
        if b"frame time:" not in line:
            continue
        kv = dict(re.findall(rb"(\w+)=([0-9.]+)", line))
        if b"draws" in kv:
            maxd = max(maxd, float(kv[b"draws"]))
print(f"watch max_draws={int(maxd)}")
raise SystemExit(0 if maxd >= 700 else 1)
' "$WATCH_LOG"
    then
      echo "watchdog: world/prologue draws seen"
      exit 0
    fi
  done
  if [[ -n "${OUR_PID:-}" ]] && kill -0 "$OUR_PID" 2>/dev/null; then
    echo "watchdog: still title-band after 300s; kill OUR PID $OUR_PID"
    kill "$OUR_PID" || true
  fi
) &
WATCH=$!

set +e
wait "$LOCKF_PID"
EC=$?
set -e
wait "$WATCH" 2>/dev/null || true
echo "exit=$EC" >>"$OUT/meta.txt"
python3 "$WT/reports/score-world-band.py" "$OUT/victory.log" | tee "$OUT/score.txt" || true
echo "done OUT=$OUT"
echo "$OUT"
exit 0
