#!/bin/bash
# G5 world-band prove. Kill by PID only. One game via lockf.
set -euo pipefail
ROOT=/Users/jamalahmed/Desktop/Projects/gta6-as-compat
WT=$ROOT/upstream/wt-g5
BIN=$WT/target-g5-arm64/aarch64-apple-darwin/release/victory
GAME=$ROOT/game/drop-in/game_scarlett_master.exe
LABEL=${1:?label}
INLINE=${2:-0}   # 1 = VICTORY_INLINE_COMPILES=1 (before)
SECONDS_RUN=${3:-780}

file "$BIN" | grep -q 'arm64' || { echo "not arm64: $(file "$BIN")"; exit 1; }
SHA=$(shasum -a 256 "$BIN" | awk '{print substr($1,1,16)}')
STAMP=$(date -u +%Y%m%d-%H%M%S)
OUT=$ROOT/upstream/runs/g5-${LABEL}-${STAMP}
mkdir -p "$OUT"
echo "$SHA" >"$OUT/sha16.txt"
{
  echo "label=$LABEL"
  echo "sha16=$SHA"
  echo "inline=$INLINE"
  echo "file=$(file "$BIN")"
  echo "seconds=$SECONDS_RUN"
} >"$OUT/meta.txt"

# Comma-list covering the whole run (LESSONS). Enter@0.5s mash kept the title at
# draws≤33 for full 780s (G4 + first before). Sparse Enter every 2s, plus Down/Enter
# pairs in the first two minutes for menu rows that need a move (BareMetal setup note).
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
if [[ "$INLINE" == "1" ]]; then
  ENV+=(VICTORY_INLINE_COMPILES=1)
fi

echo "OUT=$OUT sha16=$SHA inline=$INLINE"
# Refuse if another victory is already running (launcher hygiene).
if pgrep -x victory >/dev/null; then
  echo "REFUSE: victory already running: $(pgrep -x victory)"
  exit 2
fi

/usr/bin/lockf -k "$ROOT/game.lock" /usr/bin/env "${ENV[@]}" \
  caffeinate -dims timeout "$SECONDS_RUN" nice "$BIN" run --execute --console series-s --headless \
  --unimplemented zero "$GAME" >"$OUT/victory.log" 2>&1 &
GAME_LOCK_WAIT=$!
# Watchdog: if frame_time draws never leave the title band in 300s, kill by PID only.
(
  for _ in $(seq 1 30); do
    sleep 10
    pgrep -x victory >/dev/null || exit 0
    if python3 - "$OUT/victory.log" <<'PY'
import re, sys, pathlib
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
PY
    then
      echo "watchdog: world/prologue draws seen"
      exit 0
    fi
  done
  pid=$(pgrep -x victory | head -1 || true)
  if [[ -n "${pid:-}" ]]; then
    echo "watchdog: still title-band after 300s; kill PID $pid"
    kill "$pid" || true
  fi
) &
WATCH=$!
wait "$GAME_LOCK_WAIT"
EC=$?
wait "$WATCH" 2>/dev/null || true
echo "exit=$EC" >>"$OUT/meta.txt"
python3 "$WT/reports/g5-score.py" "$OUT/victory.log" | tee "$OUT/score.txt"
echo "done OUT=$OUT"
