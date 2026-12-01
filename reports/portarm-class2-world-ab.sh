#!/bin/zsh
# PORTARM class-1 + class-2 world A/B — DO NOT run until game.lock is free.
# Scores wall / hold_sync / hold_submit / remirror (need world n>250, draws 3000-6000).
#
# Exact command (from wt-portarm):
#   /usr/bin/lockf -k /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock \
#     ./reports/portarm-class2-world-ab.sh /path/to/game
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
GAME="${1:?game folder or .exe}"
SCORE="${ROOT}/reports/score-world-band.py"
SECONDS_N="${SECONDS_N:-900}"
cd "${ROOT}"
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:${PATH}"

nice cargo build --release -p victory -j6
file target/release/victory | grep -q 'arm64'

export VICTORY_TRACE_FRAME_TIME=1
export VICTORY_TRACE_GPU_IDLE=1
export VICTORY_PARALLEL_HOST=1
export VICTORY_LOCK_SPLIT=1
export VICTORY_HOST_THREAD=1
export VICTORY_HOST_PRESENT=1
export VICTORY_CENSUS_ONCE=1
export VICTORY_PASSES_PER_BUFFER=8

before_runs="$(ls -d runs/*/ 2>/dev/null | wc -l | tr -d ' ')"

echo "# OFF: class1+2 flags unset"
unset VICTORY_SYNC_MODEL VICTORY_HEAP_MIRROR VICTORY_ASYNC_HEAP_SYNC VICTORY_METAL_PHYSICAL_HEAPS || true
tools/macos/run-native.sh --headless --seconds "${SECONDS_N}" "${GAME}"
OFF_LOG="$(ls -dt runs/*/victory.log | head -1)"
echo "# OFF log ${OFF_LOG}"
python3 "${SCORE}" "${OFF_LOG}"

echo "# ON: SYNC_MODEL=1 HEAP_MIRROR=1 ASYNC_HEAP_SYNC=1 METAL_PHYSICAL_HEAPS=1"
export VICTORY_SYNC_MODEL=1
export VICTORY_HEAP_MIRROR=1
export VICTORY_ASYNC_HEAP_SYNC=1
export VICTORY_METAL_PHYSICAL_HEAPS=1
tools/macos/run-native.sh --headless --seconds "${SECONDS_N}" "${GAME}"
ON_LOG="$(ls -dt runs/*/victory.log | head -1)"
echo "# ON log ${ON_LOG}"
python3 "${SCORE}" "${ON_LOG}"

echo
echo "=== compare OFF=${OFF_LOG} ON=${ON_LOG} ==="
tools/macos/run-summary.sh --compare "${OFF_LOG}" "${ON_LOG}" || true
echo "Read world_band medians: wall / hold_sync / hold_submit / remirror (n>250)."
