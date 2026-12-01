#!/bin/bash
# run-native.sh's default console model for each RAM/GPU-core pair, without a game.
# Run: /bin/bash tools/macos/tests/console-default.sh
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/native-binary.sh"

check() {
  local got
  got=$(default_console "$1" "$2")
  if [ "$got" != "$3" ]; then
    echo "FAIL: $1 GB / $2 GPU cores defaults to $got, expected $3" >&2
    exit 1
  fi
}

check 16 7 series-s
check 24 8 series-s
check 32 10 series-s
check 64 10 series-s
check 24 14 series-s
check 31 14 series-s
check 32 13 series-s
check 32 14 series-x
check 48 20 series-x
check 36 30 series-x
check 64 0 series-s
echo "console default: ok"
