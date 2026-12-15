#!/bin/bash
# Game-free checks of the regression gate's compare and verdict (gate.sh --verdict), under stock macOS Bash 3.2.
# Run: /bin/bash tools/macos/tests/gate-verdict.sh
# The logs are synthetic, made up for this test in the format of real log lines.
set -eu
macos=$(cd "$(dirname "$0")/.." && pwd)
dir=$(mktemp -d "${TMPDIR:-/tmp}/gate-verdict.XXXXXX")
trap 'rm -rf "$dir"' EXIT
fail() { echo "FAIL: $*" >&2; cat "$dir/out" >&2; exit 1; }

# <name> <wall scale> [extra lines]: 5 menu frames (excluded), then 20 world frames of 2000 draws whose
# walls are 50..145 ms times the scale (median 97.5, p95 140), then a clean --seconds stop.
log() {
  {
    echo "# commit abc1234"
    awk -v s="$2" 'BEGIN {
      for (i = 1; i <= 25; i++) {
        w = i <= 5 ? 33.3 : (45 + 5 * (i - 5)) * s
        printf "\033[2m2026-01-01T00:00:%02d.000000Z\033[0m  \033[33mWARN\033[0m baremetal_metal::frame_time: frame time: wall=%.1f lock_held=1.0 hold_sync=%.1f pump=20.0 prep_remirror=%.1f draws=%d\n", i, w, w / 2, i, (i <= 5 ? 10 : 2000)
      } }'
    printf '%s\n' "${3:-}"
    echo "# stopped by --seconds"; echo "# exit code 143"
  } > "$dir/$1.log"
  "$macos/run-summary.sh" --kv "$dir/$1.log" > "$dir/$1.kv"
}
# <base> <new> <expected exit> <expected text> [gate options]
check() {
  local rc=0
  "$macos/gate.sh" "${@:5}" --verdict "$dir/$1.kv" "$dir/$2.kv" > "$dir/out" 2>&1 || rc=$?
  [ "$rc" = "$3" ] || fail "$1 vs $2: exit $rc, wanted $3"
  grep -F -- "$4" "$dir/out" > /dev/null || fail "$1 vs $2: missing '$4'"
}

log base 1
grep -qF "$(printf 'row\tframe ms median\t97.5')" "$dir/base.kv" || { cp "$dir/base.kv" "$dir/out"; fail "median of world frames"; }
grep -qF "$(printf 'row\tframe ms p95\t140.0')" "$dir/base.kv" || { cp "$dir/base.kv" "$dir/out"; fail "p95 of world frames"; }
grep -qF "$(printf 'row\tworld frames (frame time)\t20')" "$dir/base.kv" || { cp "$dir/base.kv" "$dir/out"; fail "menu frames excluded"; }
grep -qF "$(printf 'row\tpump ms median\t20.0')" "$dir/base.kv" || { cp "$dir/base.kv" "$dir/out"; fail "pump median"; }

log noise 1.02;   check base noise 0 "verdict PASS"
check base noise 0 "frame ms median              97.5       99.5    +2.1%"
log slow 1.06;    check base slow 1 "verdict FAIL: median frame time +5.9% (limit 4%)"
check base slow 0 "verdict PASS" --threshold 8
log faster 0.9;   check base faster 0 "verdict PASS"
log hang 1
printf 'row\thangs\t2\n' >> "$dir/hang.kv"; check base hang 1 "2 hangs"
log gpu 1 'metal: command buffer failed: NSError { code: 2, "Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)" }'
check base gpu 1 "new GPU errors"
log refused 1 "$(printf '\033[2m2026-01-01T00:00:30.000000Z\033[0m  \033[33mWARN\033[0m baremetal_gpu::native::shaders: title shader refused; its work is dropped shader="pixel aa" reason=translation: synthetic')"
check base refused 1 "new refused shaders"
log drop 1 "$(printf '\033[2m2026-01-01T00:00:30.000000Z\033[0m  \033[33mWARN\033[0m baremetal_gpu::list: indirect execution dropped (first time) stride=12')"
check base drop 1 "new kinds of dropped work"
# The held-wait warning is a diagnostic, not a kind of dropped work (#77).
log wait 1 "$(printf '\033[2m2026-01-01T00:00:30.000000Z\033[0m  \033[33mWARN\033[0m baremetal_gpu::native::glue: pending queue work or incomplete fence: ["queue 0x1: 2 held, head for 2.0s, waits []"]')"
check base wait 0 "verdict PASS"
# A freeze: under 80% of the base's world frames is invalid, not PASS.
log short 1; awk '/draws=2000/ && ++n > 14 { next } 1' "$dir/short.log" > "$dir/short2.log"
"$macos/run-summary.sh" --kv "$dir/short2.log" > "$dir/short.kv"; check base short 3 "verdict INVALID: only 14 world frames"
# A crash: no clean --seconds stop.
sed '/^# stopped by --seconds/d; s/^# exit code 143/# exit code 139/' "$dir/base.log" > "$dir/crash.log"
"$macos/run-summary.sh" --kv "$dir/crash.log" > "$dir/crash.kv"; check base crash 1 "did not reach its time limit"
# Never reached the world: menu frames only.
grep -v 'draws=2000' "$dir/base.log" > "$dir/menu.log"
"$macos/run-summary.sh" --kv "$dir/menu.log" > "$dir/menu.kv"; check base menu 3 "verdict INVALID: no world frames"
# The first gate has no base row: absolute checks only.
: > "$dir/none.kv"; check none base 0 "verdict PASS"

# The whole flow with a stub cargo and a stub runner (no game): exit codes, ledger rows, deadline.
ws=$dir/ws; mkdir -p "$ws/run-queue/pending" "$ws/run-queue/done" "$ws/data/gate-src" "$dir/bin"
git -C "$ws/data/gate-src" init -q; git -C "$ws/data/gate-src" -c user.name=t -c user.email=t@t commit -q --allow-empty -m x
git -C "$ws/data/gate-src" fetch -q --depth 1 "file://$(cd "$macos/../.." && pwd)" HEAD # so a plain `gate.sh HEAD` can check it out
printf '#!/bin/sh\n[ -z "$STUB_BUILD_FAIL" ]\n' > "$dir/bin/cargo"; chmod +x "$dir/bin/cargo"
printf '#!/bin/sh\necho "%s"\n' "$dir" > "$dir/bin/rustup"; chmod +x "$dir/bin/rustup" # its "sysroot" is $dir, so $dir/bin leads the PATH
# Stub runner: answers each request with $RUNNER_LOG and $RUNNER_HANGS ("none" leaves out the hangs line).
runner() {
  while :; do
    for r in "$ws"/run-queue/pending/*.req; do
      [ -f "$r" ] || continue
      n=$(basename "$r" .req); rm -f "$r"
      { echo "log=$(cat "$dir/runner.log")"; [ "$(cat "$dir/runner.hangs")" = none ] || echo "hangs $(cat "$dir/runner.hangs")"; } > "$ws/run-queue/done/$n.result"
      : > "$ws/run-queue/done/$n.out"
    done
    sleep 0.2
  done
}
runner & rpid=$!
trap 'kill $rpid 2>/dev/null || true; rm -rf "$dir"' EXIT
gate() { PATH="$dir/bin:$PATH" GATE_WORKSPACE=$ws GATE_POLL=1 "$macos/gate.sh" "$@" > "$dir/out" 2>&1; }
flow() { local rc=0; gate "${@:3}" || rc=$?; [ "$rc" = "$1" ] || fail "flow $2: exit $rc, wanted $1"; }
last() { tail -1 "$ws/data/gate-ledger.tsv" | cut -f3; }
echo "$dir/base.log" > "$dir/runner.log"; echo 0 > "$dir/runner.hangs"
flow 0 "first gate" HEAD; [ "$(last)" = PASS ] || fail "first row not PASS"
flow 0 "bisect step" --bisect-step; [ "$(last)" = bisect-PASS ] || fail "bisect row"
echo "$dir/short2.log" > "$dir/runner.log"
flow 3 "floor" HEAD; [ "$(last)" = INVALID ] || fail "floor row"
flow 125 "floor, bisect" --bisect-step; [ "$(last)" = bisect-INVALID ] || fail "floor row, bisect"
echo "$dir/base.log" > "$dir/runner.log"; echo none > "$dir/runner.hangs"
flow 125 "no hangs line, bisect" --bisect-step
echo 0 > "$dir/runner.hangs"
export STUB_BUILD_FAIL=1
flow 125 "build failure, bisect" --bisect-step
flow 1 "build failure" HEAD
unset STUB_BUILD_FAIL
kill $rpid; wait $rpid 2>/dev/null || true
export GATE_SECS=0 GATE_WAIT_EXTRA=0
flow 125 "deadline, bisect" --bisect-step; [ "$(last)" = bisect-INFRA ] || fail "deadline row"
flow 3 "deadline" HEAD; grep -q "no result for" "$dir/out" || fail "deadline text"
unset GATE_SECS GATE_WAIT_EXTRA; rm -rf "$ws/run-queue/pending"; flow 125 "no queue, bisect" --bisect-step
echo "gate verdict ok"
