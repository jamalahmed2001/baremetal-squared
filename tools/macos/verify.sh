#!/bin/sh
# The verification gate for native baremetal on a Mac: every check a change
# must pass before it goes into a pull request.
#
# usage: tools/macos/verify.sh [quick|full]
#
#   quick  the test suites: hle/loader/app, shader, baremetal-rt, baremetal-metal and
#          baremetal-gpu (all native arm64 on a Mac)
#   full   quick + cargo xtask policy + the CI clippy gate: macOS target (with the allow list
#          in tools/macos/clippy-allow.txt, which may only shrink)
#          In full mode the metal and gpu suites run with BAREMETAL_REQUIRE_GPU=1, so a missing
#          Metal Shader Converter fails them instead of skipping silently.
#
# Prints one PASS/FAIL line per gate and exits non-zero if any gate failed,
# so a caller (CI, a hook, a human) can gate a pull request on it.
set -u
cd "$(dirname "$0")/../.." || exit 1

GATE="${1:-full}"
RUNNER="rustup run 1.98.1"
fail=0

run_gate() {
    name="$1"; shift
    printf '%-14s ... ' "$name"
    log=$(mktemp)
    if "$@" >"$log" 2>&1; then
        # Summarize: last "test result:" lines carry the counts.
        counts=$(grep -h "^test result:" "$log" | awk '{p+=$4; f+=$6} END {printf "%d passed, %d failed", p, f}')
        echo "PASS (${counts:-ok})"
    else
        echo "FAIL"
        # The panic line and the assertion are what a reader needs; the header alone is not.
        grep -E "^(error|failures:|---- )|panicked at|called .Result|assertion|left:|right:" "$log" | head -12 | sed 's/^/    /'
        tail -3 "$log" | sed 's/^/    /'
        fail=1
    fi
    rm -f "$log"
}

echo "== native baremetal verification gate ($GATE) =="

# The native baremetal-gpu tests convert DXIL through Apple's Metal Shader
# Converter; without its dylib they fail with an indirect panic that looks
# like a GPU bug, so fail fast on the prerequisite first on a Mac (#379).
# (GPTK's bundled copy of the dylib is not a substitute for Apple's.)
. tools/macos/prereqs.sh
if [ "$(uname)" = "Darwin" ]; then msc_require; fi

# One test thread for suite-hle and suite-gpu: their tests share process-wide
# memory state, and running them in parallel segfaults (#148).
run_gate "suite-hle" sh -c \
    "$RUNNER cargo test -p baremetal-hle -p baremetal-loader -p baremetal --locked -- --test-threads=1"

# baremetal-hle is covered by suite-hle above; it is not run a second time here.
run_gate "suite-shader" sh -c \
    "$RUNNER cargo test -p baremetal-shader --locked"

run_gate "suite-rt" sh -c \
    "$RUNNER cargo test -p baremetal-rt --locked"

# Native arm64, one test thread: these tests drive a real Metal device.
# full mode: a skipped GPU test is a failure (BAREMETAL_REQUIRE_GPU).
[ "$GATE" = "full" ] && export BAREMETAL_REQUIRE_GPU=1
run_gate "suite-metal" sh -c \
    "$RUNNER cargo test -p baremetal-metal --locked -- --test-threads=1"

run_gate "suite-gpu" sh -c \
    "$RUNNER cargo test -p baremetal-gpu --locked -- --test-threads=1"

if [ "$GATE" = "full" ]; then
    run_gate "policy" sh -c \
        "$RUNNER cargo xtask policy"
    # The same script and allow list as the macOS clippy step of the CI "macOS compilation, Clippy and tests" job.
    run_gate "clippy-mac" sh -c "$RUNNER sh tools/macos/clippy-macos.sh"
fi

echo "== gate $([ $fail -eq 0 ] && echo PASSED || echo FAILED) =="
exit $fail
