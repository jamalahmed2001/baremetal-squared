#!/bin/sh
# Nightly GPU tests on one team Mac: its own clone, origin/main only, results posted as one issue comment.
#
# SECURITY: this only ever tests `origin/main` of BareMetalVI/BareMetalVI. It takes no ref argument and
# refuses to run if the clone's origin is anything else. Pull-request code must never run on a team machine.
#
# usage: tools/macos/nightly-gpu.sh [--dry-run]     (--dry-run prints the commands instead of running them)
# env:   NIGHTLY_DIR       clone directory (default $HOME/.cache/baremetal-nightly)
#        NIGHTLY_ISSUE     issue number to comment on (unset: only print)
#        NIGHTLY_GPU_LOCK  the machine's game lock (default /tmp/baremetal-game.lock): each suite waits up to
#                          an hour for it, so it never runs next to a game run or someone's verify.sh
#
# Costs: the clone's target directory is a full build of two large crates (several GB; incremental builds
# are off so it does not grow nightly). An arm64 run of these suites can make the next game run rebuild its
# whole Metal pipeline cache, so expect a cold first run the next morning.
#
# Example crontab line (installing it is the machine owner's choice; cron's own PATH has no rustup or gh):
#   30 2 * * * PATH=$HOME/.cargo/bin:/opt/homebrew/bin:/usr/bin:/bin /path/to/tools/macos/nightly-gpu.sh >>$HOME/.cache/baremetal-nightly.log 2>&1
set -u
[ $# -le 1 ] && { [ $# -eq 0 ] || [ "$1" = "--dry-run" ]; } || { echo "usage: $0 [--dry-run]" >&2; exit 2; }
DRY="${1:-}"
DIR="${NIGHTLY_DIR:-$HOME/.cache/baremetal-nightly}"
LOCK="$DIR.lock"
GAMELOCK="${NIGHTLY_GPU_LOCK:-/tmp/baremetal-game.lock}"
REMOTE="https://github.com/BareMetalVI/BareMetalVI.git"
run() { if [ -n "$DRY" ]; then echo "+ $*"; else "$@"; fi; }
die() { echo "nightly-gpu: $*" >&2; exit 1; }

[ -n "$DRY" ] || { [ "${NIGHTLY_LOCKED:-}" = 1 ] || NIGHTLY_LOCKED=1 exec /usr/bin/lockf -k -t 0 "$LOCK" "$0" "$@"; }
[ -d "$DIR/.git" ] || run git clone "$REMOTE" "$DIR"
[ -n "$DRY" ] || [ "$(git -C "$DIR" remote get-url origin)" = "$REMOTE" ] || die "origin of $DIR is not $REMOTE"
run git -C "$DIR" fetch origin main || die "fetch failed"
run git -C "$DIR" checkout --detach origin/main || die "checkout failed"
commit=$([ -n "$DRY" ] && echo "<origin/main>" || git -C "$DIR" rev-parse --short HEAD)
start=$(date +%s)
msg="Nightly GPU tests on origin/main $commit:"
for pkg in baremetal-gpu baremetal-metal; do
    log="$DIR/nightly-$pkg.log"
    # --nocapture so that the "skipped:" notes of passing tests reach the log.
    set -- /usr/bin/lockf -k -t 3600 "$GAMELOCK" sh -c 'cd "$1" && BAREMETAL_REQUIRE_GPU=1 CARGO_INCREMENTAL=0 \
        nice rustup run 1.98.1 cargo test -p "$2" --locked --no-fail-fast -- --test-threads=1 --nocapture' sh "$DIR" "$pkg"
    if [ -n "$DRY" ]; then echo "+ $* >$log"; continue; fi
    "$@" >"$log" 2>&1
    rc=$?
    if [ $rc -eq 75 ]; then msg="$msg
- $pkg: skipped: machine busy"; continue; fi
    counts=$(grep -h "^test result:" "$log" | awk '{p+=$4; f+=$6} END {printf "%d passed, %d failed", p, f}')
    first=$(grep -E "^test .* FAILED$" "$log" | head -3 | awk '{print $2}' | tr '\n' ' ')
    msg="$msg
- $pkg: $counts, $(grep -c 'skipped: ' "$log") skipped${first:+; first failing: $first}$([ $rc -eq 0 ] || echo "; cargo exited $rc")"
done
msg="$msg
- took $(( ($(date +%s) - start) / 60 )) min"
if [ -n "$DRY" ]; then echo "+ comment on issue ${NIGHTLY_ISSUE:-(unset: print only)}"; exit 0; fi
echo "$msg"
[ -z "${NIGHTLY_ISSUE:-}" ] || gh issue comment "$NIGHTLY_ISSUE" -R BareMetalVI/BareMetalVI --body "$msg"
