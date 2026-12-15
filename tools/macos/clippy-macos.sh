#!/bin/sh
# Clippy for the macOS (host) target: the merge-gate flags plus the allow list in
# tools/macos/clippy-allow.txt. CI and tools/macos/verify.sh both call this script, so the list
# lives in one place. Start with -p to check selected packages. Other callers check the workspace.
cd "$(dirname "$0")/../.." || exit 1
case "${1:-}" in
    -p|--workspace) ;;
    *) set -- --workspace "$@" ;;
esac
allow=$(sed -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' -e 's/^[[:space:]]*/-A /' tools/macos/clippy-allow.txt | tr '\n' ' ')
# shellcheck disable=SC2086
exec cargo clippy --all-targets --locked "$@" -- -D warnings $allow
