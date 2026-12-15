#!/usr/bin/env bash
# Regression cases for the CI scope selector.
set -euo pipefail
# shellcheck source=tools/ci/affected.sh
source "$(dirname "$0")/affected.sh"

cargo() {
    local root
    root=$(pwd -P)
    jq -nc --arg root "$root" '
        def package($id; $dir; $deps):
            {id: $id, name: $id, manifest_path: ($root + "/" + $dir + "/Cargo.toml"),
                dependencies: [$deps[] | {path: ($root + "/" + .), kind: "dev", target: "cfg(windows)"}]};
        {workspace_members:["core", "hle", "app", "formats"], packages:[
            package("core"; "crates/core"; []),
            package("hle"; "crates/hle"; ["crates/core"]),
            package("app"; "apps/baremetal"; ["crates/hle"]),
            package("formats"; "crates/formats"; []),
            package("external"; "vendor/external"; ["crates/hle"])
        ]}'
}

expect() {
    local expected=$1 actual
    shift
    actual=$(select_packages "$(jq -nc '$ARGS.positional' --args "$@")")
    if [ "$actual" != "$expected" ]; then
        printf 'Expected %s, got %s for %s\n' "$expected" "$actual" "$*" >&2
        exit 1
    fi
}

expect '[]' docs/guide.md docs/images/banner.svg README.md
expect '[]' apps/macos-launcher/Sources/Settings.swift
expect '["app","core","hle"]' docs/guide.md crates/core/src/lib.rs
expect '["app"]' apps/baremetal/src/startup_loading.m
expect '["app","hle"]' docs/new.md crates/hle/old.rs
for path in docs/demo.rs docs/build.RS apps/macos-launcher/src/lib.rs \
    apps/macos-launcher/Cargo.toml apps/macos-launcher/.cargo/config.toml \
    unknown/lib.rs crates/removed/build.rs tests/fixtures/src/main.rs \
    .cargo/config.toml Cargo.lock .github/workflows/ci-macos.yml baremetal.example.toml; do
    expect null "$path"
done
test "$(write_plan null | sed -n 's/^unit_needed=//p')" = true
test "$(write_plan '["baremetal-recomp"]' | sed -n 's/^unit_needed=//p')" = true
test "$(write_plan '["baremetal-gpu"]' | sed -n 's/^unit_needed=//p')" = false
test "$(write_plan '[]' | sed -n 's/^mode=//p')" = skip
test "$(write_plan null | sed -n 's/^native_args=//p')" = '-p baremetal-loader -p baremetal-platform'
test "$(write_plan '["baremetal-loader"]' | sed -n 's/^unit_needed=//p')" = false
test "$(write_plan '["baremetal-rt"]' | sed -n 's/^cross_needed=//p')" = true
test "$(write_plan '["baremetal-hle"]' | sed -n 's/^cross_needed=//p')" = true
test "$(write_plan null | grep -c '^rosetta_needed=')" = 0

# Verify the actual Git diff includes the removed source even for a 100% rename.
fixture=$(mktemp -d)
trap 'rm -rf "$fixture"' EXIT
(
    cd "$fixture"
    git init -q
    mkdir crates docs
    printf 'fn main() {}\n' > crates/main.rs
    git -c core.hooksPath=/dev/null add crates/main.rs
    git -c core.hooksPath=/dev/null -c user.name=Test -c user.email=test@example.invalid commit -qm source
    git mv crates/main.rs 'docs/now a sample.md'
    git -c core.hooksPath=/dev/null -c user.name=Test -c user.email=test@example.invalid commit -qm move
    test "$(changed_paths)" = '["crates/main.rs","docs/now a sample.md"]'
)
echo "CI path selection tests passed"
