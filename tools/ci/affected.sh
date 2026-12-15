#!/usr/bin/env bash
# Select CI packages from the PR merge tree, including reverse dependencies.
set -euo pipefail

select_packages() {
    local paths
    paths=$(jq -c '
        def docs_or_launcher:
            (split("/") | last | ascii_downcase) as $name
            | if (split("/") | index(".cargo")) != null
                 or ($name | test("\\.rs$|^cargo\\.|^rust-toolchain")) then false
              else test("^(AGENTS|CLAUDE|CODE_OF_CONDUCT|CONTRIBUTING|README|SECURITY|SUPPORT)\\.md$")
                   or (startswith("docs/") and ($name | endswith(".md")))
                   or (startswith("docs/images/") and ($name | test("\\.(svg|png|jpe?g|gif)$")))
                   or startswith("apps/macos-launcher/")
              end;
        map(select(docs_or_launcher | not))' <<< "$1") || return 1

    if [ "$paths" = '[]' ]; then
        echo '[]'
    elif jq -e 'any(.[]; test("^(crates/|apps/baremetal/|xtask/)") | not)' <<< "$paths" > /dev/null; then
        echo null
    else
        # --no-deps retains the path dependency edges for all target and dependency kinds.
        cargo +stable metadata --locked --no-deps --format-version 1 |
            jq -c --argjson paths "$paths" --arg root "$(pwd -P)" '
                .workspace_members as $members
                | [.packages[] | select(.id as $id | $members | index($id) != null)
                    | . + {dir: (.manifest_path | rtrimstr("/Cargo.toml"))}] as $packages
                | def closure($dirs):
                    ([$packages[]
                        | select(any(.dependencies[]; .path as $dep | $dirs | index($dep) != null))
                        | .dir] + $dirs | unique) as $expanded
                    | if $expanded == $dirs then $dirs else closure($expanded) end;
                  [$paths[] | ($root + "/" + .) as $path
                    | [$packages[] | .dir as $dir | select($path | startswith($dir + "/")) | $dir]
                    | max_by(length)] as $changed
                | if ($changed | index(null)) != null or any($packages[]; .dir == $root)
                  then null
                  else closure($changed | unique) as $affected
                       | [$packages[] | select(.dir as $dir | $affected | index($dir) != null) | .name]
                       | sort
                  end'
    fi
}

changed_paths() {
    # Include both sides of a rename so moving Rust code into docs still runs CI.
    git diff --name-only -z --no-renames HEAD^1 HEAD -- |
        jq -Rs -c 'split("\u0000") | map(select(length > 0))'
}

write_plan() {
    jq -er '
        def args: map("-p " + .) | join(" ");
        def selected($crates): if . == null then $crates else [.[] | select(. as $name | $crates | index($name) != null)] end;
        def unit: selected([
            "baremetal-backend", "baremetal-formats", "baremetal-game",
            "baremetal-pe", "baremetal-pipeline", "baremetal-shader", "xtask"
        ]);
        if . != null and any(.[]; test("^[A-Za-z0-9_-]+$") | not)
            then error("Unexpected Cargo package name") else . end
        | "mode=" + (if . == null then "full" elif . == [] then "skip" else "affected" end),
          "args=" + (if . == null then "--workspace" else args end),
          "unit_args=" + (unit | args),
          "unit_needed=" + ((unit + selected(["baremetal-core", "baremetal-recomp"]) | length > 0) | tostring),
          "crates=" + ((. // []) | tojson),
          "native_args=" + (selected(["baremetal-loader", "baremetal-platform"]) | args),
          "cross_needed=" + ((selected(["baremetal", "baremetal-hle", "baremetal-rt"]) | length > 0) | tostring)
    ' <<< "$1"
}

main() {
    local changed selected plan
    if [ "$GITHUB_EVENT_NAME" = pull_request ]; then
        if ! changed=$(changed_paths) || ! selected=$(select_packages "$changed") ||
            ! plan=$(write_plan "$selected"); then
            echo "::warning::Could not select packages. Running the full suite."
            plan=$(write_plan null)
        fi
    else
        plan=$(write_plan null)
    fi
    printf '%s\n' "$plan" >> "$GITHUB_OUTPUT"
    printf '%s\n' "$plan"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main
fi
