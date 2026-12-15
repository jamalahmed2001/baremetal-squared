#!/bin/sh
# Fails if the allow list in tools/macos/clippy-allow.txt gained a lint line between two commits.
# Usage: clippy-allow-shrinks.sh BASE HEAD   (commits), or --self-check.
f=tools/macos/clippy-allow.txt
lints() { sed -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' | sort -u; }
check() { # $1 base list, $2 head list (files); prints added lines
    comm -13 "$1" "$2"
}
if [ "$1" = --self-check ]; then
    t=$(mktemp -d); printf 'a\nb\n' > "$t/base"; printf 'a\n' > "$t/less"; printf 'a\nc\n' > "$t/more"
    [ -z "$(check "$t/base" "$t/less")" ] && [ "$(check "$t/base" "$t/more")" = c ] || { echo "self-check FAILED"; exit 1; }
    echo "self-check ok"; rm -rf "$t"; exit 0
fi
# A base without the file is the pull request that introduces the list: nothing to compare.
git cat-file -e "$1:$f" 2>/dev/null || { echo "no allow list on the base: nothing to compare"; exit 0; }
t=$(mktemp -d)
git show "$1:$f" | lints > "$t/base"
git show "$2:$f" 2>/dev/null | lints > "$t/head"
[ -s "$t/base" ] || { echo "no allow list on the base: nothing to compare"; rm -rf "$t"; exit 0; }
added=$(check "$t/base" "$t/head"); rm -rf "$t"
[ -z "$added" ] || { echo "clippy-allow.txt may only shrink; added:"; echo "$added"; exit 1; }
echo "clippy allow list did not grow"
