#!/usr/bin/env bash
# Compare the checked-out MP commit to Rustata without changing HEAD or the index.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
url=https://github.com/AIEconomist/rustata.git
ref=refs/remotes/upstream/master
case "$*" in
    "")
        if ! git remote get-url upstream >/dev/null 2>&1; then
            git remote add --no-tags -t master upstream "$url"
            git remote set-url --push upstream DISABLED
        fi
        case "$(git remote get-url upstream)" in
            "$url"|"${url%.git}"|git@github.com:AIEconomist/rustata.git) ;;
            *) echo 'The upstream remote does not point to AIEconomist/rustata.' >&2; exit 2 ;;
        esac
        git fetch --no-tags --no-recurse-submodules upstream refs/heads/master:"$ref"
        ;;
    --local) ;;
    *) echo 'Usage: scripts/check-mp-upstream.sh [--local]' >&2; exit 2 ;;
esac

mp=$(git rev-parse --verify HEAD)
tip=$(git rev-parse --verify "$ref^{commit}")
base=$(git merge-base "$mp" "$tip") || {
    echo "No common history. Check the upstream remote and fetch full history." >&2
    exit 2
}
count=$(git rev-list --count "$mp..$tip")
printf 'Rustata/MP HEAD: %s\nRustata master: %s\nCommon base: %s\nNew upstream commits: %s\n' "$mp" "$tip" "$base" "$count"
if [[ "$count" == 0 ]]; then
    echo 'The current commit includes upstream/master.'
    exit 0
fi

printf 'Review https://github.com/AIEconomist/rustata/compare/%s...%s\n' "$base" "$tip"
if git merge-tree --write-tree --name-only "$mp" "$tip"; then
    echo 'The merge is clean. Review the changes and run the tests before merging.'
else
    code=$?
    if [[ "$code" == 1 ]]; then
        echo 'Resolve the conflicts on a separate integration branch.' >&2
    fi
    exit "$code"
fi
