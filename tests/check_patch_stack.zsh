#!/usr/bin/env zsh
# Check that each patch in release_bundle/upstream_prs matches its MANIFEST.json SHA-256 and that the macOS
# stack (05, 06, 08) applies cleanly, in order, to the pinned llama.cpp commit with --whitespace=error.
# Needs network access to fetch one commit (shallow). Runs on macOS and Linux.
set -euo pipefail

repo=${0:A:h:h}
source $repo/scripts/macos/lib.zsh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

sha256() { if (( $+commands[sha256sum] )); then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1 }

checked=0
for manifest in $repo/release_bundle/upstream_prs/*/MANIFEST.json; do
    dir=${manifest:h}
    read -r file want < <(python3 -I -c 'import json, sys; m = json.load(open(sys.argv[1])); print(m["patch_file"], m["patch_sha256"])' "$manifest")
    got=$(sha256 "$dir/$file")
    [[ $got == $want ]] || { print -r -- "FAIL ${dir:t}: sha256 $got != manifest $want"; exit 1 }
    print -r -- "ok   ${dir:t} sha256"
    checked=$(( checked + 1 ))
done
(( checked > 0 )) || { print -r -- "no manifests found"; exit 1 }

git -C $tmp init -q
git -C $tmp fetch -q --depth 1 "$CHONK_LLAMACPP_URL" "$CHONK_LLAMACPP_COMMIT"
git -C $tmp checkout -q FETCH_HEAD
for id in 05 06 08; do
    patch=( $repo/release_bundle/upstream_prs/${id}_llamacpp_*/*.patch )
    git -C $tmp apply --check --whitespace=error $patch[1]
    git -C $tmp apply $patch[1]
    print -r -- "ok   patch $id applies"
    checked=$(( checked + 1 ))
done
print -r -- "$checked checks passed"
