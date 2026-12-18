#!/usr/bin/env zsh
# Fetch llama.cpp at the pinned commit, apply the chonk.cpp patches that matter on Apple Silicon and build the
# Metal binaries (llama-server, llama-bench, llama-cli, test-backend-ops).
#
# Patches: 05 (GATED_DELTA_PRODUCT op), 06 (compact rollback snapshots), 08 (Metal GDP kernel). 01-04 are
# CUDA-only and 07 targets vLLM, so they are skipped. Each patch becomes a local commit on branch chonk-metal that
# records the patch's SHA-256; a rerun skips patches already recorded. (Reverse-apply checks cannot detect a
# stacked patch: once 06 is applied, 05 alone no longer reverse-applies.)
#
# Usage: scripts/macos/build_llamacpp_metal.zsh [--dry-run] [--jobs N]
# Env:   CHONK_LLAMACPP_DIR, CHONK_LLAMACPP_COMMIT, CHONK_BUILD_DIR, CHONK_PATCHES (default "05 06 08")
set -euo pipefail

source "${0:A:h}/lib.zsh"

jobs=$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || print 8)
while (( $# )); do
    case $1 in
        --dry-run) CHONK_DRY_RUN=1 ;;
        --jobs)    (( $# >= 2 )) || die "--jobs needs a value"; jobs=$2; shift ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *)         die "unknown argument: $1" ;;
    esac
    shift
done
[[ $jobs == <1-> ]] || die "--jobs must be a positive integer, got '$jobs'"

require_macos
if [[ $(uname -s) == Darwin ]]; then
    xcrun -f metal >/dev/null 2>&1 || die "the Metal compiler is missing: install Xcode, then run xcode-select -s /Applications/Xcode.app"
fi
cmake_cmd; local_cmake=("${reply[@]}")

src=$CHONK_LLAMACPP_DIR
patches_dir=$CHONK_REPO/release_bundle/upstream_prs

# 1. source at the pinned commit
if [[ ! -d $src/.git ]]; then
    run mkdir -p "$src"
    run git -C "$src" init -q
    run git -C "$src" remote add origin "$CHONK_LLAMACPP_URL"
    run git -C "$src" fetch -q --depth 1 origin "$CHONK_LLAMACPP_COMMIT"
    run git -C "$src" checkout -q FETCH_HEAD
    run git -C "$src" switch -q -c chonk-metal
else
    log "using existing checkout $src"
    git -C "$src" cat-file -e "$CHONK_LLAMACPP_COMMIT^{commit}" 2>/dev/null ||
        die "$src does not contain $CHONK_LLAMACPP_COMMIT: remove it or set CHONK_LLAMACPP_DIR"
fi

# 2. patches, in order, one local commit each (never pushed; a placeholder identity keeps your own out of it)
if [[ -d $src/.git ]] && ! git -C "$src" diff --quiet HEAD; then
    die "$src has uncommitted changes: commit or discard them first"
fi
gitc=(git -C "$src" -c user.name=chonk.cpp -c user.email=chonk@localhost -c commit.gpgsign=false)
for id in ${=CHONK_PATCHES:-05 06 08}; do
    patch=( $patches_dir/${id}_llamacpp_*/*.patch(N) )
    (( ${#patch} == 1 )) || die "expected one patch for $id in $patches_dir, found ${#patch}"
    sha=$(shasum -a 256 "$patch[1]" | cut -d' ' -f1)
    if [[ -d $src/.git ]] && [[ -n $(git -C "$src" log --format=%H --fixed-strings --grep "chonk-patch-sha256: $sha") ]]; then
        log "patch $id already applied ($sha[1,12])"
        continue
    fi
    if [[ -d $src/.git ]]; then
        git -C "$src" apply --check "$patch[1]" || die "patch $id does not apply to $src"
    fi
    run git -C "$src" apply --index "$patch[1]"
    run "${gitc[@]}" commit -q -m "chonk.cpp patch $id: ${patch[1]:t}" -m "chonk-patch-sha256: $sha"
done

# 3. configure and build
run "${local_cmake[@]}" -S "$src" -B "$CHONK_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON
run "${local_cmake[@]}" --build "$CHONK_BUILD_DIR" -j "$jobs" \
    --target llama-server llama-bench llama-cli test-backend-ops

log "binaries in $CHONK_BIN_DIR"
