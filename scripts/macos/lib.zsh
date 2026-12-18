# Shared helpers for the chonk.cpp macOS scripts. Source it, do not run it.
#
# Every script that sources this file runs with `set -euo pipefail` and supports --dry-run: in a dry run `run`
# only prints the command, so a dry run writes nothing.

CHONK_REPO=${CHONK_REPO:-${0:A:h:h:h}}

# pinned upstream base for patches 05, 06 and 08 (see release_bundle/upstream_prs/*/MANIFEST.json)
CHONK_LLAMACPP_URL=${CHONK_LLAMACPP_URL:-https://github.com/ggml-org/llama.cpp.git}
CHONK_LLAMACPP_COMMIT=${CHONK_LLAMACPP_COMMIT:-9f7ebbcb92adac5dda02cd4ed6d92e3d796f4567}
CHONK_LLAMACPP_DIR=${CHONK_LLAMACPP_DIR:-$CHONK_REPO/build/llama.cpp}
CHONK_BUILD_DIR=${CHONK_BUILD_DIR:-$CHONK_LLAMACPP_DIR/build-metal}
CHONK_BIN_DIR=${CHONK_BIN_DIR:-$CHONK_BUILD_DIR/bin}

# weights: the layout `hf download V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF --local-dir $CHONK_MODEL_DIR` produces
CHONK_HF_REPO=${CHONK_HF_REPO:-V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF}
CHONK_MODEL_DIR=${CHONK_MODEL_DIR:-$HOME/models/nemochonk-nano}
CHONK_MODEL_FILE=NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf
CHONK_DRAFT_FILE=mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf

CHONK_DRY_RUN=${CHONK_DRY_RUN:-0}

log()  { print -u2 -r -- "[chonk] $*" }
warn() { print -u2 -r -- "[chonk] warning: $*" }
die()  { print -u2 -r -- "[chonk] error: $*"; exit 1 }

# run CMD...: print the command; execute it unless this is a dry run
run() {
    print -u2 -r -- "+ ${(q-)@}"
    if (( CHONK_DRY_RUN )); then
        return 0
    fi
    "$@"
}

# require_macos: the Metal scripts only make sense on Apple Silicon. CHONK_ALLOW_NON_DARWIN=1 lets the dry-run
# tests run on a Linux CI runner.
require_macos() {
    if [[ $(uname -s) != Darwin ]]; then
        (( ${CHONK_ALLOW_NON_DARWIN:-0} )) || die "macOS on Apple Silicon is required (uname: $(uname -s))"
        warn "not on macOS: CHONK_ALLOW_NON_DARWIN=1, continuing"
        return 0
    fi
    [[ $(uname -m) == arm64 ]] || die "Apple Silicon (arm64) is required, found $(uname -m)"
}

# cmake_cmd: a system cmake, else the pinned PyPI cmake through uvx (no global install needed)
cmake_cmd() {
    if (( $+commands[cmake] )); then
        reply=(cmake)
    elif (( $+commands[uvx] )); then
        reply=(uvx --from "cmake==${CHONK_CMAKE_VERSION:-4.5.1}" cmake)
    elif (( CHONK_DRY_RUN )); then
        # a dry run only prints the commands
        warn "cmake not found: install uv or cmake before a real build"
        reply=(cmake)
    else
        die "cmake not found: install uv (https://docs.astral.sh/uv/) or cmake"
    fi
}
