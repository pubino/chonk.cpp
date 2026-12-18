#!/usr/bin/env zsh
# Run the test-backend-ops parity suites for every op on NemoChonk's decode path against the CPU reference on
# Metal (MTL0). Fails if any suite fails or collects zero cases (an unsupported op reports zero, not a failure).
#
# Usage: scripts/macos/test_metal_ops.zsh [--dry-run]
set -euo pipefail

source "${0:A:h}/lib.zsh"

while (( $# )); do
    case $1 in
        --dry-run) CHONK_DRY_RUN=1 ;;
        -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
        *)         die "unknown argument: $1" ;;
    esac
    shift
done

require_macos
bin=$CHONK_BIN_DIR/test-backend-ops
(( CHONK_DRY_RUN )) || [[ -x $bin ]] || die "missing $bin: run scripts/macos/build_llamacpp_metal.zsh first"

# op name and optional -p filter
suites=(
    "GATED_DELTA_PRODUCT:"
    "GATED_DELTA_NET:"
    "LIGHTNING_INDEXER:"
    "TOP_K_MASK:"
    "SSM_CONV:"
    "ARGMAX:"
    "MUL_MAT_ID:mxfp4"
)

failed=0 total=0
for suite in $suites; do
    op=${suite%%:*} filter=${suite#*:}
    cmd=("$bin" test -o "$op" -b MTL0)
    [[ -n $filter ]] && cmd+=(-p "$filter")
    if (( CHONK_DRY_RUN )); then
        run "${cmd[@]}"
        continue
    fi
    out=$("${cmd[@]}" 2>&1) || true
    # "  35/35 tests passed"
    if [[ $out =~ '([0-9]+)/([0-9]+) tests passed' ]]; then
        passed=$match[1] n=$match[2]
    else
        passed=0 n=0
    fi
    total=$(( total + n ))
    if (( n == 0 )); then
        printf '%-22s FAIL (no test case ran: op not supported on Metal?)\n' "$op${filter:+ ($filter)}"
        failed=1
    elif (( passed != n )); then
        printf '%-22s FAIL %d/%d\n' "$op${filter:+ ($filter)}" "$passed" "$n"
        print -r -- "$out" | grep -E 'FAIL' | head -5 >&2
        failed=1
    else
        printf '%-22s ok   %d/%d\n' "$op${filter:+ ($filter)}" "$passed" "$n"
    fi
done

(( CHONK_DRY_RUN )) && exit 0
log "$total cases across ${#suites} suites"
exit $failed
