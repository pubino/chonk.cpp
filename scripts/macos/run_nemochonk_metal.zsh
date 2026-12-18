#!/usr/bin/env zsh
# Launch NemoChonk-Nano-95B-A7B (Q8_0-MXFP4 target + MTP-2 draft) on Apple Silicon with llama-server on Metal.
#
# The 3090 launcher keeps the MXFP4 experts in system RAM and streams them over PCIe (-cmoe, --moe-cache-mib and
# the CUDA tuning env vars). Unified memory has no such split, so here every layer, expert and the draft live on
# the GPU, and only the compact GDP state (LLAMA_NEMOCHONK_GDP3=compact, Metal kernel from patch 08) carries over.
#
# Usage: scripts/macos/run_nemochonk_metal.zsh [options]
#   --model PATH     target GGUF   (default $CHONK_MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf)
#   --draft PATH     MTP-2 draft   (default $CHONK_MODEL_DIR/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf)
#   --no-draft       run without speculative decoding
#   --gdp3 MODE      compact (default) | native | padded  (padded = upstream oracle graph)
#   --ctx N          context size (default 16384)
#   --host H         bind address (default 127.0.0.1)
#   --port N         port (default 8080)
#   --jinja          use the model's chat template
#   --smoke          start the server, send one fixed prompt (temperature 0, seed 35028), print the timings, stop
#   --dry-run        print the environment and command, start nothing
#   -- ARGS...       pass the remaining arguments to llama-server unchanged (e.g. -- --no-warmup)
# Env:   CHONK_MODEL_DIR (default ~/models/nemochonk-nano), CHONK_BIN_DIR, CHONK_SMOKE_TIMEOUT (seconds, default 900)
set -euo pipefail

source "${0:A:h}/lib.zsh"

model=$CHONK_MODEL_DIR/$CHONK_MODEL_FILE
draft=$CHONK_MODEL_DIR/$CHONK_DRAFT_FILE
use_draft=1 gdp3=compact ctx=16384 host=127.0.0.1 port=8080 jinja=0 smoke=0
extra=()

need() { (( $2 >= 2 )) || die "$1 needs a value" }
while (( $# )); do
    case $1 in
        --model)    need $1 $#; model=$2; shift ;;
        --draft)    need $1 $#; draft=$2; shift ;;
        --no-draft) use_draft=0 ;;
        --gdp3)     need $1 $#; gdp3=$2; shift ;;
        --ctx)      need $1 $#; ctx=$2; shift ;;
        --host)     need $1 $#; host=$2; shift ;;
        --port)     need $1 $#; port=$2; shift ;;
        --jinja)    jinja=1 ;;
        --smoke)    smoke=1 ;;
        --dry-run)  CHONK_DRY_RUN=1 ;;
        -h|--help)  sed -n '2,20p' "$0"; exit 0 ;;
        --)         shift; extra=("$@"); break ;;
        *)          die "unknown argument: $1" ;;
    esac
    shift
done

[[ $gdp3 == (compact|native|padded) ]] || die "--gdp3 must be compact, native or padded, got '$gdp3'"
[[ $ctx == <256-> ]]                   || die "--ctx must be an integer >= 256, got '$ctx'"
[[ $port == <1-65535> ]]               || die "--port must be 1-65535, got '$port'"
[[ $host =~ '^[A-Za-z0-9.:_-]+$' ]]    || die "--host has unexpected characters: '$host'"

require_macos

server=$CHONK_BIN_DIR/llama-server
if (( ! CHONK_DRY_RUN )); then
    [[ -x $server ]] || die "missing $server: run scripts/macos/build_llamacpp_metal.zsh first"
    [[ -f $model ]]  || die "missing target GGUF $model: see docs/MACOS.md (set CHONK_MODEL_DIR or --model)"
    (( ! use_draft )) || [[ -f $draft ]] || die "missing draft GGUF $draft: pass --no-draft or --draft PATH"
fi

# GPU working set: weights + draft + ~4 GiB for the q8_0 KV cache, recurrent state and compute buffers at 16K.
# macOS caps wired GPU memory at about 3/4 of RAM unless iogpu.wired_limit_mb is set.
if [[ $(uname -s) == Darwin && -f $model ]]; then
    bytes=$(stat -f %z "$model")
    (( use_draft )) && [[ -f $draft ]] && bytes=$(( bytes + $(stat -f %z "$draft") ))
    need_mib=$(( bytes/1048576 + 4096 ))
    ram_mib=$(( $(sysctl -n hw.memsize)/1048576 ))
    limit_mib=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || print 0)
    (( limit_mib > 0 )) || limit_mib=$(( ram_mib*3/4 ))
    log "GPU working set ~${need_mib} MiB of ~${limit_mib} MiB wired limit (${ram_mib} MiB RAM)"
    if (( need_mib > limit_mib )); then
        warn "the model may not fit the GPU wired limit; to raise it until reboot (leave >= 8 GiB for macOS):"
        warn "  sudo sysctl iogpu.wired_limit_mb=$(( ram_mib - 8192 ))"
    fi
fi

threads=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || print 8)

export LLAMA_NEMOCHONK_GDP3=$gdp3
[[ $gdp3 == padded ]] && export LLAMA_NEMOCHONK_GDP3=0
# CUDA-only knobs from the 3090 stack must not leak in from the caller's shell
unset LLAMA_NEMOCHONK_MOE_PREFETCH LLAMA_MOE_CACHE_STATS LLAMA_MOE_CACHE_FILL_CTAS LLAMA_MMVQ_MXFP4_REUSE \
      LLAMA_DRAFT_GPU_ARGMAX LLAMA_MOE_CACHE_BORROW CUDA_VISIBLE_DEVICES

args=(
    -m "$model"
    --host "$host" --port "$port"
    -ngl all -fit off
    -fa on -ctk q8_0 -ctv q8_0
    -c "$ctx" -np 1
    -t "$threads" -tb "$threads"
    -ub 512 -b 512
)
(( jinja )) && args+=(--jinja)
if (( use_draft )); then
    args+=(
        --spec-type draft-mtp
        --spec-draft-model "$draft"
        --spec-draft-n-max 2
        --spec-draft-sampling greedy
        --spec-draft-ngl all
        --spec-draft-n-ubatch 64
    )
fi

args+=("${extra[@]}")

log "LLAMA_NEMOCHONK_GDP3=$LLAMA_NEMOCHONK_GDP3"
if (( ! smoke )); then
    if (( CHONK_DRY_RUN )); then
        run "$server" "${args[@]}"
        exit 0
    fi
    print -u2 -r -- "+ ${(q-)server} ${(q-)args[@]}"
    exec "$server" "${args[@]}"
fi

# --smoke: one fixed greedy request, timings from the server's response
run "$server" "${args[@]}" &
pid=$!
(( CHONK_DRY_RUN )) && { wait $pid; log "dry run: would wait for /health and POST /v1/chat/completions"; exit 0 }
trap 'kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true' EXIT INT TERM

deadline=$(( SECONDS + ${CHONK_SMOKE_TIMEOUT:-900} ))
until curl -sf "http://$host:$port/health" >/dev/null 2>&1; do
    kill -0 $pid 2>/dev/null || die "llama-server exited during load"
    (( SECONDS < deadline )) || die "llama-server not healthy after ${CHONK_SMOKE_TIMEOUT:-900}s"
    sleep 2
done
log "server healthy after ${SECONDS}s"

body='{"messages":[{"role":"user","content":"Write a Python function that merges overlapping intervals, with a docstring and three doctests."}],
"temperature":0,"seed":35028,"max_tokens":256,"cache_prompt":false,"stream":false}'
for pass in cold warm; do
    resp=$(curl -sf -H 'Content-Type: application/json' --data-binary "$body" "http://$host:$port/v1/chat/completions") ||
        die "request failed"
    print -r -- "$resp" | python3 -I -c 'import json, sys
t = json.load(sys.stdin).get("timings", {})
pp, tg, n = t.get("prompt_per_second", 0), t.get("predicted_per_second", 0), t.get("predicted_n", 0)
dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
acc = "  draft accept %.1f%%" % (100*da/dn) if dn else ""
print("%s: prompt %.1f tok/s  decode %.1f tok/s  (%d tokens)%s" % (sys.argv[1], pp, tg, n, acc))' "$pass"
done
