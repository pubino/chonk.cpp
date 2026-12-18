#!/usr/bin/env zsh
# Tests for scripts/macos/*.zsh that need no GPU, no weights and no network: syntax, argument validation, failure
# exits, and that --dry-run writes nothing. Runs on macOS, and on Linux with CHONK_ALLOW_NON_DARWIN=1 (CI).
set -euo pipefail

repo=${0:A:h:h}
scripts=$repo/scripts/macos
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

pass=0 fail=0
ok()  { pass=$(( pass + 1 )); print -r -- "ok   $1" }
bad() { fail=$(( fail + 1 )); print -r -- "FAIL $1"; [[ -n ${2:-} ]] && print -r -- "$2" | sed 's/^/     /' }

# expect_exit CODE NAME CMD...: run CMD, compare its exit status, keep its output in $out
expect_exit() {
    local want=$1 name=$2; shift 2
    local got=0
    out=$("$@" 2>&1) || got=$?
    if [[ $got == $want ]]; then ok "$name"; else bad "$name (exit $got, want $want)" "$out"; fi
}

# run every case against a sandbox: nothing below may touch the real build/ or ~/models
export CHONK_LLAMACPP_DIR=$tmp/llama.cpp
export CHONK_MODEL_DIR=$tmp/models
export CHONK_BIN_DIR=$tmp/bin
[[ $(uname -s) == Darwin ]] || export CHONK_ALLOW_NON_DARWIN=1

for f in $scripts/*.zsh; do
    expect_exit 0 "syntax ${f:t}" zsh -n "$f"
done

# build: a dry run on a fresh tree prints the fetch, all three patches and the build, and creates nothing
expect_exit 0 "build --dry-run succeeds" $scripts/build_llamacpp_metal.zsh --dry-run
[[ ! -e $CHONK_LLAMACPP_DIR ]] && ok "build --dry-run writes nothing" || bad "build --dry-run created $CHONK_LLAMACPP_DIR"
for id in 05 06 08; do
    [[ $out == *"patch $id:"* ]] && ok "build --dry-run applies patch $id" || bad "build --dry-run skips patch $id" "$out"
done
[[ $out != *"patch 01"* && $out != *"patch 07"* ]] && ok "build skips CUDA/vLLM patches" || bad "build applies a CUDA/vLLM patch"
expect_exit 1 "build rejects --jobs 0" $scripts/build_llamacpp_metal.zsh --dry-run --jobs 0
expect_exit 1 "build rejects unknown flag" $scripts/build_llamacpp_metal.zsh --nope

# launcher: validation and dry-run command line
expect_exit 0 "run --dry-run succeeds" $scripts/run_nemochonk_metal.zsh --dry-run
for flag in "-ngl all" "-fa on" "--spec-type draft-mtp" "--spec-draft-n-max 2"; do
    [[ $out == *" $flag "* ]] && ok "run passes '$flag'" || bad "run misses '$flag'" "$out"
done
# the CUDA expert offload from the 3090 launcher must not reach the Metal command line
[[ $out != *"-cmoe"* && $out != *"--moe-cache-mib"* ]] && ok "run drops CUDA expert offload" || bad "run keeps -cmoe" "$out"
[[ $out == *"LLAMA_NEMOCHONK_GDP3=compact"* ]] && ok "run defaults to compact GDP3" || bad "run GDP3 default" "$out"

expect_exit 0 "run --no-draft --dry-run" $scripts/run_nemochonk_metal.zsh --no-draft --dry-run
[[ $out != *"--spec-type"* ]] && ok "run --no-draft drops speculation" || bad "run --no-draft keeps speculation" "$out"
expect_exit 0 "run --gdp3 padded --dry-run" $scripts/run_nemochonk_metal.zsh --gdp3 padded --dry-run
[[ $out == *"LLAMA_NEMOCHONK_GDP3=0"* ]] && ok "run --gdp3 padded maps to 0" || bad "run --gdp3 padded" "$out"

expect_exit 0 "run -- passthrough" $scripts/run_nemochonk_metal.zsh --dry-run -- --no-warmup -lv 4
[[ $out == *"--spec-draft-n-ubatch 64 --no-warmup -lv 4"* ]] && ok "run appends passthrough args last" || bad "run passthrough" "$out"

expect_exit 1 "run rejects --gdp3 foo"         $scripts/run_nemochonk_metal.zsh --gdp3 foo --dry-run
expect_exit 1 "run rejects --port 99999"       $scripts/run_nemochonk_metal.zsh --port 99999 --dry-run
expect_exit 1 "run rejects --ctx abc"          $scripts/run_nemochonk_metal.zsh --ctx abc --dry-run
expect_exit 1 "run rejects shell in --host"    $scripts/run_nemochonk_metal.zsh --host '127.0.0.1;id' --dry-run
expect_exit 1 "run rejects --model without value" $scripts/run_nemochonk_metal.zsh --model
expect_exit 1 "run fails without llama-server" $scripts/run_nemochonk_metal.zsh

# with a stub server present, a missing model is the reported failure
mkdir -p $CHONK_BIN_DIR && print '#!/bin/sh\nexit 0' > $CHONK_BIN_DIR/llama-server && chmod +x $CHONK_BIN_DIR/llama-server
expect_exit 1 "run fails without the target GGUF" $scripts/run_nemochonk_metal.zsh
[[ $out == *"missing target GGUF"* ]] && ok "run names the missing GGUF" || bad "run missing-GGUF message" "$out"
mkdir -p $CHONK_MODEL_DIR && : > $CHONK_MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf
expect_exit 1 "run fails without the draft GGUF" $scripts/run_nemochonk_metal.zsh

# op tests: a dry run lists all seven suites; without the binary it fails
expect_exit 0 "test_metal_ops --dry-run" $scripts/test_metal_ops.zsh --dry-run
(( $(print -r -- "$out" | grep -c 'test -o') == 7 )) && ok "test_metal_ops covers 7 suites" || bad "test_metal_ops suite count" "$out"
expect_exit 1 "test_metal_ops fails without binary" $scripts/test_metal_ops.zsh

# benchmark harness: the dry run lists the three configurations and redacts the home directory
expect_exit 0 "bench --dry-run" python3 -I $scripts/bench_nemochonk_metal.py --dry-run
for c in padded compact compact-mtp2; do
    [[ $out == *"$c: "* ]] && ok "bench plans $c" || bad "bench misses $c" "$out"
done
[[ $out != *"$HOME/"* ]] && ok "bench redacts the home directory" || bad "bench leaks the home directory" "$out"
# the llama-bench baseline is what exposes a throttled run (a first pass decoded at half the rerun's speed)
[[ $out == *"llama-bench: "*" -p 512 -n 128 "* ]] && ok "bench plans the llama-bench baseline" || bad "bench lacks baseline" "$out"
# buffer sizes only reach the log at verbosity 4; without it the receipt's buffers_mib came out empty
[[ $out == *"compact: "*"-lv 4"* ]] && ok "bench runs the server verbose" || bad "bench server not verbose" "$out"
expect_exit 0 "bench --skip-llama-bench" python3 -I $scripts/bench_nemochonk_metal.py --dry-run --skip-llama-bench
[[ $out != *"llama-bench: "* ]] && ok "bench skips the baseline on request" || bad "bench ignored --skip-llama-bench" "$out"
expect_exit 2 "bench rejects unknown config" python3 -I $scripts/bench_nemochonk_metal.py --dry-run --configs nope
# never the real docs/receipts or build/: a missing model must fail before anything starts or is written
expect_exit 2 "bench fails without the GGUF" python3 -I $scripts/bench_nemochonk_metal.py --configs padded \
    --model $tmp/absent.gguf --out $tmp/receipt.json --logs $tmp/bench-logs
[[ ! -e $tmp/receipt.json && ! -e $tmp/bench-logs ]] && ok "bench writes nothing on bad input" || bad "bench wrote output on bad input"

if [[ $(uname -s) != Darwin ]]; then
    expect_exit 1 "non-macOS refused without override" env -u CHONK_ALLOW_NON_DARWIN $scripts/run_nemochonk_metal.zsh --dry-run
fi

print -r -- "$pass passed, $fail failed"
(( pass > 0 )) || { print -r -- "no tests ran"; exit 1 }
(( fail == 0 ))
