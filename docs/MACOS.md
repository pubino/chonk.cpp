# Apple Silicon (Metal)

This page covers running NemoChonk-Nano-95B-A7B on a Mac with Apple Silicon. The RTX 3090 stack in the README solves a different problem. Its experts do not fit in 24 GB of VRAM, so they stay in system RAM and stream over PCIe. On a Mac, CPU and GPU share one memory pool. Every weight stays on the GPU, so there is nothing to stream.

## What carries over from the 3090 stack

| Patch | On Apple Silicon |
| --- | --- |
| 01 lightning indexer tile (CUDA) | Not needed. Metal `LIGHTNING_INDEXER` passes 293/293 against the CPU. |
| 02 argmax tie-break (CUDA) | Not needed. Metal `ARGMAX` passes 12/12. |
| 03 MoE cache-fill streaming (CUDA) | Does not apply: no expert cache. |
| 04 shortcut MoE overlap | Does not apply: it hides PCIe transfers that do not happen here. |
| 05 `GATED_DELTA_PRODUCT` op | Applied. It adds the op and its CPU reference. |
| 06 compact rollback snapshots | Applied. MTP rollback needs it: the padded graph clamps `n_rs_seq` to 0. |
| 07 vLLM SM12x | Does not apply. |
| **08 Metal GDP kernel** | **New.** Without it, the GDP op from 05 falls back to the CPU in all 32 mixers. |

The fork-only knobs (`LLAMA_MOE_CACHE_*`, `LLAMA_DRAFT_GPU_ARGMAX`, `LLAMA_MMVQ_MXFP4_REUSE`) are CUDA-only. The launcher unsets them.

## Requirements

- Apple Silicon Mac. About 56 GiB of GPU working set: 49.72 GiB target, 1.80 GiB draft and about 4 GiB of KV cache and buffers at 16K context. By default macOS lets the GPU wire about 3/4 of RAM. That is enough on 96 GB and 128 GB machines. On 64 GB it is not, and the launcher prints the `sudo sysctl iogpu.wired_limit_mb=...` command that raises the limit until reboot.
- Xcode with the Metal toolchain (`xcrun -f metal` must succeed).
- `git` and `zsh`, which macOS includes.
- [`uv`](https://docs.astral.sh/uv/). The build runs cmake 4.5.1 through `uvx` when cmake is not on `PATH`, so you need no global install.
- About 52 GiB of disk for the weights and 2 GiB for the build.

Tested on an M4 Max (40-core GPU, 128 GB) with macOS 27.3.

## Build

```zsh
make metal-build   # scripts/macos/build_llamacpp_metal.zsh
make metal-test    # scripts/macos/test_metal_ops.zsh
```

The build script fetches llama.cpp at `9f7ebbc` into `build/llama.cpp` with a shallow fetch. It applies 05, 06 and 08 as local commits on the branch `chonk-metal`, then builds `llama-server`, `llama-bench`, `llama-cli` and `test-backend-ops` with Metal and the embedded kernel library. The first build takes about a minute on an M4 Max. A rerun skips any patch whose SHA-256 is already recorded in the checkout. `--dry-run` prints every step and writes nothing.

`metal-test` runs `test-backend-ops` against the CPU on `MTL0` for every op on the decode path. It fails when a suite collects zero cases, because an unsupported op reports zero cases rather than a failure.

| Suite | Cases |
| --- | ---: |
| `GATED_DELTA_PRODUCT` | 35/35 |
| `GATED_DELTA_NET` | 89/89 |
| `LIGHTNING_INDEXER` | 293/293 |
| `TOP_K_MASK` | 38/38 |
| `SSM_CONV` | 75/75 |
| `ARGMAX` | 12/12 |
| `MUL_MAT_ID` (MXFP4) | 111/111 |

## Weights

```zsh
uvx --from huggingface_hub hf download V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF \
    NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf \
    --local-dir ~/models/nemochonk-nano
```

To use another folder, set `CHONK_MODEL_DIR`, or pass `--model` and `--draft` to the launcher.

## Run

```zsh
make run     # llama-server on 127.0.0.1:8080
make smoke   # start, one cold and one warm greedy request (seed 35028), print tok/s and draft acceptance, stop
```

`scripts/macos/run_nemochonk_metal.zsh --help` lists the options: `--no-draft`, `--gdp3 compact|native|padded`, `--ctx`, `--port`, `--jinja`, `--dry-run`.

`--gdp3 padded` runs the upstream padded delta-net graph. Use it as the correctness reference when comparing outputs. In padded mode, llama.cpp clamps recurrent rollback to 0.

## Measured so far

Operator benchmarks on the M4 Max (`test-backend-ops perf -o GATED_DELTA_PRODUCT -b MTL0`, NemoChonk shape: 24 heads, S_k=128, S_v=64, R=3, compact state):

| Case | us/run |
| --- | ---: |
| F32, 1 token (decode) | 6.84 |
| F32, 4 tokens | 13.06 |
| F32, 512 tokens | 1480.87 |
| BF16, 512 tokens | 1195.75 |

End to end, `make bench` measured about 50 tok/s greedy decode without a draft and 62 tok/s with the MTP-2 draft. The comparison with the 3090 is in the README under Apple Silicon results, and the receipt is `docs/receipts/m4max_metal_receipt.json`.

## Benchmarking

`make bench` runs `scripts/macos/bench_nemochonk_metal.py`. It hashes the GGUFs and runs a `llama-bench` pp512/tg128 baseline. Then it starts a fresh server for each configuration (padded, compact, compact with MTP-2) and sends the 3090's short prompt three times and a 4,096-token prompt three times. It writes the receipt after each configuration. It takes about 6 minutes on an M4 Max.

Check `throttle_suspect` in the receipt before publishing. It is true when a configuration without a draft decodes below 80% of the `llama-bench` tg128 rate. The first run on this machine started right after the 52 GiB download, and it decoded at 25 tok/s against 50 tok/s for every later run. Run on AC power, let the machine settle after downloading the weights, and rerun if the flag is set. `--configs`, `--skip-pp4096`, `--skip-llama-bench` and `--out` help with quick checks that should not overwrite the published receipt.

## Known limits

- The kernel walks tokens one at a time, so prefill cost grows linearly with prompt length. It is about 1.5 ms per mixer for 512 tokens. A chunked kernel would help long prompts.
- The weights are MXFP4 and Q8_0, and both run through existing Metal kernels. None of the patches here touches them.
