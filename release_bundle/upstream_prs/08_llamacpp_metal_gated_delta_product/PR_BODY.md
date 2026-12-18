## Overview

Add a Metal kernel for `GGML_OP_GATED_DELTA_PRODUCT` (NemoChonk GDP, see 05). Without it the scheduler runs the op on the CPU for each of the 32 mixers, which splits the graph at every layer. With it the compact GDP path (`LLAMA_NEMOCHONK_GDP3=compact`) and its rollback snapshots (06) run fully on the GPU on Apple Silicon.

- One simdgroup per value column and four columns per threadgroup. Lane `l` holds the `S_k/32` state values of rows `l + 32*j`. Every dot product is a lane-local partial sum and one `simd_sum`. No threadgroup memory, no barriers. The state is read once and written once.
- `S_k` in {32, 64, 128}. F32 q/k/v, and BF16 on devices with `bfloat`. `v` keeps its separate update and token strides, and the state may be a strided view of a square row.
- Writes the last `n_slots` per-token snapshots, newest first (06). Clamps `n_slots` to 1 when the op param is absent, so the patch also works on 05 alone.

## Additional information

<details>
<summary>Apple M4 Max operator tests on 9f7ebbc + 05 + 06</summary>

```sh
test-backend-ops test -o GATED_DELTA_PRODUCT -b MTL0
```

| Build | Cases passed |
| --- | ---: |
| 9f7ebbc + 05 + 06, Metal kernel absent | 0 (op not supported) |
| 9f7ebbc + 05 + 06 + this patch | 35/35 |

`GATED_DELTA_NET` stays at 89/89 on `MTL0`.

| Perf case (24 heads, S_k=128, S_v=64, R=3, compact state) | us/run |
| --- | ---: |
| F32, 1 token | 6.84 |
| F32, 4 tokens | 13.06 |
| F32, 512 tokens | 1480.87 |
| BF16, 512 tokens | 1195.75 |

These tests used synthetic inputs.

</details>

## Requirements

- [ ] I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- [ ] I checked the diff for unrelated changes and consistency with the surrounding code.
- AI usage disclosure: YES. AI helped implement the Metal kernel and draft this description.
