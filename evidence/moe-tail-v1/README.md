# GPU-resident down projections: GTX 1070

Micro `467f010`, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, split 26.
The [control](../moe-gate-v1/) uses the one-warp gate kernel, GPU
greedy selection, four CPU workers, Q3 mode 4, one-hit dispatch,
prefetch and down overlap. The [new kernels](../../results/moe_gate.cu)
only change the last 22 layers' Q4_K × Q8_1 down projections during
one-token decode. Both keep the original eight router IDs. Each row
has three blocks, each with 16 contributions. Add blocks 0 and 2,
then 1, then reduce by XOR distances 8, 4, 2 and 1. This reproduces
the pinned four-warp tree without a block-wide barrier.

## Development

The [differential run](verify.jsonl) checked all 125,435,904 GPU
down values against the original CUDA kernel on identical inputs.
The [timed screen](screen.jsonl) ran 0, 1, 2, 2, 1, 0. Each mode
produced 350 visible tokens across twelve fresh requests.

| Mode | Sampled down ms/step | External seconds | Visible tok/s |
| --- | ---: | ---: | ---: |
| 0, b8057 | 1.963 | 14.688 | 23.83 |
| 1, warp | 1.217 | 14.137 | 24.76 |
| 2, half-warp | 1.032 | 14.032 | 24.94 |

[CUDA event samples](kernels.log.gz) come from a separate run,
every sixteenth step. The provisional screen printer grouped token
counts by the unchanged gate setting, tripling the displayed rates.
The saved intervals and selection used separate policies. Replay
now groups tokens by the same policy blocks as the intervals.

## Held-out result: promote mode 2

The [six requests](../../results/moe_tail_cases.json) and independent
[local reference](reference.jsonl) were frozen before screening.
[Transfer](transfer.jsonl) ran 0, 2, 2, 0 in one loaded server with
fresh KV. Intervals include prompt processing, generation, rendering,
synchronization, IPC and gaps. No drafting or answer reuse.

| Mode | Prompt s | Decode s | External s | Visible tokens | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.995 | 22.044 | 28.055 | 814 | 29.0140 |
| 2 | 5.792 | 20.946 | 26.754 | 814 | 30.4249 |

Throughput increased **4.86%**. The comparisons were 13.984 → 13.391 s
and 14.071 → 13.364 s. Each task improved on average. Mean decode time
fell from 27.215 to 25.860 ms per step. Prompt time varies independently
of this decode-only change. The mixed session including 25.062 s startup
delivered 20.38 visible tok/s. At ready 104.375 MiB remained free.

All 1,644 IDs, 24 texts and stop decisions matched the local reference.
`craft` and `reminder` reached their caps. The `balanced` function
passed six sandbox checks. The reference's pantry values were 14, 15
and 31, but its total was 71 instead of 60. The optimized run preserved
that error. The [separate audit](audit.jsonl) adds six microbatch
boundaries, checking 423 greedy IDs and 1,159,393,280 projection values
bitwise, including 148,144,128 GPU down results. Independent tokenizer
replay and launch of the [saved policy](tuned.json) passed.

```sh
python3 results/moe_tail.py check evidence/moe-tail-v1
```

See [build and measurement](../../results/moe.md#gpu-resident-down-projections).
The 60 visible tok/s objective would require serving these 814 tokens
in 13.567 seconds or less, including prompt time.
