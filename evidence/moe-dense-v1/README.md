# Dense projections on Pascal

Micro `e5db37f`, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, GTX 1070.
Keep [gate 2, tail 2, GPU greedy](../moe-tail-v1/) and the four-worker
split-26 CPU policy. Use fresh KV and all eight routed experts. The
only change is the single-token CUDA matrix-vector implementation.

## Development

Each [screen](screen.jsonl) row covers two passes of the six development
requests, 350 visible tokens. Mode 1 replaces 96 Q3_K query/key launches
per step. Mode 2 also replaces 46 Q4_K values and 48 output projections,
including residual addition where applicable. The two Q5_K values run
on b8057. Mode 3 adds the 151,936-row Q6_K vocabulary head.

| Mode | ms/decode step | External s | Visible tok/s |
| --- | ---: | ---: | ---: |
| 0, control | 26.492 | 14.309 | 24.46 |
| 1, Q3_K | 25.490 | 13.793 | 25.37 |
| 2, + Q4_K | 25.737 | 13.886 | 25.21 |
| 3, + Q6_K | 26.042 | 14.062 | 24.89 |

The first Q6_K attempt [failed](separate-rounding.log.gz) on the
first vocabulary projection: `0x1.918be2p+2` vs `0x1.918be4p+2`.
The pinned implementation contracts the multiplication into the
block accumulator. Using explicit fused multiply-add in the [Micro
kernel](../../results/moe_gate.cu) restored all 86,125,824 dense
results across 33,234 launches in the [mode 3 audit](verify.jsonl).
The screen selected mode 1 before transfer.

## Transfer: promote mode 1

The [six held-out prompts](../../results/moe_dense_cases.json) ran
in policy order 0, 1, 1, 0 in one resident process. [External time](transfer.jsonl)
includes the prompt, inference, synchronization, rendering, IPC and
request gaps. Exclude EOS from the numerator.

| Mode | Prompt s | Decode ms/step | External s | Visible tokens | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.501 | 26.133 | 26.327 | 758 | 28.7915 |
| 1 | 6.321 | 25.305 | 25.519 | 758 | 29.7036 |

**3.17% higher throughput**, 13.267 → 12.744 s and 13.060 → 12.774 s.
Every task improved on average. The prompt component varies independently
of this change. Including 22.277 s startup, the mixed run delivered
20.45 visible tok/s. At ready 104.375 MiB remained free.

All 1,540 timed IDs, 24 texts and 24 stops matched [local](reference.jsonl).
The parcel total and sorted temperatures were correct and `pairs` passed
five sandbox checks. The separate [audit](audit.jsonl) included six
microbatch boundary inputs, matching 397 greedy IDs and 1,231,663,104
projection values bitwise, including 85,155,840 query/key results.
Independent tokenizer replay and [policy](tuned.json) launch passed.

## Budget

At 60 visible tok/s the 758 tokens must take at most 12.633 s total.
Holding non-decode time fixed leaves 8.306 ms per step versus the
observed 25.305 ms. With 325–329 MB of logical CPU expert reads per
step at this placement, even allocating that entire budget to those
reads would require at least 39.17 GB/s. These are job counts, not
physical memory counters. They motivate changing data reuse or
placement alongside improving prompt processing.

```sh
python3 results/moe_dense.py check evidence/moe-dense-v1
python3 results/moe_budget.py evidence/moe-dense-v1
```
