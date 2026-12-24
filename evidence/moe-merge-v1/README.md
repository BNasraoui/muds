# Return one vector instead of eight to CUDA

Micro `b5dfdae`, GTX 1070, i7-7700K, Qwen3-30B-A3B-Instruct-2507
Q3_K_M, split 26. Retain [four-way down sharing](../moe-q4-v1/) and
all eight learned expert choices. The scheduler ordinarily transfers
eight 2,048-element FP32 vectors to CUDA per host layer and position.
The [AVX2 reduction](../../results/moe_merge.h) fetches the eight
normalized weights, multiplies each result separately, sums in router
order, and uploads one vector instead. The residual stays on CUDA.

The [standalone test](../../results/test_moe_merge.cpp) compared
344,064 sums with separately rounded scalar operations. The [development
audit](verify.jsonl) compared all 21,725,184 merged values directly
with the CUDA graph on the same down outputs and routing weights.

## Development

The [paired screen](screen.jsonl) ran in order 0, 1, 2, 2, 1, 0
on six development prompts, 350 visible tokens per arm.

| Mode | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0, CUDA reduction | 4.799 | 8.853 | 13.668 | 25.61 |
| 1, CPU during decode | 4.636 | 8.699 | 13.351 | 26.21 |
| 2, CPU throughout | 4.418 | 8.669 | 13.102 | 26.71 |

Mode 2 was frozen for transfer. Its 21,216 reductions avoided 1,160 MiB
of host-to-device payload, at the cost of 32 bytes in the reverse
direction per reduction. Mode 1 does not target prompt performance.

## Transfer

The [fresh set](../../results/moe_merge_cases.json) ran twice per arm
in the same loaded process in order 0, 2, 2, 0. Count visible answer
tokens over [external intervals](transfer.jsonl) including prompt,
decode, rendering, IPC and gaps, resetting KV each request.

| Mode | Prompt s | Decode ms/step | External s | Visible tokens | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.974 | 25.303 | 31.597 | 1,014 | 32.0918 |
| 2 | 5.350 | 24.784 | 30.448 | 1,014 | 33.3027 |

Throughput rose **3.77%**. Both orders improved (16.012 → 15.231 s,
15.585 → 15.217 s) as did each task on average. The CPU performed
42,120 reductions, avoiding 2,303 MiB of uploads. All 2,048 timed IDs,
24 texts and stop decisions (20 EOS, four caps) matched [local](reference.jsonl).
The museum answer reached its cap before the final subtraction. The
library records were sorted correctly, and `moving_mean` passed five
sandbox checks.

Promote mode 2. The separate [audit](audit.jsonl) matched 74,919,936
merged values and 1,409,916,928 projection values bitwise, plus 524
greedy selections, including six microbatch-boundary requests.
Independent tokenizer replay and a saved-policy launch passed.
The mixed session including 22.967 s load delivered 23.86 visible
tok/s. At unchanged non-decode costs, reaching 60 on this set
requires 11.397 ms per step instead of the measured 24.784.

```sh
python3 results/moe_merge.py check evidence/moe-merge-v1
python3 results/moe_budget.py evidence/moe-merge-v1
```
