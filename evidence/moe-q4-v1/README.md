# CPU Q4_K row sharing on the i7-7700K and GTX 1070

Micro `bac6ed3`, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, split 26.
Use [dense 1](../moe-dense-v1/), gate 2, tail 2, GPU greedy, overlapped
down transfers, one-hit dispatch and four-way Q3 unpacking throughout.
The [AVX2 kernel](../../results/moe_q4.h) processes one, two or four
independent activations for the same Q4_K down matrix. It shares
unpacking but keeps each position's own sums and FP32 corrections.
The first three layers use Q5_K and the original CPU path.

The [standalone differential test](../../results/test_moe_q4.cpp)
matched 172,032 outputs against the installed CPU dot, including
unaligned weights and zero activations. The [development audit](verify.jsonl)
matched 428,875,776 projection values bitwise and 180 greedy IDs.

## Development

[Order](screen.jsonl): 0, 1, 2, 4, 4, 2, 1, 0 with six requests per
pass and fresh KV. Each policy delivered 350 visible tokens. There
were 60,296 CPU Q4_K prompt jobs and 51,804 decode jobs per policy.

| Mode | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0, stock | 4.959 | 8.928 | 13.903 | 25.17 |
| 1, single | 4.794 | 8.830 | 13.640 | 25.66 |
| 2, pairs | 4.623 | 8.833 | 13.471 | 25.98 |
| 4, quads | 4.627 | 8.803 | 13.447 | 26.03 |

Mode 4 won on external time. Its prompt groups comprised 9,908 single
jobs, 15,948 jobs in pairs and 34,440 in quads. This means 26,492
logical matrix unpacks instead of 60,296. This count is not a
measurement of memory-bus traffic.

## Transfer: promote mode 4

On [six fresh requests](../../results/moe_q4_cases.json), [the paired
run](transfer.jsonl) counted 882 visible tokens per arm, fresh KV for
every request, excluding EOS and including all intervals after ready.

| Mode | Prompt s | Decode ms/step | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 6.014 | 25.230 | 28.283 | 31.1850 |
| 4 | 5.658 | 25.004 | 27.727 | 31.8098 |

Throughput rose **2.00%** with wins in both orders (14.161 → 13.920 s
and 14.122 → 13.807 s) and on all six tasks on average. Prompt time
accounted for 356 of the 555 ms saved. The mixed session including
20.862 s startup delivered 22.95 visible tok/s. Free VRAM was
104.375 MiB at ready. Mode 4 would need 10.233 ms/step at unchanged
non-decode costs to reach 60 visible tok/s here.

All 1,788 timed IDs, 24 texts and stops matched [local](reference.jsonl).
The orchard answer was correct and `first_single` passed five sandbox
checks. Both policies retained the reference's wrong bus times: the
correct departure and arrival are 15:37 and 16:12. The [audit](audit.jsonl)
included the six boundary cases and matched 1,311,141,888 projection
values bitwise and 459 greedy IDs. Independent tokenizer replay and
a launch using the [saved recommendation](tuned.json) passed.

## Replay

```sh
python3 results/moe_q4.py check evidence/moe-q4-v1
python3 results/moe_budget.py evidence/moe-q4-v1
```
