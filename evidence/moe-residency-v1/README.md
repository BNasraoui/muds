# What can changing the expert cache save?

Micro `a34e10c`, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, GTX 1070.
This offline simulation covers only the first 26 expert banks. It uses
24 previously measured requests from the tail, dense, Q4 and merge
experiments, 1,731 decode steps total. It is not a throughput result.

The first attempt broke the GPU graph at top-k and changed nine
answers. That trace was discarded. Instead [observe](../../results/moe_route_trace.cpp)
the router IDs already copied to the host by the local client.
All 24 answers matched, including IDs, text and stops. For every
request, the reference simulation reproduced the two actual host
miss counts from the corresponding transfer run.

The [simulator](../../results/moe_residency.py) fixes the most common
experts from the existing prompt profile. In each layer the remaining
slots initially take the most frequent nonresident experts selected
at least three times during this prompt. After charging the current
step, add six to each selected expert's score. Rank replacements by
score difference across layers and fill or replace up to the given
budget, including after the final step. Pairs and downs are simulated
separately. MB are decimal, including padding on uploaded pairs.

| Matrix | Mutable / slots | Update limit | Misses/step | Host MB/step | Upload MB/step | Prompt uploads/request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate/up | 4/18 | 0 | 130.70 | 176.66 | 0 | 104 |
| Gate/up | 4/18 | 5 | 119.40 | 161.39 | 4.28 | 104 |
| Gate/up | 10/18 | 5 | 98.71 | 133.42 | 6.19 | 260 |
| Gate/up | 18/18 | 5 | 86.15 | 116.44 | 6.71 | 468 |
| Gate/up | 18/18 | 10 | 82.08 | 110.94 | 11.28 | 468 |
| Down | 3/6 | 0 | 165.51 | 150.53 | 0 | 78 |
| Down | 3/6 | 4 | 155.29 | 141.29 | 1.97 | 78 |
| Down | 6/6 | 4 | 138.17 | 125.97 | 2.94 | 156 |
| Down | 6/6 | 8 | 136.78 | 124.71 | 4.11 | 156 |

Even knowing the entire answer's routing in advance would leave
67.87 pair and 130.46 down misses per step with one fixed placement
per request. This is a hindsight diagnostic, never used for inference.
The most aggressive causal trial brings logical host reads from
327.19 to 235.65 MB/step but increases initial uploads sharply. A
live test needs to measure staging, contention and synchronization.

```sh
python3 results/moe_residency.py evidence/moe-residency-v1/copy.routes.jsonl.gz
```
