# Fewer CPU misses did not shorten the request

Micro `5b55dcc`, GTX 1070, i7-7700K, Qwen3-30B-A3B-Instruct-2507
Q3_K_M. Starting with the [pinned handoff](../moe-bridge-v1/),
let Blood admit new experts into vacant GPU slots after observing
a full decode step. Keep the capacity of 18 gate/up pairs and six
downs per host layer, including four pairs and three downs loaded
from the first prompt chunk. The two elastic modes also use these
prompt predictions during prefill and can upload up to eight pairs
and five downs per decode step. All slots reset between requests.

Separate processes in development order 0, 1, 2, 2, 1, 0. Each
pass starts with a newly loaded model, then measures six fresh
requests externally including prompt work, synchronization, IPC and
request gaps. 350 visible tokens and 348 decode steps per arm.

| Fixed pairs/downs | Decode pair projections on GPU | Downs on GPU | Pair/down updates | Prompt s | Decode s | Wall s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14/3 control | 52,064 | 13,098 | 0/0 | 4.714 | 8.511 | 13.243 | 26.43 |
| 8/1 mode 1 | 70,608 | 21,124 | 2,084/1,214 | 4.707 | 8.591 | 13.315 | 26.29 |
| 4/0 mode 2 | 69,560 | 21,614 | 2,336/1,320 | 4.951 | 8.887 | 13.856 | 25.26 |

All 1,080 timed IDs and 36 answers and stops matched the local
reference, with independent tokenizer replay. The [mode 2 audit](verify.jsonl)
matched 304,152,576 hybrid projection values against AVX2. Neither
variant won either order. Keep the control and skip held-out transfer.

Mode 1 reduced logical host projection reads from 332–335 to
276–279 MB per decode step. In separate [control](time0.jsonl)
and [mode 1](time1.jsonl) timelines, the 26 hybrid expert graphs
dropped from 10.673 to 9.737 ms/step. But the GPU tail running
alongside the uploads rose from 8.802 to 10.007 ms/step. Joining
the worker took under 0.004 ms/step on average.

The extra [CUDA probe](profile/) measures the control separately;
instrumentation changes timing. Every 16th decode step, sampled
GPU tail events averaged 2.103 ms for gate/up, 1.776 ms for the
vocabulary projection, 1.127 ms for query/key and 1.031 ms for down
across the 22 GPU-resident layers.

```sh
python3 results/moe_elastic.py check evidence/moe-elastic-v1
```
