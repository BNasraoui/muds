# Single-ID GPU readback on Pascal

Qwen3-30B-A3B-Instruct-2507, Q3_K_M, i7-7700K, GTX 1070. The
[one-hit policy](../moe-tune-v1/) is the control: four unpinned workers,
16-row tiles, CPU Q3 mode 4, prompt prefetch and overlapped down transfers.
The only request switch under test is `gpu_greedy`. No drafting, KV
reuse or cross-request batching. All rates count visible answer tokens
over external wall time including prompt processing, rendering, IPC
and gaps. Shared load time is reported for the mixed session.

## Decision: promote GPU selection for this build

The [development screen](screen.jsonl) matched the six existing prompts
in both orders, 22.32 → 23.36 visible tokens/s. The larger development
difference included 400 ms of prompt time, so use the separate
[transfer trial](transfer.jsonl) for the result. The six [fresh
prompts](../../results/moe_cuda_cases.json) had 36–78 input tokens.
Each ran twice per policy, CPU → GPU then GPU → CPU in one process.

| Selection | Prompt s | Decode s | External s | Visible tokens | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 6.426 | 21.562 | 28.010 | 734 | 26.2054 |
| CUDA | 6.315 | 20.996 | 27.328 | 734 | 26.8591 |

Throughput increased **2.49%** on this set. Per-pass control → GPU
times were 14.107 → 13.663 s and 13.902 → 13.665 s. All six tasks
were quicker on average. The whole session including 21.280 s startup
served 1,468 visible tokens at 19.16 tokens/s. Free VRAM at ready
was 104.375 MiB. These are short requests; no long-context or
cross-model speedup is inferred.

All 1,492 IDs, 24 texts and 24 stops matched the [local
reference](reference.jsonl). It was recorded before rebuilding the
server, with the local binary listed in the [previous
manifest](../moe-tune-v1/runtime.sha256). The reference gave 550 L
for `reservoir`, the correct three sorted room capacities, and a
`runs` implementation passing empty, singleton, nonadjacent repeat
and string cases. These are smoke checks, not a general quality score.

The separate [audit](audit.jsonl) includes the six new requests and
six boundary cases (31, 32, 128, 129, 135 and 136 prompt tokens).
It matched all 385 CUDA IDs against CPU selection from the same logits,
including 12 stops, and 951,222,272 intercepted projection outputs
bitwise. The differential test also checked 144 reductions including
ties across blocks, NaNs and negative infinity. The [profile](tuned.json)
is for the rebuilt [device and runtime](device.json).

## What the readback was waiting for

The diagnostic probe followed 174 decode steps on the six development
prompts. The pinned CUDA backend disables graph capture on this GPU.
The [original trace](trace.log.gz) used the `119f81f` binary. The
[reduced trace](reduced.log.gz) and both arms of the paired comparisons
used the `2423140` build. The underlying shared libraries are identical.

| Per single-token step | CPU selection | GPU selection |
| --- | ---: | ---: |
| Tail launches | 581 | 583 |
| Tail device → host bytes | 607,744 | 4 |
| Host time in tail device → host API, ms | 10.362 | 0.003 |
| Host time in tail stream waits, ms | 0.029 | 10.179 |
| Whole tail, ms | 11.438 | 11.227 |
| Subsequent sampling, ms | 0.383 | 0.001 |

The old pageable readback waited for the output projection and other
queued GPU work. Most of that time moved to an explicit producer
stream wait. Treating the old copy call as 10 ms of removable PCIe
overhead would overstate the opportunity. The new CUDA reduction
uses existing projection scratch, retains the first ID on equal
FP32 logits, and retrieves one integer via pinned memory. The table
uses client timeline markers for whole tail and sampling; the API
rows are nested, not additive. The original probe's GPU-mode sample
bucket also includes teardown waits, so it is excluded.

Between host expert graphs the original probe counted 550 launches,
175 stream synchronizations (4.415 ms including GPU work), 25 host
uploads totaling 1,638,400 bytes and 50 downloads totaling 205,600
bytes per step. Inside the hybrid expert graphs, about 46 stream
synchronizations cost only 0.127 ms per step in aggregate.

## GPU kernel samples

The [event probe](kernels.log.gz) sampled every sixteenth reduced
decode tail, 10 tails × 583 launches. It records event pairs on the
launching stream and aggregates by symbol and grid. The time below
includes instrumentation overhead and is useful for ranking, not
as a substitute for uninstrumented latency.

| `mul_mat_vec_q` type and grid | Launches/tail | ms/tail |
| --- | ---: | ---: |
| Q3_K 768 × 8, expert gate/up | 22 | 3.261 |
| Q4_K 2048 × 8, expert down | 22 | 1.967 |
| Q6_K 151936 × 1, vocabulary projection | 1 | 1.774 |
| Other Q3_K | 44 | 1.477 |
| Other Q4_K | 44 | 0.942 |
| All other kernels | 450 | 2.396 |

Quantized matrix-vector kernels accounted for 9.421 of 11.816 ms
(79.7%) of summed event intervals. The two new reduction kernels
together averaged 0.016 ms. The largest remaining target here is the
GPU-resident expert gate/up projection, distinct from Micro's
CPU-equivalent projection for the first 26 layers.

## Replay

```sh
python3 results/moe_cuda.py check evidence/moe-cuda-v1
```

See [build, independent tokenizer replay and launch](../../results/moe.md#cuda-greedy-selection-and-synchronization).
The replay checks the diagnostic traces, local greedy reference, actual
policy and expert counters, per-request external intervals, transfer
decision and CPU audit. Later repetitions on this set are regression
checks, not additional fresh prompts.
