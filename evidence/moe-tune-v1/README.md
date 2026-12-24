# Split 30B execution autotuner

Qwen3-30B-A3B-Instruct-2507 Q3_K_M, GTX 1070, i7-7700K,
26 host expert banks. The [hardware record](hardware.json) includes
the CPU order allowed by the OS, memory at startup, device, driver and
runtime hashes. The split server uses the existing Blood dispatch and
prefetch policy, prompt-local CUDA slots and stock learned routing.
No drafting. The independent [local reference](reference.jsonl) ran
before the search, using `out/moe-local-b0d3c6e` (SHA-256
`086145906b413495579234874c64ed13bedfdb0b9691d70d53713d86eff45ad6`).

## Where time goes

The [instrumented run](profile.jsonl) matched the six development
answers. The 174 single-token steps each traversed 26 intercepted
expert graphs. Wall-clock intervals partition the prediction calls,
without extra GPU fences. They are not GPU kernel timings.

| Decode phase | ms/step | Share |
| --- | ---: | ---: |
| Start to first host expert | 0.302 | 1.03% |
| Between expert graphs | 6.015 | 20.59% |
| Host expert graphs including parallel CUDA | 11.091 | 37.97% |
| Last expert graph to decode return | 11.419 | 39.09% |
| Greedy sampling | 0.386 | 1.32% |

Gaps include attention, routing, transfers and synchronization. The
last phase includes 22 GPU layers and logits. Eliminating all of either
phase is not a realistic overhead estimate. The 104.375 MiB of VRAM
free at ready constrains further cache expansion.

## Protocol

The baseline is four workers, unpinned, CPU mode 4, 16-row tiles,
no lead discount, minimum one hit and overlapped down transfers.
The [search](search.jsonl) measures translation, ordering and Python
from the original [development set](../../results/moe_cases.json).
The hardware order places CPUs 0–3 before siblings 4–7. See the
[algorithm and launch commands](../../results/moe.md#hardware-autotuning).
The selection metric sums external intervals, including gaps, prompt
work, inference, transfers, waits, rendering and IPC. Only visible
tokens count. Load-inclusive rates charge startup once per session.
No per-model-load rate is inferred for individual policies in a mixed
session. Instrumentation and bitwise audits are separate runs.

The [transfer set](../../results/moe_tune_cases.json) is independent of
the search. The reference gives 45 kg for `freight`, the correct four
temperatures in `weather`, and `gaps` passed empty, singleton, duplicate
and mixed-sign input checks. Equivalence here means matching reference
outputs for these cases, not a general quality claim.

## Development search

All 96 responses across 14 distinct configurations matched the local
reference. Totals below sum two passes of the three development prompts
per policy. Each step remeasures its incumbent; compare within rows.

| Step | Incumbent s | Alternatives (seconds) |
| --- | ---: | --- |
| Team | 5.973 | 3 workers 6.500; 4 pinned 6.942; 8 workers 9.859; 8 pinned 7.342 |
| CPU rows | 5.785 | 8-row tile 5.862; 32-row tile 5.853; lead discounts 5.864 and 5.938 |
| Execution | 5.863 | Pairs 5.850; minimum 2 hits 5.796; serial down 6.198; fixed down 5.947; CPU down tiles 6.224 |

Team times were noisy: eight unpinned workers took 6.997 s in one
direction and 2.861 s in the other. This measures team transitions
as well as inference; it does not establish steady-state scaling with
thread count. The first two steps kept the incumbent. The final step
selected minimum two, reducing total time by 1.16%. The other settings
were frozen at four unpinned workers, 16-row tiles, no lead discount,
four-way unpack reuse and overlapped down transfers. The entire search
served 1,952 visible tokens in 101.796 s plus 20.987 s startup.

## Held-out decision: keep the control

Source `a4409c3`. Each of the six [new prompts](../../results/moe_tune_cases.json)
ran twice per policy in the same process. [External timing](transfer.jsonl):

| Minimum resident experts | Prompt s | Decode s | Total s | Visible tokens | Visible tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.801 | 16.228 | 23.046 | 556 | 24.13 |
| 2 | 6.740 | 16.205 | 22.963 | 556 | 24.21 |

The first pair was 11.631 → 11.551 s; the reverse pair was
11.415 → 11.412 s (control → candidate). Minimum two was quicker
on three of six tasks. It removed 1,742 grouped CUDA launches
(13,688 → 11,946) while moving 3,484 gate/up jobs to CPU. The
throughput difference was only 0.36%, below the promotion threshold.
About 61 of the 83 ms saved were in prompt processing, even though
the setting changes only single-token decode. This is insufficient
evidence for a speedup. The mixed session including 24.090 s of load
time delivered 1,112 visible tokens at 15.86 tok/s.

All 24 timed responses matched the local reference, totaling 1,136
IDs including EOS. The [audit](audit.jsonl) added six microbatch
boundary cases to the six new prompts. It matched 900,530,176
projection values bitwise and all 296 IDs, 12 texts and 12 stops.
Independent tokenizer replay passed. The [saved recommendation](tuned.json)
therefore uses the original single-hit policy and records zero gain.

## Replay

```sh
python3 results/moe_tune.py check evidence/moe-tune-v1
```

Append `--verify` and the pinned tokenizer path for independent prompt
length and output decoding checks. The replay reconstructs the adaptive
schedule and final policy from saved intervals and outputs.
