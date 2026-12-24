# Pinned handoff between attention and host experts

Micro `75ea656`, GTX 1070, i7-7700K, Qwen3-30B-A3B-Instruct-2507
Q3_K_M. Keep the [CPU reduction policy](../moe-merge-v1/). Instead
of asking for each input after the scheduler waits, enqueue transfers
of 2,048 activation values, eight indices and eight normalized weights
immediately after the CUDA router. The CPU reads the pinned staging
area after the existing wait and returns the 2,048-element weighted
sum asynchronously on the stream that consumes it.

## Development

The [screen](screen.jsonl) used six requests per pass in order
0, 1, 2, 2, 1, 0, 350 visible tokens per arm. The [mode 2 audit](verify.jsonl)
matched 43,620,096 transferred values, 21,725,184 merged outputs and
428,875,776 projection results bitwise, and all 180 greedy IDs.

| Pinned handoff | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0, none | 4.409 | 8.667 | 13.092 | 26.73 |
| 1, decode only | 4.349 | 8.489 | 12.855 | 27.23 |
| 2, prompt and decode | 4.337 | 8.571 | 12.923 | 27.08 |

Freeze mode 1. This mode does not accelerate prompt processing.

## Transfer: promote mode 1

[Six fresh prompts](../../results/moe_bridge_cases.json), policy
order 0, 1, 1, 0, resident model, fresh KV. [Intervals](transfer.jsonl)
include prompt processing, decode, synchronization, rendering, IPC
and request gaps. Exclude EOS from visible tokens.

| Mode | Prompt s | Decode ms/step | External s | Visible tokens | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.639 | 24.709 | 32.934 | 1,106 | 33.5819 |
| 1 | 5.533 | 24.246 | 32.318 | 1,106 | 34.2225 |

Throughput increased **1.91%**. Both orders improved (16.536 → 16.140 s,
16.398 → 16.178 s), as did each request on average. Decode accounted for
511 of the 616 ms saved. Including the 20.984 s load, the mixed session
delivered 25.65 visible tok/s. The 60 tok/s target would require
11.669 ms per step with non-decode costs held fixed.

All 2,232 timed IDs, 24 texts and 24 stop decisions (20 EOS, four caps)
matched [local](reference.jsonl). The peach count and sorted agenda
were correct. `chunks` passed five sandbox checks. The choir message
hit its length cap. The [independent audit](audit.jsonl) included six
extra microbatch boundaries, matching 59,656,896 transferred values,
78,114,816 merged values and 1,487,618,048 projection outputs bitwise,
as well as 570 greedy IDs. Independent tokenizer replay and launch of
the [selected policy](tuned.json) passed.

```sh
python3 results/moe_bridge.py check evidence/moe-bridge-v1
python3 results/moe_budget.py evidence/moe-bridge-v1
```
