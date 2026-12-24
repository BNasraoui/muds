# Reject request-local CUDA graph replay

Micro `491bf48`, GTX 1070, Qwen3-30B-A3B-Instruct-2507 Q3_K_M,
[pinned decode handoff](../moe-bridge-v1/). The pinned backend turns
off its own graph capture on Pascal. This [separate client](../../results/moe_graph.cpp)
tries capturing the GPU segments between CPU expert calls. It discovers
the stream eagerly, checks the tensor layouts, captures on the second
matching call and launches again on subsequent matching steps. No
capture crosses a request boundary.

The [paired comparison](compare.jsonl) matched 35,774,400 individual
32-bit values against eager execution, including all logits, each
host-bound activation and the eight routing indices and weights for
each of 26 layers. It replayed 4,374 segments after 162 first launches
and 162 captures. Comparison buffers are diagnostic only.

The uninstrumented [screen](screen.jsonl) used development requests
in mode order 0, 1, 2, 2, 1, 0, 350 visible tokens per arm. Fresh KV,
including capture, graph destruction, prompt, answer and IPC time.

| Captured segments | Replays | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0, eager | 0 | 8.522 | 13.068 | 26.78 |
| 1, before host experts | 8,424 | 8.633 | 13.078 | 26.76 |
| 2, also GPU tail | 8,748 | 8.586 | 12.961 | 27.00 |

All IDs, texts and stops matched. Mode 2's 0.82% external-time
difference missed the 1% threshold, and both variants actually
spent more time in decode. Keep eager execution. The comparison
and screen also passed independent tokenizer replay.

```sh
python3 results/moe_graph.py check evidence/moe-graph-v1
```
