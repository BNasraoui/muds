# Adaptive dispatch on the 8 GiB GTX 1070

Same [machine and Q3_K_M model](../moe-v1/), [CPU-local execution
reference and fixed profile](../moe-split-v1/). This client uses Blood
0.0.19 for host policy, C++ for graph integration, and Micro CUDA plus
the pinned llama.cpp b8057 backends for inference. This tests the
scheduling decisions, not the independent speed of the Blood language.
Implementation: `49c4274`. This experiment is opt-in.
See the [phase profile](profile/) for where time goes during generation.

## Transfer result

On the [six new prompts](../../results/moe_adaptive_cases.json), the
grouped scheduler with prefetch reached **23.22 visible tokens/s**,
up **8.98%** from the matched split-prefill control. Each pass had
310 prompt tokens, 305 visible tokens and six end tokens. All six
passes matched the independent [local reference](reference.jsonl)
on every token ID, text and stop. The reference is the same Q3_K_M
checkpoint using CPU-local host operations; automatic host offload is
a different numerical path. These are not comparisons to other models
or precision levels.

| Decode policy | Prompt s | Decode s | Wall s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| A: host banks on CPU | 7.62 | 20.99 | 28.63 | 21.31 |
| B: grouped, fixed weights | 7.46 | 19.65 | 27.12 | 22.49 |
| C: grouped, prompt predictions | 7.53 | 18.72 | 26.27 | 23.22 |

Times are totals over **two** passes (610 visible tokens per policy).
One [resident session](transfer.jsonl), order A B C C B A, with
fresh prompts, no answer or prefix reuse and no cross-request batching.
The full session produced 1,830 visible tokens in 82.03 s; including
20.21 s startup, **17.90 tok/s** for the mixed session. Startup isn't
counted separately for each policy. All three had the same VRAM
reservation. The six prompts were frozen before the screen; they
are a small pilot, not a general performance guarantee.

* B gained 5.55% over A. C gained another 3.25% over B, including
  prefetch transfers. Both comparisons improved mean elapsed time on
  all six tasks. C beat A by 10.2% in forward order and 7.8% in reverse.
* The fixed set covered 24,424 of 126,880 eligible expert choices
  during decode (19.25%). Prefetch added 19,374 uses of predicted
  pairs, raising coverage to 34.52%. This counts uses, not unique
  weights. There were 1,248 pair uploads over 12 requests, 1,638 MiB
  in total. The improvement came despite *more* launches: 14,814
  versus 12,404 with fixed weights.
* The reference gave 84 cups and the correct final reservations. Its
  Python `first_gap` passed sandbox checks for empty input, duplicates,
  negative and large integers, and a reversed consecutive range.
  Exact matching preserves errors too: the swing explanation is
  misleading about how the rider moves their center of mass.

## Decisions per token

The model picks eight experts in each layer. For the first 26 layers,
the scheduler knows which gate/up matrices are in VRAM. The CPU tests
the eight positions against a minimum count. For qualifying groups the
client launches one GPU kernel containing both gate and up jobs. It
quantizes the activation once per worker for both projections. Other
jobs stay on the CPU. The results go back into their original router
positions. All eight experts contribute. The next layer still requires
the current layer's output.

There are 14 fixed pairs per host layer. When prefetch is on, the
scheduler also ranks nonresident experts by frequency in that layer's
first prompt chunk, breaking ties by expert ID. It takes up to four
seen at least three times. Copies use pinned staging and a separate
CUDA stream. A fence before decode charges any outstanding transfer
to prompt processing. Predicted slots are used only for decode and
have no validity across requests. This reserves an extra 136.5 MiB;
the client reported 242.375 MiB free at ready in the screen. A full
refresh moves 136.5 MiB per request. The strategy avoids streaming
weights on each individual token.

## Development screen

One pass per setting over the [original six requests](../../results/moe_cases.json)
in the order below. [External records](screen.jsonl) include 175 visible
tokens per pass. The control uses split prefill and ordinary host-bank
decode. Launches count only grouped Micro gate/up kernels during decode,
averaged across 174 subsequent steps. All outputs matched the [local
reference](../moe-split-v1/dev-local.jsonl), including the capped answer.

| Minimum | Prefetch | Launches/step | Visible tok/s |
| ---: | :---: | ---: | ---: |
| Off | No | 0 | 19.68 |
| 1 | No | 21.22 | 20.64 |
| 2 | No | 13.14 | 20.50 |
| 3 | No | 6.20 | 20.44 |
| 1 | Yes | 24.59 | 21.13 |
| 2 | Yes | 21.22 | 20.92 |
| 3 | Yes | 15.39 | 20.80 |

Threshold one won the prefetch screen. It served 13,016 of 36,192
eligible decode choices on CUDA (35.96%), including 5,502 uses of
prefetched experts. Without prefetch it served 7,514 (20.76%).
The screen is for selection, not an independent speed estimate.
The separate [threshold-two audit](audit.jsonl) recomputed 130,351,104
projection values on the CPU with no bit mismatches.

## Timing and replay

Each timed session starts a new process and waits for its ready header.
The client clocks continuously from there through the last response.
Each `interval_ns` includes the gap since the previous response,
including any host bookkeeping; the last includes the final loop tail.
Their sum must equal `wall_ns`. Rates charge prompt processing, weight
copies, inference, synchronization, rendering and IPC. End tokens
do not count as visible. Model loading is charged separately to the
whole session, never amortized selectively across policies.

From the Micro root, [generate new runs](../../results/moe.md) or
replay the saved data without a GPU:

```sh
python3 results/moe_dispatch.py check evidence/moe-dispatch-v1 audit
python3 results/moe_dispatch.py check evidence/moe-dispatch-v1 transfer
python3 results/moe_dispatch.py check evidence/moe-dispatch-v1 confirm
```

Transfer and confirmation both replay the development screen first.
Pass `--verify` and the pinned tokenizer path for independent prompt
length and output decoding checks. The [runtime manifest](runtime.sha256)
identifies the executable and policy; the [original manifest](../moe-v1/runtime.sha256)
identifies the model, tokenizer and backend libraries. Recomputing
the projection comparisons requires the GPU.

The [winning-policy confirmation](confirm.jsonl) covered the six
transfer prompts and six boundary inputs of 31, 32, 128, 129, 135 and
136 tokens. All 384,663,552 checked projection values matched AVX2
recomputation bitwise. All 323 generated IDs, 12 responses and stops
matched the local references. Independent tokenizer verification passed
for the saved audit, screen, transfer and confirmation runs. The
confirmation's extra work is excluded from the timings above.
