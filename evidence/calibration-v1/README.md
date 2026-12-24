# Calibrating the draft to greedy Qwen3-8B Q5_0

**Keep the original compact Z-Lab draft.** Adjusting its final normalization
improved predictions on the fitting prompts, but none of the three fits
improved first-choice accuracy or whole-request throughput on validation.
The 16 new test prompts remain unused. This experiment does not change the
[previous paired measurements](../proposer-v1/).

## Validation on the GTX 1070

One fresh run each in the order shown. All runs used the same proposer
server, fixed 16-position budget, full target vocabulary and 2K FP32 KV.
Only the draft's 4,096 final RMS weights varied. Each run processed 399
prompt tokens and matched the [independent greedy reference](validation/reference.jsonl)
on **1,466 generated IDs, all 12 texts and stops** (11 capped, one natural).
The pinned Qwen3 tokenizer also confirmed the prompt lengths, decoded
text and stops of all 48 responses.

| Draft | Passes | Guesses | Wall s | Visible tok/s | Including load |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](validation/proposer.jsonl) | 556 | 3,956 | 20.700 | 70.77 | 38.19 |
| [Penalty 128](validation/proposer-norm-128.jsonl) | 553 | 3,904 | 20.707 | 70.75 | 48.89 |
| [Penalty 32](validation/proposer-norm-32.jsonl) | 551 | 3,851 | 20.764 | 70.55 | 51.40 |
| [Penalty 8](validation/proposer-norm-8.jsonl) | 559 | 3,734 | 21.140 | 69.30 | 60.08 |

Each numerator is 1,465 visible tokens. The external wall clock charges
the entire request loop including prefill, all draft and verification
work, rejected guesses, synchronization, rendering, IPC and gaps. No
warm-up, prefix reuse or simultaneous requests. Load varied from 17.66 s
to 3.25 s, so startup rates are particularly sensitive to run order.
This is a development screen, not a controlled estimate of small speed
differences. Saving five passes at the original cost would save about
0.18 s. Reaching 80 tok/s here would require saving 2.39 s.

## What was fitted

The [frozen split](../../results/calibration_cases.json) contains 48 fit,
12 validation and 16 holdout requests. All 76 prompts are distinct from
one another and from the earlier 44 general, mixed and transfer prompts.
Only the first two splits were run. Answers were generated locally with
ordinary full-target greedy verification. The collector observed proposals
and did not supply any labels to inference. Its [generation log](generated.jsonl)
includes tracing overhead and is excluded from all timing comparisons.

At each draft call, the [collector](../../results/collect_draft.hpp) saved
the first six available packed Q8 activations and the top 32 mapped
draft logits per position. The [fitter](../../results/calibrate.py) used
verified prefix lengths to align positions to the subsequent target IDs.
It discarded positions beyond a natural stop. Separate dequantization of
the GGUF Q6_K head reconstructed 527,264 relevant scores within 0.000023.

For 6,701 positions on fit prompts only, optimize the cross-entropy of
the verified token against the eight highest other choices. The first
three prediction depths get weights 1, 0.5 and 0.25. L-BFGS-B estimates
one multiplicative scale per channel in [0.7, 1.3] with penalty
`lambda / 2 * sum((scale - 1)^2)`. Export folds the scales into a new
copy of the draft, adding no inference operations. The target and
original draft files are never modified.

| Penalty | First correct, fit / 2,251 | First correct, validation / 552 | Validation top 4 | Validation prefix matches |
| --- | ---: | ---: | ---: | ---: |
| Original | 1,348 | 331 | 446 | 675 |
| 128 | 1,358 | 329 | 446 | 670 |
| 32 | 1,375 | 330 | 443 | 675 |
| 8 | 1,436 | 328 | 443 | 669 |

These [offline counts](metrics.json) rerank the original top 32 at fixed
starting points. Prefix matches sum consecutive correct first choices up
to depth six, stopping at the first miss. They omit new Q8 rounding,
changes in shortlist and branch selection, and movement of the next
starting point. The validation runs above include all of these effects.
The result tests a small output-scale correction, not full draft training.

## Replay

From the Micro root with NumPy, without model files or a GPU:

```sh
python3 results/calibrate.py check --folder evidence/calibration-v1
```

This recomputes the statistics from the compact rank trace, checks dense
and adaptive references, checks validation IDs, texts, stops, settings
and timing, and prints the external rates. The [hash manifest](runtime.sha256)
identifies the local runtimes, original draft, raw calibration data, fitted
scales and draft copies. Large files remain under `out/`.

Recollecting all 60 requests with the tracked collector reproduced the
original probe's hidden states and scores byte for byte. A second CPU
fit reproduced all three scale files and rank counts. Rebuilding the
ordinary proposer server also reproduced its pre-experiment binary hash.

To reproduce in a clean [prepared checkout](../README.md) with the
[proposer runtime](../proposer-v1/) installed, use Python 3.12, NumPy
2.5.5, SciPy 1.18.1 and the local llama.cpp GGUF reader. Use an empty
`out/calibrate/` so the exclusive writes cannot replace earlier runs.

```sh
sh results/build_accelerated.sh --long --collect
python3 results/calibrate.py collect
PYTHONPATH=out/llama.cpp/gguf-py OPENBLAS_NUM_THREADS=2 python3 results/calibrate.py fit
python3 results/calibrate.py screen
```
