# Qwen3-30B-A3B down projections on the GTX 1070

This extends [grouped gate/up dispatch](../moe-dispatch-v1/) on the
same [Q3_K_M checkpoint and host](../moe-v1/). All modes use the same
four CPU workers, split 26, `MOE_DISPATCH=1`, `MOE_PREFETCH=1`, and
fresh context per request. The router still picks eight experts per
layer. The experiment changes how the final matrix of each expert is
computed in the first 26 layers.

**Best observed on the [second six-prompt set](#overlapping-transfers):
26.36 visible tok/s with independent transfers, versus 25.13 for the
matched control (+4.89%).** This remains opt-in.

## First transfer result

At `067982b`, the combined cache delivered **24.02 visible tok/s**
versus **23.53** with CPU-only down projections in the [matched
transfer session](transfer.jsonl). Each row includes two passes of
312 input and 338 visible tokens each. Each pass matched all 344 IDs,
six texts and six stops of the local reference.

| Mode | Prompt s | Decode s | External wall s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| `off` | 8.000 | 20.717 | 28.733 | 23.53 |
| `tiles` | 7.930 | 20.735 | 28.681 | 23.57 |
| `both` | 8.056 | 20.076 | 28.148 | 24.02 |

Compared with `off`, `both` reduced decode time by 3.09% and
increased prompt time by 0.71%. Throughput rose 2.08% overall
(3.04% forward and 1.11% reverse). All six tasks improved on
average. The mixed session produced 2,028 visible tokens in
85.56 s, or 19.19 tok/s including the single 20.10 s load.
The GPU handled 27.65% of eligible down jobs during prefill and
18.27% during decode. Prompt predictions supplied 21,010 of the
25,690 GPU down jobs during decode. These are repeated uses,
not counts of distinct experts. This is a small pilot.

## What changed

Each down matrix maps a different 768-element activation to 2,048
outputs. The GPU path sends the compressed Q8_K activation for each
hit, runs a grouped CUDA kernel, then scatters results in router order.
The CPU workers group misses by expert and share a 16-row tile across
all relevant prompt tokens. The first three banks use Q5_K weights;
the other 23 use Q4_K. The two CUDA variants preserve the AVX2
accumulation order, including the different minimum corrections.

| Mode | Down work |
| --- | --- |
| `off` | Original llama.cpp CPU path |
| `tiles` | Micro grouped CPU path |
| `fixed` | CPU tiles plus the first three entries of each bank's frozen profile on GPU |
| `prompt` | CPU tiles plus three prompt-selected entries per bank on GPU |
| `both` | CPU tiles plus the fixed entries and three additional prompt-selected entries |
| `overlap` | Identical placement to `both`, with separate transfer streams |

Blood ranks nonresident experts by first-chunk prompt frequency,
requiring three observations and breaking ties by ID. These slots
expire with the request. Prediction can serve the current prompt and
subsequent decode. Chunks smaller than eight prompt tokens stay on
the original CPU path. A full refresh transfers 67.5 MiB of down
weights per request in addition to the gate/up prefetch. All timed
arms share one 135 MiB down-weight allocation and the same scratch
space; the audit reported 104.375 MiB free at ready.

## Method

The screen uses the [original six development prompts](../../results/moe_cases.json).
Run the five modes in table order and then in reverse. Choose the GPU
mode with the least summed external wall time, and compare that mode
to both controls on [six new prompts](../../results/moe_down_cases.json).
The new inputs and the [local reference](reference.jsonl) were frozen
before screening. The controls and candidate each answer all six in
one order and then in reverse policy order. Every response must match
the CPU-local greedy IDs, text and stop, including the end token.

`interval_ns` charges every gap between responses. Its sum equals the
session wall clock including prompt processing, transfers, generation,
rendering and IPC. Only visible tokens count. Charge startup once for
the mixed session. Audits are excluded from throughput.

## Development screen

Each row aggregates two [six-request passes](screen.jsonl), 350
visible tokens. Gate/up dispatch and gate/up prefetch stay on throughout.

| Down mode | Prompt s | Decode s | Wall s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| `off` | 6.004 | 10.615 | 16.635 | 21.04 |
| `tiles` | 5.856 | 10.764 | 16.635 | 21.04 |
| `fixed` | 6.148 | 10.677 | 16.842 | 20.78 |
| `prompt` | 6.406 | 10.384 | 16.805 | 20.83 |
| `both` | 6.378 | 10.248 | 16.641 | 21.03 |

`both` was fastest among GPU modes. Its 0.367 s decode saving over
`off` was offset by 0.374 s of extra prompt time. Treat these as
selection data only. An unrelated GPU test attempted to initialize
cuBLAS during screening and failed. The second `fixed` pass had a
particularly slow final request; the table retains every observation.

## Correctness

The [standalone GPU differential test](../../results/test_moe_split.cpp)
matched 1,861,632 randomized down outputs per format against AVX2,
including single jobs and full 768-job batches. The [development
audit](audit.jsonl) with `both` recomputed 173,801,472 down and
130,351,104 gate/up values bitwise. The GPU handled 14,059 of 48,672
eligible prompt down jobs and 6,549 of 36,192 decode down jobs.
The [confirmation](confirm.jsonl) tested the six new prompts plus
31, 32, 128, 129, 135 and 136 input tokens. All 527,794,176 down
and 395,845,632 gate/up values matched AVX2 bitwise. All 356 IDs,
12 texts and stops matched the corresponding local references.

On the separate six-prompt reference, the extracted `runs` function
passed sandbox checks including an empty list, negative values and a
1,000-element range. The club total was correct. The fruit answer
incorrectly placed the 210 g apple ahead of the 190 g pear. Exact
parity preserves that error.

## Overlapping transfers

The first implementation queued down uploads on the same transfer
stream as gate/up prefetch. Reusing the staging buffer waited for the
previous transfer. Before launching down work, the lead worker also
waited for the whole stream, including gate/up weights needed only
during decode.

At `00baceb`, `overlap` gives down uploads their own stream. An event
protects the pinned buffer from premature reuse and makes the CUDA
compute stream wait for the down weights it needs. CPU misses can
run during this wait. Before decoding, both transfers must complete.
The differential test now stages two different slot orders in
succession without a host fence before dispatch.

This comparison uses [another six requests](../../results/moe_overlap_cases.json),
with the order `off`, `both`, `overlap`, `overlap`, `both`, `off`.
The replay checks that `both` and `overlap` have identical per-request
counts for placements, uploads and projected work. Compare policies
within each session; the prompts and output lengths differ between
sessions.

| Mode | Prompt s | Decode s | External wall s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| `off` | 7.000 | 21.479 | 28.495 | 25.13 |
| `both` | 7.089 | 20.645 | 27.750 | 25.80 |
| `overlap` | 6.429 | 20.722 | 27.167 | 26.36 |

Each row spans 716 visible tokens in two passes. All passes reproduced
the [local reference](overlap-reference.jsonl): 363 generated IDs, six
texts and five natural stops per pass. The ticket calculation reached
the 96-ID cap without a final answer in every mode. The extracted
`invert` function passed empty-input and repeated-value sandbox tests.
The [whole mixed session](overlap.jsonl) produced 2,148 visible tokens
in 83.41 s, or **20.89 tok/s** including the 19.40 s startup.

* `overlap` improved throughput over `off` by 5.37% in forward
  order and 4.41% in reverse order. Its mean time improved for
  all six tasks.
* With identical cache hits and launch counts, `overlap` improved
  throughput over `both` by 2.15%. Prompt time fell 9.32% while
  decode time rose 0.37%. The faster prompt path accounted for
  the gain. Both served 34,252 of 148,512 eligible decode down
  jobs on the GPU (23.06%).
* The separate [overlap audit](overlap-audit.jsonl) included the six
  boundary inputs. All 517,570,560 down and 388,177,920 gate/up values
  matched bitwise. All 375 IDs, 12 texts and stop decisions matched
  the local references. Independent tokenizer checks passed on both
  experiments.

The [offline cache-size sweep](placement.md) estimates how much more
CPU weight traffic a different uniform slot allocation might avoid.

## Replay

From the repository root, [run new trials](../../results/moe.md) or
check the stored sessions without the GPU:

```sh
python3 results/moe_down.py check evidence/moe-down-v1 audit
python3 results/moe_down.py check evidence/moe-down-v1 transfer
python3 results/moe_down.py check evidence/moe-down-v1 confirm
python3 results/moe_down.py check evidence/moe-down-v1 overlap-audit
python3 results/moe_down.py check evidence/moe-down-v1 overlap
```

`transfer` and `confirm` replay the screen to recover the selection.
Append `--verify` with the pinned tokenizer path to check prompt
lengths and decoded texts. See [first-run hashes](runtime.sha256),
[overlap build hashes](overlap.sha256)
and the [original model and backend hashes](../moe-v1/runtime.sha256).
The local reference used the pre-rebuild `out/moe-local-server`
with SHA-256 `4e39b1a5b8241463a05f059bd32f0e167618323f6f58596e7628833f51455065`;
the manifest lists the rebuilt local executable.
