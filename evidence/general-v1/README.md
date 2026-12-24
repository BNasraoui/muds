# Fresh, single-sequence generation on the GTX 1070

The candidate improved throughput on both paired workloads. **It missed
80 visible tokens/s on general prompts.** Both changes are opt-in.

| Workload | Fixed → candidate tok/s | Including load | Speed ratio (paired 95%) | Faster tasks |
| --- | ---: | ---: | ---: | ---: |
| [16 new general prompts](general/) | 61.76 → 64.46 | 54.15 → 58.43 | 1.044× (1.026–1.058) | 14/16 |
| [12 mixed prompts](mixed/) | 44.06 → 47.40 | 40.24 → 41.10 | 1.076× (1.047–1.093) | 12/12 |

Each repetition matched all 1,820 general and 1,536 mixed IDs, all
28 texts and all stops. The general set has five end tokens, so the
numerators are 1,815 and 1,536. An independent decode using the pinned
Qwen3 tokenizer also confirmed the prompt lengths, texts and stops.

### HumanEval control

One fresh run per configuration on the same executable, candidate first,
384-ID cap. Both matched the [greedy baseline](../baseline/) on all
12,048 IDs, 164 texts and 163 natural stops plus one cap. Rerunning
the official tests gave the same 131 passes and 33 failures, task by
task. The 11,885 visible tokens cost nearly the same with either setting:
0.999× (paired 95% interval 0.995–1.003). There is no measured code
speedup. Both used 1,510 target passes after prefill.

| Run | Wall s | Visible tok/s | Including load |
| --- | ---: | ---: | ---: |
| [Fixed](humaneval/fixed/) | 116.120 | 102.35 | 96.29 |
| [Candidate](humaneval/candidate/) | 116.214 | 102.27 | 99.93 |

Startup varied from 2.72 to 7.31 s, so the difference including load
should not be attributed to the new kernels.

### Where time went

* General: at most 187 positions including output, so only `FAN` could
  affect generation. It reduced guesses from 8,031 to 6,419 and raised
  alternate selections from 154 to 182. Target passes only fell from
  715 to 706. Average external time fell from 29.389 to 28.158 s;
  decode excluding draft fell from 23.955 to 22.748 s. That interval
  includes branch handling and synchronization.
* Mixed: the six development prose requests went from 298 to 288 passes
  and the two code requests stayed at 44. The four ledger prompts
  kept exactly 123 passes and 1,263 guesses. Their prefill dropped
  from 13.786 to 11.814 s, but their decode **rose** from 7.348 to
  7.607 s. The large-batch attention gain did not carry over to small
  verification batches.

At 80 tok/s the general set would need to finish in 22.688 s, saving
another 5.470 s. Holding non-decode time fixed, this means at most 562
passes at the measured 38.15 ms per pass, or 30.41 ms per pass at the
current 706. Removing even the entire 4.189 s spent drafting would not
close that gap at the current acceptance rate.

## Design

Both configurations use Qwen3-8B Q5_0, FP32 KV, the same compact
Z-Lab DFlash draft, the 2,048-position server and a fixed budget of up
to 16 verification positions. The target scores the entire vocabulary.
The client sends only a task ID, prompt and cap. It times the full loop,
including prompt processing, all guesses, verification, detokenization,
IPC and gaps. Only visible answer tokens count. Engine loading is timed
separately. No answer or prefix reuse, no warm-up, one request at a time.

The [existing mixed workload](../../results/serving_cases.json) includes
six prose prompts used for development, two programming questions and
four long ledger lookups. The separate [16 general prompts](../../results/general_cases.json)
were fixed before evaluating the candidate. They test writing, explanation,
reasoning and dialogue across four languages. Both sets cap answers at
128 IDs. Each run is checked against independently generated greedy
IDs, text, input lengths and stop decisions. Matching the reference
tests the effect of acceleration, not whether an answer is correct.

## Two changes

* `FAN=1`: within the first 512 positions the draft can spend multiple
  branches at the same uncertain token. A GPU reduction retrieves the
  third and fourth distinct choices at the first four draft positions.
  The scheduler prices each alternative using its logit gap and the
  cost of the target tile. A branch receives only its own causal prefix.
  There are still at most three alternates and 16 positions in all.
* `LONG_TILE=1`: beyond position 512 the 8B attention kernel can share
  one KV read among four adjacent queries instead of two. It reuses
  the score buffer after a barrier for the eight ordered value partials.
  The long single-fork kernel also uses four queries per group.

The [attention probe](pilot/attention.txt) lists hidden size, past+batch
minus skipped queries, then median microseconds for the original runtime,
paired baseline, two-query shuffle and four-query shuffle. At 1,984+64
the last two columns took 3,103 and 2,430 µs versus 3,967 µs paired.
The probe and its [repeat on the final module](pilot/attention-final.txt)
each compared 2,058,240 packed words bitwise. The [branch check](pilot/fork.txt)
compared 56,672,128 full-vocabulary logits, including continuation after
cache compaction and three alternatives at the same depth.

### Draft selection pilot

Same first six prose requests, with draft tracing on. These are internal
prefill plus decode totals, **not** whole-request rates. Each of the
four runs matched all 768 greedy IDs. The Q8 draft saved four target
passes but cost 0.48 s more in drafting, so the main trials kept Q4.

| Packed draft | Target passes | Draft s | Prefill + decode s |
| --- | ---: | ---: | ---: |
| [Z-Lab Q4](pilot/dflash-b16.q4.jsonl) | 298 | 1.804 | 11.765 |
| [Z-Lab Q8](pilot/dflash-b16.q8.jsonl) | 294 | 2.282 | 12.196 |
| [On-policy Q4](pilot/onpolicy-b16.q4.jsonl) | 421 | 3.756 | 17.821 |
| [Distilled Q4](pilot/distilled-b16.q4.jsonl) | 453 | 2.757 | 17.362 |

## Reproduction

Replay the stored runs and compare with the saved greedy results
without a GPU or model files:

```sh
for suite in general mixed humaneval; do
    python3 results/serving.py check "evidence/general-v1/$suite" --trial "$suite"
done
```

From the Micro root, use the [prepared environment](../README.md) and
[2K dependencies](../../results/serving.md). The new binaries and CUDA
modules have separate paths from the previous 2K experiment. The HumanEval
measurement needs the pinned `out/HumanEval.jsonl.gz`, the original
greedy log in `out/`, and [the test sandbox](../../results/quality-audit/HANDOFF.md).

```sh
sh results/build_accelerated.sh --general-kernels
sh results/build_accelerated.sh --long --attention
sh results/build_accelerated.sh --long --general-fork
sh results/build_accelerated.sh --long --general
g++ -std=c++20 -Wall -Wextra -Werror -O3 results/test_policy.cpp -o out/test_fan_policy
g++ -std=c++20 -Wall -Wextra -Werror -O3 -isystem out/cuda/nvidia/cuda_runtime/include results/test_carry.cpp -lcuda -o out/test_fan_carry
out/test_fan_policy
out/test_fan_carry
out/check_attention_long out/Qwen3-8B-Q5_0.gguf out/long/grouped.cubin
settings=$(python3 -c 'import json; print(json.load(open("evidence/quality-audit/quality-audit-v1.json"))["settings"])')
env $settings LONG_TILE=1 out/check_general_long out/Qwen3-8B-Q5_0.gguf
for suite in mixed general; do
    python3 results/serving.py reference "out/new-$suite" --trial "$suite"
    python3 results/serving.py measure "out/new-$suite" --trial "$suite"
done
python3 results/serving.py measure out/new-control --trial humaneval
```

The [manifest](runtime.sha256) covers the additional binaries. For the
shared dependencies see the [2K manifest](../serving-v1/runtime.sha256).
The general and mixed trials run in fixed, candidate, candidate, fixed
order. Rates divide summed visible output by summed wall time. The 95%
interval resamples paired tasks 5,000 times after pooling repetitions.
It does not capture run-order effects or GPU clock drift.
