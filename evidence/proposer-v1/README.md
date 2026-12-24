# Lower-cost verification on the GTX 1070

On [16 new general prompts](transfer/), throughput rose from **68.27 to
69.93 visible tokens/s**, short of 80. The new scheduler spent less on
unlikely guesses but did little to reduce the number of target passes.
Both changes are opt-in.

## Fresh, one request at a time

| Workload | Previous → proposer, tok/s | Including load | Paired speed ratio (95%) | Faster tasks |
| --- | ---: | ---: | ---: | ---: |
| [Transfer](transfer/) | 68.27 → 69.93 | 61.97 → 63.36 | 1.024× (1.010–1.038) | 12/16 |
| [General](general/) | 63.70 → 66.30 | 58.08 → 59.91 | 1.041× (1.027–1.055) | 14/16 |
| [Mixed](mixed/) | 44.75 → 45.41 | 41.45 → 42.02 | 1.015× (1.003–1.036) | 11/12 |

The [transfer prompts](../../results/transfer_cases.json) were fixed
before candidate selection. Their serialized requests have SHA-256
`0b4ba452c29e6a7852e5884bc957208507b90422960edceb28cd537938e4dbde`.
They span English, Spanish, French and Chinese, with a 128-ID cap.
All repetitions matched the separate greedy reference on 1,847 IDs,
16 texts, four natural stops and 12 capped responses. The pinned Qwen3
tokenizer at `b968826d9c46dd6066d109eabc6255188de91218` independently
confirmed the prompt lengths (670 tokens in all), decoded texts and stops.
These checks test equivalence to greedy Micro, not answer correctness.

The existing general and mixed trials also matched all 1,820 and
1,536 greedy IDs, 28 texts and stops in every repetition. Five general
answers ended naturally; all mixed answers hit the cap. The external
tokenizer checks covered all 176 responses including repetitions across
the three suites. The denominators include all request work; the
numerators per run are 1,843, 1,815 and 1,536 visible tokens respectively.

### Where the savings came from

The new run generated 1,843 visible tokens in 26.353 s on average.
Passes fell from 682 to 681, guesses from 6,061 to 5,029 and rejections
from 4,912 to 3,879. An alternate won 174 times vs 173. Drafting still
cost 3.995 s vs 3.991 s. Decode excluding draft fell from 21.782 to
21.110 s, including branch handling and synchronization. At the measured
36.86 ms per pass and the same non-decode time, the 23.038 s budget for
80 tok/s would allow 591 passes. That means an average of 3.10 generated
IDs per pass after prefill, up from 2.69. Keeping 681 passes would require
31.99 ms each, or 26.13 ms for verification and overhead if draft time
stays fixed. The measured verification interval was 31.00 ms per pass.

On general, proposals fell from 6,419 to 5,142 and target passes from
706 to 702. The new settings saved 1.117 s of the original 28.494 s,
including 1.061 s of decode excluding drafting. At this cost per pass,
80 tok/s would need at most 575 passes on the general set.

The mixed result includes all six development prose requests. Those
six accounted for 0.471 s of the 0.500 s reduction. The two programming
questions and four long ledger requests kept their original pass and
proposal counts. The ledgers still took 12.701 s of prefill and 8.033 s
of decode. The mixed result is faster than its paired control but
below the [earlier run's](../general-v1/) 47.40 tok/s. Use the paired
comparisons rather than comparing rates taken at different times.

### HumanEval control

One fresh run per configuration, proposer first, with a 384-ID cap.
Both matched the [greedy baseline](../baseline/) on **all 12,048 IDs,
164 texts and 164 stop decisions** (163 natural, one capped). Rerunning
the official tests gave the same 131 passes and 33 failures task by
task. Each run processed 29,393 prompt positions and returned 11,885
visible tokens.

| Configuration | Wall s | Visible tok/s | Including load | Target passes |
| --- | ---: | ---: | ---: | ---: |
| [Previous](humaneval/previous/) | 121.538 | 97.79 | 95.64 | 1,510 |
| [Proposer](humaneval/proposer/) | 120.074 | 98.98 | 96.77 | 1,511 |

The ratio was 1.012× (paired 95% interval 1.009–1.016, faster on
120/164 tasks). The scheduler switched on 112 passes across 26 tasks.
About half the 1.463 s difference came from prefill. A single pair
cannot isolate the two changes or rule out clock drift. Both rates
were below those in the previous experiment.

## Method

Both configurations use the same executable (source `6af27d3`),
Qwen3-8B Q5_0, FP32 KV,
2,048 positions, compact Z-Lab DFlash and the [previous](../general-v1/)
`FAN=1 LONG_TILE=1` settings. The 8B target evaluates all 151,936
vocabulary rows. Blood schedules its layers. The proposer adds:

* `SOFT_FAN=1`: after four passes, if fewer than three guesses per
  pass have matched on average in this request, scale the logit gaps
  used for branch planning with 1.2 instead of 0.8. This gives rivals
  more weight and reduces the estimated value of extending a path.
  This applies to the multi-path planner within the first 512 positions.
  It never changes target sampling, the 16-position verification budget
  or the 16-position draft block. It triggered on 553 transfer passes.
* `SHARED_TAIL=1`: share packed activations across four warps of an
  eight-position Q5 tile for 6–8 positions. For 13–14 use the existing
  16-wide shared tile. Padding costs arithmetic but can save time.
  The final QKV projection retains its original separate layout.
  GPU checks compared 102,708,736 branch and continuation logits with
  independent linear execution, including after KV compaction.

The client sends only the task label, prompt and cap, with no warm-up,
answer cache, prefix reuse or concurrent requests. It times the whole
request loop including prompt work, proposals, verification, rejections,
synchronization, rendering, IPC and request gaps. End tokens do not
count. Startup-inclusive rates charge a load per run. The paired prompt
trials used previous → proposer → proposer → previous. Rates divide
total visible tokens by total external wall time. The 95% intervals
resample paired tasks 5,000 times after combining repetitions. They
reflect sensitivity to the task mix, not GPU drift. For example, on
transfer the two previous runs were 69.42 and 67.16 tok/s.

See the [development logs](pilot/) for the rank diagnostic, checkpoint
screening, CUDA comparisons and scheduling sweep. No development
subset timing is pooled into a held-out result.

## Reproduction

Replay from the Micro root without a GPU:

```sh
python3 results/rank_replay.py evidence/proposer-v1/pilot
for suite in transfer general mixed humaneval; do
    python3 results/serving.py check "evidence/proposer-v1/$suite" --trial "$suite" --proposer
done
```

To rebuild use the [prepared environment](../README.md) with the
[2K runtime](../../results/serving.md) and [general kernels](../general-v1/).
The [runtime manifest](runtime.sha256) covers additional binaries, the
main draft and the optional Red Hat pilot draft. The HumanEval control
needs the pinned archive, baseline logs and test sandbox described in
the [quality handoff](../../results/quality-audit/HANDOFF.md).

```sh
sh results/build_accelerated.sh --shared-tail
sh results/build_accelerated.sh --long --proposer
sh results/build_accelerated.sh --long --proposer-fork
g++ -std=c++20 -Wall -Wextra -Werror -O3 results/test_policy.cpp -o out/test_proposer_policy
out/test_proposer_policy
settings=$(python3 -c 'import json; print(json.load(open("evidence/quality-audit/quality-audit-v1.json"))["settings"])')
env $settings LONG_TILE=1 SHARED_TAIL=1 out/check_proposer_long out/Qwen3-8B-Q5_0.gguf
for suite in transfer general mixed; do
    python3 results/serving.py reference "out/rebuild-$suite" --trial "$suite" --proposer
    python3 results/serving.py measure "out/rebuild-$suite" --trial "$suite" --proposer
done
python3 results/serving.py measure out/rebuild-control --trial humaneval --proposer
```

Optional short-block projection tests:

```sh
sh results/build_accelerated.sh --draft8
sh results/build_accelerated.sh --long --test-draft
env $settings DRAFT8=1 out/test_draft_tiles_long out/Qwen3-8B-Q5_0.gguf out/dflash-b16.q4
env $settings DRAFT8=1 out/test_draft_tiles_long out/Qwen3-8B-Q5_0.gguf out/redhat-b16.q4
```
