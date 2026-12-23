# Whole-request inference experiments

Run from the repository root. This is a separate single-sequence server. The
target is Qwen3-8B Q5_0 with the full Q6_K head. The draft can propose
incorrect tokens; the only tokens returned are greedy target predictions.
The benchmark driver sends the original prompt and cap, checks every ID
and rendered answer against an independent greedy run and scores the
official tests outside the timed interval.

## Full HumanEval evidence

### Multiple alternate continuations (`siblings-v1`)

Both external wall times beat the 2× budgets. Each mode matched all
12,048 greedy IDs, all 164 answer texts and all stop flags (163 natural
stops, one 384-token cap). Re-executing the official tests reproduced
every verdict: the same **131/164 passed (79.88%)**. Both models' reused
lengths matched independent tokenization for every prompt. The original
and new runs all returned 11,885 visible answer tokens.

| GTX 1070, single sequence | Fresh | Exact prefix |
| --- | ---: | ---: |
| Original → new wall seconds | 235.450 → 115.339 | 218.448 → 107.929 |
| Original → new visible tok/s | 50.48 → **103.04** | 54.41 → **110.12** |
| Speedup (paired 95% task interval) | **2.041×** (1.993–2.091) | **2.024×** (1.973–2.076) |
| Time below 2× budget | 2.386 s | 1.295 s |
| 95% task interval, visible tok/s | 97.55–108.97 | 104.27–116.26 |
| Visible tok/s including one startup | 100.64 (2.065×) | 107.39 (2.057×) |
| Faster tasks / tasks at least 2× | 164 / 98 | 164 / 97 |
| Tasks above one-sweep estimate | 161 | 162 |
| Input tokens computed per model | 29,393 | 23,352 |
| Scheduled 8B prefill projection MACs, trillions | 219.722 | 179.466 |
| Prefill including opening, s | 51.008 | 42.994 |
| Generation, s (draft included) | 63.960 (8.937) | 64.568 (9.040) |

The doubling criterion is aggregate wall time on the fixed suite. Both
paired intervals include 2×; the measurements do not establish a 2×
lower bound for a new mix of tasks. The fixed 17-task pilot reached
2.316× and is excluded from all the figures in the table. Reusing 6,041
positions reduced scheduled target prefill projections by 18.32%.

The target made 1,510 post-prefill passes instead of 2,440 (38.1% fewer).
At one compact weight sweep per pass this removes 4.916 TB of nominal
reads. That figure does not measure DRAM traffic: a large tile may load
a weight multiple times, and the caches can satisfy some of those loads.
The verifier now advances 7.10 IDs per pass after the opening. It matched
1,164 of 1,909 opening guesses and 9,210 of 20,569 later guesses.
The 12,104 rejected positions include all unused branches. In 1,049
forked passes it evaluated 2,139 alternate suffixes and selected 316,
including 83 beyond the first alternate. Compared to `panels-v2` this
saved 31 passes, and the mapped draft head scheduled 1.971 trillion
MACs over 24,152 padded positions.

`out/siblings-v1/proof.zip` (268,216 bytes, SHA-256
`cf6da2c05bdf8891f9e2d77052719e9cac1baa5a0875ba0605a5ed840298cae3`)
contains both paired logs, the independent greedy run, the saved results,
the draft token list, a chart and the CPU verification scripts. After
extraction run `python3 check_requests.py . --flash --compact` and
`python3 verify_speedup.py . before`. Append the official archive path
to the first command to execute the tests again. The Git snapshot holds
the [proof archive](../evidence/siblings-v1/proof.zip), runtime hashes and
[kernel measurements](../evidence/measurements/).

### Repriced verifier (`panels-v2`)

`out/panels-v2/proof.zip` (SHA-256
`df9558775a16a07aae64d60b581b1e6e6ade1f21cc2fd291dec7123f78283b10`)
matched 12,048 IDs including stops, 164 texts, stop flags and official
verdicts (131 passes) in **each** mode. Both models reused exactly the
independently tokenized prefix, 6,041 positions in total. The fresh wall
time cleared 2×; the prefix run missed by 0.763 s.

| 11,885 visible tokens, 164 requests | Fresh | Exact prefix |
| --- | ---: | ---: |
| Wall time, seconds | 117.049 | 109.987 |
| Visible tok/s (95% task interval) | 101.54 (96.11–107.47) | 108.06 (102.42–114.12) |
| Visible tok/s charging one startup | 99.18 | 105.43 |
| Paired speedup (95% interval) | 2.012× (1.963–2.061) | 1.986× (1.936–2.037) |
| Faster tasks / above single-sweep estimate | 164 / 161 | 164 / 162 |
| Prefill including opening, s | 51.270 | 43.437 |
| Generation, s (draft included) | 65.405 (9.886) | 66.185 (10.024) |

Each run needed 1,541 target passes after prefill, 139 fewer than
`panel-v1`. Wider proposals increased rejected guesses to 11,808 but
accepted 10,343 (including 1,164 openings); 219 of 1,057 forks took
the alternate. The draft vocabulary averaged 19,973 rows per padded
position, or 2.016 trillion projection MACs for 24,648 positions.

### Shared panels (`panel-v1`)

`out/panel-v1/proof.zip` (SHA-256
`4edb117c2d72c54b0ab5cae4d17f67c6dc6edea0c1123ce1be06ef034bdab02f`)
contains the paired records, measured draft vocabulary, and CPU checker.
Both modes reproduced all 12,048 IDs, 164 answer strings, 164 stop flags
and 164 official verdicts (131 passing). Independent prefix lengths matched
in both models. The 2.162× pilot fell to 1.948× fresh and 1.906× with reuse
on the full suite.

| 11,885 visible tokens, 164 requests | Fresh | Exact prefix |
| --- | ---: | ---: |
| Wall time, seconds | 120.866 | 114.623 |
| Visible tok/s (95% task interval) | 98.33 (92.97–104.13) | 103.69 (98.07–109.59) |
| Visible tok/s charging one startup | 96.15 | 101.26 |
| Paired speedup (95% interval) | 1.948× (1.899–1.998) | 1.906× (1.855–1.958) |
| Faster tasks / above single-sweep estimate | 164 / 159 | 164 / 162 |
| Prefill including opening, s | 51.982 | 44.444 |
| Generation, s (draft included) | 68.431 (11.919) | 69.728 (12.254) |
| Seconds over 2× budget | 3.141 | 5.399 |

The new layout saved 8.97 and 8.94 s of prompt time, respectively,
versus `simt-v1`. The draft head scheduled 2.054 trillion MACs per
mode, including padded positions. The smaller vocabulary required 49
extra verification passes (1,680 total). Both modes accepted 10,204
guesses, rejected 7,834 and took the alternate 172 times in 800 forks.
The 8B model still projected every vocabulary row at every prediction.

### Token-permuted verifier (`simt-v1`)

`out/simt-v1/proof.zip` (SHA-256
`7efdc148a390409b7a2383b5b91d7096cc7e8753f7d06c09e336ae26e3c683e2`)
includes the original and new logs, greedy reference and offline checker.
Both modes matched 12,048 generated IDs, all 164 decoded texts, stop
flags and official verdicts, including 131 passes. Re-executing the
submissions reproduced those verdicts. Both models' prefix lengths matched
independent tokenization on every request (6,041 positions reused).

| 11,885 visible tokens, 164 requests | Fresh | Exact prefix |
| --- | ---: | ---: |
| Original → new wall seconds | 235.450 → 134.894 | 218.448 → 129.758 |
| Visible tok/s (95% task interval) | 88.11 (83.45–93.15) | 91.59 (86.80–96.70) |
| Visible tok/s charging one startup | 86.33 | 89.76 |
| Paired speedup (95% interval) | 1.745× (1.707–1.785) | 1.683× (1.644–1.725) |
| Faster tasks / above single-sweep estimate | 164 / 152 | 164 / 158 |
| Prompt positions per model | 29,393 | 23,352 |
| Prefill including opening, s | 60.954 | 53.382 |
| Generation, s (draft included) | 73.564 (16.529) | 75.975 (17.269) |
| Seconds over 2× budget | 17.169 | 20.535 |

The 1,631 passes, fork decisions, acceptance counts and scheduled prefill
MACs match `policy-v1`. The kernels reduced fresh prefill by 7.21 s and
generation by 4.63 s. With reuse those savings were 3.86 s and 2.97 s.
Even subtracting every measured draft interval leaves both modes over
budget. The 17-request pilot's 1.894× did not generalize to the full run.

### Expected-progress scheduler

`out/policy-v1/proof.zip` (SHA-256
`edd0cd30ac238ae9bae70607dadccba11f980594d5a431aabcf5c55c3a78e7e1`)
contains the measured expected-progress scheduler run, its baselines and
the verifier. Reproduce with the build below plus `--biased`, then
`TAIL=1 POLICY=1 TREE=12 GAP=1.5` in place of the tree-v1 settings.
This run matched every greedy ID, rendered answer, stop flag and official
test verdict in each mode (12,048 IDs, 131/164 passing). Independent
tokenization confirmed all 164 prefix lengths for both models.

| Expected-progress scheduler | Fresh | Exact prefix |
| --- | ---: | ---: |
| Wall seconds for 11,885 visible tokens | 146.737 | 136.553 |
| Visible tok/s (95% task interval) | 81.00 (76.84–85.47) | 87.04 (82.64–91.71) |
| Visible tok/s charging one startup | 79.53 | 85.38 |
| Paired speedup (95% interval) | 1.605× (1.572–1.637) | 1.600× (1.565–1.635) |
| Faster tasks / above single-sweep estimate | 164 / 147 | 164 / 153 |
| Prompt positions per model | 29,393 | 23,352 |
| Scheduled prefill projection MACs, trillions | 219.722 | 179.466 |
| Prefill and opening verification, s | 68.164 | 57.242 |
| Generation, s (draft included) | 78.196 (17.261) | 78.942 (17.477) |
| Seconds over 2× budget | 29.012 | 27.330 |

The policy selected an alternate 164 times in 785 forks. It eliminated
69 post-prefill passes relative to tree-v1 (1,631 vs 1,700) but scheduled
1,746 more post-prefill guesses. It accepted 10,253 guesses and rejected
7,265 including opening guesses. The unused final queries removed 504
billion scheduled MACs fresh and 404 billion with reuse. Neither metric
alone predicts the measured speedup.

### Earlier branch verifier

`out/tree-v1/proof.zip` contains the paired logs and a CPU-only verifier.
The same 164 tasks were submitted in order with a 384-token cap. Every
mode returned the same 11,885 visible tokens. The independent check
matched all 12,048 IDs including stops, 164 texts, 164 EOG flags and
164 official verdicts per mode, with 131/164 passing. Re-execution of
the recorded submissions reproduced all verdicts. These are aggregate
client wall times, including both models' prompt work.

| Measurement | Fresh | Exact prefix |
| --- | ---: | ---: |
| Original wall seconds | 235.450 | 218.448 |
| Original visible tok/s | 50.48 | 54.41 |
| Wider 0.6B draft (`wide-v1`) tok/s | 65.34 | 69.53 |
| Linear parallel draft (`flash-v1`) tok/s | 77.86 | 83.10 |
| Branching parallel draft (`tree-v1`) tok/s | 80.40 | 85.36 |
| Branching wall seconds | 147.816 | 139.239 |
| Branching tok/s including startup | 78.97 | 83.76 |
| 95% task interval, tok/s | 76.33–84.78 | 81.16–89.86 |
| Paired speedup (95% interval) | 1.593× (1.561–1.627) | 1.569× (1.535–1.603) |
| Tasks faster than original | 164 | 164 |
| Tasks above the one-sweep estimate | 149 | 154 |
| Input positions per model | 29,393 | 23,352 |
| Scheduled target prefill projection MACs, trillions | 220.226 | 179.870 |
| Prompt and opening verification, s | 67.352 | 57.328 |
| Generation including speculation, s | 80.087 | 81.534 |
| Of which draft generation, s | 17.707 | 18.143 |
| Seconds over 2× budget | 30.091 | 30.015 |

The earlier `tree-v1` run missed 2×. Even subtracting all draft generation
would leave 130.109 s fresh and 121.096 s with prefix reuse; this
counterfactual holds the number and size of target passes fixed.

Of 12,048 generated IDs, 10,720 remained after prefill and its opening
guesses. At the measured 47.11 ms per fresh generation step, the budget
allows only 1,061 steps, down from 1,700. In other words a step would need
to advance 10.10 IDs on average rather than 6.31, *if* its cost stayed
fixed. Longer verifications cost more. With flawless proposals and a cap
of eight positions, the 164 separate request tails would still require
1,410 steps at an average of at most 35.46 ms. With a cap of 16 they
would require 744 steps at most 67.20 ms each. These bounds use response
lengths only in offline analysis. `verify_speedup.py` recomputes them.

The branching run made 1,700 target verification passes after prefill,
versus 2,440 originally and 1,829 with the linear parallel draft. The
alternate path won 159 of 802 forks. The target accepted 1,164 of 1,909
opening guesses and 9,020 of 13,863 later guesses. The 5,588 unused
positions include discarded branches. Exact reuse removed 6,041
positions per model; the scheduled prefill saving is 18.32% versus the
same engine in fresh mode. The fork test compared 9,571,968 logits
across independent paths and continuations.

The published GTX 1070 CUDA llama.cpp comparison remains a separate
single-sequence `llama-bench` workload: Q5_0 decode 29.22 tok/s and
prompt 565.52 tok/s, vs 38.05 and 331.50 for original Micro. Those are
not interchangeable with whole-request HumanEval measurements.

## Build

Build `gpu/build.sh` first, using the CUDA and llama.cpp paths in
`gpu/README.md`. The following also needs `nvcc` with Pascal support,
Python 3.12 and NumPy for offline draft packing. Run the CUDA probes and
measurements serially on an 8 GiB card.

```sh
sh results/build_accelerated.sh --tiles
sh results/build_accelerated.sh --tune
sh results/build_accelerated.sh --attention
python3 results/attention_probe.py
sh results/build_accelerated.sh --tree
sh results/build_accelerated.sh --block
sh results/build_accelerated.sh --flash
sh results/build_accelerated.sh --fork
TUNED=1 out/check_fork out/Qwen3-8B-Q5_0.gguf
```

The [Z-Lab DFlash drafter](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16)
uses 16 positions. Download weights only. The packer checks the pinned
SHA-256 before reading tensors. The compact variant stores Q8 weights for
the context projection and QKV and fits signed 4-bit groups to the remaining
draft projections.

```sh
rev=9b41424b7109f9c5413454f481b09a82b85333f4
curl -fL "https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/resolve/$rev/model.safetensors" -o out/dflash.safetensors
python3 results/flash_pack.py out/dflash.safetensors --compact
```

Packed SHA-256: `e9c30abfe8ae652adcbd11422a0e421318d47d66de61f8665ad2c91530d8f922`.
The target checkpoint SHA-256 is
`c034cdfb0ad5b3edc5cf4ac07bff3b1b214aa541e633b37191c19c3a7b119727`.

An additional draft-only experiment uses
[the Nemotron + CodeAlpaca distillation](https://huggingface.co/JensenYuan/qwen3-8b-dflash-nemotron-codealpaca-greedy-regen-distill)
at revision `c22c352adceda6903fdd474fb2e0c359cfab1614`. Pass its
`model.safetensors` to the packer with `--compact --distilled`, set
`DISTILLED=1` for generation and add `--distilled` to the checker.

## Reproduce

The original `Qwen3-8B-Q5_0-humaneval.{json,jsonl}` and
`Qwen3-8B-Q5_0-requests-{fresh,prefix}.jsonl` must be in `out/`. The
driver checks pinned reference and baseline digests. Use a new tag for
each run. The pilot uses every tenth task; it is never pooled into a full
measurement. The full run needs bubblewrap and `/usr/bin/python3.12`.

```sh
rev=b9453e8f1865df0a0057a1383767caa400acfbcf
curl -fL "https://raw.githubusercontent.com/openai/human-eval/$rev/data/HumanEval.jsonl.gz" -o out/HumanEval.jsonl.gz
export TUNED=1 WIDTH=15 GAP=1.2 SHORT=65536 COMPACT=1 COPY=1 ATTN=1
export TRIM=1 TREE=8
python3 results/accelerate.py out/HumanEval.jsonl.gz trial --flash
python3 results/accelerate.py out/HumanEval.jsonl.gz trial --flash --full
python3 results/check_requests.py out/trial --flash --compact
python3 results/package_speedup.py out/trial out/HumanEval.jsonl.gz
```

`TREE=0` and unsetting `TRIM` select the original linear policy. The
experimental `HEAD4` option compresses only the draft vocabulary matrix.
Unset it for the measured full-vocabulary-precision draft shortlist.
`SHORT=0` gives the draft the complete vocabulary. The target always
projects all 151,936 rows at every prediction position.

For the additional query-elision experiment build
`sh results/build_accelerated.sh --biased` and set `TAIL=1`. The last
layer computes keys and values for every position, but queries only for
the prediction positions. This also uses an exactly biased integer dot
conversion on 8- and 12-position tiles. Optional `POLICY` sets the
temperature for the expected-progress branch scheduler; it does not
change target decoding.

For `simt-v1` also build `--butter`, `--heads` and run
`python3 results/attention_probe.py --short`. Use
`SIMT=1 TAIL=1 TUNED=1 POLICY=1 TREE=12 GAP=1.5 TRIM=1 WIDTH=15 SHORT=65536 COMPACT=1`.
The Q5 kernel permutes token lanes before a butterfly reduction to discard
finished sums without changing the per-output addition order. The Q6_K
kernel preserves both signed half-group FMAs. The short attention kernels
group adjacent queries through position 512. `TAIL=1 SIMT=1 TUNED=1
out/check_fork out/Qwen3-8B-Q5_0.gguf` compares 9,571,968 logits including
continuations after branch compaction.

### Aligned Q5 and shared activation panels

The `PANEL` experiment repacks each group of 32 signed Q5 weights into
five words at upload. Five of eight DP4A inputs then need only a mask;
the three remaining inputs are reconstructed from the low bits. All codes
are shifted left by three. The input scale is divided by eight, an exact
binary shift for these activations. The dot is bounded by 520,192, well
inside signed int32 and the exact integer range of FP32. The scales,
ordered FMAs and reduction tree are preserved. The sliced last-layer
QKV bank and full Q6_K vocabulary head keep their previous layouts.

On 16-position tiles four warps share one panel of packed activations.
For each step over the inner dimension this is 16 × 32 × 36 = 18,432
bytes loaded once per block instead of four times. These are scheduled
loads, not measured DRAM reads. `panel_probe.py` checked 57,344,000
outputs, including controls, against the original kernels. For 64
positions the selected no-spill `_4_4_4_3` variants took 1,201.37 µs
(gate/up) and 542.28 µs (down). `narrow_probe.py` checked 9,031,680
outputs covering all widths 1–14. The independent fork check matched all
9,571,968 logits after repacking.

`SHUFFLE` uses the same token permutation on the draft's full-width
Q4/Q8 projections, tested against its original kernels on 2,801,664
outputs per draft format. `LEXICON` adds individual tokens ranked solely
by frequency in the Python 3.12 standard library, with ties broken by ID.
The offline list contains no sequences, benchmark inputs or answers. The
draft searches the union of these IDs, the dense prefix, high special IDs,
formatting and current prompt tokens. All guesses are verified on the
unrestricted 8B vocabulary. `CARRY`, a separate experiment, also adds
nearby 256-row block maxima already computed by the last verification.
Its bitset is reset at each request.

Build the `simt-v1` dependencies first. Use `--lexicon` to create
`out/stdlib.ids` from `/usr/lib/python3.12/*.py`, or use the measured
92,672-byte list (SHA-256
`f03e609363139681816a4e4614a68304bc34caa1bbfcc840bf41535cc42c8f3f`)
from the proof archive. The environment below selects the aligned
experiment. Start from a clean environment so `STAGE`, `HEAD4`,
`CARRY`, `DISTILLED` and `ONPOLICY` are unset.

```sh
sh results/build_accelerated.sh --panel
sh results/build_accelerated.sh --narrow
sh results/build_accelerated.sh --shuffle
sh results/build_accelerated.sh --lexicon
sh results/build_accelerated.sh --flash
sh results/build_accelerated.sh --fork
export PANEL=1 SHUFFLE=1 SHORT=4096 LEXICON=16384
export SIMT=1 TAIL=1 TUNED=1 POLICY=1 TREE=12 GAP=1.5 TRIM=1 WIDTH=15 COMPACT=1
out/check_fork out/Qwen3-8B-Q5_0.gguf
python3 results/accelerate.py out/HumanEval.jsonl.gz panel-trial --flash --full
python3 results/check_requests.py out/panel-trial --flash --compact
python3 results/package_speedup.py out/panel-trial out/HumanEval.jsonl.gz
```

On the fixed 17-task pilot, changing only the target from the original
SIMT kernels (`lex3`) to the shared aligned panel (`panel1`) reduced
prefill from 6.313 to 5.249 s and generation from 6.568 to 6.272 s.
All 157 passes and 62 forks matched, with 16 alternate wins. Relative to
the 65,536-token draft prefix (`shuffle1`), the smaller vocabulary reduced
scheduled draft-head MACs from 676.28 to 192.01 billion, at the cost of
two additional target passes. These are pilot observations only.

For `panels-v2`, also build `--occupy`, `--short-fork`, `--draft-panel`
and `--carry`. Add the following settings to the panel configuration:

```sh
export PANELS=7 REPRICE=1 POLICY=0.8 TREE=16 CARRY=20
```

`PANELS` combines eight-warps-per-block prompt projections for 4,096
input columns (bit 0), staged draft Q4/Q8 projections (bit 1) and
four-query fork attention up to position 512 (bit 2). The occupancy
sweep matched 55,050,240 outputs, and the updated two-path test matched
14,737,792 logits. `REPRICE` accounts for the drop in verifier cost
between 14 and 16 positions: `out/wide_profile out/Qwen3-8B-Q5_0.gguf`
with `TREE=16 TAIL=1 TUNED=1 SIMT=1 PANEL=1` measured 35.95 versus
34.10 ms at depth 128 without the draft. Optional `--fused`/`FUSE=1`
removes a separate packing launch for RMS and SwiGLU. `--test-fused`
checked 24,309,760 identical logits but the pilot showed no wall-time
improvement, so fusion is off.

### Multiple alternate continuations

`PATHS=3` lets up to three runner-up choices compete for the same
16 positions, each at a different split on the main path. The scheduler
adds one position at a time to the suffix with the greatest estimated
incremental gain, then prices each resulting width. Only the draft's
current logit gaps, available space and tile cost enter this decision.
Past position 496 it falls back to the one-fork scheduler. Only one
request is active. A branch neither reads its siblings' KV nor attends
to the main suffix beyond its own split. A winning suffix is moved into
place, including the five captured feature vectors per token. The first
target mismatch terminates acceptance just as in linear verification.

The differential test caught a rounding difference in the first
implementation. The compiler had contracted `b*cos + a*sin` in the
opposite order for the second half of RoPE. The new path explicitly
rounds the `b` product before fusing the `a` product, matching the
original cubin. Checks compare the entire vocabulary across independent
linear paths, then two more positions after restoring the winning KV.
The final test matched 38,287,872 logits. Separately, `check_siblings.py`
matched all 124 greedy IDs, text and stops on eight non-code requests in
each mode, including cap-one, multilingual and long-prefix cases. These
checks do not contribute to HumanEval timing.

`VOCAB=1` applies the same panel and token permutation to the full Q6_K
output projection. Each half of a quantization group still has its own
scale and ordered FMA. `head_panel_probe.py` compared 212,710,400 logits
bitwise including controls. The 16-position projection took 2.780 ms
versus 3.156 ms for the previous specialized head. `MAPPED_PANEL=1`
uses a separate gather kernel only for the draft vocabulary. The
8B head always scores every row. `CONTEXT_PANEL=1` packs projected
features for all five draft layers, reuses one scatter of normalized
activations, and skips rotation of unused draft context queries. The
64-position draft context path fell from 2.659 to 1.533 ms, with
1,515,520 identical KV floats over seven tested widths.
On 19,856 mapped vocabulary rows and 15 positions the draft head took
402 µs versus 813 µs. The combined draft differential checked 5,131,280
values, including duplicate, shuffled and boundary vocabulary IDs.

After the `panels-v2` dependencies, from a clean shell with the build
paths set, use:

```sh
sh results/build_accelerated.sh --siblings
sh results/build_accelerated.sh --context
sh results/build_accelerated.sh --vocab
sh results/build_accelerated.sh --flash
sh results/build_accelerated.sh --fork
sh results/build_accelerated.sh --test-draft
export TAIL=1 SIMT=1 TUNED=1 COMPACT=1 TREE=16 TRIM=1 WIDTH=15 POLICY=0.8
export SHUFFLE=1 PANEL=1 PANELS=7 SHORT=4096 LEXICON=16384 REPRICE=1 CARRY=20
export PATHS=3 VOCAB=1 CONTEXT_PANEL=1 MAPPED_PANEL=1
out/check_fork out/Qwen3-8B-Q5_0.gguf
out/test_draft_tiles out/Qwen3-8B-Q5_0.gguf out/dflash-b16.q4
python3 results/check_siblings.py
python3 results/accelerate.py out/HumanEval.jsonl.gz siblings-trial --flash --full
python3 results/check_requests.py out/siblings-trial --flash --compact
python3 results/verify_speedup.py out/siblings-trial
python3 results/package_speedup.py out/siblings-trial out/HumanEval.jsonl.gz
```

To try a different prompt under the same settings, run
`out/flash_server out/Qwen3-8B-Q5_0.gguf out/dflash-b16.q4 fresh`
and send one line such as
`{"task":"example","prompt":"Explain the difference between a set and a list.","cap":128}`.
The server prints a metadata header, then one JSON response per line.
Use `prefix` instead of `fresh` to retain the matching prefix of the
previous request. This experimental server uses a 1,024-position context;
the interactive `./ask` executable is measured separately.

## Accounting and correctness

* Prompt-derived code fences and signatures are guesses evaluated during
  prefill. `opening` counts matches; `accepted + rejected - proposals`
  recovers how many positions were actually proposed there.
* DFlash consumes the post-residual target states at zero-based layers
  1, 9, 17, 25 and 33. Its own context projections, KV and noncausal
  mask-block attention are separate from the target's causal attention.
  Each pass refreshes the draft cache only through verified positions.
* A branch can try a runner-up token at a low-margin position. Both
  suffixes share the common prefix, then occupy disjoint physical slots.
  Position rotation and attention use logical depths. A winning second
  path is copied back to contiguous KV and feature storage. The counters
  charge all unused positions. The test in `check_fork.cpp` compares all
  target logits with sequential evaluation of each branch, including a
  continuation after compaction.
* Speedup uses complete client wall times, excluding one startup. Cold
  rates include startup. Paired 95% intervals resample 164 whole tasks
  with replacement 5,000 times. These describe workload variation, not
  repeated-run clock variability. The 2× criteria are at most
  117.725145182 s fresh and 109.223802424 s with exact prefix reuse.
* The one-sweep bandwidth comparison uses 256.256 GB/s and 5,285,720,064
  active compact weight bytes, or 48.481 tok/s. It assumes a separate
  complete weight read per token. A verifier evaluates multiple positions
  in one pass. The projection MAC accounting counts padded tiles, not
  measured DRAM traffic or a GPU instruction counter.
