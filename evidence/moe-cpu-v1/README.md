# CPU expert arithmetic on the i7-7700K

Same Qwen3-30B-A3B-Instruct-2507 Q3_K_M, four CPU workers and
[GTX 1070 overlap policy](../moe-down-v1/) throughout. No changes to
the checkpoint, learned expert choices or CUDA placement. The
[new AVX2 kernel](../../results/moe_q3.h) reads existing 110-byte
Q3_K blocks. Each packed scale covers 16 elements. Each worker
decodes signed weights and applies the activation sign to the small
weight, so `-128` is handled as an unsigned magnitude of 128. Eight
partial sums, per-block FMA and the final reduction follow AVX2
reference order.

The control uses the b8057 CPU dot function. Mode 1 unpacks each row
once for two prompt positions assigned to the same expert in the same
request. A leftover position uses the control. Mode 2 uses the new
single-input kernel only for decode. Mode 3 combines both. No token
from another request participates. The [standalone test](../../results/test_moe_q3.cpp)
matched 73,728 outputs bitwise, including unaligned rows, zero
activations and both signs of the dominant input.

## Development

The [screen](screen.jsonl) used the [six original prompts](../../results/moe_cases.json)
in policy order 0, 1, 2, 3, 3, 2, 1, 0. Two passes gave 350 visible
tokens per mode. All IDs, texts and stops matched the [local
reference](../moe-split-v1/dev-local.jsonl). The fastest non-control
mode by external wall time was selected for the new prompts.

| CPU mode | Prompt s | Decode s | Wall s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0: reference dots | 5.716 | 10.452 | 16.185 | 21.62 |
| 1: prompt pairs | 5.045 | 10.304 | 15.366 | 22.78 |
| 2: single-input decode | 5.518 | 10.149 | 15.682 | 22.32 |
| 3: both | 5.091 | 10.178 | 15.284 | 22.90 |

Mode 3 shared unpacking on 48,024 of 58,398 prompt gate/up CPU
jobs per pass (82.24%) and ran the single-input kernel for 46,352
decode jobs. The [development audit](audit.jsonl) checked 304,152,576
projection values bitwise. The screen is selection data; even
identical paths vary between passes.

## Held-out comparison

The [trial](transfer.jsonl) used [six fresh prompts](../../results/moe_cpu_cases.json)
in order 0, 3, 3, 0, with 606 visible tokens and 732 input tokens
per policy across two passes. The [local reference](reference.jsonl)
was generated before selection. The timed control is the same split
server running the same overlap schedule with the original CPU dots.

| CPU mode | Prompt s | Decode s | External wall s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0: reference dots | 8.489 | 17.656 | 26.162 | 23.16 |
| 3: both | 7.421 | 17.553 | 24.990 | 24.25 |

Throughput increased **4.69%**. Wall time fell in both pairs
(13.190 → 12.475 s and 12.972 → 12.515 s) and on average for
each of the six prompts. Prompt time fell 12.58%; the 0.58% decode
difference is too small to conclude a sustained decode gain. Mode 3
paired 93,140 of 104,620 CPU prompt jobs per pass (89.03%). The
24-request mixed session served 1,212 visible tokens in 51.152 s,
or **17.07 tok/s** including 19.857 s of startup. Compare only
within this trial; previous overlap trials used different requests.

Every timed answer matched the local reference, including the
incorrect assignment in `tasks` (the model missed the swap). The
`counts` function passed empty, singleton, repeated-pair and negative
input checks. This is an equivalence check on a small sample.
The [separate audit](confirm.jsonl) added six microbatch boundary
requests and matched all 937,803,776 intercepted projection outputs
bitwise as well as 321 generated IDs including EOS, 12 texts and
12 stops. Tokenizer replay passed. The build and runtime hashes
are in [runtime.sha256](runtime.sha256); `out/moe-local-00baceb`
is the preserved reference executable. Source commit: `bcf9d48`.

```sh
MOE_PLACEMENT=split MOE_DISPATCH=1 MOE_PREFETCH=1 MOE_DOWN=overlap MOE_CPU_Q3=3 ./ask-moe --warm
```

## Why also measure exact zeros?

García-Carrasco, Maté and Trujillo,
[Extracting Task-Specific Submodels from Large Language Models at the
Neuron Level](https://arxiv.org/html/2612.24055v1), score individual
MLP channels by a gradient-based estimate of task importance, allocate
a global budget, and physically remove gate/up rows and matching down
columns. Their [Table 5](https://arxiv.org/html/2612.24055v1#S5.T5)
reports analytic savings for specialized models. On Qwen3-4B they
range from 18.2% to 36.5% of FLOPs at the 95% relative task-accuracy
threshold. This metric is not token agreement. [Section 3.3](https://arxiv.org/html/2612.24055v1#S3.SS3)
distinguishes slicing versus masking from the effect of pruning itself,
which changed the top token on one of 16 examples in the reported check.
[Section 8.1](https://arxiv.org/html/2612.24055v1#S8.SS1) specifies
candidate-scored tasks, dense models and no measured runtime. The
[27B experiment](https://arxiv.org/html/2612.24055v1#S5.SS5) used
a masked parent; its name-completion specialist kept that score at
1.000 but arithmetic fell from 1.000 to 0.176.

For exact Micro inference the question is narrower: how often do
aligned groups of channels contribute zero **after** the existing
Q8_K activation quantizer? The audit counts all-zero groups of
1, 4, 32 and 256 contiguous signed bytes in down inputs. It counts
only selected experts in split host banks, including GPU hits. This
is a diagnostic, not a reproduction of pruning or a claim that
zero activations permit omitting the earlier gate/up computation.

| Aligned width | All-zero groups | Total groups | Fraction |
| ---: | ---: | ---: | ---: |
| 1 | 5,106,266 | 65,175,552 | 7.835% |
| 4 | 21,843 | 16,293,888 | 0.134% |
| 32 | 418 | 2,036,736 | 0.021% |
| 256 | 0 | 254,592 | 0% |

The table uses development observations. The second audit found
zero empty blocks in another 784,992 groups of 256. This is not a
test of the authors' Fisher score. A group must be entirely zero to skip it by this
criterion. Sparse individual zeros do not translate to many empty
AVX2 vectors. A task-pruned checkpoint might serve as a proposer
with exact verification by the original model, but that would
require a separate acceptance and wall-time experiment.

## Checking the published artifact

The [archive](https://doi.org/10.5281/zenodo.25199661) is
214,210,317 bytes (Zenodo MD5 `925fe8564239b1cf21651252b34c0ffa`).
Run the [reader](check_artifact.py) on `gisp_circuits_zenodo.zip` with
Python 3.11+. It reads the saved results without running the authors'
code or redoing model inference.

```sh
python3 evidence/moe-cpu-v1/check_artifact.py out/moe-cpu/gisp_circuits_zenodo.zip
```

All 36 points in `curve_fisher_qwen.json` agree with widths reconstructed
from the removal orders, accuracies from the signs of the saved margins,
and the published FLOP convention. The largest tested cuts retaining
at least 95% of each task's parent accuracy are below. Each task has
its own mask.

| Qwen3-4B task | Channels removed | Child accuracy | Published FLOPs saved | Recounted FLOPs saved |
| --- | ---: | ---: | ---: | ---: |
| Indirect object identification | 60% | 127/128 | 36.46% | 43.96% |
| Addition | 30% | 124/125 | 18.23% | 21.98% |
| Copy colors | 60% | 50/50 | 36.46% | 43.96% |
| ARC-Easy | 40% | 117/128 | 24.31% | 29.31% |

The denominator in `code/vendor/common.py` appears to overcount
attention. `ArchFacts.flops_head` assigns `8*N*d*h` projection FLOPs
per query head, enough for Q, K, V and O. `flops_per_token` then adds
K and V per shared KV head. With the [Qwen3-4B dimensions](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json),
Q and O each project 32 heads, K and V each project eight. Counting
each multiply-add as two FLOPs gives `4*N*d*h*(32+8)` per layer.
Keeping their other conventions (128 positions, full attention products,
no vocabulary projection) reduces the parent denominator from
1,133,066,059,776 to 939,792,531,456. Removed MLP work is the same;
its share increases. Neither column measures latency.

Two separate inconsistencies concern the Llama-3.1-8B parity examples:

* `parity_fp32.json` and `parity_bf16.json` both report 458,752
  channels, but the named iterative `masks_arc_skip.json` run leaves
  229,376. Widths disagree in 28 of 32 layers. The files alone don't
  establish which widths were executed.
* `code/check_parity.py` computes `effect_of_prune.mean_margin_delta`
  against the **masked** parent (about +0.00000024 for FP32).
  Child minus original parent from the stored means is **−1.59037**.
  The top-1 comparison uses the original logits correctly: 15/16
  versus the original, 16/16 versus the masked parent.

Those fields do not enter the Qwen3-4B curve reconstruction. The
separate `scale_qwen27_fisher50.json` margins confirm 128/128 on
indirect objects and 22/125 on addition after specialization.

## Reproduction

See [build and measurement commands](../../results/moe.md).
Replay without a GPU from the repository root:

```sh
python3 results/moe_cpu.py check evidence/moe-cpu-v1 audit
python3 results/moe_cpu.py check evidence/moe-cpu-v1 transfer
python3 results/moe_cpu.py check evidence/moe-cpu-v1 confirm
```

The last two also replay the screen. Append `--verify` with the
pinned tokenizer path for independent tokenization and decoding.
Audits recompute all intercepted projections on the CPU and are
excluded from speed estimates. Each timed policy pays for prompt
processing, inference, all GPU transfers and waits, rendering, IPC
and gaps. Only visible tokens count. Each mixed session pays startup
once in the load-inclusive rate.
