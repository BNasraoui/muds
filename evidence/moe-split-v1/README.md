# Splitting Qwen3-30B-A3B expert work on the GTX 1070

Same [machine, checkpoint and pinned libraries](../moe-v1/) as the
initial pilot. This is a Micro CUDA expert kernel inside the llama.cpp
client. The router, attention, sampling, and the other layers are still
llama.cpp. The Blood 8B runtime is separate.

## A placement surprise

In the [first diagnostic](audit.jsonl), the CPU executor only saw the
23-token prompt, missing five of six requests. The check rejected that
run. For `MUL_MAT_ID` in b8057, the CUDA backend's default offload
threshold is **32** on the token dimension. When automatic op offload
is enabled the scheduler can copy selected expert weights to CUDA during
prefill even though the tensor buffers are on the CPU. See
`ggml/src/ggml-cuda/ggml-cuda.cu` (`get_op_batch_size` and
`GGML_OP_OFFLOAD_MIN_BATCH`) and `ggml/src/ggml-backend.cpp`
(`copy_experts`) at the pinned revision.

Disabling that policy (`local`, `op_offload=false`) cut prefill from
8.73 s in the [original eager run](../moe-v1/resident-26.jsonl) to
3.66 s in [this development run](dev-local.jsonl). All 180 generated
IDs including stops, texts and stop decisions matched on these six
prompts. These are single runs, not the paired transfer results.

## Dispatch

* The model routes each token to eight experts on each of 48 layers.
  For the first 26 layers, keep full banks in RAM and copy the Q3_K
  gate and up matrices of 14 frequent experts per layer to VRAM at
  startup. The [profile](profile.json) is the top 14 by prompt count
  (ties by expert ID) in the original [routing trace](../moe-v1/experts-25.routes.jsonl.gz).
  It uses no generated continuations or transfer requests.
* For each actual selection use the CPU's Q8_K input quantization.
  A separate CUDA stream handles resident hits while four AVX2 threads
  compute misses. CUDA uses signed DP4A and the CPU's eight partial sums,
  FMA sequence and final reduction order. The CPU assembles the results
  in the original routing order before the next graph node. These
  layers' down projections still run on the CPU. No experts are dropped.
* 728 additional matrices use 477.75 MiB after padding the 110-byte
  blocks to 112. The full host copy supports ordinary decoding and the
  separate bitwise checks. This is a fixed placement, not the earlier
  simulated LRU with free replacement.
* [Development audit](dev-split.jsonl): 38,946 of 97,344 gate/up
  selections used CUDA; all 74,760,192 projected values checked against
  the host implementation matched bitwise. The standalone test also
  compared 1,050,624 outputs over randomized packed weights. Timed runs
  exclude reference calculation.
* [Prompt and decode audit](check-both.jsonl) matched its
  [local reference](check-local.jsonl) on all 192 IDs, 12 texts and
  stops. All 321,085,440 projection values were bitwise identical to
  CPU recomputation, including 180 single-token steps. The six extra
  [boundary inputs](boundary.json) are 31, 32, 128, 129, 135 and 136
  tokens long to cover the automatic-offload threshold and tails of
  the 128-position prompt chunks. The development and combined audits
  overlap; their counts are not additive.

## Fresh transfer prompts

Six [new requests](requests.json), 397 input tokens including the
template, each with a fresh history. One process per run, two runs
per configuration, no warmup. The first six timed runs were automatic,
local, split prefill, split prefill, local, automatic in that order;
the first automatic measurement preceded development of the kernel.
The subsequent decode screen used the same prompts. Times below are
per six requests, averaged over runs. Throughput pools visible answer
tokens over external wall time including prompt processing, decode,
synchronization, rendering, IPC and gaps. “Cold” also charges each
process startup and model load. Audit runs are separate.

| Execution | Visible | Prompt s | Decode s | Wall s | Load s | tok/s | Cold tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Automatic (`stock`) | 314 | 10.74 | 10.93 | 21.68 | 19.14 | 14.48 | 7.69 |
| Host ops local | 316 | 5.54 | 10.94 | 16.48 | 19.69 | 19.17 | 8.73 |
| Split prefill | 316 | 4.83 | 10.80 | 15.64 | 19.85 | 20.20 | 8.90 |
| Split prefill + decode | 316 | 5.39 | 10.58 | 15.97 | 23.24 | 19.79 | 8.06 |

The split prefill runs matched both local runs on all 322 generated
IDs (316 visible plus six end tokens), six texts and six stops. Of
165,152 eligible projections, 51,052 (30.91%) ran on CUDA. Prompt
processing took 12.69% less time. The pooled whole-request rate
improved 5.38% (1.93% including startup), with lower mean elapsed time
on all six prompts. This includes the CPU tiling and dispatch changes.
There is no decode kernel change in the prefill-only run. This is a
small pilot on one machine.

During decode, 25,258 of 131,456 eligible projections (19.21%) ran
on CUDA. Both combined runs also matched every local ID, text and
stop. Their rates varied from 18.72 to 20.98 tok/s. The first run
had a longer startup (27.28 vs 19.19 s) and prefill (6.00 vs 4.77 s).
Time in decode was slightly lower on average than prefill-only, but
the complete requests were slower on average. Keep single-token
dispatch experimental; these two runs do not show a reliable win.

**Automatic is not output-equivalent.** Its two repetitions agreed,
but `schedule` and `german` differed from local. Both schedules were
wrong: the check-in deadline is 10:23, six minutes after arrival,
not nine (automatic) or eleven (local). Both translations got the
German article/case for the mill wrong. All three configurations
returned the correct station totals and the same Python `runs`
function, which passed sandbox checks for empty input, repeated and
separated runs, case, Unicode and spaces. These are smoke checks,
not a quality comparison with full-precision weights. The original
automatic path remains the default.

## Reproduce

From the Micro root, see the [client instructions](../../results/moe.md).
Replay comparisons without a GPU or model files:

```sh
python3 results/moe_split.py check evidence/moe-split-v1
python3 results/moe_split.py check-audit evidence/moe-split-v1
```

Add `--verify` with the pinned tokenizer path to verify prompt lengths
and decode the recorded IDs independently. Replaying compares recorded
counts and responses; the projection comparisons themselves require the
GPU and `audit`. The [manifest](runtime.sha256) identifies the clients:
`out/moe` from `1b91bb1` for automatic placement; `out/moe-split-auto`
for the rejected coverage diagnostic; `out/moe-local-v1` and
`out/moe-split-prefill` from `82e6e48` for the paired local/prefill
measurements; and the `*-server` binaries from `f67dedc` for the combined
audit and decode screen. The automatic client predates the
`op_offload` header field and uses the stock default.
