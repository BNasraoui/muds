# Micro — Qwen3 on GTX 1070

Run from the repository root. This experiment targets one sequence
on CUDA device 0. `./ask` has a 2,048-token context including the formatted
prompt and answer. The benchmark and experimental servers use 1,024 tokens.
Micro uses greedy decoding and the official Qwen3 0.6B, 1.7B or 4B Q8_0 GGUF, or the
[8B Q5_0 or Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF). The prebuilt CLI targets
Linux x86-64 with AVX2, F16C and FMA, and a Pascal sm_61 GPU.

```sh
./weights.sh   # downloads if missing; verifies the checksum
./ask "What is the capital of France? Answer in one word." 16
./weights.sh 1.7B
SIZE=1.7B ./ask "Explain binary search."
./weights.sh 4B
SIZE=4B ./ask --warm 256
./weights.sh 8B
SIZE=8B ./ask --warm 256
SIZE=8B QUANT=Q5_0 SPEC=auto ./ask --warm
SIZE=8B SPEC=auto ./ask --warm "Write a three-minute song about laundry."
./weights.sh 8B Q4_K_M
SIZE=8B QUANT=Q4_K_M ./ask --warm 256
SIZE=8B QUANT=Q4_K_M SPEC=3 ./ask --warm 256  # also needs ./weights.sh 0.6B
SIZE=8B QUANT=Q4_K_M SPEC=auto ./ask --warm 256
SIZE=8B QUANT=Q4_K_M SPEC=hybrid ./ask --warm 256
./out/micro out/Qwen3-0.6B-Q8_0.gguf generate 'The capital of France is' 12
printf '%s\n' 'The capital of France is' 'The capital of Germany is' |
    ./out/micro out/Qwen3-0.6B-Q8_0.gguf reuse - 8
```

`ask` applies the single-turn non-thinking Qwen3 chat template. `--warm`
keeps the weights loaded and streams each answer. In a terminal, type at
`You> ` and press Enter. An optional quoted question before or after `--warm`
starts the first answer immediately. Ctrl-C during an answer cancels it
and returns to the prompt. Ctrl-D at the prompt exits. Omit the optional number to let the model
finish naturally within the remaining context. A number such as `384`
sets a hard maximum for the answer. If generation runs out of space or
hits that maximum, Micro prints the reason on stderr, including on a cache
hit. The questions do not form a conversation. `generate` takes
an exact prompt. `reuse` accepts one raw prompt per line and returns JSON.

To stop runaway repetition, `./ask` checks for an exact repeating suffix
of at least 64 generated tokens, with at least six copies of a pattern
up to 64 tokens long. Interrupted and looping answers are not cached.
Set `MICRO_REPEAT_GUARD=0` when a long repeated pattern is intentional.
This guard is local to text generation and does not apply to the benchmark
servers or raw `reuse` measurements.

Warm and reuse modes remember 16 exact prompt/reply pairs in process
memory. An exact hit skips tokenization and all inference (`cached: true`).
It leaves the current GPU sequence intact. Otherwise Micro reuses the
common token prefix of that sequence, including any generated tokens
already processed, and recomputes the suffix. It must process at least
one token to recover logits. `reused` reports skipped input tokens.
Put stable instructions and documents first and the changing question last.
Closing the process clears both caches. If a question exceeds the remaining
input budget in `--warm`, shorten it. The session stays open.

### Speculative decoding (8B)

`SPEC=auto` or `SPEC=1` through `SPEC=7` enables a Qwen3-0.6B Q8_0 draft. Both models
stay on the card. The draft guesses up to `SPEC` tokens; one causal 8B
pass scores the confirmed token and the guesses together. Micro emits only
the matching prefix and the 8B prediction at the first mismatch (or one
bonus token if all match). It rewinds both KV caches past rejected tokens.
The target still decides every token. The two 8B checkpoints themselves
can produce different answers. Omit `SPEC` for ordinary greedy generation.
The default 8B checkpoint remains Q5_0.

`SPEC=auto` asks for one to seven guesses. If the draft's top two logits
are fewer than 1.5 apart, it stops proposing and lets 8B verify the batch
so far. The GPU finds the runner-up by rechecking the winning 256-token
group and the best scores from all other groups. Only the token and margin
come back to the CPU. When every proposal matches, the draft must process
the last accepted token and the bonus token on its next pass; a two-token
kernel avoids computing six unused positions.

`SPEC=hybrid` first searches the current prompt and accepted output for
the longest earlier match to the last four or more token IDs. If there
are at least three tokens to copy, Micro proposes up to seven directly
from history. No draft pass is needed for these guesses. On a miss it
resumes adaptive drafting from the last valid draft KV prefix. This helps
when editing text or repeating a template. An incorrect match costs a
verification pass and can slow down less repetitive tasks.

To compare draft lengths, run from `qwen-blood`:

```sh
python3 gpu/speed.py out/Qwen3-8B-Q4_K_M.gguf 128
python3 gpu/speed.py out/Qwen3-8B-Q5_0.gguf 128
SPEC=auto python3 gpu/speed.py out/Qwen3-8B-Q4_K_M.gguf 128
SPEC=hybrid python3 gpu/speed.py out/Qwen3-8B-Q4_K_M.gguf 128
```

`speed` keeps both models resident. For each question and each width it
starts at an empty KV prefix, bypasses the reply cache and compares every
generated ID against normal greedy decoding on the same checkpoint. It
times prompt processing separately, including draft prefill when enabled.
The first output token comes from prompt processing. For a 128-token
answer, the reported rate is 127 divided by the remaining seconds, including
drafting, verification, rejected guesses and KV rewinds. It excludes loading,
tokenization and printing. Set `MICRO_REPS=3` to take three timings per cell.
`out/*-speed-128.json` records IDs, timings and acceptance counts.
The `SPEC=auto` version compares ordinary, fixed-three and adaptive runs
and saves `out/*-auto-128.json`. `SPEC=hybrid` compares ordinary, adaptive
and lookup-assisted runs in `out/*-hybrid-128.json`.

**Start with `SPEC=auto` for general use.** On four additional 128-token
responses (meal ideas, a short story, a GPU explanation and Python CSV
parsing), these are total post-prefill tokens divided by total decode
seconds. Each cell covers 508 tokens, with no exact-reply hits:

| 8B target | Ordinary | Fixed 3 | Adaptive | Adaptive 8B passes |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 40.0 | 59.0 | 61.7 | 234 |
| Q5_0 | 37.8 | 55.3 | 58.9 | 234 |

Each checkpoint's generated IDs matched its own ordinary run. Q4_K_M
discarded 205 guesses in adaptive mode vs 351 with three fixed guesses.
Including both prompt passes, total time fell from 13.16 s ordinary to
9.15 s fixed and 8.77 s adaptive. The raw prompts and samples are in
`results/*-heldout-128.json` in the source archive. The original sky,
binary search and counting prompts gave 63.9, 75.2 and 125.0 tokens/s
respectively with Q4_K_M adaptive, or 55.5, 85.1 and 124.7 with Q5_0.

**Use `SPEC=hybrid` for close edits.** On the Q4_K_M proofreading
fixture, 66 predictions came directly from earlier text and were accepted
by the target. The 93-token response needed 12 target passes after
prefill instead of 92. Decode rose from 39.8 tokens/s ordinary to 111.6
adaptive and 172.5 hybrid; with prompt processing included the three
times were 2.67, 1.23 and 0.94 seconds. On Q5_0 the rates were 37.7,
110.6 and 170.8. Hybrid reduced Q4_K_M JSON conversion from 111.5 to
104.2 tokens/s and barely changed the explanation and Python tasks.
All eight hybrid outputs matched their checkpoint's ordinary token IDs.

In the original GTX 1070 sweep before the two-token draft optimization
(one 128-token generation per setting and question), Q4_K_M with SPEC=3
took 2.23 s for the sky explanation, 1.82 s for binary search and 1.47 s
for counting, including both prefills. The corresponding target-only
times were 3.26 s, 3.26 s and 3.27 s.

| Target | Question | Target alone, tok/s | SPEC=3, tok/s | Best tok/s (SPEC) |
| --- | --- | ---: | ---: | ---: |
| Q4_K_M | Explain the sky | 40.1 | 59.8 | 59.8 (3) |
| Q4_K_M | Python binary search | 40.1 | 74.2 | 76.2 (5) |
| Q4_K_M | Count from 1 | 40.1 | 93.4 | 120.5 (7) |
| Q5_0 | Explain the sky | 37.8 | 50.3 | 51.8 (2) |
| Q5_0 | Python binary search | 37.9 | 78.7 | 85.5 (5) |
| Q5_0 | Count from 1 | 37.9 | 90.0 | 117.9 (7) |

All 42 speculative answers matched the corresponding target-only IDs.
Counting is an especially favorable case: at width seven, all 111 guesses
were correct and the target needed just 16 passes after prefill. On the
Q4_K_M sky question the same width managed only 43.8 tok/s. Select the
width for the workload; these are individual prompts, not general averages.

### Measuring the one-pass bandwidth estimate on HumanEval

**Full HumanEval run, Qwen3-8B Q5_0 on GTX 1070.** All 12,048
generated IDs including stops matched across 164 paired generations.
The same 131 problems passed in each mode, the same 33 failed, and
HumanEval/81 reached the 384-token cap in both. The 164 problems
contained 29,393 prompt tokens; both runs emitted 11,885 visible tokens
including first tokens. No tasks or failures were dropped.

| Mode | Visible decode tok/s | Including prefill tok/s | Target decode passes | Pass@1 |
| --- | ---: | ---: | ---: | ---: |
| Greedy Q5_0 | 36.76 | 29.08 | 11,884 | 131/164 (79.88%) |
| `SPEC=auto` | **87.13** | **49.88** | **2,440** | 131/164 (79.88%) |

The 0.6B draft proposed 11,832 tokens; 8B accepted 9,444. This removed
79.47% of target decode passes. Decode took 134.53 instead of 318.87
seconds for 11,721 visible post-prefill tokens. Prefill took 103.73
instead of 89.84 seconds. The 2.37× decode speedup has a paired task
bootstrap 95% interval of 2.32–2.42× (adaptive 85.40–88.83 tok/s).
All 164 individual adaptive decode rates exceeded 48.48 tok/s
(minimum 55.42). This is a coding benchmark; acceptance and speed
depend on the workload.

![Paired throughput and HumanEval results](../results/Qwen3-8B-Q5_0-humaneval.svg)

`results/quality.cpp` uses the same `Micro::predict`, `decode_greedy`,
`advance` and `verify` as the CLI. Both checkpoints are warm. It resets
both KV histories for each run, bypasses the reply cache, and alternates
which mode generates first. Each task has one independent generation per
mode. The verifier only sees the current prompt and its own draft tokens.
The driver returns separate token IDs, decoded text, stop status, wall
times and target pass counts for both modes.

For the GTX 1070, CUDA reports a 4,004,000 kHz memory clock and a 256-bit
bus. Counting both transfers per clock gives 256,256,000,000 bytes/s.
For Qwen3-8B Q5_0 the 36 transformer blocks contain 4,775,215,104 bytes
of Q5_0 projections. The untied Q6_K vocabulary projection adds
510,504,960 bytes in GGUF, or 544,538,624 in Micro's GPU layout.
These figures exclude the input embedding table (only one row is read),
RMSNorm weights, activations, KV traffic and all other overhead.

| Assumed bytes streamed per token | Bytes | Nominal decode tok/s |
| --- | ---: | ---: |
| Micro projection storage | 5,319,753,728 | 48.17 |
| Compact projection storage | 5,285,720,064 | 48.48 |
| Transformer blocks with a free vocabulary projection | 4,775,215,104 | 53.66 |

These are *conditional* ceilings for one complete weight sweep per
output token. Micro shares weight loads across proposed positions and
can accept several tokens per sweep. It is possible to beat these rates
without exceeding physical memory bandwidth. There is one user sequence,
no cross-request batching, and no ground-truth token forcing.

The quality test uses all 164 [OpenAI HumanEval](https://github.com/openai/human-eval)
problems in order. This is a chat-instructed pass@1 evaluation. Each
prompt asks for one complete Python implementation with imports and no
tests, docstrings or explanation; the exact prefix is in `quality.py`.
The budget is 384 generated IDs or the remaining context, whichever is
smaller. Only the problem prompt goes to the model. The scorer extracts
the first Python code block (otherwise the whole answer), preserves
provided helpers and imports, and invokes the original `check` on the
requested function. It runs the two submissions separately under Python
3.12 in isolated bubblewrap namespaces, using seed 1070 for randomized
checks. The official reference implementations passed all 164 checks.

Rates use total visible completion tokens divided by total time, never
the mean of per-task rates. The decode numerator excludes the first token,
stop tokens and rejected proposals. Decode time includes the work spent
on stops, drafting, verification, rejection and cache rewind. The rate
including prefill also counts the first visible token and charges both
prefills for adaptive generation. Both exclude model load, tokenization,
text conversion and test execution. Bootstrap intervals resample whole
paired tasks 5,000 times; they quantify task mix, not clock variation.

To reproduce on Linux x86-64 after building Micro with `gpu/build.sh`
(same `LLAMA_SRC`, `LLAMA_BUILD` and `CUDA_PACKAGES`; `bwrap` and
`/usr/bin/python3.12` for scoring):

```sh
./weights.sh 8B Q5_0
./weights.sh 0.6B
rev=b9453e8f1865df0a0057a1383767caa400acfbcf
curl -fL "https://raw.githubusercontent.com/openai/human-eval/$rev/data/HumanEval.jsonl.gz" -o out/HumanEval.jsonl.gz
sh results/capture_neurons.sh --quality out/Qwen3-8B-Q5_0.gguf out/HumanEval.jsonl.gz
```

The runner checks the compressed dataset SHA-256 and uses exclusive
creation for `out/Qwen3-8B-Q5_0-humaneval.jsonl`. To rescore a saved
run without inference, place that JSONL in `out/` and use:

```sh
python3 results/quality.py out/Qwen3-8B-Q5_0.gguf out/HumanEval.jsonl.gz --score
```

`results/plot_quality.py` checks the paired log's digest and independently
recomputes throughput, pass totals, per-task agreement, target passes
and the compact one-sweep estimate. It also renders every task as SVG.
Run it on `out/Qwen3-8B-Q5_0-humaneval.json`, or directly on the
evidence in the unpacked source archive:

```sh
python3 results/plot_quality.py results/Qwen3-8B-Q5_0-humaneval.json
```

### HumanEval: raw prompt to returned text

For the separate parallel-draft and branching verifier experiments, see
[Whole-request inference experiments](../results/accelerated.md). The
measurements below are the reference runs for those comparisons.

The **fresh** run processed all 29,393 prompt tokens in each model. It
returned 11,885 visible output tokens in **235.450 s (50.48 tok/s)**,
4.12% above the one-sweep estimate. Counting a single 8.353 s startup
gave **48.75 tok/s**. Prompt evaluation took 102.004 s, verified
generation 133.075 s, and all other request work 0.371 s. All 12,048
generated IDs, including stops, matched the saved greedy run. The same
131 of 164 submissions passed the official checks.

| HumanEval, 164 requests | Fresh | Exact prefix reuse |
| --- | ---: | ---: |
| Prompt tokens recomputed per model | 29,393 | 23,352 |
| Both prompt evaluations (s) | 102.004 | 83.950 |
| Wall time, prompts through returned answers (s) | 235.450 | 218.448 |
| Visible output tok/s | 50.48 | **54.41** |
| Visible output tok/s charging one startup per suite | 48.75 | **52.21** |
| Tasks above 48.48 tok/s | 86 | 111 |
| Tests passed | 131/164 | 131/164 |

Exact prefix reuse saved 6,041 prompt positions per model and an
estimated 41.70 trillion scheduled 8B projection MACs (20.22%). The
prefix lengths matched independent tokenization of all 164 prompts
with both vocabularies. The suite finished 17.00 seconds sooner,
with every ID, text, stop status and verdict still identical to greedy.
Throughput was 12.22% above the compact one-sweep estimate. The 95%
task-bootstrap interval was 52.15–56.63 tok/s. The point estimate also
exceeded the 53.66 tok/s free-vocabulary-projection estimate, though
the interval includes that value.

![Time to process all prompts and return all answers](../results/Qwen3-8B-Q5_0-requests.svg)

The fresh result is an aggregate across this suite. Only 86/164
individual requests beat 48.48 tok/s. The 95% task-bootstrap interval
for request throughput was 48.34–52.66 tok/s, crossing the estimate.
Short answers leave little opportunity to amortize prompt work: the 34
tasks with fewer than one visible answer token per four input tokens
averaged 32.13 tok/s in aggregate. The 21 with at least three answer
tokens per five input tokens reached 67.40 tok/s. Bootstrap draws
resample 164 complete request intervals with replacement, 5,000 times;
the headline wall clock additionally includes the gaps between them.

`results/request_bench.py` uses a separate client process to clock the
entire sequence of 164 requests. It starts the clock before constructing
the first prompt and stops after receiving and parsing the last response.
This includes chat formatting, tokenization, both models' prompt work,
speculative generation, rejected proposals, text conversion, JSON and
pipe transfer, and gaps between requests. There is only one outstanding
request. The input file is already in memory. Test execution and writing
the benchmark logs happen afterwards. The second rate starts before
launching the server, charging one process launch and model load per
suite. It does not assume a cold OS file cache.

Both runs start with empty KV caches. **Fresh** rewinds both models to
zero on every request. **Prefix** reuses only the longest identical
token prefix of the preceding history, always evaluating at least the
last prompt token. The shared instruction in this benchmark makes prefix
reuse useful. Neither mode serves saved answers. The harness evaluates
the draft prompt explicitly before decoding, as in the paired test above;
the interactive CLI can defer that work until the first draft proposal.

For comparison against 48.4808 tok/s, the time budget for 11,885 visible
output tokens is 245.149 seconds. Prompt tokens, stop tokens and rejected
proposals never enter the numerator. The reference is the same one-sweep
**decode** estimate, with no extra allowance for reading the prompts.

The verifier also estimates scheduled 8B transformer projection MACs
from each uncached prompt length. It counts full 64-token chunks and
rounds the last chunk to the actual `project8` launch width, including
padded dot products. The final layer only computes its attention output
projection and FFN for the last position. These counts exclude attention
scores, vocabulary projection and draft computation; they describe
scheduled arithmetic, not measured memory traffic.

Verify the archived logs with Python alone. Supply the pinned HumanEval
archive as a second argument to also rerun the generated programs using
the sandbox described above:

```sh
python3 results/check_requests.py results
python3 results/check_requests.py results out/HumanEval.jsonl.gz
```

To generate new measurements in an unpacked source tree, build Micro,
download both weights and the dataset as above, and use the **archived**
greedy log as the comparison fixture. The driver checks its SHA-256;
an independently timed rerun has a different digest. Start with no
`*-requests-*.jsonl` files in `out/`, since the driver refuses to
overwrite measurements.

```sh
cp results/Qwen3-8B-Q5_0-humaneval.json results/Qwen3-8B-Q5_0-humaneval.jsonl out/
sh results/capture_neurons.sh --requests out/Qwen3-8B-Q5_0.gguf out/HumanEval.jsonl.gz
python3 results/check_requests.py out
```

## Runtime

`gpu/forward.blood` schedules 28 or 36 layers. `runtime.hpp` owns the driver
context, stream, memory and graph. `kernels.cu` implements the math. At
startup the CPU loads the vocabulary concurrently with device setup.
The GPU transposes memory-mapped Q8_0 blocks into half scales and
eight 32-bit planes, using the empty key cache as upload scratch. It joins
Q/K/V and gate/up without changing the weights. The host releases the GGUF
mapping after upload. Device buffers include float32 KV at 1,024 positions;
CUDA context and graph overhead are additional.

| Qwen3 | Layers | KV | Total explicit GPU buffers |
| --- | ---: | ---: | ---: |
| 0.6B | 28 | 224 MiB | 831 MiB |
| 1.7B | 28 | 224 MiB | 1,973 MiB |
| 4B | 36 | 288 MiB | 4,372 MiB |
| 8B Q5_0 | 36 | 288 MiB | 5,785 MiB |
| 8B Q4_K_M | 36 | 288 MiB | 5,273 MiB |

Add 831 MiB for speculation, including the draft's own KV cache.

The 8B Q8_0 file alone exceeds 8 GiB. The 5.72 GB Q5_0 release uses
five bits per weight plus half scales for the embedding and all 36 layers.
Micro keeps four nibble planes and one sign plane in VRAM, reconstructing
signed bytes in registers for Pascal's DP4A instructions. Unlike the
smaller models, 8B has a separate Q6_K vocabulary projection. The 5.03 GB
Q4_K_M checkpoint also uses Q6_K for 18 value and 18 FFN down projections.
Micro splits mixed-format Q/K/V projections into two launches writing into
one interleaved buffer. It keeps Q6_K compressed in six planes, with the
original half scale and two signed group multipliers per 32 weights.
Q4_K uses four nibble planes, group multipliers and shared half scales;
an activation sum supplies the minimum correction for each block.
There is no additional weight quantization.

The prompt uses 64-token chunks. Each warp in the large prompt kernel
computes four rows on 8B (two on Q8_0) for up to 16 tokens, sharing activation and weight
loads. Activations use signed bytes with one FP32 scale per 32 channels;
the transformer weight scales keep their original FP16 representation. After storing
the final layer's KV, only the last position of the
last chunk needs attention and FFN outputs. The GPU fuses residual addition
with RMSNorm and quantization, head normalization with RoPE and KV writes,
and SiLU gating with quantization.
Attention keeps scores and partial results in shared memory. One captured
CUDA Graph runs a decode step, including the vocabulary projection
and greedy selection. Each replay consumes the preceding token and updates
the position on device. The host reads four bytes per step for stopping
and text output. Verification reads a batch of up to eight IDs instead.

The executable uses the NVIDIA driver directly. Its local llama.cpp/GGML
libraries handle tokenization, GGUF loading and the optional reference.
Generation uses no `llama_decode`, cuBLAS, CUDA runtime library, Python
or runtime compiler. The model, NVIDIA driver and system libraries are
external to the executable.

## Build and verify

Use the [CPU prerequisites](../README.md), `uv`, a working NVIDIA driver
with `libcuda.so` and GNU binutils. The build installs isolated CUDA 12.8
headers and NVRTC in `out/cuda` unless `CUDA_PACKAGES` points to an
existing installation. It embeds one specialized cubin per model shape.

```sh
./build.sh
./gpu/build.sh
./weights.sh
model=out/Qwen3-0.6B-Q8_0.gguf
python3 check.py "$model" --gpu
python3 gpu/scale_check.py out/Qwen3-*.gguf
python3 gpu/reuse_bench.py out/Qwen3-*.gguf
```

The checks compare logits with CPU llama.cpp on common token histories,
check GPU argmax against downloaded logits, compare graph feedback with
explicit token input, replay changed suffixes and test the context limit.
GPU and CPU reductions round differently. This checks agreement on the
fixtures, not general model quality.

The source archive includes an independent 8B weight check in
`results/audit8.cpp`. It compares sampled GPU projections with scalar
dot products using GGML-dequantized rows, including the Q6_K output
matrix, and compares entire embedding rows. After the builds above:

```sh
src=${LLAMA_SRC:-$PWD/out/llama.cpp}
g++ -std=c++20 -O3 -march=native -DMICRO_GPU -I. -Iout \
  -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
  -I"${CUDA_PACKAGES:-$PWD/out/cuda}/nvidia/cuda_runtime/include" \
  results/audit8.cpp out/libmicro.a out/kernels.o -Wl,-z,noexecstack \
  -L"${LLAMA_BUILD:-$PWD/out/build}/bin" -Wl,-rpath,'$ORIGIN/lib' \
  -Wl,--no-as-needed -lllama -lggml -lggml-base -lggml-cpu -lcuda \
  -lpthread -ldl -lm -o out/audit8
out/audit8 out/Qwen3-8B-Q5_0.gguf
out/audit8 out/Qwen3-8B-Q4_K_M.gguf
```

### Exact redundancy audit

From the source archive, after building the GPU runtime:

```sh
sh results/audit.sh out/Qwen3-8B-Q4_K_M.gguf out/Qwen3-8B-Q5_0.gguf
```

`results/redundancy.cpp` samples every projection input in the actual
Blood schedule, after activation quantization, during one-token decode.
It checks all 151,936 logits bit for bit against the ordinary graph at
each position. Each format used the same seven questions, following that
checkpoint's own greedy trajectory for 127 steps each. Prompt processing
and rejected speculative branches are excluded. This is a count of input
values, not a count of multiply operations or memory transactions.

| Per checkpoint: 889 steps | Q4_K_M | Q5_0 |
| --- | ---: | ---: |
| Zero activation bytes out of 790,171,648 | 4.035% | 4.069% |
| All-zero four-byte DP4A operands | 0.2164% | 0.2178% |
| Entirely zero groups of 32 out of 24,692,864 | 0 | 0 |
| Full inputs repeated at the first QKV projection | 373 | 376 |
| Full inputs repeated at any other projection | 0 | 0 |
| Nonzero residual additions rounded away out of 262,176,768 | 25 | 24 |

The highest sparsity was at the input to the third layer's FFN down
projection (52.0% Q4, 51.8% Q5, counting layers from one). Each group
of 32 uses its own peak to scale to signed bytes, so a nonzero peak
normally maps to ±127. Most zero values share a packed word with live
values. Counting equal bytes without the associated scaling factor also
overstates reuse. Exact vector reuse compares both integers and scales,
at the same projection, within each answer.

`results/reuse_first.cpp` caches the first layer's Q/K/V before positional
rotation. It compares two uncaptured schedules, alternating the order at
each token, excluding logit downloads and including the cache lookup and
device copies. Each pair rewrites the same cache position. The experiment
uses the same saved trajectories as the audit and checks every logit bit.
On Q4_K_M, 373 hits saved 34 ms over 889 steps (22.170 s to 22.136 s,
0.15% in one paired run). This small difference does not establish a
reliable speedup, so the cache is confined to the experiment.

### Does a quiet channel stay quiet?

`results/capture_neurons.cpp` records the signed byte each feed-forward
channel contributes to the down projection, **after** SwiGLU and activation
quantization. A zero here need not be a zero in the floating-point neuron.
We fitted a fixed order on 381 decode positions (three answers), then tested
it on 508 positions from four different answers. All five checkpoints saw
the same Q4_K_M token histories. The order groups channels that are zero
together, keeping each 32-channel scale and both 16-channel Q6_K dot
products intact. The Q4_K_M checkpoint uses Q6_K here in layer 3.

The most zero-heavy layer differed by model. These are fractions of empty
four-byte operands on the four held-out histories at that layer:

| Model | Layer | Original | Fitted order |
| --- | ---: | ---: | ---: |
| 0.6B Q8_0 | 28 | 0.38% | 1.78% |
| 1.7B Q8_0 | 28 | 10.04% | 19.01% |
| 4B Q8_0 | 3 | 3.51% | 23.41% |
| 8B Q4_K_M | 3 | 9.50% | 41.20% |
| 8B Q5_0 | 3 | 9.47% | 45.38% |

Applying the Q4 order directly to Q5 layer 3 yielded 41.05%. This
transfer uses the same channel identities in two quantizations of the
same model; the smaller models each had their own fitted order.

We then froze the order and tested Q4_K_M on 36 new prompts including
1,861 input positions (with chat formatting) and 1,702 newly generated
positions. A separate 512-token random stream is excluded below. Counts
refer to distinct layer-3 channels, out of 12,288, zero on **every**
position seen so far.

| Cumulative sample | Always zero |
| --- | ---: |
| Three original answers | 2,932 |
| All seven original answers | 2,356 |
| Plus 36 new prompts and answers | 748 |
| Plus one vocabulary sweep after an English prefix | 3 |
| Plus a second sweep after a Chinese/emoji prefix | 2 |

`results/vocab_sweep.cpp` independently tries all 151,643 normal token
IDs at the next position of each fixed prefix. Each trial sees the prefix
and itself, never earlier alternatives. It evaluates only the first four
layers, stopping at layer 4's down-projection input. For each prefix,
33 sampled trials matched ordinary single-token execution byte for byte
on all four packed activation vectors, including their scales and sums.
The English sweep alone left five layer-3 channels at zero, two of which
had already been nonzero in the 36-prompt set. The two sweeps together
left indices 6488 and 11663 (zero-based) unobserved as nonzero. These
forced tokens test possibility, not frequency in natural text. No finite
sample here establishes permanent inactivity.

Of the 2,356 channels, 1,608 became nonzero on the new prompts or answers.
They were nonzero only 11,077 times in 8,394,428 channel-positions, but
at least one was nonzero at 1,010 of 3,563 positions. With an equal budget
of the first 64 positions per prompt (including the template), the six
prose prompts exposed 84, math 106, code 268, structured data 494, symbols
1,049 and multilingual prompts 1,118. Sets overlap. The inputs differ in
content as well as language and formatting.

The fixed layout raised the fraction of all-zero layer-3 groups of four
from 9.4% to 40.7% on those 36 examples. This is an opportunity to check
zeros at runtime, not a reason to delete channels. `results/test_layout.cpp`
permutes gate/up rows and down columns together, then checks pairs of
four-byte operands that share packed weight loads. On the four held-out
answers, all 77,183,488 logits per checkpoint were bit-identical to the
original with the check-all kernel. Median isolated projection times in microseconds on the
GTX 1070 (five runs, one warmup, rotating order):

| Checkpoint | Production dense | Check one pair | Check two | Check all four |
| --- | ---: | ---: | ---: | ---: |
| 8B Q4_K_M | 204.4 | 234.8 | 255.4 | 260.5 |
| 8B Q5_0 | 162.6 | 168.7 | 178.0 | 177.8 |

The production kernel was faster. These measurements cover only the
third down projection, not end-to-end token throughput.

To reproduce after the GPU build (NumPy 2, plus CUDA 12 `nvcc` for `--bench`):

```sh
q4=out/Qwen3-8B-Q4_K_M
q5=out/Qwen3-8B-Q5_0
python3 results/test_quiet.py
sh results/capture_neurons.sh "$q4.gguf" "$q5.gguf"
python3 results/neuron_study.py "$q4-neurons.json" "$q5-neurons.json"
sh results/capture_neurons.sh --challenge "$q4.gguf"
sh results/capture_neurons.sh --sweep "$q4.gguf"
python3 results/coverage.py "$q4"
sh results/capture_neurons.sh --bench "$q4.gguf" "$q5.gguf"
```

The source archive includes JSON results. The commands regenerate the raw
`.i8` traces and `.u16` permutations in `out/`. Pass smaller Q8_0 models
to the first capture and their metadata to `neuron_study.py` to compare
model sizes. The sweep and projection benchmark are 8B-specific.

### Can we skip an up row before reading it?

`results/conditional.cu` tests layers 2–4 in a separate audit executable.
For a group of 32 channels the ordinary kernel quantizes
`v[j] = SiLU(gate[j]) * up[j]` using the group's maximum absolute value.
Compute all gates and 16 up rows first. These 16 anchors are chosen from
the least frequently zero channels on the original three Q4 answers, using
the same choices for Q5. Their maximum absolute product `P` cannot exceed
the true peak. The choice of anchors affects efficiency, never permission
to skip an uncomputed row.

For each other row `w`, Cauchy–Schwarz gives `|up| <= ||w||₂ ||x||₂` in
real arithmetic. Compute row bounds once at load time from the actual
packed weights. Compute the norm of the scaled, quantized input `x` once
per token. If the upper bound on `|SiLU(gate) * up|` is below `P/256`,
the channel cannot set the peak and its scaled magnitude is at most
`127/256 < 0.5`. It rounds to zero. A GPU queue holds every remaining
row, including uncertain cases. The down projection still runs normally.

For finite model inputs the implementation allows for FP32 rounding:
integer dots and activation sums fit exactly, but the Q4_K sum-times-bias
term rounds before subtraction. Add `1e-6 * |bias|` per coefficient to
bound that error even under cancellation. Inflate the row norm by 0.1%
for the norm reductions, multiply-adds and warp sums. Use small positive
floors and fall back to computation if the anchor peak or input norm is
outside the guard range. The `1/256` cutoff gives extra margin over the
ideal `1/254`. The empirical check compares all packed bytes (including
scales and sums) and all score bits, not just winning token IDs.

Run after the Q4 capture and `--challenge` steps above, with NumPy 2 and
CUDA 12 `nvcc` (override `PYTHON` and `NVCC` if needed):

```sh
sh results/capture_neurons.sh --conditional "$q4.gguf" "$q5.gguf"
sh results/capture_neurons.sh --conditional --decode "$q4.gguf" "$q5.gguf"
```

The first command uses the 36-prompt challenge with fixed Q4 answer IDs
on both checkpoints. It compares the conditional projection, issued once
per position, with dense batched evaluation. The remaining network is
batched on both sides. The second command selects only layers that won
in the isolated timing. It warms both one-token CUDA graphs, then alternates
which runs first at each position (eight decode steps per prompt). Both
rewrite the same KV position before advancing with that model's own greedy
token. The wall time includes input and token return; prefill and diagnostic
logit copies are excluded.

The first prototype fetched anchors by index. The revised version packs
them alongside the gate at startup and computes the input norm in one
additional thread block of that projection. This audit retains the
original matrix for A/B comparison. Timings exclude this one-time setup
but include computing the bound, scheduling rows, doing the remaining
dot products, SwiGLU and activation packing. `skipped` counts avoided
up rows; `padding` counts repeated live rows for odd queue lengths.

Across 3,563 positions per checkpoint, the packed inputs to the three
down projections (164,183,040 bytes) and all 541,347,968 logits matched
the ordinary runtime exactly. Timings below are median microseconds per
single position over six paired CUDA-event trials after one warmup, using
426 sampled positions from the answer portions. Skip fractions include
both prompts and answers and use all 12,288 up rows as the denominator.

| Model | Layer | Up rows skipped | Dense gate + up + SwiGLU | Conditional |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 2 | 2.02% | 275.4 | 291.8 |
| Q4_K_M | 3 | 17.25% | 275.2 | 267.8 |
| Q4_K_M | 4 | 11.10% | 275.3 | 275.4 |
| Q5_0 | 2 | 2.02% | 319.4 | 331.6 |
| Q5_0 | 3 | 18.50% | 319.4 | 305.2 |
| Q5_0 | 4 | 11.08% | 319.4 | 315.6 |

In layer 3, after allowing for padding, the savings were 8.68M and
9.31M scalar multiply-accumulates per position respectively. The omitted
rows represent 5.02 and 6.40 MB of packed weight operands, not measured
DRAM traffic. Neither figure subtracts the work of computing bounds and
building the queue; the timings include both.

Full warmed graph replay, 288 paired steps per model, with all 43,757,568
logits bit-identical per model:

| Model | Conditional layers | Dense tok/s | Conditional tok/s | Median time saved/token | Faster steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 3 | 40.259 | 40.239 | −5.27 µs | 113/288 |
| Q5_0 | 3, 4 | 38.046 | 38.093 | 8.07 µs | 183/288 |

Millisecond-scale outliers affect the mean rates. The paired medians
are tiny next to 25–26 ms per token. The experiment demonstrates work
elimination but does not establish a material decoding speedup. The
production graph still uses dense projections.

### Screening both the gate and up projections

`results/screen.py` picks a small set of input coordinates for each layer.
It uses Q4_K_M's original three prompts and answer prefixes, separately
from the 36 challenge cases. Within each group of 32 channels, compute
the 16 least often zero channels (anchors) in full. Rank the 4,096 input
coordinates by mean squared input times mean fraction of gate-row squared
norm on the other 16 channels. Freeze these choices and reuse them on Q5.

For layer 3, the top 32 coordinates account for 31.2% of squared input
length but 98.2% of squared gate-row length on average among Q4 candidates.
The selection is layer-specific, though 19 of the top 32 coordinates
appear on all three lists. This is a weight concentration measurement,
not a measure of how much of the output these coordinates explain.

For each candidate, `results/screen.cu` computes short gate and up dot
products over those coordinates. For either projection, if `S` denotes
the selected coordinates, then in real arithmetic:

```
center = dot(w[S], x[S])
radius = norm(w[other]) * norm(x[other])
full dot lies in [center - radius, center + radius]
```

The GPU obtains the remaining input norm directly by masking out the
selected bytes. It includes the earlier rounding guards plus a term of
`0.0001 * norm(w) * norm(x)` for partial-dot and reduction errors. Given
an upper gate endpoint `h < -2`, the absolute SiLU value is bounded by
`-h * exp(h)`. Otherwise cover both the negative lobe (magnitude below
0.279) and the positive part, and also bound SiLU by the absolute gate.
Multiply by `abs(up_center) + up_radius` and apply the same `P/256` test.
Unresolved pairs go to a warp that recomputes **both** full rows in
their original order. The short dot products never become model outputs.
This skips complete row loads, not all work on that channel. Anchor rows,
short dot products, norms, queue handling and the full down projection
still cost work.

The offline sweep is a diagnostic, not the GPU's skip decision. It tries
8, 16, 32, 64 and 128 coordinates and checks each suggested skip against
the dense activation bytes. The CUDA versions use 32 and 64. Reproduce
after the earlier Q4 capture and `--challenge` (several GB of local traces):

```sh
sh results/capture_neurons.sh --screen-trace "$q4.gguf" "$q5.gguf"
OPENBLAS_NUM_THREADS=3 python3 results/screen.py "$q4.gguf" "$q5.gguf"
OPENBLAS_NUM_THREADS=3 python3 results/screen.py --controls "$q4.gguf" "$q5.gguf"
python3 results/test_screen.py
sh results/capture_neurons.sh --screen --width=32 "$q4.gguf" "$q5.gguf"
sh results/capture_neurons.sh --screen --width=64 "$q4.gguf" "$q5.gguf"
python3 results/check_conditional.py --decode --width=32 "$q4.gguf"
python3 results/check_conditional.py --decode --width=64 "$q5.gguf"
```

The raw `.gu`, `.w`, `.x` and `.i8` files are audit intermediates. The
source archive includes the frozen `screen-plan.json` and measurement
JSON instead. The challenge histories are Q4-generated for the paired
projection checks, as above. `--controls` holds the anchor choices fixed
and compares one seeded random selection with input-only, gate-weight-only
and joint rankings. All rankings use Q4 training data, including for the
Q5 tests. No bound substitutes a predicted value for a nonzero channel.

The offline matrix sweep and the CUDA implementation use slightly different guards:
the GPU also bounds the Q4 bias correction, uses DP4A for the masked input
norm and uses its own FP32 evaluation order. Report CUDA queue counts for
actual rows skipped. For width `K`, the short dots cost `2 × 6144 × K`
float multiply-accumulates; each pair skipped avoids `2 × 4096` scalar
integer multiply-accumulates. These counts do not equate the costs of
float arithmetic and DP4A. The timed stage includes both plus the bounds,
compaction, fallback, activation and packing. Timings exclude initial
weight layout preparation.

Layer 3 on the 36-prompt challenge. Percentages use all channels, including
the always-computed anchors. Times are median microseconds for gate, up,
SwiGLU and packing, sampled as in the previous experiment.

| Model | Coordinates | Full pairs skipped | Dense | Screened | Time reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 32 | 14.64% | 275.85 | 262.99 | 4.66% |
| Q4_K_M | 64 | 17.13% | 275.98 | 263.75 | 4.43% |
| Q5_0 | 32 | 19.18% | 319.47 | 288.84 | 9.59% |
| Q5_0 | 64 | 22.68% | 319.53 | 285.09 | 10.78% |

One seeded random set of 32 coordinates yielded zero skipped pairs in
the offline layer-3 check on both models. With anchor choices fixed,
ranking coordinates by gate weights alone yielded 14.58% (Q4) and 19.13%
(Q5), close to the joint ranking. This is a result for these checkpoints,
not evidence that the same coordinates or layers will work in other models.

Each of the four CUDA runs matched all 164,183,040 packed bytes and
541,347,968 logits in its corresponding dense run. The 32- and 64-wide
checks use the same positions. Layer 2 slowed down on both models; layer
4 was roughly even or slower on Q4 and saved about 2% on Q5. For the
whole graph, include only layers whose isolated times improved by over
1% and use the width saving the most total time on each model.

| Warm graph | Layers | Dense tok/s | Screened tok/s | Median paired saving | Faster steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K_M, 32 | 3 | 40.260 | 40.219 | 0.63 µs | 146/288 |
| Q5_0, 64 | 3, 4 | 38.060 | 38.074 | 25.48 µs | 196/288 |

All 43,757,568 logits in each graph comparison matched. On a separate
replay of the four `heldout-128` questions using each model's own answers,
layer 3 skipped 15.72% of pairs on Q4 and 24.24% on Q5. All 97,390,976
logits per model matched. The small graph timing differences and occasional
millisecond-scale outliers do not demonstrate a material end-to-end speedup.
The experiment is confined to `results/`.

### Projection map: all 36 layers

The two `*-map.json` files cover 253 matrices per checkpoint: separate Q,
K, V, attention output, gate, up and down weights in each layer, plus the
untied Q6_K vocabulary head. The embedding table is a lookup. The trace
records 145 distinct input sites because Q/K/V and gate/up are fused.
Layer numbers start at 1, coordinate indices at 0.

`map_trace.cpp` intercepts the real Blood schedule. It stores the scale and
32 signed bytes of each input group in channel order. `projection_map.py`
reads GGUF weights through the GGML dequantizers and reconstructs `x` from
the packed inputs. Both checkpoints replay the same Q4 histories: 468 fit
positions (three prompts with answer prefixes), 3,563 held-out positions
(36 prompts with answers) and a separate 512-random-ID sequence. Tracing
matched all 690,245,248 FP32 logits per model bit for bit against the
uninstrumented run. Q4 down-input bytes were also compared to the independent
one-token challenge trace at every layer, including the stress sequence.

For a coordinate set `S`, report the mean of `sum(v[S]²)/sum(v²)` across
rows of a matrix or across tokens of a split. This gives each nonzero
vector one vote. `weight` ranks by mean weight fraction, `input` by fit
input fraction, and `joint` by their product. Each has `top32` IDs and
fractions at widths 32 and 128 (`w`, `fit`, held-out `x`, `random`).
All rows participate, unlike the candidate-only layer-3 study above. The
plots of weight and input energy use their **own** rankings. Neither
fraction measures output accuracy or gives permission to skip work.

`recurrence.py` counts a residual-stream coordinate once per site in the
Q4 fit top 32. It excludes the different coordinate systems inside each
attention output and FFN down projection, and excludes the final head.
Across 72 sites, coordinate 994 occurred 58 times, 822 occurred 56 times
and 233 and 2276 each occurred 54 times. On average, independently ranked
Q5 lists shared 31.39/32 QKV and 31.53/32 FFN coordinates with Q4.

| Frozen Q4 coordinate sets | Q4 natural | Q5 natural | Q4 random | Q5 random |
| --- | ---: | ---: | ---: | ---: |
| 32 most frequent, QKV input | 12.26% | 12.28% | 13.68% | 13.76% |
| Per-site 32, QKV input | 14.31% | 14.32% | 16.06% | 16.12% |
| 32 most frequent, FFN input | 7.24% | 7.26% | 6.50% | 6.50% |
| Per-site 32, FFN input | 10.32% | 10.34% | 7.88% | 7.85% |

Position matters. On Q4 the shared 32 account for 90.07% of QKV and
88.96% of FFN input energy at the first position. All 36 prompts start
with the same chat-template token; these are repetitions of one state.
On 1,702 answer positions the same numbers fall to 10.46% and 6.75%.
On Q5 they are 90.07% and 88.95% at the start versus 10.49% and 6.77%
in answers. The recurring features are real, but using the single
cross-layer set in the earlier 16-anchor offline screen instead of the
layer-specific 32 yielded **zero** skips across layers 2–4 on both models.
The layer-3 local lists yielded 14.64% and 19.18% on these same inputs.

The output side also has outliers. `writers.py` reconstructs O and down
updates from the recorded quantized inputs and dequantized weights. The
largest absolute write on the chat-template start is layer 7 down, into
residual coordinate 2276: about +19,988 on Q4 and +20,017 on Q5. On answer
positions its median absolute write is only 4.15 and 4.19 respectively.
Layer 7 also writes about −4,027/−4,033 into coordinate 233 at the start.
Layers 35 and 36 write in the opposite direction at 2276. These are
individual updates, not a reconstruction of the whole residual or proof of
the features' role. The large early write and opposing late writes are
consistent with the Qwen3 result in [Sun et al.](https://arxiv.org/html/2603.05498v1#S3.SS1)
(their layers are zero-based). Even the single random sequence starts
with a large layer-7 write at 2276 (+9,477/+9,734).

Two offline screens give the method information it would normally have
to compute. `ff_oracle` uses the gate's joint coordinates for both short
dots and gives every channel the dense group's peak (reconstructed as
`127 * scale`). It tests the guarded `peak/256` criterion and checks every
suggested skip against the actual packed byte. `head_oracle` tests each
logit's upper endpoint against the known winning logit with strict `<`.
That could only preserve argmax, not the full logit array. These are
diagnostics for these rankings and bounds, **not** universal upper limits,
floating-point proofs or GPU speed measurements.

| Held-out diagnostic | Q4 32 | Q5 32 | Q4 128 | Q5 128 |
| --- | ---: | ---: | ---: | ---: |
| Layer 3 gate/up pairs passing | 14.62% | 19.07% | 19.20% | 25.24% |
| All 36 layers' gate/up pairs passing | 0.717% | 0.893% | 0.955% | 1.207% |
| Gross gate/up savings as share of all projection MACs | 0.343% | 0.428% | 0.458% | 0.578% |
| Vocabulary rows below known best | 1.091% | 1.089% | 1.596% | 1.592% |

The MAC denominator is 7,568,097,280 scalar terms per token, including the
head. Count 8,192 per gate/up pair before charging for the probes. The
rankings differ from the 16-anchor study; compare across rows of this table,
not as if switching only the peak source. Layers 2–4 supplied over 99.89%
of gate/up successes. Layers 5 and 36 supplied the remainder; 31 layers
had none. About 7% of the actual packed products were zero on either model.
Even the true peak does not close that gap. With 32 coordinates the random
stress sequence yielded just 0.142% (Q4) and 0.223% (Q5) across all layers.

At the head the fit input top 32 captured 59.17%/59.20% of held-out input
energy, yet the best 32 columns by weight captured only 2.01% of mean
row energy. Similarly, layer 3's weight top 32 captured 64.68%/64.73%
across **all** gate rows, versus a median layer of 2.49%/2.51%. A few
exceptional projections do not represent the network. The map is an
offline audit; it does not change the production schedule.

For raw Q, K, V, attention output and down dots, `tail_floor.py` asks
whether one Cauchy–Schwarz interval could pin down the FP32 result
directly. Let each weight row and each input independently remove its
largest 128 coordinates in magnitude. The product of their remaining
norm fractions lower-bounds the relative interval radius for **any**
common set of up to 128 coordinates. Across all tested rows and natural
and random inputs, even the smallest such floor was 0.00108 (Q4) or
0.00111 (Q5) times `||w|| ||x||`, at layer 7 down. This is far wider
than an FP32 rounding bin at that scale. It says nothing about a tighter
bound, exact zero operands or downstream nonlinearities and quantization.

Reproduce after `--challenge` and the original Q4 `auto-128` run with the
same GGUF files and GGML build. Allow about 9 GB for both trace directories.

```sh
sh results/capture_neurons.sh --map "$q4.gguf" "$q5.gguf"
python3 results/test_projection_map.py
python3 results/test_recurrence.py
OPENBLAS_NUM_THREADS=3 python3 results/projection_map.py "$q4.gguf" "$q5.gguf"
python3 results/recurrence.py
python3 results/tail_floor.py "$q4.gguf" "$q5.gguf"
OPENBLAS_NUM_THREADS=2 python3 results/writers.py "$q4.gguf" "$q5.gguf"
python3 results/plot_map.py
# Optional, after the earlier screen traces and width sweep:
OPENBLAS_NUM_THREADS=3 python3 results/shared_screen.py "$q4.gguf" "$q5.gguf"
```

### Can one output row be derived from another?

The `*-rows.json` audit compares all 1,552,768 rows per model, including
the head, only against rows consuming **the same input at the same site**.
Q/K/V share one search and gate/up share another. `row_search.cu` tiles
the all-pairs FP32 Gram matrix and chooses the largest absolute cosine
other than self. cuBLAS is an offline audit dependency. `check_rows.py`
checks the returned correlations in FP64. Ties and near ties can change
the selected neighbor. This searches by cosine, not by the sparsest
possible integer correction. No prompt examples determine the pairings.

The independent byte census in `duplicate_rows.py` compares full GGUF
rows including scale metadata. Only the head had exact duplicates. The
vocabulary contains 149,778 distinct
rows for 151,936 IDs on each checkpoint. One group includes token 124
and 2,157 others; another includes 134390 and one other. `row_bench.hpp`
rechecks byte equality at load time, packs the distinct rows with six
padding rows for the single-token kernel, then restores every FP32 score
through a token-to-compact index. Selection sees the original order and
ties. Each step avoids 2,152 row evaluations, 8,814,592 scalar MACs and
7,712,768 packed weight bytes before charging for the index and expansion.
The audit keeps a dense copy for comparison; this is not a VRAM measurement.

| Head on GTX 1070 | Dense µs | Compact + restore µs | Paired decode median saved | Faster steps | Dense → compact tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 2,473.53 | 2,449.43 | 28.02 µs | 278/288 | 40.275 → 40.289 |
| Q5_0 | 2,473.85 | 2,449.61 | 30.57 µs | 286/288 | 38.017 → 38.102 |

All 619,139,200 logits on 3,563 natural and 512 random recorded inputs
matched bit for bit per model. Both warmed graphs also matched every ID
and 43,757,568 logit values over 36 prompts × 8 generated steps. The
throughput means include occasional millisecond outliers; the median
saving is about 0.1% of decode time. Only single-token replay used the
compact head. Prefill and speculative verification were not changed.

#### Similar but nonidentical rows

For 31,881 Q4 and 35,093 Q5 rows, a neighbor had absolute cosine ≥0.99.
High correlation does not imply many exact four-code matches. For two
integer weight vectors in a 32-channel block, write

```
target = s * parent + c + delta         s ∈ {−1, +1}, c an integer
target_dot = s * parent_dot + c * sum(input_bytes) + dot(delta, input_bytes)
```

Choose `s,c` to maximize the number of all-zero four-byte residuals. The
input sum already exists. Q4 and Q5 residuals fit signed bytes. The GPU
keeps this reconstruction integer, then applies **the target's own**
scales, Q4 offset and ordinary FMA/shuffle order. Q6 requires separate
16-term integer sums, so sharing also needs the correct half-block sums.
The all-matrix survey counts matched terms without charging for metadata
or these extra sums. `independent_half_words` additionally allows separate
signs and offsets on each half. Only Q4 and Q5 gate/up were timed for
corrections; the head uses the simpler byte-identical path above.

With a free reference for every row, these nearest-neighbor choices could
omit 0.925%/0.929% of DP4A terms over all projections. Greedily accepting
disjoint pairs in descending order of terms saved yielded 0.309% on each.
This pairing model undercounts one-to-many opportunities like the head;
its totals and the compact-head savings are **not additive**. In layer 2
gate/up, the unconstrained Q4/Q5 shares were 24.50%/25.06%, compared with
1.53%/1.38% for a seeded random reference or 4.00%/3.40% for just a
constant per block. Disjoint pairs retained 9.17%/9.46% before overhead.

`row_bench.cu` tests layer 2. Store four bytes per block for sign, offset,
mask and stream position, and four bytes per remaining correction word.
Only use pairs whose child code bytes cover this cost (≥640 of 1,024
words omitted for Q4, ≥512 for Q5). Round the pair count down to a
multiple of four. Include all other dense rows in the same launch. The
code-byte estimates below also charge for the row order table, but do
not measure physical memory transactions.

| Gate/up | Pairs | DP4A terms omitted | Net code bytes avoided | Dense µs | Reuse µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 1,120 | 788,140 (3.13%) | 187,056 | 272.46 | 297.06 |
| Q5_0 | 2,208 | 1,499,101 (5.96%) | 1,376,116 | 316.86 | 350.79 |

Every one of 100,147,200 FP32 projection outputs per model matched dense
Micro on the same 4,075 inputs. A control that instead reduced the float
differences between block contributions and added the finished parent
output changed 46.53%/52.34% of corrected outputs at the bit level.
This is a rounding diagnostic, not a token error rate. Sparse correction
lost time even after omitting work, so it did not advance to graph testing.
Both isolated benchmarks use eight alternating CUDA-event trials of 128
positions after warmup. The production runtime stays dense.

Reproduce after `--map` from the project root with a Pascal-capable CUDA
toolkit (including cuBLAS) and NumPy. `--rows` alone does not need the
neighbor search. Keep the GPU runs serial.

```sh
models="$q4.gguf $q5.gguf"
export OMP_NUM_THREADS=3
nvcc -O3 -arch=sm_61 -shared -Xcompiler=-fPIC results/row_search.cu -lcublas -o out/row_search.so
g++ -O3 -march=native -std=c++20 -fopenmp -fPIC -shared results/row_stats.cpp -o out/row_stats.so
python3 results/test_row_reuse.py
python3 results/duplicate_rows.py $models
python3 results/row_reuse.py $models
python3 results/check_rows.py $models
python3 results/row_controls.py $models
sh results/capture_neurons.sh --rows $models
sh results/capture_neurons.sh --rows --pairs $models
```

### Reusing integer subexpressions across unrelated rows

At a fixed input position, two rows with the same four signed integer
weight codes have the same DP4A contribution, even when the rows have
different scales. Eight codes can similarly share two instructions.
`subdots.cpp` counts all 1,892,024,320 aligned four-code terms and all
946,012,160 aligned eight-code terms per model, merging rows only at the
same input site and offset. The count includes the head before duplicate
removal. It never joins Q6_K's separately scaled 16-term halves. It uses
whole integer keys with equality checks, not just hash matches.

Fraction of terms removable by computing each distinct pattern once:

| Model / width | 2 consecutive rows | 32 | 128 | 1,024 | All rows at site | All, with sign and shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 / 4 | 0.052% | 0.423% | 0.817% | 2.438% | 16.708% | 57.154% |
| Q5 / 4 | 0.068% | 0.454% | 0.756% | 1.465% | 4.323% | 30.751% |
| Q4 / 8 | 0.043% | 0.281% | 0.444% | 0.744% | 1.149% | 1.291% |
| Q5 / 8 | 0.055% | 0.312% | 0.468% | 0.736% | 1.096% | 1.106% |

Groups of consecutive rows start at row 0 in the original projection.
`global` is the count beyond the first occurrence at each offset.
`topK` instead counts all occurrences of the K most frequent patterns.
`fits8` and `fits16` count offsets whose distinct patterns fit in that
many index bits. The sign/shift column allows `b = ±a + c` per fragment:
one can recover its dot as `±dot(a,x) + c*sum(x)` using **that fragment's**
input sum. This extra work, the sign and offset, lookup and storage are
not charged in the census. For instance, forming one sum per input offset
with DP4A against four ones costs 222,208 more DP4As per token across
all sites, followed by per-reference reconstruction. The 57.154% Q4
figure is a count of equivalent fragments, not a net instruction saving.
The GPU experiment uses literal matches only.

The alternative eight-code grouping pairs DP4A operands `j` and `j+4`
from the same packed low-nibble word. Excluding Q6_K rows from both
counts because their halves need separate sums, adjacent → packed reuse
is 1.3056% → 1.3057% Q4 and 1.0628% → 1.0625% Q5. Matching the storage
layout made very little difference. On the full adjacent census, **88.6%
and 87.5%** of all repeated eights came from gate/up in layers 2–5.
Excluding those four sites and the head, only 0.0123% Q4 and 0.0196% Q5
of eight-code terms repeat, versus 16.20% Q4 and 2.83% Q5 for fours.

Related strategies include [UCNN](https://arxiv.org/abs/1804.06508)
(common activation sums across filters) and
[LUT-GEMM](https://arxiv.org/abs/2206.09557) (lookup tables of binary
weight combinations). Here the dictionaries contain the actual repeated
multi-bit codes, with integer activations and Micro's existing scales.

#### A table for just the most repetitive rows

The strongest site on both checkpoints is gate/up in layer 2. Across all
24,576 rows the 8-code repeat fractions are 32.98% Q4 and 30.79% Q5.
Rank each row by the sum of log frequencies of its 512 eight-code
fragments at their respective input positions. Among the top 4,096 rows,
the same fractions reach 89.84% and 87.25%. This ranking only reads
weights. It is fixed for every token and used at all tested widths.

`subdot_controls.py` shuffles every scalar column independently,
preserving its histogram exactly, then recomputes the ranking. In layer 2,
eight-code reuse among the top 4,096 falls to 0.06% Q4 and 0.30% Q5.
Randomly selecting 4,096 real rows instead yields 23.02% and 21.73%.
Farther into the model, many four-code matches look incidental: across
all layer-18 gate/up rows Q4 gives 27.68% before shuffling and 26.95%
after. Almost no eight-code terms repeat there.

`subdots.py` makes one dictionary per aligned position. Rows reference
exact signed codes using 16-bit indices relative to a 32-channel group.
`row_bench.cu` computes the dense remainder with the production kernel,
fills each table from the current quantized input, sums the referenced
integers, and applies each row's original scales, Q4 minimum correction,
FMA order and shuffle tree. The output is restored to model order. Each
dictionary is padded to 32 entries so the threads in a warp read the
same input segment. All reported DP4A savings charge for padding.

The global version stores subtotals in GPU memory (16-bit integers
through width 16, 32-bit for width 32). The shared version assigns one
thread block to each of the original 32 reduction lanes. Each builds
four tables in turn in shared memory and consumes them across all
selected rows immediately. It transposes the indices and scale metadata
at setup, then transposes partial outputs back for the original final
reduction. At 6,144 rows the largest tables exceed the shared configuration,
so this case was tested only in global memory.

`--overlap` runs the shared table kernel on a second stream alongside the
dense remainder, joining before the final reduction. `--compact` instead
keeps the serial shared-memory schedule, launches the heaviest lanes first,
and packs eight codes in four or five bytes. Four 12-bit references and
the original 16-bit scale metadata occupy a single 64-bit load. For
4,096 rows the indices are relative to each fragment rather than the
entire group. The setup checks the ranges before packing.

Median time for **all** gate/up rows, in µs on the GTX 1070. Each variant
was paired with its own dense run; the dense column below is from the
compact run. Times include the dense remainder, building and using the
table, final reduction and output reordering. Packing weights and ranking
rows are offline. Each column uses eight alternating CUDA-event trials
of 128 inputs after warmup.

| Model / layer | Width | Selected | Dense | Global | Shared | Overlap | Compact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 / 2 | 8 | 2,048 | 272.34 | 298.61 | 277.71 | 283.55 | 273.90 |
| Q4 / 2 | 8 | 4,096 | 272.38 | 332.36 | 281.37 | 284.48 | 276.32 |
| Q4 / 5 | 8 | 2,048 | 272.77 | 302.04 | 277.67 | 284.55 | 274.26 |
| Q5 / 2 | 8 | 2,048 | 316.90 | 344.71 | 318.72 | 324.32 | 317.88 |
| Q5 / 2 | 8 | 4,096 | 316.86 | 375.68 | 317.93 | 324.06 | **308.70** |
| Q5 / 5 | 8 | 2,048 | 316.98 | 342.06 | 317.85 | 324.54 | 316.89 |

Of 2,097,152 eight-code fragments in the selected layer-2 Q5 rows,
267,463 are distinct. With padding, computing 275,488 subtotals instead
avoids **3,643,328 DP4A instructions (14.48% of this projection)**.
The compact representation saves 5,827,160 logical weight bytes after
charging for codes, indices, row order, position and base arrays. Scale
metadata is needed either way. This counts neither runtime scratch nor
actual memory transactions; the audit retains the original dense weights.
All eight paired trials improved by 8.07–8.20 µs (2.57% median time
reduction). Four-code reuse on the same rows exceeds 96%, but a 16-bit
reference already costs as much as four Q4 codes. The shared four-code
version took 300.02 µs Q4 and 331.19 µs Q5. The most aggressive global
eight-code plan (6,144 rows) removed 20.60%/20.05% of the projection's
DP4A work but took 379.07/408.06 µs.

All 27 plans per model (9 global, 8 shared, 6 overlap, 4 compact)
matched all 100,147,200 FP32 outputs bit for bit per plan on 3,563
natural positions and 512 random positions. `--graph` picks the biggest
time saving per layer, including near-ties up to 1% slower, and runs
both layers together in a second warmed single-token graph.

| Compact graph | Table rows in layers 2 / 5 | DP4A work removed across model | Median µs saved | Faster steps | Dense → reuse tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 2,048 / 2,048 | 0.203% | −19.28 | 23/288 | 40.264 → 40.264 |
| Q5_0 | 4,096 / 2,048 | 0.291% | +0.09 | 148/288 | 38.071 → 38.032 |
| Q5_0, layer 2 only | 4,096 / 0 | 0.193% | +2.43 | 182/288 | 38.072 → 38.071 |

The means include millisecond outliers. Each graph matched all 288
greedy choices and 43,757,568 logits bit for bit over 36 prompts × 8
steps. `--winners` requires at least 1% isolated time reduction, leaving
only layer 2 on Q5. Its median paired saving was about 0.009% of the
decode step and mean throughput was essentially flat. These kernels
remain confined to the audit executable.

Reproduction after `--map` and building `out/row_stats.so` as above.
The previous nearest-neighbor search and cuBLAS are not needed here.

```sh
models="$q4.gguf $q5.gguf"
export OMP_NUM_THREADS=4
g++ -std=c++20 -O3 -march=native -fopenmp -fPIC -shared results/subdots.cpp -o out/subdots.so
python3 results/test_subdots.py
python3 results/subdots.py $models
python3 results/subdots.py --packed $models
python3 results/subdot_controls.py $models
python3 results/check_subdots.py --build $models
sh results/capture_neurons.sh --subdots $models
python3 results/check_subdots.py --shared $models
python3 results/check_subdots.py --overlap $models
python3 results/check_subdots.py --compact $models
python3 results/check_subdots.py --compact --graph $models
python3 results/check_subdots.py --compact --winners "$q5.gguf"
```

#### Rearranging coordinates to create more repeated fragments

`dot_order.py` works on integer codes alone. Every output at a site uses
the same coordinate order within a 32-input scale group (16 for Q6_K).
It compares the original order with a seed that groups columns by their
number of equal-code row pairs. Starting with the smaller dictionary,
it tries 96 exchanges per group, changing only two fragments at a time.
Literal fours, sign/shift fours and literal eights are optimized separately.
Each trial counts all rows, with a seeded random permutation as control.
No input trace or prompt participates in choosing the order.

The 15 sites per model are gate/up in layers 2–5, 18, 36; down in
layers 1–5, 7, 18; and QKV and attention output in layer 18. These are
targeted samples, not estimates for the entire network. Selected results
for literal four-code reuse across all rows:

| Site | Q4 original / random / learned | Q5 original / random / learned |
| --- | ---: | ---: |
| Layer 2 gate/up | 55.59 / 55.62 / 56.44% | 44.36 / 44.37 / 44.90% |
| Layer 18 gate/up | 27.68 / 27.67 / 28.01% | 3.97 / 3.97 / 4.17% |
| Layer 2 down | 4.35 / 4.30 / 19.31% | 24.16 / 24.28 / **45.04%** |
| Layer 3 down | 3.94 / 3.98 / 14.74% | 24.04 / 24.05 / **43.73%** |
| Layer 4 down | 0.40 / 0.37 / 2.14% | 5.58 / 5.59 / 17.05% |
| Layer 18 down | 6.09 / 6.09 / 6.64% | 0.66 / 0.67 / 0.87% |

The Q4 checkpoint uses Q6_K down in layers 2–4. Layer-2 Q5 down also
went from 0.42% to 15.03% reuse for eights and from 46.90% to 60.48%
for sign/shift fours. Those are distinct layouts, not additive gains.

To check whether the small gains on later gate/up weights were merely a
weak search, `--bounds` enumerates all 35,960 four-coordinate subsets
in each of two seeded groups in layers 2, 3, 18 and 36. For every
coordinate, take the minimum distinct count among subsets containing it.
Sum these minima and divide by four, rounding up. This lower-bounds the
dictionary size for any partition, since a chosen subset charges its
cost to four coordinates. It can be optimistic if the best sets overlap.
Across the four sampled groups in layers 18 and 36, original → learned
→ upper bound for literal Q4 reuse was 27.83 → 28.17 → 29.84%; for
sign/shift it was 80.93 → 81.13 → 81.98%. Q5 gave 4.25 → 4.46 → 5.84%
and 43.90 → 44.23 → 46.31% respectively. These bounds apply only to
the sampled groups and this sharing rule.

**GPU gate/up.** Keep the same selected rows as before. Search the
selected subset for 768 exchanges per group, minimizing padded eight-code
entries first, then unpadded entries. The GPU rearranges the input bytes
once in shared memory for the table rows. The dense rows read the
original layout. All times include this work. Each variant matched all
100,147,200 dense FP32 outputs on the 4,075 evaluation positions.

| Site / rows | Padded entries, original → learned | Dense µs | Original table µs | Random µs | Learned µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4 L2 / 4,096 | 221,184 → 189,152 | 272.49 | 276.54 | 276.69 | 275.99 |
| Q4 L5 / 2,048 | 108,032 → 90,144 | 272.78 | 274.36 | 273.59 | 273.22 |
| Q5 L2 / 4,096 | 275,488 → 240,576 | 316.92 | 308.78 | 309.60 | **308.47** |
| Q5 L5 / 2,048 | 114,944 → 98,144 | 316.99 | 316.82 | 316.15 | 315.56 |

Dense times are paired with the learned layout. Layer-2 Q5's 12.67%
smaller table saves 69,824 more DP4A operations, only 0.28% of the
projection. In warmed graphs the learned Q5 layers 2 and 5 together gave
38.067 → 38.069 tok/s (+1.11 µs median saving). Q4 layer 5 alone gave
40.250 → 40.251 tok/s (−11.99 µs median saving). Each matched all 288
greedy IDs and 43,757,568 logits. Neither materially changed throughput.

**GPU down.** For each group of 32, use dictionaries for the four
four-code fragments with fewest distinct entries, and keep the other
16 codes densely packed in Q5. The GPU constructs the tables in shared
memory, adds the four lookups to the four remaining DP4As, and then
uses the original row scale, FMA order and warp reduction.

| Q5 down | DP4As removed | Dense µs | Byte table µs | Packed table µs | Net bytes saved, packed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer 2 | 4,979,269 (39.57%) | 162.60 | 167.95 | 164.42 | 2,991,020 |
| Layer 3 | 4,678,357 (37.18%) | 162.88 | 174.35 | 171.39 | 2,238,740 |

The packed variant stores each dictionary weight at five bits and
reconstructs the DP4A operands in registers. Byte counts include order,
offsets, references, scales, dense remainders and dictionaries. They
exclude scratch and the audit's duplicate copy of the dense weights.
Each variant matched every bit of 16,691,200 outputs per layer on 4,075
positions. Even packed, the lookup and reordering path took 1.12% and
5.22% longer than dense, so neither down variant advanced to graph replay.

Reproduce after the subdot census above. Use NumPy and a Pascal-capable
CUDA toolkit, as for the other row audits.

```sh
python3 results/test_dot_order.py
python3 results/dot_order.py $models
python3 results/dot_order.py --bounds $models
python3 results/check_subdots.py --reorder --build $models
sh results/capture_neurons.sh --subdots --reorder $models
python3 results/check_subdots.py --reorder --graph $models
python3 results/dot_order.py --down "$q5.gguf"
python3 results/check_subdots.py --down "$q5.gguf"
python3 results/check_subdots.py --down --packed "$q5.gguf"
```

#### Joint activation and weight layouts

On the layer-3 Q5 down projection, the earlier weight-only arrangement
had 43.73% repeated four-code terms and 39.93% empty four-byte inputs on
held-out natural positions. Their union was only 53.87% of the work:
the same fragments often had both properties. The correlation between a
fragment's distinct code count and its input's zero frequency was −0.850.
On the Q4 checkpoint (Q6_K at this site) it was −0.744. The corresponding
layer-18 correlations were near zero. `*-subdots-overlap-map.json` gives
these diagnostics for down in layers 1–5, 7 and 18. They count every
four-code fragment independently; the kernels below have stricter rules.

For layers 2 and 3 of Q5, `joint.cpp` and `joint.py` fit two groups of
eight inputs per 32-channel scale. The other 16 channels always run
dense. A live group of eight needs two exact four-weight tables and two
12-bit indices per output row. The offline cost for each group is

```
nonempty_fit_positions * (3 * output_rows + 2.5 * (distinct_left + distinct_right))
```

This estimates logical payload bytes, excluding the fixed dense half.
Start from four candidate arrangements: weight-only, its four selected
quartets sorted by activity, a co-zero layout, and zero frequency with
weight magnitude breaking ties. Pick a feasible seed per scale and make
two shuffled passes over coordinate exchanges. Keep improvements within
the shared-memory budget. All choices use only the weights and 468 fit
positions. The search never moves a coordinate across a scale boundary.

At runtime each thread block works on a single reduction lane, so the
threads agree on both zero checks. If all eight input bytes are zero,
skip the entire group's table construction, index reads and consumption
across 4,096 outputs. One nonzero byte restores the whole group. Keep the
scale with the unconditionally loaded weights and use Micro's normal
integer totals, FMA sequence and final shuffle reduction.

| Q5 down, joint layout | Zero skipping alone | Reuse alone | Overlap | Combined | Combined, random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer 2 | 16.68% | 40.70% | 13.78% | 43.60% | 43.10% |
| Layer 3 | 37.66% | 38.19% | 28.95% | 46.90% | 45.64% |

These are fractions of dense DP4A operations avoided, counted from the
actual bytes and distinct counts. The first four columns use 3,563
positions over 36 held-out prompts; the last uses 512 random tokens.
Layer 3 ranged from 45.64% to 47.37% across the 36 prompts. **All 98**
of its groups of eight that were silent throughout fitting came back on
at least once in the natural cases. Omitting those weights permanently
would have been incorrect.

**Controls.** With the same two skippable groups and table rule, the
weight-only ordering removed 41.22% / 43.59% of the work in layers 2 / 3.
The activation-only ordering scored 42.22% / 45.69% analytically, but its
largest tables exceeded the kernel's shared storage. For the skip-only
control each live group instead reads eight exact Q5 weights per row.
That needs no dictionary, so the output rows can be split across more
thread blocks without building the same table multiple times. The smaller
tiles use 256 threads, two or four output rows per thread, preserving the
same final reduction. This differs from the earlier zero checks in
`skip.cu`: here a whole thread block agrees on the skip and each group
has independent weight and sign planes.

| Q5 down, 32 thread blocks | Dense µs | Skip only µs | Share only µs | Both, weight layout µs | Both, joint layout µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer 2 | 162.65 | 173.64 | 215.13 | 197.61 | 172.86 |
| Layer 3 | 162.90 | 134.89 | 222.22 | 158.58 | 131.68 |

The two single-shortcut columns use the joint layout. Dense is the run
paired with the last column. These comparisons use eight alternating
CUDA-event trials of 128 positions after warmup, including rearrangement
and final reduction. Every variant checked 16,691,200 FP32 output values
bit for bit on all 4,075 positions. Layer 3 saved 19.16% of stage time.
Replaying just this substitution in a warmed graph saved a median 25.51 µs
per decode step (273/288 wins, 38.073 → 38.108 tok/s).

| Fastest skip-only kernel | Layout | Dense µs | Skip µs | Time saved |
| --- | --- | ---: | ---: | ---: |
| Layer 2 | Joint | 162.61 | 151.97 | 6.55% |
| Layer 3 | Co-zero | 162.86 | 119.71 | 26.50% |
| Layer 4 | Co-zero | 162.57 | 137.18 | 15.62% |

All three used two rows per thread. Together they avoided an average of
40.28 million scalar MACs per position across all 4,075 recorded inputs.
They sped up 283/288 paired full decode steps, with a median saving of
72.68 µs (0.277% of the dense step). Mean throughput was 38.096 → 38.161
tok/s. These results are for the experimental Q5 single-token graph.

`--mixed` selects the fewest DP4As among variants faster than dense
in their own isolated trials, breaking ties by paired time saved. This
keeps layer 3's joint tables and uses skip-only in layers 2 and 4. It
removes 45.06 million scalar MACs per position across the same evaluation
set, or 0.595% of all projection MACs including the vocabulary head.
It was faster in 285/288 pairs, with median saving 54.31 µs (0.207%)
and mean throughput 38.066 → 38.154 tok/s. Each of the three graph
comparisons matched every greedy ID and 43,757,568 logits bit for bit.
The mixed layout removed the most arithmetic; the skip-only treatment
saved the most median time relative to its paired baseline. None of
these paths is enabled in the production runtime.

Reproduce after preparing the down plans above. The two `--coverage`
commands read the frozen orders, including the Q5 joint plans.

```sh
g++ -O3 -march=native -std=c++20 -fopenmp -fPIC -shared results/joint.cpp -o out/joint.so
python3 results/test_joint.py
python3 results/joint.py "$q5.gguf"
python3 results/joint.py "$q5.gguf" --controls
python3 results/joint.py "$q4.gguf" --coverage
python3 results/joint.py "$q5.gguf" --coverage
sh results/capture_neurons.sh --joint "$q5.gguf"
python3 results/joint.py "$q5.gguf" --graph
python3 results/joint.py "$q5.gguf" --controls --bench
python3 results/joint.py "$q5.gguf" --controls --graph
python3 results/joint.py "$q5.gguf" --mixed
```

#### Do later layers undo earlier writes?

`map_trace --states` records the actual FP32 residual after each fused
addition, just before its normalized projection input is consumed. There
are 73 boundaries: the embedding, then attention and FFN writes in each
of 36 layers. The final boundary feeds the vocabulary head. Every captured
batch is paired with an uninstrumented pass, comparing all logit bits.

`results/reversals.py` compares every pair of boundaries bitwise, including
signed zeros. For a diagnostic score, let `d` be the difference between
successive recorded states, computed in double precision. For selected
writes the cancellation score is

```
1 - squared_norm(sum(d)) / sum(squared_norm(d))
```

Equal and opposite updates score 1, orthogonal ones score 0, and reinforcing
ones score below 0. This measures cancellation relative to the updates
themselves, even when they are small compared with the incoming state.
Rank by mean per-position score on 468 fit positions only. Search both
pairs and contiguous spans of two or more writes, then repeat with full
layers as the unit. The per-token maximum over candidates is an optimistic
diagnostic that requires seeing the outputs first.

`results/bypass.cpp` replays each fixed removal throughout a history.
Start at the recorded input to the first removed write, omit its actual
work, then recompute every retained sublayer, including the K/V cache
for each retained attention layer. Compare against saved unmodified logits
on identical token histories. The empty removal starts at the embedding
and checks this replay independently. A changed next-token choice here
is a disagreement with dense Micro, not a task accuracy measurement.
JSON write and layer indices are zero-based. Write `2*i` is attention,
`2*i+1` is the FFN.

**Results.** On each checkpoint, none of 11,939,004 within-position
boundary comparisons returned to exactly the same 4,096 FP32 values.
Both fits chose the FFNs of layers 35 and 36 as the strongest pair
of writes. The best contiguous write span, full-layer pair and contiguous
full-layer window all selected the same two complete layers, so those
three interventions share one replay. Even choosing a different pair
of whole layers *after* seeing each token, no held-out position reached
99% cancellation.

| Mean cancellation for layers 35 + 36 | Fit | Natural prompts | Answer positions | Random tokens |
| --- | ---: | ---: | ---: | ---: |
| Q5_0 | 56.28% | 18.92% | 54.52% | −46.31% |
| Q4_K_M | 55.85% | 18.71% | 53.39% | −45.38% |

The sign reversal on random inputs matters: on average the very same
two layers reinforce each other there. Their score is not a percentage
of removable operations.

Decomposing the numerator by coordinate revealed that the strongest
reversal is highly localized. Both fits independently ranked coordinates
2276, 1838, 2421 and 1781 highest for layers 35–36. Recompute the score
after excluding just those four coordinates from both updates: the
answer-position mean becomes **−1.48% Q5 and −1.68% Q4**. For the two
FFN writes alone, the fourth coordinate changes to 2007 and the remaining
score is −9.16% / −9.28%. This diagnostic removes dimensions from the
measurement only.

`--patch` measures the separate effect on predictions. In the final
residual, replace those four coordinates with their values before layer
35, or do the reverse and retain only those four changes. Recompute
final RMS normalization, activation quantization and all vocabulary
scores. A seeded set of four other coordinates provides a control.
Restoring the entire input must reproduce the complete two-layer bypass
statistics case by case.

| Removed throughout the history | Q5 changed predictions, natural / answer | Q4 changed predictions, natural / answer |
| --- | ---: | ---: |
| Layer 35 | 617 / 187 | 653 / 213 |
| Layer 36 | 807 / 258 | 858 / 280 |
| Layers 35 and 36 | 1,467 / 524 | 1,464 / 518 |
| FFN 35 | 587 / 162 | 612 / 166 |
| FFN 36 | 641 / 211 | 627 / 205 |
| Both FFNs | 911 / 354 | 916 / 346 |

The 3,563 natural positions include 1,702 answer positions. The latter
count predictions *after* consuming an answer token from the recorded
history. Each nonempty removal changed the logits at every position,
including the separate 512 random positions. The dense replay matched
all 619,139,200 held-out logits per checkpoint. Removing both complete
layers changed at least one answer-position prediction in all 36 prompts
on both models. Where the answer predictions differed, the new winner
averaged 9.03 (Q5) / 8.93 (Q4) logits below the original winner under
dense Micro. The disagreement extends well beyond near ties.

| Final residual patch | Q5 answer flips / 1,702 | Q4 answer flips / 1,702 |
| --- | ---: | ---: |
| Undo four seeded control coordinates | 4 | 8 |
| Undo the four strongest cancellation coordinates | 13 | 15 |
| Keep only those four changes | 518 | 506 |
| Undo all changes from the two layers | 524 | 518 |

The four coordinates explain the reversal score but keeping their
changes alone recovers little of the original prediction agreement.
Even the four-coordinate rollback changes logit bits at every position.
The learned final RMSNorm gains on 2276 and 1838 are the smallest two
in the model's final norm: 0.0000963 and 0.0001497 in magnitude, compared
with a median of 2.0. They still contribute to the shared RMS denominator.
Scale both full-layer updates by the learned final gains before measuring
cancellation and the answer-position scores change from +54.52% to
**−20.38%** on Q5 and from +53.39% to **−20.68%** on Q4. The shared
inverse RMS cancels in this ratio. This is a diagnostic before packing
and the vocabulary projection; the patch trials above run both.

Related work: [LLM Layers Immediately Correct Each Other](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cb574f092013f886fe0b93d295aa402e-Abstract-Conference.html)
reports selective correction of residual features. [ShortGPT](https://arxiv.org/abs/2403.03853)
and [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887)
study approximate layer pruning. Their task metrics and our bitwise
equivalence test answer different questions.

After `--map`, using the same build environment and NumPy interpreter:

```sh
sh results/capture_neurons.sh --states "$q5.gguf" "$q4.gguf"
OPENBLAS_NUM_THREADS=2 python3 results/reversals.py "$q5.gguf" "$q4.gguf"
PYTHONPATH="${LLAMA_SRC:-out/llama.cpp}/gguf-py" python3 results/reversals.py --directions "$q5.gguf" "$q4.gguf"
sh results/capture_neurons.sh --bypass "$q5.gguf" "$q4.gguf"
python3 results/reversals.py --patch "$q5.gguf" "$q4.gguf"
python3 results/test_reversals.py
```

The two temporary FP32 files in each map directory take about 8.2 GB
per checkpoint. The summarized reports use `*-reversals*.json`.

#### Which writes reach a consumer?

`results/consumers.cu` rolls back each aligned group of four, eight and
32 coordinates of each of the 72 residual writes separately. It runs
the original FP32 reduction tree again, including every coordinate in
the RMS denominator. For the next projection input to be certified
unchanged it requires both an identical inverse RMS and identical scale
bits and bytes in the affected quantization group. Other groups then
receive identical inputs. This is sufficient, not necessary, and the
residual itself still reaches later additions. It cannot authorize
deleting an upstream write by itself.

The unmodified CUDA path matched all 41,868,288 recorded scale groups
per model. On 1,702 answer positions, holding scales fixed made 3.11% of
individual changes look invisible. With the actual normalization and
packing, only **8 Q5 / 10 Q4** of 62,742,528 aligned octets per model
passed the sufficient test. No aligned group of 32 passed, even including
the fit and random positions. The chat opener accounted for 30,708 of
the 30,724 Q5 hits on natural inputs (31,140 of 31,157 on Q4).

There is also a structural case. In a prompt-only chunk the final
layer's keys and values must survive for later attention, but queries
are only used at positions producing predictions. `results/queries.cpp`
tests a compact K/V bank alongside the original projections. In the
final prompt chunk it evaluates one query using the original row stride.
Normal one-token decode and all speculative verification positions
retain their queries. The audit checks every retained last-layer KV
element, the next-token logits, and eight following verifier outputs.
Its isolated timings include the original rotation and cache-write
kernel, even for the unused query slots. These experiments are separate
from the HumanEval driver.

Across the 36 histories and one random sequence, each checkpoint skipped
4,038 of 4,075 final-layer queries, avoiding 67,746,398,208 scalar MACs.
All 8,345,600 checked K/V floats and 50,594,688 logits per checkpoint
matched bitwise, as did the greedy IDs. Median CUDA-event times for the
last QKV projection plus rotation/cache stage, in µs:

| 64-token chunk | Q5 dense → live queries only | Q4 dense → live queries only |
| --- | ---: | ---: |
| KV only | 701.51 → 261.75 | 756.25 → 309.82 |
| One prediction | 700.01 → 318.69 | 754.92 → 361.41 |

Only this prompt stage benefits. The standalone audit allocates a second
packed bank for the last K/V rows to keep the reference path available.

After `--map` and `--states`, use the same compiler environment:

```sh
sh results/capture_neurons.sh --consumers "$q5.gguf" "$q4.gguf"
sh results/capture_neurons.sh --queries "$q5.gguf" "$q4.gguf"
python3 results/test_consumers.py
```

### Where decode time goes

Build `results/profile8.cpp` in place of `results/audit8.cpp` above, changing
the output to `out/profile8`. Pass one checkpoint path. It measures the
median of eleven CUDA event intervals after a warmup, at a fixed prefix.
The isolated projection time reissues the matrix kernels without the rest
of the forward pass, so its ratio to full time is an estimate. For an
independent large-buffer read benchmark, use CUDA Toolkit 12.8:

```sh
nvcc -O3 -arch=sm_61 results/bandwidth.cu -o out/read-bandwidth
out/read-bandwidth
```

At 96 cached tokens, 8B Q4_K_M takes 24.96 ms for one ordinary step.
The projections take 23.21 ms alone, about 93% of the full time. They
stream 4.851 GB per pass (excluding the input embedding table), or
209 GB/s in isolation. Q5_0 streams 5.320 GB in 24.68 ms, or 216 GB/s.
These are effective rates calculated from packed weight bytes, not DRAM
counter measurements. The Q4_K_M target verifies two, four or eight
positions in 25.18, 27.89 or 36.20 ms, respectively, before draft cost.
With 512 cached tokens the same batches take 26.38, 30.54 and 40.57 ms.
The first extra position costs little; beyond that, more computation and
KV reads cut into the benefit of sharing weight reads.

The 1 GiB streaming test measured 206–215 GB/s across its three read
patterns. The draft's two-token step at depth 96 fell from 7.24 ms to
4.49 ms with the dedicated kernel. At depth 512 it fell from 8.11 to
5.53 ms. All 128 tested pairs had identical logits to sequential decoding,
and the reported top-two margins matched a full CPU scan.

## GPU comparison

Build the pinned `b8057` checkout separately with CUDA Toolkit 12.8 including
cuBLAS. Use the same `LLAMA_SRC` and CPU `LLAMA_BUILD` as `./build.sh`.

```sh
export LLAMA_CUDA_BUILD="$PWD/out/cuda-build"
cmake -S "${LLAMA_SRC:-$PWD/out/llama.cpp}" -B "$LLAMA_CUDA_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$LLAMA_CUDA_BUILD" --target llama -j 4
MICRO_GPU=1 ./build-standard.sh
taskset -c 0-3 python3 standard.py "$model" --gpu
taskset -c 0-3 python3 standard.py "$model" --gpu --flash

export LD_LIBRARY_PATH="$LLAMA_CUDA_BUILD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MICRO_CUDA_REFERENCE=1
taskset -c 0-3 python3 bench.py "$model" 4 --gpu
taskset -c 0-3 python3 bench.py "$model" 4 --gpu long
```

The standard driver runs one engine per process and checks that llama.cpp
reports 29/29 or 37/37 layers offloaded. Use it for 4B and 8B: `bench.py` with
`MICRO_CUDA_REFERENCE=1` would require two simultaneous copies in VRAM.
Its Micro adapter uses the CPU library for driver metadata, redirects
decode and KV state to Micro, and records the actual engine in `engine`.
By default both use FP32 KV, microbatches of 64 and one warmup. `--flash`
switches llama.cpp to FP16 KV, Flash Attention and microbatches of 512.
The synthetic driver reports the mean of five rates.
Micro returns a token ID; llama.cpp uses
its normal logits output. `bench.py` reports medians over five alternating
trials on 56- and 228-token prompts, including greedy selection on both
sides. Each engine receives the same 128 forced decode inputs; the replay
test retains all but eight prompt tokens. Loading, tokenization, detokenization
and finding the common prefix are outside the clock.

## Multi-size benchmark

GTX 1070, driver 580.196.07, CUDA 12.8, i7-7700K, four host threads.
Rates in tokens/s, five `standard.py --gpu --flash` repetitions. Each
pair is **Micro / CUDA llama.cpp b8057**. Each pair uses the same GGUF,
with speculation disabled. Micro uses a float32 KV cache; llama.cpp uses FP16 KV and Flash
Attention. `tg128 @ 512` starts with 512 tokens already in the cache.

| Qwen3 | Fresh 512 | Decode 128 | Decode 128 @ 512 | 8 new @ 504 |
| --- | ---: | ---: | ---: | ---: |
| 0.6B | 2,123 / 4,931 | 265.7 / 153.9 | 210.1 / 143.8 | 821.6 / 741.4 |
| 1.7B | 919 / 2,411 | 105.5 / 83.0 | 95.3 / 80.0 | 369.3 / 403.4 |
| 4B | 340 / 1,003 | 45.4 / 38.4 | 42.9 / 37.6 | 158.1 / 186.4 |
| 8B Q5_0 (original) | 198 / 568 | 35.6 / 29.4 | 34.0 / 28.7 | 103.4 / 136.5 |
| 8B Q5_0 | 332 / 566 | 38.1 / 29.2 | 36.2 / 28.0 | 197.8 / 137.0 |
| 8B Q4_K_M | 336 / 561 | 40.2 / 31.9 | 38.2 / 30.5 | 200.6 / 85.6 |

The 0.6B prompt rate increased 65% over the original 1,289 tokens/s.
The time saved on decode does not always cover the extra prompt time.
For example, adding the separately measured 1.7B prompt and deep decode
times gives about 1.90 s vs 1.81 s for 512 new tokens and 128 decode steps,
or 1.36 s vs 1.62 s when the first 504 tokens are cached. These estimates
exclude startup and tokenization.

`gpu/reuse_bench.py` instead times a complete one-token response through
the `reuse` pipe, including tokenization on misses and JSON output. It
alternates the first word for fresh requests, changes the final seven
tokens for edits, then asks for the original again. The median excludes
one warmup triplet. Reply lookup time is not a generation rate.

| Qwen3 | Fresh 512 | Edit last 7 | Exact repeat |
| --- | ---: | ---: | ---: |
| 0.6B | 242.7 ms | 10.0 ms | 0.17 ms |
| 1.7B | 555.5 ms | 22.0 ms | 0.14 ms |
| 4B | 1,515.5 ms | 50.4 ms | 0.14 ms |
| 8B Q5_0 (original) | 2,584.7 ms | 76.7 ms | 0.14 ms |
| 8B Q5_0 | 1,550.3 ms | 37.8 ms | 0.14 ms |
| 8B Q4_K_M | 1,524.0 ms | 37.5 ms | 0.15 ms |

With the model file in the OS page cache, a fresh process running
`./ask "What is the capital of France? Answer in one word." 1` for 0.6B
took 0.43 s vs 0.79 s before GPU packing and overlapped vocabulary loading
(median of three runs after warmup). This includes process exit.

### Extended numerical checks

The `check` command compares full logit vectors at the end of a prompt
and after each forced token. Both engines consume the reference's token,
so one disagreement cannot change the remaining input. To reproduce with
the CUDA reference, use the exported variables in **GPU comparison**. For
the CPU reference, run from a clean shell without those variables.

```sh
python3 - "$model" <<'PY'
from prompts import coding, long_prompt
import subprocess, sys
for text in (coding, long_prompt):
    subprocess.run(["out/micro", sys.argv[1], "check", text, "128"], check=True)
PY
```

Both 0.6B and 1.7B agreed with CUDA llama.cpp on 256/258 top tokens.
4B agreed with CPU llama.cpp on 255/258, with minimum cosine 0.9985.
8B Q5_0 agreed with CPU llama.cpp on 256/258, with minimum cosine 0.9973.
8B Q4_K_M agreed on 254/258. One large disagreement on the long fixture
at position 106 lowered its minimum cosine to 0.8165 and raised mean KL
to 0.0935 on that prompt. Use Q5_0 for closer agreement on these fixtures.
All four sizes reproduced their own logits exactly after prefix replay,
single-token reconstruction and device feedback on both prompts. On 8B,
all 2,277 sampled projection rows passed the independent weight check
(maximum absolute error divided by sum of absolute products: 2.04e-8
on Q5_0, 2.69e-8 on Q4_K_M).
All six tested embedding rows matched exactly.

Logits were not identical. For example, on 1.7B the long fixture generates
a numbered sequence of questions. Rounding activation scales to half
precision changed "eighth" to "sixth" at step 39. Retaining FP32 scales
restored the top choice and reduced mean KL on that fixture from 0.0184
to 0.00375. The minimum cosine was still 0.902. These are two specific
prompts; they do not establish general quality parity.

## Original 0.6B baseline (before multi-size support)

Qwen3-0.6B Q8_0, GTX 1070 8 GiB, driver 580.196.07, CUDA 12.8, four host
threads on i7-7700K. Each cell is the mean rate over five `llama-bench`
trials in tokens/s. The last column gives llama.cpp its faster settings
on this card: FP16 KV, Flash Attention on, microbatch 512.

| Workload | Micro | llama.cpp FP32 | llama.cpp FP16 + FA |
| --- | ---: | ---: | ---: |
| 512-token prompt | 1,289 | 3,678 | 4,928 |
| 128 decode steps, empty cache | 262.2 | 144.4 | 154.1 |
| 128 decode steps after 512 tokens | 209.5 | 121.6 | 144.7 |
| 8 more prompt tokens after 504 cached | 794.2 | 692.1 | 741.6 |

Reproduce the last column after setting `LD_LIBRARY_PATH` as above. Change
`-p`, `-n`, `-d` respectively to `512 0 0`, `0 128 0`, `0 128 512` or
`8 0 504`. Despite the executable name, the CUDA libraries loaded via
`LD_LIBRARY_PATH` provide GPU execution; verify `offloaded 29/29` in stderr.

```sh
taskset -c 0-3 out/cpu-llama-bench -v -m "$model" -ngl 99 -t 4 -p 0 -n 128 \
  -d 512 -b 1024 -ub 512 -fa 1 -r 5 -o jsonl
```

On the two text prompts, Micro matched the FP32 CUDA reference's top
token at 124/129 and 129/129 positions respectively, with the same reference
tokens fed back. The lowest logit cosine was 0.9980. The separate CPU
reference test matched 118/118. Micro's own cached, batched and incremental
paths had zero maximum logit difference on the fixtures. These are limited
numerical checks, not a downstream quality benchmark.
