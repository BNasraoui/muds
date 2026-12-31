# MUDS (formerly Micro) — Single-GPU Pascal Inference in Blood and CUDA

MUDS runs dense and mixture-of-experts language models on a single 8 GiB
GTX 1070 (`sm_61`) and 4-core i7-7700K.

| Workload (GTX 1070 8 GiB) | Highlight | Notes |
| --- | --- | --- |
| Qwen3-8B (`Q5_0`, HumanEval 164) | **103.04 visible tok/s** | Bit-exact multi-path verification (110.12 tok/s with prefix reuse) |
| Qwen3-30B-A3B (MoE) | **39.53 visible tok/s** lossless / VRAM-resident child + Q4 DFlash | See [30B MoE pilot](results/qwen3-moe/README.md) |
| Inkling 2 Mini (26.4B Looped MoE) | **42.74–43.04 decode tok/s** (8 GiB + DSpark Q8_0) | See [Inkling 2 Mini results](results/inkling/README.md) |

## Docs

Open [the interactive docs](docs/index.html) in a browser from your checkout.
The command builder, decoding walkthrough and benchmark explorer work offline.
For a text-only guide, start with the [docs index](docs/README.md).

- [Results index](results/README.md)
- [Inkling 2 Mini looped MoE + Pascal DSpark](results/inkling/README.md)
- [30B mixture-of-experts pilot](results/qwen3-moe/README.md) — hybrid llama.cpp
  inference with optional [Blood dispatch and CUDA expert prefetch](evidence/moe-dispatch-v1/).
- [Evidence and offline checks](evidence/README.md)
- [GPU setup and interactive usage](gpu/README.md)
- [Accelerated engine, build and benchmark method](results/qwen3-dense/docs/accelerated.md)
- [2K context, adaptive verification and SGLang comparison](results/qwen3-dense/docs/serving.md)
- [Quality audit and agent handoff](results/qwen3-dense/docs/quality-audit/HANDOFF.md)

## Interactive GPU runtime

With the runtime and weights installed, run:

```sh
./ask "Explain what a GPU does in one sentence."
SIZE=4B ./ask --warm    # after ./weights.sh 4B
SIZE=8B ./ask --warm    # after ./weights.sh 8B
SIZE=8B SPEC=auto ./ask "Write a three-minute song about laundry."
SIZE=8B QUANT=Q4_K_M SPEC=auto ./ask --warm   # ./weights.sh 8B Q4_K_M and ./weights.sh 0.6B
```

For longer answers, omit the final token count. `./ask` uses the remaining
space in a 2,048-token context and reports when it reaches a limit.

## CPU experiment

`forward.blood` runs the 28-layer Qwen3 transformer: RMS normalization,
Q/K normalization, rotary embeddings, causal grouped-query attention, KV
updates, residuals, SiLU gating and the tied output projection. It calls a
native matrix kernel through Blood's C ABI. This is a hybrid prototype:
`projection.hpp` uses AVX2/FMA and OpenMP, and `main.cpp` uses llama.cpp for
tokenization and GGML for GGUF loading, embedding lookup and Q8_0 conversion.
The Blood path does not call `llama_decode`.

The KV cache stores consecutive positions together for each head. The
projection kernels write into temporary buffers reused from the feed-forward
layer. After rotary embedding, Blood copies each new row into the cache.
`qwen_attention` schedules the eight KV heads across the existing OpenMP
team. Each Blood `qwen_pair` callback computes two query heads with one read
of each shared key/value row. It sees only the causal prefix for that query,
even when multiple tokens arrive together. Four-lane score accumulation
preserves the original rounding order; independent value channels use eight
lanes.

Only the official [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)
is supported. One process owns one model and one sequence. The context limit
is 1,024 tokens including output, with 64-token prompt chunks. Keys and
values occupy 224 MiB in float32. This is a greedy raw completion CLI; no
chat template or sampling is applied automatically.

## Try it

Run from the repository root. If `out/` is already populated, skip the build and
download. For a clean build use Linux x86-64 with AVX2, F16C, FMA, GCC 13,
OpenMP, Git, CMake, Ninja, curl, Python 3 and [Blood 0.0.19](https://github.com/anomalyco/blood/releases/tag/v0.0.19).

```sh
./build.sh
./weights.sh
model=out/Qwen3-0.6B-Q8_0.gguf
./out/qwen "$model" generate 'The capital of France is' 12
printf '%s\n' 'The capital of France is' 'The capital of Germany is' | ./out/qwen "$model" reuse - 8
```

`reuse` accepts one full prompt per line. It caches the last 16 distinct
replies and retains the KV state for one sequence. On a reply miss it
matches token IDs from the start and recomputes from the first change
(at least the last input token). Restarting clears both caches. `reused`
counts skipped input tokens; `cached` indicates an exact reply hit.

## Compare

```sh
python3 check.py "$model"
taskset -c 0-3 python3 bench.py "$model" 4
taskset -c 0-3 python3 bench.py "$model" 4 long
```

Choose four physical cores on your machine. `build.sh` pins llama.cpp at
`b8057` and builds for the local CPU. To reuse a checkout, set `LLAMA_SRC`
and `LLAMA_BUILD` to absolute paths. `check.py` measures next-token agreement,
logit cosine and KL divergence on identical histories, feeding back the
reference's greedy token at each position. It also compares cached vs fresh
outputs and checks recomputation after changing the suffix. This is a
numerical smoke test, not an evaluation of downstream model quality.

Each timing compares llama.cpp, Blood with GGML's Q8 dot product, and Blood
with a custom AVX2 projection. All three use the same weights, CPU threads,
float32 KV precision and prompt. Flash attention is disabled for the
llama.cpp comparison. All models are resident. One warmup precedes five
rotating-order trials. Raw timings are written to `out/bench-*.csv`.

- Full prompt: reset the sequence and compute the first prediction.
- Decode: 32 one-token forwards, with the same reference tokens supplied
  to each engine so generation differences cannot change the workload.
- Reuse: keep all but the final eight prompt tokens, discard the generated
  suffix and recompute the eight tokens through the next prediction.

Timings include argmax and cache truncation where relevant. They exclude
model loading, tokenization, finding the shared prefix and text formatting.
Reusing a prefix speeds up the prompt phase, not subsequent decoding.

## Attention profile

Measured on an i7-7700K with four physical cores and the AVX2 projection.
Times are milliseconds per decode step, averaged over 32 greedy steps after
each prompt, then median over three warm runs. The timed region runs from
the return of the V projection to the start of the attention output
projection, summed across all 28 layers. It includes head normalization,
rotary embedding, KV placement and attention.

| Prompt | Original | Parallel head pairs | Also contiguous KV |
| --- | ---: | ---: | ---: |
| 56 tokens | 2.384 | 0.822 | 0.693 |
| 228 tokens | 10.313 | 2.722 | 1.854 |

For each prompt, the original and optimized versions produced byte-identical
float32 logits after prefill, each of 32 decode steps, and a replay of the
last eight prompt tokens. The comparison with llama.cpp is separate: it
uses the same reference token history for every engine.

## Standard CPU workloads

After `./build.sh`, use the same `LLAMA_SRC` and `LLAMA_BUILD` if set. The
benchmark build also needs OpenSSL development libraries.

```sh
./build-standard.sh
taskset -c 0-3 python3 standard.py "$model" --smoke
taskset -c 0-3 python3 standard.py "$model"
```

Both binaries link the same [llama-bench b8057](https://github.com/ggml-org/llama.cpp/tree/b8057/tools/llama-bench)
driver object. A local copy adds `f32` to the CLI cache-type parser; the
Blood binary redirects decode and sequence state to `bench-adapter.hpp`.
Use `standard.py` to run one CPU-only test per process with 4 threads,
64-token microbatches and FP32 KV. It checks sequence lengths at each reset
and writes five samples per test to `out/standard.jsonl`. These synthetic
tests exclude sampling, tokenization and loading/restoring the prefix.
`pp8 @ 504` measures eight new tokens after a 504-token prefix. It is not
the latency of an entire cache lookup or request.

## GTX 1070 projection experiment

With the CPU build present, a Pascal GTX 1070, an NVIDIA driver with
`libcuda.so` and `uv`:

```sh
sh gpu-probe/build.sh
python3 gpu-probe/check.py "$model"
```

This separate CUDA Driver API probe compiles a signed DP4A matrix-vector
kernel with NVRTC 12.8. It packs all 197 real Q8_0 matrices into VRAM once,
then uses a fixed synthetic input vector for each. It compares 197 launches
on a single stream with one replay of the same 197-node CUDA Graph. Both
paths synchronize once per pass. The test checks three rows per matrix
against a scalar CPU reference and compares every output across launch
modes. It records 11 alternating-order samples of 10 passes after warmup.
Loading, compilation, capture and validation are outside the timing.
There is no transformer data flow between matrices, attention, KV cache or
sampling here, so the timings cannot be converted to model tokens/second.
