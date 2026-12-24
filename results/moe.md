# Qwen3-30B-A3B on the 8 GiB GTX 1070

This experimental client uses the CUDA and CPU backends of **llama.cpp
b8057**. It is a feasibility baseline for a future native port. It does
not run the 8B Blood graph or DFlash. The 30B model needs system RAM as
well as VRAM.

## Run

From the Micro root on the prepared Linux machine:

```sh
./weights.sh 30B
sh results/build_moe.sh
./ask-moe "Why is the sky blue?" 160
./ask-moe --warm 256
```

The default is `resident` with 26 CPU expert banks. It gave the best
[whole-request rate](../evidence/moe-v1/) on the prepared machine.
`--warm` keeps the weights loaded, streams replies and treats each line as
an independent question. Press Ctrl-D to quit. Greedy decoding uses the
single-turn Instruct-2507 template and a 2,048-token limit including the
prompt and requested output cap. There is no response cache, prefix
reuse, draft, or batching of requests.

For a clean build, follow the [GPU build instructions](../gpu/README.md)
for llama.cpp revision `684b36101c9eeb7e89c9e602f9ded05f1353a0c6` with
CUDA 12.8 and `CMAKE_CUDA_ARCHITECTURES=61-real`. Use
`LLAMA_BUILD=out/gtx-build` (default here) or export the path to your
CUDA-enabled build for both build and run. The client expects the shared
libraries in `$LLAMA_BUILD/bin` and headers under `out/llama.cpp` or
`$LLAMA_SRC`.

## Memory placement

[Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)
routes each token to 8 of 128 experts in each of 48 blocks. About 3.3B
parameters participate per token. The other experts can be selected on
later tokens and still need storage. The
[Unsloth Q3_K_M GGUF](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/tree/eea7b2be5805a5f151f8847ede8e5f9a9284bf77)
is 14,711,847,328 bytes (13.70 GiB). It's a mixed quantization: the file
includes Q3_K, Q4_K, Q5_K, Q6_K and FP32 tensors. `weights.sh` checks its
SHA-256 before moving it into place.

```sh
MOE_PLACEMENT=layers MOE_COUNT=25 ./ask-moe --warm
MOE_PLACEMENT=experts MOE_COUNT=26 ./ask-moe --warm
```

* `layers`: count GPU layers, **including the output layer**. At 25,
  the GPU gets the last 24 blocks and output head. Decrease for less VRAM.
* `experts`: count **CPU expert banks** starting at block zero. At 26,
  the GPU gets all attention, routers, output head and the remaining 22
  banks. Increase for less VRAM. Input embeddings stay on the host.
* `resident`: same placement as `experts`, but read the host weights
  into ordinary pageable RAM at startup instead of using a file mapping.
  This needs enough free system RAM to keep the CPU weights in memory.

These placements process the CPU-resident weights on the CPU. Neither
requires fetching a bank from disk or copying it over PCIe for each
token when the working set fits in memory. Different CPU/GPU arithmetic
can change the greedy decisions. Compare complete token streams before
interpreting a throughput difference.

## Reproduce

The [six prompts](moe_cases.json) cover arithmetic, translation, ordering,
JSON extraction, Python and prose. The external client times the whole
request loop, including prompt processing, rendering, IPC and gaps. The
end token is excluded from the numerator. Model load is also reported
separately. `--verify` needs Python `tokenizers`, the pinned tokenizer,
and the [code sandbox](quality-audit/HANDOFF.md). It checks all prompt
lengths and decoded texts, then scores four tasks. Inspect translation
and prose directly. These checks are a smoke test of this checkpoint,
not a measurement of the loss relative to higher precision.

```sh
python3 results/moe.py measure out/moe-new layers-25 experts-26 experts-25 resident-26
python3 results/moe.py check out/moe-new layers-25 experts-26 experts-25 resident-26 \
  --verify out/Qwen3-8B-b968826d9c46dd6066d109eabc6255188de91218-tokenizer.json
python3 results/moe_routes.py capture out/moe-new/experts-25.jsonl
```

The local tokenizer has the same digest as the [30B tokenizer](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe/tokenizer.json).
The routing probe synchronizes after each top-eight selection. Its output
is checked against the uninstrumented run and excluded from timing.
The offline simulation starts with an empty cache per layer per request,
warms it on the prompt, and counts only expert selections during decode.
All simultaneous selections are checked before any eviction. Miss cost,
copy time and kernel launches are not modeled.
