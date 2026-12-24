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
reuse or batching of requests. Drafting is opt-in on the split client.

The fastest [validated Gen3 ×16 policy](../evidence/moe-joined-v1/)
uses a separate joined server. It had only 65–69 MiB free at ready.
Run from the Micro root with at least 7,904 MiB free on the GPU and
9 GiB available in system memory:

```sh
sh results/build_moe_split.sh
sh results/build_moe_split.sh joined
LD_LIBRARY_PATH=out/gtx-build/bin:out/local/gtx-toolkit/lib64:out/local/gtx-toolkit/deps/nvidia/cublas/lib \
MOE_MAP=evidence/moe-joined-v1/plan352.json MOE_DISPATCH=1 MOE_PREFETCH=1 MOE_DOWN=overlap \
MOE_CPU_Q3=9 MOE_CPU_Q4=4 MOE_GREEDY=1 MOE_GATE=2 MOE_TAIL=2 \
MOE_DENSE=1 MOE_MERGE=2 MOE_BRIDGE=1 MOE_CTA=4 MOE_REUSE=3 \
out/moe-joined-server out/Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf split 26 warm 256
```

The [earlier Gen3 ×16 split policy](../evidence/moe-x16-elastic-v1/) is opt-in.
It needs almost the entire 8 GiB device (104 MiB free at ready on
the earlier ×4 run) and uses `local` as its greedy reference. On
the [×4 configuration](../evidence/moe-bias-v1/) omit `MOE_REUSE`
and `MOE_ELASTIC`.

```sh
sh results/build_moe_split.sh
MOE_PLACEMENT=split MOE_DISPATCH=1 MOE_PREFETCH=1 MOE_DOWN=overlap \
MOE_CPU_Q3=9 MOE_CPU_Q4=4 MOE_GREEDY=1 MOE_GATE=2 MOE_TAIL=2 \
MOE_DENSE=1 MOE_MERGE=2 MOE_BRIDGE=1 MOE_CTA=4 \
MOE_REUSE=3 MOE_ELASTIC=1 ./ask-moe --warm 256
```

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

**Placement is not execution.** During one-token decode the host experts
execute on the CPU. For prompt batches of at least 32 tokens, b8057's
default CUDA policy can move the selected weights over PCIe and compute
on the GPU. Different CPU/GPU arithmetic can change the greedy decisions.
Compare complete token streams before interpreting a throughput difference.

### Split prefill experiment

```sh
sh results/build_moe_split.sh
MOE_PLACEMENT=local ./ask-moe --warm
MOE_PLACEMENT=split ./ask-moe --warm
MOE_PLACEMENT=split MOE_SPLIT_DECODE=1 ./ask-moe --warm
```

`local` uses the eager 26-bank placement with automatic host-op offload
disabled. `split` adds a Micro CUDA path for the **gate and up projections**
of 14 experts per host bank. These are extra copies of selected tensors
(477.75 MiB). Selection uses only prompt route counts in the original
six-request profile; the model still chooses every expert at runtime.
The GPU runs those projections while the CPU computes the rest in
16-row tiles. The CPU still runs the down projections. Prompt chunks
smaller than eight and single-token decode follow the local graph by
default. `MOE_SPLIT_DECODE=1` extends the split to those cases too.

The optional client targets Linux x86-64 AVX2, CUDA 12.8, sm_61 and the
specific shared b8057 build above. It links its own CPU graph entry
point and uses the pinned libllama tensor map. The original libraries
are unmodified. Set `CUDA_HOME` if the toolkit isn't under
`out/local/gtx-toolkit`. `sh results/build_moe_split.sh test` runs the
CPU, speculation and CUDA tests. The full build also creates the deployment
profile `out/moe-profile.json`. `MOE_AUDIT=1` recomputes all split values
on the CPU for a bitwise check; exclude these runs from timing.

```sh
python3 results/moe_split.py audit out/moe-audit
python3 results/moe_split.py measure out/moe-transfer
python3 results/moe_split.py check out/moe-transfer
```

The latter two commands use a [separate set of prompts](moe_transfer.json).
The run order is automatic, local, split, split, local, automatic and
then two runs with the split enabled for both prompt and decode. The checker
requires exact local/split responses and reports changes from automatic
separately.

### Adaptive single-token dispatch

The [Blood policy](dispatch/policy.blood) schedules the model's actual
eight choices. It returns a mask of positions whose gate/up work goes to
CUDA. The CPU handles the remainder and, by default, all host-bank down projections.
The full split build uses Blood 0.0.19 (`out/local/blood/blood` or
`blood` on PATH); `sh results/build_dispatch.sh` tests the policy alone.

```sh
MOE_PLACEMENT=split MOE_DISPATCH=1 MOE_PREFETCH=1 ./ask-moe --warm
```

`MOE_DISPATCH` sets a minimum of 1 to 8 GPU-resident choices for a
single combined gate/up launch. Omit `MOE_PREFETCH` to use only the
fixed profile. `MOE_PREFETCH=1` reserves another 136.5 MiB, selects up to
four extra expert pairs per host layer from the first prompt chunk,
and uploads them on a separate stream as the prompt advances. Predictions
expire with the request. `MOE_SPLIT_DECODE=1` is the older ungrouped
experiment and cannot be combined with this mode.

```sh
python3 results/moe_dispatch.py measure out/dispatch-new screen
python3 results/moe_dispatch.py measure out/dispatch-new audit
python3 results/moe_dispatch.py measure out/dispatch-new transfer
python3 results/moe_dispatch.py measure out/dispatch-new confirm
```

The transfer run compares the prompt-only split, grouped decode and
grouped decode with prefetch. All share one loaded process. Each policy
still generates every response from a cleared history. See the
[measurements and offline replay](../evidence/moe-dispatch-v1/).

### Splitting the down projections

```sh
MOE_PLACEMENT=split MOE_DISPATCH=1 MOE_PREFETCH=1 MOE_DOWN=overlap ./ask-moe --warm
```

`MOE_DOWN` controls the last matrix in each selected expert of the
first 26 layers. `off` uses the stock CPU down projection. `tiles`
groups work by expert on the CPU. `fixed` adds CUDA execution for
three experts per layer from the static profile. `prompt` instead
uses up to three experts selected by Blood from the first prompt
chunk. `both` combines the fixed and prompt sets without duplicates.
`overlap` uses the same six slots as `both` but schedules down
uploads independently and waits on the device before using them.
The policy applies during prefill and decode. Prompt chunks under
eight tokens retain the stock CPU path.

The experimental modes reserve the same 135 MiB weight cache and
additional output and input buffers, so the benchmark can change
policy between requests. This left 104 MiB free at ready on this
machine. Omit `MOE_DOWN` for the earlier memory footprint.

```sh
python3 results/moe_down.py measure out/down-new audit
python3 results/moe_down.py measure out/down-new screen
python3 results/moe_down.py measure out/down-new transfer
python3 results/moe_down.py measure out/down-new confirm
python3 results/moe_down.py measure out/down-new overlap-audit
python3 results/moe_down.py measure out/down-new overlap
```

Use an empty directory for fresh measurements. The transfer run
chooses the fastest GPU policy by total development wall time, then
compares it with both CPU controls on [new prompts](moe_down_cases.json).
The independent overlap trial compares `off`, `both`, and `overlap` on
[another six prompts](moe_overlap_cases.json).
See [results and validation](../evidence/moe-down-v1/).

### CPU gate/up kernels

With `MOE_DISPATCH` enabled, set `MOE_CPU_Q3=1` to share weight
unpacking across two prompt tokens sent to the same CPU expert,
`2` to use Micro's single-input AVX2 kernel in decode, `3` to
enable both or `4` to process groups of four before the pair and
single tails. Omit the variable for the original CPU dots. The
packed layout stays Q3_K with Q8_K activations. Unpaired prompt
tokens fall back to the original dot product. The split build
targets this x86 host's AVX2, F16C and FMA instructions.

```sh
python3 results/moe_cpu.py measure out/cpu-new audit
python3 results/moe_cpu.py measure out/cpu-new screen
python3 results/moe_cpu.py measure out/cpu-new transfer
python3 results/moe_cpu.py measure out/cpu-new confirm
```

The screen and transfer both use `MOE_DOWN=overlap`. Each mode
preserves the GPU schedule. In audit mode the client also counts
aligned groups of zeros in quantized inputs to the down projection.
See [measurements and replay](../evidence/moe-cpu-v1/).

### Four-token reuse and experimental self-drafting

```sh
MOE_PLACEMENT=split MOE_DISPATCH=1 MOE_PREFETCH=1 MOE_DOWN=overlap MOE_CPU_Q3=4 ./ask-moe --warm
python3 results/moe_cpu.py measure out/quad-new screen --quad
python3 results/moe_cpu.py measure out/quad-new transfer --quad
python3 results/moe_cpu.py measure out/quad-new confirm --quad
```

The [four-way benchmark](../evidence/moe-quad-v1/) holds decode
fixed and compares mode 4 with mode 3. Each prompt is independent.

For the [neuron experiment](../evidence/moe-neuron-v1/), start with
mode 3 and add `MOE_NEURON=1` or `2` for up to one or two guesses
per round. This requires grouped decode and down projections. Each
request builds its own mask from the prompt, using only that request's
activations. The same loaded model drafts with reduced CPU gate/up
width, rolls back the speculative KV suffix, then verifies at full
width. A rejected suffix is discarded. Only target tokens are
displayed. Interactive use verifies one position at a time for
greedy parity. This is a diagnostic and costs extra decode time.
`MOE_AUDIT=1` checks the full-width projections, excluding drafts.

The JSON benchmark explicitly opts into batched verification for the
screen. Its `transfer` and `confirm` experiments exercise the rejected
batched variant; the checker raises on any change in IDs, text or stops.
For single-position verification use:

```sh
python3 results/moe_neuron.py measure out/neuron-new screen
python3 results/moe_neuron.py measure out/neuron-new serial-transfer
python3 results/moe_neuron.py measure out/neuron-new serial-confirm
python3 results/moe_neuron.py measure out/neuron-new combined
```

## Hardware autotuning

The bounded tuner targets the split 26-bank build above (Linux x86-64,
AVX2/FMA/F16C, GCC/libgomp, one NVIDIA device, Python 3.11+). Start in
the Micro root, with the pinned checkpoint and CUDA libraries in their
default locations. Use a new results folder for each measurement.

```sh
sh results/build_moe_split.sh
python3 results/moe_tune.py measure out/my-tuning
python3 results/moe_tune.py check out/my-tuning
python3 results/moe_tune.py run out/my-tuning
python3 results/moe_tune.py run out/my-tuning --prompt "What causes a rainbow?" --cap 96
```

`run` starts an interactive session unless given `--prompt`. It uses
only `tuned.json`, never saved answers. `check` replays selection on
CPU without initializing CUDA. For independent tokenization, add the
`--verify` argument shown below to `measure` or `check`. The first
measurement includes a full checkpoint SHA-256 check; later launches
compare file size and modification time, CPU topology and affinity,
GPU and driver, binary/library hashes and the expert profile. Retune
after changing the build or device. The memory guard requires 9 GiB of
available host RAM and at least 7,843 MiB plus 64 MiB spare on the GPU,
using the higher measured allocation if applicable. This is a preflight
estimate; the trial uses a fixed cache allocation.

The tuner starts at mode 4, four unpinned workers, 16-row tiles,
minimum one hit and overlapping transfers. A single loaded search
process tests up to eleven groups of changes. Each group starts from the
previous winner; each candidate processes the same three development
requests in forward and reverse policy order.

1. `MOE_THREADS` and `MOE_CORES` (a comma-separated CPU list): test
   worker counts up to eight, preferring separate physical cores when
   pinning. The JSON response reports the observed CPU team sizes.
2. `MOE_TILE` (8, 16, 32) and `MOE_BALANCE` (unset, 1, 2): vary the
   row tile or shift about 1/8 or 1/4 of the lead worker's decode rows
   to peers in 16-row units, allowing for GPU submission and scatter.
3. `MOE_CPU_Q3` (3, 4), `MOE_DISPATCH` (1, 2) and `MOE_DOWN` (overlap,
   both, fixed, tiles): vary unpack reuse, dispatch and transfer policy.
4. `MOE_GREEDY` (0, 1): select the greedy ID on the CPU or GPU.
5. `MOE_GATE` (unset, 1, 2): compare stock CUDA with the two
   Pascal GPU expert kernels described below.
6. `MOE_TAIL` (unset, 1, 2): compare stock CUDA with 32 or 16
   lanes per GPU down row.
7. `MOE_REUSE` (unset, 1, 2, 3): use prompt-selected pairs immediately,
   replace slots during decode, or both. Requires GPU greedy and overlap.
8. `MOE_DENSE` (unset, 1, 2, 3): try single-warp attention and vocabulary
   projections during decode.
9. `MOE_CPU_Q4` (unset, 1, 2, 4): vary the number of CPU down inputs
   sharing each unpacked Q4_K block.
10. `MOE_MERGE` (unset, 1, 2): reduce the expert outputs before
    transferring them to CUDA during decode or throughout the request.
11. `MOE_BRIDGE` (unset, 1, 2): queue inputs and returns on the
    producer stream for the corresponding subset of merged positions.

One move per group is allowed. Changed IDs, text or stops disqualify
a candidate, so the visible-token count is fixed for every eligible
comparison. Moving requires more than 1% less external wall time.
The frozen candidate must beat the original control in **both** orders
on [six separate requests](moe_tune_cases.json) with the same aggregate
threshold. Otherwise the tuner keeps the control. Before writing a
profile it audits the chosen policy on those requests and six microbatch
boundaries. Profiling and audits are excluded from rates. A repeated
run on these same prompts is a regression check, not new holdout data.
See the [original three-stage search](../evidence/moe-tune-v1/)
and the [GPU readback trial](../evidence/moe-cuda-v1/).

### CUDA greedy selection and synchronization

`MOE_GREEDY=1` or JSON `gpu_greedy: true` enables a two-pass CUDA
maximum over the final logits. This split-only path requires one
output row per decode and is incompatible with neuron drafting. It
uses the same FP32 logits and first-maximum rule as the CPU sampler.
It synchronizes the producing backend, reuses the split stream and
scratch space, and reads back one 32-bit ID. `MOE_AUDIT=1` also fetches
the original logits and independently checks every ID on CPU.

To compare just this switch, build the split server as above and
compile the diagnostic probe separately (CUDA 12.8). Run from Micro:

```sh
g++ -O3 -Wall -Wextra -Werror -fPIC -shared -Iout/local/gtx-toolkit/include \
    -Iout/llama.cpp/include -Iout/llama.cpp/ggml/include \
    results/moe_cuda_trace.cpp -ldl -o out/moe-cuda-trace.so
python3 results/moe_cuda.py measure out/my-cuda
python3 results/moe_cuda.py check out/my-cuda
python3 results/moe_tune.py run out/my-cuda
```

The paired runs use the tuned four-worker policy, fresh KV for
each request and the same promotion gates as the tuner. Add `--verify`
and the tokenizer path to `measure` or `check` for independent replay.
The probe runs only for the diagnostic passes. `MICRO_CUDA` records
decode count, phase, API category, calls, bytes and host nanoseconds.
`MICRO_KERNEL` records sampled tails, launches, summed CUDA event
nanoseconds, grid and kernel symbol. Event timings include recording
overhead. Host waits include pending GPU work; adding host wait time
to kernel time would double-count it.

### GPU-resident gate/up projections

On the pinned GTX 1070 build, the split server can replace the 22
GPU-resident layers' fused gate/up projection during one-token decode.
`MOE_GATE=1` assigns four warps to each output row; `MOE_GATE=2`
uses one warp and accumulates the four partials in registers. Omit
the variable for stock CUDA. JSON `gate` accepts 0, 1 or 2.

Both kernels consume the original Q3_K weights, Q8_1 activations
and eight router indices. They share activation loads between the
two projections, apply packed signed-byte dot products and preserve
the FP32 reduction order before SwiGLU. Micro checks the b8057 CUDA
launch signature, geometry, layout and launch count. The pinned
libraries stay on disk as shipped. This is a single-device,
single-client experiment; use it without neuron drafting.

Build the split server and trace probe as above, then run:

```sh
python3 results/moe_gate.py measure out/my-gate
python3 results/moe_gate.py check out/my-gate
python3 results/moe_tune.py run out/my-gate
```

`MOE_AUDIT=1` runs both stock and specialized kernels on the same
inputs and compares all 6,144 fused FP32 results per layer bitwise.
The [gate trial](../evidence/moe-gate-v1/) audits both implementations
on development prompts and the frozen challenger on six transfer
requests plus microbatch boundaries. The control uses GPU greedy
selection. Kernel event profiling and audits run outside the timed
sessions. Append `--verify` and the pinned tokenizer to `measure`
or `check` for independent tokenizer checks.

### GPU-resident down projections

`MOE_TAIL=1` or `2` replaces the Q4_K × Q8_1 projection in the last
22 layers during single-token decode. Mode 1 uses a warp per row,
mode 2 uses a half-warp. JSON `tail` accepts 0 (stock), 1 or 2.
The separate `MOE_DOWN` controls the first 26 hybrid layers.
Audit checks all 16,384 results per launch against the original kernel.
The [down trial](../evidence/moe-tail-v1/) uses the one-warp gate
and GPU greedy selection in every arm. With the same build and probe:

```sh
python3 results/moe_tail.py measure out/my-tail
python3 results/moe_tail.py check out/my-tail
python3 results/moe_tune.py run out/my-tail
```

### Request-local expert reuse

`MOE_REUSE=1` starts the prompt's gate/up uploads ahead of the first
projection. A CUDA event gates the hot rows while CPU workers handle
the misses. `MOE_REUSE=2` uses a worker during the last 22 GPU layers
to replace up to eight request-local entries per step. Mode 3 combines
them. Omit the variable for the control; JSON `reuse` also accepts 0.
Scores use only the first eligible prompt chunk and the current request's
completed routing decisions. The worker joins before the next token,
including the stop token. No weights from a previous request enter its
dynamic slot map. Compare with `python3 results/moe_reuse.py measure
out/my-reuse` or replay using `check` instead of `measure`.

### Dense projection trials

The `dense` JSON setting and `MOE_DENSE` environment option apply
only to single-position decode. Mode 1 runs Micro's Q3_K query/key
kernel. Mode 2 also covers the Q4_K value and output matrices,
including fused residual additions. Mode 3 adds the Q6_K vocabulary
head. The two Q5_K value projections stay on b8057. All kernels use
the existing Q8_1 activation and the original warp summation order.
Set `MOE_AUDIT=1` to compare each substituted result bitwise.

```sh
python3 results/moe_dense.py measure out/my-dense
python3 results/moe_dense.py check out/my-dense
```

### CPU Q4_K activation sharing

`MOE_CPU_Q4=1` enables the AVX2 single-row implementation for Q4_K
down misses only. Modes 2 and 4 also group two or four prompt positions
that chose the same expert, handling tails with smaller groups. Each
position retains its own activation, block scales and FP32 accumulators.
Omit the variable or use JSON `cpu_q4: 0` for the original CPU dot.
The Q5_K banks in layers 0–2 stay on the reference implementation.

```sh
python3 results/moe_q4.py measure out/my-q4
python3 results/moe_q4.py check out/my-q4
```

### CPU expert reduction

The split client can fetch the eight normalized routing weights and
combine the eight independent down outputs on the CPU. This replaces
a 64 KiB upload per position per host layer with 8 KiB. `MOE_MERGE=1`
enables this for single-position decode; `MOE_MERGE=2` includes the
prompt. The JSON switch is `merge`. Both require down execution.
The client checks the pinned graph layout and preserves the router
order, separate FP32 multiplications, additions and CUDA flush-to-zero
behavior. Under `MOE_AUDIT=1` the original GPU graph also computes
each weighted sum for bitwise comparison.

```sh
python3 results/moe_merge.py measure out/my-merge
python3 results/moe_merge.py check out/my-merge
```

### Pinned handoff

`MOE_BRIDGE=1` stages decode activations, top-eight indices and the
eight routing weights in pinned host memory directly after the CUDA
graph that produces them. The existing scheduler wait makes them
available to the CPU. The return upload runs on the consumer stream
before the residual sum. Mode 2 includes prompt evaluation as well.
The `bridge` setting must not exceed `merge`. In audit mode the client
compares all four transfers with independent synchronous copies.

```sh
python3 results/moe_bridge.py measure out/my-bridge
python3 results/moe_bridge.py check out/my-bridge
```

### Shared Q3 projection inputs

`MOE_CTA=1` (JSON `cta`) stages Q8_1 input words and their FP32
scales in CUDA shared memory for eight query or key rows at a time.
Mode 2 also shares the inputs of four fused gate/up rows. Each
warp computes a single output in the same reduction order. Both
require `MOE_DENSE` enabled; mode 2 also requires `MOE_GATE=2`.
The audit compares against the original b8057 kernels. The optional
standalone screen tests block shapes separately from generation.

```sh
out/local/gtx-toolkit/bin/nvcc -O3 -std=c++17 -arch=sm_61 -use_fast_math \
  -Iout/llama.cpp/ggml/include results/test_moe_cta.cu --cudart shared -ldl -o out/test-moe-cta
LD_LIBRARY_PATH=out/local/gtx-toolkit/lib64 out/test-moe-cta
python3 results/moe_cta.py measure out/my-cta
python3 results/moe_cta.py check out/my-cta
```

With `MOE_DENSE=1` and `MOE_GATE=2`, `MOE_CTA=3` also stages
activation words, scales and partial sums for four Q4_K attention
output rows. Mode 4 adds the Q6_K vocabulary projection using eight
rows per block. Both keep stock value projections. [Mode 4 won the
paired transfer](../evidence/moe-stage-v1/) against the pinned handoff:
32.81 → 34.92 visible tok/s. To reproduce the comparison:

```sh
out/local/gtx-toolkit/bin/nvcc -O3 -std=c++17 -arch=sm_61 -use_fast_math \
  -Iout/llama.cpp/ggml/include results/test_moe_stage.cu --cudart shared -ldl -o out/test-moe-stage
LD_LIBRARY_PATH=out/local/gtx-toolkit/lib64 out/test-moe-stage
python3 results/moe_stage.py measure out/my-stage
python3 results/moe_stage.py check out/my-stage
```

Mode 5 also requires `MOE_TAIL=2`. It shares eight gate/up rows
per block and stages the inputs to eight GPU down rows at a time.
The policy must cover 189 staged launches per decode step. Compare
with mode 4 using `python3 results/moe_warp.py measure out/my-warp`.

### Offset-binary CPU prompt dots

`MOE_CPU_Q3=5` converts a private copy of each Q8_K activation to
offset binary. Two- and four-way CPU groups share the integer correction
for adding 128 to every activation byte. Singletons, GPU work and decode
use signed Q8_K. The tile benchmark excludes conversion and dispatch;
use the paired request driver for actual visible throughput.

```sh
g++ -O3 -std=c++20 -march=native results/bench_moe_q3.cpp -o out/bench-moe-q3
out/bench-moe-q3
python3 results/moe_offset.py measure out/my-offset
python3 results/moe_offset.py check out/my-offset
```

`MOE_CPU_Q3=6` and `MOE_CPU_Q4=5` independently group final batches
of three or five CPU prompt inputs as 3 or 3+2. The [three-position
trial](../evidence/moe-trio-v1/) retained 5/4.

`MOE_CPU_Q3=7` shifts the correction to the activation in decode;
8 uses that method in prefill, 9 in both. For each pair of signed
activation bytes precompute four times their sum. Subtract that
from the unsigned three-bit dot before multiplying by the group
scale. The original Q8_K data still feeds CUDA. Compare with mode 5
using `python3 results/moe_bias.py measure out/my-bias`.

### Pascal graph diagnostic

The separate `graph` build measures CUDA graph capture and replay
per request. Build the regular split server and dispatch library first.
The launcher compares eager decode, capture on the 26 GPU segments
preceding host experts, and capture including the final GPU segment.
It checks tensor addresses, dimensions, strides and operator parameters
before reuse. The first evaluation discovers the CUDA stream; capture,
instantiation, replay and destruction all count toward external time.
In a separate paired pass, compare the 26 normalized activations,
router IDs, weights and every final logit against eager execution.

```sh
sh results/build_moe_split.sh graph
python3 results/moe_graph.py measure out/my-graph
python3 results/moe_graph.py check out/my-graph
```

### Decode budget

`python3 results/moe_budget.py evidence/moe-tail-v1 --goal 60` uses
the selected policy's external intervals. It holds all non-decode
costs fixed and reports how many milliseconds remain for each
single-token step. The bounds count logical bytes of CPU expert
weights from the existing placement and job counts. They are neither
physical DRAM counters nor a limit on other placements or algorithms.

To study changing the number of replaceable experts, collect the
router indices the local server already copies to the CPU. This uses
24 previously measured requests and checks output equivalence and the
observed number of host misses for each. Explicitly breaking up the
GPU graph at the top-k operation can change its fusion and its answers.
These diagnostics estimate work; their times are not generation rates.

```sh
g++ -O3 -Wall -Wextra -Werror -shared -fPIC -isystem out/llama.cpp/ggml/include \
    results/moe_route_trace.cpp -ldl -o out/moe-route-trace.so
python3 results/moe_residency.py --capture out/my.routes.jsonl.gz
python3 results/moe_residency.py out/my.routes.jsonl.gz
```

For a 48-layer trace, additionally observe the fused CUDA router at
its original launch boundary. The diagnostic synchronizes to read
all eight IDs per row using the 128-column stride. Check the first
26 layers against both host copies and the earlier saved trace. The
offline partition study trains on three groups of six requests and
scores the remaining group in rotation. It accounts for Q3 padding,
the three Q5 down banks, CPU misses and distinct cold weights used
during prefill. The byte estimates exclude the cost of extra transfers
and device synchronization.

```sh
g++ -O3 -std=c++17 -Wall -Wextra -Werror -shared -fPIC -DMICRO_TOP \
    -isystem out/llama.cpp/ggml/include -isystem out/local/gtx-toolkit/include \
    results/moe_route_trace.cpp -ldl -Lout/local/gtx-toolkit/lib64 \
    -Wl,-rpath,'$ORIGIN/local/gtx-toolkit/lib64' -lcudart -o out/moe-top-trace.so
python3 results/moe_partition.py --capture out/top.routes.jsonl.gz
python3 results/moe_partition.py out/top.routes.jsonl.gz
```

### Trading GPU tail pages for more hybrid pairs

Two separate diagnostic builds use the 48-layer trace to rank experts
globally by total selections in the last 22 layers. Plans for the 80
and 160 least frequent experts preserve all original 14 fixed pairs
per host layer. Added pairs come from the phase-normalized ranking.
Benchmark the six development requests in separate processes in both
orders. The regular split build is required first.

```sh
sh results/build_moe_split.sh map
python3 results/moe_map.py measure out/my-map
python3 results/moe_map.py check out/my-map
sh results/build_moe_split.sh pages
python3 results/moe_map.py measure out/my-pages --pages
python3 results/moe_map.py check out/my-pages --pages
```

`map` requests CPU preference and asynchronous CPU prefetch for whole
4 KiB pages inside the cold matrices. CUDA may still migrate other
managed pages. `pages` uses the CUDA driver API and host NUMA allocations.
It swaps whole experts into contiguous slots before serving, applying
the same permutation to up, gate and down. Each GPU top-eight operation
still selects logical IDs in original order; a stream-ordered translation
maps just those IDs to storage slots. Only 2 MiB pages fully inside
cold matrices can be backed by host RAM. Each additional pair across
the 26 hybrid layers costs 35,782,656 bytes including Q3 padding.
In earlier chunks of multi-chunk prompts, only the first 47 routers
launch: layer 47 has no output rows. The final chunk has one layer-47
row. Check both the width of each launch and coverage before decoding.
Use `--stage retest` instead of `--pages` to repeat the original page
transfer with its frozen plan and references. `--stage confirm` uses
separate prompts with the same plan and new local references.

The separate `rebalance` build compares the allocation of seven
extra gate/up pairs per host layer with three pairs plus seven extra
downs (`MOE_EXTRA_DOWN=7`). Both use the same 160 cold experts
and 260 MiB of recovered pages. Preserve three prompt-selected
down slots after the fixed slots. At most eight selected experts
per token can contribute jobs even when more than eight are resident.

```sh
sh results/build_moe_split.sh rebalance
python3 results/moe_rebalance.py measure out/my-rebalance
python3 results/moe_rebalance.py check out/my-rebalance
```

`MOE_ELASTIC=1` reserves eight fixed gate/up pairs and one fixed down
matrix per layer; mode 2 reserves four pairs and no fixed downs.
Both modes require `MOE_REUSE=3`. First fill the normal four and
three prompt slots, then admit into the empty slots after observing
each decode step. Blood proposes at most one change per bank; apply
at most eight pairs and five down matrices across all layers. Capacity
is unchanged. The screen uses a fresh process for each placement in
forward and reverse order because fixed weights are loaded at startup.

```sh
python3 results/moe_elastic.py measure out/my-elastic
python3 results/moe_elastic.py check out/my-elastic
```

`MOE_ELASTIC=3` uses the same schedule as mode 1, but packs updates
into one pinned buffer per step, uploads once and scatters to the
selected GPU slots. The extra device buffer is under 16 MiB. Pass
`--bulk` to the elastic driver to compare against the control and
check the replacement schedule against the mode 1 measurements.

### Hybrid cache layout diagnostic

The `planes` build installs the [transposed Q3_K layout](../evidence/moe-planes-v1/)
in the existing padded slots. It stages a 16-row tile before rewriting
any byte, on the upload stream and before recording the ready event.
Fixed slots, prompt uploads and request-local replacements use the
same conversion. The ordered AVX2-equivalent reduction is unchanged.

The separate `narrow` and `narrow-planes` builds limit GPU result
scratch to 3 MiB in both arms. Larger down batches reuse that buffer
in groups of 384 jobs after copying each result to its final offset
in pinned memory. Neither build replaces `out/moe-split-server`.
After the standard build, use:

```sh
sh results/build_moe_split.sh narrow
sh results/build_moe_split.sh narrow-planes
python3 results/moe_planes.py measure out/my-narrow --verify out/Qwen3-8B-b968*-tokenizer.json
python3 results/moe_planes.py check out/my-narrow
```

The screen uses elastic mode 1 on both sides. It checks placement,
external intervals, exact `local` answers, and at least 64 MiB free
at ready. A separate audit checks projection values and greedy IDs.

### Whole-expert placement

The [standalone screen](../evidence/moe-whole-v1/) compares two ways
to process a GPU hit. The `joined` build keeps the gate/up outputs,
SwiGLU and Q8_K packing on the GPU during decode. CPU misses run
in parallel and the final down vectors return in router order.
This build moves pages from 352 low-frequency tail experts to host
memory. They remain available to the original CUDA products. The
actual number of released pages determines how many complete hybrid
experts fit. Each layer has 12 fixed slots, up to three prompt picks,
and request-local admission into the remaining space. Blood selects
at most one replacement per layer and the host applies up to 12 per
step, charging each upload to the current request.

After the standard build and `narrow` control:

```sh
sh results/build_moe_split.sh joined
python3 results/moe_joined.py measure out/my-joined --verify out/Qwen3-8B-b968*-tokenizer.json
python3 results/moe_joined.py check out/my-joined
```

The development audit retrieves the GPU gate/up values as well, so
the CPU can check each projection against its own SwiGLU and down
input. Timed runs only return the final expert outputs.

Add `--transfer` for a fresh six-prompt comparison after a qualifying
development run. It checks the server fingerprints and the six boundary
requests. The separate `wave` build stages up to nine prompt-selected
experts per layer in groups of three. The lead worker queues their
uploads and first projection on a helper thread while four CPU workers
compute the misses. Use `--wave` on a new folder to compare this with
the three-expert joined build. Both arms in that comparison use the
same 368-expert tail map for additional VRAM headroom, keeping 25
complete slots per hybrid bank. For the trace-only traffic calculation:

```sh
PYTHONPATH=results python3 -c 'import moe_joined; moe_joined.prompt_screen()'
```

### Multi-position diagnostics

To measure how the cost of producing all logits scales with batch width,
first build the split client, then build this separate diagnostic:

```sh
sh results/build_moe_split.sh width
python3 results/moe_width.py measure out/my-width
python3 results/moe_width.py check out/my-width
```

This scores the final 64 **input positions** of each of three prompts
at widths 1–64, with a fresh prefix each time. Each position requests
the full output projection and a GPU greedy ID. The width-one run
uses gate 2, tail 2, dense 1; wider runs use the backend's multi-token
GPU graph. All use CPU Q3 mode 4 and the pinned CPU down dot. Host
times include mixed CPU/GPU expert graphs, and tail includes the last
22 GPU layers and ID readback. Times exclude the prefix and do not
represent visible throughput. The diagnostic emits no model answers.

The `width-kv`, `width-slice` and `width-expert` builds use the
3 MiB scratch buffer, planes, CPU Q3 mode 9 and Q4 mode 4. Each
reads the b8057 sequence state after scoring and checks the prefix
and all 96 K/V arrays against single-position execution. For example:

```sh
sh results/build_moe_split.sh width-expert
python3 results/moe_width.py measure out/my-expert --expert
python3 results/moe_width.py check out/my-expert --expert
```

Use `--kv` with `width-kv` for batched products and `--slice` with
`width-slice` to isolate attention and router arithmetic. `--expert`
also submits the 22 GPU expert banks and final vocabulary products
one position at a time. The eight experts for a position stay together.
These experiments locate numerical changes; they do not generate drafts.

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
