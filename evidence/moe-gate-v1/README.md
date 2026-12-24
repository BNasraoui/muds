# CUDA-resident gate/up projections on the GTX 1070

Qwen3-30B-A3B-Instruct-2507 Q3_K_M. The control is the
[GPU-greedy configuration](../moe-cuda-v1/), including mode 4 CPU
unpack reuse, one-hit dispatch, prompt prefetch and overlapped down
transfers. The only experimental variable is the fused projection
used in the last 22 layers during one-token decode. There is no
drafting or KV reuse.

## Arithmetic contract

The pinned b8057 CUDA path already fuses gate, up and SwiGLU. These
[Micro kernels](../../results/moe_gate.cu) specialize that operation
for eight expert IDs, 768 rows and 2,048 input channels. They read
the same device weights and Q8_1 input, perform signed byte dot
products on Pascal and preserve the order of four partials per lane
and the final XOR reduction. Mode 1 uses four warps and shared
memory; mode 2 uses one warp with register accumulation. Neither
stores an extra copy of the weights. The separate CPU-resident
expert path uses Q8_K and different arithmetic.

The initial full-precision CUDA math build failed the differential
check at output 3 on the first launch (reference `0x1.ee0c26p-3`,
observed `0x1.ee0c22p-3`). The [failure log](differential.log.gz)
is retained. It received no timing credit. The b8057 CUDA build
uses `-use_fast_math`, including in SiLU. The split build applies
that flag only to the new GPU gate translation unit.

The [development audit](verify.jsonl) runs the original fused CUDA
launch and each replacement on identical inputs, comparing the
6,144 outputs bitwise before the next operation. The [screen](screen.jsonl)
uses modes 0, 1, 2, 2, 1, 0 on the six original development prompts.
The lower total external time of the two specialized implementations
determines the challenger. A separate [CUDA event run](kernels.log.gz)
samples every sixteenth decode tail across modes 0, 1 and 2. These
event intervals include instrumentation overhead. They do not
contribute to the throughput calculation.

## Development pilot

The first fast-math [pilot](pilot/) matched 47,038,464 fused values
across the two variants. In the instrumented pass, the stock, four-warp
and one-warp launches took 3.247, 2.326 and 2.104 ms per sampled step
respectively, summed over 22 layers. The uninstrumented development
screen gave 23.325, 23.997 and 23.855 visible tokens/s. The fastest
individual kernel did not win on whole-request time. The pilot was
development-only. The final build (`0bc071c`) changed how a failed
audit exits to avoid producing a core dump, so it has its own screen
and hardware fingerprint. Only the final build is eligible for
promotion. The pilot results are not pooled with the final trial.

## Validation protocol

The [fresh requests](../../results/moe_gate_cases.json) have 33–84
input tokens. Each policy processes all six, twice each in opposing
policy order, in one resident process. External intervals include
prompt processing, generation, synchronization, rendering, IPC and
request gaps. Visible tokens exclude EOS. A promotion requires more
than 1% less time in development and transfer, wins in both transfer
orders, exact reference outputs and a separate projection audit.
The [local reference](reference.jsonl) gave $546 and the correct
four stage times. Its prefix function passed empty, singleton,
shared-prefix, no-match and empty-string tests. These smoke tests
are separate from the exact-output comparisons.

## Result: promote the one-warp kernel

The final development audit matched 47,038,464 fused outputs and
360 IDs. The [screen](screen.jsonl) and [event samples](kernels.log.gz)
gave:

| Mode | Gate/up ms per sampled step | External s | Visible tok/s |
| --- | ---: | ---: | ---: |
| 0, pinned CUDA | 3.260 | 15.125 | 23.14 |
| 1, four warps | 2.318 | 14.559 | 24.04 |
| 2, one warp | 2.101 | 14.493 | 24.15 |

The final screen selected mode 2 before transfer. Both specialized
kernels beat the control on development, but their relative ordering
changed from the pilot. Only mode 2 was compared to the control on
the [held-out set](transfer.jsonl).

| Mode | Prompt s | Decode s | External s | Visible tokens | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.651 | 24.318 | 30.987 | 854 | 27.5600 |
| 2 | 6.508 | 23.409 | 29.934 | 854 | 28.5299 |

Throughput increased **3.52%**. The control → candidate comparisons
were 15.526 → 14.868 s and 15.461 → 15.066 s. All six prompts were
faster on average. Mean decode time fell from 28.476 to 27.411 ms
per step. The 142 ms difference in prompt time is not attributed
to this decode-only kernel. Including the shared 20.852 s startup,
the mixed session delivered 1,708 visible tokens at 20.89 tok/s.
Free VRAM at ready was 104.375 MiB.

All 1,732 generated IDs, 24 texts and 24 stops matched the local
reference. The [audit](audit.jsonl) covered the transfer and six
microbatch boundary cases, matching 58,527,744 fused GPU results,
1,005,641,728 hybrid projection values and 445 greedy IDs. Independent
tokenizer replay and a [saved policy](tuned.json) launch passed.

## Replay

```sh
python3 results/moe_gate.py check evidence/moe-gate-v1
```

See [build and measurement commands](../../results/moe.md#gpu-resident-gateup-projections).
Append `--verify` and the pinned tokenizer path for independent
tokenizer replay. Reusing the prompts is a regression check.
