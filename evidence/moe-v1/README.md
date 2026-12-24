# Qwen3-30B-A3B Instruct on a GTX 1070

This is a local [hybrid llama.cpp experiment](../../results/moe.md),
not a native Micro or Blood speed measurement. The [host](hardware.json)
has an 8 GiB GTX 1070 and a four-core i7-7700K with 16 GB of RAM.
The 13.70 GiB Q3_K_M checkpoint contains 30,532,122,624 parameters,
including 28,991,029,248 in expert banks. The router picks eight of 128
experts at each of 48 layers for each token. The GPU never needs all
the weights at once.

## Six fresh requests

Each run used one process, four CPU threads, greedy decoding, FP16 KV,
Flash Attention and a 2,048-token context. The [requests](requests.json)
contain 234 prompt tokens. There was no warm-up. The external wall
clock includes prompt processing, inference, rendering, IPC and gaps
between requests. The last column adds process startup and model load
once per six requests. One run per setting; cache state and run order
can affect load time and first-use page faults.

| Placement | GPU weights MiB | Load s | Wall s | Visible tok/s | With load |
| --- | ---: | ---: | ---: | ---: | ---: |
| [25 GPU layers](layers-25.jsonl) | 7,034 | 28.48 | 38.31 | 4.57 | 2.62 |
| [26 CPU expert banks](experts-26.jsonl) | 6,727 | 19.34 | 27.70 | 6.32 | 3.72 |
| [25 CPU expert banks](experts-25.jsonl) | 7,000 | 25.18 | 26.12 | 6.70 | 3.41 |
| [26 CPU banks, eager load](resident-26.jsonl) | 6,727 | 22.60 | 15.04 | **11.64** | **4.65** |

The first layout puts whole blocks on the host. The second keeps
attention, routing and vocabulary projection on the GPU and moves only
the expert weights of the first 26 blocks to the CPU, plus the input
embeddings. The backend can report “49/49 layers” even when expert
weights reside on the host. The actual GPU weight allocation is the
useful quantity. The first prompt alone took 11.75 and 11.95 seconds
of prefill respectively.

The last run reads CPU weights into pageable host RAM during startup
instead of mapping the file. Compared with the same 26-bank split,
first prefill fell from 11.95 to 1.71 seconds and load time rose from
19.34 to 22.60 seconds. Even counting startup, the six requests took
37.64 rather than 47.04 seconds. This test mainly measures first-use
behavior on this host, not a doubling of sustained decode speed.

All four produced identical 180 IDs, six texts and stop decisions
(175 visible tokens and five end tokens). The independent tokenizer
confirmed prompt lengths and decoded texts. The ordering, JSON and
sandboxed Python checks passed. Arithmetic failed: the model began
showing work instead of returning only a number and hit the 16-ID cap.
The French translation was accurate. The prose explained sparse
activation but generalized about using two experts; this model uses
eight. This small smoke test does not establish parity with a higher
precision model.

In a [separate follow-up](followup/resident-26.jsonl), raising the
arithmetic cap to 128 allowed the model to reach **395**, still with
extra text. A longer explanation about hardware bottlenecks also
finished naturally. The two responses together returned 208 visible
tokens in 10.61 seconds (**19.61 tok/s**, 6.81 including load). These
requests had more output per input token and are not pooled into the
six-prompt comparison.

The default `./ask-moe --warm` uses the eager 26-bank split. At ready,
GPU free memory had fallen by 7,066 MiB. The model buffers on the CPU
totaled 7,297.5 MiB, in addition to the 6,727.1 MiB of GPU weights.
The six requests spent 8.73 seconds in prompt processing and 6.30 in
decode. The mapped runs used the client at `1e40a0c` (saved locally as
`out/moe-mapped`); `out/moe` adds the eager loading mode.

## Memory accounting

The [pinned GGUF](runtime.sha256) has 579 tensors. With input embeddings
on the host, the remaining non-expert weights occupy 756,135,936 bytes.
The three expert matrices per layer total 286,261,248 bytes in 45
layers and 311,427,072 in the other three. Each expert uses 2.13 or
2.32 MiB. Keeping 60 of 128 experts in each layer plus the non-expert
weights except embeddings would use 6,897 MiB before KV and scratch.

The GPU and upstream port reported **PCIe 3.0 ×4** during inference,
despite both supporting ×16. With 8 GT/s per lane and 128b/130b encoding,
the theoretical one-way ceiling is 3.94 GB/s before packet overhead.
Even one 2.13 MiB expert needs at least 0.568 ms to transfer. The
hybrid placements instead compute CPU-resident experts on the CPU
during single-token decode. **Correction from the [split experiment](../moe-split-v1/):**
for batches of 32 or more, b8057 can upload selected host experts and
compute on the GPU during prompt processing.

## Would a GPU expert cache help?

The separate [routing trace](experts-25.routes.jsonl.gz) reproduced
the 25-CPU-bank run's IDs, text and stops. The first 47 layers route
each prompt position; the last layer only routes the last position.
There are 174 subsequent decode steps (each includes 48 layers and
eight selected experts per layer). This counts work including the
steps that predict end tokens, not visible output.

| LRU slots per layer | Decode hits / 66,816 | Hit rate |
| ---: | ---: | ---: |
| 8 | 29,337 | 43.91% |
| 32 | 53,992 | 80.81% |
| 56 | 61,276 | 91.71% |
| 60 | 61,985 | 92.77% |
| 64 | 62,552 | 93.62% |

This is a simulation, not a cache speedup. At 60 slots, 4,831 misses
mean about 28 missing experts per decode step. Copying every miss to
the GPU would move about 60 MiB per step, or at least 16 ms of bus
time even before considering prompt work. A more promising design to
test is computing misses on the CPU concurrently with GPU hits.

## Offline replay

Run from the Micro root. See [the client guide](../../results/moe.md)
to generate new runs or add the optional tokenizer and code checks.
The compressed device logs are included alongside the request logs.

```sh
python3 results/moe.py check evidence/moe-v1 layers-25 experts-26 experts-25 resident-26
python3 results/moe_routes.py check evidence/moe-v1/experts-25.jsonl
PYTHONPATH=results python3 - <<'PY'
import json, moe, serving
from pathlib import Path
p = Path("evidence/moe-v1/followup")
print(moe.summary(json.loads((p/"requests.json").read_bytes()), *serving.read(p/"resident-26.jsonl")))
PY
```
