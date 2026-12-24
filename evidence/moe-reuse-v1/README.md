# Request-local expert reuse on the GTX 1070

Micro `220f9d1`, Qwen3-30B-A3B-Instruct-2507 Q3_K_M. Every arm
uses [half-warp down, one-warp gate and GPU greedy](../moe-tail-v1/).
The first 26 layers still have 14 fixed and four prompt-selected
gate/up pairs plus three fixed and three prompt-selected downs per
layer. The router selects the same eight contributing experts.

- **1:** Issue the prompt-driven weight uploads before the first
  gate/up projection. The compute stream waits on an event while
  the CPU works on misses. Both projections can use the new slots
  on the prompt itself.
- **2:** Count each first-chunk routing decision once and each decode
  decision six times. After the 26th host graph, [Blood](../../results/dispatch/policy.blood)
  proposes a swap of the weakest request-local slot for the strongest
  nonresident expert when scores differ by at least six. Keep at most
  eight proposals per step, prioritizing the largest differences. A
  worker packs and transfers the weights while the last 22 layers run
  on the GPU. Join it before accepting the next ID, even on EOS.
- **3:** Combine both changes. The maps and scores reset each request.

## Development

Order 0, 1, 2, 3, 3, 2, 1, 0 on the same [six prompts](../../results/moe_cases.json).
Each mode delivered 350 visible tokens across two fresh passes.

| Mode | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5.075 | 9.153 | 14.244 | 24.57 |
| 1 | 5.034 | 9.161 | 14.211 | 24.63 |
| 2 | 4.938 | 9.172 | 14.126 | 24.78 |
| 3 | 5.068 | 9.193 | 14.277 | 24.52 |

Mode 1 moved another 26,552 prompt projection jobs to CUDA.
Mode 2 made 1,056 pair and 794 down replacements. Decode hits rose
from 52,064 to 61,996 gate/up projections and from 13,098 to 17,798
downs. Decode itself did not improve. The apparent 0.84% throughput
gain came from differences in prompt time, which mode 2 does not
target. Freeze mode 2 for transfer but keep the incumbent: the best
development improvement already missed the 1% external-time threshold.
The combined [audit](verify.jsonl) matched 390,389,760 projections
and 180 greedy IDs.

## Transfer: keep the control

On [six fresh prompts](../../results/moe_reuse_cases.json) the paired
[external run](transfer.jsonl) delivered 672 visible tokens per policy.

| Mode | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 6.154 | 17.515 | 23.685 | 28.37 |
| 2 | 5.974 | 17.501 | 23.492 | 28.61 |

The order pairs were 11.963 → 11.721 s and 11.722 → 11.770 s.
The 0.82% throughput difference missed the threshold and the
challenger lost in reverse order. An additional 17,940 gate/up and
7,042 down jobs moved to CUDA for 2,560 slot replacements. Only
13 ms of the 193 ms elapsed difference came from decode. No
speedup is credited. The complete mixed session including startup
delivered 19.43 visible tok/s. Free VRAM was 104.375 MiB at ready.

All 1,368 timed IDs, 24 texts and stops matched the [local
reference](reference.jsonl). The reference got the three delivery
times right, and `longest_run` passed five sandbox checks. The
reference cafe answer says $53; the correct result is $69. The
optimized outputs preserve that mistake. The [independent audit](audit.jsonl)
included six microbatch boundary cases, matching 1,081,212,928
projection values bitwise and all 354 greedy IDs. Tokenizer replay
and launch of the [unchanged policy](tuned.json) passed.

## Replay

```sh
python3 results/moe_reuse.py check evidence/moe-reuse-v1
```
