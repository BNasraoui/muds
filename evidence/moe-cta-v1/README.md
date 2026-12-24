# Sharing activation words across Q3_K output rows

Micro `6a90d22`, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, GTX 1070.
Start from [the pinned handoff](../moe-bridge-v1/). A CUDA block
stages packed activation words and converted scales once for eight
query/key rows or four fused gate/up rows. The lane-level dot products,
ordered partial sums and warp reductions are unchanged.

The [standalone test](../../results/test_moe_cta.cu) compared 589,824
gate/up and 18,432 query/key outputs against the previous kernels.
The [event screen](microbench.log.gz) measures synthetic, isolated
launches. In its final two passes, variant 4 took 33.6 µs per query/key
pair versus 47.1 µs. Gate/up variant 3 took 83.3 µs versus 90.7 µs.

## Development

[Six prompts](../../results/moe_cases.json) in order 0, 1, 2, 2, 1, 0.
The [mode 2 audit](verify.jsonl) compared all 38,486,016 query/key
and 23,519,232 gate/up results against the original b8057 projections.
The [screen](screen.jsonl) delivered 350 visible tokens per arm.

| Shared inputs | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0, control | 4.495 | 8.562 | 13.074 | 26.77 |
| 1, query/key | 4.360 | 8.290 | 12.668 | 27.63 |
| 2, also gate/up | 4.361 | 8.274 | 12.651 | 27.67 |

Freeze mode 2. Only decode uses the new kernels. Prompt time varied
independently, and the 17 ms difference between the staged modes does
not establish a separate benefit for staging gate/up.

## Transfer: keep the control

On [six new prompts](../../results/moe_cta_cases.json), the paired
[trial](transfer.jsonl) matched all 2,168 timed token IDs, 24 texts
and 24 stop decisions against [local](reference.jsonl). Each arm
delivered 1,074 visible tokens, including the cost of prompt processing,
rendering, synchronization, IPC and gaps between requests.

| Mode | Prompt s | Decode ms/step | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 6.545 | 24.482 | 32.807 | 32.7374 |
| 2 | 6.367 | 23.926 | 32.034 | 33.5266 |

The aggregate rate increased 2.41%, but the forward pair regressed
(16.046 → 16.391 s) and the reverse pair improved (16.760 → 15.643 s).
No speedup credit. Including startup the mixed run delivered 25.05
visible tok/s. The separate [audit](audit.jsonl) matched 1,496,276,992
projection values, 79,552,512 merged sums, 57,946,304 pinned values
and 554 greedy IDs, including six boundary requests. Independent
tokenizer replay and saved-policy launch passed. `run_counts` passed
five sandbox checks and the harvest array was correct. The tile
answer reached its length cap before giving the box count.

```sh
python3 results/moe_cta.py check evidence/moe-cta-v1
```
