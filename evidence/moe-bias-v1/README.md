# Precompute the Q3_K correction per activation

GTX 1070, i7-7700K, Qwen3-30B-A3B-Instruct-2507 Q3_K_M. The
[AVX2 kernel](../../results/moe_bias.h) from `8eb5c2f` subtracts
four times each activation pair sum from unsigned weight products.
The same correction works across rows. CUDA gets the original inputs.
Standalone testing matched 172,032 results. Median warm tile ns/output
for one/two/four inputs fell from 78.33/56.73/44.17 to
68.65/48.65/38.68; timings exclude conversion.

Two passes per arm, reversing order. The control uses the
[offset policy](../moe-offset-v1/). Modes 7/8/9 apply the correction
at decode, prompt processing or both. Intervals start after model
load and include prompt processing, generation, IPC, rendering and gaps.

| Set | CPU Q3 | Visible | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 5 | 350 | 4.697 | 8.409 | 13.123 | 26.67 |
| Development | 7 | 350 | 4.442 | 8.013 | 12.472 | 28.06 |
| Development | 8 | 350 | 4.198 | 8.071 | 12.285 | 28.49 |
| Development | 9 | 350 | 4.236 | 8.007 | 12.260 | 28.55 |
| Fresh | 5 | 544 | 5.165 | 12.456 | 17.638 | 30.84 |
| Fresh | 9 | 544 | 4.793 | 12.330 | 17.139 | 31.74 |

Mode 9 won both fresh orders (8.886 → 8.606 and 8.752 → 8.533 s).
It covered 149,900 prompt and 134,276 decode jobs. Throughput rose
2.91%, mostly from prompt time. CPU pressure rose during the session;
the small difference between modes 8 and 9 on development is inconclusive.
All 1,112 timed transfer IDs, 24 texts and stops matched `local`.
The separate audit including six boundary cases matched 1,120,911,616
projections, 61,288,448 sums, 29,721,536 pinned values and 290 greedy IDs.
Tokenizer replay, launcher replay, five sandboxed `ends` cases, 43
remaining eggs and the bicycle JSON passed. Retain mode 9 for split.

```sh
python3 results/moe_bias.py check evidence/moe-bias-v1
sha256sum -c evidence/moe-bias-v1/runtime.sha256
```
