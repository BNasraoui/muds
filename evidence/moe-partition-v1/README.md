# Where do the 48 layers actually route?

Qwen3-30B-A3B-Instruct-2507 Q3_K_M on GTX 1070. Intercept the
existing b8057 CUDA top-eight launches without splitting their graphs.
The [trace](all.routes.jsonl.gz) contains 139,747 lists for 24 requests:
1,205 prompt tokens on the first 47 layers, only the last prompt token
per request on layer 47, and 1,731 decode positions on all 48 layers.
All 76,336 lists for the first 26 layers matched both the corresponding
host copies and the [prior trace](../moe-residency-v1/). All outputs,
stops and token IDs matched. Tokenizer replay passed.

## Placement model

Hold out six requests at a time. Rank the 128 experts in each layer
on the other 18 requests by summed square roots of within-phase hit
fractions. Move the same number of lowest-ranked experts from each of
the 22 GPU layers to the host. Spend the released bytes on additional
fixed pairs and down matrices in each of the first 26 layers. Preserve
four prompt-local pairs and three prompt-local down matrices. Account
for Q3_K padding and the three Q5_K down banks.

| Removed per GPU layer | Fixed pairs / downs | First 26 MB/step | Last 22 MB/step | Tail layers with misses/step | Distinct cold prompt MB/request |
| --- | --- | ---: | ---: | ---: | ---: |
| Original profile | 14 / 3 | 327.19 | 0 | 0 | 0 |
| 0 | 14 / 3 | 313.43 | 0 | 0 | 0 |
| 8 | 20 / 10 | 274.37 | 1.17 | 0.51 | 11.09 |
| 16 | 27 / 16 | 240.70 | 5.48 | 2.22 | 47.62 |
| 32 | 40 / 30 | 180.40 | 26.77 | 7.81 | 190.28 |
| 56 | 60 / 50 | 112.33 | 79.20 | 15.58 | 613.34 |

These are logical host bytes, not physical bandwidth or generation
speed. A uniform split minimizes modeled reads near 56 but would
touch many host pages in the middle of the GPU tail. Across all 24
requests, 98 of 2,816 tail experts never fired. The next experiment
uses global rather than per-layer cold ranks. Every expert must remain
available, including those with zero calibration hits.

## Standalone screens

The [warp screen](warp.log.gz) matched 393,216 fused gate outputs and
1,048,576 down outputs against the staged policy. Gate variant 3
averaged about 81.6 vs 84.2 µs in the last two passes. Staging Q4_K
inputs across eight rows took 39.6 vs 45.8 µs. Combined, the difference
would be about 0.19 ms across 22 launches each, before integration.

The [cold down screen](cold.log.gz) matched 196,608 CPU outputs
bitwise against Micro's half-warp GPU down kernel using the same
Q8_1 input bytes. Four CPU workers took 26.6 µs for one expert
and 102.2 µs for four, excluding boundary traffic. These synthetic
screens do not contribute to visible throughput.

```sh
python3 results/moe_partition.py evidence/moe-partition-v1/all.routes.jsonl.gz
export LD_LIBRARY_PATH="$PWD/out/local/gtx-toolkit/lib64"
nvcc=out/local/gtx-toolkit/bin/nvcc
"$nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -Iout/llama.cpp/ggml/include \
  results/test_moe_warp.cu --cudart shared -ldl -o out/test-moe-warp
out/test-moe-warp
g++ -O3 -std=c++20 -march=native -fopenmp -ffp-contract=off -Wall -Wextra -Werror \
  -c results/moe_cold.cpp -o out/moe-cold.o
"$nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -Iout/llama.cpp/ggml/include \
  results/test_moe_cold.cu out/moe-cold.o --cudart shared -lgomp -ldl -o out/test-moe-cold
OMP_DYNAMIC=FALSE out/test-moe-cold
```
