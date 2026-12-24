# Precomputed Q4_K activation sums

The [AVX2 probe](../../results/test_moe_sums.cpp) replaces the 16
short sums in each private Q8_K block with eight pair sums before
projecting. All 229,376 outputs matched the pinned CPU reference
bitwise. Median nanoseconds per output across six alternating passes
on the i7-7700K, with the 16-row weight tile hot and preparation
excluded:

| Inputs | Original | Prepared |
| ---: | ---: | ---: |
| 1 | 30.816 | 33.550 |
| 2 | 24.666 | 24.750 |
| 4 | 21.538 | 20.196 |

The spread in [individual passes](sums.log) exceeds even the four-way
difference. No consistent benefit across shapes and no inference claim.
Keep original CPU down products.

```sh
g++ -O3 -march=native -std=c++20 -isystem out/llama.cpp/ggml/include \
  results/test_moe_sums.cpp -Lout/gtx-build/bin -lggml-cpu -lggml-base -o out/test-moe-sums
LD_LIBRARY_PATH=out/gtx-build/bin out/test-moe-sums
```
