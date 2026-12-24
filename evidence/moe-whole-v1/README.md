# Single-handoff hybrid expert screen

GTX 1070 and i7-7700K, Micro `23fb5bb`. In the original hybrid path,
GPU gate/up results return to the host. The CPU computes SwiGLU and
packs Q8_K, then sends the activation back for GPU down projections.
Here all three matrices of a resident expert stay together. The GPU
reproduces the AVX2 activation, including its exponential polynomial,
and packs signed Q8_K with the first maximum breaking ties. Only the
final down vectors come back. Four host workers process the remaining
experts concurrently. Both arms use the same transposed Q3_K layout.

The standalone screen uses eight real experts from each of the 26
hybrid banks, synthetic FP32 inputs and mixing weights, and the original
Q3_K, Q4_K and Q5_K products. It includes transfers, host barriers,
waiting and the final router-order sum. It excludes routing, weight
admission, scheduler graph submission, attention, the 22-layer tail,
vocabulary and prompt work. **These are not inference rates.**

Independent checks matched 786,432 activation values, 3,072 Q8_K
blocks and, for each path, 3,833,856 down values and 479,232 sums
bitwise. Six passes alternate order; each point runs 16 sweeps of 26
layers. Pass zero had slower CPU-heavy cases; retain all samples.

| GPU experts out of 8 | Original median µs/layer | Single handoff µs/layer |
| ---: | ---: | ---: |
| 0 | 540.8 | 532.3 |
| 1 | 474.6 | 472.4 |
| 2 | 410.5 | 405.4 |
| 3 | 344.3 | 342.9 |
| 4 | 282.5 | 277.5 |
| 5 | 219.5 | 211.0 |
| 6 | 187.0 | 147.6 |
| 7 | 183.3 | 161.0 |
| 8 | 200.4 | 177.0 |

The minimum here is six resident experts and two CPU misses. The
zero-hit paths do the same work and show the scale of timing noise.

## Applying the measurements to observed routes

Use the [working-set simulator](../moe-working-set-v1/) to weight each
median by the frequency of that hit count across 45,006 hybrid layer
visits. The first 26 layers get padded whole slots. Allocate the
remaining 6,755.25 MiB budget to static compact tail experts. Ignore
page alignment here. The simulator assumes immediate admission of
all qualifying weights; the actual execution must pay for them.

| Whole slots / fixed | Tail slots | Hybrid split / whole ms/step | Prompt uploads MB/request | Decode uploads MB/step | Tail cold MB/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 13 / 8 | 128 | 8.35 / 8.15 | 297 | 13.42 | 0 |
| 13 / 4 | 128 | 7.70 / 7.44 | 534 | 21.78 | 0 |
| 26 / 13 | 112 | 6.14 / 5.67 | 772 | 26.65 | 5.48 |
| 39 / 20 | 96 | 5.43 / 4.85 | 1,128 | 27.34 | 26.77 |
| 52 / 26 | 81 | 5.18 / 4.57 | 1,544 | 24.67 | 56.88 |
| 65 / 40 | 65 | 5.13 / 4.51 | 1,480 | 19.25 | 98.42 |

The 26-slot region is worth testing first. Going from 26 to 39
saves an estimated 0.83 ms of hybrid computation but adds 21.29 MB
of cold tail reads, about 1.65 ms at peak measured upload bandwidth.

```sh
sh results/build_moe_split.sh whole
LD_LIBRARY_PATH=out/gtx-build/bin:out/local/gtx-toolkit/lib64:out/local/gtx-toolkit/deps/nvidia/cublas/lib \
  out/test-moe-whole out/Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf
python3 results/moe_working_set.py evidence/moe-partition-v1/all.routes.jsonl.gz \
  --screen evidence/moe-whole-v1/timing.txt
```
