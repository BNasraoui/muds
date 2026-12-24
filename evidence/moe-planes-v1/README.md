# Plane layout for hybrid Q3_K projections

GTX 1070, standalone synthetic comparison against `project` in
`moe_split.cu`. Transpose groups of 16 rows into contiguous high bits,
low bits and headers. Variant 5 stages the input and unrolls four
blocks. All five candidates together matched 6,028,800 FP32 outputs
bitwise, including 1,024-job batches. Means of four passes, µs/launch:

| Jobs | Original | Variant 5 |
| ---: | ---: | ---: |
| 2 | 20.593 | 6.909 |
| 6 | 74.463 | 24.461 |
| 10 | 104.528 | 38.242 |
| 16 | 155.553 | 57.780 |
| 128 | 850.917 | 427.750 |
| 384 | 2399.289 | 1272.890 |
| 1024 | 6279.163 | 3386.358 |

The same 16 slots are reused. Timings exclude transpose, uploads,
readback and concurrent CPU work. No end-to-end speedup claimed.

```sh
out/local/gtx-toolkit/bin/nvcc -std=c++17 -O3 -arch=sm_61 results/test_moe_planes.cu -o out/test-moe-planes
out/test-moe-planes
```
