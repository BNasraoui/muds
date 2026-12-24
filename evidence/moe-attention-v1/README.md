# Pascal grouped attention screen

Standalone Qwen3-30B-A3B-shaped single-query attention on GTX 1070,
FP16 keys and values, 32 heads on four KV banks. Compare the b8057
tile launch to one warp per query head with shared keys. Keep the
stock partial-result combination. Each candidate matched all 128-vector
elements and both softmax metadata fields for every head and split,
399,360 FP32 values in total. Only the four-split, 256-position layout
qualified. Larger KV layouts did not have one split per 64 positions
and were skipped.

Mean CUDA event time in microseconds per tile launch, 500 launches
per pass in both orders, eight live lengths from 1 to 256:

| Stock | Two heads/block | Four | Eight |
| ---: | ---: | ---: | ---: |
| 6.847 | 11.134 | 8.823 | 8.122 |

Keep stock attention. These are isolated kernel times, not generation
rates. [Raw measurements](attention.log).

```sh
export LD_LIBRARY_PATH=out/gtx-build/bin:out/local/gtx-toolkit/lib64:out/local/gtx-toolkit/deps/nvidia/cublas/lib
out/local/gtx-toolkit/bin/nvcc -O3 -arch=sm_61 -std=c++17 -use_fast_math \
  -Iout/llama.cpp/ggml/include results/test_moe_attention.cu -Lout/gtx-build/bin \
  -lggml-cuda -lggml-base --cudart shared -ldl \
  -Xlinker --export-dynamic-symbol=cudaLaunchKernel -o out/test-moe-attention
out/test-moe-attention
```
