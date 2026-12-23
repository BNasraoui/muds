# Micro and stock CUDA llama.cpp on the GTX 1070

The [card](Micro-Blood.png) shows visible output throughput on all 164
HumanEval tasks. Each engine took one request at a time, with a fresh
history, the same Qwen3-8B Q5_0 GGUF, chat template, greedy decoding,
384-token cap and 29,393 prompt tokens. The external wall clock includes
all prompt work, generation, detokenization, IPC and gaps between requests.
The comparison excludes loading the engines.

| Engine | Visible tokens | Wall seconds | Tokens/s | Passed |
| --- | ---: | ---: | ---: | ---: |
| [CUDA llama.cpp b8057](fresh.jsonl) | 11,767 | 480.357 | 24.496 | 130 |
| [Early Micro, adaptive 0.6B draft](../baseline/) | 11,885 | 235.450 | 50.478 | 131 |
| [Micro with DFlash](../adaptive-2k-v1/) | 11,885 | 113.491 | 104.722 | 131 |

4.28× is the ratio of the unrounded rates (4.275017×). The ratio of elapsed
times is 4.23×. Both Micro runs matched all 12,048 independently generated
Micro greedy IDs. Stock and Micro differ on 34 texts and five official
verdicts: three gains and two losses for Micro. The separate 110.70 tok/s
result uses exact prefix reuse and is not part of the card's ratio.

The [stock driver](stock-requests.cpp) links the unmodified GPU library
at revision `684b36101c9eeb7e89c9e602f9ded05f1353a0c6`. It uses the
library's greedy sampler with Flash Attention, FP16 KV, a 2,048-token
context, four host threads and all 37/37 layers offloaded. Micro uses
FP32 KV. See [GPU build](../../gpu/README.md) and [device log](gpu.txt).

To reproduce the comparison from the Micro root on the prepared machine
with a fresh output directory:

```sh
export LD_LIBRARY_PATH="$PWD/out/gtx-build/bin:$PWD/out/local/gtx-toolkit/lib64"
g++ -O3 -std=c++20 -march=native -Wall -Wextra -Werror \
  -isystem out/llama.cpp/include -isystem out/llama.cpp/ggml/include \
  -isystem out/llama.cpp/vendor evidence/stock-v1/stock-requests.cpp \
  -Lout/gtx-build/bin -lllama -o out/stock-requests
export PYTHONPATH=results
mkdir out/stock-new
python3 - <<'PY'
from pathlib import Path
import quality, request_bench
tasks = quality.dataset(Path("out/HumanEval.jsonl.gz"))
request_bench.generate("out/Qwen3-8B-Q5_0.gguf", tasks, "fresh",
                       Path("out/stock-new/fresh.jsonl"), "stock-requests")
PY
python3 evidence/stock-v1/stock_analysis.py out/stock-new
```

The shared client supplies a draft path as its second argument. The
stock driver ignores that argument and loads only the 8B target.
To rescore the recorded run instead, use `PYTHONPATH=results python3
evidence/stock-v1/stock_analysis.py evidence/stock-v1` with the pinned
dataset and [local test sandbox](../../results/quality-audit/HANDOFF.md).
