# Half-width diagnostic: rejected for output drift

This is a different 16,036,608,000-parameter model, **not** an exact
speedup of the 30B parent. The child [trial](trial.jsonl) used stock
b8057 CUDA execution with all 48 layers and the output on the GTX 1070,
FP16 KV, 2,048 context, and 283.75 MiB available after loading. The
input embedding table stayed on the host. The pinned [parent reference](../moe-x16-elastic-v1/transfer/reference.jsonl)
uses `local`. These six prompts had already been used for the ×16
transfer test; none appeared in calibration.

| Fresh requests | Visible tokens | Prompt s | Decode s | External s | Visible tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 forward + 6 reverse | 798 | 2.178 | 15.858 | 18.240 | 43.75 |

23.529 s additional startup; 19.10 visible tok/s including startup.
All six answers repeated exactly, but only `harbor` matched the parent.
There were 74 common initial visible IDs in total across the six
answers before their respective first divergences, and no EOS vs cap
changes. `runs` passed the five local sandbox checks. `pages` returned
575 instead of 535. The Spanish answer switched to English for “east”
and translated library as bookstore. The physics answer called the
Doppler effect “Dop sound”. The original split model is preferable.

## Construction

At `e86e8b2`, use the original Q3_K_M checkpoint and the preserved
`out/moe-bias/local-server`. The calibration callback reads the routed
SwiGLU results from a separate diagnostic run. Across 30 requests it
observed 1,439 input tokens and 1,905 decode steps, or 1,272,824
expert selections. Only the final prompt position uses layer 47's
experts. Of 6,144 experts, 137 were unseen.

The [builder](../../results/moe_child.py) ranks channels by summed
squared activation times squared down-column norm, with a four-sample
gate/up weight-norm prior scaled to the layer mean. This is a proxy,
not the [paper's gradient-based Fisher score](../moe-fisher-v1/).
Keep 384 of 768 channels in each expert, in original order. Copy
the Q3_K gate/up rows and requantize the matching down columns to
Q4_0 (384 is not divisible by 256). Keep all routers and top eight.
Both pruning and requantization can affect answers, as can changing
execution backends. The result occupies 7,766,079,488 bytes.

The [layout audit](layout.json) matched all 435 other tensors and
4,718,592 selected Q3_K rows. For down matrices 0, 63 and 127 in
every layer, relative L2 error from Q4_0 repacking ranged from
8.50% to 9.37%. The [weight manifest](weights.sha256) identifies
the local child and mask. No weights are checked in.

```sh
python3 results/moe_child_check.py evidence/moe-child-v1
# From e86e8b2 with the preserved local calibration and build tree:
sha256sum -c evidence/moe-child-v1/calibration.sha256
PYTHONPATH=out/llama.cpp/gguf-py python3 results/moe_child.py out/moe-child out/child-rebuild
```

Append `--verify` and the pinned tokenizer path to the first command
for independent tokenizer replay. Compile the standalone client as in
`results/build_moe.sh` with `-DMICRO_CHILD` and a separate output path.
It accepts `MODEL child 48 json`. The calibration interposer is a
C++17 shared library from `results/test_moe_energy.cpp` built with
`-O3 -shared -fPIC -ldl` and the same llama and ggml headers. Set
`LD_PRELOAD` to that library and `MICRO_ENERGY` to a fresh file for
the `local 26 json` calibration session only.
