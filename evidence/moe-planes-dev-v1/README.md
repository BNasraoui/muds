# In-place hybrid Q3_K planes: no external gain

GTX 1070 Gen3 ×16, full Qwen3-30B-A3B-Instruct-2507 Q3_K_M.
Both builds at `4ac2cf5` use [elastic mode 1](../moe-x16-elastic-v1/),
CPU Q3 mode 9 and staged CUDA mode 4. The challenger transposes
uploaded weights in place and runs [variant 5](../moe-planes-v1/).
All fixed, prompt and decode uploads participate. One process per
pass, six development prompts, fresh KV, order 0, 1, 1, 0. Exclude
startup and the independent audit from the timed comparison.

| Cache | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| Original | 4.449 | 7.666 | 12.133 | 28.85 |
| Planes | 4.521 | 7.601 | 12.141 | 28.83 |

350 visible tokens per arm. Forward 6.107 → 6.060 s, reverse
6.026 → 6.082 s. The isolated projection improvement did not
transfer to whole requests. Reject at development. Each arm made
2,084 pair and 1,214 down updates. All 720 timed IDs, 24 texts
and stops matched the original `local` reference. The separate
audit checked 472,417,536 projections (including 130,351,104
hybrid gate/up values) and 180 greedy decisions.

The initial full-scratch preflight stopped before model loading:
7,906 MiB available vs 7,907 required. The two `narrow` builds
use a 3 MiB GPU result buffer instead of 6 MiB. They keep the
same context, microbatch and all expert slots, copying completed
tiles back before reusing space. Every session reported 65.44 MiB
free at ready. All three GPU tests (standard, narrow, narrow-planes)
matched 1,062,912 Q3_K values, 5,533,696 each for Q4_K and Q5_K
and 144 greedy IDs, including the 384/385-job boundary.

```sh
python3 results/moe_planes.py check evidence/moe-planes-dev-v1
```

Append `--verify` and the pinned tokenizer path to replay tokenization.
`servers.json` fingerprints the two actual executables. See the
[build commands](../../results/moe.md#hybrid-cache-layout-diagnostic).
