# One transfer per decode step did not pay off

Micro `1e2872a`, GTX 1070, Qwen3-30B-A3B-Instruct-2507 Q3_K_M.
Mode 3 batches up to eight pairs and five down matrices into one
pinned buffer and scatters into the chosen slots on the GPU. The
extra buffer left 88.375 MiB free at ready. It reproduced the
[mode 1](../moe-elastic-v1/) placement schedule, including 2,084
pair and 1,214 down updates, over two passes.

Development screen, separate processes in order 0, 3, 3, 0. Each
process used fresh KV for each of six requests and external intervals
after startup. The [audit](verify.jsonl) checked 304,152,576 hybrid
projection outputs bitwise against AVX2. All 720 timed token IDs,
24 texts and stop decisions matched, including tokenizer replay.

| Mode | Prompt s | Decode s | Wall s | Visible tokens | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0, fixed control | 4.676 | 8.516 | 13.209 | 350 | 26.50 |
| 3, bulk scatter | 4.746 | 8.857 | 13.620 | 350 | 25.70 |

Both orders lost. The [separate timeline](time3.jsonl) measured
10.157 ms per step in the hybrid expert graphs and 10.810 ms in
the GPU tail. Keep the control and skip held-out transfer.

```sh
python3 results/moe_elastic.py check evidence/moe-bulk-v1 --bulk
```
