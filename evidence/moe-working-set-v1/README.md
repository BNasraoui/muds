# Can the full model stream just the weights this answer needs?

Offline simulation only. The exact [48-layer trace](../moe-partition-v1/)
contains 1,731 decode steps and 1,734 visible tokens on 24 requests.
A request uses **2,931.67 distinct experts on average** during decode.
There is room for 3,120 compact whole experts in 6,690.94 MiB
(65 per layer, accounting for Q5_K). This observation uses hindsight;
the simulated scheduler never sees future tokens.

Hold out six requests at a time. Rank permanent slots using the other
18 requests. Fill remaining slots by observed prompt counts. Add six
to each selected expert's count after charging that decode position;
re-rank the mutable slots, breaking ties by training rank. Reset
mutable slots per request. No changes to router decisions.

| Fixed per layer | Prompt cold MB/request¹ | Decode cold MB/step | Layers with misses/step | Prompt admissions MB/request | Decode admissions MB/step | All-GPU PCIe ms/visible² |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 1948 | 221.3 | 38.45 | 0 | 0 | 19.20 |
| 60 | 2284 | 124.2 | 26.03 | 529 | 17.4 | 12.05 |
| 52 | 2867 | 84.7 | 20.65 | 1373 | 27.8 | 9.62 |
| 40 | 3817 | 63.1 | 17.43 | 2625 | 34.0 | 8.97 |
| 32 | 4516 | 55.1 | 16.05 | 3448 | 35.3 | 9.11 |
| 16 | 6025 | 47.7 | 14.46 | 5090 | 36.4 | 10.15 |
| 0 | 7620 | 45.0 | 13.80 | 6751 | 36.3 | 11.65 |

¹ Count one copy of each missing prompt expert, even when multiple
positions use it. All these prompts fit in one microbatch.

² If every miss runs on GPU, divide combined cold bytes by the measured
[12.909 GB/s](../moe-pcie-v1/) and by visible tokens. Admissions are
already included. This is optimistic link occupancy, not additive
wall time. It ignores GPU execution, launch and synchronization costs,
packing and contention. A CPU fallback would require uploads only for
admissions, but must also compute misses and hand back results.

The lowest link occupancy here is more than half of 16.67 ms. Loading
every cold weight on demand would require substantial overlap. Keeping
misses on the CPU is more promising if the growing GPU share can
execute concurrently and preserve the two original dot-product orders.

```sh
python3 results/moe_working_set.py evidence/moe-partition-v1/all.routes.jsonl.gz
```
