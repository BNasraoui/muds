# Restoring the tested state is possible, but too expensive this way

GTX 1070, full 30B Q3_K_M, `ee8ed32`. Extend the
[projection isolation](../moe-width-slice-v1/) to the three routed
products in each of the 22 GPU expert layers plus the vocabulary head.
Keep all eight expert IDs in router order. The CUDA backend sees one
position for each of those products, with the original batch still
used for the other nodes. This also changes which nodes can be fused.
The driver checks 19,648 single-row submissions per 64-position
multi-position pass. Free memory at ready: 67.375 MiB.

| Width | ms/scored input | Changed choices / 192 | First changed K/V layer |
| ---: | ---: | ---: | --- |
| 1 | 22.005 | 0 | reference |
| 2 | 24.662 | 5 | 1–2 |
| 4 | 22.311 | 0 | none |
| 8 | 20.694 | 0 | none |
| 16 | 19.697 | 0 | none |
| 32 | 19.176 | 0 | none |
| 64 | 18.278 | 0 | none |

At widths 4–64, 960 choices and 92,160 FP16 K/V rows match width one
on the three tested suffixes. This does not certify other contexts.
Width two still diverges. Even at width 64, the GPU tail alone took
9.964 ms per position. Scoring exceeds the entire 16.67 ms budget
before prompt processing or proposals. Keep this as a correctness
diagnostic only. These measurements are not generated throughput.

```sh
python3 results/moe_width.py check evidence/moe-width-expert-v1 --expert
```
