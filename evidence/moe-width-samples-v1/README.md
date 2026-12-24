# Fewer projection submissions do not make verification cheap

Micro `8401a17`, GTX 1070, full 30B Q3_K_M. Repeat the
[single-column intervention](../moe-width-expert-v1/) with dense
positions represented as independent samples of one column each.
Broadcast each weight tensor over those samples without copying data.
Submit the 22 layers' routed products in groups of up to four, where
b8057 still uses the one-column reduction tree. The probe reserves
three prompt-selected pairs instead of four per hybrid layer, saving
34.125 MiB. All widths have the same settings and 2,048 context;
83.56 MiB free at ready. Width one matched the original reference.

These timings cover scoring 64 **input** positions on each of three
prompts including all vocabulary choices. They exclude the prefix and
do not measure generated throughput.

| Width | Projection submissions / suffix | ms/input | Hybrid graphs | GPU tail | Other | Different choices / 192 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | regular decode | 22.216 | 9.758 | 7.962 | 4.496 | 0 |
| 2 | 9,824 | 24.340 | 9.675 | 10.681 | 3.984 | 5 |
| 4 | 4,912 | 22.068 | 8.557 | 10.141 | 3.370 | 0 |
| 8 | 2,984 | 20.253 | 7.384 | 9.858 | 3.011 | 0 |
| 16 | 2,020 | 18.968 | 6.417 | 9.712 | 2.839 | 0 |
| 32 | 1,538 | 18.076 | 5.597 | 9.697 | 2.782 | 0 |
| 64 | 1,297 | 18.435 | 6.018 | 9.684 | 2.732 | 0 |

Widths 4–64 matched 960 choices and 92,160 K/V rows. Width two
diverged in layers 1–2. Even after cutting 19,648 submissions to
1,297 at width 64, the GPU still does a separate weight product for
each position. The fastest matching width exceeded the entire 16.67 ms
budget before drafting or prefill. Keep this diagnostic only.

```sh
python3 results/moe_width.py check evidence/moe-width-samples-v1 --samples
```
