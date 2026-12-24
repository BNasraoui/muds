# CPU preference for cold managed GPU weights

Micro `9dedb37`, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, GTX 1070.
The [48-layer calibration trace](../moe-partition-v1/) identifies
the 80 or 160 least frequently used experts across the last 22 layers.
Request CPU preference and prefetch for 177,979,392 or 355,938,304
bytes of managed memory inside their matrices. Add five or ten fixed
gate/up pairs per hybrid layer. This is a placement request: the
driver can migrate other pages. Free VRAM at ready was 104.375 MiB
for the unmodified allocation, 18.375 MiB for 80 and 662.375 MiB for 160.

Development requests only. Each process starts with a fresh model,
then serves six requests, with time measured externally from ready.
Forward 0/80/160 and reverse 160/80/0, 350 visible tokens per arm.

| Cold experts | GPU gate/up decode jobs | Prompt s | Decode s | Forward s | Reverse s | Visible tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 52,064 | 5.452 | 8.377 | 6.373 | 7.479 | 25.2670 |
| 80 | 59,104 | 8.671 | 33.262 | 9.260 | 32.791 | 8.3232 |
| 160 | 66,632 | 11.754 | 13.337 | 12.510 | 12.732 | 13.8659 |

**Reject both.** The 80-expert reverse pass was exceptionally slow,
but both variants lost in both orders. All 1,080 timed IDs, texts and
stops matched local references, and the separate 160-expert audit
matched 472,417,536 projection outputs and 180 greedy IDs. Independent
tokenizer replay passed. No transfer prompts were used.

```sh
python3 results/moe_map.py check evidence/moe-map-v1
```
