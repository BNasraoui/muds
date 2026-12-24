# One Q8_1 packing per Q/V/K group

GTX 1070, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, `7cb656e`. The
[diagnostic trace](probe.log.gz) counted 167 single-row 2048-wide
packings per decode step: 48 × 3 attention, 22 gate/up, one vocabulary.
CTA 6 uses a private packed buffer and skips 96 per step. This
comparison used CPU Q3 mode 5 in both arms, not the later mode 9.

| Set | CTA | Visible | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 4 | 350 | 4.511 | 8.295 | 12.823 | 27.29 |
| Development | 6 | 350 | 4.322 | 8.025 | 12.362 | 28.31 |
| Transfer | 4 | 770 | 5.062 | 17.609 | 22.689 | 33.94 |
| Transfer | 6 | 770 | 5.007 | 17.534 | 22.556 | 34.14 |

Two passes per arm, external intervals after load including all
requests and gaps. Forward 11.406 → 11.245 s, reverse 11.283 →
11.312 s. Saving 0.58% overall and losing reverse fails promotion.
All 1,560 timed transfer IDs, 24 texts and stops matched `local`.
The reference also capped the rail answer and misordered the two
most expensive fruits. Five sandboxed rotation tests passed.

Separate audit including boundary prompts: 37,440 reused packings
recomputed and compared across 86,261,760 bytes; 1,313,458,432
projections, 67,305,472 sums, 41,695,680 pinned values and 402 greedy
IDs matched. Tokenizer and launcher replay passed.

```sh
python3 results/moe_qkv.py check evidence/moe-qkv-v1
```
