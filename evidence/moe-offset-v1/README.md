# Offset-binary CPU prompt groups

Micro `6ccd06e`, i7-7700K and GTX 1070, Qwen3-30B-A3B-Instruct-2507
Q3_K_M. Start from [the staged GPU policy](../moe-stage-v1/). For
groups of two or four prompt positions assigned to the same expert,
flip the sign bit of each Q8_K activation byte once. The unsigned
AVX2 multiply then needs a correction of 128 times the weights,
shared across the group. Pairwise 16-bit intermediates cannot
saturate: two terms have magnitude at most 2 × 255 × 4. Singletons,
GPU jobs and decode retain signed activations.

The [standalone test](../../results/test_moe_q3.cpp) matched 344,064
outputs against the CPU backend. The [warm tile benchmark](microbench.log.gz)
averaged 46.09 → 41.69 ns/output for four inputs, 56.98 → 54.98 for
two, and 79.48 → 80.00 for one. This excludes input conversion.

## Development and fresh transfer

Two passes each, order 4, 5, 5, 4. Time starts at ready and includes
all requests, gaps, prompt processing, decode, IPC and rendering.

| Session | CPU Q3 | Visible | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Development](screen.jsonl) | 4 | 350 | 4.522 | 8.064 | 12.603 | 27.7712 |
| Development | 5 | 350 | 4.308 | 8.082 | 12.405 | 28.2138 |
| [Transfer](transfer.jsonl) | 4 | 772 | 6.091 | 18.139 | 24.249 | 31.8358 |
| Transfer | 5 | 772 | 5.747 | 17.801 | 23.565 | 32.7608 |

**Promote mode 5.** Development saved 1.57% external time. On
[six new prompts](../../results/moe_offset_cases.json) both transfer
orders won (11.856 → 11.735 s and 12.393 → 11.829 s), +2.91% aggregate
throughput. Five tasks improved on average; postage lost 0.19%. Mode
5 handled 167,576 grouped prompt projections. Prompt processing fell
5.66%; the separate variation in decode time cannot be attributed to
this change. Mixed transfer including startup was 22.57 visible tok/s.

All 1,568 timed IDs, 24 texts and stops matched [local](reference.jsonl).
All six tasks ended on EOS. The [independent audit](audit.jsonl),
including six boundary requests, matched 1,357,884,416 projections,
70,340,608 merged values, 41,909,504 pinned values and 404 greedy IDs.
Tokenizer replay and saved-policy launch passed. `flatten_once` passed
five sandbox checks including nested lists and iterators. The ticket
answer was $829 and the shipping JSON was correct.

```sh
python3 results/moe_offset.py check evidence/moe-offset-v1
python3 results/moe_budget.py evidence/moe-offset-v1
```
