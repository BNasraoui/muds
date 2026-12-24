# Three-position AVX2 tails

Micro `7e3f136`, GTX 1070 and i7-7700K, Qwen3-30B-A3B-Instruct-2507
Q3_K_M. Group the final three or five inputs to each CPU expert as
3 or 3+2 rather than 2+1 or 4+1. Keep all expert choices and the
single-position decode arithmetic. The standalone CPU checks matched
417,792 Q3_K results and 245,760 Q4_K results against b8057.

External seconds start at ready and include all request gaps, prompt
processing, decode, rendering and IPC. Two passes per configuration.

| Session | CPU Q3/Q4 | Visible | Prompt s | Decode s | External s | Visible tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Development | 5/4 | 350 | 5.045 | 8.258 | 13.320 | 26.2755 |
| Development | 6/4 | 350 | 5.984 | 13.914 | 19.919 | 17.5712 |
| Development | 6/5 | 350 | 5.937 | 10.647 | 16.605 | 21.0781 |
| Development | 5/5 | 350 | 5.311 | 8.802 | 14.131 | 24.7676 |
| Transfer | 5/4 | 806 | 6.613 | 20.453 | 27.086 | 29.7571 |
| Transfer | 5/5 | 806 | 6.756 | 23.018 | 29.796 | 27.0507 |

**Keep 5/4.** No development challenger beat the control. The fastest
challenger, 5/5, handled 17,076 down inputs in triples on transfer
and lost both orders (15.146 → 17.036 and 11.940 → 12.760 s).
Host load was high around this experiment and even unchanged decode
varied substantially. These timings do not isolate a kernel penalty.

All 1,632 timed transfer IDs, 24 texts and stops matched the [local
answers](reference.jsonl). The museum calculation hit the token cap
before reaching a total in both arms. The other five tasks ended at
EOS. `neighbor_sums` passed five sandbox checks, and the agenda JSON
had the requested chronological order. The [audit](audit.jsonl)
matched 1,360,684,032 projection outputs, 69,435,392 merged values,
43,620,096 pinned values and 420 greedy IDs. Independent tokenizer
replay and saved-policy launch passed.

```sh
python3 results/moe_trio.py check evidence/moe-trio-v1
```
