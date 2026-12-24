# Eight-row GPU expert input sharing

Micro `b38e6e4`, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, GTX 1070.
Compare [offset-binary CPU prompts and CTA 4](../moe-offset-v1/)
with CTA 5: eight gate/up rows and eight down rows per CUDA block.
The [isolated screen](../moe-partition-v1/) suggested about 0.19 ms
per decode step could be saved. Here the measurement is external,
charging prompt work, decode, rendering and gaps between requests.

| Session | Mode | Visible | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 4 | 350 | 5.476 | 9.474 | 14.969 | 23.3810 |
| Development | 5 | 350 | 4.570 | 8.258 | 12.845 | 27.2490 |
| Transfer | 4 | 742 | 4.859 | 17.228 | 22.104 | 33.5690 |
| Transfer | 5 | 742 | 4.710 | 17.211 | 21.937 | 33.8244 |

**Keep CTA 4.** Development was noisy: the first control pass took
8.752 s and its repeat took 6.217 s. Both [transfer](transfer.jsonl)
orders favored mode 5 (11.082 → 10.934 and 11.021 → 11.002 s), but
it saved just 0.75% overall. Of 167 ms saved, only 17 ms came from
decode, the only phase changed. Including load, the full mixed
transfer session delivered 22.40 visible tok/s.

All 1,508 timed transfer IDs, 24 texts and stops matched the [local
references](reference.jsonl). All six [fresh tasks](../../results/moe_warp_cases.json)
ended at EOS. `last_index` passed five sandbox checks, the packing
slip JSON was correct, and the cafe calculation returned $247.
The [audit](audit.jsonl) included six boundary cases. It matched
1,274,795,392 projection outputs, 65,441,792 merged values,
40,305,824 pinned values and 389 greedy IDs. Independent tokenizer
replay and saved-policy launch passed.

```sh
python3 results/moe_warp.py check evidence/moe-warp-v1
```
