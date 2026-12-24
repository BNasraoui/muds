# Four-way AVX2 gate/up reuse

Qwen3-30B-A3B-Instruct-2507 Q3_K_M on the i7-7700K (four workers)
and GTX 1070, `split` 26, dispatch 1, prefetch, down overlap. Source
`b082e2e`. The only policy change is `MOE_CPU_Q3=3` → `4`. Both use
the same single-input decode kernel. Each CPU worker visits a routed
expert's rows in tiles of 16, now consuming four independent Q8_K
activation vectors per Q3_K unpack where possible, then pairs, then
singles. No repacking of the checkpoint and no cross-request batching.

The [screen](screen.jsonl) and [fresh trial](transfer.jsonl) both ran
in order 3, 4, 4, 3. Six [new prompts](../../results/moe_quad_cases.json)
gave 610 visible tokens per policy across two passes. Only visible
tokens count. External intervals include tokenization, prefill, decode,
transfers, waits, output rendering, IPC and request gaps.

| Mode | Prefill s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 3: pairs | 8.330 | 17.778 | 26.125 | 23.35 |
| 4: quartets then pairs | 7.878 | 17.681 | 25.576 | 23.85 |

Prompt time fell 5.42% and throughput rose 2.15%. The two pass
comparisons were 13.117 → 12.768 s and 13.008 → 12.808 s. Mean
elapsed time fell on all six requests. The small decode difference
is variation, not an optimization. The mixed session including one
21.829 s startup delivered 1,220 visible tokens at 16.59 tok/s.

Of 241,060 CPU prompt gate/up jobs per policy, mode 3 paired
217,672. Mode 4 grouped 179,776 in quartets and 37,896 in pairs.
The remaining 23,388 used stock dots in both. Counting one matrix
unpack per quartet, pair or single gives 132,224 versus 87,280,
33.99% fewer. These are logical unpack counts, not measured DRAM reads.

The [local reference](reference.jsonl) misses the train ordering and
Nina's net expense. It passes `runs` on empty, singleton, repeated
and empty-string cases. Equivalence includes the model's mistakes.
All timed answers matched it. A separate [audit](confirm.jsonl) of
the six fresh and six microbatch boundary prompts matched 982,532,096
projection values bitwise and all 323 IDs, 12 texts and 12 stops.
Tokenizer replay passed. The standalone CPU differential test checked
172,032 outputs including 98,304 from the four-way path.

The development screen measured 22.64 versus 23.20 visible tok/s.
The checkpoint, timings and prompt sets for other experiments are
documented separately. Do not compound throughput ratios across them.
The preserved `out/moe-quad-server` is the split binary used for this
measurement; the reference was generated with `out/moe-local-server`
SHA-256 `fe2266074a2050fea4d7925a5d9f26d156933834be3b34cc61f657412c33f114`.

## Replay

See [build and measurement](../../results/moe.md). Replay from the
root; each command also checks the development screen. Append
`--verify` and the pinned tokenizer path for independent decoding.

```sh
python3 results/moe_cpu.py check evidence/moe-quad-v1 transfer --quad
python3 results/moe_cpu.py check evidence/moe-quad-v1 confirm --quad
```
