# Expert routing across prompt microbatches

The [first page audit](../moe-pages-v1/) assumed 48 CUDA router
launches in every chunk. Trace the local b8057 server with the
original [six boundary requests](../moe-split-v1/boundary.json)
and the existing `moe-top-trace.so` observer. All six responses
matched the original local IDs, texts, stops and tokenizer checks.
The trace contains 717 fused launches and 28,071 top-eight lists.
All 15,522 observed host copies matched the corresponding CUDA lists.

| Prompt tokens | Router launches per prompt chunk |
| ---: | --- |
| 31, 32, 128 | 48 |
| 129, 135, 136 | 47 then 48 |

When the prompt continues in the next chunk, layer 47 has no
output positions, so its experts do not run. In the last chunk
only one position reaches its experts. A simple modulo-48 counter
would use the wrong expert permutation after the first chunk.
`991018e` checks the expected row count at each launch and resets
the layer at the actual chunk boundary. The observer explicitly
synchronizes; its elapsed times are not generation benchmarks.

```sh
python3 results/moe_map.py trace evidence/moe-pages-v2
```

## Frozen retest

GTX 1070, Qwen3-30B-A3B-Instruct-2507 Q3_K_M. Use the same
[160-expert placement](../moe-pages-v1/plan160.json) and the
[same six references](../moe-pages-v1/reference.jsonl). This is a
regression test. Two passes, 640 visible tokens per arm. External
time starts at ready and includes prompt processing, rendering and
gaps. Each arm started from a new model load for each pass.

| Cold experts | Prompt s | Decode s | Forward s | Reverse s | Visible tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.089 | 17.017 | 12.746 | 10.382 | 27.6721 |
| 160 | 5.199 | 16.014 | 11.512 | 9.721 | 30.1409 |

Both orders favored the challenger, but timings varied with host load.
All 1,304 timed IDs, 24 texts and stops matched. The [independent
audit](retest/audit.jsonl), including all six microbatch boundaries,
matched 1,186,711,808 projections, 62,672,896 merged values,
34,853,312 pinned values and 338 greedy IDs. The two passes placed
identical work per task, with 127,048 gate/up decode jobs on CUDA
versus 97,196 in the control. Tokenizer replay passed.

```sh
python3 results/moe_map.py check evidence/moe-pages-v2/retest --stage retest
```

## Independent confirmation: keep the control

The repaired binary and plan stayed frozen for [six new requests](../../results/moe_remap_cases.json).
Each arm generated 722 visible tokens in two passes. All 1,468 timed IDs,
24 texts and EOS decisions matched [local answers](confirm/reference.jsonl).

| Cold experts | Prompt s | Decode s | Forward s | Reverse s | Visible tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.618 | 17.544 | 11.048 | 12.136 | 31.1421 |
| 160 | 5.382 | 17.567 | 10.836 | 12.135 | 31.4313 |

The 260 MiB of host-backed pages paid for seven more gate/up pairs per
hybrid layer. CUDA handled 136,748 rather than 109,672 decode projections
out of 300,352, yet total decode took 22 ms longer. External time fell
23.184 → 22.971 s (0.92%), short of the 1% threshold; only 1.4 ms of
that saving came from reverse order. Including both model loads, cold
totals were 72.175 and 76.595 s respectively. No promotion.

The [audit](confirm/audit.jsonl) matched 1,268,852,352 projection outputs,
65,708,032 sums, 39,236,704 pinned values and 379 greedy decisions,
including the six boundary prompts. Independent tokenizer replay passed.
`collapse` passed five sandbox checks including `None` and nested lists.
The bus calculation returned 33 empty seats and the temperature object
had the four correct numeric values in alphabetical order.

```sh
python3 results/moe_map.py check evidence/moe-pages-v2/confirm --stage confirm
```
