# Whole-expert placement on the GTX 1070

Full 30B Q3_K_M, Gen3 ×16. The challenger at `77a7370` exchanges
668 MiB of complete 2 MiB CUDA pages from 352 infrequent tail
experts for larger hybrid banks. The original tail weights remain
accessible via host-backed pages. Both arms use 3 MiB of CUDA result
scratch, 2,048 context, all eight selections and fresh requests.
See [the layer-level screen](../moe-whole-v1/) for the arithmetic.

The control runs [elastic mode 1](../moe-x16-elastic-v1/) with
18 gate/up and six down slots per hybrid bank. The challenger has
25 whole slots: 12 fixed, up to three filled from the prompt, the
rest populated from observed requests' routes within that request.
Its decode path runs the activation and Q8_K conversion on the GPU
for each resident expert. No cached intermediate activation is
transferred in timed runs. The intervention includes placement,
layout and computation together.

## Development

Separate processes in order control, joined, joined, control. Each
timed arm emitted 350 visible tokens over two passes. External time
starts at ready, includes prompt processing, updates, IPC and gaps,
and excludes the independent projection audit.

| Policy | Prompt s | Decode s | Forward s | Reverse s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elastic | 4.438 | 7.620 | 5.999 | 6.077 | 12.076 | 28.98 |
| Joined | 4.130 | 7.399 | 5.782 | 5.765 | 11.547 | 30.31 |

4.38% less external time. GPU down hits increased from 21,124 to
41,404 during decode and from 22,276 to 46,424 during prefill.
Joined admitted 2,868 whole experts during decode. All 720 timed IDs,
24 texts and stop decisions matched `local`. The independent audit
checked 472,417,536 projections, 21,725,184 router-ordered sums,
18,602,688 pinned handoff values and 180 greedy decisions.
Ready reserve was at least 65.25 MiB.

## Frozen transfer: promote joined on ×16

The [six fresh requests](../../results/moe_joined_cases.json) used the
same [server fingerprints](transfer/servers.json) and placement plan as
development. Each timed policy produced 838 visible tokens, processing
584 prompt positions and running 836 decode steps. All 1,696 timed IDs,
24 texts and stop decisions matched [local](transfer/reference.jsonl).

| Policy | Prompt s | Decode s | Forward s | Reverse s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elastic | 5.048 | 18.377 | 11.418 | 12.030 | 23.448 | 35.7387 |
| Joined | 4.794 | 16.382 | 10.618 | 10.579 | 21.197 | 39.5337 |

Throughput rose 10.62% (9.60% less time). Of the 2.251 s saved,
1.995 s came during decode. GPU down hits rose from 60,322 to 110,880
in decode and 27,718 to 55,910 in prefill. Joined admitted 4,806
whole experts during decode. The timed runs had 68.81 MiB free at
ready. The joined server took 19.69–20.74 s to load separately.

The [audit](transfer/audit1.jsonl) also includes the 31, 32, 128,
129, 135 and 136 token boundary cases. It checked 1,378,393,088
projection values, 69,595,136 sums, 45,330,688 pinned handoff values
and 436 greedy decisions. The independent tokenizer replay passed.
The bakery answer ended in 71 rolls, the class counts were 7, 6, 0,
and `interleave` passed six sandbox cases. The mirror explanation
hit its length cap in all arms.

```sh
python3 results/moe_joined.py check evidence/moe-joined-v1 --transfer
```

Add `--verify` and the pinned tokenizer path to check all texts and
run the three reference answer checks (requires bubblewrap).
