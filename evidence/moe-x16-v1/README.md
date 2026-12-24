# Same 30B split workload after reseating

GTX 1070, i7-7700K, Qwen3-30B-A3B-Instruct-2507 Q3_K_M. Replayed
the [×4 timeline](../moe-offset-timeline-v1/) after verifying the
[×16 link](../moe-pcie-v1/). Both runs used `out/moe-offset/server`
with the same binary and library hashes, CPU Q3 mode 5, CTA 4,
identical six prompts in order and fresh KV per request. Checked
the model hash, policy counters, local references and tokenizer.
All 392 generated IDs including six EOS, texts, stop decisions and
expert work matched. Only time fields differed between response rows.

| Link | Visible | Prompt s | Decode s | External s | Visible tok/s | Load s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ×4 | 386 | 2.987 | 8.937 | 11.934 | 32.35 | 28.671 |
| ×16 | 386 | 3.046 | 9.165 | 12.221 | 31.59 | 26.663 |

External intervals start at ready and include rendering, IPC and gaps.
The first four requests together took 93 ms less; the last two took
380 ms more. Hybrid expert time increased from 10.592 to 11.201 ms
per decode step, while gaps went from 4.370 to 4.335 ms and the GPU
tail from 7.942 to 7.954 ms. This single comparison across a reboot
does not isolate the effect of link width. No speedup credit.

## Replaying the current split policy

The [second session](bias/transfer.jsonl) repeats the [activation
correction comparison](../moe-bias-v1/) on its own six prompts with
`out/moe-bias/server`. Order 5, 9, 9, 5, 544 visible tokens per arm.
Compared with the ×4 session, only timing fields changed in the 24
response rows. All 1,112 IDs, texts and stops matched. Independent
tokenizer replay, placement checks and policy coverage passed.

| CPU Q3 | Link | Prompt s | Decode s | External s | Visible tok/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5 | ×4 | 5.165 | 12.456 | 17.638 | 30.84 |
| 5 | ×16 | 4.938 | 12.200 | 17.159 | 31.70 |
| 9 | ×4 | 4.793 | 12.330 | 17.139 | 31.74 |
| 9 | ×16 | 4.676 | 12.104 | 16.798 | 32.39 |

Mode 9 won both orders on ×16. Its rate was 2.03% above its own
historical ×4 run. This comparison crosses a reboot and is not a
controlled lane-width speedup. At 22.25 ms per decode step plus
8.60 ms prompt time per visible token, 60 visible tok/s would require
8.04 ms per decode step if all other time remained fixed.
