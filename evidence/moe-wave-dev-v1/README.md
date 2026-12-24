# Asynchronous prompt uploads: keep three picks

Micro `d20eb02`, full 30B Q3_K_M, GTX 1070 Gen3 ×16. A first
preflight had 7,893 MiB available, 11 MiB short of the requirement
for the original [joined map](../moe-joined-v1/). Both arms here
move 714 MiB from 368 cold tail experts, preserving 25 complete slots
per hybrid layer and the same 12 fixed IDs. Minimum ready reserve:
95.56 MiB. All six development prompts were processed independently.

The control loads up to three prompt-selected experts per layer.
The challenger uploads groups of up to three on a helper thread as
the CPU starts the first gate products. It fills up to nine slots,
requiring three or more uses per entrant. This tripled the prompt
uploads, adding 356.25 MB per request (27.60 ms at 12.909 GB/s).
Both policies continue making causal admissions during decode.

| Prompt picks | Prompt s | Decode s | Forward s | Reverse s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 4.167 | 7.420 | 5.799 | 5.805 | 11.604 | 30.1609 |
| 9 | 4.447 | 7.182 | 5.829 | 5.823 | 11.651 | 30.0395 |

350 visible tokens per arm. GPU hits rose from 46,424 to 59,748
of 97,344 prompt expert selections and from 41,404 to 44,692 during
decode. The 237 ms saved during decode did not recover the 280 ms
extra prompt time. Both orders lost. All 720 timed token IDs and 24
texts and stop decisions matched `local`, with 472,417,536 projection
checks in the separate audit. No transfer evaluation.

```sh
python3 results/moe_joined.py check evidence/moe-wave-dev-v1 --wave
```
