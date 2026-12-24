# Request-local expert placement at Gen3 ×16

GTX 1070, i7-7700K and Qwen3-30B-A3B-Instruct-2507 Q3_K_M. Same
[CPU Q3 mode 9 and staged GPU policy](../moe-bias-v1/) in both arms.
Use the preserved `out/moe-bias/server` and `out/moe-bias/local-server`.
Before each split session check that the GPU reports 16 lanes.
The [older ×4 comparison](../moe-elastic-v1/) used different kernels,
so compare only within this experiment.

Each arm uses 18 gate/up pairs and six downs per hybrid layer. The
control fixes 14/3, filling 4/3 from the prompt. Mode 1 fixes 8/1
and allows Blood to update placement from past routes during each
request. Both compute all eight experts chosen by the original router.
Run one process per pass, in order 0, 1, 1, 0. Time all six fresh
requests after ready, including prompt processing, placement, decode,
waits, IPC, rendering and gaps. Exclude the separate correctness audit.
An initial invocation with `MOE_ELASTIC=0` failed before startup;
`failed/` records it. The control leaves that variable unset.

## Development

| Mode | CUDA gate/up hits | CUDA down hits | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 52,064 | 13,098 | 4.388 | 7.989 | 12.395 | 28.24 |
| 1 | 70,608 | 21,124 | 4.413 | 7.628 | 12.058 | 29.03 |

350 visible tokens per arm. Mode 1 made 2,084 pair and 1,214 down
updates. Both orders won; all 720 timed IDs and 24 texts and stops
matched. The development audit checked 472,417,536 projection values
and 180 greedy decisions. Froze mode 1 and the new prompts at `b6b1a88`.

```sh
python3 results/moe_x16.py evidence/moe-x16-elastic-v1 --dev
```

Append `--verify` and the pinned tokenizer path for tokenizer replay.
