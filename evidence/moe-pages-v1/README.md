# Explicit placement of cold CUDA expert pages

Qwen3-30B-A3B-Instruct-2507 Q3_K_M on GTX 1070, Micro `246055d`.
Use [the same plans](../moe-map-v1/) but replace complete 2 MiB pages
inside cold expert matrices with host NUMA backing. Remap storage
slots after top-eight selection, retaining the model's original
indices for selection and the original order of all eight terms.
Use the bytes actually moved to add fixed hybrid gate/up pairs.

## Development

Six requests per process, two passes in opposite orders, 350 visible
tokens per arm. External time starts at ready. All 1,080 timed IDs,
texts and stops matched the local baseline. The separate 160-expert
check covered 472,417,536 projections and 180 greedy IDs.

| Cold plan | Host MiB | Fixed pairs/layer | Prompt s | Decode s | Forward s | Reverse s | Visible tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 14 | 4.743 | 8.495 | 6.792 | 6.466 | 26.4001 |
| 80 | 102 | 16 | 5.299 | 8.552 | 6.830 | 7.040 | 25.2340 |
| 160 | 260 | 21 | 4.484 | 8.261 | 6.371 | 6.396 | 27.4149 |

Freeze plan 160 for transfer. The model executed 62,288 hybrid
gate/up decode jobs on CUDA versus 52,064 on the control.
The packed expert alignment left enough room for seven extra pairs
per layer, fewer than the ten implied by raw matrix sizes.

## Transfer — rejected

All 1,304 timed IDs, 24 texts and stop decisions matched the fresh
[local references](reference.jsonl), 640 visible tokens per arm.
Independent tokenizer replay passed. `spans` passed five sandbox
checks, the JSON had the correct extremes and count, and the orchard
answer was 434. All six responses ended at EOS.

| Plan | Forward s | Reverse s | Visible tok/s |
| ---: | ---: | ---: | ---: |
| 0 | 9.868 | 14.493 | 26.2709 |
| 160 | 9.716 | 9.780 | 32.8273 |

**Do not promote.** The reverse control took 47% longer than the
forward control, with both prompt and decode affected. More
importantly, the [boundary audit](audit-failed.log.gz) stopped at
`unexpected routed page coverage`. The measured binary assumes
48 router launches per microbatch, including chunks without output
positions. Its short-prompt results cannot establish general parity.
The failed process did not write an audit JSONL.

```sh
python3 results/moe_map.py check evidence/moe-pages-v1 --pages
```
