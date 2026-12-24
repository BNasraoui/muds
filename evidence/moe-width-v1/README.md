# Multi-position scoring is not an exact substitute for greedy steps

Micro `aac2c08`, GTX 1070, Qwen3-30B-A3B-Instruct-2507 Q3_K_M.
The separate [probe](../../results/moe_width.py) scored the last 64
input tokens of each of [three prompts](../../results/moe_width_cases.json)
in ascending and descending width order. The full inputs had 116, 119
and 118 tokens, independently checked with the Qwen tokenizer. Each
run clears KV, processes the prefix, then times the suffix. Every input
position requests the full vocabulary projection and GPU greedy choice.
All inputs come from the prompt; there are no generated answers.

The width-one control uses the [query/key policy](../moe-dense-v1/).
Wider groups use b8057 multi-token GPU graphs and the hybrid CPU prompt
path for gate/up with fixed slots. CPU down dots use b8057 for all widths.
The host column covers all 26 hybrid expert graphs, including their GPU
jobs. The tail includes the last 22 layers, vocabulary and ID readback.
All times below are **milliseconds per scored input**, not visible
throughput. Changes are positions differing from width one out of 384
comparisons per width (192 distinct positions, two passes).

| Width | Total | Host | Tail | Other graph time | Changes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.559 | 9.878 | 8.825 | 5.856 | 0 |
| 2 | 23.324 | 10.474 | 9.010 | 3.840 | 10 |
| 4 | 20.487 | 9.318 | 8.155 | 3.014 | 2 |
| 8 | 14.940 | 8.363 | 4.179 | 2.397 | 4 |
| 16 | 11.417 | 7.536 | 2.481 | 1.400 | 6 |
| 32 | 10.373 | 6.985 | 2.195 | 1.192 | 6 |
| 64 | 9.615 | 6.605 | 1.957 | 1.053 | 6 |

At width two the 1.235 ms saving per position leaves little room for
draft work or rejections. At width 64 the hybrid expert graphs still
consume 69% of scoring time. Every wider configuration changed at least
one greedy choice. These are local disagreements on identical input
histories, not the error rate of a free-running generator. Keep the
multi-position path diagnostic only.

```sh
python3 results/moe_width.py check evidence/moe-width-v1
```
