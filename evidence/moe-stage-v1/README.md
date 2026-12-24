# Shared inputs for attention outputs and the vocabulary projection

GTX 1070, i7-7700K, Qwen3-30B-A3B-Instruct-2507 Q3_K_M. The
[previous test](../moe-cta-v1/) retained the pinned handoff. Both new
modes include the Q3_K staging from that trial. Mode 3 adds shared Q8_1
inputs for four Q4_K attention output rows; mode 4 also stages eight
Q6_K vocabulary rows. Value projections stay on the original path.
The split build includes `ba88015` and the offset-binary header
from `6ccd06e`; CPU Q3 mode 4 stayed active in every request.

The [standalone screen](microbench.log.gz) matched 65,536 attention
outputs, 16,384 value and 4,861,952 vocabulary results against the
earlier Micro kernels. In the final two passes output variant 1 took
about 28.4 vs 35.7 µs and vocabulary variant 3 took 1.44 vs 1.75 ms.
These isolated comparisons do not use the stock b8057 control.

## Development

Six prompts in order 0, 3, 4, 4, 3, 0, with 350 visible tokens per arm.
The [audit](verify.jsonl) matched 472,417,536 projection values,
including 82,027,776 dense values against b8057. Freeze mode 4.

| Mode | Prompt s | Decode s | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5.204 | 9.059 | 14.281 | 24.51 |
| 3 | 4.958 | 8.522 | 13.500 | 25.93 |
| 4 | 4.411 | 8.079 | 12.506 | 27.99 |

Prompt work does not use the new kernels. Large independent timing
variation in this screen makes it unsuitable for attributing gains.

## Fresh transfer

[Six new tasks](../../results/moe_stage_cases.json), two passes per
arm in one [session](transfer.jsonl). Every request starts with clean
KV. Measured intervals include prompt work, synchronization, rendering,
IPC and request gaps. Each arm delivered 1,062 visible tokens.

| Mode | Prompt s | Decode ms/step | External s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 6.498 | 24.390 | 32.372 | 32.8057 |
| 4 | 6.129 | 22.893 | 30.414 | 34.9187 |

**Promote mode 4** (+6.44% throughput). Forward 16.002 → 15.194 s;
reverse 16.371 → 15.219 s. All six tasks improved on average. The
mixed session including load delivered 23.95 visible tok/s. At the
measured non-decode cost, 60 visible tok/s requires 10.899 ms/step.

All 2,144 timed IDs, 24 texts and 24 stops matched [local](reference.jsonl).
`positions` passed five sandbox checks. The train answer was 137 minutes,
the reading log had the right ISO dates and order, and the seed exchange
message reached its cap. The separate [audit](audit.jsonl) including
six boundary prompts matched 1,623,868,416 projections, 79,392,768
merged sums, 57,304,832 pinned values and 548 greedy IDs. Independent
tokenizer replay and a saved-policy launch on the JSON task passed.

```sh
python3 results/moe_stage.py check evidence/moe-stage-v1
python3 results/moe_budget.py evidence/moe-stage-v1
```
