# Where does multi-position scoring diverge?

This diagnostic scores **prompt positions**, not generated answers.
GTX 1070, Gen3 ×16, pinned 30B Q3_K_M, b8057, Micro `3eef25f`.
Repeat the [width study](../moe-width-v1/) with CPU Q3 mode 9, Q4
mode 4, merge 2, bridge 1, 3 MiB result staging and plane layout 5.
Use fixed placement plus prompt slots; no request-local refresh.
Only width one runs the staged single-row GPU projection kernels.
Score the same 64 input positions in each of three prompts in each
order, 384 comparisons per width. All 2,688 greedy choices matched
the corresponding historical widths, including their disagreements.

After each timed pass, read the public b8057 sequence snapshot.
Validate all positions and sequence IDs, the 48 key and 48 value
arrays and each 1,024-byte FP16 row. Compare with the first
width-one snapshot of this same input. All prefix rows matched.
Repeated single-position execution matched bit for bit. Wider
passes repeated the same changed-row counts in reverse order.

| Width | ms/scored input | Changed choices | Layer 0 K/V rows changed | Layer 47 K/V rows changed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 22.080 | 0 | 0 / 0 | 0 / 0 |
| 2 | 21.645 | 10 | 0 / 0 | 382 / 382 |
| 4 | 18.983 | 2 | 0 / 0 | 382 / 382 |
| 8 | 13.100 | 4 | 96 / 54 | 384 / 384 |
| 16 | 9.480 | 6 | 384 / 384 | 384 / 384 |
| 32 | 8.395 | 6 | 384 / 384 | 384 / 384 |
| 64 | 7.631 | 6 | 384 / 384 | 384 / 384 |

At widths 8 and above, divergence starts before the first expert
selection. At widths 2 and 4 it first appears in layers 1–3 (zero
based). A matching next token is insufficient to certify a speculative
block because later calls consume the stored state.

## What would a perfect proposer need?

For a workload with six independent decode lengths of 40, 99, 100,
30, 37 and 122, assume the above mean costs apply to every block,
including short final ones. Allow the best block size at every step,
100% acceptance and zero proposal or rollback time. Charge all positions,
even past EOS. This is a hypothetical cost model, not an inference
result. The lengths come from the [×16 placement trial](../moe-x16-elastic-v1/),
whose separate non-decode costs left a budget of 10.35 ms/step.

| Maximum width | Optimistic ms per committed position |
| ---: | ---: |
| 4 | 19.04 |
| 8 | 13.39 |
| 16 | 10.01 |
| 32 | 8.96 |
| 64 | 8.51 |

Even a perfect width-eight draft misses this budget. At width 16,
roughly 0.34 ms per position remains for all other speculative work.
No multi-position mode qualifies as an exact verifier here.

```sh
python3 results/moe_width.py check evidence/moe-width-kv-v1 --kv
PYTHONPATH=results python3 - <<'PY'
from pathlib import Path
import moe_width, serving
rows=serving.read(Path("evidence/moe-width-kv-v1/scores.jsonl"))[1]
costs={}
for w in moe_width.WIDTHS:
    costs[w]=sum(r["wall_ns"] for r in rows if r["width"]==w)/384e6
    print(w,moe_width.ideal_cost([40,99,100,30,37,122],costs)/428)
PY
```
