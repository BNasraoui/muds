# Decode timeline on the Gen3 ×4 link

Instrumented run of `out/moe-offset/server` with the
[offset policy](../moe-offset-v1/) (CPU Q3 mode 5, CTA 4), on the
six original transfer prompts. This is a revisit, not a new holdout.
Checked hardware and runtime, checkpoint hash, exact greedy output,
tokenizer replay and 26 hybrid graphs per decode step.

386 visible tokens, 338 prompt tokens, 11.934 s external after load
(32.35 visible tok/s); 28.671 s load, 9.51 tok/s including startup.
Mean ms per decode step from the host timeline:

| First segment | Hybrid graphs | Between graphs | GPU tail | Sampling | Total decode |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.247 | 10.592 | 4.370 | 7.942 | 0.002 | 23.153 |

These intervals include waits. Gaps include attention and routing,
not just transfers. Prompt processing cost another 7.738 ms per
visible token. With all other costs fixed the decode budget for
60 visible tok/s was 8.903 ms. Even subtracting the entire hybrid
graph interval from external time gives only 49.20 tok/s.

```sh
PYTHONPATH=results python3 - <<'PY'
from pathlib import Path
import moe_budget, serving
_,rows=serving.read(Path("evidence/moe-offset-timeline-v1/profile.jsonl"))
print(moe_budget.report(rows,60))
steps=sum(len(r["ids"])-1 for r in rows)
for phase in ("start","expert","gaps","tail","sample"):
    print(phase,sum(r["timeline"][phase] for r in rows)/steps/1e6)
PY
```
