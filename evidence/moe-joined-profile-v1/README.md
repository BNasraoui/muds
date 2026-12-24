# Where a joined decode step spends its time

GTX 1070, full 30B Q3_K_M. Use the [joined binary](../moe-joined-v1/)
with the [368-expert map](../moe-wave-dev-v1/plan368.json), three
prompt picks and 25 complete slots per hybrid layer. The six development
requests yielded 174 decode steps per diagnostic, with the same IDs,
texts and stops as `local`. Both had 98.81 MiB free at ready.

| Part of one step | Timeline ms | With CUDA tracing ms |
| --- | ---: | ---: |
| Entry through first handoff | 0.276 | 0.283 |
| Between the hybrid expert graphs | 4.286 | 4.330 |
| 26 hybrid expert graphs | 7.154 | 7.168 |
| GPU continuation, vocabulary and greedy readback | 9.459 | 9.597 |
| Finish sampling, including any late admissions | 0.010 | 0.010 |

The GPU continuation alone takes almost as long as the entire decode
allowance on the [joined transfer workload](../moe-joined-v1/).
The inter-graph time includes attention and routing, plus synchronization
and data transfers. It is not all idle time. Faster CPU products alone
cannot get this development run to 60 visible tok/s, even before prefill.

The [CUDA probe](../../results/moe_cuda_trace.cpp) inserts events
on every 16th step (ten samples, 603 tail launches each). The largest
sampled components were routed gate/up (2.794 ms), routed downs
(1.568 ms), vocabulary (1.449 ms), query and key (0.894 ms), attention
output (0.768 ms) and attention itself (0.555 ms). Events perturb timing:
the kernel intervals summed to 10.397 ms per sampled tail. Do not add
these to the uninstrumented phase times or quote them as throughput.

```sh
PYTHONPATH=results python3 - <<'PY'
import gzip, json
from pathlib import Path
import moe_joined as j
p=Path("evidence/moe-joined-profile-v1")
policy=j.replace(j.tune.Policy(**json.loads((j.EVIDENCE/"moe-bias-v1/tuned.json").read_bytes())["policy"]),reuse=3)
items=j.moe.requests()
refs=j.serving.read(j.EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(items)]
for name in ("timeline","events"):
    hw=json.loads((p/("device.json" if name=="timeline" else "events.json")).read_bytes())
    h,rows,_=j.moe_down.session(p/(name+".jsonl"),items,"overlap",False,False,None,9,extra_pairs=-2)
    text=gzip.decompress((p/(name+".log.gz")).read_bytes()).decode()
    slots=j.layout(h,text,368)
    for ref,r in zip(refs,rows,strict=True):
        j.pairing(r)
        j.check_wave(r,3)
        assert j.tune.validate(policy,hw,ref,r,joined=slots)
        assert r["timeline"]["graphs"]==26*(len(r["ids"])-1)
    steps=sum(len(r["ids"])-1 for r in rows)
    print(name,steps,{k:sum(r["timeline"][k] for r in rows)/steps/1e6
                     for k in ("start","gaps","expert","tail","sample")})
    if name=="events":
        c=j.moe_cuda.parse_trace(text,steps,True)
        totals=j.moe_cuda.kernel_totals(text,steps,c["tail","launch"][0]//steps)
        for fn,ns in sorted(totals.items(),key=lambda pair:-pair[1])[:6]:
            print(ns/(steps//16)/1e6,fn[:90])
PY
```
