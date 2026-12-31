"""Compare fixed and request-local expert slot budgets in separate processes."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
from pathlib import Path

import moe
import moe_cuda
import moe_down
import moe_tune as tune
import serving


def run(folder,measure,tokenizer,bulk=False):
    if measure:
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB+(17 if bulk else 0))
        folder.mkdir(parents=True)
        tune.write(folder/"device.json",hw)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
    base=tune.Policy(**json.loads((moe_cuda.EVIDENCE/"moe-bridge-v1/tuned.json").read_bytes())["policy"])
    dev=moe.requests()
    refs=serving.read(moe_cuda.EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    modes=[0,3] if bulk else [0,1,2]
    groups={k:[] for k in modes}
    order=[("verify",modes[-1])]+[(f"a{k}",k) for k in modes]+[(f"b{k}",k) for k in reversed(modes)]
    schedule=("groups","down_decode","pair_changes","down_changes","predicted")
    for name,k in order:
        path=folder/(name+".jsonl")
        p=tune.replace(base,reuse=3 if k else 0)
        audit=name=="verify"
        if measure:
            env=tune.environment(p,hw)
            if k:
                env["MOE_ELASTIC"]=str(k)
            if audit:
                env["MOE_AUDIT"]="1"
            moe.measure(path,"split",26,dev,env)
        _,rows,s=moe_down.session(path,dev,p.down,audit,False,tokenizer,p.cpu_q3,device=hw["gpu"],elastic=k)
        for ref,row in zip(refs,rows,strict=True):
            if "timeline" in row or not tune.validate(p,hw,ref,row,audit,k):
                raise ValueError("Unexpected instrumentation or output drift")
        if audit:
            print("checked",sum(r["split_checked"]+r["down_prompt"]["checked"]+r["down_decode"]["checked"]
                                for r in rows),"host projection values")
            continue
        print(name,s["wall_s"],"seconds after",s["load_s"],"load",flush=True)
        previous=groups[k]
        if k==3 and not previous:
            previous=serving.read(moe_cuda.EVIDENCE/"moe-elastic-v1/a1.jsonl")[1]
        if previous:
            for a,b in zip(previous,rows,strict=True):
                if any(a[key]!=b[key] for key in schedule):
                    raise ValueError("Non-deterministic placement")
        groups[k].extend(rows)
    for k,rows in groups.items():
        wall=sum(r["interval_ns"] for r in rows)/1e9
        visible=sum(len(r["ids"])-r["eog"] for r in rows)
        print(k,visible/wall,"visible tok/s",wall,"s",
              {key:sum(r[key] for r in rows) for key in
               ("prefill_ns","decode_ns","decode_hot","pair_changes","down_changes")},
              "down hits",sum(r["down_decode"]["hot"] for r in rows))
    for k in ((3,) if bulk else (1,0)):
        path=folder/f"time{k}.jsonl"
        p=tune.replace(base,reuse=3 if k else 0)
        if measure:
            env=tune.environment(p,hw)
            if k:
                env["MOE_ELASTIC"]=str(k)
            moe.measure(path,"split",26,[dict(i,timeline=True) for i in dev],env)
        _,rows,_=moe_down.session(path,dev,p.down,False,False,tokenizer,p.cpu_q3,device=hw["gpu"],elastic=k)
        phases=("start","expert","gaps","tail","sample")
        for ref,row in zip(refs,rows,strict=True):
            times=row["timeline"]
            if (not tune.validate(p,hw,ref,row,False,k) or times["graphs"]!=26*(len(row["ids"])-1)
                    or not 0<=sum(times[key] for key in phases)<=row["decode_ns"]):
                raise ValueError("Invalid timeline")
        steps=sum(len(r["ids"])-1 for r in rows)
        print(k,"ms/step",{key:round(sum(r["timeline"][key] for r in rows)/steps/1e6,4) for key in phases})
    if bulk:
        return
    profile=folder/"profile"
    if measure:
        profile.mkdir()
        tune.write(profile/"device.json",hw)
    for kernels in (False,True):
        moe_cuda.profile(profile,base,dev,refs,hw,measure,tokenizer,kernels)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","check"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--bulk",action="store_true")
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.verify,args.bulk)
