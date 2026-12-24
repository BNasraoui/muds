"""Compare fixed and request-local expert slot budgets in separate processes."""
import argparse
import json
from pathlib import Path

import moe
import moe_cuda
import moe_down
import moe_tune as tune
import serving


def run(folder,measure,tokenizer):
    if measure:
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB)
        folder.mkdir(parents=True)
        tune.write(folder/"device.json",hw)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
    base=tune.Policy(**json.loads((moe_cuda.EVIDENCE/"moe-bridge-v1/tuned.json").read_bytes())["policy"])
    dev=moe.requests()
    refs=serving.read(moe_cuda.EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    groups=[[],[],[]]
    for name,k in [("verify",2),("a0",0),("a1",1),("a2",2),("b2",2),("b1",1),("b0",0)]:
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
        if groups[k]:
            for a,b in zip(groups[k],rows,strict=True):
                if any(a[key]!=b[key] for key in ("groups","down_decode","pair_changes","down_changes","predicted")):
                    raise ValueError("Non-deterministic placement")
        groups[k].extend(rows)
    for k,rows in enumerate(groups):
        wall=sum(r["interval_ns"] for r in rows)/1e9
        visible=sum(len(r["ids"])-r["eog"] for r in rows)
        print(k,visible/wall,"visible tok/s",wall,"s",
              {key:sum(r[key] for r in rows) for key in
               ("prefill_ns","decode_ns","decode_hot","pair_changes","down_changes")},
              "down hits",sum(r["down_decode"]["hot"] for r in rows))
    for k in (1,0):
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
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.verify)
