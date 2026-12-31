"""Compare CPU tiling and fixed/prompt-local down projections on the same requests."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
import os
from pathlib import Path

import moe
import moe_dispatch
import moe_split
import serving

modes=["off","tiles","fixed","prompt","both"]
screen=modes+modes[::-1]


def order(times):
    best=min(("fixed","prompt","both"),key=times.get)
    forward=["off","tiles",best]
    return forward+forward[::-1]


def coverage(row,mode,audit,elastic=0,extra_down=0,joined=0):
    predicted=mode in ("prompt","both","overlap")
    fixed=mode in ("fixed","both","overlap")
    uploads=row["down_uploads"]
    if not 0<=extra_down<=11 or extra_down and (elastic or mode!="overlap"):
        raise ValueError("Unexpected extra down slots")
    limit=min(9,joined-12) if joined else 3
    if mode not in [*modes,"overlap"] or row["down"]!=mode or not 0<=uploads<=(26*limit if predicted else 0):
        raise ValueError("Unexpected down placement")
    prompt=row["input"]
    if prompt%128<8:
        prompt-=prompt%128
    steps=len(row["ids"])-1
    for name,tokens,batches in (("down_prompt",prompt,(prompt+127)//128),("down_decode",steps,steps)):
        d=row[name]
        total=208*tokens if mode!="off" else 0
        hot,uses,launches=d["hot"],d["predicted"],d["launches"]
        extra=26*(0,2,3,2)[elastic]
        capacity=uploads+(extra if name=="down_decode" else 0)
        if joined and name=="down_decode":
            capacity=26*(joined-12)
        slots=min(8,3*(fixed+predicted)+extra_down)
        if (d["total"]!=total or d["checked"]!=(2048*total if audit else 0)
                or hot>total
                or not 0<=uses<=tokens*capacity
                or name=="down_prompt" and (uses<3*uploads or uploads>limit*launches)
                or not 0<=hot-uses<=((78+26*extra_down-extra)*tokens if fixed else 0)
                or not 0<=launches<=min(hot,26*batches)
                or hot>launches*(128 if name=="down_prompt" else 1)*slots):
            raise ValueError(f"Inconsistent {name} work")


def session(path,requests,server,audit,measure,tokenizer,cpu=0,depth=0,device="NVIDIA GeForce GTX 1070",
            elastic=0,extra_pairs=0):
    if measure:
        env=dict(os.environ,MOE_DISPATCH="1",MOE_PREFETCH="1",MOE_DOWN=server,MOE_SPLIT_DECODE="0")
        env.pop("MOE_CPU_Q3",None)
        if cpu:
            env["MOE_CPU_Q3"]=str(cpu)
        env.pop("MOE_NEURON",None)
        if depth:
            env["MOE_NEURON"]=str(depth)
        env.pop("MOE_AUDIT",None)
        if audit:
            env["MOE_AUDIT"]="1"
        if json.loads(Path("out/moe-profile.json").read_bytes())!=moe_split.frozen_profile():
            raise ValueError("Unexpected static profile")
        moe.measure(path,"split",26,requests,env)
    h,rows=serving.read(path)
    expected={"dispatch":1,"prefetch":True,"down":server,"placement":"split","count":26,
               "engine":"llama.cpp","experts":128,"active":8,"split_slots":(14,8,4,8)[elastic]+extra_pairs,
              "trace":False,"audit":audit,"split_decode":False,"op_offload":False,"threads":4,
              "context":2048,"parameters":30532122624,"target":moe.model,"device":device}
    if (h.get("elastic",0)!=elastic or h.get("neuron_depth",0)!=depth or h.get("cpu_q3",0)!=cpu
            or any(h[k]!=v for k,v in expected.items())):
        raise ValueError("Wrong down server configuration")
    summary=moe.summary(requests,h,rows)
    moe_dispatch.intervals(h["wall_ns"],rows)
    if tokenizer:
        moe.verify_tokens(tokenizer,requests,rows)
    return h,rows,summary


def trial(folder,name,policies,items,reference,measure,tokenizer=None):
    audit=name in ("audit","confirm","overlap-audit")
    server="overlap" if "overlap" in policies else "both"
    path=folder/(name+".jsonl")
    requests=[dict(item,down=mode) for mode in policies for item in items]
    h,rows,summary=session(path,requests,server,audit,measure,tokenizer)
    totals={}
    for i,mode in enumerate(policies):
        block=rows[i*len(items):(i+1)*len(items)]
        if changed:=moe.changed(reference,block):
            raise ValueError(f"Changed IDs, text or stops: {changed}")
        for row in block:
            moe_dispatch.coverage(row,1,True,audit)
            coverage(row,mode,audit)
        totals.setdefault(mode,[]).extend(block)
    if "both" in totals and "overlap" in totals:
        keys=("down_prompt","down_decode","down_uploads","split_hot","decode_hot","groups")
        for a,b in zip(totals["both"],totals["overlap"],strict=True):
            if any(a[k]!=b[k] for k in keys):
                raise ValueError("Overlap changed the scheduled work")
    print(name,"ready free MiB",h["gpu_free_ready"]/2**20)
    times={}
    for mode,group in totals.items():
        times[mode]=sum(r["interval_ns"] for r in group)
        prompt,decode=[[r[k] for r in group] for k in ("down_prompt","down_decode")]
        if mode in ("fixed","prompt","both","overlap") and not all(sum(d["hot"] for d in phase)
                                                        for phase in (prompt,decode)):
            raise ValueError("Missing GPU work")
        if audit:
            print(mode,"checked gate/up",sum(r["split_checked"] for r in group),
                  "down",sum(d["checked"] for d in prompt+decode))
        else:
            visible=sum(len(r["ids"])-r["eog"] for r in group)
            print(mode,{"tps":visible*1e9/times[mode],"visible":visible,"wall_s":times[mode]/1e9,
                        "prefill_s":sum(r["prefill_ns"] for r in group)/1e9,
                        "decode_s":sum(r["decode_ns"] for r in group)/1e9,
                        "hot_prompt":sum(d["hot"] for d in prompt),"hot_decode":sum(d["hot"] for d in decode),
                        "uploads":sum(r["down_uploads"] for r in group)})
    if not audit:
        print("Mixed session",summary)
    return times


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","check"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("suite",choices=["audit","screen","transfer","confirm","overlap","overlap-audit"])
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    measure=args.action=="measure"
    folder=args.folder
    if measure:
        folder.mkdir(exist_ok=True,parents=True)
    base=moe_split.root/"evidence/moe-split-v1"
    ref=serving.read(base/"dev-local.jsonl")[1]
    if args.suite in ("audit","screen"):
        policies=["both"] if args.suite=="audit" else screen
        trial(folder,args.suite,policies,moe.requests(),ref,measure,args.verify)
        return
    if args.suite.startswith("overlap"):
        policies=["off","both","overlap","overlap","both","off"]
        cases="moe_overlap_cases.json"
        path=folder/"overlap-reference.jsonl"
    else:
        times=trial(folder,"screen",screen,moe.requests(),ref,False,args.verify)
        policies=order(times)
        cases="moe_down_cases.json"
        path=folder/"reference.jsonl"
    items=json.loads((Path(__file__).resolve().parent.parent / "cases" / cases).read_bytes())
    if measure and not path.exists():
        moe.measure(path,"local",26,items)
    reference=serving.read(path)
    moe_split.validate(items,"local",reference)
    ref=reference[1]
    if args.verify:
        moe.verify_tokens(args.verify,items,ref)
    if args.suite in ("confirm","overlap-audit"):
        extra=json.loads((base/"boundary.json").read_bytes())
        ref=serving.read(base/"check-local.jsonl")[1][:len(extra)]+ref
        items=extra+items
        policies=[policies[2]]
    trial(folder,args.suite,policies,items,ref,measure,args.verify)


if __name__=="__main__":
    main()
