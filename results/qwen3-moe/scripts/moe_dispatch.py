"""Measure adaptive expert dispatch in one resident process with fresh KV."""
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
import moe_split
import serving

screen=[(0,False),(1,False),(2,False),(3,False),(1,True),(2,True),(3,True)]


def transfer_order(rows):
    n=len(moe.requests())
    if len(rows)!=n*len(screen):
        raise ValueError("Incomplete development screen")
    times={policy:sum(r["interval_ns"] for r in rows[i*n:(i+1)*n])
           for i,policy in enumerate(screen) if policy[1]}
    k,_=min(times,key=times.get)
    forward=[(0,False),(k,False),(k,True)]
    return forward+forward[::-1]


def intervals(wall,rows):
    if (sum(r["interval_ns"] for r in rows)!=wall or
            any(r["interval_ns"]<r["elapsed_ns"] for r in rows)):
        raise ValueError("Uncharged request time")


def coverage(row,minimum,prefetch,audit,elastic=0,joined=0):
    if row["minimum"]!=minimum or row["prefetch"]!=prefetch:
        raise ValueError("Wrong dispatch policy")
    steps=len(row["ids"])-1 if minimum else 0
    groups=row["groups"]
    if (len(groups)!=9 or any(type(k)!=int or k<0 for k in groups)
            or sum(groups)!=steps*26 or sum(groups[minimum:])!=row["launches"]
            or row["decode_hot"]!=2*sum(k*groups[k] for k in range(minimum,9))
            or row["decode_total"]!=steps*416):
        raise ValueError("Inconsistent grouped dispatch")
    capacity=row["uploads"]+26*(0,6,10,6)[elastic]
    if joined:
        capacity=26*(joined-12)
    max_uploads=26*min(9,joined-12) if joined else 104
    if (not 0<=row["uploads"]<=(max_uploads if prefetch else 0)
            or not 0<=row["predicted"]<=min(row["decode_hot"],2*steps*capacity)
            or row["predicted"]%2):
        raise ValueError("Invalid predicted work")
    n=row["input"]
    eligible=n-(n%128 if n%128<8 else 0)
    total=(eligible+steps)*416
    prompt_hot=row["split_hot"]-row["decode_hot"]
    if (row["split_total"]!=total or not 0<=prompt_hot<=eligible*416
            or prompt_hot%2 or eligible and not prompt_hot
            or row["split_checked"]!=(total*768 if audit else 0)):
        raise ValueError("Wrong projection coverage")


def experiment(folder,name,policies,items,reference,measure,tokenizer=None,audit=False):
    path=folder/(name+".jsonl")
    requests=[dict(item,minimum=k,prefetch=p) for k,p in policies for item in items]
    if measure:
        env=dict(os.environ,MOE_DISPATCH="2",MOE_PREFETCH="1",MOE_SPLIT_DECODE="0")
        env.pop("MOE_AUDIT",None)
        if audit:
            env["MOE_AUDIT"]="1"
        if json.loads(Path("out/moe-profile.json").read_bytes())!=moe_split.frozen_profile():
            raise ValueError("Unrecognized deployment profile")
        moe.measure(path,"split",26,requests,env)
    h,rows=serving.read(path)
    expected={"dispatch":2,"prefetch":True,"placement":"split","count":26,"split_slots":14,
              "engine":"llama.cpp","experts":128,"active":8,
              "trace":False,"audit":audit,"split_decode":False,"op_offload":False,"threads":4,
              "context":2048,"parameters":30532122624,"target":moe.model,"device":"NVIDIA GeForce GTX 1070"}
    if h.get("cpu_q3") or h.get("down","off")!="off" or any(h[k]!=v for k,v in expected.items()):
        raise ValueError("Wrong server configuration")
    moe.summary(requests,h,rows)
    intervals(h["wall_ns"],rows)
    if tokenizer:
        moe.verify_tokens(tokenizer,requests,rows)
    print(name,"startup s",h["load_ns"]/1e9,"ready free MiB",h["gpu_free_ready"]/2**20)
    totals={}
    for i,policy in enumerate(policies):
        block=rows[i*len(items):(i+1)*len(items)]
        if changed:=moe.changed(reference,block):
            raise ValueError(f"Changed IDs, text or stop: {changed}")
        for row in block:
            coverage(row,*policy,audit)
        totals.setdefault(policy,[]).extend(block)
        print(policy,"s",round(sum(r["interval_ns"] for r in block)/1e9,4))
    for policy,group in totals.items():
        def total(key,group=group):
            return sum(r[key] for r in group)
        if audit:
            print(policy,"verified values",total("split_checked"))
            continue
        visible=sum(len(r["ids"])-r["eog"] for r in group)
        print(policy,{"tps":visible*1e9/total("interval_ns"),"visible":visible,
                      "prompt_s":total("prefill_ns")/1e9,"decode_s":total("decode_ns")/1e9,
                      "launches":total("launches"),"hot":total("decode_hot"),
                      "uploads":total("uploads"),"predicted":total("predicted")})
    if not audit:
        print("Whole session including load:",moe.summary(requests,h,rows)["cold_tps"])
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","check"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("suite",choices=["screen","audit","transfer","confirm"])
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    measure=args.action=="measure"
    if measure:
        args.folder.mkdir(exist_ok=True,parents=True)
    refs=serving.read(moe_split.root/"evidence/moe-split-v1/dev-local.jsonl")[1]
    audit=args.suite=="audit"
    if args.suite in ("transfer","confirm"):
        rows=experiment(args.folder,"screen",screen,moe.requests(),refs,False,args.verify)
        items=json.loads((Path(__file__).resolve().parent.parent / "cases" / "moe_adaptive_cases.json").read_bytes())
        path=args.folder/"reference.jsonl"
        if measure and not path.exists():
            moe.measure(path,"local",26,items)
        reference=serving.read(path)
        moe_split.validate(items,"local",reference)
        if args.verify:
            moe.verify_tokens(args.verify,items,reference[1])
        policies=transfer_order(rows)
        if args.suite=="confirm":
            boundary=moe_split.root/"evidence/moe-split-v1"
            extra=json.loads((boundary/"boundary.json").read_bytes())
            baseline=serving.read(boundary/"check-local.jsonl")[1][:len(extra)]
            experiment(args.folder,"confirm",[policies[2]],extra+items,baseline+reference[1],
                       measure,args.verify,True)
        else:
            experiment(args.folder,"transfer",policies,items,reference[1],measure,args.verify)
    else:
        experiment(args.folder,args.suite,[(2,True)] if audit else screen,moe.requests(),refs,
                   measure,args.verify,audit)
