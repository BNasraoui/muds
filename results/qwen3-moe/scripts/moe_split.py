"""Freeze a prompt-only expert profile and verify split execution."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import moe
import serving

root=Path(__file__).resolve().parents[3]
development=root/"evidence/moe-v1"
order=("stock-a","local-a","split-a","split-b","local-b","stock-b","both-a","both-b")
placements={"stock":"resident","local":"local","split":"split","both":"split"}


def profile(rows):
    banks=[]
    for layer in range(26):
        histogram=Counter()
        for row in rows:
            picks=row["routes"][layer][:row["input"]]
            if len(picks)!=row["input"]:
                raise ValueError("Missing prompt routes")
            for ids in picks:
                if len(ids)!=8 or len(set(ids))!=8 or not 0<=min(ids)<=max(ids)<128:
                    raise ValueError("Bad prompt route")
                histogram.update(ids)
        if len(histogram)<14:
            raise ValueError("Not enough distinct experts")
        banks.append(sorted(histogram,key=lambda i:(-histogram[i],i))[:14])
    return banks


def check_work(row,audit,decode=False):
    # In prefill-only mode final chunks smaller than eight use the stock graph.
    n=row["input"]
    steps=len(row["ids"])-1 if decode else 0
    eligible=n if decode or n%128>=8 else n-n%128
    total=(eligible+steps)*8*26*2
    hot=row.get("decode_hot",0)
    if (row.get("decode_total",0)!=steps*8*26*2 or not 0<=hot<=steps*8*26*2
            or steps and hot==0 or not 0<=row["split_hot"]-hot<=eligible*8*26*2):
        raise ValueError("Wrong decode coverage")
    if (row["split_total"]!=total or not 0<=row["split_hot"]<=total or total and not row["split_hot"]
            or row["split_checked"]!=(total*768 if audit else 0)):
        raise ValueError("Wrong projection coverage")


def validate(items,name,run,audit=False):
    h,rs=run
    placement=placements[name]
    expected={"placement":placement,"target":moe.model,"device":"NVIDIA GeForce GTX 1070",
              "count":26,"threads":4,"context":2048,"trace":False,"engine":"llama.cpp",
              "parameters":30532122624,"experts":128,"active":8}
    if name!="stock":
        expected["op_offload"]=False
    if placement=="split":
        decode=name=="both"
        if h.get("dispatch") or h.get("prefetch") or h.get("split_decode",False)!=decode:
            raise ValueError("Unexpected decode mode")
        expected.update(split_slots=14,audit=audit)
        for row in rs:
            check_work(row,audit,decode)
    elif h.get("audit") or h.get("split_slots") or any("split_hot" in r for r in rs):
        raise ValueError("Unexpected split run")
    if any(h.get(k)!=v for k,v in expected.items()) or name=="stock" and not h.get("op_offload",True):
        raise ValueError("Unexpected engine settings")
    return moe.summary(items,h,rs)


def paired(items,runs):
    """Only pool equal outputs; compare automatic offload separately."""
    reference=runs["local-a"][1]
    results={}
    names=["local","split"]
    if "both-a" in runs or "both-b" in runs:
        names.append("both")
    if "stock-a" in runs:
        names.append("stock")
    for name in names:
        pair=[runs[f"{name}-{key}"] for key in "ab"]
        visible=0
        for run in pair:
            visible+=validate(items,name,run)["visible"]
            changed=moe.changed(reference if name!="stock" else pair[0][1],run[1])
            if changed:
                raise ValueError(f"Different {name} answers: {changed}")
        wall,_=serving.pool(pair)
        cold=sum(h["cold_ns"] for h,_ in pair)
        rows=[row for _,rs in pair for row in rs]
        results[name]={"tps":visible*1e9/wall,"cold_tps":visible*1e9/cold,
                       "wall_s":wall/2e9,"load_s":(cold-wall)/2e9,
                       "prefill_s":sum(r["prefill_ns"] for r in rows)/2e9,
                       "decode_s":sum(r["decode_ns"] for r in rows)/2e9}
    return results


def frozen_profile():
    with gzip.open(development/"experts-25.routes.jsonl.gz") as f:
        meta,*rows=map(json.loads,f)
    if not meta["trace"] or meta["parameters"]!=30532122624:
        raise ValueError("Wrong trace")
    return profile(rows)


def experiment(folder,measure,tokenizer):
    items=json.loads((root/"results/qwen3-moe/cases/moe_transfer.json").read_bytes())
    if measure:
        folder.mkdir(parents=True)
        if any(v in os.environ for v in ("MOE_AUDIT","MOE_SPLIT_DECODE","MOE_DISPATCH",
                                         "MOE_PREFETCH","GGML_OP_OFFLOAD_MIN_BATCH")):
            raise ValueError("Unexpected override")
        (folder/"requests.json").write_text(json.dumps(items,indent=2)+"\n")
        (folder/"profile.json").write_bytes((root/"out/moe-profile.json").read_bytes())
    if (json.loads((folder/"requests.json").read_bytes())!=items or
            json.loads((folder/"profile.json").read_bytes())!=frozen_profile()):
        raise ValueError("Changed prompts or placements")
    runs={}
    for tag in order:
        path=folder/(tag+".jsonl")
        name=tag.split("-")[0]
        if measure:
            env=dict(os.environ,MOE_SPLIT_DECODE="1" if name=="both" else "0")
            moe.measure(path,placements[name],26,items,env)
        run=serving.read(path)
        runs[tag]=run
        print(tag,validate(items,name,run),flush=True)
        if tokenizer:
            moe.verify_tokens(tokenizer,items,run[1])
    print("Auto repeats changed:",moe.changed(runs["stock-a"][1],runs["stock-b"][1]))
    print("Auto vs local changed:",moe.changed(runs["stock-a"][1],runs["local-a"][1]))
    print(json.dumps(paired(items,runs),indent=2))
    for name,key in (("split","split"),("both","decode")):
        rs=runs[name+"-a"][1]
        print(key,"GPU projections:",sum(r[key+"_hot"] for r in rs),"/",sum(r[key+"_total"] for r in rs))


def audit(folder,measure,tokenizer):
    """Run differential checks separately so reference computation is never timed."""
    if measure:
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"boundary.json").write_bytes((root/"evidence/moe-split-v1/boundary.json").read_bytes())
    boundary=json.loads((folder/"boundary.json").read_bytes())
    for group,items,mode in (("dev",moe.requests(),"split"),("check",boundary+moe.requests(),"both")):
        for name in ("local",mode):
            path=folder/f"{group}-{name}.jsonl"
            if measure:
                env=dict(os.environ,MOE_AUDIT="1",MOE_SPLIT_DECODE="1" if name=="both" else "0")
                moe.measure(path,placements[name],26,items,env)
            run=serving.read(path)
            validate(items,name,run,name!="local")
            rows=run[1]
            if group=="check" and [r["input"] for r in rows[:len(boundary)]]!=[31,32,128,129,135,136]:
                raise ValueError("Wrong boundary lengths")
            if tokenizer:
                moe.verify_tokens(tokenizer,items,rows)
            if name=="local":
                reference=rows
            else:
                if moe.changed(reference,rows):
                    raise ValueError("Audit changed outputs")
                print(group,"bitwise checked:",sum(r["split_checked"] for r in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["profile","measure","check","audit","check-audit"])
    parser.add_argument("folder",type=Path,nargs="?")
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    if args.action=="profile":
        (root/"out/moe-profile.json").write_text(json.dumps(frozen_profile())+"\n")
    elif not args.folder:
        parser.error("Expected run directory")
    elif args.action in ("audit","check-audit"):
        audit(args.folder,args.action=="audit",args.verify)
    else:
        experiment(args.folder,args.action=="measure",args.verify)
