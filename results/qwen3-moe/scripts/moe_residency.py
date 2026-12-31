"""Offline work estimates for causal expert placement. No generation or timing."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import gzip
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import moe
import moe_split
import serving


def attach(rows,lines,all_layers=False):
    records=iter(line.split()[1:] for line in lines if line.startswith("MICRO_ROUTE "))
    top=iter(line.split()[1:] for line in lines if line.startswith("MICRO_TOP "))
    for row in rows:
        if not 1<=row["input"]<2048:
            raise ValueError("Expected a prompt fitting the 2048-token context")
        row["routes"]=[[] for _ in range(48 if all_layers else 26)]
        full,tail=divmod(row["input"]-1,128)
        chunks=[128]*full+[tail+1]+[1]*(len(row["ids"])-1)
        for chunk,n in enumerate(chunks):
            for layer,history in enumerate(row["routes"]):
                # Only the final prompt position requires output logits.
                if layer==47 and chunk<full:
                    continue
                width=1 if layer==47 else n
                for t in range(width):
                    if layer<26:
                        values=next(records,None)
                        if not values or len(values)!=9 or int(values[0])!=layer:
                            raise ValueError("Unexpected routing copy order")
                        ids=list(map(int,values[1:]))
                    if all_layers:
                        data=list(map(int,next(top,[])))
                        if (len(data)!=10 or data[:2]!=[width,t] or layer<26 and data[2:]!=ids):
                            raise ValueError("Incomplete or inconsistent GPU top-k")
                        ids=data[2:]
                    history.append(ids)
    if next(records,None) is not None or next(top,None) is not None:
        raise ValueError("Extra routing records")


def capture(path,names,all_layers=False):
    items=[]
    for name in names:
        items.extend(json.loads((Path(__file__).resolve().parent.parent / "cases" / f"moe_{name}_cases.json").read_bytes()))
    data="".join(json.dumps(x)+"\n" for x in items)
    lib="out/moe-top-trace.so" if all_layers else "out/moe-route-trace.so"
    env=dict(os.environ,LD_PRELOAD=str(Path(lib).resolve(strict=True)))
    result=subprocess.run(["./ask-moe","--json","local","26"],env=env,input=data,
                          text=True,capture_output=True,check=True)
    header,*rows=map(json.loads,result.stdout.splitlines())
    attach(rows,result.stderr.splitlines(),all_layers)
    with gzip.open(path,"xt") as out:
        if all_layers:
            header["top_trace"]=True
        for r in [dict(header,copy_trace=True),*rows]:
            print(json.dumps(r),file=out)


def ideal(routes,prompt,slots):
    """Hindsight best single placement per layer for the whole answer."""
    misses=0
    for layer in routes:
        freq=Counter(i for group in layer[prompt:] for i in group)
        misses+=freq.total()-sum(n for _,n in freq.most_common(slots))
    return misses


def simulate(routes,prompt,profile,slots,mutable,budget,weight):
    """Initialize from prompt counts; admit after a complete position only."""
    if not 0<=mutable<=slots<=128 or not routes or not 0<prompt<len(routes[0]):
        raise ValueError("Invalid placement")
    banks=[]
    uploads=0
    for layer,prior in zip(routes,profile,strict=True):
        if len(layer)!=len(routes[0]):
            raise ValueError("Mismatched layer lengths")
        fixed=set(prior[:slots-mutable])
        if len(fixed)!=slots-mutable:
            raise ValueError("Missing fixed weights")
        freq=Counter(i for group in layer[:prompt] for i in group)
        ranked=sorted((i for i in freq if i not in fixed and freq[i]>=3),key=lambda i:(-freq[i],i))
        local=set(ranked[:mutable])
        uploads+=len(local)
        banks.append((fixed,local,freq))
    misses=[0]*len(routes)
    updates=[0]*len(routes)
    for t in range(prompt,len(routes[0])):
        proposals=[]
        for l,(fixed,local,freq) in enumerate(banks):
            ids=routes[l][t]
            misses[l]+=len(set(ids)-fixed-local)
            if not budget or not mutable:
                continue
            for i in ids:
                freq[i]+=weight
            # Each proposed swap has a distinct entrant and victim.
            # Empty slots cost the same to populate as occupied ones.
            victims=[(0,-1)]*(mutable-len(local))+sorted((freq[i],i) for i in local)
            low=victims[0][0]
            cold=sorted((-v,i) for i,v in freq.items() if v>low and i not in fixed and i not in local)
            for (minus,entrant),(score,victim) in zip(cold,victims):
                if score+minus>=0:
                    break
                proposals.append((score+minus,l,victim,entrant))
        for _,l,victim,entrant in sorted(proposals)[:budget]:
            local=banks[l][1]
            local.discard(victim)
            local.add(entrant)
            updates[l]+=1
    return {"misses":sum(misses),"updates":sum(updates),"prompt_uploads":uploads,
            "q5_misses":sum(misses[:3]),"q5_updates":sum(updates[:3])}


def check_counts(row,measured,profile):
    routes=row["routes"][:26]
    pairs=simulate(routes,row["input"],profile,18,4,0,0)
    downs=simulate(routes,row["input"],profile,6,3,0,0)
    down=measured["down_decode"]
    if (2*pairs["misses"]!=measured["decode_total"]-measured["decode_hot"]
            or downs["misses"]!=down["total"]-down["hot"]):
        raise ValueError("Baseline simulation differs from measured host work")


def study(rows):
    profile=moe_split.frozen_profile()
    steps=sum(len(r["ids"])-1 for r in rows)
    print("Requests",len(rows),"decode steps",steps)
    for kind,slots,variants in (
        ("gate+up",18,[(4,0),(4,5),(10,5),(18,5),(18,10)]),
        ("down",6,[(3,0),(3,4),(6,4),(6,8)]),
    ):
        size=2*768*880 if kind=="gate+up" else 2048*432
        extra=0 if kind=="gate+up" else 2048*96
        packed=2*768*896 if kind=="gate+up" else size
        print(kind,"mutable, updates limit, misses/step, host MB/step, upload MB/step, prompt uploads/request")
        for mutable,limit in variants:
            totals=Counter()
            for row in rows:
                totals.update(simulate(row["routes"][:26],row["input"],profile,slots,mutable,limit,6))
            print(mutable,limit,round(totals["misses"]/steps,2),
                  round((size*totals["misses"]+extra*totals["q5_misses"])/steps/1e6,2),
                  round((packed*totals["updates"]+extra*totals["q5_updates"])/steps/1e6,2),
                  round(totals["prompt_uploads"]/len(rows),2))
        perfect=sum(ideal(r["routes"][:26],r["input"],slots) for r in rows)
        print("Hindsight fixed misses/step",round(perfect/steps,2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("--capture",action="store_true")
    args=parser.parse_args()
    names=("tail","dense","q4","merge")
    if args.capture:
        capture(args.trace,names)
    with gzip.open(args.trace) as f:
        h,*rows=map(json.loads,f)
    if (h["trace"] or not h["copy_trace"] or h["placement"]!="local" or h["count"]!=26 or
            h["op_offload"] or h["target"]!=moe.model):
        raise ValueError("Expected split-26 local trace")
    refs=[]
    measured=[]
    for name in names:
        base=moe_split.root/f"evidence/moe-{name}-v1"
        cases=serving.read(base/"reference.jsonl")[1]
        refs.extend(cases)
        measured.extend(serving.read(base/"transfer.jsonl")[1][:len(cases)])
    if moe.changed(refs,rows):
        raise ValueError("Routing instrumentation changed an answer")
    profile=moe_split.frozen_profile()
    for r,m in zip(rows,measured,strict=True):
        if len(r["routes"])!=26 or any(len(l)!=r["input"]+len(r["ids"])-1 for l in r["routes"]):
            raise ValueError("Missing layer or token")
        if any(len(a)!=8 or len(set(a))!=8 or min(a)<0 or max(a)>=128 for l in r["routes"] for a in l):
            raise ValueError("Invalid router choices")
        check_counts(r,m,profile)
    study(rows)
