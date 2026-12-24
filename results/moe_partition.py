"""Model static redistribution of GPU expert bytes across all 48 layers."""
import argparse
import gzip
import json
from collections import Counter
from math import sqrt
from pathlib import Path

import moe
import moe_residency
import moe_split

PAIR=2*768*880
EXPERT=PAIR+2048*432
NAMES=("tail","dense","q4","merge")


def capacities(removed):
    """Buy a pair and a down per bank together, then spend the remainder on downs."""
    if not 0<=removed<=128:
        raise ValueError("Invalid tail removal count")
    pair_cost=26*2*768*896
    down_cost=2048*(3*528+23*432)
    available=22*removed*EXPERT
    extra=min(110,available//(pair_cost+down_cost))
    return 14+extra,min(125,3+(available-extra*pair_cost)//down_cost)


def ranking(rows):
    # Equal weight per request and per phase. Dampen isolated bursts.
    result=[]
    for layer in range(48):
        scores=Counter()
        for r in rows:
            g=r["routes"][layer]
            n=1 if layer==47 else r["input"]
            for part in (g[:n],g[n:]):
                for i,count in Counter(i for ids in part for i in ids).items():
                    scores[i]+=sqrt(count/len(part))
        result.append(sorted(range(128),key=lambda i:(-scores[i],i)))
    return result


def plan(rows,frozen,removed):
    """Free whole experts globally to fund additional padded pairs."""
    extra=removed*EXPERT//(26*2*768*896)
    if not 0<=removed<=22*128 or extra>110:
        raise ValueError("Invalid expert budget")
    counts=Counter((l,i) for r in rows for l,g in enumerate(r["routes"]) if l>=26 for ids in g for i in ids)
    cold=sorted(([l,i] for l in range(26,48) for i in range(128)),key=lambda x:counts[tuple(x)])[:removed]
    pairs=[bank+[i for i in order if i not in bank][:extra]
           for bank,order in zip(frozen,ranking(rows)[:26],strict=True)]
    return {"pairs":pairs,"cold":cold}


def work(row,profile,removed):
    pairs,downs=capacities(removed)
    total=Counter(prefix_bytes=0,tail_bytes=0,tail_upload=0,tail_contacts=0)
    for l,(history,rank) in enumerate(zip(row["routes"],profile,strict=True)):
        n=1 if l==47 else row["input"]
        prompt=Counter(i for ids in history[:n] for i in ids)
        if l>=26:
            cold=set(rank[128-removed:])
            total["tail_upload"]+=len(cold.intersection(prompt))*EXPERT
            for ids in history[n:]:
                misses=len(cold.intersection(ids))
                total["tail_contacts"]+=int(misses!=0)
                total["tail_bytes"]+=misses*EXPERT
            continue
        freq=Counter(i for ids in history[n:] for i in ids)
        order=sorted((i for i,v in prompt.items() if v>=3),key=lambda i:(-prompt[i],i))
        for fixed,local,size in ((pairs,4,PAIR),(downs,3,2048*(528 if l<3 else 432))):
            kept=set(rank[:fixed])
            kept.update([i for i in order if i not in kept][:local])
            total["prefix_bytes"]+=size*sum(v for i,v in freq.items() if i not in kept)
    return total


def replay(path):
    with gzip.open(path) as f:
        header,*rows=map(json.loads,f)
    with gzip.open(moe_split.root/"evidence/moe-residency-v1/copy.routes.jsonl.gz") as f:
        _,*refs=map(json.loads,f)
    if (not header["top_trace"] or not header["copy_trace"] or header["trace"] or header["op_offload"]
            or header["placement"]!="local" or header["count"]!=26 or header["target"]!=moe.model
            or len(rows)!=24 or moe.changed(refs,rows)):
        raise ValueError("Expected 24 intact local answers")
    for ref,r in zip(refs,rows,strict=True):
        if (len(r["routes"])!=48 or r["routes"][:26]!=ref["routes"]
                or any(len(g)!=r["input"]+len(r["ids"])-1 for g in r["routes"][:47])
                or len(r["routes"][47])!=len(r["ids"])
                or any(len(ids)!=8 or len(set(ids))!=8 or min(ids)<0 or max(ids)>=128
                       for g in r["routes"] for ids in g)):
            raise ValueError("Invalid routes or prefix drift")
    steps=sum(len(r["ids"])-1 for r in rows)
    print(len(rows),"answers,",steps,"steps,",sum(len(g) for r in rows for g in r["routes"]),"top-k lists")
    print("tail slots removed, prefix fixed pairs/downs, prefix/tail/total MB per step, "
          "tail layers missed per step, unique tail prompt misses MB per request")
    frozen=moe_split.frozen_profile()+[list(range(128))]*22
    profiles=[ranking(rows[:i]+rows[i+6:]) for i in range(0,len(rows),6)]
    for count in [None,*range(0,129,8)]:
        totals=Counter()
        for i,r in enumerate(rows):
            totals.update(work(r,frozen if count is None else profiles[i//6],count or 0))
        p=totals["prefix_bytes"]/steps/1e6
        t=totals["tail_bytes"]/steps/1e6
        print("original" if count is None else count,*capacities(count or 0),
              *(round(x,2) for x in (p,t,p+t,totals["tail_contacts"]/steps,totals["tail_upload"]/len(rows)/1e6)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("--capture",action="store_true")
    args=parser.parse_args()
    if args.capture:
        moe_residency.capture(args.trace,NAMES,all_layers=True)
    replay(args.trace)
