"""Estimate whole-expert traffic when all layers share the same placement scheme."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import moe
import moe_partition
import moe_split


def bank(prompt,decode,rank,fixed,capacity):
    if not 0<=fixed<=capacity<=len(rank) or len(set(rank))!=len(rank):
        raise ValueError("Invalid bank capacity or ranking")
    permanent=set(rank[:fixed])
    preference={key:-i for i,key in enumerate(rank)}
    counts=Counter(i for group in prompt for i in group)
    cold=counts.keys()-permanent
    stats=Counter(prompt_unique=len(cold),prompt_misses=sum(counts[i] for i in cold))
    slots=capacity-fixed

    def score(i):
        return counts[i],preference[i]

    active=set(sorted(cold,key=score,reverse=True)[:slots])
    stats["prompt_loads"]=len(active)
    seen=set(counts)
    for group in decode:
        missing=set(group)-permanent-active
        stats["decode_misses"]+=len(missing)
        stats["contacts"]+=bool(missing)
        seen.update(group)
        if missing and slots:
            # Count a miss before admitting the weight. Only the just-routed
            # experts can overtake an incumbent; break ties with training rank.
            for i in group:
                counts[i]+=6
            updated=set(sorted(active|missing,key=score,reverse=True)[:slots])
            stats["decode_loads"]+=len(updated-active)
            active=updated
        elif slots:
            for i in group:
                counts[i]+=6
    stats["compulsory"]=len(seen-permanent)
    stats["distinct_decode"]=len({i for group in decode for i in group})
    return stats


def simulate(row,profile,fixed,capacity):
    if len(row["routes"])!=48:
        raise ValueError("Missing banks")
    total=Counter()
    for l,(route,rank) in enumerate(zip(row["routes"],profile,strict=True)):
        n=1 if l==47 else row["input"]
        if len(route)!=n+len(row["ids"])-1:
            raise ValueError("Unexpected prompt or decode length")
        stats=bank(route[:n],route[n:],rank,fixed,capacity)
        size=moe_partition.EXPERT+(2048*96 if l<3 else 0)
        total.update(stats)
        total.update({k+"_bytes":size*v for k,v in stats.items() if k!="contacts"})
    return total


def study(path):
    with gzip.open(path) as f:
        header,*rows=map(json.loads,f)
    with gzip.open(moe_split.root/"evidence/moe-residency-v1/copy.routes.jsonl.gz") as f:
        _,*refs=map(json.loads,f)
    if (len(rows)!=24 or not header["top_trace"] or header["target"]!=moe.model
            or moe.changed(refs,rows) or any(r["routes"][:26]!=ref["routes"] for r,ref in zip(rows,refs,strict=True))
            or any(len(set(g))!=8 or len(g)!=8 or min(g)<0 or max(g)>=128
                   for r in rows for layer in r["routes"] for g in layer)):
        raise ValueError("Invalid full-model trace")
    profiles=[moe_partition.ranking(rows[:i]+rows[i+6:]) for i in range(0,24,6)]
    steps=sum(len(r["ids"])-1 for r in rows)
    visible=sum(len(r["ids"])-r["eog"] for r in rows)
    capacity=65
    print("Decode steps",steps,"visible",visible,"capacity MiB",capacity*(48*moe_partition.EXPERT+3*2048*96)/2**20)
    print("fixed, prompt distinct cold MB/request, decode cold MB/step, contacts/step,"
          " prompt loads MB/request, decode loads MB/step, all-cold PCIe ms/visible")
    for fixed in (65,60,52,40,32,16,0):
        total=Counter()
        for i,r in enumerate(rows):
            total.update(simulate(r,profiles[i//6],fixed,capacity))
        if fixed==65:
            print("Mean distinct decode experts",total["distinct_decode"]/len(rows))
        # Optimistic all-GPU case: stream each missing weight once per
        # prompt or decode position. Admitted weights come from those bytes.
        traffic=total["prompt_unique_bytes"]+total["decode_misses_bytes"]
        print(fixed,*(round(x,3) for x in (total["prompt_unique_bytes"]/len(rows)/1e6,
              total["decode_misses_bytes"]/steps/1e6,total["contacts"]/steps,
              total["prompt_loads_bytes"]/len(rows)/1e6,total["decode_loads_bytes"]/steps/1e6,
              traffic/12.909e6/visible)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    study(parser.parse_args().trace)
