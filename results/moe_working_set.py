"""Estimate whole-expert traffic when all layers share the same placement scheme."""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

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
        stats[f"hot_{len(group)-len(missing)}"]+=1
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


def layer_time(stats,costs):
    return sum(stats[f"hot_{i}"]*us for i,us in enumerate(costs))


def layer_screen(rows,profiles,steps,path):
    lines=path.read_text().splitlines()
    if lines[:3]!=["786432 bitwise SwiGLU values and 3072 Q8_K blocks matched b8057",
                   "Both paths matched 3833856 down outputs and 479232 sums each",
                   "pass hot split_us whole_us"]:
        raise ValueError("Missing whole-expert validation")
    samples=[[] for _ in range(9)]
    schedule=[(p,8-i if p%2 else i) for p in range(6) for i in range(9)]
    for line,key in zip(lines[3:],schedule,strict=True):
        p,hot,a,b=line.split()
        pair=float(a),float(b)
        if (int(p),int(hot))!=key or not all(math.isfinite(x) and x>0 for x in pair):
            raise ValueError("Invalid layer screen")
        samples[key[1]].append(pair)
    costs=[[median(pair[k] for pair in group) for group in samples] for k in range(2)]
    print("Median us per hybrid layer by hot count 0..8:",costs)
    # 26 padded hybrid banks, three Q5_K downs; 22 compact tail banks.
    # Omit page alignment and scratch beyond the established expert budget.
    budget=6755.25*2**20
    hybrid=26*(2*768*896+2048*432)+3*2048*96
    print("capacity fixed tail_slots, prefix split/whole ms per step,"
          " prefix prompt/decode admissions MB per request/step, tail cold MB per step")
    for capacity,fixed in [(13,8),(13,4),(26,13),(39,20),(52,26),(65,40)]:
        tail=min(128,int((budget-capacity*hybrid)//(22*moe_partition.EXPERT)))
        prefix=Counter()
        cold=0
        for i,row in enumerate(rows):
            for l,(route,rank) in enumerate(zip(row["routes"],profiles[i//6],strict=True)):
                n=1 if l==47 else row["input"]
                if l>=26:
                    cold+=bank(route[:n],route[n:],rank,tail,tail)["decode_misses"]
                    continue
                stats=bank(route[:n],route[n:],rank,fixed,capacity)
                prefix.update(stats)
                size=2*768*896+2048*(528 if l<3 else 432)
                for k in ("prompt_loads","decode_loads"):
                    prefix[k+"_bytes"]+=stats[k]*size
        if sum(prefix[f"hot_{i}"] for i in range(9))!=26*steps:
            raise ValueError("Incomplete hybrid coverage")
        print(capacity,fixed,tail,*(round(layer_time(prefix,c)/steps/1000,3) for c in costs),
              round(prefix["prompt_loads_bytes"]/len(rows)/1e6,2),round(prefix["decode_loads_bytes"]/steps/1e6,2),
              round(cold*moe_partition.EXPERT/steps/1e6,2))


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
        total.update({k+"_bytes":size*v for k,v in stats.items() if k!="contacts" and not k.startswith("hot_")})
    return total


def study(path,screen=None):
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
    if screen:
        return layer_screen(rows,profiles,steps,screen)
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
    parser.add_argument("--screen",type=Path,help="apply measured whole-expert costs to the first 26 banks")
    args=parser.parse_args()
    study(args.trace,args.screen)
