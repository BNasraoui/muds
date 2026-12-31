"""Observe actual expert routing, then simulate per-layer residency offline."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import gzip
import json
import subprocess
from collections import OrderedDict
from pathlib import Path

import moe
import serving


def hits(rows,prompt,capacity):
    if not 0<=prompt<=len(rows) or not 8<=capacity<=128:
        raise ValueError("Invalid prompt length or capacity")
    cache=OrderedDict()
    counts=[]
    for index,ids in enumerate(rows):
        if len(ids)!=8 or len(set(ids))!=8 or not 0<=min(ids)<=max(ids)<128:
            raise ValueError("Expected eight distinct experts per token")
        if index>=prompt:
            counts.append(sum(i in cache for i in ids))
        # All eight choices are known before dispatch; most probable is MRU.
        for i in reversed(ids):
            cache[i]=None
            cache.move_to_end(i)
        while len(cache)>capacity:
            cache.popitem(last=False)
    return counts


def capture(path,placement,count):
    data="".join(json.dumps(req)+"\n" for req in moe.requests())
    cmd=["./ask-moe","--trace",placement,count]
    result=subprocess.run(cmd,input=data,text=True,stdout=subprocess.PIPE,check=True)
    with gzip.open(path,"xt") as out:
        out.write(result.stdout)


def decode_hits(row,capacity):
    # The last attention block gathers the one requested output before its
    # MoE, so only the last prompt position reaches that bank.
    counts=[]
    prompt_counts=[row["input"]]*47+[1]
    for layer,prompt in zip(row["routes"],prompt_counts,strict=True):
        if len(layer)!=prompt+len(row["ids"])-1:
            raise ValueError("Incomplete route trace")
        counts.extend(hits(layer,prompt,capacity))
    return counts


def report(path,baseline):
    header,refs=serving.read(baseline)
    with gzip.open(path,"rt") as f:
        meta,*rows=map(json.loads,f)
    if not meta["trace"] or any(meta[k]!=header[k] for k in ("target","placement","count","device")):
        raise ValueError("Wrong trace configuration")
    if moe.changed(refs,rows):
        raise ValueError("Tracing changed outputs")
    for capacity in (8,32,56,60,64):
        counts=[k for row in rows for k in decode_hits(row,capacity)]
        print(capacity,"slots per layer:",sum(counts),"/",8*len(counts),"decode selections resident",
              f"({sum(counts)/(8*len(counts)):.2%})")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["capture","check"])
    parser.add_argument("baseline",type=Path)
    args=parser.parse_args()
    dest=args.baseline.with_suffix(".routes.jsonl.gz")
    if args.action=="capture":
        capture(dest,*args.baseline.stem.split("-"))
    report(dest,args.baseline)
