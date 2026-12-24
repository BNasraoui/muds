"""Replay development draft ranks offline. Predict pass counts, not wall time."""
import hashlib
import heapq
import json
import lzma
import math
import sys
from pathlib import Path

import serving


def tree(scores,temperature,width):
    # Normalize over the recorded choices at each depth. Penalize children
    # of non-leading tokens: the parallel draft did not see that choice.
    pending=[(0,())]
    nodes=set()
    costs=[]
    for gaps in scores:
        normalizer=math.log(sum(math.exp(-g/temperature) for g in gaps))
        costs.append([normalizer+g/temperature for g in gaps])
    while pending and len(nodes)<width:
        cost,path=heapq.heappop(pending)
        nodes.add(path)
        if len(path)<len(costs):
            if path and path[-1]:
                cost+=.25
            for rank,delta in enumerate(costs[len(path)]):
                heapq.heappush(pending,(cost+delta,path+(rank,)))
    return nodes


def accepted(nodes,ranks):
    for k in range(len(ranks)):
        if tuple(ranks[:k+1]) not in nodes:
            return k
    return len(ranks)


def passes(task,temperature,width):
    start=count=0
    while start<len(task):
        ranks,scores=task[start]
        start+=1+accepted(tree(scores,temperature,width),ranks)
        count+=1
    return count+(start==len(task))


def load(folder):
    summary=json.loads((folder/"ranks-summary.json").read_bytes())
    trace=lzma.decompress((folder/"ranks.trace.xz").read_bytes())
    if hashlib.sha256(trace).hexdigest()!=summary["trace_sha256"]:
        raise ValueError("Wrong draft trace")
    _,refs=serving.read(serving.root/"evidence/serving-v1/reference.jsonl")
    items=serving.requests()[:6]
    for pilot in sorted(folder.glob("*.jsonl")):
        _,rows=serving.read(pilot)
        serving.compare(items,refs[:6],rows)
    _,rows=serving.read(folder/"ranks.jsonl")
    records=iter(map(json.loads,trace.splitlines()))
    hist=[[0]*17 for _ in range(5)]
    tasks=[]
    for row in rows:
        task=[]
        ids=row["ids"]
        if row["accepted"] or row["eog"] or row["proposals"]:
            raise ValueError("Expected one target token per pass up to cap")
        for j in range(1,len(ids)-1):
            record=next(records)
            scores=record["scores"]
            if record["length"]!=row["input"]+j-1 or len(scores)!=min(15,len(ids)-1-j):
                raise ValueError("Wrong prefix or draft width")
            ranks=[]
            gaps=[]
            for depth,choices in enumerate(scores):
                tokens,values=zip(*choices,strict=True)
                if len(set(tokens))!=16 or len(tokens)!=16 or values[0]!=0 or list(values)!=sorted(values):
                    raise ValueError("Invalid top 16")
                token=ids[j+depth]
                rank=tokens.index(token) if token in tokens else 16
                if depth<len(hist) and not any(ranks):
                    hist[depth][rank]+=1
                ranks.append(rank)
                gaps.append(values)
            task.append((ranks,gaps))
        tasks.append(task)
    if next(records,None) is not None or hist!=summary["conditional_rank_histograms"]:
        raise ValueError("Changed rank counts")
    return tasks


if __name__=="__main__":
    tasks=load(Path(sys.argv[1]))
    print(sum(map(len,tasks)),"prefixes. Simulated target passes after prefill:")
    for temperature in (.45,.65,.8,1,1.2,1.5,2):
        for width in (8,16):
            counts=[passes(task,temperature,width) for task in tasks]
            print(temperature,width,counts,sum(counts))
