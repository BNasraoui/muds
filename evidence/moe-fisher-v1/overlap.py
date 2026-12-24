"""Recount the two distinct Qwen3-4B experiments from Zenodo 25199661."""
import hashlib
import json
import math
import sys
from collections import Counter
from zipfile import ZipFile

layers,width=36,9728
total=width*layers


def overlap(masks):
    common=set.intersection(*masks)
    counts=[Counter(i//width for i in m) for m in masks]
    expected=sum(width*math.prod(c[l]/width for c in counts) for l in range(layers))
    print("shared removals",len(common),"of",total,"layer-matched independent expectation",round(expected,1))
    print("whole 256-channel groups",sum(n==256 for n in Counter(i//256 for i in common).values()),
          "after per-layer compaction",sum(n//256 for n in Counter(i//width for i in common).values()),
          "of",total//256)


with open(sys.argv[1],"rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest()!="332ad4ca1b8d3414749fb13805c838a80b02fd335c445bcec2f5414bcd819845":
        raise ValueError("Expected Zenodo 25199661 v1.0.0")
with ZipFile(sys.argv[1]) as z:
    def load(path):
        return json.loads(z.read("gisp_circuits/"+path))

    def mask(path,count):
        order=load(path)["runs"]["iterative"]["removal_order"]
        removed=set(order[:count])
        if len(removed)!=count or min(removed)<0 or max(removed)>=total:
            raise ValueError("Invalid mask")
        return removed

    table=load("results/matrix_fisher_qwen_50.json")
    tasks=list(table["parent"])
    print("50% matrix: calibration, test, correct, lost, gained vs parent")
    pairs=set()
    for r in table["rows"]:
        a,b=r["calibration_task"],r["task"]
        parent=table["parent"][b]
        if (any(parent[k]!=r[k] for k in ("slice_id","n","eval_seed"))
                or r["mask_file"]!=table["selections"][a] or r["channels_removed"]!=total//2):
            raise ValueError("Inconsistent comparison")
        for row in (parent,r):
            if (row["correct"]!=[m>0 for m in row["margins"]] or len(row["correct"])!=row["n"]
                    or sum(row["correct"])!=row["n_correct"]):
                raise ValueError("Inconsistent margins")
        pairs.add((a,b))
        outcomes=Counter(zip(parent["correct"],r["correct"],strict=True))
        print(a,b,r["n_correct"],outcomes[True,False],outcomes[False,True])
    if len(table["rows"])!=16 or pairs!={(a,b) for a in tasks for b in tasks}:
        raise ValueError("Incomplete matrix")
    overlap([mask(table["selections"][t],total//2) for t in tasks])

    curves=load("results/curve_fisher_qwen.json")
    print("Separate curves, largest cuts retaining 95% of parent accuracy")
    masks=[]
    for t in tasks:
        floor=.95*curves["parent"][t]["accuracy"]
        best=max((r for r in curves["tasks"][t]["curve"] if r["accuracy"]>=floor),key=lambda r:r["removed"])
        print(t,best["ratio_pct"],best["n_correct"],best["n"])
        masks.append(mask(best["mask_file"],best["removed"]))
    overlap(masks)
