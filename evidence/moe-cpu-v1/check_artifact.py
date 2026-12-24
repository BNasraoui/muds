"""Read published data only; no model weights or author code needed."""
import hashlib
import json
import math
import sys
from zipfile import ZipFile

archive=sys.argv[1]
with open(archive,"rb") as f:
    digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!="332ad4ca1b8d3414749fb13805c838a80b02fd335c445bcec2f5414bcd819845":
        raise ValueError("Expected Zenodo 25199661 version 1.0.0")
with ZipFile(archive) as z:
    def result(name):
        return json.loads(z.read("gisp_circuits/results/"+name))

    for precision in ("fp32","bf16"):
        parity=result(f"parity_{precision}.json")
        mask=result(parity["mask"].split("/")[-1])
        indices=mask["runs"][parity["run"]]["removal_order"]
        width=mask["d_ff"]
        full=width*mask["n_layers"]
        if len(set(indices))!=len(indices) or not 0<=min(indices)<=max(indices)<full:
            raise ValueError("Invalid channel mask")
        expected=[width]*mask["n_layers"]
        for i in indices:
            expected[i//width]-=1
        effect=parity["effect_of_prune"]
        print(precision,"full, expected, reported:",full,sum(expected),sum(parity["widths"]))
        print("mismatched layer widths:",sum(a!=b for a,b in zip(expected,parity["widths"],strict=True)))
        print("reported mean delta, child - parent:",effect["mean_margin_delta"],
              parity["child_margin"]-parity["parent_margin"])
        print("top-1 agreement with masked, original:",parity["masked_parent_vs_child"]["top1_agreement"],
              effect["top1_agreement"])

    # Qwen/Qwen3-4B config.json. Retain the archive's full attention
    # products at N=128 and exclusion of the vocabulary projection.
    n,d,head,q,kv,ff,layers=128,2560,128,32,8,9728,36
    per_channel=6*n*d
    mlp=layers*ff*per_channel
    attention=layers*4*n*n*q*head
    projections=layers*4*n*d*head*(q+kv)
    grouped=mlp+attention+projections
    published=grouped+layers*4*n*d*head*q
    print("Qwen3-4B FLOPs at 128: archive, grouped",published,grouped)
    curves=result("curve_fisher_qwen.json")
    for task,data in curves["tasks"].items():
        rows=data["curve"]
        mask=result(rows[0]["mask_file"].split("/")[-1])
        order=mask["runs"]["iterative"]["removal_order"]
        if len(set(order))!=len(order) or not 0<=min(order)<=max(order)<layers*ff:
            raise ValueError("Invalid Qwen3-4B mask")
        widths=[ff]*layers
        offset=0
        best=None
        for pct,row in zip(range(10,100,10),rows,strict=True):
            count=round(layers*ff*pct/100)
            for i in order[offset:count]:
                widths[i//ff]-=1
            offset=count
            saved=count*per_channel
            correct=[m>0 for m in row["margins"]]
            accuracy=sum(correct)/len(correct)
            if (widths!=row["kept_width_per_layer"] or count!=row["removed"]
                    or pct!=row["ratio_pct"] or correct!=row["correct"]
                    or accuracy!=row["accuracy"] or sum(correct)!=row["n_correct"]
                    or published!=row["flops_parent_at_128"] or published-saved!=row["flops_child_at_128"]
                    or not math.isclose(saved/published,row["flops_saved_fraction"])):
                raise ValueError(f"Inconsistent curve: {task} at {pct}%")
            if accuracy>=.95*curves["parent"][task]["accuracy"]:
                best=(pct,accuracy,round(100*saved/published,2),round(100*saved/grouped,2))
        print(task,"channels %, accuracy, published %, grouped %:",best)

    scale=result("scale_qwen27_fisher50.json")
    for task,child in scale["child"].items():
        parent=scale["parent"][task]
        print("27B",task,"correct before, after, total:",
              sum(m>0 for m in parent["margins"]),sum(m>0 for m in child["margins"]),child["n"])
