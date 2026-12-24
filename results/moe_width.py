"""Diagnostic: time scoring 64 prompt positions, never generated throughput."""
import argparse
import gzip
import json
import os
import subprocess
from pathlib import Path

import moe
import moe_tune as tune
import serving

WIDTHS=(1,2,4,8,16,32,64)
CASES=Path(__file__).with_name("moe_width_cases.json")


def compare(row,ref):
    width=row["width"]
    span=sum(row[k] for k in ("host_ns","tail_ns","rest_ns"))
    if (ref["width"]!=1 or width not in WIDTHS or row["graphs"]!=26*(64//width)
            or row["task"]!=ref["task"] or row["input"]!=ref["input"] or row["prefix"]!=row["input"]-64
            or row["prefix"]<8 or len(row["choices"])!=64 or not 0<span<=row["wall_ns"]
            or any(x<0 or x>=151936 for x in row["choices"])):
        raise ValueError("Incomplete scoring pass")
    changes=sum(a!=b for a,b in zip(row["choices"],ref["choices"],strict=True))
    return row["wall_ns"]/64e6,changes


def run(folder,measure):
    items=json.loads(CASES.read_bytes())
    requests=[dict(i,width=w,cap=1) for w in WIDTHS+WIDTHS[::-1] for i in items]
    path=folder/"scores.jsonl"
    if measure:
        policy=tune.Policy(gpu_greedy=True,gate=2,tail=2,dense=1)
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB)
        env=tune.environment(policy,hw)
        env["LD_LIBRARY_PATH"]=os.pathsep.join(str(Path(p).resolve()) for p in
                                             ("out/gtx-build/bin","out/local/gtx-toolkit/lib64"))
        folder.mkdir(parents=True)
        hw["probe"]=tune.digest("out/moe-width")
        tune.write(folder/"device.json",hw)
        data="".join(json.dumps(i)+"\n" for i in requests)
        with path.open("x") as out,(folder/"scores.log").open("x") as log:
            subprocess.run(["out/moe-width",moe.model,"split","26","json"],input=data,text=True,
                           env=env,stdout=out,stderr=log,check=True)
        (folder/"scores.log.gz").write_bytes(gzip.compress((folder/"scores.log").read_bytes(),mtime=0))
    h,rows=serving.read(path)
    if h["target"]!=moe.model or h["audit"] or h["count"]!=26 or h["placement"]!="split":
        raise ValueError("Wrong width probe")
    groups={w:[] for w in WIDTHS}
    for i,(req,r) in enumerate(zip(requests,rows,strict=True)):
        if r["width"]!=req["width"] or r["task"]!=req["task"]:
            raise ValueError("Unexpected schedule")
        ms,changed=compare(r,rows[i%len(items)])
        groups[r["width"]].append((ms,changed,r["host_ns"]/64e6,r["tail_ns"]/64e6,r["rest_ns"]/64e6))
    print("Prompt scoring only: width, ms/input, changed choices, host, tail, remaining ms/input")
    for w,b in groups.items():
        totals=list(map(sum,zip(*b,strict=True)))
        print(w,round(totals[0]/len(b),3),totals[1],*[round(n/len(b),3) for n in totals[2:]])
        if w==1 and totals[1]:
            raise ValueError("Single-position passes disagree")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","check"))
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    run(args.folder,args.action=="measure")
