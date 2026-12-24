"""Diagnostic: time scoring 64 prompt positions, never generated throughput."""
import argparse
import gzip
import json
import os
import resource
import subprocess
from pathlib import Path

import moe
import moe_tune as tune
import serving

WIDTHS=(1,2,4,8,16,32,64)
CASES=Path(__file__).with_name("moe_width_cases.json")


def ideal_cost(lengths,ms_per_input):
    """Perfect proposals, free drafting, no sharing across requests.

    Allow a final block to overshoot EOS, charging every scored input.
    This is a cost model, not generated throughput or a runtime schedule.
    """
    best=[0]
    for remaining in range(1,max(lengths,default=0)+1):
        best.append(min(w*ms+best[max(0,remaining-w)] for w,ms in ms_per_input.items()))
    return sum(best[n] for n in lengths)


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


def first_changed(row):
    counts=row["kv_changed"]
    if (len(counts)!=96 or any(type(v) is not int or not 0<=v<=64 for v in counts)
            or row["width"]==1 and any(counts)):
        raise ValueError("Invalid KV comparison or unstable width-one state")
    return tuple(next((l for l,v in enumerate(part) if v),None) for part in (counts[:48],counts[48:]))


def run(folder,measure,kv=False):
    items=json.loads(CASES.read_bytes())
    requests=[dict(i,width=w,cap=1) for w in WIDTHS+WIDTHS[::-1] for i in items]
    path=folder/"scores.jsonl"
    if measure:
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        server="out/moe-width-kv-server" if kv else "out/moe-width"
        policy=tune.Policy(gpu_greedy=True,gate=2,tail=2,dense=1)
        if kv:
            if tune.digest(moe.model)!=tune.CHECKPOINT:
                raise ValueError("Expected pinned full model")
            policy=tune.replace(policy,cpu_q3=9,cpu_q4=4,merge=2,bridge=1,cta=4)
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB-(3 if kv else 0))
        env=tune.environment(policy,hw)
        env["LD_LIBRARY_PATH"]=os.pathsep.join(str(Path(p).resolve()) for p in
                                             ("out/gtx-build/bin","out/local/gtx-toolkit/lib64",
                                              "out/local/gtx-toolkit/deps/nvidia/cublas/lib"))
        folder.mkdir(parents=True)
        hw["probe"]=tune.digest(server)
        tune.write(folder/"device.json",hw)
        data="".join(json.dumps(i)+"\n" for i in requests)
        with path.open("x") as out,(folder/"scores.log").open("x") as log:
            subprocess.run([server,moe.model,"split","26","json"],input=data,text=True,
                           env=env,stdout=out,stderr=log,check=True)
        (folder/"scores.log.gz").write_bytes(gzip.compress((folder/"scores.log").read_bytes(),mtime=0))
    h,rows=serving.read(path)
    if h["target"]!=moe.model or h["audit"] or h["count"]!=26 or h["placement"]!="split":
        raise ValueError("Wrong width probe")
    if kv:
        if (h.get("planes")!=5 or h.get("result_mib")!=3 or h["cpu_q3"]!=9 or h["elastic"]
                or h["gpu_free_ready"]<64<<20 or h["split_slots"]!=14):
            raise ValueError("Unexpected layout or insufficient reserve")
        reference=serving.read(Path(__file__).resolve().parents[1]/"evidence/moe-width-v1/scores.jsonl")[1]
        changed_states={w:[] for w in WIDTHS}
    groups={w:[] for w in WIDTHS}
    for i,(req,r) in enumerate(zip(requests,rows,strict=True)):
        if r["width"]!=req["width"] or r["task"]!=req["task"]:
            raise ValueError("Unexpected schedule")
        ms,changed=compare(r,rows[i%len(items)])
        if kv:
            ref=reference[i%len(items)]
            if ((r["cta"],r["cpu_q4"],r["merge"],r["bridge"])!=(4,4,2,1)
                    or r["width"]==1 and compare(r,ref)[1]):
                raise ValueError("Unexpected scoring policy or changed width-one reference")
            changed_states[r["width"]].append(first_changed(r))
        groups[r["width"]].append((ms,changed,r["host_ns"]/64e6,r["tail_ns"]/64e6,r["rest_ns"]/64e6))
    print("Prompt scoring only: width, ms/input, changed choices, host, tail, remaining ms/input")
    for w,b in groups.items():
        totals=list(map(sum,zip(*b,strict=True)))
        print(w,round(totals[0]/len(b),3),totals[1],*[round(n/len(b),3) for n in totals[2:]])
        if kv:
            print("First changed K/V layers (zero-based):",changed_states[w])
        if w==1 and totals[1]:
            raise ValueError("Single-position passes disagree")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","check"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--kv",action="store_true",help="compare post-scoring KV snapshots with width one")
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.kv)
