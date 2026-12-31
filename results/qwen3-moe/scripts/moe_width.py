"""Diagnostic: time scoring 64 prompt positions, never generated throughput."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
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
CASES=(Path(__file__).resolve().parent.parent / "cases" / "moe_width_cases.json")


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


def check_slice(row,task,width,mode):
    if ((row["task"],row["width"],row["slice"])!=(task,width,mode)
            or row["sliced"]!=(0,3*48,5*48,5*48+22*3+1)[mode]*64):
        raise ValueError("Unexpected projection slice coverage")


def check_packed(row,fused=False):
    w=row["width"]
    if fused and w>=4:
        expected=263*(64//w)
    else:
        expected=0 if w==1 else 241*(64//w)+66*(64//min(w,4))
    if (row["slice"]!=(0 if w==1 else 3) or row["submissions"]!=expected
            or row["sliced"]!=(0 if w==1 else 307*64)):
        raise ValueError("Incomplete sample or expert group coverage")


def check_multi(row):
    w=row["width"]
    # All Q, K and attention outputs, 46 Q4_K values and the vocabulary.
    if row["multi"]!=(191*(64//w) if w>=4 else 0):
        raise ValueError("Unexpected four-position projection coverage")


def check_routed(row):
    if row["routed"]!=(66*16 if row["width"]>=4 else 0):
        raise ValueError("Incomplete four-position routed coverage")


def check_fused(row):
    w=row["width"]
    if row["fused"]!=(22*(64//w) if w>=4 else 0) or row.get("routed",0)!=0:
        raise ValueError("Incomplete cross-width fused MoE coverage")


def run(folder,measure,kv=False,sliced=False,expert=False,samples=False,multi=False,routed=False,fused=False,joined=False):
    items=json.loads(CASES.read_bytes())
    fused=fused or joined
    routed=routed or fused
    multi=multi or routed
    samples=samples or multi
    expert=expert or samples
    sliced=sliced or expert
    if sliced:
        kv=True
        plan=[(1,0)]+[(w,k) for w in WIDTHS[1:] for k in ((3,) if expert else (1,2))]
        requests=[dict(i,width=w,cap=1,slice=k) for w,k in plan for i in items]
    else:
        requests=[dict(i,width=w,cap=1) for w in WIDTHS+WIDTHS[::-1] for i in items]
    path=folder/"scores.jsonl"
    if measure:
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        server="out/moe-width-kv-server" if kv else "out/moe-width"
        if sliced:
            server="out/moe-width-expert-server" if expert else "out/moe-width-slice-server"
        if samples:
            server="out/moe-width-multi-server" if multi else "out/moe-width-samples-server"
        if routed:
            server="out/moe-width-joined-server" if joined else "out/moe-width-fused-server" if fused else "out/moe-width-routed-server"
        policy=tune.Policy(gpu_greedy=True,gate=2,tail=2,dense=1)
        if kv:
            if tune.digest(moe.model)!=tune.CHECKPOINT:
                raise ValueError("Expected pinned full model")
            policy=tune.replace(policy,cpu_q3=9,cpu_q4=4,merge=2,bridge=1,cta=4,reuse=3 if joined else 0)
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB-(3 if kv else 0)-(34 if samples else 0)-(27 if joined else 0))
        env=tune.environment(policy,hw)
        if joined:
            env["MOE_MAP"]="evidence/moe-wave-dev-v1/plan368.json"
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
        expected_slots=12 if joined else 14
        if (h.get("planes")!=5 or h.get("result_mib")!=3 or h["cpu_q3"]!=9 or h["elastic"]
                or h["gpu_free_ready"]<64<<20 or h["split_slots"]!=expected_slots
                or (joined and h.get("joined_slots")!=25)):
            raise ValueError("Unexpected layout or insufficient reserve")
        reference=serving.read(Path(__file__).resolve().parents[3]/"evidence/moe-width-v1/scores.jsonl")[1]
    groups={}
    changed_states={}
    for i,(req,r) in enumerate(zip(requests,rows,strict=True)):
        if r["width"]!=req["width"] or r["task"]!=req["task"]:
            raise ValueError("Unexpected schedule")
        ms,changed=compare(r,rows[i%len(items)])
        key=(r["width"],req.get("slice",0))
        if sliced:
            check_slice(r,req["task"],*key)
            if samples:
                check_packed(r,fused=fused)
                if multi:
                    check_multi(r)
                    if fused:
                        check_fused(r)
                    elif routed:
                        check_routed(r)
                    elif "routed" in r:
                        raise ValueError("Unexpected grouped experts")
                elif "multi" in r:
                    raise ValueError("Unexpected four-position kernel")
            elif "submissions" in r:
                raise ValueError("Unexpected sample packing")
        elif "slice" in r:
            raise ValueError("Unexpected projection intervention")
        if kv:
            ref=reference[i%len(items)]
            if ((r["cta"],r["cpu_q4"],r["merge"],r["bridge"])!=(4,4,2,1)
                    or r["width"]==1 and compare(r,ref)[1]):
                raise ValueError("Unexpected scoring policy or changed width-one reference")
            changed_states.setdefault(key,[]).append(first_changed(r))
        groups.setdefault(key,[]).append((ms,changed,r["host_ns"]/64e6,r["tail_ns"]/64e6,r["rest_ns"]/64e6))
    print("Prompt scoring only: width, ms/input, changed choices, host, tail, remaining ms/input")
    for (w,k),b in groups.items():
        totals=list(map(sum,zip(*b,strict=True)))
        print(f"{w} slice={k}" if sliced else w,round(totals[0]/len(b),3),totals[1],
              *[round(n/len(b),3) for n in totals[2:]])
        if kv:
            print("First changed K/V layers (zero-based):",changed_states[w,k])
        if w==1 and totals[1]:
            raise ValueError("Single-position passes disagree")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","check"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--kv",action="store_true",help="compare post-scoring KV snapshots with width one")
    parser.add_argument("--slice",action="store_true",help="isolate single-row CUDA projection arithmetic")
    parser.add_argument("--expert",action="store_true",help="also slice routed CUDA projections and vocabulary")
    parser.add_argument("--samples",action="store_true",help="batch independent columns and group routed positions")
    parser.add_argument("--multi",action="store_true",help="share dense projection weights across four positions")
    parser.add_argument("--routed",action="store_true",help="also group repeated GPU experts in sets of four positions")
    parser.add_argument("--fused",action="store_true",help="use wide dense sharing and cross-width fused GPU MoE")
    parser.add_argument("--joined",action="store_true",help="combine fused verification with joined 25-slot host placement")
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.kv,args.slice,args.expert,args.samples,args.multi,args.routed,args.fused,args.joined)
