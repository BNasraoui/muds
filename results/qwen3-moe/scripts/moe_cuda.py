"""Measure single-ID CUDA readback against the frozen split execution policy."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import gzip
import json
from dataclasses import asdict, replace
from pathlib import Path

import moe
import moe_dispatch
import moe_split
import moe_tune as tune
import serving

BASE=tune.BASE
GPU=replace(BASE,gpu_greedy=True)
CASES=(Path(__file__).resolve().parent.parent / "cases" / "moe_cuda_cases.json")
EVIDENCE=moe_split.root/"evidence"


def parse_trace(text,steps,reduced):
    counters={}
    for line in text.splitlines():
        if not line.startswith("MICRO_CUDA "):
            continue
        _,n,phase,api,calls,size,ns=line.split()
        values=int(calls),int(size),int(ns)
        if int(n)!=steps or (phase,api) in counters or min(values)<0:
            raise ValueError("Inconsistent CUDA trace")
        counters[phase,api]=values
    if (not steps or ("tail","launch") not in counters or
            counters.get(("tail","d2h"),())[:2]!=(steps,steps*4*(1 if reduced else 151936))):
        raise ValueError("Unexpected CUDA readback coverage")
    return counters


def kernel_totals(text,steps,launches):
    totals={}
    count=0
    for line in text.splitlines():
        if not line.startswith("MICRO_KERNEL "):
            continue
        _,samples,calls,ns,_grid,name=line.split()
        if int(samples)!=steps//16 or min(int(calls),int(ns))<=0:
            raise ValueError("Invalid CUDA event sample")
        count+=int(calls)
        totals[name]=totals.get(name,0)+int(ns)
    if not totals or count!=steps//16*launches:
        raise ValueError("Incomplete kernel coverage")
    return totals


def profile(folder,policy,items,refs,device,measure,tokenizer,kernels=False):
    name="kernels" if kernels else "reduced" if policy.gpu_greedy else "trace"
    path=folder/(name+".jsonl")
    requests=[dict(item,timeline=True,**policy.request(device)) for item in items]
    if measure:
        env=tune.environment(policy,device)
        env["LD_PRELOAD"]=str(Path("out/moe-cuda-trace.so").resolve(strict=True))
        if kernels:
            env["MICRO_KERNEL_PROFILE"]="1"
        moe.measure(path,"split",26,requests,env)
    _,rows,_=tune.phase(path,requests,device,False,tokenizer)
    phases=("start","gaps","expert","tail","sample")
    for ref,row in zip(refs,rows,strict=True):
        t=row["timeline"]
        if (not tune.validate(policy,device,ref,row) or t["graphs"]!=26*(len(row["ids"])-1)
                or not 0<=sum(t[k] for k in phases)<=row["decode_ns"]):
            raise ValueError("Invalid profile")
    steps=sum(len(r["ids"])-1 for r in rows)
    log=path.with_suffix(".log")
    text=log.read_text() if log.exists() else gzip.decompress(path.with_suffix(".log.gz").read_bytes()).decode()
    counters=parse_trace(text,steps,policy.gpu_greedy)
    if kernels:
        totals=kernel_totals(text,steps,counters["tail","launch"][0]//steps)
        for fn,ns in sorted(totals.items(),key=lambda pair:-pair[1])[:8]:
            print(f"{ns/(steps//16)/1e6:.4f} ms per sampled tail",fn[:80])
        return
    print(name,steps,"steps; phase ms/step",{k:round(sum(r["timeline"][k] for r in rows)/steps/1e6,4)
                                            for k in phases})
    for (phase,api),(calls,size,ns) in counters.items():
        print(phase,api,f"per step: {calls/steps:.2f} calls, {size/steps:.1f} bytes, {ns/steps/1e6:.4f} ms")


def local_reference(folder,fresh,device,measure,tokenizer):
    ref=folder/"reference.jsonl"
    if measure:
        moe.measure(ref,"local",26,fresh,tune.environment(BASE,device))
    h,refs=serving.read(ref)
    expected={"placement":"local","op_offload":False,"count":26,"threads":4,"target":moe.model,
              "device":device["gpu"],"context":2048,"parameters":30532122624,"trace":False}
    if any(h[k]!=v for k,v in expected.items()) or h.get("split_slots"):
        raise ValueError("Expected local reference")
    moe.summary(fresh,h,refs)
    moe_dispatch.intervals(h["wall_ns"],refs)
    if tokenizer:
        moe.verify_tokens(tokenizer,fresh,refs)
    return refs


def compare(folder,device,measure,tokenizer):
    fresh=json.loads(CASES.read_bytes())
    dev=moe.requests()
    targets=serving.read(EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    refs=local_reference(folder,fresh,device,measure,tokenizer)
    for p in (BASE,GPU):
        profile(folder,p,dev,targets,device,measure,tokenizer)
    profile(folder,GPU,dev,targets,device,measure,tokenizer,kernels=True)
    order=[BASE,GPU,GPU,BASE]
    keys=("groups","down_prompt","down_decode","uploads","down_uploads","split_hot","predicted")
    for name,items,answers in (("screen",dev,targets),("transfer",fresh,refs)):
        times,bad=tune.trial(folder,name,order,items,answers,device,measure,tokenizer)
        if bad:
            raise ValueError("Greedy output drift")
        header,rows=serving.read(folder/(name+".jsonl"))
        for i,row in enumerate(rows):
            if "timeline" in row or any(row[k]!=rows[i%len(items)][k] for k in keys):
                raise ValueError("Instrumented run or changed expert work")
    edge=EVIDENCE/"moe-split-v1"
    boundary=json.loads((edge/"boundary.json").read_bytes())
    prior=serving.read(edge/"check-local.jsonl")[1][:len(boundary)]
    _,failed=tune.trial(folder,"audit",[GPU],boundary+fresh,prior+refs,device,measure,tokenizer)
    if failed:
        raise ValueError("GPU audit changed output")
    chosen=tune.promote(GPU,times,bad,True)
    footprint=(header["gpu_free_before"]-header["gpu_free_ready"]+2**20-1)//2**20
    return {"hardware":device,"checkpoint":tune.CHECKPOINT,"footprint_mib":footprint,
            "policy":asdict(chosen),"challenger":asdict(GPU),"gain":sum(times[BASE])/sum(times[chosen])-1}


def main(evaluate=compare,description=__doc__):
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument("action",choices=("measure","check"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path,metavar="TOKENIZER")
    args=parser.parse_args()
    measure=args.action=="measure"
    folder=args.folder
    if measure:
        device=tune.hardware()
        tune.compatible(device,device,tune.MIN_GPU_MIB)
        if (tune.digest(moe.model)!=tune.CHECKPOINT or
                json.loads(Path("out/moe-profile.json").read_bytes())!=moe_split.frozen_profile()):
            raise ValueError("Unexpected checkpoint or expert profile")
        folder.mkdir(parents=True)
        tune.write(folder/"device.json",device)
    else:
        device=json.loads((folder/"device.json").read_bytes())
    result=evaluate(folder,device,measure,args.verify)
    if measure:
        tune.write(folder/"tuned.json",result)
    else:
        saved=json.loads((folder/"tuned.json").read_bytes())
        for k in ("policy","challenger"):
            saved[k].setdefault("gate",0)
            saved[k].setdefault("tail",0)
            saved[k].setdefault("reuse",0)
            saved[k].setdefault("dense",0)
            saved[k].setdefault("cpu_q4",0)
            saved[k].setdefault("merge",0)
            saved[k].setdefault("bridge",0)
            saved[k].setdefault("cta",0)
        if result!=saved:
            raise ValueError("Saved recommendation does not match replay")
    print("selected",result["policy"],"credited gain",result["gain"])


if __name__=="__main__":
    main()
