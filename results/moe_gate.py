"""Compare Micro's Pascal gate/up kernels with the GPU-greedy split baseline."""
import gzip
import json
from dataclasses import asdict, replace
from pathlib import Path

import moe
import moe_cuda
import moe_tune as tune
import serving

CONTROL=moe_cuda.GPU
POLICIES=[replace(CONTROL,gate=k) for k in range(3)]
CASES=Path(__file__).with_name("moe_gate_cases.json")


def gate_times(text,steps):
    """Per-step event nanoseconds; sampling continues across policy boundaries."""
    result=[None]*3
    for line in text.splitlines():
        if not line.startswith("MICRO_KERNEL "):
            continue
        _,total,count,ns,grid,name=line.split()
        if grid!="768x8x1":
            continue
        key=next((i for i,pattern in enumerate(("mul_mat_vec_q","micro_gateILi4E","micro_gateILi1E"))
                  if pattern in name),None)
        if key is None or result[key] is not None:
            raise ValueError("Unexpected gate kernel")
        samples=(key+1)*steps//16-key*steps//16
        if (not samples or int(total)!=3*steps//16 or int(count)!=22*samples or int(ns)<=0):
            raise ValueError("Incorrect GPU layer sample count")
        result[key]=int(ns)/samples
    if None in result:
        raise ValueError("Incomplete kernel profile")
    return result


def run(folder,name,policies,items,refs,device,measure,tokenizer):
    path=folder/(name+".jsonl")
    audit=name in ("verify","audit")
    profile=name=="kernels"
    requests=[dict(item,timeline=profile,**p.request(device)) for p in policies for item in items]
    if measure and profile:
        env=tune.environment(CONTROL,device)
        env["LD_PRELOAD"]=str(Path("out/moe-cuda-trace.so").resolve(strict=True))
        env["MICRO_KERNEL_PROFILE"]="1"
        moe.measure(path,"split",26,requests,env)
    h,rows,summary=tune.phase(path,requests,device,measure and not profile,tokenizer,audit)
    times,bad=tune.block(rows,0,policies,device,items,refs,audit)
    if bad:
        raise ValueError(f"Output drift in {name}: no speedup credit")
    keys=("groups","down_prompt","down_decode","uploads","down_uploads","split_hot","predicted")
    for i,row in enumerate(rows):
        if ("timeline" in row)!=profile or any(row[k]!=rows[i%len(items)][k] for k in keys):
            raise ValueError("Unexpected instrumentation or expert schedule")
    if profile:
        log=path.with_suffix(".log")
        text=log.read_text() if log.exists() else gzip.decompress(path.with_suffix(".log.gz").read_bytes()).decode()
        steps=sum(len(r["ids"])-1 for r in refs)
        moe_cuda.parse_trace(text,steps*3,True)
        print("gate event ms/step",[ns/1e6 for ns in gate_times(text,steps)])
    elif audit:
        print(name,"GPU gate values",sum(r["gate_checked"] for r in rows),
              "greedy IDs",sum(r["greedy_checked"] for r in rows))
    else:
        print(name,"mixed session",summary)
        for policy,passes in times.items():
            visible=sum(len(r["ids"])-r["eog"] for r in rows if r["gate"]==policy.gate)
            print("mode",policy.gate,passes,visible*1e9/sum(passes),"visible tok/s",flush=True)
    return times,h


def evaluate(folder,device,measure,tokenizer):
    fresh=json.loads(CASES.read_bytes())
    refs=moe_cuda.local_reference(folder,fresh,device,measure,tokenizer)
    dev=moe.requests()
    targets=serving.read(moe_cuda.EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    run(folder,"verify",POLICIES[1:],dev,targets,device,measure,tokenizer)
    screen,_=run(folder,"screen",POLICIES+POLICIES[::-1],dev,targets,device,measure,tokenizer)
    candidate=min(POLICIES[1:],key=lambda p:sum(screen[p]))
    print("frozen mode",candidate.gate,flush=True)
    run(folder,"kernels",POLICIES,dev,targets,device,measure,tokenizer)
    order=[CONTROL,candidate,candidate,CONTROL]
    times,header=run(folder,"transfer",order,fresh,refs,device,measure,tokenizer)
    base=moe_cuda.EVIDENCE/"moe-split-v1"
    boundary=json.loads((base/"boundary.json").read_bytes())
    prior=serving.read(base/"check-local.jsonl")[1][:len(boundary)]
    run(folder,"audit",[candidate],boundary+fresh,prior+refs,device,measure,tokenizer)
    selected=tune.promote(candidate,times,set(),True,CONTROL)
    if tune.choose(CONTROL,screen,set())!=candidate:
        selected=CONTROL
    footprint=(header["gpu_free_before"]-header["gpu_free_ready"]+2**20-1)//2**20
    return {"hardware":device,"checkpoint":tune.CHECKPOINT,"footprint_mib":footprint,
            "policy":asdict(selected),"challenger":asdict(candidate),"gain":sum(times[CONTROL])/sum(times[selected])-1}


if __name__=="__main__":
    moe_cuda.main(evaluate,__doc__)
