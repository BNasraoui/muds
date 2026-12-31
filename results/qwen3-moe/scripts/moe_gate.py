"""Compare Micro's Pascal gate/up kernels with the GPU-greedy split baseline."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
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
CASES=(Path(__file__).resolve().parent.parent / "cases" / "moe_gate_cases.json")


def gate_times(text,steps,field="gate"):
    """Per-step event nanoseconds; sampling continues across policy boundaries."""
    result=[None]*3
    kernels=(("768x8x1","mul_mat_vec_q"),("768x8x1","micro_gateILi4E"),("768x8x1","micro_gateILi1E"))
    if field=="tail":
        kernels=(("2048x8x1","mul_mat_vec_q"),("512x8x1","micro_tailILi32E"),("256x8x1","micro_tailILi16E"))
    for line in text.splitlines():
        if not line.startswith("MICRO_KERNEL "):
            continue
        _,total,count,ns,grid,name=line.split()
        key=next((i for i,(shape,pattern) in enumerate(kernels) if grid==shape and pattern in name),None)
        if key is None:
            continue
        if result[key] is not None:
            raise ValueError("Duplicate expert kernel")
        samples=(key+1)*steps//16-key*steps//16
        if (not samples or int(total)!=3*steps//16 or int(count)!=22*samples or int(ns)<=0):
            raise ValueError("Incorrect GPU layer sample count")
        result[key]=int(ns)/samples
    if None in result:
        raise ValueError("Incomplete kernel profile")
    return result


def visible_tokens(rows,policies,size):
    totals=dict.fromkeys(policies,0)
    for i,row in enumerate(rows):
        totals[policies[i//size]]+=len(row["ids"])-row["eog"]
    return totals


def run(folder,name,policies,items,refs,device,measure,tokenizer,field="gate"):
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
    if field=="reuse":
        keys=("down_prompt","uploads","down_uploads")
    for i,row in enumerate(rows):
        if ("timeline" in row)!=profile or any(row[k]!=rows[i%len(items)][k] for k in keys):
            raise ValueError("Unexpected instrumentation or expert schedule")
        if field=="reuse" and len(policies)>1:
            same=[r for r in rows[i%len(items)::len(items)] if r["reuse"]==row["reuse"]]
            if any(r[k]!=row[k] for r in same for k in ("groups","down_decode","split_hot","early_hits",
                                                        "pair_changes","down_changes","predicted")):
                raise ValueError("Non-deterministic cache schedule")
    if profile:
        log=path.with_suffix(".log")
        text=log.read_text() if log.exists() else gzip.decompress(path.with_suffix(".log.gz").read_bytes()).decode()
        steps=sum(len(r["ids"])-1 for r in refs)
        moe_cuda.parse_trace(text,steps*3,True)
        print(field,"event ms/step",[ns/1e6 for ns in gate_times(text,steps,field)])
    elif audit and field in ("reuse","cpu_q4","merge","bridge","cta","cpu_q3"):
        print(name,"projections",sum(r["gate_checked"]+r["tail_checked"]+r["split_checked"]+r.get("dense_checked",0)
              +r["down_prompt"]["checked"]+r["down_decode"]["checked"] for r in rows),
              "merged values",sum(r.get("merge_checked",0) for r in rows),
              "pinned values",sum(r.get("bridge_checked",0) for r in rows),
              "greedy IDs",sum(r["greedy_checked"] for r in rows))
    elif audit:
        print(name,"GPU",field,"values",sum(r[field+"_checked"] for r in rows),
              "greedy IDs",sum(r["greedy_checked"] for r in rows))
    else:
        print(name,"mixed session",summary)
        counts=visible_tokens(rows,policies,len(items))
        for policy,passes in times.items():
            mode=(policy.cpu_q3,policy.cpu_q4) if field=="cpu_q3" and any(p.cpu_q4==5 for p in policies) else getattr(policy,field)
            print(field,mode,passes,counts[policy]*1e9/sum(passes),"visible tok/s",flush=True)
    return times,h


def evaluate(folder,device,measure,tokenizer,field="gate"):
    control=CONTROL if field=="gate" else POLICIES[2]
    if field in ("reuse","dense","cpu_q4"):
        control=replace(control,tail=2)
    profile=field in ("gate","tail")
    modes=range(3 if profile else 4)
    controls={"cpu_q4":"dense","merge":"q4","bridge":"merge","cta":"bridge"}
    if field in controls:
        prior=controls[field]
        saved=json.loads((moe_cuda.EVIDENCE/f"moe-{prior}-v1/tuned.json").read_bytes())
        control=tune.Policy(**saved["policy"])
        if field=="bridge" and control.merge!=2:
            raise ValueError("The full bridge trial requires a validated full merge")
        modes=(0,1,2,4) if field=="cpu_q4" else (0,1,2)
    cases=field.removeprefix("cpu_")
    if field=="stage":
        control=tune.Policy(**json.loads((moe_cuda.EVIDENCE/"moe-cta-v1/tuned.json").read_bytes())["policy"])
        if control.cta!=0:
            raise ValueError("Expected the original pinned handoff")
        field="cta"
        modes=(0,3,4)
    if field in ("warp","qkv"):
        control=tune.Policy(**json.loads((moe_cuda.EVIDENCE/"moe-offset-v1/tuned.json").read_bytes())["policy"])
        if control.cta!=4 or control.tail!=2:
            raise ValueError("Expected staged vocabulary and half-warp down")
        field="cta"
        modes=(4,6 if cases=="qkv" else 5)
    if field=="offset":
        control=tune.Policy(**json.loads((moe_cuda.EVIDENCE/"moe-stage-v1/tuned.json").read_bytes())["policy"])
        if control.cpu_q3!=4:
            raise ValueError("Expected four-way CPU projection groups")
        field="cpu_q3"
        modes=(4,5)
    if field=="bias":
        control=tune.Policy(**json.loads((moe_cuda.EVIDENCE/"moe-offset-v1/tuned.json").read_bytes())["policy"])
        if control.cpu_q3!=5:
            raise ValueError("Expected offset-binary baseline")
        field="cpu_q3"
        modes=(5,7,8,9)
    if field=="trio":
        control=tune.Policy(**json.loads((moe_cuda.EVIDENCE/"moe-offset-v1/tuned.json").read_bytes())["policy"])
        policies=[replace(control,cpu_q3=q3,cpu_q4=q4) for q3,q4 in ((5,4),(6,4),(6,5),(5,5))]
        field="cpu_q3"
    else:
        policies=[replace(control,**{field:k}) for k in modes]
    fresh=json.loads(CASES.with_name(f"moe_{cases}_cases.json").read_bytes())
    refs=moe_cuda.local_reference(folder,fresh,device,measure,tokenizer)
    dev=moe.requests()
    targets=serving.read(moe_cuda.EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    verify=policies[2:3] if cases=="trio" else policies[1:] if profile else policies[-1:]
    run(folder,"verify",verify,dev,targets,device,measure,tokenizer,field)
    screen,_=run(folder,"screen",policies+policies[::-1],dev,targets,device,measure,tokenizer,field)
    candidate=min(policies[1:],key=lambda p:sum(screen[p]))
    print("frozen mode",(candidate.cpu_q3,candidate.cpu_q4) if cases=="trio" else getattr(candidate,field),flush=True)
    if profile:
        run(folder,"kernels",policies,dev,targets,device,measure,tokenizer,field)
    order=[control,candidate,candidate,control]
    times,header=run(folder,"transfer",order,fresh,refs,device,measure,tokenizer,field)
    base=moe_cuda.EVIDENCE/"moe-split-v1"
    boundary=json.loads((base/"boundary.json").read_bytes())
    prior=serving.read(base/"check-local.jsonl")[1][:len(boundary)]
    run(folder,"audit",[candidate],boundary+fresh,prior+refs,device,measure,tokenizer,field)
    selected=tune.promote(candidate,times,set(),True,control)
    if tune.choose(control,screen,set())!=candidate:
        selected=control
    footprint=(header["gpu_free_before"]-header["gpu_free_ready"]+2**20-1)//2**20
    return {"hardware":device,"checkpoint":tune.CHECKPOINT,"footprint_mib":footprint,
            "policy":asdict(selected),"challenger":asdict(candidate),"gain":sum(times[control])/sum(times[selected])-1}


if __name__=="__main__":
    moe_cuda.main(evaluate,__doc__)
