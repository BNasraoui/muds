"""Measure static, CPU-preferred CUDA pages for rarely accessed GPU experts."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import contextlib
import gzip
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import moe
import moe_cuda
import moe_down
import moe_partition
import moe_residency
import moe_split
import moe_tune as tune
import serving

SERVER="out/moe-map-server"
PAGES="out/moe-pages-server"
EVIDENCE=moe_cuda.EVIDENCE


def validate_map(h,text,count):
    lines=[s for s in text.splitlines() if s.startswith("MICRO_MAP ")]
    name=f"plan{count}.json" if count else ""
    if (Path(h["map"]).name!=name or h["split_slots"]!=14+count//16 or len(lines)!=int(bool(count))):
        raise ValueError("Unexpected placement plan")
    if count:
        m=re.fullmatch(r"MICRO_MAP (\d+) cold, (\d+) bytes CPU preferred, (\d+) free before, (\d+) after",lines[0])
        size=count*moe_partition.EXPERT
        if not m or int(m[1])!=count or not size-6*4096*count<=int(m[2])<=size:
            raise ValueError("Expected CPU-preferred cold weight pages")


def page_count(h,text,count,extra_down=0):
    lines=[s for s in text.splitlines() if s.startswith("MICRO_PAGES ")]
    name=f"plan{count}.json" if count else ""
    if (Path(h["map"]).name!=name or len(lines)!=int(bool(count)) or h.get("extra_down",0)!=extra_down
            or not 0<=extra_down<=11 or extra_down and not count):
        raise ValueError("Unexpected page layout")
    if not count:
        return 0
    m=re.fullmatch(r"MICRO_PAGES (\d+) cold, (\d+) host bytes, (\d+) extra pairs",lines[0])
    if not m:
        raise ValueError("Missing host page coverage")
    n,size,extra=map(int,m.groups())
    down_bytes=extra_down*2048*(3*528+23*432)
    if (n!=count or size>count*moe_partition.EXPERT or size%2097152 or not (extra or extra_down)
            or extra!=(size-down_bytes)//(26*2*768*896) or h["split_slots"]!=14+extra):
        raise ValueError("Invalid mapped page budget")
    return extra


def trial(folder,name,count,items,refs,hw,policy,measure,tokenizer,pages=False,extra_down=0,server=None):
    path=folder/f"{name}.jsonl"
    audit=name in ("verify","audit")
    if measure:
        env=tune.environment(policy,hw)
        env["LD_LIBRARY_PATH"]="out/gtx-build/bin:out/local/gtx-toolkit/lib64"
        if count:
            env["MOE_MAP"]=str(folder/f"plan{count}.json")
        if extra_down:
            env["MOE_EXTRA_DOWN"]=str(extra_down)
        if audit:
            env["MOE_AUDIT"]="1"
        moe.measure(path,"split",26,items,env,server=server or (PAGES if pages else SERVER))
    log=path.with_suffix(".log")
    text=log.read_text() if log.exists() else gzip.decompress(path.with_suffix(".log.gz").read_bytes()).decode()
    header=serving.read(path)[0]
    if pages:
        extra=page_count(header,text,count,extra_down)
    else:
        validate_map(header,text,count)
        extra=count//16
    h,rows,s=moe_down.session(path,items,policy.down,audit,False,tokenizer,policy.cpu_q3,
                             device=hw["gpu"],extra_pairs=extra)
    for ref,row in zip(refs,rows,strict=True):
        if "timeline" in row or not tune.validate(policy,hw,ref,row,audit,extra_down=extra_down):
            raise ValueError("Unexpected profile or greedy drift")
    print(name,count,s["visible"],s["wall_s"],s["tps"],h["gpu_free_ready"]/2**20,"MiB free",flush=True)
    return rows


def transfer_order(times):
    candidate=tune.choose(0,times,set())
    return [0,candidate,candidate,0] if candidate else []


def decision(candidate,times,failure):
    if failure is not None:
        if not failure.endswith("Micro GPU gate: unexpected routed page coverage\n"):
            raise ValueError("Unrecognized page audit failure")
        print("Routing coverage audit failed; no speedup credit")
        return 0
    return tune.promote(candidate,times,set(),True,0)


def transfer(folder,order,hw,policy,measure,tokenizer,stage=None):
    cases="moe_remap_cases.json" if stage=="confirm" else "moe_pages_cases.json"
    fresh=json.loads((Path(__file__).resolve().parent.parent / "cases" / cases).read_bytes())
    previous=stage=="retest"
    refs=moe_cuda.local_reference(EVIDENCE/"moe-pages-v1" if previous else folder,
                                  fresh,hw,measure and not previous,tokenizer)
    candidate=order[1]
    times={0:[],candidate:[]}
    groups={}
    for tag,k in zip(("forward","forward","reverse","reverse"),order,strict=True):
        rows=trial(folder,f"{tag}{k}",k,fresh,refs,hw,policy,measure,tokenizer,True)
        times[k].append(sum(r["interval_ns"] for r in rows))
        work=[(r["groups"],r["decode_hot"],r["split_hot"],r["uploads"],r["down_decode"]) for r in rows]
        if work!=groups.setdefault(k,work):
            raise ValueError("Transfer placement changed between passes")
    edge=EVIDENCE/"moe-split-v1"
    boundary=json.loads((edge/"boundary.json").read_bytes())
    prior=serving.read(edge/"check-local.jsonl")[1][:len(boundary)]
    failed=folder/"audit-failed.log.gz"
    failure=None
    if not measure and failed.exists():
        if (folder/"audit.jsonl").exists():
            raise ValueError("Conflicting audit records")
        failure=gzip.decompress(failed.read_bytes()).decode()
    else:
        trial(folder,"audit",candidate,boundary+fresh,prior+refs,hw,policy,measure,tokenizer,True)
    visible=2*sum(len(x["ids"])-x["eog"] for x in refs)
    for k,passes in times.items():
        print("transfer",k,passes,visible*1e9/sum(passes),"visible tok/s")
    selected=decision(candidate,times,failure)
    print("selected cold count",selected)
    return selected


def check_retest(hw,plan,frozen,failed):
    if not hw["runtime"].get(PAGES) or plan!=frozen or failed:
        raise ValueError("Expected frozen page placement and an intact audit")


def check_launch(saved,current,pages_digest):
    # The ordinary split server is not linked into the page executable.
    def runtime(hw):
        return {k:v for k,v in hw["runtime"].items() if k!="out/moe-split-server"}
    tune.compatible(dict(saved,runtime=runtime(saved)),
                    dict(current,runtime={**runtime(current),PAGES:pages_digest}),tune.MIN_GPU_MIB)


def launch(folder,prompt,cap):
    current=tune.hardware()
    digest=tune.digest(PAGES)
    for stage in ("retest","confirm"):
        part=folder/stage
        saved=json.loads((part/"device.json").read_bytes())
        check_launch(saved,current,digest)
        with contextlib.redirect_stdout(sys.stderr):
            if retest(part,stage,False,None)!=160:
                raise ValueError(f"Page placement did not pass {stage}")
    base=tune.Policy(**json.loads((EVIDENCE/"moe-offset-v1/tuned.json").read_bytes())["policy"])
    env=tune.environment(base,current)
    env["MOE_MAP"]=str(folder/"confirm/plan160.json")
    env["LD_LIBRARY_PATH"]="out/gtx-build/bin:out/local/gtx-toolkit/lib64"
    cmd=[PAGES,moe.model,"split","26","warm" if prompt is None else "ask",str(cap)]
    if prompt is None:
        os.execve(PAGES,cmd,env)
    subprocess.run(cmd,input=prompt,text=True,env=env,check=True)


def retest(folder,stage,measure,tokenizer):
    frozen=json.loads((EVIDENCE/"moe-pages-v1/plan160.json").read_bytes())
    if measure:
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB)
        hw["runtime"][PAGES]=tune.digest(PAGES)
        if tune.digest(moe.model)!=tune.CHECKPOINT:
            raise ValueError("Wrong checkpoint")
        folder.mkdir(parents=True)
        tune.write(folder/"device.json",hw)
        tune.write(folder/"plan160.json",frozen)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
    check_retest(hw,json.loads((folder/"plan160.json").read_bytes()),frozen,
                 (folder/"audit-failed.log.gz").exists())
    base=tune.Policy(**json.loads((EVIDENCE/"moe-offset-v1/tuned.json").read_bytes())["policy"])
    return transfer(folder,[0,160,160,0],hw,base,measure,tokenizer,stage)


def trace_boundary(folder,tokenizer):
    edge=EVIDENCE/"moe-split-v1"
    items=json.loads((edge/"boundary.json").read_bytes())
    refs=serving.read(edge/"check-local.jsonl")[1][:len(items)]
    h,rows=serving.read(folder/"trace-boundary.jsonl")
    if (h["target"]!=moe.model or h["placement"]!="local" or h["count"]!=26 or h["op_offload"]
            or h["trace"] or moe.changed(refs,rows)):
        raise ValueError("Expected unmodified local boundary answers")
    moe.summary(items,h,rows)
    if tokenizer:
        moe.verify_tokens(tokenizer,items,rows)
    lines=gzip.decompress((folder/"trace-boundary.log.gz").read_bytes()).decode().splitlines()
    moe_residency.attach(rows,lines,all_layers=True)
    launches=sum(s.startswith("MICRO_TOP ") and s.split()[2]=="0" for s in lines)
    print(launches,"launches,",sum(len(g) for r in rows for g in r["routes"]),"lists,",
          sum(len(g) for r in rows for g in r["routes"][:26]),"matching host copies")


def run(folder,measure,tokenizer,pages=False):
    with gzip.open(EVIDENCE/"moe-partition-v1/all.routes.jsonl.gz") as f:
        _,*train=map(json.loads,f)
    server=PAGES if pages else SERVER
    if measure:
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB)
        hw["runtime"][server]=tune.digest(server)
        if tune.digest(moe.model)!=tune.CHECKPOINT:
            raise ValueError("Wrong checkpoint")
        folder.mkdir(parents=True)
        tune.write(folder/"device.json",hw)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
    if server not in hw["runtime"]:
        raise ValueError("Wrong map server")
    for k in (80,160):
        path=folder/f"plan{k}.json"
        plan=moe_partition.plan(train,moe_split.frozen_profile(),k)
        if measure:
            tune.write(path,plan)
        if plan!=json.loads(path.read_bytes()):
            raise ValueError("Modified expert placement")
    base=tune.Policy(**json.loads((EVIDENCE/"moe-offset-v1/tuned.json").read_bytes())["policy"])
    dev=moe.requests()
    refs=serving.read(EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    times={0:[],80:[],160:[]}
    groups={}
    trial(folder,"verify",160,dev,refs,hw,base,measure,tokenizer,pages)
    for tag,order in (("a",times),("b",reversed(times))):
        for k in order:
            rows=trial(folder,f"{tag}{k}",k,dev,refs,hw,base,measure,tokenizer,pages)
            times[k].append(sum(r["interval_ns"] for r in rows))
            work=[(r["groups"],r["decode_hot"],r["split_hot"],r["uploads"],r["down_decode"]) for r in rows]
            if groups.setdefault(k,work)!=work:
                raise ValueError("Repeated request changed placement")
    for k,passes in times.items():
        visible=2*sum(len(x["ids"])-x["eog"] for x in refs)
        print(k,passes,visible*1e9/sum(passes),"visible tok/s")
    print("development choice",tune.choose(0,times,set()))
    if pages and (order:=transfer_order(times)):
        transfer(folder,order,hw,base,measure,tokenizer)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","check","trace","run"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--prompt",help="Single question instead of interactive mode")
    parser.add_argument("--cap",type=int,default=256)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--pages",action="store_true")
    group.add_argument("--stage",choices=("retest","confirm"))
    args=parser.parse_args()
    if args.action=="run":
        launch(args.folder,args.prompt,args.cap)
    elif args.action=="trace":
        trace_boundary(args.folder,args.verify)
    elif args.stage:
        retest(args.folder,args.stage,args.action=="measure",args.verify)
    else:
        run(args.folder,args.action=="measure",args.verify,args.pages)
