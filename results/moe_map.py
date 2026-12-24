"""Measure static, CPU-preferred CUDA pages for rarely accessed GPU experts."""
import argparse
import gzip
import json
import re
from pathlib import Path

import moe
import moe_cuda
import moe_down
import moe_partition
import moe_split
import moe_tune as tune
import serving

SERVER="out/moe-map-server"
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


def trial(folder,name,count,items,refs,hw,policy,measure,tokenizer):
    path=folder/f"{name}.jsonl"
    audit=name in ("verify","audit")
    if measure:
        env=tune.environment(policy,hw)
        env["LD_LIBRARY_PATH"]="out/gtx-build/bin:out/local/gtx-toolkit/lib64"
        if count:
            env["MOE_MAP"]=str(folder/f"plan{count}.json")
        if audit:
            env["MOE_AUDIT"]="1"
        moe.measure(path,"split",26,items,env,server=SERVER)
    h,rows,s=moe_down.session(path,items,policy.down,audit,False,tokenizer,policy.cpu_q3,
                             device=hw["gpu"],extra_pairs=count//16)
    log=path.with_suffix(".log")
    text=log.read_text() if log.exists() else gzip.decompress(path.with_suffix(".log.gz").read_bytes()).decode()
    validate_map(h,text,count)
    for ref,row in zip(refs,rows,strict=True):
        if "timeline" in row or not tune.validate(policy,hw,ref,row,audit):
            raise ValueError("Unexpected profile or greedy drift")
    print(name,count,s["visible"],s["wall_s"],s["tps"],h["gpu_free_ready"]/2**20,"MiB free",flush=True)
    return rows


def run(folder,measure,tokenizer):
    with gzip.open(EVIDENCE/"moe-partition-v1/all.routes.jsonl.gz") as f:
        _,*train=map(json.loads,f)
    if measure:
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB)
        hw["runtime"][SERVER]=tune.digest(SERVER)
        if tune.digest(moe.model)!=tune.CHECKPOINT:
            raise ValueError("Wrong checkpoint")
        folder.mkdir(parents=True)
        tune.write(folder/"device.json",hw)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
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
    trial(folder,"verify",160,dev,refs,hw,base,measure,tokenizer)
    for tag,order in (("a",times),("b",reversed(times))):
        for k in order:
            rows=trial(folder,f"{tag}{k}",k,dev,refs,hw,base,measure,tokenizer)
            times[k].append(sum(r["interval_ns"] for r in rows))
            work=[(r["groups"],r["decode_hot"],r["split_hot"],r["uploads"],r["down_decode"]) for r in rows]
            if groups.setdefault(k,work)!=work:
                raise ValueError("Repeated request changed placement")
    for k,passes in times.items():
        visible=2*sum(len(x["ids"])-x["eog"] for x in refs)
        print(k,passes,visible*1e9/sum(passes),"visible tok/s")
    print("development choice",tune.choose(0,times,set()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","check"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.verify)
