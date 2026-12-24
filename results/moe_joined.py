"""Compare whole-expert placement with the x16 elastic split policy."""
import argparse
import gzip
import json
import re
import resource
from dataclasses import replace
from pathlib import Path

import moe
import moe_cuda
import moe_down
import moe_partition
import moe_planes
import moe_split
import moe_tune as tune
import serving

EVIDENCE=moe_cuda.EVIDENCE
SERVERS=("out/moe-narrow-server","out/moe-joined-server")


def layout(h,text):
    records=[line for line in text.splitlines() if line.startswith("MICRO_JOINED ")]
    if len(records)!=1:
        raise ValueError("Missing whole-expert page layout")
    m=re.fullmatch(r"MICRO_JOINED 352 cold, (\d+) host bytes, (\d+) slots",records[0])
    if not m:
        raise ValueError("Invalid tail allocation")
    freed,slots=map(int,m.groups())
    pairs=26*2*768*896
    downs=2048*(3*528+23*432)
    if (freed%2097152 or freed>352*moe_partition.EXPERT or slots!=(18*pairs+6*downs+freed)//(pairs+downs)
            or slots<15 or slots!=h["joined_slots"] or h["split_slots"]!=12 or h["extra_down"]!=9
            or Path(h["map"]).name!="plan352.json"):
        raise ValueError("Inconsistent whole-expert budget")
    moe_planes.check_layout(h,1)
    return slots


def pairing(row):
    prompt,decode=row["down_prompt"],row["down_decode"]
    if (row["decode_hot"]!=2*decode["hot"] or row["split_hot"]!=2*(prompt["hot"]+decode["hot"])
            or row["predicted"]!=2*decode["predicted"] or row["early_hits"]!=2*prompt["predicted"]
            or row["uploads"]!=row["down_uploads"] or row["pair_changes"]!=row["down_changes"]
            or row["launches"]!=decode["launches"]):
        raise ValueError("Unpaired gate/up and down work")


def run(folder,measure,tokenizer):
    frozen=json.loads((EVIDENCE/"moe-bias-v1/tuned.json").read_bytes())
    policy=replace(tune.Policy(**frozen["policy"]),reuse=3)
    items=moe.requests()
    refs=serving.read(EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(items)]
    with gzip.open(EVIDENCE/"moe-partition-v1/all.routes.jsonl.gz") as f:
        _,*train=map(json.loads,f)
    plan=moe_partition.plan(train,moe_split.frozen_profile(),352)
    if measure:
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        if not tokenizer or tune.digest(moe.model)!=tune.CHECKPOINT:
            raise ValueError("Expected full parent and independent tokenizer")
        hw=tune.hardware()
        servers={server:tune.digest(server) for server in SERVERS}
        folder.mkdir()
        tune.write(folder/"plan352.json",plan)
        tune.write(folder/"device.json",hw)
        tune.write(folder/"servers.json",servers)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
        servers=json.loads((folder/"servers.json").read_bytes())
    if (plan!=json.loads((folder/"plan352.json").read_bytes()) or set(servers)!=set(SERVERS)
            or len(set(servers.values()))!=2):
        raise ValueError("Unexpected placement or binary manifest")
    tune.compatible(json.loads((EVIDENCE/"moe-planes-dev-v1/device.json").read_bytes()),hw,tune.MIN_GPU_MIB-3)
    times={0:[],1:[]}
    work={}
    for tag,k in (("audit",1),("a",0),("a",1),("b",1),("b",0)):
        path=folder/f"{tag}{k}.jsonl"
        audit=tag=="audit"
        if measure:
            server=SERVERS[k]
            if (int(Path("/sys/bus/pci/devices/0000:01:00.0/current_link_width").read_text())!=16
                    or tune.digest(server)!=servers[server]):
                raise ValueError("Unexpected PCIe width or server")
            tune.compatible(hw,tune.hardware(),tune.MIN_GPU_MIB-3)
            env=tune.environment(policy,hw)
            env["LD_LIBRARY_PATH"]="out/gtx-build/bin:out/local/gtx-toolkit/lib64:out/local/gtx-toolkit/deps/nvidia/cublas/lib"
            if k:
                env["MOE_MAP"]=str(folder/"plan352.json")
            else:
                env["MOE_ELASTIC"]="1"
            if audit:
                env["MOE_AUDIT"]="1"
            moe.measure(path,"split",26,items,env,server=server)
        h,rows,s=moe_down.session(path,items,policy.down,audit,False,tokenizer,policy.cpu_q3,
                                  device=hw["gpu"],elastic=1-k,extra_pairs=-2*k)
        log=path.with_suffix(".log")
        slots=0
        if k:
            text=log.read_text() if log.exists() else gzip.decompress(path.with_suffix(".log.gz").read_bytes()).decode()
            slots=layout(h,text)
        else:
            moe_planes.check_layout(h,0)
        for ref,row in zip(refs,rows,strict=True):
            if k:
                pairing(row)
            if "timeline" in row or not tune.validate(policy,hw,ref,row,audit,1-k,joined=slots):
                raise ValueError("Changed output or instrumentation")
        counts=[(r["groups"],r["split_hot"],r["down_decode"]["hot"],r["pair_changes"],r["down_changes"]) for r in rows]
        if counts!=work.setdefault(k,counts):
            raise ValueError("Nonrepeatable expert placement")
        print(path.name,s,"joined slots",slots,"free MiB",h["gpu_free_ready"]/2**20,flush=True)
        if not audit:
            times[k].append(h["wall_ns"])
    visible=2*sum(len(r["ids"])-r["eog"] for r in refs)
    print(times,visible,"visible per arm",{k:visible*1e9/sum(v) for k,v in times.items()})
    print("Development selection",tune.choose(0,times,set()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","measure"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.verify)
