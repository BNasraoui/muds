"""Compare whole-expert placement with the x16 elastic split policy."""
import argparse
import gzip
import json
import re
import resource
from collections import Counter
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


def prompt_cost(groups,profile,limit):
    counts=Counter(i for group in groups for i in group)
    cold=counts.keys()-set(profile[:12])
    admitted=sorted((i for i in cold if counts[i]>=3),key=lambda i:(-counts[i],i))[:limit]
    cold.difference_update(admitted)
    return sum(counts[i] for i in cold),len(cold),len(admitted)


def prompt_screen():
    with gzip.open(EVIDENCE/"moe-partition-v1/all.routes.jsonl.gz") as f:
        _,*rows=map(json.loads,f)
    fixed=moe_split.frozen_profile()
    print("Admit up to, CPU expert jobs, distinct CPU MB, uploaded MB, link ms per prompt")
    for limit in (0,3,6,9,13):
        jobs=reads=uploads=0
        for row in rows:
            if not 8<=row["input"]<=128:
                raise ValueError("Expected one intercepted prompt chunk")
            for l,profile in enumerate(fixed):
                work,unique,placed=prompt_cost(row["routes"][l][:row["input"]],profile,limit)
                size=moe_partition.EXPERT+(2048*96 if l<3 else 0)
                jobs+=work
                reads+=size*unique
                uploads+=(size+2*768*16)*placed
        print(limit,*(round(v/len(rows),2) for v in (jobs,reads/1e6,uploads/1e6,uploads/12.909e6)))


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


def frozen(previous,servers):
    if previous!=servers:
        raise ValueError("Transfer server changed after development")


def with_edges(items,refs):
    edge=EVIDENCE/"moe-split-v1"
    cases=json.loads((edge/"boundary.json").read_bytes())
    prior=serving.read(edge/"check-local.jsonl")[1][:len(cases)]
    return cases+items,prior+refs


def run(folder,measure,tokenizer,transfer=False):
    if transfer:
        if run(folder,False,tokenizer)!=1:
            raise ValueError("Development did not qualify joined placement")
        folder=folder/"transfer"
    saved=json.loads((EVIDENCE/"moe-bias-v1/tuned.json").read_bytes())
    policy=replace(tune.Policy(**saved["policy"]),reuse=3)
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
    if transfer:
        frozen(json.loads((folder.parent/"servers.json").read_bytes()),servers)
        items=json.loads(Path(__file__).with_name("moe_joined_cases.json").read_bytes())
        if measure:
            tune.write(folder/"local.json",{"out/moe-local-server":tune.digest("out/moe-local-server")})
        refs=moe_cuda.local_reference(folder,items,hw,measure,tokenizer)
    else:
        items=moe.requests()
        refs=serving.read(EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(items)]
    times={0:[],1:[]}
    work={}
    for tag,k in (("audit",1),("a",0),("a",1),("b",1),("b",0)):
        path=folder/f"{tag}{k}.jsonl"
        audit=tag=="audit"
        batch,expected=with_edges(items,refs) if audit and transfer else (items,refs)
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
            moe.measure(path,"split",26,batch,env,server=server)
        h,rows,s=moe_down.session(path,batch,policy.down,audit,False,tokenizer,policy.cpu_q3,
                                  device=hw["gpu"],elastic=1-k,extra_pairs=-2*k)
        log=path.with_suffix(".log")
        slots=0
        if k:
            text=log.read_text() if log.exists() else gzip.decompress(path.with_suffix(".log.gz").read_bytes()).decode()
            slots=layout(h,text)
        else:
            moe_planes.check_layout(h,0)
        for ref,row in zip(expected,rows,strict=True):
            if k:
                pairing(row)
            if "timeline" in row or not tune.validate(policy,hw,ref,row,audit,1-k,joined=slots):
                raise ValueError("Changed output or instrumentation")
        counts=[(r["groups"],r["split_hot"],r["down_decode"]["hot"],r["pair_changes"],r["down_changes"])
                for r in rows[-len(items):]]
        if counts!=work.setdefault(k,counts):
            raise ValueError("Nonrepeatable expert placement")
        print(path.name,s,"joined slots",slots,"free MiB",h["gpu_free_ready"]/2**20,flush=True)
        if not audit:
            times[k].append(h["wall_ns"])
    visible=2*sum(len(r["ids"])-r["eog"] for r in refs)
    print(times,visible,"visible per arm",{k:visible*1e9/sum(v) for k,v in times.items()})
    selected=tune.promote(1,times,set(),True,0) if transfer else tune.choose(0,times,set())
    print("Transfer selection" if transfer else "Development selection",selected)
    return selected


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","measure"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--transfer",action="store_true",help="require development win before using fresh prompts")
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.verify,args.transfer)
