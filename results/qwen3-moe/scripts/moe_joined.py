"""Compare whole-expert placement with the x16 elastic split policy."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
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
import quality
import serving

EVIDENCE=moe_cuda.EVIDENCE
SERVERS=("out/moe-narrow-server","out/moe-joined-server")


def answers(rows):
    totals={"bakery":71,"garden":294}
    objects={"classes":{"Pottery":7,"Dance":6,"Choir":0},"rainfall":{"Monday":10,"Tuesday":0,"Wednesday":12}}
    tests={"interleave":"""def check(fn):
    for a,b,want in [([],[],[]),([],[1],[1]),([1],[],[1]),([1,2],['x'],[1,'x',2]),
                     ([None],[[],3],[None,[],3]),([1,2],[3,4],[1,3,2,4])]:
        x,y=a[:],b[:]
        result=fn(x,y)
        assert result==want and result is not x and result is not y and x==a and y==b
""","prefixes":"""def check(fn):
    for xs,want in [([],[]),([1],[1]),([2,-3,4,0],[2,-1,3,3]),([0.5,1.5],[0.5,2])]:
        x=xs[:]
        assert fn(x)==want and x==xs
"""}
    checks={}
    for row in rows:
        task,text=row["task"],row["text"].strip()
        if task in totals:
            values=re.findall(r"[-+]?\d+(?:\.\d+)?",text)
            checks[task]=values[-1:]==[str(totals[task])]
        elif task in objects:
            try:
                obj=json.loads(text)
                checks[task]=obj==objects[task] and all(type(v) is int for v in obj.values())
            except json.JSONDecodeError:
                checks[task]=False
        elif task in tests:
            case={"prompt":"","entry_point":task,"test":tests[task]}
            checks[task]=quality.execute(case,quality.extract(text))=="pass"
    return checks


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


def layout(h,text,cold=352):
    records=[line for line in text.splitlines() if line.startswith("MICRO_JOINED ")]
    if len(records)!=1:
        raise ValueError("Missing whole-expert page layout")
    m=re.fullmatch(rf"MICRO_JOINED {cold} cold, (\d+) host bytes, (\d+) slots",records[0])
    if not m:
        raise ValueError("Invalid tail allocation")
    freed,slots=map(int,m.groups())
    pairs=26*2*768*896
    downs=2048*(3*528+23*432)
    if (freed%2097152 or freed>cold*moe_partition.EXPERT or slots!=(18*pairs+6*downs+freed)//(pairs+downs)
            or cold==368 and (slots!=25 or freed<692<<20)
            or slots<15 or slots!=h["joined_slots"] or h["split_slots"]!=12 or h["extra_down"]!=9
            or Path(h["map"]).name!=f"plan{cold}.json"):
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


def check_wave(row,limit):
    n=row["uploads"]
    if (not 0<=n<=26*limit or n>limit*row["down_prompt"]["launches"]
            or row["down_uploads"]!=n or row["early_hits"]<6*n):
        raise ValueError("Invalid prompt wave coverage")


def frozen(previous,servers):
    if previous!=servers:
        raise ValueError("Transfer server changed after development")


def with_edges(items,refs):
    edge=EVIDENCE/"moe-split-v1"
    cases=json.loads((edge/"boundary.json").read_bytes())
    prior=serving.read(edge/"check-local.jsonl")[1][:len(cases)]
    return cases+items,prior+refs


def run(folder,measure,tokenizer,transfer=False,wave=False):
    targets=(SERVERS[1],"out/moe-wave-server") if wave else SERVERS
    if transfer:
        if run(folder,False,tokenizer,wave=wave)!=1:
            raise ValueError("Development did not qualify joined placement")
        folder=folder/"transfer"
    saved=json.loads((EVIDENCE/"moe-bias-v1/tuned.json").read_bytes())
    policy=replace(tune.Policy(**saved["policy"]),reuse=3)
    with gzip.open(EVIDENCE/"moe-partition-v1/all.routes.jsonl.gz") as f:
        _,*train=map(json.loads,f)
    # Both wave arms relocate 16 additional tail experts. Keep 25 slots
    # and require at least 24 MiB more headroom than the 668 MiB plan.
    cold=368 if wave else 352
    budget=tune.MIN_GPU_MIB-3-(24 if wave else 0)
    plan=moe_partition.plan(train,moe_split.frozen_profile(),cold)
    map_path=folder/f"plan{cold}.json"
    if measure:
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        if not tokenizer or tune.digest(moe.model)!=tune.CHECKPOINT:
            raise ValueError("Expected full parent and independent tokenizer")
        hw=tune.hardware()
        servers={server:tune.digest(server) for server in targets}
        folder.mkdir()
        tune.write(map_path,plan)
        tune.write(folder/"device.json",hw)
        tune.write(folder/"servers.json",servers)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
        servers=json.loads((folder/"servers.json").read_bytes())
    if (plan!=json.loads(map_path.read_bytes()) or set(servers)!=set(targets)
            or len(set(servers.values()))!=2):
        raise ValueError("Unexpected placement or binary manifest")
    tune.compatible(json.loads((EVIDENCE/"moe-planes-dev-v1/device.json").read_bytes()),hw,budget)
    if transfer:
        frozen(json.loads((folder.parent/"servers.json").read_bytes()),servers)
        cases="moe_wave_cases.json" if wave else "moe_joined_cases.json"
        items=json.loads((Path(__file__).resolve().parent.parent / "cases" / cases).read_bytes())
        if measure:
            tune.write(folder/"local.json",{"out/moe-local-server":tune.digest("out/moe-local-server")})
        refs=moe_cuda.local_reference(folder,items,hw,measure,tokenizer)
        if tokenizer:
            print("Reference answer checks",answers(refs))
    else:
        items=moe.requests()
        refs=serving.read(EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(items)]
    times={0:[],1:[]}
    work={}
    for tag,k in (("audit",1),("a",0),("a",1),("b",1),("b",0)):
        path=folder/f"{tag}{k}.jsonl"
        audit=tag=="audit"
        batch,expected=with_edges(items,refs) if audit and transfer else (items,refs)
        server=targets[k]
        joined=server!=SERVERS[0]
        elastic=int(not joined)
        if measure:
            if (int(Path("/sys/bus/pci/devices/0000:01:00.0/current_link_width").read_text())!=16
                    or tune.digest(server)!=servers[server]):
                raise ValueError("Unexpected PCIe width or server")
            tune.compatible(hw,tune.hardware(),budget)
            env=tune.environment(policy,hw)
            env["LD_LIBRARY_PATH"]="out/gtx-build/bin:out/local/gtx-toolkit/lib64:out/local/gtx-toolkit/deps/nvidia/cublas/lib"
            if joined:
                env["MOE_MAP"]=str(map_path)
            else:
                env["MOE_ELASTIC"]="1"
            if audit:
                env["MOE_AUDIT"]="1"
            moe.measure(path,"split",26,batch,env,server=server)
        h,rows,s=moe_down.session(path,batch,policy.down,audit,False,tokenizer,policy.cpu_q3,
                                  device=hw["gpu"],elastic=elastic,extra_pairs=-2 if joined else 0)
        log=path.with_suffix(".log")
        slots=0
        if joined:
            text=log.read_text() if log.exists() else gzip.decompress(path.with_suffix(".log.gz").read_bytes()).decode()
            slots=layout(h,text,cold)
            if h.get("wave_limit",3)!=(9 if wave and k else 3):
                raise ValueError("Wrong prompt admission policy")
        else:
            moe_planes.check_layout(h,0)
        for ref,row in zip(expected,rows,strict=True):
            if joined:
                pairing(row)
                check_wave(row,h.get("wave_limit",3))
            if "timeline" in row or not tune.validate(policy,hw,ref,row,audit,elastic,joined=slots):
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
    parser.add_argument("--wave",action="store_true",help="compare joined with asynchronous prompt admissions")
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.verify,args.transfer,args.wave)
