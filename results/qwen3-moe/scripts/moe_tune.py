"""Bounded, output-gated hill climb for the split Qwen3-30B-A3B client."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import moe
import moe_cpu
import moe_dispatch
import moe_down
import moe_split
import serving


@dataclass(frozen=True)
class Policy:
    threads:int=4
    pin:bool=False
    tile:int=16
    balance:int=0
    cpu_q3:int=4
    minimum:int=1
    down:str="overlap"
    gpu_greedy:bool=False
    gate:int=0
    tail:int=0
    reuse:int=0
    dense:int=0
    cpu_q4:int=0
    merge:int=0
    bridge:int=0
    cta:int=0

    def request(self,device):
        settings=asdict(self)
        settings.pop("pin")
        cores=device["order"][:self.threads] if self.pin else []
        return dict(settings,cores=",".join(map(str,cores)))


BASE=Policy()
CASES=(Path(__file__).resolve().parent.parent / "cases" / "moe_tune_cases.json")
CHECKPOINT="e145c9d2f5d11c9583eb099aa75100b7ab943e77d5240c9a2cd936f81c89ef43"
# Measured from before CUDA context creation on the reference host.
MIN_GPU_MIB=7843


def cpu_order(topology,allowed):
    groups={}
    for cpu,core,socket in topology:
        if cpu in allowed:
            groups.setdefault((socket,core),[]).append(cpu)
    if not groups:
        raise ValueError("No CPUs available")
    order=[ids[i] for i in range(max(map(len,groups.values()))) for ids in groups.values() if i<len(ids)]
    return order,len(groups)


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def hardware():
    topology=subprocess.check_output(["lscpu","-p=cpu,core,socket"],text=True)
    order,physical=cpu_order([list(map(int,s.split(","))) for s in topology.splitlines()
                              if not s.startswith("#")],os.sched_getaffinity(0))
    cpu=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name"))
    mem={s.split(":")[0]:int(s.split()[1])//1024 for s in Path("/proc/meminfo").read_text().splitlines()
         if s.startswith(("MemTotal:","MemAvailable:"))}
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                                 "--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(gpu)!=1:
        raise ValueError("Expected one NVIDIA device")
    name,total,free,driver,arch=map(str.strip,gpu[0].split(","))
    paths=["ask-moe","out/moe-split-server","out/moe-profile.json"]+[
        f"out/gtx-build/bin/lib{lib}.so" for lib in ("llama","ggml","ggml-base","ggml-cpu","ggml-cuda")]
    stat=Path(moe.model).stat()
    return {"cpu":cpu,"order":order,"physical":physical,"ram_mib":mem["MemTotal"],
            "available_mib":mem["MemAvailable"],"gpu":name,"vram_mib":int(total),"free_mib":int(free),
            "driver":driver,"arch":arch,"runtime":{p:digest(p) for p in paths},
            "model":moe.model,"size":stat.st_size,"mtime":stat.st_mtime_ns}


def compatible(saved,current,weight_mib):
    if (saved.keys()!=current.keys() or
            any(current[k]!=v for k,v in saved.items() if k not in ("free_mib","available_mib"))):
        raise ValueError("Hardware, CPU affinity, checkpoint or runtime changed; retune")
    if current["free_mib"]<weight_mib+64 or current["available_mib"]<9216:
        raise ValueError("Insufficient free GPU or host memory for split overlap")


def valid_cta(p):
    return (type(p.cta) is int and p.cta in range(7) and (p.cta<5 or p.tail==2) and (not p.cta or p.dense>0)
            and (p.cta<2 or p.gate==2) and (p.cta<3 or p.dense==1))


def neighbors(p,logical,physical):
    counts=sorted({3,4,physical,logical,8})
    teams=[replace(p,threads=n,pin=pin) for n in counts if 2<=n<=min(logical,8)
           for pin in (False,True) if not pin or n in (physical,logical,4)]
    work=[replace(p,tile=t) for t in (8,16,32)]+[replace(p,balance=i) for i in (0,1,2)]
    placement=[replace(p,cpu_q3=k) for k in (3,4,5)]+[replace(p,minimum=m) for m in (1,2)]
    placement.extend(replace(p,down=d) for d in ("overlap","both","fixed","tiles"))
    placement.append(replace(p,gpu_greedy=not p.gpu_greedy))
    placement.extend(replace(p,gate=k) for k in (0,1,2))
    placement.extend(replace(p,tail=k) for k in (0,1,2))
    placement.extend(replace(p,dense=k) for k in range(4))
    placement.extend(replace(p,cpu_q4=k) for k in (0,1,2,4))
    placement.extend(replace(p,merge=k) for k in range(3))
    placement.extend(replace(p,bridge=k) for k in range(p.merge+1))
    placement.extend(replace(p,cta=k) for k in range(5))
    if p.down=="overlap" and p.gpu_greedy:
        placement.extend(replace(p,reuse=k) for k in range(4))
    return list(dict.fromkeys(q for q in teams+work+placement if q.bridge<=q.merge and
                              valid_cta(q) and
                              (not q.reuse or q.down=="overlap" and q.gpu_greedy)))


def choose(current,times,bad):
    if current in bad:
        raise ValueError("Incumbent changed output")
    best=min((p for p in times if p not in bad),key=lambda p:sum(times[p]))
    return best if sum(times[best])<.99*sum(times[current]) else current


def promote(candidate,times,bad,audited,control=BASE):
    if control in bad:
        raise ValueError("Control changed output")
    if (audited and candidate not in bad and len(times[candidate])==2
            and all(a<b for a,b in zip(times[candidate],times[control],strict=True))
            and choose(control,times,bad)==candidate):
        return candidate
    return control


def gate_coverage(policy,row,audit):
    for field,width in (("gate",768),("tail",2048)):
        mode=getattr(policy,field)
        launches=22*(len(row["ids"])-1) if mode else 0
        if (row.get(field,0)!=mode or row.get(field+"_launches",0)!=launches
                or row.get(field+"_checked",0)!=(launches*8*width if audit else 0)):
            raise ValueError(f"Incomplete or unexpected GPU expert {field} work")


def greedy_coverage(policy,row,audit):
    reductions=len(row["ids"]) if policy.gpu_greedy else 0
    if (row.get("gpu_greedy",False) is not policy.gpu_greedy or row.get("reductions",0)!=reductions
            or row.get("greedy_checked",0)!=(reductions if audit else 0)):
        raise ValueError("Incomplete or unexpected GPU greedy work")


def reuse_coverage(policy,row,elastic=0,joined=0):
    early=row.get("early_hits",0)
    pairs=row.get("pair_changes",0)
    downs=row.get("down_changes",0)
    steps=len(row["ids"])-1
    if joined:
        invalid=elastic or not 15<=joined<=128 or policy.reuse!=3 or pairs!=downs or pairs>12*steps
    elif elastic:
        invalid=elastic not in (1,2,3) or policy.reuse!=3 or pairs>8*steps or downs>5*steps
    else:
        invalid=(pairs+downs>(8*steps if policy.reuse&2 else 0)
                 or pairs>steps*row["uploads"] or downs>steps*row["down_uploads"])
    if row.get("reuse",0)!=policy.reuse or min(early,pairs,downs)<0 or early%2 or invalid:
        raise ValueError("Unexpected request-local replacements")
    uploads=row["uploads"] if policy.reuse&1 else 0
    if not 6*uploads<=early<=min(2*row["input"]*uploads,row["split_hot"]-row["decode_hot"]):
        raise ValueError("Incorrect prompt-local GPU work")


def cta_coverage(policy,row,audit=False):
    mode=policy.cta
    steps=len(row["ids"])-1
    shared=96*steps if mode==6 else 0
    if (not valid_cta(policy) or row.get("cta",0)!=mode
            or row.get("cta_launches",0)!=steps*(0,96,118,166,167,189,167)[mode]
            or row.get("qkv_reused",0)!=shared
            or row.get("qkv_checked",0)!=(shared*64*36 if audit else 0)):
        raise ValueError("Unexpected shared-input projection work")


def dense_coverage(policy,row,audit):
    steps=len(row["ids"])-1
    # All queries and keys are Q3_K. Two of the 48 value matrices
    # use Q5_K, so their launches stay on the stock backend.
    qk=48*(4096+512)
    attention=qk+46*512+48*2048
    width=(0,qk,attention,attention+151936)[policy.dense]
    launches=(0,96,190,191)[policy.dense]
    if policy.cta>=3:
        width+=48*2048+(151936 if policy.cta>=4 else 0)
        launches+=48+int(policy.cta>=4)
    if (row.get("dense",0)!=policy.dense
            or row.get("dense_launches",0)!=steps*launches
            or row.get("dense_checked",0)!=(steps*width if audit else 0)):
        raise ValueError("Incomplete or unexpected dense projection work")


def q4_coverage(policy,row,extra_down=0):
    mode=policy.cpu_q4
    a,b,c=row.get("q4_prompt",[0,0,0])
    triples=row.get("q4_triples",0)
    single=row.get("q4_decode",0)
    if (row.get("cpu_q4",0)!=mode or min(a,b,c,single,triples)<0 or b%2 or c%4
            or triples%3 or mode!=5 and triples
            or mode<4 and c or mode<2 and b or not mode and (a or single)):
        raise ValueError("Unexpected CPU down grouping")
    if not mode:
        return
    for name,done in (("down_prompt",a+b+c+triples),("down_decode",single)):
        d=row[name]
        tokens=d["total"]//208
        q5=d["total"]-d["hot"]-done
        minimum=max(0,2-extra_down)*tokens
        if not (3*minimum<=q5<=24*tokens and 23*minimum<=done<=184*tokens):
            raise ValueError("Unexpected Q4 or Q5 CPU down coverage")


def merge_coverage(policy,row,audit):
    n=len(row["ids"])-1
    if policy.merge==2:
        n+=row["input"]
    expected=26*n if policy.merge else 0
    if (row.get("merge",0)!=policy.merge or row.get("merged",0)!=expected or
            row.get("merge_checked",0)!=(2048*expected if audit else 0)):
        raise ValueError("Incomplete router-ordered CPU merge")


def bridge_coverage(policy,row,audit):
    n=len(row["ids"])-1+(row["input"] if policy.bridge==2 else 0)
    expected=26*n if policy.bridge else 0
    if (policy.bridge>policy.merge or row.get("bridge",0)!=policy.bridge or row.get("bridged",0)!=expected
            or row.get("bridge_checked",0)!=(4112*expected if audit else 0)):
        raise ValueError("Incomplete pinned handoff")


def validate(policy,device,ref,row,audit=False,elastic=0,extra_down=0,joined=0):
    if joined:
        extra_down=9
    expected=policy.request(device)
    expected.pop("gpu_greedy")
    expected.pop("gate")
    expected.pop("tail")
    expected.pop("reuse")
    expected.pop("dense")
    expected.pop("cpu_q4")
    expected.pop("merge")
    expected.pop("bridge")
    expected.pop("cta")
    cta_coverage(policy,row,audit)
    bridge_coverage(policy,row,audit)
    merge_coverage(policy,row,audit)
    q4_coverage(policy,row,extra_down)
    dense_coverage(policy,row,audit)
    reuse_coverage(policy,row,elastic,joined)
    gate_coverage(policy,row,audit)
    greedy_coverage(policy,row,audit)
    if any(row[k]!=v for k,v in expected.items()) or "draft" in row:
        raise ValueError("Unexpected execution policy")
    if row["workers"]!=(policy.threads if len(row["ids"])>1 else 0) or row["prompt_workers"]!=policy.threads:
        raise ValueError("Backend worker count mismatch")
    moe_dispatch.coverage(row,policy.minimum,True,audit,elastic,joined)
    moe_down.coverage(row,policy.down,audit,elastic,extra_down,joined)
    moe_cpu.coverage(row,policy.cpu_q3,audit)
    return not moe.changed([ref],[row])


def block(rows,start,policies,device,items,refs,audit=False):
    times={}
    bad=set()
    for i,p in enumerate(policies):
        offset=start+i*len(items)
        group=rows[offset:offset+len(items)]
        for ref,row in zip(refs,group,strict=True):
            if not validate(p,device,ref,row,audit):
                bad.add(p)
        times.setdefault(p,[]).append(sum(r["interval_ns"] for r in group))
    return times,bad


def search(rows,device,dev,refs,decision):
    # Only development responses enter this generator.
    current=BASE
    start=0
    subset=[1,2,4]
    items=[dev[i] for i in subset]
    targets=[refs[i] for i in subset]
    groups=[("threads","pin"),("tile","balance"),("cpu_q3","minimum","down")]
    # Replay the original three-stage search for pre-reduction evidence.
    if not rows or "gpu_greedy" in rows[0]:
        groups.append(("gpu_greedy",))
    if not rows or "gate" in rows[0]:
        groups.append(("gate",))
    if not rows or "tail" in rows[0]:
        groups.append(("tail",))
    if not rows or "reuse" in rows[0]:
        groups.append(("reuse",))
    if not rows or "dense" in rows[0]:
        groups.append(("dense",))
    if not rows or "cpu_q4" in rows[0]:
        groups.append(("cpu_q4",))
    if not rows or "merge" in rows[0]:
        groups.append(("merge",))
    if not rows or "bridge" in rows[0]:
        groups.append(("bridge",))
    if not rows or "cta" in rows[0]:
        groups.append(("cta",))
    for fields in groups:
        options=neighbors(current,len(device["order"]),device["physical"])
        if rows and "offset_jobs" not in rows[0]:
            options=[p for p in options if p.cpu_q3!=5]
        forward=[current]+[p for p in options if any(getattr(p,k)!=getattr(current,k) for k in fields)]
        if fields==("cta",) and len(forward)==1:
            continue
        order=forward+forward[::-1]
        for p in order:
            for item in items:
                yield dict(item,**p.request(device))
        times,bad=block(rows,start,order,device,items,targets)
        current=choose(current,times,bad)
        print("step",fields,[(round(sum(t)/1e9,3),p in bad) for p,t in times.items()],"selected",current,flush=True)
        start+=len(order)*len(items)
    decision.append(current)


def environment(policy,device):
    env={k:v for k,v in os.environ.items() if not k.startswith(("MOE_","OMP_","GOMP_","GGML_"))
         and k not in ("LLAMA_BUILD","CUDA_HOME")}
    settings=policy.request(device)
    return dict(env,MOE_PLACEMENT="split",MOE_COUNT="26",MOE_DISPATCH=str(policy.minimum),
                MOE_DOWN=policy.down,MOE_CPU_Q3=str(policy.cpu_q3),MOE_PREFETCH="1",
                MOE_GREEDY=str(int(policy.gpu_greedy)),
                MOE_THREADS=str(policy.threads),MOE_TILE=str(policy.tile),MOE_CORES=settings["cores"],
                **({"MOE_GATE":str(policy.gate)} if policy.gate else {}),
                **({"MOE_TAIL":str(policy.tail)} if policy.tail else {}),
                **({"MOE_REUSE":str(policy.reuse)} if policy.reuse else {}),
                **({"MOE_DENSE":str(policy.dense)} if policy.dense else {}),
                **({"MOE_CPU_Q4":str(policy.cpu_q4)} if policy.cpu_q4 else {}),
                **({"MOE_MERGE":str(policy.merge)} if policy.merge else {}),
                **({"MOE_BRIDGE":str(policy.bridge)} if policy.bridge else {}),
                **({"MOE_CTA":str(policy.cta)} if policy.cta else {}),
                **({"MOE_BALANCE":str(policy.balance)} if policy.balance else {}))


def phase(path,items,device,measure,tokenizer,audit=False):
    if measure:
        env=environment(BASE,device)
        if audit:
            env["MOE_AUDIT"]="1"
        moe.measure(path,"split",26,items,env)
    return moe_down.session(path,items,"overlap",audit,False,tokenizer,4,device=device["gpu"])


def climb(folder,dev,refs,device,measure,tokenizer):
    path=folder/"search.jsonl"
    if measure:
        if json.loads(Path("out/moe-profile.json").read_bytes())!=moe_split.frozen_profile():
            raise ValueError("Unexpected expert profile")
        moe.measure(path,"split",26,lambda rows:search(rows,device,dev,refs,[]),environment(BASE,device))
    _,rows=serving.read(path)
    selected=[]
    requests=list(search(rows,device,dev,refs,selected))
    _,_,summary=phase(path,requests,device,False,tokenizer)
    print("search session",summary)
    return selected[0]


def profile(folder,dev,refs,device,measure,tokenizer):
    requests=[dict(item,timeline=True) for item in dev]
    h,rows,_=phase(folder/"profile.jsonl",requests,device,measure,tokenizer)
    keys=("start","gaps","expert","tail","sample")
    for ref,row in zip(refs,rows,strict=True):
        t=row["timeline"]
        if (not validate(BASE,device,ref,row) or t["graphs"]!=26*(len(row["ids"])-1)
                or not 0<=sum(t[k] for k in keys)<=row["decode_ns"]):
            raise ValueError("Invalid timeline or changed output")
    steps=sum(len(r["ids"])-1 for r in rows)
    print("profile ms/step",{k:sum(r["timeline"][k] for r in rows)/steps/1e6 for k in keys})
    return (h["gpu_free_before"]-h["gpu_free_ready"]+2**20-1)//2**20


def trial(folder,name,order,items,refs,device,measure,tokenizer):
    requests=[dict(item,**p.request(device)) for p in order for item in items]
    audit=name=="audit"
    _,rows,summary=phase(folder/(name+".jsonl"),requests,device,measure,tokenizer,audit)
    times,bad=block(rows,0,order,device,items,refs,audit)
    if audit:
        print("audit",sum(r["split_checked"]+r["down_prompt"]["checked"]+
                          r["down_decode"]["checked"] for r in rows),"values",len(rows),"requests")
    else:
        print(name,"session",summary)
        for p,passes in times.items():
            group=[r for i,r in enumerate(rows) if order[i//len(items)]==p]
            visible=sum(len(r["ids"])-r["eog"] for r in group)
            print(p,passes,"CHANGED" if p in bad else "matched",visible,"visible",
                  visible*1e9/sum(passes),"tok/s",flush=True)
    return times,bad


def evaluate(folder,device,measure,tokenizer):
    dev=moe.requests()
    fresh=json.loads(CASES.read_bytes())
    items=dev+fresh
    ref_path=folder/"reference.jsonl"
    if measure:
        moe.measure(ref_path,"local",26,items,environment(BASE,device))
    h,refs=serving.read(ref_path)
    if (h["target"]!=moe.model or h["device"]!=device["gpu"] or h["placement"]!="local"
            or h["count"]!=26 or h["threads"]!=4 or h["op_offload"] or h["trace"] or h["context"]!=2048
            or h["parameters"]!=30532122624 or h.get("audit") or h.get("split_slots")):
        raise ValueError("Expected fresh local greedy reference")
    moe.summary(items,h,refs)
    if tokenizer:
        moe.verify_tokens(tokenizer,items,refs)
    dev_refs,held_refs=refs[:len(dev)],refs[len(dev):]
    footprint=profile(folder,dev,dev_refs,device,measure,tokenizer)
    compatible(device,device,max(MIN_GPU_MIB,footprint))
    candidate=climb(folder,dev,dev_refs,device,measure,tokenizer)
    print("frozen challenger",candidate,flush=True)
    order=[BASE,candidate,candidate,BASE] if candidate!=BASE else [BASE,BASE]
    times,bad=trial(folder,"transfer",order,fresh,held_refs,device,measure,tokenizer)
    # Audit the provisional winner before it is eligible for deployment.
    provisional=promote(candidate,times,bad,True)
    base=moe_split.root/"evidence/moe-split-v1"
    boundary=json.loads((base/"boundary.json").read_bytes())
    boundary_refs=serving.read(base/"check-local.jsonl")[1][:len(boundary)]
    _,failed=trial(folder,"audit",[provisional],boundary+fresh,boundary_refs+held_refs,device,measure,tokenizer)
    if failed:
        raise ValueError("Audit changed a response; no configuration saved")
    selected=promote(candidate,times,bad,not failed)
    return {"hardware":device,"checkpoint":CHECKPOINT,"footprint_mib":footprint,
            "policy":asdict(selected),"challenger":asdict(candidate),
            "gain":sum(times[BASE])/sum(times[selected])-1}


def write(path,data):
    with path.open("x") as f:
        print(json.dumps(data,indent=2),file=f)


def launch(folder,prompt,cap):
    config=json.loads((folder/"tuned.json").read_bytes())
    device=hardware()
    if config["checkpoint"]!=CHECKPOINT:
        raise ValueError("Wrong checkpoint")
    compatible(config["hardware"],device,max(MIN_GPU_MIB,config["footprint_mib"]))
    p=Policy(**config["policy"])
    if (type(p.pin) is not bool or type(p.gpu_greedy) is not bool
            or type(p.gate) is not int or p.gate not in (0,1,2)
            or type(p.tail) is not int or p.tail not in (0,1,2)
            or type(p.reuse) is not int or p.reuse not in range(4)
            or type(p.dense) is not int or p.dense not in range(4)
            or type(p.cpu_q4) is not int or p.cpu_q4 not in (0,1,2,4,5)
            or type(p.merge) is not int or p.merge not in (0,1,2)
            or type(p.bridge) is not int or not 0<=p.bridge<=p.merge
            or not valid_cta(p)
            or p.reuse and (not p.gpu_greedy or p.down!="overlap")
            or p.threads not in range(1,min(8,len(device["order"]))+1)
            or p.balance not in (0,1,2) or p.minimum not in (1,2) or p.cpu_q3 not in range(3,10)
            or p.tile not in (8,16,32) or p.down not in ("overlap","both","fixed","tiles")):
        raise ValueError("Invalid tuning policy")
    print("Using",p,flush=True,file=sys.stderr)
    os.execve("./ask-moe",["./ask-moe",prompt or "--warm",str(cap)],environment(p,device))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","check","run"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path,metavar="TOKENIZER")
    parser.add_argument("--prompt",help="Single prompt instead of interactive mode")
    parser.add_argument("--cap",type=int,default=256)
    args=parser.parse_args()
    folder=args.folder
    if args.action=="run":
        launch(folder,args.prompt,args.cap)
        return
    measure=args.action=="measure"
    if measure:
        device=hardware()
        compatible(device,device,MIN_GPU_MIB)
        if len(device["order"])<4:
            raise ValueError("Need four CPUs for the reference")
        if digest(moe.model)!=CHECKPOINT:
            raise ValueError("Unexpected checkpoint")
        folder.mkdir(parents=True)
        write(folder/"hardware.json",device)
    else:
        device=json.loads((folder/"hardware.json").read_bytes())
    config=evaluate(folder,device,measure,args.verify)
    if measure:
        write(folder/"tuned.json",config)
    else:
        saved=json.loads((folder/"tuned.json").read_bytes())
        for k in ("policy","challenger"):
            saved[k].setdefault("gpu_greedy",False)
            saved[k].setdefault("gate",0)
            saved[k].setdefault("tail",0)
            saved[k].setdefault("reuse",0)
            saved[k].setdefault("dense",0)
            saved[k].setdefault("cpu_q4",0)
            saved[k].setdefault("merge",0)
            saved[k].setdefault("bridge",0)
            saved[k].setdefault("cta",0)
        if config!=saved:
            raise ValueError("Replayed policy differs from saved recommendation")
    print("recommended",config["policy"],"gain",config["gain"])


if __name__=="__main__":
    main()
