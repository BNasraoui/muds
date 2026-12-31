"""Paired development screen for transposed hybrid Q3_K weights on Gen3 x16."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
import resource
from dataclasses import replace
from pathlib import Path

import moe
import moe_cuda
import moe_down
import moe_tune as tune
import serving

SERVERS=("out/moe-narrow-server","out/moe-narrow-planes-server")


def check_layout(header,k):
    if header.get("planes",0)!=5*k or header.get("result_mib")!=3:
        raise ValueError("Unexpected split result size or projection layout")
    if header["gpu_free_ready"]<64<<20:
        raise ValueError("Insufficient GPU reserve at ready")


def same_work(control,rows):
    fields=("groups","down_decode","pair_changes","down_changes","predicted")
    for a,b in zip(control,rows,strict=True):
        if any(a[key]!=b[key] for key in fields):
            raise ValueError("Expert schedule changed")


def run(folder,measure,tokenizer):
    saved=json.loads((moe_cuda.EVIDENCE/"moe-bias-v1/tuned.json").read_bytes())
    policy=replace(tune.Policy(**saved["policy"]),reuse=3)
    items=moe.requests()
    refs=serving.read(moe_cuda.EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(items)]
    if measure:
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        if not tokenizer or tune.digest(moe.model)!=tune.CHECKPOINT:
            raise ValueError("Need tokenizer and pinned full model")
        hw=tune.hardware()
        servers={s:tune.digest(s) for s in SERVERS}
        folder.mkdir()
        tune.write(folder/"device.json",hw)
        tune.write(folder/"servers.json",servers)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
        servers=json.loads((folder/"servers.json").read_bytes())
    if set(servers)!=set(SERVERS) or len(set(servers.values()))!=2:
        raise ValueError("Expected separate control and plane executables")
    # The standard split executable is not used by either arm. Check
    # the other build inputs against the frozen x16 configuration.
    previous=saved["hardware"]
    expected=dict(previous,runtime={**previous["runtime"],"out/moe-split-server":hw["runtime"]["out/moe-split-server"]})
    tune.compatible(expected,hw,tune.MIN_GPU_MIB-3)
    times={0:[],1:[]}
    control=None
    for tag,k in (("a",0),("a",1),("b",1),("b",0),("audit",1)):
        path=folder/f"{tag}{k}.jsonl"
        audit=tag=="audit"
        if measure:
            server=SERVERS[k]
            width=Path("/sys/bus/pci/devices/0000:01:00.0/current_link_width")
            if int(width.read_text())!=16 or tune.digest(server)!=servers[server]:
                raise ValueError("Link width or binary changed")
            env=tune.environment(policy,hw)
            env["MOE_ELASTIC"]="1"
            env["LD_LIBRARY_PATH"]="out/gtx-build/bin:out/local/gtx-toolkit/lib64:out/local/gtx-toolkit/deps/nvidia/cublas/lib"
            if audit:
                env["MOE_AUDIT"]="1"
            moe.measure(path,"split",26,items,env,server=server)
        h,rows,s=moe_down.session(path,items,policy.down,audit,False,tokenizer,policy.cpu_q3,
                                  device=hw["gpu"],elastic=1)
        print(path.name,s,"free MiB",h["gpu_free_ready"]/2**20,flush=True)
        check_layout(h,k)
        for ref,row in zip(refs,rows,strict=True):
            if "timeline" in row or not tune.validate(policy,hw,ref,row,audit,1):
                raise ValueError("Unexpected instrumentation or output drift")
        if audit:
            print("Audited greedy decisions",sum(r["greedy_checked"] for r in rows))
        else:
            if control is None:
                control=rows
            same_work(control,rows)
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
