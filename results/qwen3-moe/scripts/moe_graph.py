"""Pascal graph replay diagnostic, paired with eager launches in the same process."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
import os
from pathlib import Path

import moe
import moe_cuda
import moe_tune as tune
import serving

SERVER=Path("out/moe-graph-server")


def coverage(row,mode,compare):
    steps=len(row["ids"])-1
    eager,captured,replayed=row["segments"]
    active=(0,26,27)[mode]
    expected=27*steps if mode or compare else 0
    if (row["graph"]!=mode or min(eager,captured,replayed)<0 or eager+captured+replayed!=expected or
            captured+replayed>active*max(0,steps-1) or replayed and captured<active or
            row["compared"]!=(steps*(26*2064+151936) if compare else 0)):
        raise ValueError("Incomplete eager, capture or replay accounting")


def run(folder,measure,tokenizer):
    if measure:
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB)
        hw["probe"]=tune.digest(SERVER)
        folder.mkdir(parents=True)
        tune.write(folder/"device.json",hw)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
    policy=tune.Policy(**json.loads((moe_cuda.EVIDENCE/"moe-bridge-v1/tuned.json").read_bytes())["policy"])
    dev=moe.requests()
    refs=serving.read(moe_cuda.EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    for name in ("compare","screen"):
        compare=name=="compare"
        order=([(i,k) for i in range(len(dev)) for k in (0,2)] if compare else
               [(i,k) for k in (0,1,2,2,1,0) for i in range(len(dev))])
        items=[dict(dev[i],graph=k,compare=(1 if not k else 2) if compare else 0,**policy.request(hw))
               for i,k in order]
        path=folder/(name+".jsonl")
        if measure:
            env=tune.environment(tune.BASE,hw)
            env["LD_LIBRARY_PATH"]=os.pathsep.join(str(Path(p).resolve()) for p in
                                                 ("out/gtx-build/bin","out/local/gtx-toolkit/lib64"))
            moe.measure(path,"split",26,items,env,server=SERVER)
        _,rows,_=tune.phase(path,items,hw,False,tokenizer)
        for (i,k),r in zip(order,rows,strict=True):
            if not tune.validate(policy,hw,refs[i],r):
                raise ValueError("Graph output drift")
            coverage(r,k,compare)
        for k in sorted({r["graph"] for r in rows}):
            group=[r for r in rows if r["graph"]==k]
            segments=list(map(sum,zip(*(r["segments"] for r in group),strict=True)))
            print(name,k,"eager/capture/replay",segments,"checked",sum(r["compared"] for r in group))
            if k and not segments[2]:
                raise ValueError("No reuse of captured operations")
            if not compare:
                wall=sum(r["interval_ns"] for r in group)/1e9
                visible=sum(len(r["ids"])-r["eog"] for r in group)
                print("external s",wall,"decode s",sum(r["decode_ns"] for r in group)/1e9,
                      "visible tok/s",visible/wall)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","check"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.verify)
