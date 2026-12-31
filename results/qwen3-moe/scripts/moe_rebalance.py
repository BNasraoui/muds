"""Test seven extra down slots instead of four extra pairs under the same host-page plan."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
from pathlib import Path

import moe
import moe_cuda
import moe_map
import moe_tune as tune
import serving

SERVER="out/moe-rebalance-server"
EVIDENCE=moe_cuda.EVIDENCE


def run(folder,measure,tokenizer):
    frozen=json.loads((EVIDENCE/"moe-pages-v1/plan160.json").read_bytes())
    if measure:
        hw=tune.hardware()
        tune.compatible(hw,hw,tune.MIN_GPU_MIB)
        if tune.digest(moe.model)!=tune.CHECKPOINT:
            raise ValueError("Wrong checkpoint")
        hw["runtime"][SERVER]=tune.digest(SERVER)
        folder.mkdir(parents=True)
        tune.write(folder/"device.json",hw)
        tune.write(folder/"plan160.json",frozen)
    else:
        hw=json.loads((folder/"device.json").read_bytes())
    if SERVER not in hw["runtime"] or json.loads((folder/"plan160.json").read_bytes())!=frozen:
        raise ValueError("Wrong server or placement")
    base=tune.Policy(**json.loads((EVIDENCE/"moe-offset-v1/tuned.json").read_bytes())["policy"])

    def trial(name,n,items,refs):
        return moe_map.trial(folder,name,160,items,refs,hw,base,measure,tokenizer,True,n,SERVER)

    def paired(name,items,refs):
        times={0:[],7:[]}
        groups={}
        for tag,n in (("a",0),("a",7),("b",7),("b",0)):
            rows=trial(f"{name}-{tag}{n}",n,items,refs)
            times[n].append(sum(r["interval_ns"] for r in rows))
            work=[(r["groups"],r["split_hot"],r["uploads"],r["down_decode"],r["down_prompt"],
                   r["down_uploads"]) for r in rows]
            if groups.setdefault(n,work)!=work:
                raise ValueError("Changed expert work between passes")
        visible=2*sum(len(r["ids"])-r["eog"] for r in refs)
        for n,passes in times.items():
            print(name,n,passes,visible*1e9/sum(passes),"visible tok/s")
        return times

    dev=moe.requests()
    targets=serving.read(EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    trial("verify",7,dev,targets)
    if not tune.choose(0,paired("screen",dev,targets),set()):
        print("No development win; keep the pair allocation")
        return
    fresh=json.loads((Path(__file__).resolve().parent.parent / "cases" / "moe_rebalance_cases.json").read_bytes())
    refs=moe_cuda.local_reference(folder,fresh,hw,measure,tokenizer)
    times=paired("transfer",fresh,refs)
    edge=EVIDENCE/"moe-split-v1"
    boundary=json.loads((edge/"boundary.json").read_bytes())
    prior=serving.read(edge/"check-local.jsonl")[1][:len(boundary)]
    trial("audit",7,boundary+fresh,prior+refs)
    print("selected extra downs",tune.promote(7,times,set(),True,0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","check"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    run(args.folder,args.action=="measure",args.verify)
