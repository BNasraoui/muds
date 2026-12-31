"""Replay the frozen Gen3 x16 fixed vs elastic split-server comparison."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
from dataclasses import replace
from pathlib import Path

import moe
import moe_cuda
import moe_down
import moe_tune as tune
import serving


def replay(folder,tokenizer=None,dev_only=False):
    saved=json.loads((moe_cuda.EVIDENCE/"moe-bias-v1/tuned.json").read_bytes())
    base=tune.Policy(**saved["policy"])
    if saved["checkpoint"]!=tune.CHECKPOINT or base.cpu_q3!=9 or base.reuse:
        raise ValueError("Expected the frozen activation correction policy")

    def compare(path,items,refs,transfer):
        hw=json.loads((path/"device.json").read_bytes())
        tune.compatible(saved["hardware"],hw,tune.MIN_GPU_MIB)
        if transfer:
            refs=moe_cuda.local_reference(path,items,hw,False,tokenizer)
        times={0:[],1:[]}
        work={}
        audit_name="audit" if transfer else "verify"
        for tag,k in (("a",0),("a",1),("b",1),("b",0),(audit_name,1)):
            policy=replace(base,reuse=3*k)
            audit=tag==audit_name
            batch,expected=items,refs
            if audit and transfer:
                edge=moe_cuda.EVIDENCE/"moe-split-v1"
                boundary=json.loads((edge/"boundary.json").read_bytes())
                batch=boundary+items
                expected=serving.read(edge/"check-local.jsonl")[1][:len(boundary)]+refs
            h,rows,_=moe_down.session(path/f"{tag}{k}.jsonl",batch,policy.down,audit,False,
                                      tokenizer,policy.cpu_q3,device=hw["gpu"],elastic=k)
            for ref,row in zip(expected,rows,strict=True):
                if "timeline" in row or not tune.validate(policy,hw,ref,row,audit,k):
                    raise ValueError(f"Output or instrumentation changed in {tag}{k}")
            if audit:
                print(audit_name,sum(r["greedy_checked"] for r in rows),"greedy IDs checked")
                continue
            keys=("groups","down_decode","pair_changes","down_changes","predicted")
            schedule=[tuple(r[key] for key in keys) for r in rows]
            if schedule!=work.setdefault(k,schedule):
                raise ValueError("Placement changed across passes")
            times[k].append(h["wall_ns"])
        visible=2*sum(len(r["ids"])-r["eog"] for r in refs)
        for k,passes in times.items():
            print("transfer" if transfer else "development",k,passes,visible,visible*1e9/sum(passes),"visible tok/s")
        return times

    dev=moe.requests()
    targets=serving.read(moe_cuda.EVIDENCE/"moe-tune-v1/reference.jsonl")[1][:len(dev)]
    if tune.choose(0,compare(folder,dev,targets,False),set())!=1:
        raise ValueError("Development did not qualify the challenger")
    if dev_only:
        return
    fresh=json.loads((Path(__file__).resolve().parent.parent / "cases" / "moe_x16_cases.json").read_bytes())
    times=compare(folder/"transfer",fresh,None,True)
    winner=tune.promote(1,times,set(),True,0)
    print("selected elastic mode",winner,"credited gain",sum(times[0])/sum(times[winner])-1)
    return winner


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--dev",action="store_true")
    args=parser.parse_args()
    replay(args.folder,args.verify,args.dev)
