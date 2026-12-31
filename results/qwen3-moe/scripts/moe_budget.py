"""Estimate the decode budget at a requested external rate for a saved split trial."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
from pathlib import Path

import moe_dispatch
import serving


def report(rows,goal):
    steps=sum(len(r["ids"])-1 for r in rows)
    visible=sum(len(r["ids"])-r["eog"] for r in rows)
    if min(steps,visible,goal)<=0:
        raise ValueError("Need generated tokens, steps and a positive target")
    wall=sum(r["interval_ns"] for r in rows)
    decode=sum(r["decode_ns"] for r in rows)
    prompt=sum(r["prefill_ns"] for r in rows)
    budget=(visible*1e9/goal-(wall-decode))/steps
    low=high=0
    for r in rows:
        n=len(r["ids"])-1
        d=r["down_decode"]
        if (r["decode_total"]!=416*n or d["total"]!=208*n or not 0<=r["decode_hot"]<=416*n
                or not 0<=d["hot"]<=156*n or r["interval_ns"]<r["prefill_ns"]+r["decode_ns"]):
            raise ValueError("Expected split 26 decode and six GPU down slots per layer")
        # Q5_K is used by three banks, Q4_K by the remaining 23. The
        # log counts aggregate hits, so bound how many Q5 rows were read.
        misses=208*n-d["hot"]
        raw=(416*n-r["decode_hot"])*768*880+misses*2048*432
        low+=raw+max(6*n,misses-23*8*n)*2048*96
        high+=raw+min(24*n,misses-23*2*n)*2048*96
    return {"visible":visible,"steps":steps,"tps":visible*1e9/wall,
            "prompt_ms_per_visible":prompt/visible/1e6,"decode_ms":decode/steps/1e6,
            "decode_budget_ms":budget/1e6,"min_host_bytes":low/steps,"max_host_bytes":high/steps,
            "logical_host_GB_s_if_no_other_decode_cost":low/steps/budget if budget>0 else None}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--goal",type=float,default=60)
    args=parser.parse_args()
    h,rows=serving.read(args.folder/"transfer.jsonl")
    moe_dispatch.intervals(h["wall_ns"],rows)
    p=json.loads((args.folder/"tuned.json").read_bytes())["policy"]
    if h["audit"] or h["count"]!=26 or p["down"]!="overlap":
        raise ValueError("Expected uninstrumented overlap trial")
    selected=[r for r in rows if all(r[k]==v for k,v in p.items() if k!="pin")]
    if len(selected)*2!=len(rows) or any("timeline" in r or "draft" in r for r in selected):
        raise ValueError("Expected a paired fresh greedy session")
    print(json.dumps(report(selected,args.goal),indent=2))
