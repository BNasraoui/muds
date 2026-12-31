"""Report the compact model's external rate and disagreement with its parent."""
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
import moe_dispatch
import serving


def check_prompts(calibration,evaluation):
    if {r["prompt"] for r in calibration}.intersection(r["prompt"] for r in evaluation):
        raise ValueError("Calibration and evaluation overlap")


def agreement(refs,rows):
    exact=len(rows)-len(moe.changed(refs,rows))
    common=stops=0
    for ref,row in zip(refs,rows,strict=True):
        stops+=ref["eog"]!=row["eog"]
        for a,b in zip(ref["ids"][:len(ref["ids"])-ref["eog"]],row["ids"],strict=False):
            if a!=b:
                break
            common+=1
    return {"exact":exact,"common_visible":common,"stop_changes":stops,"requests":len(rows)}


def replay(folder,tokenizer=None):
    prompts=json.loads((Path(__file__).resolve().parent.parent / "cases" / "moe_x16_cases.json").read_bytes())
    check_prompts(json.loads((folder/"calibration.json").read_bytes()),prompts)
    parent=moe_cuda.EVIDENCE/"moe-x16-elastic-v1/transfer"
    hw=json.loads((parent/"device.json").read_bytes())
    refs=moe_cuda.local_reference(parent,prompts,hw,False,tokenizer)
    h,rows=serving.read(folder/"trial.jsonl")
    if (h["parameters"]!=16036608000 or h["placement"]!="child" or h["count"]!=48
            or h["trace"] or h["context"]!=2048 or h["device"]!=hw["gpu"] or h["active"]!=8):
        raise ValueError("Expected an uninstrumented 384-channel child")
    items=prompts+prompts[::-1]
    moe_dispatch.intervals(h["wall_ns"],rows)
    report=moe.summary(items,h,rows)
    if tokenizer:
        moe.verify_tokens(tokenizer,items,rows)
    first,second=rows[:len(refs)],rows[len(refs):][::-1]
    print("Child only",report)
    print("Forward vs reverse",agreement(first,second))
    print("Parent vs child",agreement(refs+refs[::-1],rows))
    print("Changed tasks",moe.changed(refs,first))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    replay(args.folder,args.verify)
