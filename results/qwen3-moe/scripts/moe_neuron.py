"""Measure prompt-calibrated drafting against greedy split generation."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
from pathlib import Path

import moe
import moe_down
import moe_split
import serving


def coverage(row,depth,audit,serial=False):
    d=row["draft"]
    rounds,guesses,bonus=d["rounds"],d["proposed"],d["accepted"]
    tail=len(row["ids"])-1-rounds-bonus
    if (row["neuron_depth"]!=depth or not 0<=rounds<=guesses<=rounds*depth
            or not 0<=bonus<=guesses or d["verified"]!=rounds+(bonus if serial else guesses)
            or tail<0 or (depth and tail>1) or (not depth and rounds)
            or min(d["draft_ns"],d["verify_ns"])<0 or d["draft_ns"]+d["verify_ns"]>row["decode_ns"]
            or d["total"]!=416*guesses or d["down"]!=208*guesses or not 0<=d["hot"]<=d["total"]
            or not 0<=d["pruned_rows"]<=(d["total"]-d["hot"])*384 or d["pruned_rows"]%768):
        raise ValueError("Bad draft or rollback accounting")
    prompt=row["input"]
    if prompt%128<8:
        prompt-=prompt%128
    decode=tail+d["verified"]
    total=(prompt+decode)*416
    if (row["decode_total"]!=decode*416 or row["split_total"]!=total
            or row["split_checked"]!=(total*768 if audit else 0)):
        raise ValueError("Wrong target gate/up coverage")
    for phase,tokens in (("down_prompt",prompt),("down_decode",decode)):
        if row[phase]["total"]!=208*tokens or row[phase]["checked"]!=(208*tokens*2048 if audit else 0):
            raise ValueError("Wrong target down coverage")


def trial(folder,name,order,items,ref,measure,tokenizer):
    audit=name.endswith("confirm")
    serial=name.startswith("serial-")
    requests=[dict(item,neuron_depth=depth,experimental_batch=not serial) for depth in order for item in items]
    _,rows,summary=moe_down.session(folder/(name+".jsonl"),requests,"overlap",audit,measure,tokenizer,3,2)
    times={}
    changes={}
    for i,depth in enumerate(order):
        group=rows[i*len(items):(i+1)*len(items)]
        for row in group:
            if (row["cpu_q3"]!=3 or row["down"]!="overlap" or row["minimum"]!=1 or not row["prefetch"]
                    or row.get("serial_verifier",False)!=serial):
                raise ValueError("Changed execution policy")
            coverage(row,depth,audit,serial)
        changes.setdefault(depth,set()).update(moe.changed(ref,group))
        times[depth]=times.get(depth,0)+sum(r["interval_ns"] for r in group)
    if changes.get(0):
        raise ValueError(f"Control changed: {changes[0]}")
    if not audit:
        print(name,summary)
        control=[r for r in rows if not r["neuron_depth"]]
        control_step=sum(r["decode_ns"] for r in control)/sum(len(r["ids"])-1 for r in control)
    for depth,wall in times.items():
        group=[r for r in rows if r["neuron_depth"]==depth]
        draft={k:sum(r["draft"][k] for r in group) for k in group[0]["draft"]}
        if depth and not draft["pruned_rows"]:
            raise ValueError("No neuron pruning")
        visible=sum(len(r["ids"])-r["eog"] for r in group)
        print(name,depth,"changed",sorted(changes[depth]),"draft",draft)
        if audit:
            print("target values checked",sum(r["split_checked"]+r["down_decode"]["checked"]+
                                              r["down_prompt"]["checked"] for r in group))
        else:
            print("visible",visible,"wall s",wall/1e9,"tok/s",visible*1e9/wall)
            if depth and not serial:
                # At the measured batch costs, could even perfect proposals
                # pay for verification? Ignore calibration and terminal tails.
                rounds=draft["rounds"]
                proposed=draft["proposed"]
                print("extra tokens/guess",draft["accepted"]/proposed,
                      "ms/guess",draft["draft_ns"]/proposed/1e6,
                      "ms/verification batch",draft["verify_ns"]/rounds/1e6,
                      "greedy ms/step",control_step/1e6,
                      "break-even ms/guess at perfect acceptance",
                      ((rounds+proposed)*control_step-draft["verify_ns"])/proposed/1e6)
    return times,changes


def combined(folder,measure,tokenizer):
    # Interleave both depths and greedy requests to exercise KV and mask resets.
    items=json.loads((Path(__file__).resolve().parent.parent / "cases" / "moe_quad_cases.json").read_bytes())
    ref=serving.read(moe_split.root/"evidence/moe-quad-v1/reference.jsonl")[1]
    order=[(0,0),(2,0),(0,0),(0,3),(1,3),(0,3)]
    requests=[dict(items[i],neuron_depth=depth) for depth,i in order]
    _,rows,_=moe_down.session(folder/"combined.jsonl",requests,"overlap",True,measure,tokenizer,4,2)
    for row,(depth,i) in zip(rows,order,strict=True):
        coverage(row,depth,True,serial=True)
        if (moe.changed([ref[i]],[row]) or row["cpu_q3"]!=4 or not row["quads"]
                or not row["serial_verifier"] or bool(row["draft"]["pruned_rows"])!=bool(depth)):
            raise ValueError("Combined audit failed")
    print("Four-way reuse and serial verification matched on",len(rows),"requests")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","check"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("suite",choices=["screen","transfer","confirm","serial-transfer","serial-confirm","combined"])
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    measure=args.action=="measure"
    folder=args.folder
    if measure:
        folder.mkdir(exist_ok=True,parents=True)
    if args.suite=="combined":
        combined(folder,measure,args.verify)
        return
    base=moe_split.root/"evidence/moe-split-v1"
    ref=serving.read(base/"dev-local.jsonl")[1]
    times,changes=trial(folder,"screen",[0,1,2,2,1,0],moe.requests(),ref,
                        measure and args.suite=="screen",args.verify)
    if args.suite=="screen":
        return
    best=min((1,2),key=lambda depth:(len(changes[depth]),times[depth]))
    items=json.loads((Path(__file__).resolve().parent.parent / "cases" / "moe_neuron_cases.json").read_bytes())
    path=folder/"reference.jsonl"
    if measure and not path.exists():
        moe.measure(path,"local",26,items)
    reference=serving.read(path)
    moe_split.validate(items,"local",reference)
    ref=reference[1]
    if args.verify:
        moe.verify_tokens(args.verify,items,ref)
    order=[0,best,best,0]
    if args.suite.endswith("confirm"):
        extra=json.loads((base/"boundary.json").read_bytes())
        ref=serving.read(base/"check-local.jsonl")[1][:len(extra)]+ref
        items=extra+items
        order=[best]
    _,changes=trial(folder,args.suite,order,items,ref,measure,args.verify)
    if changes[best]:
        raise ValueError("Output drift: no speedup credit")


if __name__=="__main__":
    main()
