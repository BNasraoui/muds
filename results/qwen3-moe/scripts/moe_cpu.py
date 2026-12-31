"""Screen exact AVX2 gate/up execution with fixed expert placement."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import json
from pathlib import Path

import moe
import moe_dispatch
import moe_down
import moe_split
import serving

screen=[0,1,2,3,3,2,1,0]


def coverage(row,mode,audit):
    singles=row["decode_total"]-row["decode_hot"]
    prompt=row["split_total"]-row["split_hot"]-singles
    quads=row.get("quads",0)
    triples=row.get("triples",0)
    if (row["cpu_q3"]!=mode or row["singles"]!=(singles if mode>=2 else 0)
            or not 0<=quads<=(prompt if mode in range(4,10) else 0) or quads%8
            or not 0<=triples<=(prompt-quads if mode==6 else 0) or triples%6
            or row.get("offset_jobs",0)!=(quads+triples+row["paired"] if mode in (5,6,7) else 0)
            or row.get("bias_prompt",0)!=(prompt if mode in (8,9) else 0)
            or row.get("bias_decode",0)!=(singles if mode in (7,9) else 0)
            or not 0<=row["paired"]<=(prompt-quads-triples if mode==1 or 3<=mode<=9 else 0) or row["paired"]%4):
        raise ValueError("Unexpected AVX2 coverage")
    n=row["split_total"]//2*768 if audit and mode else 0
    a,b,c,d=row["zero_tiles"]
    if not 0<=256*d<=32*c<=4*b<=a<=n:
        raise ValueError("Impossible counts of aligned zeros")


def trial(folder,name,policies,items,reference,measure,tokenizer):
    audit=name in ("audit","confirm")
    requests=[dict(item,cpu_q3=mode) for mode in policies for item in items]
    _,rows,summary=moe_down.session(folder/(name+".jsonl"),requests,"overlap",audit,measure,tokenizer,
                                   4 if 4 in policies else 3)
    times={}
    keys=("down_decode","down_prompt","groups","split_hot","decode_hot","uploads","down_uploads")
    for i,mode in enumerate(policies):
        block=rows[i*len(items):(i+1)*len(items)]
        if changed:=moe.changed(reference,block):
            raise ValueError(f"Changed IDs, text or stops: {changed}")
        for ref,row in zip(rows[:len(items)],block,strict=True):
            moe_dispatch.coverage(row,1,True,audit)
            moe_down.coverage(row,"overlap",audit)
            coverage(row,mode,audit)
            if any(row[k]!=ref[k] for k in keys):
                raise ValueError("Changed expert placement")
        if mode&1 and not any(r["paired"] for r in block):
            raise ValueError("No paired work")
        if mode==4 and not any(r["quads"] for r in block):
            raise ValueError("No four-way work")
        times[mode]=times.get(mode,0)+sum(r["interval_ns"] for r in block)
    if audit:
        print(name,"checked",sum(r["split_checked"]+r["down_prompt"]["checked"]+
                                 r["down_decode"]["checked"] for r in rows))
        n=sum(r["split_total"] for r in rows)//2*768
        print("down inputs",n,"aligned zeros (1,4,32,256)",list(map(sum,zip(*(r["zero_tiles"] for r in rows)))))
    else:
        print(name,summary)
        for mode,wall in times.items():
            group=[r for r in rows if r["cpu_q3"]==mode]
            visible=sum(len(r["ids"])-r["eog"] for r in group)
            print(mode,visible*1e9/wall,"visible tok/s",
                  [sum(r[k] for r in group)/1e9 for k in ("prefill_ns","decode_ns","interval_ns")])
    return times


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","check"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("suite",choices=["audit","screen","transfer","confirm"])
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--quad",action="store_true",help="Compare four-way reuse against mode 3")
    args=parser.parse_args()
    measure=args.action=="measure"
    folder=args.folder
    if measure:
        folder.mkdir(exist_ok=True,parents=True)
    base=moe_split.root/"evidence/moe-split-v1"
    ref=serving.read(base/"dev-local.jsonl")[1]
    if args.suite in ("audit","screen"):
        modes=([4] if args.suite=="audit" else [3,4,4,3]) if args.quad else (
            [3] if args.suite=="audit" else screen)
        trial(folder,args.suite,modes,moe.requests(),ref,measure,args.verify)
        return
    times=trial(folder,"screen",[3,4,4,3] if args.quad else screen,moe.requests(),ref,False,args.verify)
    best=4 if args.quad else min((1,2,3),key=times.get)
    policies=[3,4,4,3] if args.quad else [0,best,best,0]
    cases="moe_quad_cases.json" if args.quad else "moe_cpu_cases.json"
    items=json.loads((Path(__file__).resolve().parent.parent / "cases" / cases).read_bytes())
    path=folder/"reference.jsonl"
    if measure and not path.exists():
        moe.measure(path,"local",26,items)
    reference=serving.read(path)
    moe_split.validate(items,"local",reference)
    ref=reference[1]
    if args.verify:
        moe.verify_tokens(args.verify,items,ref)
    if args.suite=="confirm":
        extra=json.loads((base/"boundary.json").read_bytes())
        ref=serving.read(base/"check-local.jsonl")[1][:len(extra)]+ref
        items=extra+items
        policies=[best]
    trial(folder,args.suite,policies,items,ref,measure,args.verify)


if __name__=="__main__":
    main()
