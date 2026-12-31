"""Fit quiet eight-channel groups and exact four-weight tables together."""
import ctypes as ct
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from dot_order import down_plan
from projection_map import Atlas, block, root
from quiet import fit_order
from row_reuse import operands, slots


def quiet_order(x):
    # Undo the interleave used by the original nibble-pair kernel.
    p = fit_order(x==0,5)
    return p.reshape(-1,2,4,4).transpose(0,2,1,3).ravel()


def fit(q,x,weight):
    rows,cols = q.shape
    assert rows<=4096 and cols%32==0 and x.shape[1]==cols and q.min()>=-16 and q.max()<16
    codes = np.ascontiguousarray(q.T&31,dtype="u1")
    live = np.packbits(x.T!=0,axis=1)
    masks = np.ascontiguousarray(np.pad(live,((0,0),(0,-live.shape[1]%8)))).view("u8")
    freq = np.count_nonzero(x,axis=0)
    strength = (q.astype("i4")**2).sum(0)
    by_rate = np.lexsort((strength.reshape(-1,32),freq.reshape(-1,32)),axis=1)
    by_rate = (by_rate+np.arange(0,cols,32)[:,None]).ravel()
    # Keep each weight quartet intact but cluster its quiet events.
    quartets = weight.reshape(-1,8,4)
    first = quartets[:,:4]
    activity = np.any(x[:,first],axis=3).sum(0)
    grouped = quartets.copy()
    grouped[:,:4] = np.take_along_axis(first,activity.argsort(axis=1)[:,:,None],axis=1)
    seeds = np.stack([weight,grouped.ravel(),quiet_order(x),by_rate]).astype("i4")
    reference = np.arange(cols).reshape(-1,32)
    for s in seeds:
        np.testing.assert_array_equal(np.sort(s.reshape(-1,32)),reference)
    result = np.empty(cols,"i4")
    f = ct.CDLL(str(root/"out/joint.so")).joint_order
    f.restype = None
    f.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
    f(codes.ctypes.data,rows,cols//32,masks.ctypes.data,masks.shape[1],
      seeds.ctypes.data,len(seeds),result.ctypes.data)
    np.testing.assert_array_equal(np.sort(result.reshape(-1,32)),reference)
    return result


def counts(q,p):
    words = np.ascontiguousarray(q[:,p]).view("u4")
    return np.array([len(np.unique(w)) for w in np.ascontiguousarray(words.T)]).reshape(-1,8)


def measure(q,x,p,distinct=None):
    if distinct is None:
        distinct = counts(q,p)
    rows = len(q)
    # Always compute the last four words. The first four form two
    # independently skippable pairs, with a dictionary per word.
    sizes = distinct[:,:4].reshape(-1,2,2).sum(2)
    live = np.any(x[:,p.reshape(-1,4,8)[:,:2]],axis=3)
    total = x.size//4*rows
    base = total//2
    active = live.sum(0)
    words = base+int((active*sizes).sum())
    shared = base+int(sizes.sum())*len(x)
    skip = base+int(active.sum())*2*rows
    return {"tokens":len(x),"pairs":live.size,"skipped_pairs":live.size-int(active.sum()),
            "total":total,"words":words,"skip_only_words":skip,"share_only_words":shared,
            "overlap":total-skip-shared+words,"max_entries":int(sizes.sum(1).max()),
            "entries":int(sizes.sum()),"peak_words":int(base//len(x)+(live*sizes).sum((1,2)).max())}


def coverage(model):
    atlas = Atlas(model)
    layouts = json.loads((root/f"out/{model.stem}-subdots-order.json").read_text())
    frozen = root/f"out/{model.stem}-subdots-joint.json"
    joint = json.loads(frozen.read_text()) if frozen.exists() else []
    results = []
    for row in layouts:
        slot,span = row["slot"],row["span"]
        if slot%4!=3:
            continue
        q = operands(atlas,dict(slots())[slot])
        x = np.memmap(atlas.path/str(slot),block,"r").reshape(atlas.count,-1)["q"]
        x = np.ascontiguousarray(x).reshape(atlas.count,-1)
        p = np.array(row["raw4"]["order"])+np.arange(q.shape[1])//span*span
        distinct = counts(q,p).ravel()
        zeros = (x[atlas.fit:-512,p].reshape(atlas.nat,-1,4)==0).all(2).mean(0)
        result = {"slot":slot,"weight_reuse":float(1-distinct.mean()/len(q)),
                  "empty":float(zeros.mean()),"union":float(1-(distinct*(1-zeros)).mean()/len(q)),
                  "distinct_zero_corr":float(np.corrcoef(distinct,zeros)[0,1]) if zeros.std() else None}
        results.append(result)
        for plan in joint:
            if plan["slot"]!=slot or plan["layout"]!="joint":
                continue
            idx = np.array(plan["order"])+np.arange(q.shape[1])//32*32
            live = np.any(x[:,idx.reshape(-1,4,8)[:,:2]],axis=3)
            silent = ~live[:atlas.fit].any(0)
            result["silent_fit"] = int(silent.sum())
            result["reactivated"] = int((silent & live[atlas.fit:-512].any(0)).sum())
            result["cases"] = []
            distinct = counts(q,idx)
            start = 0
            for case in atlas.index["cases"]:
                stop = start+case["steps"]
                if start>=atlas.fit:
                    r = measure(q,x[start:stop],idx,distinct)
                    r["category"] = case["category"]
                    r["exceptions"] = int((live[start:stop]&silent).sum())
                    result["cases"].append(r)
                start = stop
            assert sum(c["words"] for c in result["cases"][:-1])==plan["natural"]["words"]
            print(model.stem,slot,"quiet during fit",result["silent_fit"],"reactivated",result["reactivated"],
                  "per-case removal",np.round(np.percentile(
                      [100*(1-c["words"]/c["total"]) for c in result["cases"][:-1]],[0,50,100]),3))
    (root/f"out/{model.stem}-subdots-overlap-map.json").write_text(json.dumps(results,indent=2))


def build(model):
    atlas = Atlas(model)
    report,plans = [],[]
    for slot in (7,11):
        ids = dict(slots())[slot]
        assert atlas.index["weights"][ids[0]]["type"]=="q5_0"
        q = operands(atlas,ids)
        traces = np.memmap(atlas.path/str(slot),block,"r").reshape(atlas.count,-1)
        x = np.ascontiguousarray(traces["q"]).reshape(atlas.count,-1)
        train = x[:atlas.fit]
        weight = np.fromfile(atlas.path/f"down-dots-{slot}.bin",dtype="u1",count=q.shape[1])
        weight = weight+np.arange(q.shape[1])//32*32
        joint = fit(q,train,weight)
        for name,p in (("weight",weight),("quiet",quiet_order(train)),("joint",joint)):
            distinct = counts(q,p)
            item = {"slot":slot,"layout":name,"order":(p%32).tolist()}
            for label,part in (("fit",train),("natural",x[atlas.fit:-512]),("random",x[-512:])):
                item[label] = measure(q,part,p,distinct)
            report.append(item)
            r = item["natural"]
            print(slot,name,r["max_entries"],r["entries"],"skip/share/joint",
                  [round(100*(1-r[k]/r["total"]),3) for k in ("skip_only_words","share_only_words","words")],
                  "stress",round(100*(1-item["random"]["words"]/item["random"]["total"]),3),flush=True)
            if name=="quiet":
                continue
            plan = down_plan(q,p,fixed=True)
            assert len(plan["words"])==r["entries"] and r["max_entries"]<=8096
            path = atlas.path/f"joint-{slot}-{name}.bin"
            with path.open("wb") as f:
                for key in ("order","starts","refs","low","signs","words"):
                    plan[key].tofile(f)
            plans.append({"slot":slot,"layout":name,"entries":r["entries"],"file":str(path)})
    (atlas.path/"joint.json").write_text(json.dumps(plans))
    (root/f"out/{model.stem}-subdots-joint.json").write_text(json.dumps(report))


def build_controls(model):
    atlas = Atlas(model)
    plans = []
    for slot in (7,11,15):
        q = operands(atlas,dict(slots())[slot])
        x = np.memmap(atlas.path/str(slot),block,"r").reshape(atlas.count,-1)["q"]
        p = quiet_order(x[:atlas.fit].reshape(atlas.fit,-1))
        plan = down_plan(q,p,fixed=True)
        path = atlas.path/f"joint-{slot}-quiet.bin"
        with path.open("wb") as f:
            for key in ("order","starts","refs","low","signs","words"):
                plan[key].tofile(f)
        active = np.any(x[atlas.fit:].reshape(atlas.nat+512,-1)[:,p.reshape(-1,4,8)[:,:2]],axis=3)
        plans.append({"slot":slot,"layout":"quiet","entries":len(plan["words"]),"file":str(path),
                      "words":int((active.sum()*2+active.size*2)*len(q))})
    (atlas.path/"joint-controls.json").write_text(json.dumps(plans))


def bench(model,graph,controls=False,mixed=False):
    atlas = Atlas(model)
    plans = json.loads((atlas.path/"joint.json").read_text())
    stats = json.loads((root/f"out/{model.stem}-subdots-joint.json").read_text())
    target = root/f"out/{model.stem}-subdots-joint-bench.json"
    cases = json.loads((root/"out/Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"][:-1]
    if mixed:
        # Among faster-than-dense variants prefer eliminating more DP4As.
        # Compare paired savings when multiple kernels do identical work.
        quiet = json.loads((atlas.path/"joint-controls.json").read_text())
        by_key = {(p["slot"],p["layout"]):p for p in plans+quiet}
        runs = json.loads(target.read_text())["down_books"]
        runs += json.loads((root/f"out/{model.stem}-subdots-joint-controls.json").read_text())["down_books"]
        plans = []
        for slot in sorted({r["slot"] for r in runs}):
            wins = [r for r in runs if r["slot"]==slot and r["reuse_us"]<r["dense_us"]]
            if wins:
                r = min(wins,key=lambda r:(r["words"],r["reuse_us"]-r["dense_us"]))
                plans.append(dict(by_key[slot,r["layout"]],mode=r["mode"]))
        target = root/f"out/{model.stem}-subdots-joint-mixed-decode.json"
    elif controls:
        quiet = json.loads((atlas.path/"joint-controls.json").read_text())
        plans = [dict(p,mode=mode) for p in quiet+[p for p in plans if p["layout"]=="joint"]
                 for mode in ("skip","skip4","skip2")]
        target = root/f"out/{model.stem}-subdots-joint-controls.json"
        if graph:
            times = json.loads(target.read_text())["down_books"]
            selected = []
            for slot in (7,11,15):
                candidates = [(r["dense_us"]-r["reuse_us"],p) for r,p in zip(times,plans,strict=True)
                              if r["slot"]==slot and r["reuse_us"]<r["dense_us"]]
                if candidates:
                    selected.append(max(candidates,key=lambda v:v[0])[1])
            plans = selected
            target = root/f"out/{model.stem}-subdots-joint-skip-decode.json"
    elif graph:
        times = json.loads(target.read_text())["down_books"]
        plans = [p for p in plans if p["layout"]=="joint" and
                 any(r["slot"]==p["slot"] and r["mode"]=="joint" and r["layout"]=="joint"
                     and r["reuse_us"]<r["dense_us"] for r in times)]
        for p in plans:
            p["mode"] = "joint"
        target = root/f"out/{model.stem}-subdots-joint-decode.json"
    else:
        plans = [dict(p,mode=mode) for p in plans
                 for mode in (("joint",) if p["layout"]=="weight" else ("skip","share","joint"))]
    if not plans:
        print("No isolated wins")
        return
    request = {"cases":cases,"rows":str(atlas.path),"fit":atlas.fit,"count":atlas.nat+512,
               "down_books":plans,"packed":True,"graph":graph}
    raw = subprocess.check_output([root/"out/row_bench",model],input=json.dumps(request),text=True)
    result = json.loads(raw)
    if graph:
        g = result["graph"]
        assert g["verified_logits"]==288*151936 and g["layers"]==[p["slot"]//4+1 for p in plans]
        g["plans"] = [{k:p[k] for k in ("slot","mode","layout")} for p in plans]
        print({k:v for k,v in g.items() if k!="paired_savings_us"})
    else:
        for p,r in zip(plans,result["down_books"],strict=True):
            assert r["mode"]==p["mode"] and r["layout"]==p["layout"]
            assert r["checked"]==4075*4096 and r["slot"]==p["slot"]
            if "words" in p:
                r["words"] = p["words"]
            else:
                s = next(x for x in stats if x["slot"]==r["slot"] and x["layout"]==r["layout"])
                k = "skip_only_words" if r["mode"].startswith("skip") else (
                    "share_only_words" if r["mode"]=="share" else "words")
                r["words"] = sum(s[part][k] for part in ("natural","random"))
            print(r["slot"],r["layout"],r["mode"],round(r["dense_us"],2),round(r["reuse_us"],2),flush=True)
    target.write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    model = Path(sys.argv[1])
    if "--coverage" in sys.argv:
        coverage(model)
    elif "--mixed" in sys.argv:
        bench(model,True,mixed=True)
    elif "--bench" in sys.argv or "--graph" in sys.argv:
        bench(model,"--graph" in sys.argv,"--controls" in sys.argv)
    elif "--controls" in sys.argv:
        build_controls(model)
    else:
        build(model)
