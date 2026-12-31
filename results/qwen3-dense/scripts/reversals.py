"""Cross-layer residual reversals: identify candidates on calibration data only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parents[3]/"out"


def metrics(states):
    """Fraction of summed write energy cancelled, for pairs and inclusive spans."""
    d = np.diff(np.ascontiguousarray(states,dtype="f8"),axis=1)
    gram = d @ d.swapaxes(1,2)
    energy = gram.diagonal(axis1=1,axis2=2)
    pair = -2*gram/np.maximum(energy[:,:,None]+energy[:,None,:],1e-100)
    cumulative = np.pad(energy.cumsum(1),((0,0),(1,0)))
    denom = cumulative[:,None,1:]-cumulative[:,:-1,None]
    # Sum the square i..j of the Gram matrix, including all cross terms.
    prefix = np.pad(gram.cumsum(1).cumsum(2),((0,0),(1,0),(1,0)))
    diagonal = prefix.diagonal(axis1=1,axis2=2)
    net = diagonal[:,None,1:]+diagonal[:,:-1,None]-2*prefix[:,:-1,1:]
    ratio = np.ones_like(net)
    np.divide(net,denom,out=ratio,where=denom>0)
    return np.triu(pair,1),np.triu(1-ratio,1)


def exact(states):
    # A single different bit suffices to reject. Fully compare survivors.
    bits = states.view("u4")
    keys = bits[:,:,0]
    i,j = np.triu_indices(keys.shape[1],1)
    t,k = np.nonzero(keys[:,i]==keys[:,j])
    counts = np.zeros((keys.shape[1],)*2,dtype="i8")
    for offset in range(0,len(k),512):
        take = slice(offset,offset+512)
        rows,a,b = t[take],i[k[take]],j[k[take]]
        np.add.at(counts,(a,b),(bits[rows,a]==bits[rows,b]).all(1))
    return counts


def states_at(path,cases):
    with (path/"states.f32").open("rb") as raw:
        for case in cases:
            for pos in range(0,case["steps"],64):
                n = min(64,case["steps"]-pos)
                yield np.fromfile(raw,"f4",n*73*4096).reshape(73,n,4096).transpose(1,0,2)
        assert not raw.read(1)


def masks(cases):
    history = json.loads((out/"Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"][:-1]
    category = np.repeat([c["category"] for c in cases],[c["steps"] for c in cases])
    position = np.concatenate([np.arange(c["steps"]) for c in cases])
    natural = (category!="fit") & (category!="random")
    answer = np.zeros(len(category),bool)
    answer[natural] = position[natural]>=np.repeat([c["input"] for c in history],[c["steps"] for c in history])
    return {"fit":category=="fit","natural":natural,"first":natural&(position==0),
            "prompt":natural&~answer,"answer":answer,"random":category=="random"}


def summarize(values,split):
    i,j = np.triu_indices(values.shape[1],1)
    flat = values[:,i,j]
    mean = flat[split["fit"]].mean(0,dtype="f8")
    ranks = np.argsort(-mean)
    best = flat.max(1)
    selected = ranks[:8].tolist()
    adjacent = next(k for k in ranks if j[k]==i[k]+1)
    if adjacent not in selected:
        selected.append(adjacent)
    records = []
    for k in selected:
        row = {"indices":[int(i[k]),int(j[k])]}
        for name,mask in split.items():
            v = flat[mask,k]
            row[name] = {"mean":float(v.mean(dtype="f8")),"median":float(np.median(v)),
                         "positive":int((v>0).sum()),"above90":int((v>=.9).sum())}
        records.append(row)
    oracle = {}
    for name,mask in split.items():
        v = best[mask]
        oracle[name] = {"median":float(np.median(v)),"max":float(v.max()),
                        "above90":int((v>=.9).sum()),"above99":int((v>=.99).sum())}
    return {"top":records,"oracle":oracle}


def plans(report):
    selected = {"control":[]}
    for key in ("pair","span","layers","window"):
        a,b = report[key]["top"][0]["indices"]
        width = 2 if key in ("layers","window") else 1
        ids = range(a,b+1) if key in ("span","window") else (a,b)
        selected[key] = [i*width+j for i in ids for j in range(width)]
        if key in ("pair","layers"):
            selected[key+"_first"] = selected[key][:width]
            selected[key+"_last"] = selected[key][-width:]
    return selected


def contributions(updates):
    """Signed contribution of each coordinate to a pair's cancellation score."""
    a,b = updates[:,0],updates[:,1]
    energy = np.einsum("ij,ij->i",a,a)+np.einsum("ij,ij->i",b,b)
    return (-2*a*b)/np.maximum(energy[:,None],1e-100)


def readout(updates,gain,coords,split):
    # The common final inverse RMS cancels in this ratio. This is a
    # diagnostic in gain-scaled coordinates, before quantization and the head.
    score = contributions(updates*gain).sum(1)
    return {"gains":gain[coords].tolist(),"median_abs":float(np.median(abs(gain))),
            "smaller":[int((abs(gain)<abs(gain[i])).sum()) for i in coords],
            **{name:float(score[mask].mean()) for name,mask in split.items()}}


def directions(model):
    from gguf import GGUFReader

    reader = GGUFReader(str(model))
    gain = next(t.data for t in reader.tensors if t.name=="output_norm.weight")
    assert gain.shape==(4096,)
    path = out/(model.stem+"-map")
    cases = json.loads((path/"index.json").read_text())["cases"]
    split = masks(cases)
    report = json.loads((out/(model.stem+"-reversals.json")).read_text())
    # Only read the boundaries around the two selected writes.
    result = {}
    for kind,width in (("pair",1),("layers",2)):
        indices = report[kind]["top"][0]["indices"]
        points = [i*width+j for i in indices for j in (0,width)]
        vectors = np.empty((len(split["fit"]),2,4096),"f8")
        start = 0
        with (path/"states.f32").open("rb") as f:
            for case in cases:
                for i in range(0,case["steps"],64):
                    n = min(64,case["steps"]-i)
                    states = {}
                    for p in sorted(set(points)):
                        f.seek((start*73+p*n)*4096*4)
                        states[p] = np.fromfile(f,"f4",n*4096).reshape(n,4096)
                    for j in range(2):
                        a,b = points[2*j:2*j+2]
                        vectors[start:start+n,j] = states[b].astype("f8")-states[a]
                    start += n
        parts = contributions(vectors)
        order = np.argsort(-parts[split["fit"]].mean(0))[:32]
        data = {"coordinates":order.tolist(),"readout":readout(vectors,gain,order[:4],split)}
        reduced = {}
        for n in (1,4,32):
            vectors[:,:,order[:n]] = 0
            reduced[n] = contributions(vectors).sum(1)
        for label,mask in split.items():
            v = parts[mask]
            score = float(v.sum(1).mean())
            assert abs(score-report[kind]["top"][0][label]["mean"])<1e-6
            data[label] = {"score":score,"top1":float(v[:,order[0]].mean()),
                           "top4":float(v[:,order[:4]].sum(1).mean()),
                           "top32":float(v[:,order].sum(1).mean()),
                           "without":{str(k):float(c[mask].mean()) for k,c in reduced.items()}}
        result[kind] = data
        print(model.stem,kind,order[:4],data["answer"],flush=True)
    (out/(model.stem+"-reversals-directions.json")).write_text(json.dumps(result,indent=2))


def analyze(model):
    path = out/(model.stem+"-map")
    index = json.loads((path/"index.json").read_text())
    split = masks(index["cases"])
    count = len(split["fit"])
    assert count==4543 and index["checked_logits"]==count*151936
    data = {name:np.empty((count,n,n),"f4") for name,n in
            (("pair",72),("span",72),("layers",36),("window",36))}
    matches = np.zeros((73,73),dtype="i8")
    start = 0
    for states in states_at(path,index["cases"]):
        assert np.isfinite(states).all()
        take = slice(start,start+len(states))
        matches += exact(states)
        data["pair"][take],data["span"][take] = metrics(states)
        data["layers"][take],data["window"][take] = metrics(states[:,::2])
        start += len(states)
    report = {"checked_logits":index["checked_logits"],"positions":{k:int(v.sum()) for k,v in split.items()},
              "equal_boundaries":int(matches.sum()),"comparisons":count*73*72//2}
    print(model.stem,"equal boundaries",matches.sum(),flush=True)
    for name,values in data.items():
        report[name] = summarize(values,split)
        print(name,[(r["indices"],*[round(r[k]["mean"],4) for k in split])
                    for r in report[name]["top"][:3]],report[name]["oracle"]["natural"],flush=True)
    report["plans"] = plans(report)
    (out/(model.stem+"-reversals.json")).write_text(json.dumps(report,indent=2))


def patch_plans(report,directions):
    assert report["layers"]["top"][0]["indices"]==[34,35]
    coords = directions["layers"]["coordinates"]
    pool = np.setdiff1d(np.arange(4096),coords)
    random = np.random.default_rng(1070).choice(pool,4,replace=False).tolist()
    return {"control":{"source":68,"coords":[]},
            "undo_four":{"source":68,"coords":coords[:4]},
            "undo_random":{"source":68,"coords":random},
            "keep_four":{"source":72,"coords":coords[:4]},
            "undo_all":{"source":72,"coords":[]}}


def bypass(model,patch=False):
    report = json.loads((out/(model.stem+"-reversals.json")).read_text())
    cases = json.loads((out/"Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"]
    candidates = report["plans"]
    if patch:
        directions = json.loads((out/(model.stem+"-reversals-directions.json")).read_text())
        candidates = patch_plans(report,directions)
        selected = candidates
    else:
        unique = {}
        for name,ids in candidates.items():
            unique.setdefault(tuple(ids),name)
        selected = {label:ids for ids,label in unique.items()}
    request = {"fit":report["positions"]["fit"],"cases":cases,"plans":selected}
    raw = subprocess.check_output([out/"bypass",model,out/(model.stem+"-map")],
                                  input=json.dumps(request),text=True)
    results = json.loads(raw)
    records = {}
    for name,rows in results.items():
        assert len(rows)==37 and rows[-1]["category"]=="random"
        stats = {"patch" if patch else "writes":candidates[name],"cases":rows}
        for split in ("natural","prompt","answer","random"):
            group = rows[-1:] if split=="random" else rows[:-1]
            fields = [split] if split in ("prompt","answer") else ["prompt","answer"]
            values = [r[k] for r in group for k in fields]
            sums = {k:sum(r[k] for r in values) for k in values[0]}
            assert sums["positions"]==report["positions"][split]
            sums["rms"] = (sums["squared_error"]/(151936*sums["positions"]))**.5
            sums["intact_cases"] = sum(not any(row[k]["flips"] for k in fields) for row in group)
            stats[split] = sums
        records[name] = stats
        print(model.stem,name,candidates[name],"exact",stats["natural"]["exact"],
              "flips",*[stats[s]["flips"] for s in ("natural","answer","random")],
              "rms",round(stats["natural"]["rms"],4),flush=True)
    for split in ("natural","random"):
        assert records["control"][split]["changed_logits"]==0
    suffix = "bypass"
    if patch:
        suffix = "patch"
        earlier = json.loads((out/(model.stem+"-reversals-bypass.json")).read_text())
        removed = next(r for r in earlier.values() if r["writes"]==[68,69,70,71])
        assert records["undo_all"]["cases"]==removed["cases"]
    (out/(model.stem+f"-reversals-{suffix}.json")).write_text(json.dumps(records,indent=2))


if __name__=="__main__":
    modes = {"--bypass":bypass,"--directions":directions,"--patch":lambda m:bypass(m,patch=True)}
    action = modes.get(sys.argv[1],analyze)
    for arg in sys.argv[1 if action==analyze else 2:]:
        action(Path(arg))
