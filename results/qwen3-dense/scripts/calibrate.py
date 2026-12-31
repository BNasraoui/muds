"""Fit a draft-only final RMS scale against Micro's verified Q5_0 continuations."""
import argparse
import json
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import numpy as np
import serving

versions = ("original","128","32","8")


def labels(row,starts,cap):
    # The anchor was already generated. A final target-only step at the
    # cap calls no proposer and therefore leaves no hidden-state record.
    ids = row["ids"]
    ends = len(ids)==cap
    if (row["opening"] or not starts or starts[0]!=row["input"]
            or not 0<=row["passes"]-len(starts)<=int(ends)
            or not ends and not row["eog"]
            or any(not 1<=b-a<=16 for a,b in pairwise(starts))):
        raise ValueError("Misaligned proposal trace")
    result = []
    for start in starts:
        first = 1+start-row["input"]
        tokens = ids[first:min(first+6,cap-1)]
        if not tokens:
            raise ValueError("No verified successor")
        result.append(tokens)
    return result


def objective(offset,features,weights,penalty):
    # Each row contains (rival head - verified head) * hidden state.
    # The verified token has relative score zero, even outside the top k.
    logits = features @ (1+offset.astype(features.dtype))
    peak = np.maximum(0,logits.max(axis=1))
    odds = np.exp(logits-peak[:,None])
    denom = np.exp(-peak)+odds.sum(axis=1)
    loss = weights @ (peak+np.log(denom)) + penalty*(offset@offset)/2
    factors = odds*(weights/denom)[:,None]
    grad = np.einsum("ij,ijk->k",factors,features)+penalty*offset
    return loss,grad


def metrics(ranks,depth):
    first = ranks[depth==0]
    matched = 0
    for rank,d in zip(ranks,depth,strict=True):
        if not d:
            live = True
        live = live and rank==0
        matched += int(live)
    return {"starts":len(first),"first":int(sum(first==0)),"top4":int(sum(first<4)),"matched":matched}


def trace_metrics(ranks,widths):
    if (ranks.ndim!=2 or ranks.dtype!=np.uint8 or np.any(ranks>32)
            or any(not 1<=w<=6 for w in widths) or ranks.shape[1]!=sum(map(int,widths))):
        raise ValueError("Invalid rank trace")
    depth = np.concatenate([np.arange(w) for w in widths])
    return [metrics(row,depth) for row in ranks]


def replay(folder):
    results = {key:{} for key in versions}
    with np.load(folder/"ranks.npz",allow_pickle=False) as trace:
        for split in ("fit","validation"):
            counts = trace_metrics(trace[split],trace[split+"_widths"])
            for key,stats in zip(versions,counts,strict=True):
                results[key][split] = stats
    if results!=json.loads((folder/"metrics.json").read_bytes()):
        raise ValueError("Changed rank counts")
    for key,stats in results.items():
        print(key,stats)


def examples(folder,requests):
    header,rows = serving.read(folder/"generated.jsonl")
    serving.check_settings("proposer",header,rows)
    records = list(map(json.loads,(folder/"scores.jsonl").read_bytes().splitlines()))
    hidden = np.memmap(folder/"hidden.f32",mode="r",dtype="<f4").reshape(-1,4096)
    cursor = pos = 0
    for req,row in zip(requests,rows,strict=True):
        if row["task"]!=req["task"] or row["reused"] or row["draft_reused"]:
            raise ValueError("Wrong calibration request")
        # No prompt or answer in this collection reaches the context limit.
        end = cursor+1
        while end<len(records) and records[end]["length"]>records[end-1]["length"]:
            end+=1
        group = records[cursor:end]
        targets = labels(row,[r["length"] for r in group],req["cap"])
        for rec,tokens in zip(group,targets,strict=True):
            if len(rec["scores"])!=min(6,req["cap"]-2-rec["length"]+row["input"]):
                raise ValueError("Wrong trace width")
            for d,token in enumerate(tokens):
                choices,scores = zip(*rec["scores"][d],strict=True)
                yield req["task"].split("/")[0],d,token,choices,scores,hidden[pos+d]
            pos+=len(rec["scores"])
        cursor=end
    if cursor!=len(records) or pos!=len(hidden):
        raise ValueError("Unconsumed trace data")


def fit(folder,requests):
    from scipy.optimize import minimize
    head = np.load(folder/"head.npy",mmap_mode="r")
    splits,depth,tokens,choices,scores,hidden = map(np.array,zip(*examples(folder,requests),strict=True))
    train = splits=="fit"
    if not train.any() or not (splits[~train]=="validation").all() or train.all():
        raise ValueError("Expected only fit and validation requests")
    error = 0.
    for i in range(0,len(tokens),64):
        block = slice(i,i+64)
        predicted = np.einsum("ijk,ik->ij",head[choices[block]],hidden[block])
        error = max(error,float(np.max(np.abs(predicted-scores[block]))))
    if not error<.001:
        raise ValueError(f"Cannot reconstruct draft scores: {error}")
    print("Reconstructed",scores.size,"scores, maximum error",error)
    # Limit the training matrix to eight competitors and the first
    # three positions. Give nearer tokens more weight.
    idx = np.flatnonzero(train & (depth<3))
    features = np.empty((len(idx),8,4096),dtype=np.float32)
    for i,j in enumerate(idx):
        rivals = choices[j][choices[j]!=tokens[j]][:8]
        features[i] = (head[rivals]-head[tokens[j]])*hidden[j]
    weights = np.array([1,.5,.25],np.float32)[depth[idx]]
    print("Fit:",len(idx),"positions")
    result = {}
    trace = {"fit":[],"validation":[]}
    for key in versions:
        delta = np.zeros(4096)
        if key!="original":
            penalty = int(key)
            opt = minimize(objective,delta,args=(features,weights,penalty),jac=True,
                           method="L-BFGS-B",bounds=[(-.3,.3)]*4096,options={"maxiter":40,"ftol":1e-7})
            if not opt.success:
                raise ValueError(opt.message)
            delta = opt.x
            np.save(folder/f"scale-{penalty}.npy",(1+delta).astype("<f4"))
        result[key] = {}
        for split in ("fit","validation"):
            subset = splits==split
            x = hidden[subset]*(1+delta.astype(np.float32))
            adjusted = np.empty_like(scores[subset])
            ids = choices[subset]
            for j in range(0,len(x),64):
                block = slice(j,j+64)
                adjusted[block] = np.einsum("ijk,ik->ij",head[ids[block]],x[block])
            order = np.argsort(-adjusted,axis=1,kind="stable")
            hit = np.take_along_axis(ids,order,axis=1)==tokens[subset,None]
            ranks = np.where(hit.any(axis=1),hit.argmax(axis=1),ids.shape[1])
            result[key][split] = metrics(ranks,depth[subset])
            trace[split].append(ranks.astype(np.uint8))
            starts = np.flatnonzero(depth[subset]==0)
            trace[split+"_widths"] = np.diff(starts,append=len(ranks)).astype(np.uint8)
        print(key,result[key])
    np.savez_compressed(folder/"ranks.npz",**trace)
    (folder/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")


def development():
    cases = json.loads((Path(__file__).resolve().parent.parent / "cases" / "calibration_cases.json").read_bytes())
    return [{"task":f"{group}/{i}","prompt":text,"cap":128}
            for group in ("fit","validation") for i,text in enumerate(cases[group])]


def export(src,dst,scale):
    if scale.shape!=(4096,) or not np.all((scale>=.7)&(scale<=1.3)):
        raise ValueError("Invalid RMS scale")
    with src.open("rb") as original:
        prefix = original.read(8+4096*4)
        norm = np.fromfile(original,dtype="<f4",count=4096)
        if prefix[:8]!=b"DFQ4B16\n" or norm.size!=4096:
            raise ValueError("Expected compact Z-Lab draft")
        with dst.open("xb") as output:
            output.write(prefix)
            (norm*scale).astype("<f4").tofile(output)
            shutil.copyfileobj(original,output)


def collect(folder,items):
    folder.mkdir(parents=True,exist_ok=True)
    cmd,env = serving.server_command("proposer",True)
    cmd[0] = "out/collect_draft_long"
    env["HIDDEN"] = str(folder/"hidden.f32")
    with (folder/"generated.jsonl").open("x") as log,(folder/"scores.jsonl").open("x") as scores:
        subprocess.run(cmd,env=env,input="".join(json.dumps(r)+"\n" for r in items),
                       text=True,check=True,stdout=log,stderr=scores)


def unpack_head(path):
    from gguf import GGUFReader, dequantize
    reader = GGUFReader(serving.accelerate.model)
    head = next(t for t in reader.tensors if t.name=="output.weight")
    arr = np.lib.format.open_memmap(path,mode="w+",dtype="<f4",shape=(151936,4096))
    for i in range(0,len(arr),256):
        arr[i:i+256] = dequantize(head.data[i:i+256],head.tensor_type)
    arr.flush()


def screen(folder,generate):
    items = [r for r in development() if r["task"].startswith("validation/")]
    if generate:
        serving.reference(folder,items)
    replay(folder.parent)
    _,refs = serving.read(folder/"reference.jsonl")
    for ref in refs:
        serving.quality.compare(ref["dense"],ref["auto"])
    header,rows = serving.read(folder.parent/"generated.jsonl")
    serving.check_settings("proposer",header,rows)
    serving.compare(items,refs,rows[-len(items):])
    for name in ("proposer",*serving.calibration_drafts):
        if generate:
            serving.measure(folder/f"{name}.jsonl",name,items,True)
        run = serving.check(folder,name,items)
        print(serving.summary([run]))
        if name=="proposer":
            control = serving.pool([run])
        else:
            print(serving.accelerate.speedup(*control,*serving.pool([run])))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("collect","fit","screen","check"))
    parser.add_argument("--folder",type=Path,help="Replay a saved experiment instead of out/calibrate")
    args = parser.parse_args()
    if args.folder and args.action!="check":
        parser.error("--folder is for replay only")
    work = args.folder or Path("out/calibrate")
    if args.action=="collect":
        collect(work,development())
    elif args.action=="fit":
        unpack_head(work/"head.npy")
        fit(work,development())
        for penalty in versions[1:]:
            export(Path("out/dflash-b16.q4"),work/f"norm-{penalty}.q4",np.load(work/f"scale-{penalty}.npy"))
    else:
        screen(work/"validation",args.action=="screen")
