"""Compare a shared residual-coordinate set to local lists frozen on Q4."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from projection_map import block, fractions, top

out = Path(__file__).resolve().parents[3]/"out"


def shared(rows):
    counts = Counter(c for r in rows if r["kind"] in ("q","gate") for c in r["input"]["top32"])
    return sorted(counts.items(),key=lambda pair:(-pair[1],pair[0]))


def sites(name):
    path = out/f"Qwen3-8B-{name}-map"
    cases = json.loads((path/"index.json").read_text())["cases"]
    labels = np.repeat([r["category"] for r in cases],[r["steps"] for r in cases])
    histories = json.loads((out/"Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"][:-1]
    position = np.concatenate([np.arange(r["steps"]) for r in histories])
    prompt = np.repeat([r["input"] for r in histories],[r["steps"] for r in histories])
    rows = []
    for slot in range(0,144,2):
        data = np.memmap(path/str(slot),block,"r").reshape(len(labels),128)
        x = (data["q"]*data["scale"][:,:,None]).reshape(len(labels),4096)
        fit = top(fractions(x[labels=="fit"]))[:32]
        row = {"layer":slot//4+1, "kind":"gate" if slot%4 else "q", "input":{"top32":fit.tolist()}}
        natural = x[(labels!="fit") & (labels!="random")]
        row["natural"] = fractions(natural)
        row["first"] = fractions(natural[position==0])
        row["answers"] = fractions(natural[position>=prompt])
        row["random"] = fractions(x[labels=="random"])
        rows.append(row)
    return rows


if __name__=="__main__":
    q4 = sites("Q4_K_M")
    common = shared(q4)[:32]
    cols = [i for i,_ in common]
    result = {"common":common}
    print("32 most frequent coordinates and counts:",common)
    for name,rows in [("Q4_K_M",q4),("Q5_0",sites("Q5_0"))]:
        sites_out = []
        for ref,r in zip(q4,rows,strict=True):
            local = ref["input"]["top32"]
            item = {"layer":r["layer"],"kind":r["kind"],
                    "overlap":len(set(local)&set(r["input"]["top32"]))}
            for split in ("natural","random","first","answers"):
                item[split] = {"common":float(r[split][cols].sum()),"local":float(r[split][local].sum())}
            sites_out.append(item)
        result[name] = sites_out
        for kind in ("q","gate"):
            subset = [s for s in sites_out if s["kind"]==kind]
            print(name,kind,"mean overlap",np.mean([s["overlap"] for s in subset]))
            for split in ("natural","random","first","answers"):
                print(split, {k:float(np.mean([s[split][k] for s in subset])) for k in ("common","local")})
    (out/"projection-recurrence.json").write_text(json.dumps(result,indent=2))
