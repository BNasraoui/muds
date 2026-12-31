"""Build frozen tables, then exercise GPU subexpression reuse against Micro."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, root
from row_reuse import operands
from subdots import dictionary, rank_rows

out = root/"out"
cases = json.loads((out/"Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"][:-1]


def build(model,reorder):
    from dot_order import layouts

    atlas = Atlas(model)
    plans = []
    for layer,tests in [(2,[(4,4096),(8,2048),(8,2560),(8,4096),(8,6144),(16,2048),(16,4096),(32,2048)]),
                        (5,[(8,2048),(16,2048)])]:
        q = operands(atlas,[7*(layer-1)+i for i in (4,5)])
        order = rank_rows(q)
        for width,n in tests:
            if reorder and (width!=8 or n!=(4096 if layer==2 else 2048)):
                continue
            subset = q[order[:n]]
            # Keep the dense rows in original order before the table rows.
            permutation = np.r_[np.sort(order[n:]),order[:n]].astype("i4")
            variants = layouts(subset) if reorder else [("",dictionary(subset,width))]
            for name,book in variants:
                suffix = "-"+name if name else ""
                file = atlas.path/f"dots-{layer}-{width}-{n}{suffix}.bin"
                with file.open("wb") as f:
                    permutation.tofile(f)
                    for key in ("base","index","warp","data"):
                        book[key].tofile(f)
                    if name in ("learned","random"):
                        book["coordinates"].tofile(f)
                plans.append({"layer":layer,"width":width,"n":n,"entries":len(book["data"]),
                              "unique":book["unique"],"file":str(file),"layout":name})
                if reorder:
                    sizes = np.diff(np.append(book["base"],len(book["data"])))
                    print(model.name,layer,name,book["unique"],len(book["data"]),sizes.max(),flush=True)
    (atlas.path/("dots-order.json" if reorder else "dots.json")).write_text(json.dumps(plans))


def run(model,graph,mode,winners_only):
    atlas = Atlas(model)
    plans = json.loads((atlas.path/("dots-order.json" if mode=="reorder" else "dots.json")).read_text())
    shared,overlap,compact = mode!="bench",mode=="overlap",mode in ("compact","reorder")
    target = out/f"{model.stem}-subdots-{mode}.json"
    if shared:
        plans = [p for p in plans if p["n"]<=4096]
    if overlap:
        plans = [p for p in plans if p["width"] in (8,16)]
    if compact:
        plans = [p for p in plans if p["width"]==8]
    else:
        plans = [p for p in plans if p["n"]!=2560]
    if graph:
        stats = json.loads(target.read_text())["subdots"]
        selected = []
        threshold = .99 if winners_only else 1.01
        for layer in sorted({p["layer"] for p in plans}):
            # Measure near-ties in a full graph as well: isolated timing
            # doesn't include the surrounding kernels' cache effects.
            candidates = [(s["dense_us"]-s["reuse_us"],p) for s,p in zip(stats,plans,strict=True)
                          if p["layer"]==layer and s["reuse_us"]<=threshold*s["dense_us"]
                          and (mode!="reorder" or p["layout"]=="learned")]
            if candidates:
                selected.append(max(candidates,key=lambda t:t[0])[1])
        if not selected:
            print(model.name,"no plan met the timing threshold")
            return
        plans = selected
        suffix = "winners" if winners_only else "decode"
        if mode=="reorder":
            suffix = "reorder-"+suffix
        target = out/f"{model.stem}-subdots-{suffix}.json"
    request = {"cases":cases,"rows":str(atlas.path),"fit":atlas.fit,"count":atlas.nat+512,
               "books":plans,"graph":graph,"shared":shared,"overlap":overlap,"compact":compact}
    raw = subprocess.check_output([out/"row_bench",model],input=json.dumps(request),text=True)
    result = json.loads(raw)
    if graph:
        assert result["graph"]["verified_logits"]==288*151936
        print(model.name,{k:v for k,v in result["graph"].items() if k!="paired_savings_us"})
    else:
        for p,s in zip(plans,result["subdots"],strict=True):
            assert s["shared"]==shared and s["overlap"]==overlap and s["compact"]==compact
            assert all(s[k]==p[k] for k in ("width","layer","n","entries","unique"))
            assert s["layout"]==p.get("layout","")
            assert s["checked"]==4075*24576 and s["saved_words"]==(p["n"]*4096-p["entries"]*p["width"])//4
            print(model.name,p["layer"],p["width"],p["n"],s["layout"],s["saved_words"],
                  round(s["dense_us"],2),round(s["reuse_us"],2),flush=True)
    target.write_text(raw)


def down(model,packed):
    atlas = Atlas(model)
    plans = json.loads((atlas.path/"down-dots.json").read_text())
    request = {"cases":cases,"rows":str(atlas.path),"fit":atlas.fit,"count":atlas.nat+512,
               "down_books":plans,"packed":packed}
    raw = subprocess.check_output([out/"row_bench",model],input=json.dumps(request),text=True)
    result = json.loads(raw)
    for p,r in zip(plans,result["down_books"],strict=True):
        assert r.get("packed",False)==packed
        assert r["checked"]==4075*4096 and r["slot"]==p["slot"]
        assert r["saved_words"]==4096*384*4-p["entries"]
        print(model.name,r["slot"],r["saved_words"],r["dense_us"],r["reuse_us"])
    suffix = "down-packed" if packed else "down"
    (out/f"{model.stem}-subdots-{suffix}.json").write_text(raw)


if __name__=="__main__":
    for model in (Path(s) for s in sys.argv[1:] if not s.startswith("--")):
        if "--down" in sys.argv:
            down(model,"--packed" in sys.argv)
        elif "--build" in sys.argv:
            build(model,"--reorder" in sys.argv)
        else:
            mode = next((k for k in ("reorder","compact","overlap","shared") if "--"+k in sys.argv),"bench")
            winners = "--winners" in sys.argv
            run(model,"--graph" in sys.argv or winners,mode,winners)
