"""How much exact work disappears when using the most correlated row?"""
import json
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, names, root
from row_reuse import compare, matrix, operands, slots


def describe(atlas,slot,ids,path):
    w = matrix(atlas,ids)
    q = operands(atlas,ids)
    with np.load(path/f"{slot}.npz") as nearest:
        idx,cos = nearest["idx"],nearest["cos"]
    # Check returned cosines independently in double precision.
    for a in range(0,len(w),512):
        s = slice(a,a+512)
        u,v = w[s],w[idx[s]]
        def dot(x,y):
            return np.einsum("ij,ij->i",x,y,dtype="f8")
        d = np.sqrt(dot(u,u)*dot(v,v))
        exact = np.divide(dot(u,v),d,out=np.zeros_like(d),where=d>0)
        np.testing.assert_allclose(cos[s],exact,atol=2e-5)
    stats = compare(w,q,idx,cos)
    words = w.shape[1]//4
    assert np.all(stats["raw_words"]<=stats["affine_words"])
    assert np.all(stats["affine_words"]<=stats["independent_half_words"])
    assert np.all(stats["independent_half_words"]<=words)
    # Greedy disjoint pairs give a legal schedule. The unconstrained
    # per-row counts above charge nothing for cycles or conflicting matches.
    free = np.ones(len(w),bool)
    paired = np.zeros(len(w),bool)
    ranked = np.argsort(-stats["affine_words"],kind="stable")
    for i in ranked:
        if not stats["affine_words"][i]:
            break
        j = idx[i]
        if free[i] and free[j]:
            free[i] = free[j] = False
            paired[i] = True
    np.savez(path/f"pairs-{slot}.npz",paired=paired,**stats)
    rows = []
    start = 0
    for i in ids:
        m = atlas.index["weights"][i]
        end = start+m["rows"]
        s = slice(start,end)
        c = abs(cos[s])
        good = c>=.99
        saved = stats["affine_words"][s]
        best = start+int(saved.argmax())
        rows.append({"layer":1+slot//4 if slot<144 else None,"slot":slot,
            "kind":names[i%7] if i<252 else "head","type":m["type"],
            "rows":len(c),"words":len(c)*words,
            "abs_cosine":np.quantile(c,[0,.5,.9,.99,1]).tolist(),
            "above_90":int((c>=.9).sum()),"above_99":int(good.sum()),
            "above_99_words":int(good.sum()*words),
            "above_99_saved":int(saved[good].sum()),
            "identical_or_negated":int((stats["same_word"][s]==words).sum()),
            "half_saved_rows":int((saved>=words//2).sum()),
            "paired":int(paired[s].sum()),"paired_saved":int(saved[paired[s]].sum()),
            "best":{"row":best,"ref":int(idx[best]),"cos":float(cos[best]),"saved":int(saved.max())},
            **{k:int(a[s].sum()) for k,a in stats.items()}})
        start = end
    return rows


if __name__=="__main__":
    for model in map(Path,sys.argv[1:]):
        atlas = Atlas(model)
        path = root/"out"/(model.stem+"-neighbors")
        rows = []
        for slot,ids in slots():
            rows.extend(describe(atlas,slot,ids,path))
        assert len(rows)==253 and sum(r["words"] for r in rows)*4==7568097280
        for key in ("same_word","raw_words","affine_words","paired_saved","independent_half_words"):
            print(model.stem,key,sum(r[key] for r in rows)/sum(r["words"] for r in rows),flush=True)
        (root/f"out/{model.stem}-rows.json").write_text(json.dumps(rows,indent=2))
        del atlas
