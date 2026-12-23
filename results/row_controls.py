"""Control for constant codes and for incidental agreement in other rows."""
import json
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, root
from row_reuse import compare, matrix, operands

for model in map(Path,sys.argv[1:]):
    atlas = Atlas(model)
    path = root/"out"/(model.stem+"-neighbors")
    output = []
    rng = np.random.default_rng(1070)
    for l in (2,3,4,5,7,18,36):
        slot = (l-1)*4+2
        ids = [7*(l-1)+4,7*(l-1)+5]
        w,q = matrix(atlas,ids),operands(atlas,ids)
        n = len(w)
        with np.load(path/f"{slot}.npz") as info:
            idx,cos = info["idx"],info["cos"]
        random = (np.arange(n)+rng.integers(1,n,size=n))%n
        near = compare(w,q,idx,cos)["affine_words"]
        other = compare(w,q,random,cos)["affine_words"]
        # Add a synthetic zero row so the baseline gets to choose the
        # best offset for each block without evaluating any parent row.
        zero = compare(np.zeros((n+1,4096),"f4"),np.vstack((q,np.zeros_like(q[0]))),
                       np.full(n+1,n,"i4"),np.ones(n+1,"f4"))["affine_words"][:n]
        with np.load(path/f"pairs-{slot}.npz") as info:
            np.testing.assert_array_equal(near,info["affine_words"])
            paired = info["paired"]
        report = {"layer":l,"words":n*1024,"near":int(near.sum()),"random":int(other.sum()),
                  "zero":int(zero.sum()),"paired":int(near[paired].sum()),
                  "increment_over_zero":int(np.maximum(near-zero,0)[paired].sum())}
        output.append(report)
        print(model.name,l,{k:round(100*report[k]/report["words"],3)
              for k in ("near","random","zero","paired","increment_over_zero")},flush=True)
    (root/f"out/{model.stem}-row-controls.json").write_text(json.dumps(output,indent=2))
    del atlas
