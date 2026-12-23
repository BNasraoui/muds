"""Distinguish coincidental code collisions from within-row structure."""
import json
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, root
from row_reuse import operands
from subdots import census, rank_rows


def measure(q):
    return {str(k):census(q,k) for k in (4,8)}


def control(atlas,layer):
    q = operands(atlas,[7*(layer-1)+i for i in (4,5)])
    rng = np.random.default_rng(1070+layer)
    # Preserve the exact marginal histogram of every scalar column but
    # destroy the association between codes in one fragment. Rerank the
    # control as well, giving it the same opportunity to select hot rows.
    mix = np.ascontiguousarray(q.T)
    for column in mix:
        rng.shuffle(column)
    shuffled = np.ascontiguousarray(mix.T)
    np.testing.assert_array_equal(np.sort(q,axis=0),np.sort(shuffled,axis=0))
    result = {"layer":layer,"shuffled":measure(shuffled)}
    for name,x in (("original",q),("shuffled",shuffled)):
        result[name+"_ranked"] = measure(x[rank_rows(x)[:4096]])
        result[name+"_random"] = measure(x[rng.choice(len(x),4096,replace=False)])
    return result


if __name__=="__main__":
    for model in map(Path,sys.argv[1:]):
        atlas = Atlas(model)
        results = [control(atlas,l) for l in (2,5,18)]
        for r in results:
            print(model.stem,r["layer"],{k:[round(100*m["global"]/m["terms"],2) for m in v.values()]
                                         for k,v in r.items() if k!="layer"},flush=True)
        (root/f"out/{model.stem}-subdots-controls.json").write_text(json.dumps(results,indent=2))
        del atlas
