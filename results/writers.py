"""Follow residual writes behind an extreme first-position concentration.

These are dequantized FP32 reconstructions of the O and down updates, not
bit-level reproductions of the GPU's accumulation order or full residual.
"""
import json
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, norm, root


def measure(atlas):
    history = json.loads((root/"out/Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"][:-1]
    position = np.concatenate([np.arange(r["steps"]) for r in history])
    answer = position>=np.repeat([r["input"] for r in history],[r["steps"] for r in history])
    assert len(position)==atlas.nat and answer.sum()==1702
    records = []
    for l in range(36):
        for slot,i,kind in [(1,3,"o"),(3,6,"down")]:
            x,_ = atlas.inputs(4*l+slot)
            x = x[atlas.fit:]
            w = atlas.weights(7*l+i)
            write = w @ x[0]
            peak = int(np.argmax(np.abs(write)))
            assert np.array_equal(x[:atlas.nat][position==0],np.broadcast_to(x[0],(36,x.shape[1])))
            row_norm = norm(w)
            records.append({"layer":l+1,"kind":kind,"first_max_coord":peak,"first_write":float(write[peak]),
                            "median_row_norm":float(np.median(row_norm)),"tracked":[]})
            for c in (2276,233):
                y = x @ w[c]
                target = np.abs(y[:atlas.nat][answer])
                records[-1]["tracked"].append({"coord":c,"row_norm":float(row_norm[c]),
                    "first":float(y[0]),"random_first":float(y[atlas.nat]),
                    "answer_abs_median":float(np.median(target)),"answer_abs_max":float(target.max())})
    return records


if __name__=="__main__":
    for model in map(Path,sys.argv[1:]):
        atlas = Atlas(model)
        records = measure(atlas)
        print(model.stem,sorted(records,key=lambda r:-abs(r["first_write"]))[:3],flush=True)
        (root/f"out/{model.stem}-writers.json").write_text(json.dumps(records,indent=2))
        del atlas
