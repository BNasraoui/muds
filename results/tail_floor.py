"""How narrow can a single Cauchy–Schwarz interval be for a raw FP32 dot?

Let even the weight row and input independently discard their own largest
128 coordinates. The product of the smallest remaining norm ratios is a
floor on radius / (||x|| ||w||) for any shared set of <=128 coordinates.
This only tests direct rounding of exposed dots, not subsequent nonlinearities.
"""
import json
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, names


def min_tail(a,k):
    smallest = 1.
    for start in range(0,len(a),512):
        sq = np.square(a[start:start+512])
        sq.partition(-k,axis=1)
        total = sq.sum(axis=1,dtype="f8")
        if not (total>0).all():
            raise ValueError("Zero or invalid vector; check separately")
        remaining = sq[:,:-k].sum(axis=1,dtype="f8")
        smallest = min(smallest,float(np.min(remaining/total)))
    return smallest**.5


if __name__=="__main__":
    for model in map(Path,sys.argv[1:]):
        atlas = Atlas(model)
        floors = []
        for l in range(36):
            for i in (0,1,2,3,6):
                if i not in (1,2):
                    x,_ = atlas.inputs(l*4+{0:0,3:1,6:3}[i])
                    rx = min_tail(x[atlas.fit:],128)
                rw = min_tail(atlas.weights(7*l+i),128)
                floors.append({"layer":l+1,"kind":names[i],"x_tail":rx,"w_tail":rw,"floor":rx*rw})
        print(model.name,min(floors,key=lambda r:r["floor"]),flush=True)
        atlas.path.with_name(model.stem+"-tail.json").write_text(json.dumps(floors,indent=2))
        del atlas
