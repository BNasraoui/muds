"""Search for repeated integer fragments by rearranging input coordinates."""
import ctypes as ct
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from projection_map import Atlas, root
from row_reuse import operands, slots
from subdots import census, dictionary


def search(q,width,span,trials,affine=False,pad=False):
    assert q.ndim==2 and q.dtype==np.int8 and span in (16,32) and q.shape[1]%span==0
    assert width in (4,8) and (not affine or width==4)
    f = ct.CDLL(str(root/"out/subdots.so")).dot_order
    f.argtypes = [ct.c_void_p]+[ct.c_int]*7+[ct.c_void_p]
    f.restype = None
    transposed = np.ascontiguousarray(q.T)
    order = np.empty(q.shape[1],"i4")
    f(transposed.ctypes.data,*q.shape,span,width,trials,int(affine),int(pad),order.ctypes.data)
    np.testing.assert_array_equal(np.sort(order.reshape(-1,span)).ravel(),np.arange(len(order)))
    return order


def layouts(q):
    normal = np.arange(q.shape[1]).reshape(-1,32)
    random = np.random.default_rng(1070).permuted(normal,axis=1)
    learned = search(q,8,32,768,pad=True)
    for name,p in (("identity",normal.ravel()),("random",random.ravel()),("learned",learned)):
        book = dictionary(np.ascontiguousarray(q[:,p]),8)
        book["coordinates"] = (p%32).astype("u1")
        yield name,book


def down_plan(q,order,fixed=False):
    """Share the four cheapest DP4A fragments, store the other four as Q5."""
    assert q.dtype==np.int8 and len(q)<=4096 and q.min()>=-16 and q.max()<16
    np.testing.assert_array_equal(np.sort(order.reshape(-1,32)).ravel(),np.arange(q.shape[1]))
    blocks = q.shape[1]//32
    groups = order.reshape(blocks,8,4).copy()
    refs = np.zeros((blocks,len(q)),"u8")
    starts = np.empty((blocks,5),"i4")
    words = []
    offset = 0
    for b,g in enumerate(groups):
        codes = np.ascontiguousarray(q[:,g]).view("u4").reshape(len(q),8)
        fragments = [np.unique(c,return_inverse=True,return_counts=True) for c in codes.T]
        rank = list(range(8)) if fixed else sorted(range(8),key=lambda i:len(fragments[i][0]))
        for j,i in enumerate(rank[:4]):
            values,ids,counts = fragments[i]
            sort = np.argsort(-counts,kind="stable")
            refs[b] |= np.argsort(sort)[ids].astype("u8")<<(12*j)
            starts[b,j] = offset
            words.append(values[sort])
            offset += len(values)
        starts[b,4] = offset
        groups[b] = g[rank]
    dense = np.ascontiguousarray(q[:,groups[:,4:].reshape(-1)].T.reshape(blocks,16,len(q)).transpose(0,2,1))
    low = (dense[:,:,:8]&15)|((dense[:,:,8:]&15)<<4)
    signs = np.packbits(dense<0,axis=2,bitorder="little").view("u2").reshape(blocks,len(q))
    return {"order":(groups.reshape(blocks,32)%32).astype("u1"),"starts":starts,"refs":refs,
            "low":low.view("u4"),"signs":signs,"words":np.concatenate(words).view("i1").reshape(-1,4)}


def build_down(model):
    atlas = Atlas(model)
    rows = json.loads((root/f"out/{model.stem}-subdots-order.json").read_text())
    plans = []
    for row in rows:
        slot = row["slot"]
        if slot not in (7,11):
            continue
        ids = dict(slots())[slot]
        assert atlas.index["weights"][ids[0]]["type"]=="q5_0"
        q = operands(atlas,ids)
        order = np.array(row["raw4"]["order"])+np.arange(q.shape[1])//32*32
        plan = down_plan(q,order)
        path = atlas.path/f"down-dots-{slot}.bin"
        with path.open("wb") as f:
            for key in ("order","starts","refs","low","signs","words"):
                plan[key].tofile(f)
        sizes = plan["starts"][:,4]-plan["starts"][:,0]
        print(slot,len(plan["words"]),np.percentile(sizes,[0,50,99,100]),path.stat().st_size,flush=True)
        plans.append({"file":str(path),"slot":slot,"entries":len(plan["words"])})
    (atlas.path/"down-dots.json").write_text(json.dumps(plans))


def all_fours(q,bits):
    assert bits in (4,5) and q.dtype==np.int8 and 4<=q.shape[1]<=32
    shifted = q.astype("i2")+(16 if bits==5 else 0)
    assert shifted.min()>=0 and shifted.max()<1<<bits
    data = np.ascontiguousarray(shifted.T,dtype="u1")
    groups = np.array(list(combinations(range(q.shape[1]),4)),"i4")
    costs = np.empty((len(groups),2),"i4")
    f = ct.CDLL(str(root/"out/subdots.so")).four_costs
    f.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
    f.restype = None
    f(data.ctypes.data,len(q),bits,groups.ctypes.data,len(groups),costs.ctypes.data)
    return groups,costs


def lower_bound(groups,costs):
    # Every partition pays for a group containing each coordinate, and
    # charging the whole group at each coordinate counts every cost 4x.
    minima = np.full((groups.max()+1,2),costs.max(),dtype="i4")
    for j in range(4):
        np.minimum.at(minima,groups[:,j],costs)
    return (minima.sum(0)+3)//4


def bounds(model):
    atlas = Atlas(model)
    rng = np.random.default_rng(1070)
    results = []
    for layer in (2,3,18,36):
        ids = dict(slots())[4*(layer-1)+2]
        bits = int(atlas.index["weights"][ids[0]]["type"][1])
        q = operands(atlas,ids)
        for b in rng.choice(128,2,replace=False).tolist():
            block = np.ascontiguousarray(q[:,32*b:32*b+32])
            groups,costs = all_fours(block,bits)
            minimum = lower_bound(groups,costs)
            orig,fit = [],[]
            for affine in (False,True):
                order = search(block,4,32,96,affine)
                for p,table in ((np.arange(32),orig),(order,fit)):
                    c = census(np.ascontiguousarray(block[:,p]),4,affine)
                    table.append(c["terms"]-c["global"])
            assert (minimum<=fit).all()
            terms = 8*len(q)
            results.append({"layer":layer,"block":b,"terms":terms,"original":orig,
                            "learned":fit,"lower_bound":minimum.tolist()})
            print(model.stem,layer,b,np.round(100*(1-np.array([orig,fit,minimum])/terms),3).tolist(),flush=True)
    (root/f"out/{model.stem}-subdots-bounds.json").write_text(json.dumps(results,indent=2))


def audit(model):
    atlas = Atlas(model)
    results = []
    baseline = json.loads((root/f"out/{model.stem}-subdots.json").read_text())
    target = root/f"out/{model.stem}-subdots-order.json"
    for slot in (6,70,10,14,18,68,69,71,7,142,3,11,15,19,27):
        q = operands(atlas,dict(slots())[slot])
        span = 16 if "q6_K" in baseline[slot]["bits"] else 32
        rng = np.random.default_rng(1070+slot)
        random = rng.permuted(np.arange(q.shape[1]).reshape(-1,span),axis=1).ravel()
        rec = {"slot":slot,"span":span,"trials":96}
        shuffled = np.ascontiguousarray(q[:,random])
        for width,affine in [(4,False),(4,True),(8,False)]:
            key = "affine4" if affine else f"raw{width}"
            order = search(q,width,span,rec["trials"],affine)
            after = np.ascontiguousarray(q[:,order])
            original = baseline[slot][key]
            learned = census(after,width,affine)
            assert learned["global"]>=original["global"]
            rec[key] = {"original":original,"random":census(shuffled,width,affine),"learned":learned,
                        "order":(order%span).tolist()}
        print(model.stem,slot,[[round(rec[key][variant]["global"]*100/rec[key][variant]["terms"],3)
                               for variant in ("original","random","learned")]
                               for key in ("raw4","affine4","raw8")],flush=True)
        results.append(rec)
    target.write_text(json.dumps(results))


if __name__=="__main__":
    for model in (Path(s) for s in sys.argv[1:] if not s.startswith("--")):
        if "--down" in sys.argv:
            build_down(model)
        elif "--bounds" in sys.argv:
            bounds(model)
        else:
            audit(model)
