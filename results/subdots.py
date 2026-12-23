"""Census of reusable integer subexpressions in Micro's actual DP4A order."""
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, root
from row_reuse import operands, slots

keys = ("zero","constant","tile2","tile8","tile32","tile128","tile1024","global",
        "top1","top8","top32","top256","fits8","fits16")


def census(q,width,affine=False):
    assert q.dtype==np.int8 and q.ndim==2 and q.flags.c_contiguous
    assert width in (4,8) and q.shape[1]%width==0
    packed = np.ascontiguousarray(q.view(f"u{width}").T)
    f = ct.CDLL(str(root/"out/subdots.so")).subdots
    f.argtypes = [ct.c_void_p]+[ct.c_int]*4+[ct.c_void_p]
    f.restype = None
    result = np.zeros(len(keys),"i8")
    f(packed.ctypes.data,len(q),len(packed),width,int(affine),result.ctypes.data)
    return dict(zip(keys,result.tolist(),strict=True),terms=packed.size,positions=len(packed))


def rank_rows(q):
    # Mean log frequency of the row's 8-code fragments, using every
    # position. The same order is used for the different dictionary widths.
    score = np.zeros(len(q))
    for v in np.ascontiguousarray(q.view("u8").T):
        _,ids,counts = np.unique(v,return_inverse=True,return_counts=True)
        score += np.log2(counts[ids])
    return np.argsort(-score,kind="stable")


def packed_pairs(q):
    """Match the two DP4A operands sharing a low-nibble plane in project8."""
    groups = q.reshape(len(q),-1,2,4,4)
    return np.ascontiguousarray(groups.swapaxes(2,3)).reshape(q.shape)


def packing_control(atlas):
    # Omit Q6 rows: their two operands belong to different scaled sums.
    rows = []
    for slot,ids in slots():
        ids = [i for i in ids if atlas.index["weights"][i]["type"]!="q6_K"]
        if ids:
            q = operands(atlas,ids)
            rows.append({"slot":slot,"adjacent":census(q,8),"packed":census(packed_pairs(q),8)})
    return rows


def dictionary(q,width):
    """Index one exact codebook per aligned fragment, padded to whole warps."""
    assert q.dtype==np.int8 and width in (4,8,16,32) and q.shape[1]%32==0
    pieces = 32//width
    raw = np.ascontiguousarray(q.view(f"V{width}").T)
    indices = np.empty(raw.shape,dtype="u2")
    table,base,warp = [],[],[]
    unique = offset = 0
    for k,v in enumerate(raw):
        if k%pieces==0:
            base.append(offset)
        values,ids,counts = np.unique(v,return_inverse=True,return_counts=True)
        order = np.argsort(-counts,kind="stable")
        local = offset-base[-1]
        if local+len(order)>65536:
            raise ValueError("Group exceeds 16-bit table range")
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        indices[k] = local+inverse[ids]
        size = (len(order)+31)//32*32
        data = np.zeros((size,width),"i1")
        data[:len(order)] = values[order].view("i1").reshape(-1,width)
        table.append(data)
        warp.extend([k]*(size//32))
        unique += len(order)
        offset += size
    return {"base":np.array(base,"u4"),"index":np.ascontiguousarray(indices.T),
            "warp":np.array(warp,"u4"),"data":np.concatenate(table),"unique":unique}


if __name__=="__main__":
    for model in (Path(s) for s in sys.argv[1:] if s!="--packed"):
        atlas = Atlas(model)
        if "--packed" in sys.argv:
            rows = packing_control(atlas)
            (root/f"out/{model.stem}-subdots-packed.json").write_text(json.dumps(rows,indent=2))
            for key in ("adjacent","packed"):
                total = sum(r[key]["terms"] for r in rows)
                print(model.stem,key,total,sum(r[key]["global"] for r in rows)/total,flush=True)
            del atlas
            continue
        rows = []
        for slot,ids in slots():
            q = operands(atlas,ids)
            row = {"slot":slot,"rows":len(q),"cols":q.shape[1],
                   "bits":[atlas.index["weights"][i]["type"] for i in ids]}
            for width in (4,8):
                for affine in (False,True):
                    r = census(q,width,affine)
                    assert r["tile2"]<=r["tile8"]<=r["tile32"]<=r["tile128"]<=r["tile1024"]<=r["global"]
                    assert r["top1"]<=r["top8"]<=r["top32"]<=r["top256"]<=r["terms"]
                    row[("affine" if affine else "raw")+str(width)] = r
                assert row[f"affine{width}"]["global"]>=row[f"raw{width}"]["global"]
            rows.append(row)
            del q
        for key in ("raw4","raw8","affine4","affine8"):
            total = sum(r[key]["terms"] for r in rows)
            print(model.stem,key,{k:round(sum(r[key][k] for r in rows)*100/total,3)
                  for k in keys[:-2]},flush=True)
        (root/f"out/{model.stem}-subdots.json").write_text(json.dumps(rows,indent=2))
        del atlas
