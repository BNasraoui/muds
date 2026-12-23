"""Choose candidate row references using weights only; no activation fitting."""
import ctypes as ct
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, norm, root

fields = ("same_scalar","same_word","affine_words","affine_groups","raw_words","independent_half_words")


def corrections(parent,child):
    """One mask/sign/offset/pointer per 32 codes, plus nonzero DP4A words."""
    rows = len(parent)
    best = np.zeros(len(parent.ravel())//32,"i1")
    sign = np.ones_like(best)
    offset = np.zeros_like(best)
    for s in (1,-1):
        words = (child-s*parent).reshape(-1,8,4)
        flat = (words==words[:,:,:1]).all(2)
        for j in range(8):
            v = words[:,j,0]
            count = ((words[:,:,0]==v[:,None]) & flat).sum(1)
            take = count>best
            best[take],sign[take],offset[take] = count[take],s,v[take]
    diff = child.reshape(-1,32)-sign[:,None]*parent.reshape(-1,32)-offset[:,None]
    assert offset.min()>=-32 and offset.max()<=31
    stream = diff.view("u4").reshape(rows,-1)
    live = (stream!=0).reshape(-1,8)
    np.testing.assert_array_equal(live.sum(1),8-best)
    mask = np.packbits(live,axis=1,bitorder="little").ravel().astype("u4")
    header = mask | ((offset.astype("i4")+32).astype("u4")<<8) | ((sign<0).astype("u4")<<14)
    counts = (8-best).reshape(rows,-1).astype("u4")
    header = header.reshape(rows,-1) | ((counts.cumsum(1,dtype="u4")-counts)<<16)
    return header,stream[stream!=0]


def compare(w,q,idx,cos):
    n,cols = w.shape
    assert cols%32==0 and q.shape==w.shape and idx.shape==cos.shape==(n,)
    assert ((idx>=0)&(idx<n)).all()
    lib = ct.CDLL(str(root/"out/row_stats.so"))
    f = lib.row_stats
    f.argtypes = [ct.c_void_p]*4+[ct.c_int,ct.c_int,ct.c_void_p]
    f.restype = None
    args = [np.ascontiguousarray(a,dtype=t) for a,t in zip((w,q,idx,cos),("f4","i1","i4","f4"))]
    data = np.empty((n,len(fields)),"i4")
    f(*(a.ctypes.data for a in args),n,cols,data.ctypes.data)
    return dict(zip(fields,data.T,strict=True))


def operands(atlas,ids):
    meta = [atlas.index["weights"][i] for i in ids]
    data = np.empty((sum(m["rows"] for m in meta),meta[0]["cols"]),"i1")
    f = ct.CDLL(str(root/"out/row_stats.so")).decode_codes
    f.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
    f.restype = None
    start = 0
    for m in meta:
        end = start+m["rows"]
        bits = {"q4_K":4,"q5_0":5,"q6_K":6}[m["type"]]
        f(atlas.file.ctypes.data+m["offset"],bits,data[start:end].size,data[start:end].ctypes.data)
        start = end
    return data


def nearest(w,tile=2048):
    assert w.flags.c_contiguous and w.dtype==np.float32 and len(w)>1 and tile>0
    lib = ct.CDLL(str(root/"out/row_search.so"))
    f = lib.search_rows
    f.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    lengths = norm(w)
    inv = np.divide(1.,lengths,out=np.zeros_like(lengths),where=lengths>0).astype("f4")
    idx = np.empty(len(w),"i4")
    cos = np.empty(len(w),"f4")
    if f(w.ctypes.data,inv.ctypes.data,*w.shape,min(len(w),tile),idx.ctypes.data,cos.ctypes.data):
        raise RuntimeError("GPU row search failed")
    assert ((idx>=0)&(idx<len(w))&(idx!=np.arange(len(w)))).all()
    assert np.isfinite(cos).all() and abs(cos).max()<1.0001
    return idx,cos


def slots():
    for l in range(36):
        for j,ids in enumerate(((0,1,2),(3,),(4,5),(6,))):
            yield 4*l+j,[7*l+i for i in ids]
    yield 144,[252]


def matrix(atlas,ids):
    if len(ids)==1:
        return atlas.weights(ids[0])
    return np.concatenate([atlas.weights(i) for i in ids])


if __name__=="__main__":
    for model in map(Path,sys.argv[1:]):
        atlas = Atlas(model)
        path = root/"out"/(model.stem+"-neighbors")
        path.mkdir(exist_ok=True)
        for slot,ids in slots():
            idx,cos = nearest(matrix(atlas,ids))
            np.savez(path/f"{slot}.npz",idx=idx,cos=cos)
            if slot%16==0 or slot==144:
                print(model.name,slot,"max abs cosine",abs(cos).max(),flush=True)
        del atlas
