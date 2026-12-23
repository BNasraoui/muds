"""Offline atlas of the GGUF weights and Micro's scaled DP4A inputs.

Rank on weights or the fit split, then score frozen coordinates on the
challenge. The two oracle screens measure opportunity, not execution time.
"""
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np
from screen import product_bound

root = Path(__file__).resolve().parents[1]
block = np.dtype([("scale","<f4"),("q","i1",32)])
names = ("q","k","v","o","gate","up","down")


def fractions(a):
    # Equal weight per nonzero row (or per nonzero token), even if some
    # have extreme norms. Zero rows contribute no mass.
    sq = np.square(a)
    norm = sq.sum(axis=1,keepdims=True,dtype="f8")
    sq /= np.where(norm>0,norm,1.)
    return sq.mean(axis=0,dtype="f8")


def top(a):
    return np.argsort(-a,kind="stable")[:128]


def norm(a):
    return np.sqrt(np.einsum("ij,ij->i",a,a,dtype="f8"))


def split(a,cols):
    # All arithmetic here is diagnostic. Use double for the subtraction,
    # which can otherwise lose a small residual when a row is concentrated.
    part = np.ascontiguousarray(a[:,cols])
    full = norm(a)
    tail = np.sqrt(np.maximum(0.,full**2-norm(part)**2))
    return part,tail.astype("f4"),full.astype("f4")


def dot_bounds(xs,ws):
    x,rx,nx = xs
    w,rw,nw = ws
    center = x @ w.T
    radius = (1.001*rx[:,None])*rw + (.0001*nx[:,None])*nw + 1e-20
    return center,radius


def interval(x,w,cols):
    return dot_bounds(split(x,cols),split(w,cols))


def ff_screen(x,g,u,cols,peak):
    xs = split(x,cols)
    gs,us = split(g,cols),split(u,cols)
    result = np.zeros(peak.shape,dtype=bool)
    # Exclude impossible candidates without a GEMM. Even with maximally
    # negative partial dot, h >= rx*rg - ||x_S||*||g_S||. If that already
    # exceeds zero, both upper bounds used by product_bound are at least
    # min(.279, rx*rg). The up bound is at least rx*ru.
    lower = xs[1].min()
    dg = lower*gs[1]
    impossible = ((dg > norm(xs[0]).max()*norm(gs[0])) &
                  (np.minimum(.279,dg)*lower*us[1] > peak.max()/255))
    ids = np.flatnonzero(~impossible)
    if not len(ids):
        return result
    gs,us = [tuple(a[ids] for a in v) for v in (gs,us)]
    for i in range(0,len(x),128):
        s = slice(i,i+128)
        vec = tuple(a[s] for a in xs)
        a,da = dot_bounds(vec,gs)
        b,db = dot_bounds(vec,us)
        result[s,ids] = product_bound(a-da,a+da,np.abs(b)+db)<peak[s,ids]/256
    return result


def vocab_screen(x,w,cols,best):
    xs,ws = split(x,cols),split(w,cols)
    counts = np.zeros(len(x),dtype="i8")
    possible = xs[1].min()*ws[1]-norm(xs[0]).max()*norm(ws[0]) < best.max()+1e-5
    if possible.any():
        ws = tuple(a[possible] for a in ws)
        for i in range(0,len(x),128):
            s = slice(i,i+128)
            a,d = dot_bounds(tuple(v[s] for v in xs),ws)
            counts[s] = (a+d < best[s,None]).sum(1)
    return counts


class Atlas:
    def __init__(self,model):
        self.path = root/"out"/(model.stem+"-map")
        self.index = json.loads((self.path/"index.json").read_text())
        self.file = np.memmap(model,"u1","r")
        self.lib = ct.CDLL(str(root/"out/lib/libggml-base.so.0"))
        cases = self.index["cases"]
        self.fit = sum(c["steps"] for c in cases if c["category"]=="fit")
        self.nat = sum(c["steps"] for c in cases if c["category"] not in ("fit","random"))
        self.count = len(self.index["max_logits"])
        assert self.count==self.fit+self.nat+512
        self.labels = np.repeat([c["category"] for c in cases],[c["steps"] for c in cases])[self.fit:]
        self.rows = []
        self.screens = []

    def weights(self,i):
        meta = self.index["weights"][i]
        kind = meta["type"].lower().replace("_k","_K")
        size = {"q4_K":(256,144),"q5_0":(32,22),"q6_K":(256,210)}
        group,bytes_per = size[kind]
        n = meta["rows"]*meta["cols"]
        assert n%group==0 and 0<=meta["offset"]<=self.file.size-n//group*bytes_per
        convert = getattr(self.lib,"dequantize_row_"+kind)
        convert.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int64]
        convert.restype = None
        out = np.empty((meta["rows"],meta["cols"]),"f4")
        convert(self.file.ctypes.data+meta["offset"],out.ctypes.data,n)
        return out

    def inputs(self,slot):
        data = np.memmap(self.path/str(slot),block,"r").reshape(self.count,-1)
        x = (data["q"]*data["scale"][:,:,None]).reshape(self.count,-1)
        return x,data

    def record(self,i,x,w):
        meta = self.index["weights"][i]
        assert x.shape[1]==w.shape[1]
        # Chunk the untied head rather than building a second 2.5 GB array.
        mass = sum(len(a)*fractions(a) for a in np.array_split(w,max(1,len(w)//4096)))/len(w)
        fit = fractions(x[:self.fit])
        ev = x[self.fit:]
        natural = fractions(ev[:self.nat])
        stress = fractions(ev[self.nat:])
        wc,xc,jc = [top(a) for a in (mass,fit,mass*fit)]
        row = {"layer": i//7+1 if i<252 else None, "kind": names[i%7] if i<252 else "head",
               "tensor":meta["name"],"type":meta["type"],"cols":w.shape[1],"rows":len(w)}
        for tag,idx in (("weight",wc),("input",xc),("joint",jc)):
            row[tag] = {"top32":idx[:32].tolist()}
            for k in (32,128):
                cols = idx[:k]
                row[tag][str(k)] = {key:float(p[cols].sum()) for key,p in
                    (("w",mass),("fit",fit),("x",natural),("random",stress))}
        covered = (norm(w[:,wc[:32]])/np.maximum(norm(w),1e-30))**2
        row["weight"]["row_quantiles"] = np.quantile(covered,[.1,.5,.9,.99]).tolist()
        row["weight"]["rows_above_90pct"] = int((covered>.9).sum())
        self.rows.append(row)
        return jc

    def counts(self,counts,rows):
        return {key: {"skips":int(counts[m].sum()),"total":int(m.sum())*rows}
                for key,m in [("natural",self.labels!="random")]+
                [(str(k),self.labels==k) for k in np.unique(self.labels)]}

    def layer(self,l):
        for i in range(7):
            if i not in (1,2,5):
                x,_ = self.inputs(4*l+(0,0,0,1,2,2,3)[i])
            w = self.weights(7*l+i)
            jc = self.record(7*l+i,x,w)
            if i==4:
                gate,cols = w,jc
            if i==5:
                _,down = self.inputs(4*l+3)
                down = down[self.fit:]
                peak = np.repeat(down["scale"]*127,32,axis=1)
                z = down["q"].reshape(len(down),-1)
                result = {"layer":l+1,"zero_bytes":int((z[:self.nat]==0).sum())}
                for k in (32,128):
                    skip = ff_screen(x[self.fit:],gate,w,cols[:k],peak)
                    if np.any(z[skip]):
                        raise ValueError(f"Nonzero skip at layer {l+1}")
                    result[str(k)] = self.counts(skip.sum(axis=1),len(w))
                self.screens.append(result)

    def run(self):
        for l in range(36):
            self.layer(l)
            s = self.screens[-1]
            print(self.path.name,l+1,"32/128 opportunities",s["32"]["natural"]["skips"],
                  s["128"]["natural"]["skips"],flush=True)
        x,_ = self.inputs(144)
        w = self.weights(252)
        jc = self.record(252,x,w)
        best = np.asarray(self.index["max_logits"],"f4")[self.fit:]
        head = {str(k):self.counts(vocab_screen(x[self.fit:],w,jc[:k],best),len(w))
                for k in (32,128)}
        return {"fit":self.fit,"natural":self.nat,"random":512,"matrices":self.rows,
                "checked_logits":self.index["checked_logits"],"ff_oracle":self.screens,
                "head_oracle":head}


if __name__ == "__main__":
    for model in map(Path,sys.argv[1:]):
        atlas = Atlas(model)
        result = atlas.run()
        atlas.path.with_suffix(".json").write_text(json.dumps(result,allow_nan=False))
        del atlas
