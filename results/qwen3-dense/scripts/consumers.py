"""Audit the consumers of residual writes and last-layer query vectors."""
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from projection_map import block, root
from reversals import masks

out = root/"out"


def needed(n,predict,verify):
    return n if verify else int(predict)


def query_macs(n,predict,verify):
    return (n-needed(n,predict,verify))*4096**2


def queries(model):
    cases = json.loads((out/"Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"]
    raw = subprocess.check_output([out/"queries",model],input=json.dumps(cases),text=True)
    report = json.loads(raw)
    checks = report["checks"]
    for case,r in zip(cases,checks,strict=True):
        assert r["n"]==case["steps"] and r["skipped"]==r["n"]-1
        assert r["kv"]==r["n"]*2048 and r["logits"]==9*151936
    report["saved_macs"] = sum(query_macs(r["n"],True,False) for r in checks)
    print(model.stem,sum(r["skipped"] for r in checks),"unused query vectors",
          report["saved_macs"],"MACs",sum(r["kv"] for r in checks),"KV",
          sum(r["logits"] for r in checks),"logits matched",flush=True)
    for r in report["timed"]:
        assert r["skipped"]*4096**2==query_macs(r["n"],r["predict"],False)
        print(r["n"],r["predict"],*[round(statistics.median(r[k]),2)
                                  for k in ("dense_us","live_us")],flush=True)
    (out/f"{model.stem}-consumers-queries.json").write_text(json.dumps(report,indent=2))


def pack_reference(x,gain):
    """CPU illustration of dependencies; the full audit uses the CUDA reduction."""
    inv = 1/np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True)+np.float32(1e-6))
    v = x*inv*gain
    peak = abs(v).max(2)
    result = np.empty(peak.shape,block)
    result["scale"] = peak/127
    mult = np.divide(127,peak,out=np.zeros_like(peak),where=peak!=0)
    result["q"] = np.rint(v*mult[:,:,None])
    return result


def residual(model):
    path = out/(model.stem+"-map")
    cases = json.loads((path/"index.json").read_text())["cases"]
    split = masks(cases)
    keys = ["bytes","words","octets","groups","packed_words","packed_octets","packed_groups",
            "same_inv_words","same_inv_octets","same_inv_groups","unchanged"]
    raw = subprocess.check_output([out/"consumers",model,path],input=json.dumps(cases).encode())
    counts = np.frombuffer(raw,"i4").reshape(4543,72,len(keys))
    assert (counts>=0).all()
    report = {"checked_groups":4543*72*128,"splits":{}}
    for name,mask in split.items():
        totals = counts[mask].sum(axis=0,dtype="i8")
        by_site = dict(zip(keys,totals.T.tolist(),strict=True))
        for i,size in enumerate((4,8,32)):
            assert np.all(totals[:,1+i]<=totals[:,4+i])
            assert np.all(totals[:,1+i]<=totals[:,7+i])
            assert np.all(totals[:,4+i]<=mask.sum()*4096//size)
        report["splits"][name] = {"positions":int(mask.sum()),"by_site":by_site}
        if name in ("natural","answer","random"):
            print(model.stem,name,dict(zip(keys,totals.sum(0).tolist(),strict=True)),flush=True)
    (out/f"{model.stem}-consumers.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    if sys.argv[1]=="--queries":
        for model in map(Path,sys.argv[2:]):
            queries(model)
    else:
        for model in map(Path,sys.argv[1:]):
            residual(model)
