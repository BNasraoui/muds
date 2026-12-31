"""Validate the duplicate-head and integer-delta prototypes on recorded states."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from projection_map import Atlas, root
from row_reuse import corrections, operands

out = root/"out"
cases = json.loads((out/"Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"]


def plan(atlas,model):
    path = out/(model.stem+"-neighbors")
    idx = np.load(path/"6.npz")["idx"]
    stats = np.load(path/"pairs-6.npz")
    bits = int(atlas.index["weights"][11]["type"][1])
    # Pay for four bytes of metadata per block before choosing a pair.
    saved = stats["affine_words"]
    children = np.flatnonzero(stats["paired"] & (saved>=(9-bits)*128))
    children = children[np.argsort(-saved[children])]
    children = children[:len(children)//4*4]
    parents = idx[children]
    selected = np.r_[parents,children]
    assert len(np.unique(selected))==len(selected)>0
    rest = np.setdiff1d(np.arange(len(idx)),selected)
    q = operands(atlas,[11,12])
    header,stream = corrections(q[parents],q[children])
    assert len(stream)==int((1024-saved[children]).sum())
    pair = np.empty((len(idx)//2,2),"u4")
    pair[:len(children),0] = parents | (children<<16)
    pair[:len(children),1] = (1024-saved[children]).cumsum()-(1024-saved[children])
    pair[len(children):,0] = rest[::2] | (rest[1::2]<<16)
    pair[len(children):,1] = 0
    file = path/"layer2.bin"
    with file.open("wb") as f:
        for a in (pair,header,stream):
            a.tofile(f)
    return {"pair_path":str(file),"pairs":len(children),"live_words":len(stream)}


pairs = "--pairs" in sys.argv
for model in (Path(arg) for arg in sys.argv[1:] if arg!="--pairs"):
    atlas = Atlas(model)
    request = {"cases":cases[:-1],"rows":str(atlas.path),"fit":atlas.fit,
               "count":atlas.count-atlas.fit}
    exe = out/"row_bench"
    assert exe.exists(),"Missing GPU row benchmark"
    if pairs:
        request.update(plan(atlas,model))
    raw = subprocess.check_output([exe,model],input=json.dumps(request),text=True)
    result = json.loads(raw)
    if pairs:
        p = result["pairs"]
        assert p["checked"]==4075*24576 and p["saved_words"]>0
        assert 0<p["late_changes"]<=p["late_outputs"]
        print(model.name,p,flush=True)
        (out/f"{model.stem}-row-pairs.json").write_text(raw)
        continue
    h = result["head"]
    assert h["unique"]==149778 and h["checked"]==4075*151936
    assert h["graph"]["verified_logits"]==288*151936
    print(model.name,h["unique"],"unique, µs",h["dense_us"],h["reuse_us"],
          "graph µs",h["graph"]["dense_us"],h["graph"]["conditional_us"],flush=True)
    (out/f"{model.stem}-row-bench.json").write_text(raw)
