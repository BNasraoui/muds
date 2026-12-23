"""Select input coordinates and anchor rows on the fit split only."""
import json
import sys
from pathlib import Path

import numpy as np


def product_bound(lo, hi, up):
    """Bound |SiLU(g) * u| for lo <= g <= hi, |u| <= up.

    On g <= -2, (-g) exp(g) is increasing. Elsewhere allow for the
    interior negative extremum (magnitude ~0.27846), as well as g > 0.
    """
    negative = -hi * np.exp(np.clip(hi, -80, 0))
    upper = np.where(hi < -2, negative, np.maximum(.279, hi))
    return 1.00001 * np.minimum(upper, np.maximum(np.abs(lo), np.abs(hi))) * up


def read(prefix):
    raw = np.memmap(prefix+".x", mode="r", dtype="f4").reshape(-1, 3840)
    ints = raw[:,384:3456].copy().view("i1").reshape(-1,8,384,4)[:,:,:128]
    x = (ints*raw[:,None,:128,None]).transpose(0,2,1,3).reshape(-1,4096)
    w = np.memmap(prefix+".w", mode="r", dtype="f4").reshape(2,12288,4096)
    gu = np.memmap(prefix+".gu", mode="r", dtype="f4").reshape(-1,2,12288)
    packed = np.memmap(prefix+".i8", mode="r", dtype="i1").reshape(-1,12288)
    return x, w, gu, packed


def fit_plan(prefix, steps, layer):
    x, w, _, packed = read(prefix)
    # The first three prompts and answers precede the challenge in the trace.
    train = x[:-steps]
    assert len(train) > 0
    order = (packed[:-steps] == 0).sum(0).reshape(-1,32).argsort(axis=1, stable=True)
    order += np.arange(len(order))[:,None]*32
    anchors = np.sort(order[:,:16].ravel())
    gate = w[0,order[:,16:].ravel()]
    energy = gate**2
    energy /= energy.sum(1, keepdims=True)
    input_energy = (train**2).mean(0)
    weight_energy = energy.mean(0)
    rank = (weight_energy*input_energy).argsort()[::-1]
    return {"layer": layer, "anchors": anchors.tolist(), "columns": rank[:128].tolist(),
            "random": np.random.default_rng(1070).choice(4096,32,replace=False).tolist(),
            "input": input_energy.argsort()[:-33:-1].tolist(),
            "weight": weight_energy.argsort()[:-33:-1].tolist()}


def sweep(prefix, steps, plan, controls=False, shared=False):
    """Offline diagnostic only. The GPU checks its own bounds and all logits."""
    x, w, gu, packed = read(prefix)
    x, gu, packed = x[-steps:], gu[-steps:], packed[-steps:]
    anchors = np.array(plan["anchors"]).reshape(-1,16)
    rest = np.setdiff1d(np.arange(12288), anchors)
    gate, up = w[:,rest]
    gn, un = (np.linalg.norm(a,axis=1) for a in (gate,up))
    xn = np.linalg.norm(x,axis=1,keepdims=True)
    # Use only the 16 completed anchor products for the peak lower bound.
    peak = np.empty((steps,384), dtype="f4")
    for start in range(0,steps,128):
        s = slice(start,start+128)
        g, u = gu[s][:,:,anchors].transpose(1,0,2,3)
        peak[s] = np.abs(g/(1+np.exp(-np.maximum(g,-88)))*u).max(2)
    results = []
    choices = [(k,"columns") for k in (8,16,32,64,128)]
    if controls:
        choices = [(32, key) for key in ("random", "input", "weight", "columns")]
    if shared:
        choices = [(32,"shared")]
    for k, key in choices:
        cols = plan[key][:k]
        other = np.setdiff1d(np.arange(4096), cols)
        rg, ru = (np.linalg.norm(a[:,other],axis=1) for a in (gate,up))
        rx = np.linalg.norm(x[:,other],axis=1,keepdims=True)
        ws = np.ascontiguousarray(np.concatenate([gate[:,cols],up[:,cols]]).T)
        pairs = gate_only = 0
        for start in range(0,steps,256):
            s = slice(start,start+256)
            a,b = np.split(x[s][:,cols] @ ws,2,axis=1)
            eg = 1.001*rx[s]*rg + .0001*xn[s]*gn
            eu = 1.001*rx[s]*ru + .0001*xn[s]*un
            p = np.repeat(peak[s]/256,16,axis=1)
            skipped = product_bound(a-eg,a+eg,np.abs(b)+eu)<p
            assert not np.any(packed[s][:,rest][skipped])
            pairs += int(skipped.sum())
            gate_only += int((product_bound(a-eg,a+eg,1.001*xn[s]*un)<p).sum())
        results.append({"width": k, "selection": key, "gate_energy": float(1-((rg/gn)**2).mean()),
                        "input_energy": float(1-((rx/xn)**2).mean()), "gate_only": gate_only,
                        "both": pairs, "fraction": pairs/(steps*12288)})
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ref = root / "out/Qwen3-8B-Q4_K_M"
    cases = json.loads(Path(str(ref)+"-challenge.json").read_text())["cases"][:-1]
    steps = sum(c["steps"] for c in cases)
    plans = [fit_plan(f"{ref}-screen{l}",steps,l) for l in (2,3,4)]
    controls = "--controls" in sys.argv[1:]
    if not controls:
        (root/"out/screen-plan.json").write_text(json.dumps(plans))
    for model in (arg for arg in sys.argv[1:] if arg != "--controls"):
        base = root / "out" / Path(model).stem
        output = []
        for plan in plans:
            layer = plan["layer"]
            results = sweep(f"{base}-screen{layer}",steps,plan,controls)
            key = "selection" if controls else "width"
            print(base.name,layer,[(r[key],round(100*r["fraction"],2)) for r in results],flush=True)
            output.append({"layer":layer, "positions":steps, "widths":results})
        name = "controls" if controls else "widths"
        Path(f"{base}-screen-{name}.json").write_text(json.dumps(output,indent=2))
