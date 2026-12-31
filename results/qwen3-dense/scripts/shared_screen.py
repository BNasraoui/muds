"""Swap just the 32 probe coordinates in the earlier anchor-based audit."""
import json
import sys
from pathlib import Path

from screen import sweep

out = Path(__file__).resolve().parents[3]/"out"
shared = json.loads((out/"projection-recurrence.json").read_text())["common"]
plans = json.loads((out/"screen-plan.json").read_text())
cases = json.loads((out/"Qwen3-8B-Q4_K_M-challenge.json").read_text())["cases"]
n = sum(c["steps"] for c in cases if c["category"]!="random")
for model in map(Path,sys.argv[1:]):
    prefix = out/model.stem
    local = json.loads(Path(f"{prefix}-screen-widths.json").read_text())
    rows = []
    for p,old in zip(plans,local,strict=True):
        layer = p["layer"]
        assert old["layer"]==layer and old["positions"]==n
        local32 = next(w for w in old["widths"] if w["width"]==32)
        shared32, = sweep(f"{prefix}-screen{layer}",n,
                          dict(p,shared=[i for i,_ in shared]),shared=True)
        rows.append({"layer":layer,"positions":n,"local":local32,"common":shared32})
        print(model.stem,layer,local32["fraction"],shared32["fraction"],flush=True)
    Path(f"{prefix}-screen-shared.json").write_text(json.dumps(rows,indent=2))
