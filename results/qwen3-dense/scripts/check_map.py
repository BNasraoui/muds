"""Capture paired projection inputs, checking them against independent traces."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[3]
ref = root/"out/Qwen3-8B-Q4_K_M"
fit = json.loads(Path(f"{ref}-auto-128.json").read_text())
train = [{"category": "fit", "prompt": a["prompt"], "ids": a["runs"][0]["ids"][:-1],
          "steps": a["tokens"]+len(a["runs"][0]["ids"])-1} for a in fit]
cases = json.loads(Path(f"{ref}-challenge.json").read_text())["cases"]
assert not {a["prompt"] for a in train} & {a.get("prompt") for a in cases}
assert len(cases) == 37 and cases[-1]["category"] == "random"
start = sum(r["steps"] for r in train)
n = sum(r["steps"] for r in cases)
exe = root/"out/map_trace"
assert exe.exists(), "Build the all-layer trace first"
states = sys.argv[1]=="--states"
for model in sys.argv[2 if states else 1:]:
    prefix = root/"out"/(Path(model).stem+"-map")
    prefix.mkdir(exist_ok=True)
    args = [exe,model,prefix]
    if states:
        args.append("--states")
    raw = subprocess.check_output(args, input=json.dumps(train+cases), text=True)
    report = json.loads(raw)
    assert len(report["weights"]) == 253
    assert report["checked_logits"] == (start+n)*151936
    if states:
        assert (prefix/"states.f32").stat().st_size==(start+n)*73*4096*4
        assert (prefix/"scores.f32").stat().st_size==report["checked_logits"]*4
        assert report["max_logits"]==json.loads((prefix/"index.json").read_text())["max_logits"]
        print(prefix.name,"checked",report["checked_logits"],"logits during residual trace",flush=True)
        continue
    if Path(model).stem == ref.name:
        original = np.memmap(f"{ref}-challenge.i8", "i1", "r").reshape(n,36,12288)
        for l in range(36):
            sample = np.memmap(prefix/str(l*4+3), "i1", "r").reshape(start+n,384,36)
            assert np.array_equal(sample[start:,:,4:].reshape(n,12288),original[:,l])
    report["cases"] = [{"category": r["category"], "steps": r["steps"]} for r in train+cases]
    (prefix/"index.json").write_text(json.dumps(report))
    print(prefix.name, "checked", report["checked_logits"], "logits", flush=True)
