"""Check two-sided FFN screening on the frozen challenge histories."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
ref = root / "out/Qwen3-8B-Q4_K_M"
base = root / "out" / Path(sys.argv[1]).stem
cases = json.loads(Path(str(ref)+"-challenge.json").read_text())["cases"][:-1]
fit = json.loads(Path(str(ref)+"-auto-128.json").read_text())
train = [{"prompt": r["prompt"], "ids": r["runs"][0]["ids"][:-1]} for r in fit]
assert len(cases) == 36 and not {c["prompt"] for c in cases} & {c["prompt"] for c in train}
steps = sum(r["steps"] for r in cases)
exe = root / "out/screen_trace"
assert exe.exists(), "Missing gate/input trace capture"
subprocess.run([exe, sys.argv[1], base], input=json.dumps(train+cases), text=True, check=True)
if base == ref:
    reference = np.memmap(str(ref)+"-challenge.i8", mode="r", dtype=np.int8).reshape(-1,36,12288)
    for l in (2, 3, 4):
        packed = np.memmap(f"{base}-screen{l}.i8", mode="r", dtype=np.int8).reshape(-1,12288)
        assert np.array_equal(packed[-steps:], reference[:steps,l-1])
print(base.name, "captured", steps, "challenge positions")
