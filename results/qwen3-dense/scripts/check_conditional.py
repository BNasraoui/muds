"""Check that a shortcut actually skipped work on independently captured histories."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from neuron_study import read_trace

root = Path(__file__).resolve().parents[3]
exe = root / "out/conditional"
assert exe.exists(), "Missing gated FFN runner"
decode = "--decode" in sys.argv[1:]
width = next((int(arg.split("=")[1]) for arg in sys.argv[1:] if arg.startswith("--width=")), 0)
suffix = "-conditional"
if width:
    assert width in (32,64)
    plan = root/"out/screen-plan.json"
    if not plan.exists():
        plan = root/"results/qwen3-dense/cases/screen-plan.json"
    plans = json.loads(plan.read_text())
    suffix = f"-screen{width}"
    assert (root/"out/screen.cubin").exists(), "Missing two-sided CUDA screen"
else:
    _, history, fit = read_trace(root / "out/Qwen3-8B-Q4_K_M-neurons.json")
    plans = []
    for layer in (2, 3, 4):
        freq = (history[fit, layer-1] == 0).sum(0).reshape(-1, 32)
        indices = freq.argsort(axis=1, stable=True)[:, :16] + np.arange(len(freq))[:, None]*32
        plans.append({"layer": layer, "anchors": np.sort(indices.ravel()).tolist()})
for model in (arg for arg in sys.argv[1:] if not arg.startswith("--")):
    base = root / "out" / Path(model).stem
    fixtures = json.loads((root / "out/Qwen3-8B-Q4_K_M-challenge.json").read_text())
    # Use the same teacher-forced histories on both checkpoints.
    cases = [r for r in fixtures["cases"] if r["category"] != "random"]
    steps = sum(r["steps"] for r in cases)
    selected = plans
    if decode:
        isolated = json.loads(Path(str(base) + suffix + ".json").read_text())
        # Exclude sub-percent timing differences in the two-sided trial.
        threshold = 0.99 if width else 1.
        selected = [p for p, r in zip(plans, isolated["layers"], strict=True)
                    if r["conditional_us"] < threshold*r["dense_us"]]
        assert selected, "No profitable layer to test"
    request = json.dumps({"cases": cases, "plans": selected, "decode": decode, "width": width})
    raw = subprocess.check_output([exe, Path(model).resolve()], input=request, text=True, cwd=root)
    result = json.loads(raw)
    if width:
        assert result["screen_width"] == width
    if decode:
        assert result["verified_logits"] == 8 * len(cases) * 151936
        assert result["layers"] == [p["layer"] for p in selected]
        print(base.name, {k: v for k, v in result.items() if k != "paired_savings_us"}, flush=True)
        Path(str(base) + suffix + "-decode.json").write_text(raw)
        continue
    assert result["positions"] == steps
    assert result["all_logits"] == steps * 151936
    assert [r["layer"] for r in result["layers"]] == [p["layer"] for p in plans]
    assert result["checked_bytes"] == steps * 15360 * len(result["layers"])
    assert result["verified_logits"] == sum(len(r["ids"]) for r in cases) * 151936
    assert sum(r["skipped"] for r in result["layers"]) > 0
    for r in result["layers"]:
        assert 0 <= r["skipped"] <= r["zeros"] <= steps * 12288
        assert r["dense_us"] > 0 and r["conditional_us"] > 0
        if width:
            assert r["padding"] == 0
            assert r["skipped"] == r["gate_rows_skipped"] == r["up_rows_skipped"]
    if base.name == "Qwen3-8B-Q4_K_M":
        # The earlier trace used serial one-token steps, including the prompts.
        trace = np.memmap(str(base) + "-challenge.i8", mode="r", dtype=np.int8).reshape(-1, 36, 12288)
        for r in result["layers"]:
            assert r["zeros"] == (trace[:steps, r["layer"]-1] == 0).sum()
    print(raw, flush=True)
    base.with_name(base.name + suffix + ".json").write_text(raw)
