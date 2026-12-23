"""Audit standalone one-token calls against saved real greedy trajectories."""
import json
import subprocess
import sys
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "out"
for name in sys.argv[1:]:
    model = Path(name)
    rows = []
    for label in ("heldout", "auto"):
        rows.extend(json.loads((out / f"{model.stem}-{label}-128.json").read_text()))
    cases = [{"prompt": r["prompt"], "ids": r["runs"][0]["ids"]} for r in rows]
    exe = out / "redundancy"
    assert exe.exists(), "Missing instrumented projection audit"
    raw = subprocess.check_output([exe, model], input=json.dumps(cases), text=True)
    report = json.loads(raw)
    assert len(report) == len(cases)
    for case, entry in zip(cases, report, strict=True):
        steps = len(case["ids"]) - 1
        assert entry["prompt"] == case["prompt"]
        assert entry["verified_logits"] == steps * 151936
        assert len(entry["slots"]) == 145
        for slot, row in enumerate(entry["slots"]):
            blocks = 384 if slot % 4 == 3 else 128
            assert row["blocks"] == blocks * steps
            assert row["compared"] == (steps - 1) * blocks
            assert 0 <= row["zero_blocks"] * 8 <= row["zero_words"] <= row["zeros"] // 4
            assert 0 <= row["same_vectors"] * blocks <= row["same_blocks"] <= row["compared"]
            assert row["same_values"] <= row["compared"] * 32
            assert row["rounded"] <= row["updates"] == (steps * 4096 if slot % 2 else 0)
        print(case["prompt"][:28], steps, "steps, every logit bit-identical", flush=True)
    (out / f"{model.stem}-redundancy.json").write_text(raw)
