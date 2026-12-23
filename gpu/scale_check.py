"""Regression checks using a CPU oracle to fit the larger models on 8 GiB."""

import json
import subprocess
import sys
from pathlib import Path

exe = Path(__file__).resolve().parents[1] / "out/micro"
prefix = "The quick brown fox jumps over the lazy dog. " * 7
requests = [prefix + "The capital of France is", prefix + "The capital of Italy is"]
requests += [requests[0], requests[0]]
for model in sys.argv[1:]:
    result = subprocess.run(
        [exe, model, "reuse", "-", "5"],
        input="\n".join(requests) + "\n", text=True, capture_output=True, check=True,
    )
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(rows) == 4
    assert rows[0]["prompt"] > 64 and rows[0]["reused"] == 0
    assert 64 < rows[1]["reused"] < rows[1]["prompt"]
    assert rows[2]["reused"] == rows[2]["prompt"] and rows[2]["cached"], rows
    assert rows[3]["cached"] and rows[3]["text"] == rows[2]["text"] == rows[0]["text"]
    for req, row in zip(requests[:2], rows[:2], strict=True):
        cold = subprocess.check_output([exe, model, "generate", req, "5"], text=True)
        assert row["text"] + "\n" == cold
    # The second fixture crosses a 64-token chunk boundary and exercises
    # partial prompt tiles. Compare its full logits with single-token replay.
    for prompt in ("The capital of France is", " # Example" * 35 + "\ndef fibonacci(n):\n    if n <= 1:"):
        report = json.loads(subprocess.check_output([exe, model, "check", prompt, "10"], text=True))
        assert report["positions"] == report["gpu_argmax_agree"] == 11
        assert report["top1_agree"] >= 9 and report["mean_kl"] < 0.01, report
        assert report["min_cosine"] > 0.995, report
        for key in ("split_max_error", "feedback_max_error", "replay_max_error"):
            assert report[key] == 0, report
        print(model, report, flush=True)
