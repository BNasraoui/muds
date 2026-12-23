"""Differential tests on the real Q8_0 release. Run after build.sh."""

import json
import subprocess
import sys
from pathlib import Path

from prompts import coding, long_prompt

micro = "--gpu" in sys.argv
exe = Path(__file__).parent.resolve() / "out" / ("micro" if micro else "qwen")
model = sys.argv[1]
cases = [
    "The capital of France is",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "用一句话介绍北京。🍎\n",
    "The quick brown fox jumped over the lazy dog. " * 9 + "The next animal is",
    coding,
    long_prompt,
]
assert exe.is_file(), f"Build {exe} first"
for prompt in cases:
    steps = 32 if prompt in [coding, long_prompt] else 12
    result = subprocess.run(
        [exe, model, "check", prompt, str(steps)], text=True, capture_output=True, check=False
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["positions"] == steps + 1
    assert report["min_cosine"] > 0.995, report
    assert report["top1_agree"] >= steps - 2, report
    assert report["mean_kl"] < 0.01, report
    assert report["replay_max_error"] < 1e-5, report
    assert report["split_max_error"] < 1e-5, report
    print(prompt[:25].strip(), report)
    if result.stderr:
        print(result.stderr.strip())
    if micro:
        assert report["gpu_argmax_agree"] == steps + 1
        assert report["feedback_max_error"] == 0, report
answer = subprocess.check_output([exe, model, "generate", cases[0], "8"], text=True)
assert "Paris" in answer, answer
print("Greedy completion:", answer.strip())
requests = [
    "The capital of France is",
    "The capital of Germany is",
    "The capital of Germany is",
    "The capital of",
    "def foo(x):",
]
output = subprocess.run(
    [exe, model, "reuse", "-", "3"],
    input="\n".join(requests) + "\n",
    capture_output=True,
    text=True,
    check=True,
)
responses = [json.loads(line) for line in output.stdout.splitlines()]
assert len(responses) == len(requests)
assert [r["reused"] for r in responses] == [0, 3, 5, 2, 0], responses
assert [r["cached"] for r in responses] == [False, False, True, False, False]
for prompt, r in zip(requests, responses):
    cold = subprocess.check_output([exe, model, "generate", prompt, "3"], text=True)
    assert cold == r["text"] + "\n", (prompt, cold, r)

if micro:
    # An exact context fit, followed by a changed suffix and a short prompt.
    prefix = " cat" * 1020
    prompts = [prefix + " dog", prefix + " bird", cases[0]]
    result = subprocess.run(
        [exe, model, "reuse", "-", "3"],
        input="\n".join(prompts) + "\n", text=True, capture_output=True, check=True,
    )
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["reused"] for r in rows] == [0, 1020, 0], rows
    for prompt, row in zip(prompts, rows, strict=True):
        assert subprocess.check_output([exe, model, "generate", prompt, "3"], text=True) == row["text"] + "\n"
    overflow = subprocess.run([exe, model, "generate", prompts[0], "4"], capture_output=True, check=False)
    assert overflow.returncode != 0 and b"1024" in overflow.stderr

    # One oversized line should not evict a loaded model or end a warm session.
    question = "What is the capital of France? Answer in one word."
    warm = subprocess.run(
        [exe, model, "warm", "-", "16"],
        input=f"{question}\n{prefix}\n{question}\n",
        text=True, capture_output=True, check=False,
    )
    assert warm.returncode == 0 and "1024" in warm.stderr, warm
    assert warm.stdout.strip().splitlines() == ["Paris", "Paris"], warm
