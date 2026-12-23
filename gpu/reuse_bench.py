"""Measure new, edited and repeated prompts separately on a resident model."""
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

out = Path(__file__).resolve().parents[1] / "out"
for model in sys.argv[1:]:
    timings = {"fresh": [], "suffix": [], "repeat": []}
    records = []
    with subprocess.Popen(
        [out / "micro", model, "reuse", "-", "1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
    ) as process:
        def ask(prompt, proc=process):
            start = perf_counter_ns()
            proc.stdin.write(prompt + "\n")
            proc.stdin.flush()
            data = proc.stdout.readline()
            return (perf_counter_ns() - start) / 1e6, json.loads(data)

        ask("The capital of France is")
        for i in range(6):
            # All 512 tokens are known single-token words. Alternate the first
            # token to avoid an accidental shared prefix on a fresh request.
            base = (" red" if i % 2 else " blue") + " cat" * 502 + f" {i}"
            first = base + " dog" * 7
            second = base + " cow" * 7
            for phase, prompt in (("fresh", first), ("suffix", second), ("repeat", first)):
                ms, row = ask(prompt)
                assert row["prompt"] == 512, row
                assert row["cached"] == (phase == "repeat"), row
                if phase == "fresh":
                    assert row["reused"] == 0, row
                    expected = row["text"]
                if phase == "suffix":
                    assert row["prompt"] - row["reused"] == 7, row
                if phase == "repeat":
                    assert row["text"] == expected
                if i:
                    timings[phase].append(ms)
                    records.append({"phase": phase, "ms": ms, **row})
        process.stdin.close()
        assert process.wait() == 0
    dest = out / f"{Path(model).stem}-reuse.json"
    dest.write_text(json.dumps(records, indent=2))
    print(model, row["prompt"], "tokens", {k: round(median(v), 3) for k, v in timings.items()})
