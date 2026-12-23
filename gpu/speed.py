"""Matched-history greedy and speculative generation, resident in a single process."""
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

out = Path(__file__).resolve().parents[1] / "out"
model = Path(sys.argv[1])
count = int(sys.argv[2]) if len(sys.argv) > 2 else 128
adaptive = os.environ.get("SPEC") == "auto"
hybrid = os.environ.get("SPEC") == "hybrid"
prompts = [
    "Explain why the sky is blue to a curious ten-year-old, in detail.",
    "Write a Python function that performs binary search and explain it with examples.",
    "List the integers from 1 to 100, one per line, in numerical order.",
]
if hybrid:
    prompts = [
        (
            "Proofread this paragraph, changing only spelling mistakes. Output only the corrected text: "
            "On a cool October morning, the volunteers gathered outside the old railway station "
            "to prepare for the first train in nearly thirty years. The station master had carefully "
            "checked every window and door the night before. When the train finally arrived, the "
            "crowd broke into spontaneous applause. For many families in the village, the occasion "
            "was a reminder of the days when the railway had been the centre of everyday life. "
            "The mayor thanked everyone for their patiense and their commitment to the project."
        ),
        (
            "Convert each of these labels into a separate JSON object with keys 'original_label' "
            "and 'lowercase_label', in an array: North Station, South Station, East Station, "
            "West Station, North Harbour, South Harbour, East Harbour, West Harbour."
        ),
        *prompts[:2],
    ]
rows = []
with subprocess.Popen(
    [out / "micro", model, "speed", "-", str(count)],
    text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
) as proc:
    for prompt in prompts:
        proc.stdin.write(prompt + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, "Missing matched greedy/speculative results"
        row = json.loads(line)
        assert row["prompt"] == prompt
        ordinary = row["runs"][0]
        assert ordinary["draft"] == 0 and len(ordinary["ids"]) >= 2
        for run in row["runs"]:
            assert run["ids"] == ordinary["ids"], (prompt, run["draft"])
            assert run["accepted"] + run["passes"] == len(run["ids"]) - 1
            rates = [(len(run["ids"]) - 1) * 1000 / ms for ms in run["decode_ms"]]
            print(prompt[:22], run["draft"], len(run["ids"]), "tokens",
                  round(median(rates), 2), "tok/s", run["accepted"], "accepted",
                  run["passes"], "passes", flush=True)
        expected = [0, 3, "auto"] if adaptive else list(range(8))
        if hybrid:
            expected = [0, "auto", "hybrid"]
            assert row["runs"][-1]["lookup_accepted"] <= row["runs"][-1]["accepted"]
        assert [r["draft"] for r in row["runs"]] == expected
        rows.append(row)
    proc.stdin.close()
    assert proc.wait() == 0
assert any(r["accepted"] for row in rows for r in row["runs"])
assert any(r["rejected"] for row in rows for r in row["runs"])
if hybrid:
    assert rows[0]["runs"][-1]["lookup_accepted"] > 0
label = "hybrid" if hybrid else "auto" if adaptive else "speed"
(out / f"{model.stem}-{label}-{count}.json").write_text(json.dumps(rows, indent=2))
