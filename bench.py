"""Run on a fixed set of physical cores, e.g. taskset -c 0-3 python3 bench.py MODEL."""

import csv
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from prompts import coding, long_prompt

here = Path(__file__).resolve().parent
long = "long" in sys.argv[3:]
micro = "--gpu" in sys.argv[3:]
prompt = long_prompt if long else coding
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
exe = here / "out" / ("micro" if micro else "qwen")
steps = 128 if micro else 32
data = subprocess.check_output(
    [exe, sys.argv[1], "bench", prompt, str(steps), str(threads)], text=True
)
tag = ""
if micro:
    tag = "micro-cuda-" if "MICRO_CUDA_REFERENCE" in os.environ else "micro-cpu-"
(here / "out" / f"{tag}bench-{threads}{'-long' if long else ''}.csv").write_text(data)
results = defaultdict(list)
for row in csv.DictReader(data.splitlines()):
    results[row["engine"]].append(row)
for name, runs in results.items():

    full, decode, reuse = (
        median(float(r[field]) for r in runs)
        for field in ("full_ms", "decode_ms", "reuse_ms")
    )
    n = int(runs[0]["prompt"])
    steps = int(runs[0]["decode"])
    print(
        f"{name:12} {n} input: {full:.1f} ms ({1000 * n / full:.1f} tok/s) | "
        f"decode: {1000 * steps / decode:.2f} tok/s | last 8: {reuse:.1f} ms "
        f"({full / reuse:.2f}x) | predictions checksum: "
        f"{sorted({r['checksum'] for r in runs})}"
    )
