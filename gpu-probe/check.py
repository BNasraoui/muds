"""Validate the GPU math and both submission paths before accepting timings."""
import json
import subprocess
import sys
from pathlib import Path

exe = Path(__file__).resolve().parents[1] / "out" / "gpu-probe-bin"
assert exe.is_file(), "Compile the CUDA driver probe first"
data = json.loads(subprocess.check_output([exe, sys.argv[1]], text=True))
assert data["matrices"] == 197
assert data["checked_rows"] == 197 * 3
assert data["relative_l1_error"] < 1e-5
assert data["identical"]
assert all(len(data[k]) == 11 and min(data[k]) > 0 for k in ("stream_ms", "graph_ms"))
print(json.dumps(data))
