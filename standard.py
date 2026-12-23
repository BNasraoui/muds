"""Run the same upstream llama-bench driver on both engines, one test per process."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

out = Path(__file__).resolve().parent / "out"
engines = {
    "llama.cpp": out / "cpu-llama-bench",
    "blood-avx2": out / "blood-llama-bench",
}
gpu = "--gpu" in sys.argv
optimized = "--flash" in sys.argv
if gpu:
    engines = {"llama-cuda": out / "cpu-llama-bench", "micro": out / "micro-llama-bench"}
    cuda_bin = Path(os.environ["LLAMA_CUDA_BUILD"]) / "bin"
    assert (cuda_bin / "libggml-cuda.so").exists(), cuda_bin
smoke = "--smoke" in sys.argv
cases = (
    [(8, 0, 16), (0, 4, 16)]
    if smoke
    else [
        (512, 0, 0),
        (0, 128, 0),
        (0, 128, 512),
        (8, 0, 504),
    ]
)
reps = 2 if smoke else 5
filename = "smoke.jsonl" if smoke else "standard.jsonl"
if gpu:
    filename = Path(sys.argv[1]).stem + ("-fa-" if optimized else "-") + filename
with (out / ("gpu-" + filename if gpu else filename)).open("w") as results:
    for i, (prompt, gen, depth) in enumerate(cases):
        for name in list(engines)[:: -1 if i % 2 else 1]:
            flash = optimized and name == "llama-cuda"
            cache_type = "f16" if flash else "f32"
            args = [
                engines[name],
                "-m",
                sys.argv[1],
                "-ngl",
                "99" if name == "llama-cuda" else "0",
                "-t",
                "4",
                "-b",
                "1024",
                "-ub",
                "512" if flash else "64",
                "-ctk",
                cache_type,
                "-ctv",
                cache_type,
                "-fa",
                "1" if flash else "0",
                "-p",
                str(prompt),
                "-n",
                str(gen),
                "-d",
                str(depth),
                "-r",
                str(reps),
                "-o",
                "jsonl",
            ]
            env = os.environ.copy()
            if name == "llama-cuda":
                env["LD_LIBRARY_PATH"] = os.pathsep.join(
                    filter(None, [str(cuda_bin), env.get("LD_LIBRARY_PATH")])
                )
                args.append("-v")
            run = subprocess.run(args, text=True, capture_output=True, check=False, env=env)
            if run.returncode:
                raise RuntimeError(run.stderr)
            row = json.loads(run.stdout)
            assert row["type_k"] == row["type_v"] == cache_type and row["flash_attn"] == flash
            assert (row["n_prompt"], row["n_gen"], row["n_depth"]) == (
                prompt,
                gen,
                depth,
            )
            assert len(row["samples_ns"]) == reps and min(row["samples_ns"]) > 0
            if name == "llama-cuda":
                assert re.search(r"offloaded (29|37)/\1 layers", run.stderr), run.stderr
            if name in ("blood-avx2", "micro"):
                # The upstream warmup is a full prompt or one decode. Each
                # subsequent trial starts at depth, including restored trials.
                lengths = [prompt or 1] + [depth + prompt + gen] * reps
                assert run.stderr.count("Blood length:") == len(lengths), run.stderr
                assert [
                    int(s.split(": ")[1])
                    for s in run.stderr.splitlines()
                    if s.startswith("Blood length:")
                ] == lengths, run.stderr
            row["engine"] = name
            print(json.dumps(row), file=results, flush=True)
            label = f"pp{prompt}" if prompt else f"tg{gen}"
            print(
                f"{name:10} {label:6} @ {depth:3}: {row['avg_ts']:.2f} ± "
                f"{row['stddev_ts']:.2f} tok/s, {row['avg_ns'] / 1e6:.2f} ms",
                flush=True,
            )
