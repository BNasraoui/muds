"""Package checked whole-request results with the exact before/after logs."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from check_requests import stem

src = Path(__file__).resolve().parent.parent / "docs"
out = src.parent/"out"


def bundle(folder,dataset):
    header = json.loads((folder/f"{stem}-requests-fresh.jsonl").read_bytes().splitlines()[0])
    name = Path(header["draft"]).name
    flags = ["--flash"]
    if name.startswith("distilled"):
        flags.append("--distilled")
    if name.startswith("onpolicy"):
        flags.append("--onpolicy")
    if name.endswith(".q4"):
        flags.append("--compact")
    files = {f.name:f for f in folder.glob(f"{stem}-*")}
    files["speedup.json"] = folder/"speedup.json"
    config = json.loads(files["speedup.json"].read_bytes())["fresh"]["configuration"]
    if config.get("lexicon"):
        files["stdlib.ids"] = out/"stdlib.ids"
    for script in ("accelerate","check_requests","verify_speedup","request_bench","quality",
                   "plot_quality","test_request_bench"):
        files[script+".py"] = src/(script+".py")
    for mode in ("fresh","prefix"):
        path = out/f"{stem}-requests-{mode}.jsonl"
        files["before/"+path.name] = path
    dest = folder/"proof.zip"
    with ZipFile(dest.with_suffix(".tmp"),"w",ZIP_DEFLATED) as z:
        for label,path in sorted(files.items()):
            z.write(path,label)
        z.writestr("README.md",f"""# Micro — Qwen3-8B Q5_0 on GTX 1070

Run after extraction with Python 3.12:

```
python3 check_requests.py . {' '.join(flags)}
python3 verify_speedup.py . before
```

The first command checks all answers against the original independent greedy
run. Append the path to the official `HumanEval.jsonl.gz` to rerun the
tests on the measured answers (Linux x86-64, bubblewrap, /usr/bin/python3.12).
The dataset hash is checked. The second command pairs each measurement with
its original whole-request baseline, including all gaps for the point
estimate. Bootstrap intervals resample 164 paired request durations with
replacement, 5,000 times, seed 1070. The `doubled` field compares full
external wall times separately for fresh and prefix modes.

The draft was `{name}`. Only visible answer tokens are credited; time
includes tokenization, both models, all proposals, rejections, verification,
KV restoration, rendering, and IPC. `cold_s` includes one model startup.
Neither scoring nor model file downloads are timed. Each JSONL is one
metadata header and 164 task records. The `before/` directory contains
the original fresh and prefix measurements; `dense` in the HumanEval log
is the independently generated greedy reference.
""")
    with TemporaryDirectory(dir=out) as tmp:
        with ZipFile(dest.with_suffix(".tmp")) as z:
            if z.testzip():
                raise ValueError("Proof archive CRC failure")
            z.extractall(tmp)
        subprocess.run([sys.executable,"check_requests.py",".",*flags,str(dataset.resolve())],
                       cwd=tmp,check=True)
        subprocess.run([sys.executable,"verify_speedup.py",".","before"],cwd=tmp,check=True)
        chart = f"{stem}-requests.svg"
        if (Path(tmp)/chart).read_bytes()!=(folder/chart).read_bytes():
            raise ValueError("Chart differs from measured data")
    dest.with_suffix(".tmp").replace(dest)
    print(dest,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    bundle(Path(sys.argv[1]),Path(sys.argv[2]))
