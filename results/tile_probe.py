"""Measure Q5_0 projection tile alternatives with CUDA events and bitwise checks."""
import json
import statistics
import subprocess
import sys
from pathlib import Path

out = Path(__file__).resolve().parents[1]/"out"


def cases():
    for n in [64,8,4,16]:
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for r,t in [(4,8),(4,16),(8,8),(8,4),(4,4)]:
                if t>n or (n==8 and t<8):
                    continue
                for kind in ("fast","vec","bias","fold","merge"):
                    for threads in (64,128):
                        spec = {"name":f"{kind}_{r}_{t}","r":r,"t":t,"n":n,"slot":slot,
                                "threads":threads,"flip":True}
                        if kind in ("vec","bias","fold"):
                            spec["pack"] = "repack"
                        yield spec


def probe(specs,module,label):
    cmd = [out/"tile_probe",out/"Qwen3-8B-Q5_0.gguf",out/module]
    rows = []
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
        for spec in specs:
            print(json.dumps(spec),file=p.stdin,flush=True)
            record = json.loads(p.stdout.readline())
            assert record["checked"]==spec["n"]*{2:24576,3:4096,144:151936}[spec["slot"]]
            rows.append(record)
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Probe failed")
    (out/f"{label}.json").write_text(json.dumps(rows,indent=2))
    for n,slot in sorted({(r["spec"]["n"],r["spec"]["slot"]) for r in rows}):
        scores = [(round(statistics.median(r["us"]),2),r["spec"]["name"],r["spec"].get("threads",128),
                   r["regs"]) for r in rows if (r["spec"]["n"],r["spec"]["slot"])==(n,slot)]
        print(n,slot,"reference",scores[0][0],"best",sorted(scores[1:])[:5],flush=True)
    print("Bitwise verified",sum(r["checked"] for r in rows),"outputs")


if __name__=="__main__":
    probe(cases(),"fast_tiles.cubin",sys.argv[1] if len(sys.argv)>1 else "fast_tiles")
