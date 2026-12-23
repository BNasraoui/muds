"""Fixed short and long prompts for the 2K Micro and SGLang experiments."""
import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

import accelerate
import quality
import request_bench

root = Path(__file__).resolve().parents[1]
expected_prefix = [0,3,3,3,3,3,3,3,3,642,1442,1881]


def requests():
    cases = json.loads(Path(__file__).with_name("serving_cases.json").read_bytes())
    colors = ["green","amber","blue","red","white","violet","black","grey","orange","yellow","brown"]
    items = []
    for i,(group,prompt,*size) in enumerate(cases):
        if size:
            ledger = "".join(f"Crate {j:03}: {colors[(j*17+j//7)%len(colors)]} sticker.\n"
                             for j in range(size[0]))
            prompt = ledger+"\n"+prompt
        items.append({"task":f"{group}/{i}","prompt":prompt,"cap":128})
    return items


def compare(items,refs,rows):
    for req,ref,row in zip(items,refs,rows,strict=True):
        if not (req["task"]==ref["task"]==row["task"] and row["input"]==ref["input"]
                and req["cap"]==ref["cap"] and len(row["ids"])<=req["cap"]
                and len(row["ids"])==1+row["passes"]+row["accepted"]):
            raise ValueError(f"Request mismatch: {req['task']}")
        quality.compare(row,ref["dense"])


def rate(rows,wall):
    if wall<=0 or any(r["elapsed_ns"]<=0 for r in rows) or wall<sum(r["elapsed_ns"] for r in rows):
        raise ValueError("Invalid external wall time")
    return sum(len(r["ids"])-r["eog"] for r in rows)*1e9/wall


def pool(runs):
    # Pair repetitions by task before bootstrapping; repeats are not new prompts.
    wall = 0
    for header,rows in runs:
        rate(rows,header["wall_ns"])
        if header["load_ns"]<0 or header["cold_ns"]!=header["wall_ns"]+header["load_ns"]:
            raise ValueError("Invalid startup time")
        wall+=header["wall_ns"]
    pairs = []
    for group in zip(*(rows for _,rows in runs),strict=True):
        if len({r["task"] for r in group})!=1:
            raise ValueError("Unpaired repetitions")
        pairs.append({"task":group[0]["task"],"elapsed_ns":sum(r["elapsed_ns"] for r in group)})
    return wall,pairs


def reference(folder):
    items = requests()
    folder.mkdir(parents=True)
    (folder/"requests.json").write_text(json.dumps(items,indent=2,ensure_ascii=False)+"\n")
    data = "".join(json.dumps(dict(req,reverse=bool(i%2)))+"\n" for i,req in enumerate(items))
    with (folder/"reference.jsonl").open("x") as out:
        subprocess.run(["out/quality_long",accelerate.model,"out/Qwen3-0.6B-Q8_0.gguf"],
                       input=data,text=True,stdout=out,check=True)


def read(path):
    header,*rows = map(json.loads,path.read_bytes().splitlines())
    return header,rows


def measure(folder,name):
    adaptive = name.startswith("adaptive")
    mode = "prefix" if name.endswith("prefix") else "fresh"
    env = {k:v for k,v in os.environ.items() if k in ("PATH","HOME","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES")}
    settings = json.loads((root/"evidence/quality-audit/quality-audit-v1.json").read_bytes())["settings"]
    env.update(pair.split("=") for pair in settings.split())
    if adaptive:
        env["ADAPT_VERIFY"]="1"
    cmd = ["out/flash_server_long",accelerate.model,"out/dflash-b16.q4",mode]
    items = requests()
    rows = []
    with (folder/f"{name}.jsonl").open("x") as log:
        start = perf_counter_ns()
        with subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              text=True,bufsize=1) as proc:
            header = json.loads(proc.stdout.readline())
            begin = perf_counter_ns()
            for item in items:
                sent = perf_counter_ns()
                print(json.dumps(item),file=proc.stdin,flush=True)
                row = json.loads(proc.stdout.readline())
                row["elapsed_ns"] = perf_counter_ns()-sent
                request_bench.validate(row,mode)
                rows.append(row)
            end = perf_counter_ns()
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Inference failed")
        header.update(wall_ns=end-begin,cold_ns=end-start,load_ns=begin-start)
        for record in [header,*rows]:
            print(json.dumps(record),file=log)


def check(folder,name):
    if json.loads((folder/"requests.json").read_bytes())!=requests():
        raise ValueError("Changed workload")
    original,refs = read(folder/"reference.jsonl")
    header,rows = read(folder/f"{name}.jsonl")
    if any(header[k]!=original[k] for k in ("device","memory_khz","bus_bits","target")):
        raise ValueError("Different device or target")
    compare(requests(),refs,rows)
    cfg = accelerate.configuration(rows)
    expected = json.loads((root/"evidence/siblings-v1/speedup.json").read_bytes())["fresh"]["configuration"]
    expected = dict(expected,context_limit=2048,adaptive_verify=name.startswith("adaptive"))
    if dict(cfg,draft=Path(header["draft"]).name)!=expected or header["target"]!=str(accelerate.model):
        raise ValueError("Wrong candidate configuration")
    mode = "prefix" if name.endswith("prefix") else "fresh"
    reuse = expected_prefix if mode=="prefix" else [0]*len(rows)
    if header["mode"]!=mode or any([r[k] for r in rows]!=reuse for k in ("reused","draft_reused")):
        raise ValueError("Wrong prefix behavior")
    for row in rows:
        request_bench.validate(row,mode)
    pool([(header,rows)])
    print(name,round(rate(rows,header["wall_ns"]),3),"visible tok/s",
          round(rate(rows,header["cold_ns"]),3),"incl. startup",sum(len(r["ids"]) for r in rows),
          "matching IDs",{k:sum(r[k] for r in rows) for k in
          ("passes","narrow_rounds","solo_rounds","proposals","prefill_ns","decode_ns")},flush=True)
    return header,rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("reference","measure","check"))
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    if args.action=="reference":
        reference(args.folder)
    else:
        runs = {}
        for tag in ("fixed-1","adaptive-1","adaptive-2","fixed-2","adaptive-prefix"):
            if args.action=="measure":
                measure(args.folder,tag)
            runs[tag] = check(args.folder,tag)
        fixed = pool([runs["fixed-1"],runs["fixed-2"]])
        adaptive = pool([runs["adaptive-1"],runs["adaptive-2"]])
        print("Adaptive vs fixed, fresh:",accelerate.speedup(*fixed,*adaptive))
