"""Fixed short and long prompts for the 2K Micro and SGLang experiments."""
import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

import accelerate
import check_requests
import quality
import request_bench

root = Path(__file__).resolve().parents[3]
expected_prefix = [0,3,3,3,3,3,3,3,3,642,1442,1881]
calibration_drafts = {f"proposer-norm-{p}":f"out/calibrate/norm-{p}.q4" for p in (128,32,8)}


def requests():
    cases = json.loads((Path(__file__).resolve().parent.parent / "cases" / "serving_cases.json").read_bytes())
    colors = ["green","amber","blue","red","white","violet","black","grey","orange","yellow","brown"]
    items = []
    for i,(group,prompt,*size) in enumerate(cases):
        if size:
            ledger = "".join(f"Crate {j:03}: {colors[(j*17+j//7)%len(colors)]} sticker.\n"
                             for j in range(size[0]))
            prompt = ledger+"\n"+prompt
        items.append({"task":f"{group}/{i}","prompt":prompt,"cap":128})
    return items


def prompt_set(name):
    prompts = json.loads((Path(__file__).resolve().parent.parent / "cases" / f"{name}_cases.json").read_bytes())
    return [{"task":f"{name}/{i}","prompt":text,"cap":128} for i,text in enumerate(prompts)]


def general_requests():
    return prompt_set("general")


def transfer_requests():
    return prompt_set("transfer")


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


def summary(runs):
    """Rates over all repetitions, counts and phase times per repetition."""
    wall,_ = pool(runs)
    cold = sum(h["cold_ns"] for h,_ in runs)
    rows = [r for _,batch in runs for r in batch]
    if any(not 0<=r["draft_ns"]<=r["decode_ns"] for r in rows):
        raise ValueError("Invalid draft interval")
    visible = sum(len(r["ids"])-r["eog"] for r in rows)
    phases = {k:sum(r[k] for r in rows)/len(runs)
              for k in ("prefill_ns","draft_ns","decode_ns","passes")}
    return dict(phases,visible=visible/len(runs),wall_ns=wall/len(runs),
                verify_ns=phases["decode_ns"]-phases["draft_ns"],
                visible_tps=visible*1e9/wall,cold_tps=visible*1e9/cold)


def reference(folder,items):
    folder.mkdir(parents=True)
    (folder/"requests.json").write_text(json.dumps(items,indent=2,ensure_ascii=False)+"\n")
    data = "".join(json.dumps(dict(req,reverse=bool(i%2)))+"\n" for i,req in enumerate(items))
    with (folder/"reference.jsonl").open("x") as out:
        subprocess.run(["out/quality_long",accelerate.model,"out/Qwen3-0.6B-Q8_0.gguf"],
                       input=data,text=True,stdout=out,check=True)


def read(path):
    header,*rows = map(json.loads,path.read_bytes().splitlines())
    return header,rows


def server_command(name,experiment):
    adaptive = name.startswith("adaptive")
    mode = "prefix" if name.endswith("prefix") else "fresh"
    env = {k:v for k,v in os.environ.items() if k in ("PATH","HOME","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES")}
    settings = json.loads((root/"evidence/quality-audit/quality-audit-v1.json").read_bytes())["settings"]
    env.update(pair.split("=") for pair in settings.split())
    if adaptive:
        env["ADAPT_VERIFY"]="1"
    if name.startswith(("candidate","previous","proposer")):
        env.update(FAN="1",LONG_TILE="1")
    server = "general_server_long" if experiment else "flash_server_long"
    if name.startswith(("previous","proposer")):
        server = "proposer_server_long"
    if name.startswith("proposer"):
        env.update(SOFT_FAN="1",SHARED_TAIL="1")
    cmd = [f"out/{server}",accelerate.model,calibration_drafts.get(name,"out/dflash-b16.q4"),mode]
    return cmd,env


def measure(path,name,items,experiment=False):
    cmd,env = server_command(name,experiment)
    mode = cmd[-1]
    rows = []
    with path.open("x") as log:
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


def check_settings(name,header,rows):
    cfg = accelerate.configuration(rows)
    expected = json.loads((root/"evidence/siblings-v1/speedup.json").read_bytes())["fresh"]["configuration"]
    expected = dict(expected,context_limit=2048,adaptive_verify=name.startswith("adaptive"))
    if name.startswith(("candidate","previous","proposer")):
        expected.update(fan=True,long_tile=True)
    if name.startswith("proposer"):
        expected.update(soft_fan=True,shared_tail=True)
        if name in calibration_drafts:
            expected["draft"]=Path(calibration_drafts[name]).name
        if any(not 0<=r.get("soft_rounds",-1)<=max(0,r["passes"]-4) for r in rows):
            raise ValueError("Invalid soft fan rounds")
    if dict(cfg,draft=Path(header["draft"]).name)!=expected or header["target"]!=str(accelerate.model):
        raise ValueError("Wrong candidate configuration")


def check(folder,name,items):
    if json.loads((folder/"requests.json").read_bytes())!=items:
        raise ValueError("Changed workload")
    original,refs = read(folder/"reference.jsonl")
    header,rows = read(folder/f"{name}.jsonl")
    if any(header[k]!=original[k] for k in ("device","memory_khz","bus_bits","target")):
        raise ValueError("Different device or target")
    compare(items,refs,rows)
    check_settings(name,header,rows)
    mode = "prefix" if name.endswith("prefix") else "fresh"
    reuse = expected_prefix if mode=="prefix" else [0]*len(rows)
    if header["mode"]!=mode or any([r[k] for r in rows]!=reuse for k in ("reused","draft_reused")):
        raise ValueError("Wrong prefix behavior")
    for row in rows:
        request_bench.validate(row,mode)
        check_requests.opening_size(row)
        check_requests.draft_head_macs(row)
    pool([(header,rows)])
    print(name,round(rate(rows,header["wall_ns"]),3),"visible tok/s",
          round(rate(rows,header["cold_ns"]),3),"incl. startup",sum(len(r["ids"]) for r in rows),
          "matching IDs",{k:sum(r[k] for r in rows) for k in
          ("passes","narrow_rounds","solo_rounds","proposals","prefill_ns","decode_ns")},flush=True)
    return header,rows


def human_control(folder,generate,control="fixed",candidate="candidate"):
    original,baseline = check_requests.reference_run(root/"evidence/baseline")
    if generate:
        tasks = quality.dataset(quality.out/"HumanEval.jsonl.gz")
        items = [request_bench.request(t) for t in tasks]
    runs = {}
    for name in (candidate,control):
        path = folder/name/f"{check_requests.stem}-requests-fresh.jsonl"
        if generate:
            path.parent.mkdir(parents=True)
            measure(path,name,items,True)
            request_bench.score(tasks,accelerate.model,"fresh",path)
        header,rows = read(path)
        check_settings(name,header,rows)
        check_requests.check(path.parent,"fresh",original,baseline,None,"dflash-b16.q4")
        runs[name] = [(header,rows)]
        print(name,summary(runs[name]))
    print(f"{candidate.title()} vs {control}, fresh:",accelerate.speedup(*pool(runs[control]),*pool(runs[candidate])))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("reference","measure","check"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--trial",choices=("general","mixed","transfer","humaneval"),help="Fresh runs of the 2K server")
    parser.add_argument("--proposer",action="store_true",help="Compare with the previous FAN + LONG_TILE configuration")
    args = parser.parse_args()
    if args.proposer and not args.trial:
        parser.error("--proposer needs a fresh --trial")
    items = {"general":general_requests,"transfer":transfer_requests}.get(args.trial,requests)()
    control,other = ("previous","proposer") if args.proposer else ("fixed","candidate" if args.trial else "adaptive")
    if args.trial=="humaneval":
        if args.action=="reference":
            parser.error("HumanEval uses the pinned evidence/baseline reference")
        human_control(args.folder,args.action=="measure",control,other)
    elif args.action=="reference":
        reference(args.folder,items)
    else:
        runs = {}
        tags = [f"{control}-1",f"{other}-1",f"{other}-2",f"{control}-2"]
        if not args.trial:
            tags.append("adaptive-prefix")
        for tag in tags:
            if args.action=="measure":
                measure(args.folder/f"{tag}.jsonl",tag,items,bool(args.trial))
            runs[tag] = check(args.folder,tag,items)
        fixed = [runs[f"{control}-1"],runs[f"{control}-2"]]
        candidate = [runs[f"{other}-1"],runs[f"{other}-2"]]
        print(control.title()+":",summary(fixed))
        print(other.title(),summary(candidate))
        print(f"{other.title()} vs {control}, fresh:",accelerate.speedup(*pool(fixed),*pool(candidate)))
