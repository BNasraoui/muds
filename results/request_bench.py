"""External wall-clock HumanEval benchmark, one raw request and response at a time."""
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import quality

out = quality.out
reference_sha = "b7813579ddbfd06c041cf721444996865312d24ec3f202dc592e197d3b0c9a5c"
phases = ("tokenize_ns","prefill_ns","decode_ns","render_ns")


def validate(row,mode):
    if not (0<=row["draft_reused"]<=row["reused"]<row["input"]):
        raise ValueError("Invalid KV prefix")
    if mode=="fresh" and row["reused"]:
        raise ValueError("Prefix reused in fresh mode")
    if any(row[k]<0 for k in phases) or row["elapsed_ns"]<sum(row[k] for k in phases):
        raise ValueError("External interval does not cover the complete request")


def rates(rows,load):
    visible = sum(len(r["ids"])-r["eog"] for r in rows)
    ns = sum(r["elapsed_ns"] for r in rows)
    return {"tps":visible*1e9/ns,"with_load_tps":visible*1e9/(ns+load),
            "seconds":ns/1e9,"load_seconds":load/1e9,"visible":visible,
            "processed":sum(r["input"]-r["reused"] for r in rows)}


def request(task):
    return {"task":task["task_id"],"cap":384,"prompt":quality.instruction+task["prompt"]+"\n```"}


def draft_path(server,env):
    name = "distilled" if env.get("DISTILLED")=="1" else "dflash"
    if env.get("ONPOLICY")=="1":
        if name=="distilled":
            raise ValueError("Choose one draft")
        name = "onpolicy"
    if server in ("flash_server","flash_server_long","flash_trace"):
        return f"out/{name}-b16.q{4 if env.get('COMPACT')=='1' else 8}"
    return "out/Qwen3-0.6B-Q8_0.gguf"


def generate(model,tasks,mode,path,server="request_bench"):
    cmd = [out/server,model,draft_path(server,os.environ),mode]
    rows = []
    with path.open("x") as log:
        start = perf_counter_ns()
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as proc:
            header = json.loads(proc.stdout.readline())
            header["load_ns"] = perf_counter_ns()-start
            # Only one request in flight. No warm-up, response cache, reference
            # data, file writes or scoring in the serving process.
            begin = perf_counter_ns()
            for task in tasks:
                sent = perf_counter_ns()
                req = request(task)
                print(json.dumps(req),file=proc.stdin,flush=True)
                row = json.loads(proc.stdout.readline())
                row["elapsed_ns"] = perf_counter_ns()-sent
                validate(row,mode)
                rows.append(row)
            end = perf_counter_ns()
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Request server failed")
        header["wall_ns"] = end-begin
        header["cold_ns"] = end-start
        print(json.dumps(header),file=log)
        for row in rows:
            print(json.dumps(row),file=log)
    print(mode,"complete wall throughput",rates(rows,header["load_ns"])["visible"]*1e9/header["wall_ns"],
          flush=True)


def score(tasks,model,mode,path):
    raw = path.read_bytes()
    header,*rows = [json.loads(line) for line in raw.splitlines()]
    baseline = (out/f"{model.stem}-humaneval.jsonl").read_bytes()
    if hashlib.sha256(baseline).hexdigest()!=reference_sha:
        raise ValueError("Wrong saved greedy run")
    original,*refs = [json.loads(line) for line in baseline.splitlines()]
    assert len(rows)==len(refs)==len(tasks)==164 and header["mode"]==mode
    assert all(header[k]==original[k] for k in ("device","memory_khz","bus_bits"))
    for task,row,ref in zip(tasks,rows,refs,strict=True):
        validate(row,mode)
        assert row["task"]==task["task_id"]==ref["task"] and row["input"]==ref["input"]
        assert len(row["ids"])==1+row["passes"]+row["accepted"]
        quality.compare(row,ref["dense"])
    stats = rates(rows,header["load_ns"])
    assert header["wall_ns"]>=sum(r["elapsed_ns"] for r in rows)
    assert header["cold_ns"]>=header["wall_ns"]+header["load_ns"]
    report = {"mode":mode,"tasks":len(rows),"dataset_sha256":quality.dataset_sha,
              "reference_sha256":reference_sha,"log_sha256":hashlib.sha256(raw).hexdigest(),
              "input":sum(r["input"] for r in rows),"processed":stats["processed"],
              "draft_processed":sum(r["input"]-r["draft_reused"] for r in rows),
              "visible":stats["visible"],"matched_ids":sum(len(r["ids"]) for r in rows),
              "wall_s":header["wall_ns"]/1e9,"cold_s":header["cold_ns"]/1e9,
              "wall_tps":stats["visible"]*1e9/header["wall_ns"],
              "cold_tps":stats["visible"]*1e9/header["cold_ns"],
              "limit":quality.roofs(original),
              "phase_seconds":{k[:-3]:sum(r[k] for r in rows)/1e9 for k in phases}}
    rate = report["limit"]["compact_tps"]
    report["above_estimate"] = report["wall_tps"]/rate-1
    report["tasks_above_estimate"] = sum((len(r["ids"])-r["eog"])*1e9>r["elapsed_ns"]*rate for r in rows)
    rng = random.Random(1070)
    samples = sorted(rates(rng.choices(rows,k=len(rows)),0)["tps"] for _ in range(5000))
    report["request_tps_95"] = [samples[125],samples[-126]]
    verdicts = []
    for task,row,ref in zip(tasks,rows,refs,strict=True):
        old = quality.execute(task,quality.extract(ref["dense"]["text"]))
        new = quality.execute(task,quality.extract(row["text"]))
        verdicts.append({"task":row["task"],"greedy":old,"measured":new})
    report["passed"] = sum(v["measured"]=="pass" for v in verdicts)
    report["changed_verdicts"] = sum(v["greedy"]!=v["measured"] for v in verdicts)
    print(json.dumps(report,indent=2),flush=True)
    report["verdicts"] = verdicts
    path.with_suffix(".json").write_text(json.dumps(report,indent=2))
    if report["changed_verdicts"]:
        raise ValueError("HumanEval verdict changed")


if __name__=="__main__":
    model,source = map(Path,sys.argv[1:3])
    tasks = quality.dataset(source)
    for mode in ("fresh","prefix"):
        path = out/f"{model.stem}-requests-{mode}.jsonl"
        if "--score" not in sys.argv:
            generate(model,tasks,mode,path)
        score(tasks,model,mode,path)
