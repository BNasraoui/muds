"""Single-client fresh-request comparison: SGLang BF16 greedy vs BF16 DFlash."""
import argparse
import hashlib
import json
import subprocess
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter_ns

import accelerate
import quality
import request_bench
import serving

model = "Qwen/Qwen3-8B"
revision = "b968826d9c46dd6066d109eabc6255188de91218"
draft = "z-lab/Qwen3-8B-DFlash-b16"
draft_revision = "9b41424b7109f9c5413454f481b09a82b85333f4"
stops = [151645,151643]


def expected(mode):
    cfg = {"model_path":model,"revision":revision,"dtype":"bfloat16","kv_cache_dtype":"bfloat16",
           "quantization":None,"tp_size":1,"pp_size":1,"dp_size":1,"max_running_requests":1,
           "disable_radix_cache":True,"speculative_algorithm":None}
    if mode=="dflash":
        cfg.update(speculative_algorithm="DFLASH",speculative_draft_model_path=draft,
                   speculative_draft_model_revision=draft_revision,speculative_num_draft_tokens=16)
    return cfg


def validate_config(config,mode):
    for k,want in expected(mode).items():
        if k not in config or config[k]!=want:
            raise ValueError(f"Expected {k}={want}, got {config.get(k)}")


def payload(req):
    text = "<|im_start|>user\n"+req["prompt"]+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return {"text":text,"stream":False,"sampling_params":{"temperature":0,"max_new_tokens":req["cap"],
            "stop_token_ids":stops,"skip_special_tokens":True}}


def parse(req,data,elapsed):
    ids,meta = data["output_ids"],data["meta_info"]
    reason = meta["finish_reason"]
    eog = reason["type"]=="stop"
    if not (0<len(ids)==meta["completion_tokens"]<=req["cap"] and meta["cached_tokens"]==0
            and meta["prompt_tokens"]>0 and elapsed>0 and isinstance(data["text"],str)
            and all(type(i) is int and 0<=i<151936 for i in ids)
            and not any(i in stops for i in ids[:-1])):
        raise ValueError(f"Invalid token accounting or cached prompt: {req['task']}")
    if eog:
        valid = ids[-1] in stops and ids[-1]==reason["matched"]
    else:
        valid = reason["type"]=="length" and len(ids)==req["cap"] and ids[-1] not in stops
    if not valid:
        raise ValueError(f"Unexpected finish: {req['task']} {reason}")
    return {"task":req["task"],"ids":ids,"eog":eog,"input":meta["prompt_tokens"],
            "text":data["text"],"elapsed_ns":elapsed,"passes":meta.get("spec_verify_ct",0)}


def call(conn,path,body=None):
    conn.request("POST" if body else "GET",path,json.dumps(body) if body else None,
                 {"Content-Type":"application/json"})
    response = conn.getresponse()
    raw = response.read()
    if response.status!=200:
        raise RuntimeError(f"{path}: HTTP {response.status}: {raw[:256]}")
    return json.loads(raw)


def metadata(conn,mode):
    info = call(conn,"/server_info")
    live = call(conn,"/model_info")
    if live["model_path"]!=model or live["tokenizer_path"]!=model:
        raise ValueError("Unexpected active model or tokenizer")
    # Save only benchmark metadata, omitting server launch arguments.
    keys = [*expected(mode),"version","attention_backend","context_length"]
    cfg = {k:info[k] for k in keys if k in info}
    if cfg.get("kv_cache_dtype")=="bf16":
        cfg["kv_cache_dtype"]="bfloat16"
    validate_config(cfg,mode)
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version",
                                   "--format=csv,noheader"],text=True).strip()
    return {"config":cfg,"gpu":gpu}


def measure(folder,mode,items,port):
    folder.mkdir(parents=True,exist_ok=True)
    conn = HTTPConnection("127.0.0.1",port,timeout=300)
    try:
        header = metadata(conn,mode)
        records = []
        with (folder/f"{mode}.jsonl").open("x") as out:
            start = perf_counter_ns()
            for item in items:
                sent = perf_counter_ns()
                data = call(conn,"/generate",payload(item))
                records.append({"request":item,"data":data,"elapsed_ns":perf_counter_ns()-sent})
            header["wall_ns"] = perf_counter_ns()-start
            for obj in [header,*records]:
                print(json.dumps(obj),file=out)
    finally:
        conn.close()


def check_inputs(rows):
    path = "baseline/Qwen3-8B-Q5_0-humaneval.jsonl" if len(rows)==164 else "serving-v1/reference.jsonl"
    _,refs = serving.read(serving.root/"evidence"/path)
    if [(r["task"],r["input"]) for r in rows]!=[(r["task"],r["input"]) for r in refs]:
        raise ValueError("Different prompt workload from Micro")


def load(folder,mode,items):
    header,records = serving.read(folder/f"{mode}.jsonl")
    validate_config(header["config"],mode)
    if [r["request"] for r in records]!=items:
        raise ValueError("Workload/order mismatch")
    rows = [parse(r["request"],r["data"],r["elapsed_ns"]) for r in records]
    check_inputs(rows)
    if (mode=="dflash")!=(sum(r["passes"] for r in rows)>0):
        raise ValueError("Speculative verification counters disagree with mode")
    print(mode,serving.rate(rows,header["wall_ns"]),"visible tok/s, server already loaded")
    return header,rows


def check(folder,items,tasks):
    a,greedy = load(folder,"greedy",items)
    b,flash = load(folder,"dflash",items)
    if a["gpu"]!=b["gpu"] or any(a["config"].get(k)!=b["config"].get(k)
                               for k in ("version","context_length","attention_backend")):
        raise ValueError("Different serving installations")
    changes = []
    verdicts = []
    for i,(ref,row) in enumerate(zip(greedy,flash,strict=True)):
        fields = [k for k in ("input","ids","eog","text") if ref[k]!=row[k]]
        if tasks:
            pair = [quality.execute(tasks[i],quality.extract(r["text"])) for r in (ref,row)]
            verdicts.append(pair)
            if pair[0]!=pair[1]:
                fields.append("verdict")
        if fields:
            changes.append((ref["task"],fields))
    print("Differences:",changes)
    if tasks:
        print("Official passes (greedy, DFlash):",[v.count("pass") for v in zip(*verdicts,strict=True)])
        (folder/"verdicts.json").write_text(json.dumps(verdicts,indent=2)+"\n")
    if changes:
        raise ValueError("Not greedy-equivalent; no speedup credited")
    print("Matched IDs:",sum(len(r["ids"]) for r in greedy))
    print("DFlash vs SGLang greedy:",accelerate.speedup(a["wall_ns"],greedy,b["wall_ns"],flash))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("greedy","dflash","check"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--port",type=int,default=30000)
    parser.add_argument("--humaneval",type=Path,help="Use the pinned 164 tasks instead of the 12 diagnostics")
    args = parser.parse_args()
    tasks = quality.dataset(args.humaneval) if args.humaneval else None
    items = [request_bench.request(t) for t in tasks] if tasks else serving.requests()
    print("Input SHA-256:",hashlib.sha256(json.dumps(items,indent=2,ensure_ascii=False).encode()+b"\n").hexdigest())
    if args.action=="check":
        check(args.folder,items,tasks)
    else:
        measure(args.folder,args.action,items,args.port)
        load(args.folder,args.action,items)
