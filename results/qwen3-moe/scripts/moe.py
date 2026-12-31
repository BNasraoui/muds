"""Fresh single-request tests of the hybrid Qwen3-30B-A3B baseline."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter_ns

import quality
import request_bench
import serving

model="out/Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf"


def requests():
    return json.loads((Path(__file__).resolve().parent.parent / "cases" / "moe_cases.json").read_bytes())


def summary(items,header,rows):
    for item,row in zip(items,rows,strict=True):
        request_bench.validate(row,"fresh")
        ids=row["ids"]
        if (item["task"]!=row["task"] or not 0<len(ids)<=item["cap"]
                or row["input"]+item["cap"]>2048 or not row["eog"] and len(ids)!=item["cap"]
                or row["eog"]!=(ids[-1] in (151643,151645))
                or any(i in (151643,151645) for i in ids[:-1])):
            raise ValueError(f"Invalid completion: {item['task']}")
    wall,_=serving.pool([(header,rows)])
    visible=sum(len(r["ids"])-r["eog"] for r in rows)
    return {"visible":visible,"tps":visible*1e9/wall,"cold_tps":visible*1e9/header["cold_ns"],
            "load_s":header["load_ns"]/1e9,"wall_s":wall/1e9,
            "prompt_tokens":sum(r["input"] for r in rows),
            "stops":sum(r["eog"] for r in rows)}


def changed(reference,rows):
    different=[]
    for ref,row in zip(reference,rows,strict=True):
        if ref["task"]!=row["task"] or ref["input"]!=row["input"]:
            raise ValueError("Different requests")
        if any(ref[k]!=row[k] for k in ("ids","text","eog")):
            different.append(row["task"])
    return different


def check_answers(rows):
    checks={}
    for row in rows:
        task,text=row["task"],row["text"].strip()
        if task=="arithmetic":
            checks[task]=text==str(18*24-37)
        elif task=="reasoning":
            checks[task]=[s.strip() for s in text.lower().split(",")]==["red","blue","green"]
        elif task=="extraction":
            try:
                obj=json.loads(text)
                checks[task]=obj=={"item":"steel washers","quantity":17} and type(obj["quantity"]) is int
            except json.JSONDecodeError:
                checks[task]=False
        elif task=="code":
            tests="""def check(fn):
    assert fn([])==[]
    assert fn(["z","b","a","b","a","z"])==["z","b","a"]
    assert fn(["a","A","","a",""])==["a","A",""]
"""
            case={"prompt":"","entry_point":"unique_first","test":tests}
            checks[task]=quality.execute(case,quality.extract(text))=="pass"
    return checks


def verify_tokens(path,items,rows):
    from tokenizers import Tokenizer
    if hashlib.sha256(path.read_bytes()).hexdigest()!="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4":
        raise ValueError("Wrong Qwen3 tokenizer")
    tokenizer=Tokenizer.from_file(str(path))
    for req,row in zip(items,rows,strict=True):
        prompt="<|im_start|>user\n"+req["prompt"]+"<|im_end|>\n<|im_start|>assistant\n"
        if len(tokenizer.encode(prompt).ids)!=row["input"] or tokenizer.decode(row["ids"])!=row["text"]:
            raise ValueError(f"Tokenization mismatch: {req['task']}")


def measure(path,placement,count,items,env=None,*,server=None):
    cmd=([server,model,placement,str(count),"json"] if server else
         ["./ask-moe","--json",placement,str(count)])
    rows=[]
    with path.with_suffix(".log").open("x") as device:
        start=perf_counter_ns()
        with subprocess.Popen(cmd,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=device,env=env) as proc:
            def receive():
                line=proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"Engine stopped; see {device.name}")
                return json.loads(line)
            header=receive()
            begin=perf_counter_ns()
            previous=begin
            # A tuning schedule can propose its next block from completed
            # rows. Its decision time remains in the external intervals.
            for item in (items(rows) if callable(items) else items):
                sent=perf_counter_ns()
                print(json.dumps(item),file=proc.stdin,flush=True)
                row=receive()
                received=perf_counter_ns()
                row["elapsed_ns"]=received-sent
                row["interval_ns"]=received-previous
                previous=received
                rows.append(row)
            end=perf_counter_ns()
            rows[-1]["interval_ns"]+=end-previous
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"Engine failed; see {device.name}")
    header.update(load_ns=begin-start,wall_ns=end-begin,cold_ns=end-start)
    with path.open("x") as f:
        for record in [header,*rows]:
            print(json.dumps(record,ensure_ascii=False),file=f)


def trial(folder,tag,generate):
    items=requests()
    placement,count=tag.split("-")
    path=folder/f"{tag}.jsonl"
    if generate:
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/"requests.json").exists():
            (folder/"requests.json").write_text(json.dumps(items,indent=2,ensure_ascii=False)+"\n")
    if items!=json.loads((folder/"requests.json").read_bytes()):
        raise ValueError("Changed prompts")
    if generate:
        measure(path,placement,int(count),items)
    header,rows=serving.read(path)
    settings={"target":model,"placement":placement,"count":int(count),"context":2048,
              "threads":4,"experts":128,"active":8,"engine":"llama.cpp"}
    if (any(header[k]!=v for k,v in settings.items()) or header.get("trace")
            or header.get("audit") or header["parameters"]!=30532122624):
        raise ValueError("Wrong model or placement")
    print(tag,header["device"],summary(items,header,rows),flush=True)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","check"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("tags",nargs="+")
    parser.add_argument("--verify",type=Path,metavar="TOKENIZER",help="Check tokenization and run sandboxed answer tests")
    args=parser.parse_args()
    baseline=None
    for tag in args.tags:
        rows=trial(args.folder,tag,args.action=="measure")
        if args.verify:
            verify_tokens(args.verify,requests(),rows)
            print("Answer checks:",check_answers(rows))
        if baseline is None:
            baseline=rows
        else:
            print("Changed from",args.tags[0],changed(baseline,rows),flush=True)
