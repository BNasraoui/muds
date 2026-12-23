"""Paired single-sequence generation and benchmark scoring."""
import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

out = Path(__file__).resolve().parents[1]/"out"
dataset_sha = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
instruction = ("Implement the requested Python function. Return the complete function, "
               "including necessary imports, in one Python code block. "
               "Omit docstrings, tests and explanations.\n\n```python\n")


def rates(rows):
    visible = sum(len(r["ids"])-int(r["eog"]) for r in rows)
    decode = sum(max(0,len(r["ids"])-1-int(r["eog"])) for r in rows)
    sec = sum(r["decode_ms"] for r in rows)/1000
    prefill = sum(r["prefill_ms"] for r in rows)/1000
    return {"visible_decode":decode,"decode_tps":decode/sec,"visible_total":visible,
            "decode_s":sec,"prefill_s":prefill,"with_prefill_tps":visible/(sec+prefill)}


def compare(a,b):
    for field in ("ids","text","eog"):
        if a[field]!=b[field]:
            raise ValueError(f"Different {field} from greedy target")


def roofs(header):
    # Q5_0 has no upload padding. Q6_K stores 210 bytes per superblock
    # versus 8 * 28 after expanding the scale metadata for Pascal.
    bw = header["memory_khz"]*1000*2*header["bus_bits"]//8
    blocks,head = header["block_bytes"],header["head_bytes"]
    assert blocks==36*(4096*(4096+2048+4096+3*12288))//32*22
    assert head==151936*4096//32*28
    compact = blocks+head//224*210
    return {"bandwidth_Bps":bw,"compact_bytes":compact,"compact_tps":bw/compact,
            "device_tps":bw/(blocks+head),"blocks_only_tps":bw/blocks}


def extract(text):
    match = re.search(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)",text,re.DOTALL|re.IGNORECASE)
    return (match[1] if match else text).strip()


# Run each submission with a separate filesystem, process and network
# namespace, a read-only Python installation and bounded resources.
sandbox = ["bwrap","--unshare-all","--die-with-parent","--new-session","--clearenv",
           "--ro-bind","/usr/bin/python3.12","/usr/bin/python3.12",
           "--ro-bind","/usr/lib/python3.12","/usr/lib/python3.12",
           "--ro-bind","/lib/x86_64-linux-gnu","/lib/x86_64-linux-gnu",
           "--ro-bind","/lib64","/lib64","--dev","/dev","--size","8388608","--tmpfs","/tmp",
           "--chdir","/tmp","/usr/bin/python3.12","-I","-S","-B","-c",r"""
import contextlib,json,os,random,resource,sys
for key,limit in [(resource.RLIMIT_CPU,3),(resource.RLIMIT_AS,512*1024*1024),
                  (resource.RLIMIT_NPROC,0),(resource.RLIMIT_FSIZE,0),(resource.RLIMIT_CORE,0)]:
    resource.setrlimit(key,(limit,limit))
code,tests,entry = json.load(sys.stdin)
namespace = {}
try:
    with open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        exec(code,namespace)
        random.seed(1070)
        exec(tests,namespace)
        namespace["check"](namespace[entry])
except BaseException as e:
    print(type(e).__name__)
else:
    print("pass")
"""]


def execute(task,code):
    entry = task["entry_point"]
    # Keep the supplied helpers and imports, not a stub of the requested function.
    prefix = task["prompt"].rsplit("def "+entry+"(",1)[0]
    payload = json.dumps([prefix+"\n"+code,task["test"],entry])
    try:
        proc = subprocess.run(sandbox,input=payload,capture_output=True,text=True,timeout=6,check=False)
    except subprocess.TimeoutExpired:
        return "timeout"
    if proc.stderr.startswith("bwrap:"):
        raise RuntimeError(proc.stderr)
    return proc.stdout.strip() if not proc.returncode else f"exit {proc.returncode}"


def dataset(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=dataset_sha:
        raise ValueError("Unexpected HumanEval archive")
    with gzip.open(path) as f:
        tasks = [json.loads(line) for line in f]
    assert [t["task_id"] for t in tasks]==[f"HumanEval/{i}" for i in range(164)]
    return tasks


def generate(model,tasks,path):
    cmd = [out/"quality",model,out/"Qwen3-0.6B-Q8_0.gguf"]
    with path.open("x") as log,subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                               text=True,bufsize=1) as proc:
        header = json.loads(proc.stdout.readline())
        print(json.dumps(header),file=log,flush=True)
        print(header,flush=True)
        rows = []
        for i,task in enumerate(tasks):
            req = {"task":task["task_id"],"prompt":instruction+task["prompt"]+"\n```",
                   "cap":384,"reverse":bool(i%2)}
            print(json.dumps(req),file=proc.stdin,flush=True)
            row = json.loads(proc.stdout.readline())
            print(json.dumps(row),file=log,flush=True)
            assert row["task"]==req["task"]
            compare(row["dense"],row["auto"])
            rows.append(row)
            if len(rows)%20==0 or len(rows)==len(tasks):
                print(len(rows),"identical tasks, visible decode tok/s",
                      *[round(rates([r[k] for r in rows])["decode_tps"],2) for k in ("dense","auto")],flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("GPU benchmark failed")


def confidence(rows):
    # Resample whole tasks, preserving the baseline/auto pairing.
    rng = random.Random(1070)
    speed,ratio = [],[]
    for _ in range(5000):
        draw = rng.choices(rows,k=len(rows))
        auto = rates([r["auto"] for r in draw])
        dense = rates([r["dense"] for r in draw])
        speed.append(auto["decode_tps"])
        ratio.append(auto["decode_tps"]/dense["decode_tps"])
    def interval(samples):
        samples.sort()
        return [samples[125],samples[-126]]
    return {"decode_tps_95":interval(speed),"speedup_95":interval(ratio)}


def score(tasks,path):
    with path.open() as f:
        header = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    assert len(rows)==len(tasks)==164
    report = {"hardware":header,"limit":roofs(header),"tasks":len(rows),"dataset_sha256":dataset_sha,
              "raw_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"instruction":instruction,
              "input_tokens":sum(r["input"] for r in rows),"samples":[]}
    for i,(task,row) in enumerate(zip(tasks,rows,strict=True)):
        assert row["task"]==task["task_id"] and row["reverse"]==bool(i%2)
        compare(row["auto"],row["dense"])
        item = {"task":row["task"]}
        for mode in ("dense","auto"):
            run = row[mode]
            assert len(run["ids"])==1+run["passes"]+run["accepted"]
            assert run["eog"] or len(run["ids"])==row["cap"]
            item[mode] = execute(task,extract(run["text"]))
        report["samples"].append(item)
    for mode in ("dense","auto"):
        runs = [r[mode] for r in rows]
        stats = rates(runs)
        stats.update({k:sum(r[k] for r in runs) for k in ("passes","accepted","rejected","eog")})
        stats["passed"] = sum(s[mode]=="pass" for s in report["samples"])
        stats["pass_at_1"] = stats["passed"]/len(tasks)
        report[mode] = stats
    report.update(confidence(rows))
    report["identical_ids"] = sum(len(r["dense"]["ids"]) for r in rows)
    report["changed_outputs"] = 0  # compare() above checks every ID and decoded text
    report["changed_verdicts"] = sum(s["auto"]!=s["dense"] for s in report["samples"])
    report["speedup"] = report["auto"]["decode_tps"]/report["dense"]["decode_tps"]
    report["tasks_above_compact"] = sum(rates([r["auto"]])["decode_tps"]>report["limit"]["compact_tps"]
                                        for r in rows)
    report["fraction_above_compact"] = report["auto"]["decode_tps"]/report["limit"]["compact_tps"]-1
    print(json.dumps({k:v for k,v in report.items() if k!="samples"},indent=2))
    path.with_suffix(".json").write_text(json.dumps(report,indent=2))
    if report["changed_verdicts"]:
        raise ValueError("Test verdict changed on identical output")


if __name__=="__main__":
    model,source = map(Path,sys.argv[1:3])
    tasks = dataset(source)
    log = out/f"{model.stem}-humaneval.jsonl"
    if "--score" not in sys.argv:
        generate(model,tasks,log)
    score(tasks,log)
