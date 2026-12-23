import hashlib,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import quality,request_bench,serving

tasks=quality.dataset(Path("out/HumanEval.jsonl.gz"))
root=Path(sys.argv[1])
stock=root/"fresh.jsonl"
raw_header,raw=serving.read(stock)
prefix="Qwen3-8B-Q5_0-"
_,greedy=serving.read(Path("evidence/baseline",prefix+"humaneval.jsonl"))
def load(name):
    return serving.read(Path("evidence",name,prefix+"requests-fresh.jsonl"))
early,first=load("baseline")
micro,last=load("adaptive-2k-v1")
def summary(h,rows):
    assert h["target"]=="out/Qwen3-8B-Q5_0.gguf" and h["mode"]=="fresh"
    assert len(rows)==len(tasks)==164
    assert h["cold_ns"]>=h["load_ns"]+h["wall_ns"]
    for task,row,ref in zip(tasks,rows,greedy,strict=True):
        request_bench.validate(row,"fresh")
        assert row["task"]==task["task_id"]==ref["task"]
        assert row["input"]==ref["input"]
        assert 1<=len(row["ids"])<=384
        assert row["eog"] or len(row["ids"])==384
        assert (row["ids"][-1] in [151645,151643])==row["eog"]
        assert not set(row["ids"][:-1]).intersection([151645,151643])
    return {"input":sum(r["input"]for r in rows),"visible":sum(len(r["ids"])-r["eog"]for r in rows),
            "seconds":h["wall_ns"]/1e9,"tps":serving.rate(rows,h["wall_ns"]),
            "including_startup_tps":serving.rate(rows,h["cold_ns"])}
def grade(pair):
    task,row=pair
    return quality.execute(task,quality.extract(row["text"]))
report={"stock_sha256":hashlib.sha256(stock.read_bytes()).hexdigest(),
        "stock":summary(raw_header,raw),"early":summary(early,first),"accelerated":summary(micro,last)}
for i,ref in enumerate(greedy):
    for rows in (first,last):quality.compare(ref["dense"],rows[i])
report["throughput_ratio"]=report["accelerated"]["tps"]/report["stock"]["tps"]
report["elapsed_ratio"]=report["stock"]["seconds"]/report["accelerated"]["seconds"]
report["different_from_stock"]={k:sum(x[k]!=y[k] for x,y in zip(raw,last,strict=True)) for k in ("ids","eog","text")}
with ThreadPoolExecutor(3)as e:
    scores=[list(e.map(grade,zip(tasks,rows,strict=True)))for rows in (raw,last)]
report["passes"]=[r.count("pass")for r in scores]
report["verdict_changes"]=sum(a!=b for a,b in zip(*scores,strict=True))
print(json.dumps(report,indent=2))
report["verdicts"]=[dict(task=t["task_id"],stock=a,micro=b)for t,a,b in zip(tasks,*scores,strict=True)]
(root/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
