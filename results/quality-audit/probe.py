"""Separate diagnostic: run from qwen-blood, with no timing claims."""
import json
import os
import subprocess
import sys
from pathlib import Path

base = Path(__file__).resolve().parent
cases = json.loads((base/"cases.json").read_bytes())
tags = {2:"LIME", 19:"BIRCH", 31:"AZURE", 53:"CORAL"}
ledger = "".join(f"Bin {i:02}: tag {tags.get(i, 'GRAY')}.\n" for i in range(60))
settings = "TAIL=1 SIMT=1 TUNED=1 COMPACT=1 TREE=16 TRIM=1 WIDTH=15 POLICY=0.8 SHUFFLE=1 PANEL=1 PANELS=7 SHORT=4096 LEXICON=16384 REPRICE=1 CARRY=20 PATHS=3 VOCAB=1 CONTEXT_PANEL=1 MAPPED_PANEL=1"


def requests():
    for i,(group,text,_) in enumerate(cases):
        prompt = (ledger if group=="long lookup" else "")+text
        yield {"task":i,"prompt":prompt,"cap":192 if group=="open" else 48,"reverse":bool(i%2)}


def run(mode,reqs):
    greedy = mode=="greedy"
    cmd = ["out/quality" if greedy else "out/flash_server","out/Qwen3-8B-Q5_0.gguf"]
    cmd += ["out/Qwen3-0.6B-Q8_0.gguf"] if greedy else ["out/dflash-b16.q4",mode.split("-")[0]]
    env = {k:v for k,v in os.environ.items() if k in ("PATH","HOME","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES")}
    if not greedy:
        env.update(pair.split("=") for pair in settings.split())
    data = "".join(json.dumps(req)+"\n" for req in reqs)
    result = subprocess.run(cmd,input=data,text=True,env=env,capture_output=True,check=False)
    if result.returncode:
        raise RuntimeError(result.stderr)
    meta,*rows = map(json.loads,result.stdout.splitlines())
    if [r["task"] for r in rows]!=[r["task"] for r in reqs]:
        raise ValueError("Missing or reordered task")
    return {"meta":meta,"rows":rows}


def check(record):
    reqs = list(requests())
    if reqs!=record["requests"] or record["cases"]!=cases:
        raise ValueError("Prompt set changed")
    refs = record["greedy"]["rows"]
    if [r["task"] for r in refs]!=list(range(len(cases))):
        raise ValueError("Invalid greedy reference")
    for req,ref in zip(reqs,refs,strict=True):
        if req["cap"]!=ref["cap"] or (not ref["dense"]["eog"] and len(ref["dense"]["ids"])!=ref["cap"]):
            raise ValueError("Unexpected output cap")
    changed = []
    for mode in ("greedy","fresh","prefix","prefix-reverse"):
        rows = record[mode]["rows"]
        order = reqs[::-1] if mode=="prefix-reverse" else reqs
        if [r["task"] for r in rows]!=[r["task"] for r in order]:
            raise ValueError("Unexpected order")
        if mode.startswith("prefix") and max(r["reused"] for r in rows)<512:
            raise ValueError("Long prefix not exercised")
        if mode=="fresh" and any(r["reused"] or r["draft_reused"] for r in rows):
            raise ValueError("Fresh reused KV")
        correct = scored = ids = stops = 0
        for row in rows:
            i = row["task"]
            answer = row["dense"] if mode=="greedy" else row
            if row["input"]!=refs[i]["input"]:
                raise ValueError("Prompt token count changed")
            for field in ("ids","text","eog"):
                if answer[field]!=refs[i]["dense"][field]:
                    changed.append((mode,i,field))
            ids += len(answer["ids"])
            stops += answer["eog"]
            expected = cases[i][2]
            if expected is not None:
                scored += 1
                correct += answer["text"].strip()==expected
        print(mode,len(rows),"requests,",ids,"IDs,",stops,"natural stops,",correct,"/",scored,
              "strict answers; max reused",max(r.get("reused",0) for r in rows))
    if changed:
        raise ValueError(f"Regression: {changed}")
    print("No ID, text or stop differences.")


if __name__=="__main__":
    path = Path(sys.argv[1])
    if "--run" in sys.argv:
        if path.exists():
            raise FileExistsError(path)
        inputs = list(requests())
        record = {"cases":cases,"requests":inputs,"settings":settings}
        for name in ("greedy","fresh","prefix","prefix-reverse"):
            record[name] = run(name,inputs[::-1] if name=="prefix-reverse" else inputs)
        with path.open("x") as f:
            json.dump(record,f,ensure_ascii=False,indent=2)
    check(json.loads(path.read_bytes()))
