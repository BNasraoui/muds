"""Run a new decoding engine under the original whole-request clock."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import quality
import request_bench

out = quality.out
model = Path("out/Qwen3-8B-Q5_0.gguf")
prior = {"fresh":"c2de38e41fa66c122a2695be8e3c28582d6c0a307299d875cbee0d14c625cfb1",
         "prefix":"35c8c41c53e4c952970b4a62bdf1dab4de833c4d91788b253ca10d420265f917"}


def speedup(original,old,wall,rows):
    if [r["task"] for r in old]!=[r["task"] for r in rows]:
        raise ValueError("Unpaired tasks")
    pairs = [(a["elapsed_ns"],b["elapsed_ns"]) for a,b in zip(old,rows,strict=True)]
    if sum(a for a,b in pairs)>original or sum(b for a,b in pairs)>wall:
        raise ValueError("Invalid overall wall time")
    rng = random.Random(1070)
    ratios = []
    for _ in range(5000):
        draw = rng.choices(pairs,k=len(pairs))
        ratios.append(sum(a for a,b in draw)/sum(b for a,b in draw))
    ratios.sort()
    return {"ratio":original/wall,"doubled":2*wall<=original,"budget_ns":original//2,
            "ratio_95":[ratios[125],ratios[-126]],"wins":sum(a>b for a,b in pairs)}


def frontier(rows,wall,budget):
    """An optimistic pass-count bound, holding prefill and overhead fixed."""
    remaining = budget-wall+sum(r["decode_ns"] for r in rows)
    lengths = [len(r["ids"])-1-r["opening"] for r in rows]
    bounds = {}
    for width in (4,6,8,10,12,14,16):
        passes = sum((n+width-1)//width for n in lengths)
        bounds[width] = {"passes":passes,"allowed_ns":remaining//passes if passes else None}
    return bounds


def configuration(rows):
    keys = ("width","shortlist","copy","draft4","grouped","paired_attention","gap")
    extra = ("tuned","trim","tree","draft_block","kernel","tail","policy","draft_head","simt",
             "carry","shuffle","lexicon","stage","panel","panels","reprice","fuse","vocab","paths",
             "context_panel","mapped_panel","adaptive_verify","context_limit","fan","long_tile",
             "draft8","causal_draft","soft_fan","shared_tail")
    if not rows or any(k not in rows[0] for k in keys):
        raise ValueError("Missing inference configuration")
    cfg = {k:rows[0][k] for k in keys+extra if k in rows[0]}
    if any({k:r[k] for k in keys+extra if k in r}!=cfg for r in rows):
        raise ValueError("Mixed inference configurations")
    return cfg


def compare_run(original,log,mode):
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=prior[mode]:
        raise ValueError("Wrong whole-request baseline")
    before,*old = map(json.loads,raw.splitlines())
    now,*rows = map(json.loads,log.read_bytes().splitlines())
    if before["mode"]!=mode or now["mode"]!=mode or len(rows)!=164:
        raise ValueError("Expected all 164 requests in the same mode")
    for a,b in zip(old,rows,strict=True):
        quality.compare(a,b)
        if any(a[k]!=b[k] for k in ("input","reused","draft_reused")):
            raise ValueError("Prompt workload changed")
    stats = speedup(before["wall_ns"],old,now["wall_ns"],rows)
    stats["configuration"] = dict(configuration(rows),draft=Path(now["draft"]).name)
    stats["including_startup_ratio"] = before["cold_ns"]/now["cold_ns"]
    stats["baseline_sha256"] = prior[mode]
    stats["candidate_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
    stats["totals"] = {k:sum(r[k] for r in rows)
                       for k in ("opening","passes","accepted","rejected","draft_ns","proposals")}
    print(mode,stats,flush=True)
    return stats


def pilot(tasks,tag,server):
    # Fixed systematic sample spanning the whole suite, without reference
    # outputs in the inference process. Pilot results are never pooled.
    tasks = tasks[::10]
    path = out/f"{tag}-pilot.jsonl"
    request_bench.generate(model,tasks,"fresh",path,server=server)
    header,*rows = map(json.loads,path.read_bytes().splitlines())
    _,*refs = map(json.loads,(out/f"{model.stem}-humaneval.jsonl").read_bytes().splitlines())
    _,*old = map(json.loads,(out/f"{model.stem}-requests-fresh.jsonl").read_bytes().splitlines())
    for r,ref in zip(rows,refs[::10],strict=True):
        assert r["task"]==ref["task"] and r["input"]==ref["input"] and r["reused"]==0
        quality.compare(r,ref["dense"])
    for group in (old[::10],rows):
        print({k:sum(r[k] for r in group) for k in group[0] if k not in ("ids","text","task")})
    print(len(rows),"identical answers,",sum(len(r["ids"]) for r in rows),"IDs, speedup",
          sum(r["elapsed_ns"] for r in old[::10])/header["wall_ns"],flush=True)


def engine(args):
    if "--long" in args:
        if "--flash" not in args:
            raise ValueError("The 2K experiment requires --flash")
        return "flash_server_long"
    return "flash_server" if "--flash" in args else "accelerated"


if __name__=="__main__":
    dataset = quality.dataset(Path(sys.argv[1]))
    tag = sys.argv[2]
    server = engine(sys.argv)
    if "--full" not in sys.argv:
        pilot(dataset,tag,server)
    else:
        folder = out/tag
        folder.mkdir(exist_ok=True)
        for ext in (".json",".jsonl"):
            name = f"{model.stem}-humaneval{ext}"
            if not (folder/name).exists():
                os.link(out/name,folder/name)
        comparisons = {}
        for mode in ("fresh","prefix"):
            log = folder/f"{model.stem}-requests-{mode}.jsonl"
            if "--score" not in sys.argv:
                request_bench.generate(model,dataset,mode,log,server=server)
            request_bench.score(dataset,model,mode,log)
            comparisons[mode] = compare_run(out/log.name,log,mode)
        if comparisons["fresh"]["configuration"]!=comparisons["prefix"]["configuration"]:
            raise ValueError("Different configurations between modes")
        (folder/"speedup.json").write_text(json.dumps(comparisons,indent=2))
