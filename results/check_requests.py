"""Verify end-to-end benchmark evidence without a GPU or another generation run."""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import quality
from plot_quality import require

stem = "Qwen3-8B-Q5_0"


def prefill_macs(n):
    # Count scheduled 8B transformer projection MACs, not measured DRAM
    # traffic. project8 computes every lane of a tile, masking only stores.
    chunks,tail = divmod(n,64)
    tile = next(t for t in (0,1,2,3,4,6,8,16,32,48,64) if t>=tail)
    positions = 64*chunks+tile
    qkv = 4096*(4096+2048)
    output_and_ffn = 4096*(4096+3*12288)
    # Blood runs the final attention output and FFN only for prediction.
    return positions*(36*qkv+35*output_and_ffn)+output_and_ffn


def draft_head_macs(row):
    # Each mapped draft-head launch computes complete 8-position tiles
    # over a vocabulary padded to multiples of 16. Count those lanes too.
    positions,rows = row["draft_positions"],row["draft_rows"]
    width = min(row["width"],row["draft_block"]-1)
    maximum = row["passes"]*((width+7)//8)*8
    require(0<=positions<=maximum and positions%8==0,"draft positions")
    require((row["shortlist"]+1024)*positions<=rows<=151936*positions and rows%128==0,
            "draft vocabulary rows")
    return rows*4096


def opening_size(row):
    if "opening" not in row:
        return 0
    count = row["accepted"]+row["rejected"]-row["proposals"]
    require(0<=row["opening"]<=count<=31,"opening length")
    require(0<=row["accepted"]-row["opening"]<=row["proposals"],"later matches")
    if "tree" in row:
        forks = row["forks"]
        require(0<=row["alternate"]<=forks<=row["passes"],"branch outcomes")
        require(not forks or row["tree"]>=3,"branch width")
        require(2*forks<=row["proposals"],"branch proposals")
        require(forks<=row["rejected"]-(count-row["opening"]),"discarded branches")
        if "branches" in row:
            branches = row["branches"]
            require(0<=row["paths"]<=3 and forks<=branches<=forks*max(1,row["paths"]),
                    "sibling capacity")
            require(0<=row["secondary"]<=min(row["alternate"],branches-forks),"sibling selections")
            require(branches<=row["rejected"]-(count-row["opening"]),"discarded siblings")
    return count


def scheduled(row):
    n = row["input"]-row["reused"]
    if "opening" not in row:
        return prefill_macs(n)

    def padded(size):
        if size<=8:
            return size
        if size<=16:
            return (size+1)//2*2
        return (size+15)//16*16

    # verify_span keeps the last prompt token and all its guesses in
    # one chunk. Every guessed position is charged, accepted or not.
    guesses = opening_size(row)
    left = n+guesses
    positions = 0
    while left>64:
        chunk = min(64,left-guesses-1)
        positions += padded(chunk)
        left -= chunk
    positions += padded(left)
    last = 4096*(4096+3*12288)
    issued = positions*(36*4096*(4096+2048)+35*last)+padded(1+guesses)*last
    if row.get("tail"):
        issued -= (positions-padded(1+guesses))*4096**2
    if row.get("shared_tail"):
        # Only the last chunk can be this small; slot 140 (last QKV)
        # stays on the original planar kernels in all chunks.
        def extra(size):
            if 6<=size<=7:
                return 8-size
            return 2 if 13<=size<=14 else 0
        issued += extra(left)*35*(4096*6144+last)+extra(1+guesses)*last
    return issued


def aggregate(header,rows):
    visible = sum(len(row["ids"])-int(row["eog"]) for row in rows)
    wall,cold = header["wall_ns"],header["cold_ns"]
    gap = wall-sum(row["elapsed_ns"] for row in rows)
    require(gap>=0 and cold>=wall+header["load_ns"]>wall>0,"wall clock")
    return {"wall_tps":visible*1e9/wall,"cold_tps":visible*1e9/cold,"gap_ns":gap,
            "visible":visible,"processed":sum(row["input"]-row["reused"] for row in rows)}


def task_interval(rows):
    pairs = [(len(r["ids"])-int(r["eog"]),r["elapsed_ns"]) for r in rows]
    rng = random.Random(1070)
    samples = []
    for _ in range(5000):
        counts,times = zip(*rng.choices(pairs,k=len(pairs)),strict=True)
        samples.append(sum(counts)*1e9/sum(times))
    samples.sort()
    return [samples[125],samples[-126]]


def draft_file(args):
    variants = [v for v in ("distilled","onpolicy") if "--"+v in args]
    require(len(variants)<=1,"multiple drafts")
    if "--flash" not in args:
        require("--compact" not in args and not variants,"expected a block draft")
        return None
    name = variants[0] if variants else "dflash"
    return f"{name}-b16.q{4 if '--compact' in args else 8}"


def same_setup(original,header,draft=None):
    for key in ("device","memory_khz","bus_bits"):
        require(header[key]==original[key],key)
    require(Path(header["target"]).name==Path(original["target"]).name,"target")
    require(Path(header["draft"]).name==(draft or Path(original["draft"]).name),"draft")


def same_verdict(verdict,saved):
    require(verdict["task"]==saved["task"],"score order")
    require(verdict["greedy"]==verdict["measured"]==saved["dense"],"test outcome")


def check(folder,mode,original,baseline,tasks,draft=None):
    path = folder/f"{stem}-requests-{mode}.json"
    report = json.loads(path.read_bytes())
    raw = path.with_suffix(".jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest()==report["log_sha256"],"request log digest")
    require(report["reference_sha256"]==original["raw_sha256"],"greedy log digest")
    require(report["dataset_sha256"]==original["dataset_sha256"]==quality.dataset_sha,"dataset")
    header,*rows = [json.loads(line) for line in raw.splitlines()]
    same_setup(original["hardware"],header,draft)
    require(header["mode"]==report["mode"]==mode,"run mode")
    require(len(rows)==report["tasks"]==len(report["verdicts"])==len(baseline)==164,"coverage")
    wins = 0
    ids = 0
    for i,(row,ref,v) in enumerate(zip(rows,baseline,report["verdicts"],strict=True)):
        require(row["task"]==ref["task"]==v["task"]==f"HumanEval/{i}","order")
        require(row["input"]==ref["input"],"prompt length")
        require(0<=row["draft_reused"]<=row["reused"]<row["input"],"reused tokens")
        if mode=="fresh" or i==0:
            require(row["reused"]==0,"fresh KV")
        timing = [row[k+"_ns"] for k in ("tokenize","prefill","decode","render")]
        require(min(timing)>=0 and 0<sum(timing)<=row["elapsed_ns"],"intervals")
        require(all(row[k]==ref["dense"][k] for k in ("text","ids","eog")),"output")
        require(len(row["ids"])==1+row["accepted"]+row["passes"],"target passes")
        ids += len(row["ids"])
        same_verdict(v,original["samples"][i])
        if tasks is not None:
            result = quality.execute(tasks[i],quality.extract(row["text"]))
            require(result==v["measured"],f'{row["task"]} official test')
        wins += v["measured"]=="pass"
    rates = aggregate(header,rows)
    require(report["request_tps_95"]==task_interval(rows),"task throughput interval")
    for key in ("visible","processed","wall_tps","cold_tps"):
        require(math.isclose(rates[key],report[key]),key)
    require(report["matched_ids"]==ids and report["passed"]==wins and not report["changed_verdicts"],"score")
    require(report["input"]==sum(r["input"] for r in rows),"input tokens")
    require(report["draft_processed"]==sum(r["input"]-r["draft_reused"] for r in rows),"draft")
    require(report["wall_s"]==header["wall_ns"]/1e9 and report["cold_s"]==header["cold_ns"]/1e9,"duration")
    for phase,seconds in report["phase_seconds"].items():
        require(sum(r[phase+"_ns"] for r in rows)/1e9==seconds,phase)
    bandwidth = header["bus_bits"]/8*header["memory_khz"]*2000
    weights = 36*(4096+2048+4096+3*12288)*4096//32*22+151936*4096//256*210
    roof = bandwidth/weights
    require(math.isclose(report["limit"]["compact_tps"],roof),"estimate")
    require(math.isclose(report["above_estimate"],rates["wall_tps"]/roof-1),"relative speed")
    above = sum((len(row["ids"])-row["eog"])*1e9/row["elapsed_ns"]>roof for row in rows)
    require(report["tasks_above_estimate"]==above,"individual wins")
    print(f'{mode}: {rates["processed"]:,}/{report["input"]:,} input tokens processed by the target; '
          f'{report["draft_processed"]:,} by the draft.')
    print(f'  {rates["visible"]:,} visible output tokens / {report["wall_s"]:.6f} s = '
          f'{rates["wall_tps"]:.3f} tok/s vs {roof:.3f} one sweep; '
          f'{rates["cold_tps"]:.3f} incl. startup. {above}/164 individual tasks above estimate.')
    print(f'  {ids:,} IDs match, 164/164 identical texts and verdicts, {wins}/164 passed.')
    work = sum(scheduled(r) for r in rows)
    full = sum(scheduled(dict(r,reused=0)) for r in rows)
    print(f'  Scheduled 8B prefill projection MACs: {work:,} ({1-work/full:.2%} saved).')
    if "opening" in rows[0]:
        print(f'  Opening proposals: {sum(r["opening"] for r in rows):,} accepted of '
              f'{sum(opening_size(r) for r in rows):,}, charged to prefill.')
    if "tree" in rows[0]:
        print(f'  Alternate branch selected {sum(r["alternate"] for r in rows):,} times '
              f'in {sum(r["forks"] for r in rows):,} forks.')
    if rows[0].get("paths"):
        print(f'  {sum(r["branches"] for r in rows):,} alternate suffixes evaluated; '
              f'{sum(r["secondary"] for r in rows):,} wins beyond the first alternate.')
    if "draft_rows" in rows[0]:
        head = sum(draft_head_macs(r) for r in rows)
        print(f'  Scheduled draft vocabulary projection MACs: {head:,}.')
    if tasks is not None:
        print("  Re-executed all 164 official tests successfully against the recorded verdicts.")
    return report


def chart(fresh,prefix):
    ink,muted,orange,teal,navy = "#132e43","#506577","#a74715","#017964","#225679"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="660" viewBox="0 0 1100 660">',
           '<title>HumanEval wall-clock throughput, including all prompt work</title>',
           '<rect width="1100" height="660" fill="#f7faf8"/>',
           '<g font-family="DejaVu Sans,sans-serif">']

    def text(x,y,s,size=16,color=ink,bold=False,align="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{align}" '
                   f'font-weight="{700 if bold else 400}" font-size="{size}">{s}</text>')

    def bar(x,y,w,h,color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    roof = fresh["limit"]["compact_tps"]
    budget = fresh["visible"]/roof
    scale = 790/(1.06*max(budget,fresh["cold_s"],prefix["cold_s"]))
    text(50,46,"MICRO    /    QWEN3-8B Q5_0    /    GTX 1070",15,teal,True)
    text(1050,46,"OpenAI HumanEval   ·   164 requests",15,muted,False,"end")
    text(50,104,"From prompt text to answer text",35,ink,True)
    text(50,142,f'{fresh["input"]:,} input tokens. Only the {fresh["visible"]:,} visible output tokens count toward speed.',18)
    for x,label,color in [(50,"Prompt processing",navy),(294,"Verified generation",teal),
                          (546,"Other request time","#97a6ae")]:
        bar(x,179,16,16,color)
        text(x+25,193,label,15)
    text(1050,193,"Shorter is faster",15,muted,False,"end")
    for y,r,label in [(235,fresh,"Fresh KV for every request"),(370,prefix,"Exact prefix reuse")]:
        text(50,y,label,19,ink,True)
        text(1050,y,f'{r["wall_tps"]:.2f} tok/s',22,teal,True,"end")
        cursor = 50
        bar(cursor,y+16,r["wall_s"]*scale,44,"#97a6ae")
        for key,color in [("prefill",navy),("decode",teal)]:
            seconds = r["phase_seconds"][key]
            bar(cursor,y+16,seconds*scale,44,color)
            text(cursor+seconds*scale/2,y+44,f"{seconds:.2f} s",16,"white",True,"middle")
            cursor += seconds*scale
        text(1050,y+44,f'{r["wall_s"]:.2f} s',16,muted,False,"end")
        text(50,y+85,f'{r["processed"]:,} prompt tokens computed by 8B   ·   '
             f'{r["cold_tps"]:.2f} tok/s including one model startup',15,muted)
    x = 50+budget*scale
    svg.append(f'<path d="M{x} 244 V475" stroke="{orange}" stroke-width="2" stroke-dasharray="5 4"/>')
    text(50,504,f'Dashed line: {budget:.2f} seconds for the same outputs at the {roof:.2f} tok/s one-sweep estimate.',17,orange,True)
    bar(50,532,1000,1,"#b4c7cd")
    text(50,576,f'{fresh["matched_ids"]:,} token IDs matched greedy decoding. All three runs passed '
         f'{fresh["passed"]}/164 tasks.',19,ink,True)
    text(50,614,"One sequence at a time. Wall time includes tokenization, both prefills, rejected guesses and text return.",16,muted)
    return "\n".join([*svg,"</g></svg>"])


def reference_run(folder):
    raw = (folder/f"{stem}-humaneval.jsonl").read_bytes()
    reference = hashlib.sha256(raw).hexdigest()
    require(reference=="b7813579ddbfd06c041cf721444996865312d24ec3f202dc592e197d3b0c9a5c","reference")
    hardware,*baseline = [json.loads(line) for line in raw.splitlines()]
    original = json.loads((folder/f"{stem}-humaneval.json").read_bytes())
    require(original["raw_sha256"]==reference and original["hardware"]==hardware,"original setup")
    return original,baseline


if __name__=="__main__":
    folder = Path(sys.argv[1])
    original,baseline = reference_run(folder)
    args = [p for p in sys.argv[2:] if p not in ("--flash","--compact","--distilled","--onpolicy")]
    tasks = quality.dataset(Path(args[0])) if args else None
    draft = draft_file(sys.argv[2:])
    fresh,prefix = [check(folder,mode,original,baseline,tasks,draft) for mode in ("fresh","prefix")]
    (folder/f"{stem}-requests.svg").write_text(chart(fresh,prefix))
