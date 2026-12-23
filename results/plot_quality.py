"""Independently recompute rates from the paired generation log and plot every task."""
import hashlib
import json
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape


def require(condition,field):
    if not condition:
        raise ValueError(f"Inconsistent evidence: {field}")


def verify(summary,rows):
    require(len(rows)==len(summary["samples"])==summary["tasks"],"task count")
    for i,(row,sample) in enumerate(zip(rows,summary["samples"],strict=True)):
        require(row["task"]==sample["task"]==f"HumanEval/{i}","task order")
        for k in ("ids","eog","text"):
            require(row["dense"][k]==row["auto"][k],f"{row['task']} {k}")
        require(sample["dense"]==sample["auto"],"test outcome")
    for mode in ("dense","auto"):
        r = summary[mode]
        raw = [row[mode] for row in rows]
        ids = sum(len(a["ids"]) for a in raw)
        visible = ids-sum(a["eog"] for a in raw)
        decode = visible-len(raw)
        ms = math.fsum(a["decode_ms"] for a in raw)
        total_ms = ms+math.fsum(a["prefill_ms"] for a in raw)
        require(all(a["ids"] and a["decode_ms"]>0 and a["prefill_ms"]>0 for a in raw),"timings")
        require(ids==summary["identical_ids"] and decode==r["visible_decode"],"token counts")
        require(math.isclose(r["decode_tps"],1000*decode/ms),"decode rate")
        require(math.isclose(r["with_prefill_tps"],1000*visible/total_ms),"whole rate")
        require(r["passes"]==sum(a["passes"] for a in raw),"target passes")
        require(ids==len(raw)+r["passes"]+sum(a["accepted"] for a in raw),"accepted IDs")
        require(r["passed"]==sum(s[mode]=="pass" for s in summary["samples"]),"score")


def chart(report,rows):
    ink,gray,green,orange = "#122f42","#52697a","#007766","#af431b"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="760" viewBox="0 0 1160 760">',
           '<title>HumanEval: Qwen3-8B Q5_0 on a GTX 1070</title>',
           '<rect width="100%" height="100%" fill="#f7f9f8"/>',
           '<g font-family="DejaVu Sans,sans-serif">']

    def text(x,y,s,size=15,color=ink,bold=False,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" '
                   f'font-weight="{700 if bold else 400}">{escape(str(s))}</text>')

    def line(x,y,u,v,color,dash=""):
        svg.append(f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{color}" {dash}/>')

    def speed(r):
        return (len(r["ids"])-1-r["eog"])*1000/r["decode_ms"]

    dense,auto = report["dense"],report["auto"]
    roof = report["limit"]["compact_tps"]
    text(52,46,"MICRO     /     QWEN3-8B  Q5_0     /     GTX 1070",15,green,True)
    text(1108,46,"HumanEval    •    164 paired tasks    •    single sequence",15,gray,False,"end")
    text(52,103,f'{report["speedup"]:.2f}× decode speed, identical generated tokens',32,ink,True)
    text(52,138,f'{report["identical_ids"]:,} matching IDs including stops. '
         f'Both runs passed {dense["passed"]}/164 tasks ({dense["pass_at_1"]:.1%}).',18)
    line(52,164,1108,164,"#c7d3d6")
    for x,label,val,c in [(52,"Greedy",dense["decode_tps"],gray),(314,"One-sweep estimate",roof,orange),
                          (592,"Verified draft",auto["decode_tps"],green),
                          (862,"Including prefill",auto["with_prefill_tps"],ink)]:
        text(x,197,label,16,c,True)
        text(x,236,f"{val:.2f} tok/s",25,c,True)
    text(52,294,"Visible decode tokens per second, by HumanEval task ID",18,ink,True)
    text(833,294,"●  Greedy",15,gray,True)
    text(947,294,"●  Verified draft",15,green,True)
    top = math.ceil(max(speed(r[k]) for r in rows for k in ("dense","auto"))/25)*25

    def y(value):
        return 592-267*value/top

    for mark in range(0,top+1,25):
        line(92,y(mark),1092,y(mark),"#d7e1e3")
        text(81,y(mark)+5,mark,13,gray,False,"end")
    for i,row in enumerate(rows):
        x = 92+1000*i/(len(rows)-1)
        a,b = speed(row["dense"]),speed(row["auto"])
        line(x,y(a),x,y(b),"#bed5d2")
        if i%20==0:
            text(x,616,i,13,gray,False,"middle")
        for v,color in ((a,gray),(b,green)):
            svg.append(f'<circle cx="{x}" cy="{y(v)}" r="2.6" fill="{color}">'
                       f'<title>HumanEval/{i}: {v:.2f} tok/s</title></circle>')
    line(92,y(roof),1092,y(roof),orange,'stroke-dasharray="6 3" stroke-width="1.6"')
    text(52,660,f'{report["tasks_above_compact"]}/164 verified runs above the dashed line: '
         f'256.256 GB/s ÷ 5.286 GB of compact projection weights per token.',15,orange,True)
    text(52,699,f'Target decode passes: {dense["passes"]:,} → {auto["passes"]:,}. '
         'Drafting, verification and rejected proposals are timed. No response cache.',15)
    text(52,728,"Rates use total visible tokens / total seconds. Decode excludes first and stop tokens. "
         "Warm weights; prefill includes the draft.",14,gray)
    return "\n".join([*svg,"</g></svg>"])


if __name__=="__main__":
    path = Path(sys.argv[1])
    summary = json.loads(path.read_text())
    raw = path.with_suffix(".jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest()==summary["raw_sha256"],"generation log hash")
    header,*rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows)==164 and summary["hardware"]==header,"task count and hardware")
    bw = header["memory_khz"]*2000*header["bus_bits"]/8
    compact = 36*4096*(4096+2048+4096+3*12288)*22//32+151936*4096*210//256
    require(math.isclose(bw/compact,summary["limit"]["compact_tps"]),"one-pass rate")
    verify(summary,rows)
    print(f'Verified 164 pairs, {summary["identical_ids"]:,} identical IDs and zero changed verdicts.')
    for mode in ("dense","auto"):
        r = summary[mode]
        print(f'{mode}: {r["decode_tps"]:.3f} tok/s decode, {r["with_prefill_tps"]:.3f} with prefill, '
              f'{r["passed"]}/164 passed, {r["passes"]:,} target decode passes')
    print(f'Compact one-sweep estimate: {bw/compact:.3f} tok/s; log SHA-256: {summary["raw_sha256"]}')
    path.with_suffix(".svg").write_text(chart(summary,rows))
