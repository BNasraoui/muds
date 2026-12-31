"""Render the per-projection atlas directly from the two measurement files."""
import json
from pathlib import Path

out = Path(__file__).resolve().parents[3]/"out"
models = ("Q4_K_M","Q5_0")
data = [json.loads((out/f"Qwen3-8B-{q}-map.json").read_text()) for q in models]
shared = json.loads((out/"projection-recurrence.json").read_text())
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 1250" width="1210" height="1250">',
       '<title>Qwen3-8B projection map</title>',
       '<rect width="100%" height="100%" fill="#f8faf9"/>',
       '<g font-family="DejaVu Sans, sans-serif" fill="#17344a">']


def text(x,y,s,size=14,bold=False):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}">{s}</text>')


levels = [0,.01,.025,.05,.1,.2,.4,.7,.9]
colors = ["#dfe6ec","#ceddea","#aacee4","#84becb","#56aaad","#21838c","#145771","#143758","#111d3b"]


def cell(x,y,v,tip):
    color = colors[sum(v>=t for t in levels)-1] if v else "#fff"
    svg.append(f'<rect x="{x}" y="{y}" width="24" height="19" fill="{color}"><title>'
               f'{tip}: {100*v:.4f}%</title></rect>')


def section(y,title):
    text(38,y,title,19,True)
    for i in range(36):
        text(225+26*i,y+25,i+1,12)


def line(y,label,values):
    assert len(values)==36
    text(38,y+15,label)
    for i,v in enumerate(values):
        assert 0<=v<=1.00001
        cell(221+26*i,y,v,f"{label} / layer {i+1}")


text(38,48,"Qwen3-8B  /  Where 32 coordinates matter",30,True)
text(38,78,"36 transformer layers   ·   3,563 held-out positions   ·   32 of 4,096 input coordinates (32 of 12,288 for down)")
text(38,112,"Cell lower limit",14,True)
for i,t in enumerate(levels):
    cell(221+93*i,97,t if t else .00001,"Scale")
    text(253+93*i,112,f"{100*t:g}%" if t else ">0%",13)
cell(1058,97,0,"Zero")
text(1090,112,"Zero",13)
section(155,"01    Weight energy in each matrix’s top 32 columns")
for j,kind in enumerate(("q","k","v","o","gate","up","down")):
    for m,d in enumerate(data):
        rows = [r for r in d["matrices"] if r["kind"]==kind]
        line(190+48*j+21*m,f"{kind.upper()}   /   {models[m]}",[r["weight"]["32"]["w"] for r in rows])
text(38,546,"Each row gets equal weight. This is a fraction of squared length, not explained output variance.",14)
section(588,"02    Input energy captured by 32 coordinates chosen on calibration inputs")
for j,(kind,label) in enumerate((("q","QKV"),("o","O"),("gate","Gate + up"),("down","Down"))):
    for m,d in enumerate(data):
        rows = [r for r in d["matrices"] if r["kind"]==kind]
        line(623+48*j+21*m,f"{label}   /   {models[m]}",[r["input"]["32"]["x"] for r in rows])
text(38,835,"Q, K and V share an input; gate and up share another. Attention output and down use layer-local coordinates.",14)
section(877,"03    Gate/up pairs passing the zero test with the true group peak supplied")
for j,k in enumerate(("32","128")):
    for m,d in enumerate(data):
        rows = [r[k]["natural"] for r in d["ff_oracle"]]
        line(912+48*j+21*m,f"{k} cols   /   {models[m]}",[r["skips"]/r["total"] for r in rows])
text(38,1028,"Offline diagnostic: every row is eligible. Runtime must also compute anchors, bounds and fallback rows.",14)
text(38,1075,"04    Vocabulary projection",19,True)
for m,d in enumerate(data):
    head = d["matrices"][-1]
    w = head["weight"]["32"]["w"]
    x = head["input"]["32"]["x"]
    h = d["head_oracle"]["32"]["natural"]
    text(38,1107+24*m, f'{models[m]}    /    weight {w:.2%}      input {x:.2%}      rows ruled out with known winner: {h["skips"]:,} of {h["total"]:,}')
text(38,1176,"Most frequent Q4 input coordinates across 72 residual-stream sites (zero-based ID : appearances)",15,True)
text(38,1208,"      ".join(f"{i} : {n}" for i,n in shared["common"][:9]))
svg.append("</g></svg>")
(out/"projection-map.svg").write_text("\n".join(svg))
