"""Exhaustive byte-level census, independent of floating-point ranking."""
import json
import sys
from pathlib import Path

from projection_map import Atlas, root
from row_reuse import slots


def census(atlas,ids):
    first = {}
    groups = {}
    base = 0
    for i in ids:
        m = atlas.index["weights"][i]
        size = {"q4_K":144,"q5_0":176,"q6_K":210}[m["type"]]*m["cols"]//256
        start = m["offset"]
        raw = atlas.file[start:start+m["rows"]*size].reshape(-1,size)
        for j,row in enumerate(raw):
            index = base+j
            # Compare complete GGUF bytes, not just a fingerprint.
            parent = first.setdefault((m["type"],row.tobytes()),index)
            if parent!=index:
                groups.setdefault(parent,[]).append(index)
        base += m["rows"]
    return {"rows":base,"unique":len(first),"aliases":groups}


for model in map(Path,sys.argv[1:]):
    atlas = Atlas(model)
    report = [dict(slot=s,**census(atlas,ids)) for s,ids in slots()]
    print(model.name,[(r["slot"],r["rows"]-r["unique"]) for r in report if r["aliases"]])
    (root/f"out/{model.stem}-row-duplicates.json").write_text(json.dumps(report))
    del atlas
