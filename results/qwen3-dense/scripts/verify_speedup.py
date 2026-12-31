"""Recompute whole-suite speedup from the pinned before/after request records."""
import json
import sys
from pathlib import Path

import accelerate
import check_requests
from plot_quality import require


def verify(folder,original):
    configs = []
    for mode in ("fresh","prefix"):
        log = folder/f"{check_requests.stem}-requests-{mode}.jsonl"
        comparison = accelerate.compare_run(original/log.name,log,mode)
        configs.append(comparison["configuration"])
        saved = json.loads((folder/"speedup.json").read_bytes())[mode]
        for key in ("baseline_sha256","candidate_sha256","configuration","ratio","ratio_95","wins","doubled",
                    "including_startup_ratio","budget_ns","totals"):
            require(saved[key]==comparison[key],key)
        header,*rows = map(json.loads,log.read_bytes().splitlines())
        require(all(0<=r["draft_ns"]<=r["decode_ns"] for r in rows),"draft intervals")
        for r in rows:
            check_requests.opening_size(r)
        budget = comparison["budget_ns"]
        print(f'{mode}: {(header["wall_ns"]-budget)/1e9:+.6f} seconds relative to 2x budget')
        limits = accelerate.frontier(rows,header["wall_ns"],budget)
        print("  Perfect speculation, fixed prompt work: width / minimum passes / allowed ms per pass")
        for width,point in limits.items():
            print(f'  {width:2d} / {point["passes"]:4d} / {point["allowed_ns"]/1e6:.2f}')
    require(configs[0]==configs[1],"settings differ between modes")


if __name__=="__main__":
    folder = Path(sys.argv[1])
    verify(folder,Path(sys.argv[2]) if len(sys.argv)>2 else folder.parent)
