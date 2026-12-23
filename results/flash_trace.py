"""Postprocess draft-only diagnostics from the fixed pilot, outside inference."""
import collections
import json
import sys
from pathlib import Path


def inspect(log,trace):
    _,*records = map(json.loads,log.read_bytes().splitlines())
    lines = iter(trace.read_text().splitlines())
    reasons = collections.Counter()
    rescue = collections.Counter()
    widths = collections.Counter()
    for r in records:
        ids = r["ids"]
        offset = 1+r["opening"]
        for _ in range(r["passes"]):
            position,*pairs = next(lines).split()
            assert int(position)==offset+r["input"]-1
            gold = ids[offset:]
            options = [p.split(":") for p in pairs]
            width = 1
            for a,b,s in options:
                if int(a)==151645:
                    break
                width += 1
                if float(s)<r["gap"]:
                    break
            widths[width] += 1
            for i,(a,b,s) in enumerate(options[:width-1]):
                if gold[i]==int(a):
                    continue
                reasons["runner" if gold[i]==int(b) else "other"] += 1
                if gold[i]==int(b):
                    length = 1
                    for t,q in zip(gold[i+1:],options[i+1:]):
                        if t!=int(q[0]):
                            break
                        length+=1
                    rescue[(i<3,min(length,4))] += 1
                width=i+1
                break
            else:
                reasons["stop" if width==len(gold) else "limit" if width==16 else "cut"] += 1
            offset += width
        assert offset==len(ids)
    assert not list(lines)
    print("Verification widths",sorted(widths.items()))
    print("Boundaries",reasons,"second choice + suffix matches",rescue)


if __name__=="__main__":
    inspect(Path(sys.argv[1]),Path(sys.argv[2]))
