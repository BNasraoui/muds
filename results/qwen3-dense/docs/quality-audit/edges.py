"""Scorer controls and supplementary tests on the archived answers. No GPU."""
import json
import sys
from collections import Counter
from pathlib import Path

import quality

# Each value is a list of (positional arguments, expected return value).
checks = {
    0: [(([0.,2.],2.),False), (([-6.,9.,-6.],.01),True)],
    1: [((" ( (  ) )   ( ) ",),["(())","()"]), (("()(()())",),["()","(()())"])],
    2: [((13.0,),0.), ((1024.125,),.125)],
    3: [(([4,-4,0],),False), (([10,-11,50],),True)],
    4: [(([-4.,-2.,2.,4.],),3.), (([13.],),0.)],
    5: [(([9],-2),[9]), (([4,-1,4],4),[4,4,-1,4,4])],
    6: [(("((()())) (())",),[3,2]), (("() () (((())))",),[1,1,4])],
    7: [((["A","a","A"],"A"),["A","A"]), ((["a.b","axb"],"."),["a.b"])],
    8: [(([-1,0,10],),(9,0)), (([-5,2,-7],),(-10,70))],
    9: [(([-9,-3,-7],),[-9,-3,-3]), (([4,4,0,5],),[4,4,4,5])],
    10: [(("abcc",),"abccba"), (("aabbaa",),"aabbaa")],
    11: [(("1111","1111"),"0000"), (("00001","00101"),"00100")],
    12: [((["αβ","ab","A"],),"αβ"), ((["",""],),"")],
    13: [((567,189),189), ((64,81),1)],
    14: [(("β3!",),["β","β3","β3!"]), ((" \n",),[" "," \n"])],
    31: [((49,),False), ((997,),True)],
    40: [(([1,-2],),False), (([1,1,-2],),True)],
    43: [(([0],),False), (([0,0],),True)],
    47: [(([-3,2,2,10],),2), (([-9,2],),-3.5)],
    52: [(([3,7,1],7),False), (([-8,-6],-3),True)],
}


def audit(tasks,folder):
    stem = folder/"Qwen3-8B-Q5_0-requests-fresh.json"
    _,*rows = map(json.loads,stem.with_suffix(".jsonl").read_bytes().splitlines())
    verdicts = json.loads(stem.read_bytes())["verdicts"]
    controls,edges = [],[]
    for i,(task,row,v) in enumerate(zip(tasks,rows,verdicts,strict=True)):
        if task["task_id"]!=row["task"] or v["task"]!=row["task"]:
            raise ValueError("Unpaired tasks")
        canonical = task["prompt"]+task["canonical_solution"]
        broken = f'def {task["entry_point"]}(*args, **kwargs): raise RuntimeError("control")'
        positive = quality.execute(task,canonical)
        negative = quality.execute(task,broken)
        controls.append({"task":i,"canonical":positive,"raising_stub":negative})
        if positive!="pass" or negative=="pass":
            raise ValueError(controls[-1])
        for args,expected in checks.get(i,[]):
            if v["measured"]!="pass":
                raise ValueError("Expected a passing task")
            extra = dict(task,test=f"def check(f):\n    assert f(*{args!r}) == {expected!r}")
            if quality.execute(extra,canonical)!="pass":
                raise ValueError(f"Invalid extra case {i}: {args!r}")
            outcome = quality.execute(extra,quality.extract(row["text"]))
            edges.append({"task":i,"args":args,"expected":expected,"outcome":outcome})
    print("Canonical",Counter(c["canonical"] for c in controls))
    print("Raising stub",Counter(c["raising_stub"] for c in controls))
    print("Supplementary",Counter(e["outcome"] for e in edges))
    print("Failures",[e for e in edges if e["outcome"]!="pass"])
    return {"controls":controls,"edges":edges}


if __name__=="__main__":
    result = audit(quality.dataset(Path(sys.argv[1])),Path(sys.argv[2]))
    with Path(sys.argv[3]).open("x") as f:
        json.dump(result,f,indent=2,ensure_ascii=False)
