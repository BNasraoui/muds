import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import copy
import unittest

import moe_split


class Split(unittest.TestCase):
    def test_paired_report_rejects_changed_ids_or_audit_timings(self):
        items=[{"task":"A","cap":8}]
        header={"target":moe_split.moe.model,"device":"NVIDIA GeForce GTX 1070",
                "engine":"llama.cpp","threads":4,"context":2048,"count":26,"trace":False,
                "parameters":30532122624,"experts":128,"active":8,"placement":"local","op_offload":False,
                "wall_ns":1_000_000_000,"load_ns":100_000_000,"cold_ns":1_100_000_000}
        row={"task":"A","input":8,"elapsed_ns":900_000_000,"ids":[42,151645],"eog":True,
             "text":"K","tokenize_ns":10,"prefill_ns":10,"decode_ns":10,"render_ns":10,
             "reused":0,"draft_reused":0}
        split=dict(header,placement="split",split_slots=14,audit=False)
        candidate=dict(row,split_total=8*8*26*2,split_hot=1010,split_checked=0)
        runs={"local-a":(header,[row]),"local-b":(header,[row]),
              "split-a":(split,[candidate]),"split-b":(split,[candidate])}
        self.assertEqual(moe_split.paired(items,runs)["split"]["tps"],1)
        for key,bad in (("ids",[41,151645]),("text","j"),("split_hot",0)):
            with self.assertRaises(ValueError):
                moe_split.paired(items,dict(runs,**{"split-b":(split,[dict(candidate,**{key:bad})])}))
        for key,bad in (("audit",True),("trace",True),("placement","resident"),("count",25),
                        ("op_offload",True),("dispatch",2),("prefetch",True)):
            with self.assertRaises(ValueError):
                moe_split.paired(items,dict(runs,**{"split-b":(dict(split,**{key:bad}),[candidate])}))
        both=dict(candidate,split_total=9*8*26*2,decode_total=8*26*2,decode_hot=86)
        for k in "ab":
            runs[f"both-{k}"]=(dict(split,split_decode=True),[both])
        self.assertEqual(moe_split.paired(items,runs)["both"]["tps"],1)
        runs["both-b"]=(split,[both])
        with self.assertRaises(ValueError):
            moe_split.paired(items,runs)

    def test_profile_uses_only_prompt_routes_and_separates_layers(self):
        row={"input":2,"ids":[1,2,3,4],"routes":[
            [list(range(8)),list(range(7,15))]+[list(range(110,118))]*3
            for _ in range(48)]}
        row["routes"][1][0]=list(range(13,21))
        plan=moe_split.profile([row])
        self.assertEqual(plan[0],[7,*range(7),*range(8,14)])
        self.assertEqual(plan[1][:2],[13,14])
        self.assertEqual(len(plan),26)
        for bad in ([0]*8,list(range(7)),list(range(121,129))):
            altered=copy.deepcopy(row)
            altered["routes"][0][0]=bad
            with self.assertRaises(ValueError):
                moe_split.profile([altered])

    def test_rejects_silent_fallback_and_underreported_work(self):
        row={"input":12,"split_hot":300,"split_total":12*8*26*2,"split_checked":0}
        moe_split.check_work(row,False)
        for bad in ({"split_hot":0},{"split_total":12*8*25*2},{"split_checked":1}):
            with self.assertRaises(ValueError):
                moe_split.check_work(dict(row,**bad),False)
        with self.assertRaises(ValueError):
            moe_split.check_work(row,True)
        moe_split.check_work(dict(row,split_checked=row["split_total"]*768),True)

    def test_decode_counts_include_the_step_predicting_stop(self):
        # A one-position final prompt chunk is also eligible in this mode.
        row={"input":129,"ids":[21,22,151645],"eog":True,"split_hot":21200,
             "split_total":131*8*26*2,"split_checked":0,"decode_hot":120,"decode_total":2*8*26*2}
        moe_split.check_work(row,False,decode=True)
        for bad in ({"decode_total":8*26*2},{"decode_hot":0},{"split_total":130*8*26*2}):
            with self.assertRaises(ValueError):
                moe_split.check_work(dict(row,**bad),False,decode=True)
