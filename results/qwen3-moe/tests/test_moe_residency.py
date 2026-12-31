import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_residency as study


class Residency(unittest.TestCase):
    def test_zero_output_chunk_skips_only_the_last_router(self):
        rows=[{"input":129,"ids":[151645]}]
        lines=[]
        for width,layers in ((128,47),(1,48)):
            for layer in range(layers):
                for t in range(width):
                    lines.append(f"MICRO_TOP {width} {t} {layer} 73 74 75 76 77 78 79")
                    if layer<26:
                        lines.append(f"MICRO_ROUTE {layer} {layer} 73 74 75 76 77 78 79")
        study.attach(rows,lines,all_layers=True)
        self.assertEqual([len(g) for g in rows[0]["routes"]],[129]*47+[1])
        lines.insert(128*(47+26),"MICRO_TOP 1 0 47 73 74 75 76 77 78 79")
        with self.assertRaises(ValueError):
            study.attach(rows,lines,all_layers=True)

    def test_cuda_routes_match_every_host_copy_including_prompt_stride(self):
        rows=[{"input":2,"ids":[21,22]}]
        lines=[]
        for n in (2,1):
            for layer in range(48):
                width=n if layer<47 else 1
                for t in range(width):
                    lines.append(f"MICRO_TOP {width} {t} {layer} 73 74 75 76 77 78 79")
                if layer<26:
                    lines.extend([f"MICRO_ROUTE {layer} {layer} 73 74 75 76 77 78 79"]*n)
        study.attach(rows,lines,all_layers=True)
        self.assertEqual(rows[0]["routes"][47],[[47,73,74,75,76,77,78,79]]*2)
        for wrong in (lines[:-1],lines+[lines[-1]],lines[:1]+lines[2:],
                      [lines[0].replace("0 73","1 73")]+lines[1:]):
            with self.assertRaises(ValueError):
                study.attach(rows,wrong,all_layers=True)

    def test_router_copy_records_must_cover_each_layer_and_step(self):
        rows=[{"input":2,"ids":[11,12,151645]}]
        lines=[f"MICRO_ROUTE {l} 0 1 2 3 4 5 6 7" for n in (2,1,1) for l in range(26) for _ in range(n)]
        study.attach(rows,lines)
        self.assertEqual(rows[0]["routes"][25], [list(range(8))]*4)
        for wrong in (lines[1:],lines+lines[-1:],lines[::-1]):
            with self.assertRaises(ValueError):
                study.attach(rows,wrong)

    def test_admit_only_after_observing_a_miss_and_charge_replacements(self):
        prompt=[list(range(8))]*3
        new=list(range(8,16))
        routes=[prompt+[new]*3]
        ref=study.simulate(routes,3,[list(range(8))],8,0,0,0)
        self.assertEqual((ref["misses"],ref["updates"]),(24,0))
        adaptive=study.simulate(routes,3,[list(range(8))],8,8,2,6)
        # Two replacements per round; charge even the final uploads.
        self.assertEqual((adaptive["misses"],adaptive["updates"]),(8+6+4,6))
        self.assertEqual(study.ideal(routes,3,8),0)

    def test_priority_is_global_and_prompt_does_not_see_future(self):
        p=list(range(8))
        # Drop replaceable entries (the first four are fixed).
        a=p[:7]+[8]
        b=p[:6]+[8,9]
        once=study.simulate([[p,p,p,a],[p,p,p,b]],3,[p,p],8,4,1,6)
        self.assertEqual(once["misses"],3)
        self.assertEqual(once["updates"],1)
        with self.assertRaises(ValueError):
            study.simulate([[p,p,p,a],[p,p,p,b,b]],3,[p,p],8,4,1,6)

    def test_baseline_must_reproduce_observed_hot_work(self):
        row={"input":3,"routes":[[list(range(8))]*4 for _ in range(26)]}
        measured={"decode_total":416,"decode_hot":416,"down_decode":{"total":208,"hot":156}}
        profile=[list(range(14)) for _ in range(26)]
        study.check_counts(row,measured,profile)
        with self.assertRaises(ValueError):
            study.check_counts(row,dict(measured,decode_hot=414),profile)
